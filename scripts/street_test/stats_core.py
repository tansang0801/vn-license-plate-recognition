"""Statistical core for the 150-image independent street confirmatory test (D6 & D6 + T4).

Implements:
  - 1-to-1 greedy IoU >= 0.50 matching across ALL physical GT boxes first, followed by E2E
    scoring restricted to `ocr_eval_eligible` GT plates and separate false-positive tracking
    for `traffic_with_plates` vs `lookalike_zero_plate` frames.
  - 2,000-resample video-cluster bootstrap (seed = 20261110, 2.5%--97.5% percentile CIs).
  - Two-sided paired Wilcoxon signed-rank across video clusters with 12-decimal rational-tie
    rounding (`np.round(nz, 12)`), memory-bounded chunked exact signed-rank permutation up to
    `k <= 22`, clean exclusion of zero-GT / zero-eligible videos, and Holm (m = 3) adjustment.
  - Pre-declared Tier-3 stratified 95% cluster-bootstrap CIs (no p-values) and GT-crop T4
    diagnostic error decomposition.
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

SEED = 20261110
N_BOOT = 2000

PREREGISTERED_PROFILE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("standard1280_vs_standard640", "standard640", "standard1280"),
    ("tiled640_vs_standard640", "standard640", "tiled640"),
    ("tiled640_vs_standard1280", "standard1280", "tiled640"),
)


def assert_no_nonfinite_numbers(obj: Any, path: str = "root") -> None:
    """Recursively assert that no float/NumPy scalar anywhere in `obj` is NaN or Inf."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite number {obj!r} at {path}")
        return
    if isinstance(obj, np.integer):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite_numbers(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            assert_no_nonfinite_numbers(v, f"{path}[{idx}]")
        return
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.number) and not np.isfinite(obj).all():
            raise ValueError(f"Non-finite ndarray value at {path}")
        return


def normalize_plate_for_eval(raw: str | None) -> str:
    """NFC uppercase normalization preserving Đ != D and stripping separators."""
    s = unicodedata.normalize("NFC", raw or "").replace("đ", "Đ").upper()
    return "".join(ch for ch in s if ch.isalnum())


def levenshtein(a: str, b: str) -> int:
    """Exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix = max(0.0, min(float(box_a[2]), float(box_b[2])) - max(float(box_a[0]), float(box_b[0])))
    iy = max(0.0, min(float(box_a[3]), float(box_b[3])) - max(float(box_a[1]), float(box_b[1])))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def plate_height_bucket(bbox_xyxy: list[float] | tuple[float, ...]) -> str:
    """Height bucket in pixels matching Spec Section 5.4.3."""
    h = float(bbox_xyxy[3]) - float(bbox_xyxy[1])
    if h < 20.0:
        return "small(<20px)"
    if h < 40.0:
        return "medium(20-40px)"
    return "large(>=40px)"


def is_object_ocr_eligible(obj: dict[str, Any]) -> bool:
    """Return deterministic `ocr_eval_eligible` flag for a physical plate object."""
    if "ocr_eval_eligible" in obj:
        return bool(obj["ocr_eval_eligible"])
    return (obj.get("readability") == "readable") and (not bool(obj.get("out_of_alphabet", False)))


def match_detections_all_gt(
    preds: list[tuple[list[float], float]],
    gt_objects: list[dict[str, Any]],
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    """Greedy 1-to-1 matching across ALL physical plate GTs ordered by (-conf, pred_idx),
    breaking GT ties deterministically by (-IoU, gt_idx) at `IoU >= iou_thr`.
    """
    plate_gts = [(idx, obj) for idx, obj in enumerate(gt_objects) if int(obj.get("class_id", 0)) == 0]
    used_gt: set[int] = set()
    tp_pairs: list[tuple[int, int, float]] = []
    pred_to_gt: dict[int, tuple[int, float]] = {}
    gt_to_pred: dict[int, tuple[int, float]] = {}
    fp_pred_indices: list[int] = []

    order = sorted(range(len(preds)), key=lambda i: (-float(preds[i][1]), i))
    for pi in order:
        p_box = preds[pi][0]
        candidates: list[tuple[float, int, float]] = []
        for gj, g_obj in plate_gts:
            if gj in used_gt:
                continue
            v = compute_iou(p_box, g_obj["bbox_xyxy"])
            if v >= iou_thr:
                candidates.append((-v, gj, v))
        if candidates:
            _, best_gj, best_iou = min(candidates)
            used_gt.add(best_gj)
            tp_pairs.append((pi, best_gj, float(best_iou)))
            pred_to_gt[pi] = (best_gj, float(best_iou))
            gt_to_pred[best_gj] = (pi, float(best_iou))
        else:
            fp_pred_indices.append(pi)

    fp_pred_indices.sort()
    fn_gt_indices = [gj for gj, _ in plate_gts if gj not in used_gt]
    return {
        "gt": len(plate_gts),
        "tp": len(tp_pairs),
        "fp": len(fp_pred_indices),
        "fn": len(fn_gt_indices),
        "tp_pairs": tp_pairs,
        "pred_to_gt": pred_to_gt,
        "gt_to_pred": gt_to_pred,
        "fp_pred_indices": fp_pred_indices,
        "fn_gt_indices": fn_gt_indices,
    }


def _latency_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95.0)),
    }


def _det_rate_metrics(tp: int, fp: int, fn: int, images: int, images_with_fp: int, spurious_fp: int) -> dict[str, Any]:
    gt = tp + fn
    p = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    r = float(tp / gt) if gt > 0 else None
    f1 = float(2.0 * tp / (2.0 * tp + fp + fn)) if gt > 0 else None
    return {
        "images": int(images),
        "gt_all": int(gt),
        "tp_all": int(tp),
        "fp": int(fp),
        "fn_all": int(fn),
        "precision": p,
        "recall": r,
        "f1": f1,
        "fp_per_image": float(fp / images) if images > 0 else None,
        "images_with_fp": int(images_with_fp),
        "images_with_fp_rate": float(images_with_fp / images) if images > 0 else None,
        "spurious_fp_to_ocr": int(spurious_fp),
        "spurious_fp_to_ocr_per_image": float(spurious_fp / images) if images > 0 else None,
    }


def _empty_video_bucket() -> dict[str, Any]:
    return {
        "images": 0,
        "tp_all": 0,
        "fp": 0,
        "fn_all": 0,
        "images_with_fp": 0,
        "spurious_fp_to_ocr": 0,
        "eligible_gt": 0,
        "tp_eligible": 0,
        "fn_eligible": 0,
        "e2e_exact": 0,
        "edit_sum": 0,
        "gt_char_sum": 0,
        "macro_cer_sum": 0.0,
        "traffic_images": 0,
        "traffic_fp": 0,
        "traffic_images_with_fp": 0,
        "traffic_spurious_fp_to_ocr": 0,
        "lookalike_images": 0,
        "lookalike_fp": 0,
        "lookalike_images_with_fp": 0,
        "lookalike_spurious_fp_to_ocr": 0,
    }


def score_profile_det_and_e2e(
    records: list[dict[str, Any]],
    det_by_image: dict[str, dict[str, Any]],
    ocr_by_crop: dict[str, dict[str, Any]] | None = None,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    """Score Detection across ALL physical GT boxes and (if `ocr_by_crop` is provided) E2E
    across `ocr_eval_eligible` GT plates while retaining the 1-to-1 physical GT assignment.
    """
    by_video: dict[str, dict[str, Any]] = {}
    strata_by_video: dict[str, dict[str, dict[str, Any]]] = {
        "time_of_day": {"day": {}, "night": {}},
        "scene_type": {"traffic_with_plates": {}, "lookalike_zero_plate": {}},
        "plate_height": {"small(<20px)": {}, "medium(20-40px)": {}, "large(>=40px)": {}},
        "layout": {"1_row": {}, "2_row": {}, "unknown": {}},
    }
    all_vids = sorted({str(r["group_id"]) for r in records})
    for v in all_vids:
        by_video[v] = _empty_video_bucket()
        for fam in strata_by_video.values():
            for s_bucket in fam.values():
                s_bucket[v] = _empty_video_bucket()

    per_image: list[dict[str, Any]] = []
    per_eligible_plate: list[dict[str, Any]] = []
    spurious_fp_rows: list[dict[str, Any]] = []

    det_ms_list: list[float] = []
    ocr_ms_per_img_list: list[float] = []
    total_ms_per_img_list: list[float] = []
    ocr_per_crop_ms_list: list[float] = []

    unreadable_gt_total = 0
    tp_unreadable_total = 0
    ooa_gt_total = 0
    tp_ooa_total = 0

    for rec in records:
        iid = str(rec["image_id"])
        vid = str(rec["group_id"])
        tod = str(rec.get("time_of_day", "day"))
        has_lookalike = bool(rec.get("has_lookalike_distractors", False))
        gt_objs = [o for o in rec.get("objects", []) if int(o.get("class_id", 0)) == 0]

        drec = det_by_image[iid]
        dets = list(drec.get("detections", []))
        det_ms = float(drec.get("latency_ms", 0.0))
        det_ms_list.append(det_ms)

        preds = [
            (list(d.get("box_clipped_xyxy") or d["box_xyxy"]), float(d["confidence"]))
            for d in dets
        ]
        m = match_detections_all_gt(preds, gt_objs, iou_thr=iou_thr)

        img_ocr_ms = 0.0
        if ocr_by_crop is not None:
            for d in dets:
                ckey = d.get("crop_key") or d.get("crop_path")
                if ckey is not None and ckey in ocr_by_crop:
                    c_ms = float(ocr_by_crop[ckey].get("per_crop_ms") or 0.0)
                    img_ocr_ms += c_ms
                    ocr_per_crop_ms_list.append(c_ms)
        ocr_ms_per_img_list.append(img_ocr_ms)
        total_ms_per_img_list.append(det_ms + img_ocr_ms)

        is_traffic = len(gt_objs) > 0
        is_lookalike_zero = (len(gt_objs) == 0) and has_lookalike
        scene_type = (
            "traffic_with_plates"
            if is_traffic
            else ("lookalike_zero_plate" if is_lookalike_zero else "other_zero_plate")
        )

        img_fp = m["fp"]
        img_has_fp = int(img_fp > 0)
        img_spurious_ocr = 0
        if ocr_by_crop is not None:
            for pi in m["fp_pred_indices"]:
                d = dets[pi]
                ckey = d.get("crop_key") or d.get("crop_path")
                if ckey is not None and ckey in ocr_by_crop:
                    img_spurious_ocr += 1
                    o_item = ocr_by_crop[ckey]
                    spurious_fp_rows.append(
                        {
                            "image_id": iid,
                            "group_id": vid,
                            "scene_type": scene_type,
                            "time_of_day": tod,
                            "has_lookalike_distractors": has_lookalike,
                            "pred_idx": int(pi),
                            "box_xyxy": list(d.get("box_clipped_xyxy") or d["box_xyxy"]),
                            "det_conf": round(float(d["confidence"]), 4),
                            "pred_text": normalize_plate_for_eval(o_item.get("transcript")),
                            "ocr_score": (
                                round(float(o_item["score"]), 4)
                                if o_item.get("score") is not None
                                else None
                            ),
                            "repack_status": str(o_item.get("repack_status", "")),
                        }
                    )

        vb = by_video[vid]
        vb["images"] += 1
        vb["tp_all"] += m["tp"]
        vb["fp"] += img_fp
        vb["fn_all"] += m["fn"]
        vb["images_with_fp"] += img_has_fp
        vb["spurious_fp_to_ocr"] += img_spurious_ocr

        if tod in strata_by_video["time_of_day"]:
            tb = strata_by_video["time_of_day"][tod][vid]
            tb["images"] += 1
            tb["tp_all"] += m["tp"]
            tb["fp"] += img_fp
            tb["fn_all"] += m["fn"]
            tb["images_with_fp"] += img_has_fp
            tb["spurious_fp_to_ocr"] += img_spurious_ocr

        if is_traffic:
            vb["traffic_images"] += 1
            vb["traffic_fp"] += img_fp
            vb["traffic_images_with_fp"] += img_has_fp
            vb["traffic_spurious_fp_to_ocr"] += img_spurious_ocr
            sb = strata_by_video["scene_type"]["traffic_with_plates"][vid]
            sb["images"] += 1
            sb["tp_all"] += m["tp"]
            sb["fp"] += img_fp
            sb["fn_all"] += m["fn"]
            sb["images_with_fp"] += img_has_fp
            sb["spurious_fp_to_ocr"] += img_spurious_ocr
        elif is_lookalike_zero:
            vb["lookalike_images"] += 1
            vb["lookalike_fp"] += img_fp
            vb["lookalike_images_with_fp"] += img_has_fp
            vb["lookalike_spurious_fp_to_ocr"] += img_spurious_ocr
            sb = strata_by_video["scene_type"]["lookalike_zero_plate"][vid]
            sb["images"] += 1
            sb["fp"] += img_fp
            sb["images_with_fp"] += img_has_fp
            sb["spurious_fp_to_ocr"] += img_spurious_ocr
            sb["lookalike_images"] += 1
            sb["lookalike_fp"] += img_fp
            sb["lookalike_images_with_fp"] += img_has_fp
            sb["lookalike_spurious_fp_to_ocr"] += img_spurious_ocr

        img_eligible_gt = 0
        img_tp_eligible = 0
        img_e2e_exact = 0

        for gj, g_obj in enumerate(gt_objs):
            matched_info = m["gt_to_pred"].get(gj)
            is_tp = matched_info is not None
            h_bkt = plate_height_bucket(g_obj["bbox_xyxy"])
            lay = str(g_obj.get("layout", "unknown"))
            if lay not in strata_by_video["layout"]:
                lay = "unknown"

            hb = strata_by_video["plate_height"][h_bkt][vid]
            lb = strata_by_video["layout"][lay][vid]
            for bkt in (hb, lb):
                if is_tp:
                    bkt["tp_all"] += 1
                else:
                    bkt["fn_all"] += 1

            if g_obj.get("readability") == "unreadable":
                unreadable_gt_total += 1
                if is_tp:
                    tp_unreadable_total += 1
            elif bool(g_obj.get("out_of_alphabet", False)):
                ooa_gt_total += 1
                if is_tp:
                    tp_ooa_total += 1

            if not is_object_ocr_eligible(g_obj):
                continue

            img_eligible_gt += 1
            gt_text = normalize_plate_for_eval(g_obj.get("plate_text"))
            gt_len = len(gt_text)
            assert gt_len > 0, f"Eligible GT plate {iid}:{g_obj.get('object_id')} has empty plate_text"

            if is_tp:
                pi, best_iou = matched_info
                img_tp_eligible += 1
                d = dets[pi]
                det_conf = float(d["confidence"])
                if ocr_by_crop is not None:
                    ckey = d.get("crop_key") or d.get("crop_path")
                    o_item = ocr_by_crop[ckey]
                    pred_text = normalize_plate_for_eval(o_item.get("transcript"))
                    exact = int(pred_text == gt_text)
                    ed = levenshtein(pred_text, gt_text)
                    p_cer = float(ed / gt_len)
                    ocr_score = float(o_item["score"]) if o_item.get("score") is not None else None
                    repack_st = str(o_item.get("repack_status", ""))
                else:
                    pred_text = ""
                    exact = 0
                    ed = gt_len
                    p_cer = 1.0
                    ocr_score = None
                    repack_st = ""
            else:
                best_iou = 0.0
                det_conf = None
                pred_text = ""
                exact = 0
                ed = gt_len
                p_cer = 1.0
                ocr_score = None
                repack_st = ""

            img_e2e_exact += exact

            target_buckets = [vb, hb, lb]
            if tod in strata_by_video["time_of_day"]:
                target_buckets.append(strata_by_video["time_of_day"][tod][vid])
            if is_traffic:
                target_buckets.append(strata_by_video["scene_type"]["traffic_with_plates"][vid])

            for bkt in target_buckets:
                bkt["eligible_gt"] += 1
                if is_tp:
                    bkt["tp_eligible"] += 1
                else:
                    bkt["fn_eligible"] += 1
                bkt["e2e_exact"] += exact
                bkt["edit_sum"] += ed
                bkt["gt_char_sum"] += gt_len
                bkt["macro_cer_sum"] += p_cer

            per_eligible_plate.append(
                {
                    "image_id": iid,
                    "group_id": vid,
                    "object_id": str(g_obj.get("object_id", f"g{gj}")),
                    "time_of_day": tod,
                    "layout": lay,
                    "height_px": round(float(g_obj["bbox_xyxy"][3]) - float(g_obj["bbox_xyxy"][1]), 2),
                    "height_bucket": h_bkt,
                    "gt_text": gt_text,
                    "gt_len": gt_len,
                    "det_matched": int(is_tp),
                    "iou": round(float(best_iou), 4),
                    "det_conf": round(det_conf, 4) if det_conf is not None else None,
                    "pred_text": pred_text,
                    "e2e_exact": exact,
                    "edit_distance": ed,
                    "plate_cer": p_cer,
                    "ocr_score": round(ocr_score, 4) if ocr_score is not None else None,
                    "repack_status": repack_st,
                }
            )

        per_image.append(
            {
                "image_id": iid,
                "group_id": vid,
                "time_of_day": tod,
                "scene_type": scene_type,
                "has_lookalike_distractors": has_lookalike,
                "gt_all": m["gt"],
                "tp_all": m["tp"],
                "fp": img_fp,
                "fn_all": m["fn"],
                "eligible_gt": img_eligible_gt,
                "tp_eligible": img_tp_eligible,
                "e2e_exact": img_e2e_exact if ocr_by_crop is not None else None,
                "spurious_fp_to_ocr": img_spurious_ocr if ocr_by_crop is not None else None,
                "det_ms": round(det_ms, 3),
                "ocr_ms": round(img_ocr_ms, 3) if ocr_by_crop is not None else None,
                "total_ms": round(det_ms + img_ocr_ms, 3) if ocr_by_crop is not None else round(det_ms, 3),
            }
        )

    tot_img = sum(b["images"] for b in by_video.values())
    tot_tp = sum(b["tp_all"] for b in by_video.values())
    tot_fp = sum(b["fp"] for b in by_video.values())
    tot_fn = sum(b["fn_all"] for b in by_video.values())
    tot_img_fp = sum(b["images_with_fp"] for b in by_video.values())
    tot_spurious = sum(b["spurious_fp_to_ocr"] for b in by_video.values())
    tot_elig = sum(b["eligible_gt"] for b in by_video.values())
    tot_tp_elig = sum(b["tp_eligible"] for b in by_video.values())
    tot_fn_elig = sum(b["fn_eligible"] for b in by_video.values())
    tot_exact = sum(b["e2e_exact"] for b in by_video.values())
    tot_edit = sum(b["edit_sum"] for b in by_video.values())
    tot_chars = sum(b["gt_char_sum"] for b in by_video.values())
    tot_macro = sum(b["macro_cer_sum"] for b in by_video.values())

    totals = {
        **_det_rate_metrics(tot_tp, tot_fp, tot_fn, tot_img, tot_img_fp, tot_spurious),
        "unreadable_gt": int(unreadable_gt_total),
        "tp_unreadable": int(tp_unreadable_total),
        "out_of_alphabet_gt": int(ooa_gt_total),
        "tp_out_of_alphabet": int(tp_ooa_total),
        "eligible_gt": int(tot_elig),
        "tp_eligible": int(tot_tp_elig),
        "fn_eligible": int(tot_fn_elig),
        "e2e_exact": int(tot_exact) if ocr_by_crop is not None else None,
        "e2e_exact_rate": (float(tot_exact / tot_elig) if (ocr_by_crop is not None and tot_elig > 0) else None),
        "edit_sum": int(tot_edit) if ocr_by_crop is not None else None,
        "gt_char_sum": int(tot_chars),
        "corpus_cer": (float(tot_edit / tot_chars) if (ocr_by_crop is not None and tot_chars > 0) else None),
        "macro_cer_sum": float(tot_macro) if ocr_by_crop is not None else None,
        "macro_cer": (float(tot_macro / tot_elig) if (ocr_by_crop is not None and tot_elig > 0) else None),
    }

    tr_img = sum(b["traffic_images"] for b in by_video.values())
    tr_fp = sum(b["traffic_fp"] for b in by_video.values())
    tr_img_fp = sum(b["traffic_images_with_fp"] for b in by_video.values())
    tr_spurious = sum(b["traffic_spurious_fp_to_ocr"] for b in by_video.values())
    traffic_with_plates = _det_rate_metrics(tot_tp, tr_fp, tot_fn, tr_img, tr_img_fp, tr_spurious)

    lk_img = sum(b["lookalike_images"] for b in by_video.values())
    lk_fp = sum(b["lookalike_fp"] for b in by_video.values())
    lk_img_fp = sum(b["lookalike_images_with_fp"] for b in by_video.values())
    lk_spurious = sum(b["lookalike_spurious_fp_to_ocr"] for b in by_video.values())
    lookalike_zero_plate = {
        "images": int(lk_img),
        "fp": int(lk_fp),
        "fp_per_image": float(lk_fp / lk_img) if lk_img > 0 else None,
        "images_with_fp": int(lk_img_fp),
        "images_with_fp_rate": float(lk_img_fp / lk_img) if lk_img > 0 else None,
        "spurious_fp_to_ocr": int(lk_spurious),
        "spurious_fp_to_ocr_per_image": float(lk_spurious / lk_img) if lk_img > 0 else None,
    }

    out = {
        "totals": totals,
        "traffic_with_plates": traffic_with_plates,
        "lookalike_zero_plate": lookalike_zero_plate,
        "latency_ms": {
            "det_ms": _latency_summary(det_ms_list),
            "ocr_ms": _latency_summary(ocr_ms_per_img_list) if ocr_by_crop is not None else None,
            "total_ms": _latency_summary(total_ms_per_img_list),
            "ocr_per_crop_ms": _latency_summary(ocr_per_crop_ms_list) if ocr_by_crop is not None else None,
        },
        "by_video": by_video,
        "strata_by_video": strata_by_video,
        "per_image": per_image,
        "per_eligible_plate": per_eligible_plate,
        "spurious_fp_rows": spurious_fp_rows,
    }
    assert_no_nonfinite_numbers(out)
    return out


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: float(x[1]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = float(running_max)
    return adj


def _exact_sign_p(n_pos: int, n_neg: int) -> float:
    d = int(n_pos) + int(n_neg)
    if d == 0:
        return 1.0
    k = min(int(n_pos), int(n_neg))
    return float(min(1.0, 2.0 * sum(math.comb(d, i) for i in range(k + 1)) / (2 ** d)))


def exact_perm_wilcoxon_p(
    nonzero_diffs: np.ndarray | list[float],
    max_k: int = 22,
    chunk_bits: int = 16,
) -> float | None:
    """Memory-bounded exact tie-aware two-sided signed-rank permutation p-value up to `max_k`.

    Average ranks of tied consecutive integers are always half-integers, so `2 * ranks` are
    exact integers (`int64`), eliminating floating-point accumulation drift across 2^k subsets
    while requiring < 2 MB RAM via low/high bit chunking (`chunk_bits = 16`).
    """
    nz = np.round(np.asarray(nonzero_diffs, dtype=float), 12)
    nz = nz[nz != 0.0]
    k = int(len(nz))
    if k == 0:
        return 1.0
    if k > max_k:
        return None

    ranks = rankdata(np.abs(nz), method="average")
    two_ranks = np.rint(2.0 * ranks).astype(np.int64)
    total_2r = int(np.sum(two_ranks))
    w_pos_2r = int(np.sum(two_ranks[nz > 0.0]))
    w_obs_2r = min(w_pos_2r, total_2r - w_pos_2r)

    m = min(k, max(1, int(chunk_bits)))
    low_idx = np.arange(1 << m, dtype=np.uint32)
    low_sums = np.zeros(1 << m, dtype=np.int64)
    for bit in range(m):
        low_sums += ((low_idx >> bit) & 1).astype(np.int64) * int(two_ranks[bit])

    rem = k - m
    high_ranks = [int(x) for x in two_ranks[m:]]
    extreme_count = 0
    for h_mask in range(1 << rem):
        h_sum = 0
        for bit in range(rem):
            if (h_mask >> bit) & 1:
                h_sum += high_ranks[bit]
        w_all = low_sums + h_sum
        w_min = np.minimum(w_all, total_2r - w_all)
        extreme_count += int(np.count_nonzero(w_min <= w_obs_2r))

    p = extreme_count / float(1 << k)
    return float(min(1.0, p))


def paired_wilcoxon_and_sign_v2(
    b_vals: list[float],
    a_vals: list[float],
    tol: float = 1e-12,
    max_k: int = 22,
) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank + exact sign test for `diff = b - a`.

    Rounds non-zero differences via `np.round(nz, 12)` BEFORE tie checking and ranking so
    rational ties (e.g., 5/9 - 4/9 vs 1/9) are never broken by ~1e-16 IEEE-754 drift, and
    uses `exact_perm_wilcoxon_p` as `primary_p` whenever `k <= max_k`.
    """
    if len(b_vals) != len(a_vals):
        raise ValueError(f"Mismatched paired lengths: {len(b_vals)} vs {len(a_vals)}")
    b_arr = np.asarray(b_vals, dtype=float)
    a_arr = np.asarray(a_vals, dtype=float)
    diff = b_arr - a_arr
    n_total = int(len(diff))
    if n_total == 0:
        return {
            "n_pairs": 0,
            "n_increased": 0,
            "n_decreased": 0,
            "n_tied": 0,
            "n_nonzero": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
            "wilcoxon_method": "empty",
            "wilcoxon_exact_perm_p": 1.0,
            "primary_p": 1.0,
            "primary_p_method": "empty",
            "sign_test_p": 1.0,
        }

    raw_nz = diff[np.abs(diff) > tol]
    nz = np.round(raw_nz, 12)
    nz = nz[nz != 0.0]
    k = int(len(nz))
    n_pos = int(np.sum(nz > 0.0))
    n_neg = int(np.sum(nz < 0.0))
    n_zero = n_total - n_pos - n_neg
    sign_p = _exact_sign_p(n_pos, n_neg)

    if k == 0:
        w_stat = 0.0
        w_p = 1.0
        w_method = "degenerate_all_zero"
        perm_p: float | None = 1.0
        primary_p = 1.0
        primary_method = "degenerate_all_zero"
    else:
        abs_nz = np.abs(nz)
        has_ties = len(np.unique(abs_nz)) < k
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="auto")
        w_stat = float(res.statistic)
        w_p = float(res.pvalue)
        if not has_ties and k <= 50:
            w_method = "exact"
        elif has_ties and k <= 13:
            w_method = "exact_perm"
        else:
            w_method = "asymptotic"
        perm_p = exact_perm_wilcoxon_p(nz, max_k=max_k)
        if perm_p is not None:
            primary_p = float(perm_p)
            primary_method = "exact_signed_rank_permutation"
        else:
            primary_p = float(w_p)
            primary_method = f"scipy_wilcoxon_{w_method}"

    out = {
        "n_pairs": n_total,
        "n_increased": n_pos,
        "n_decreased": n_neg,
        "n_tied": n_zero,
        "n_nonzero": k,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "wilcoxon_method": w_method,
        "wilcoxon_exact_perm_p": perm_p,
        "primary_p": primary_p,
        "primary_p_method": primary_method,
        "sign_test_p": float(sign_p),
    }
    assert_no_nonfinite_numbers(out)
    return out


def _ci95_conditioned(values: np.ndarray, valid_mask: np.ndarray, fallback: float | None) -> list[float] | None:
    if fallback is None:
        return None
    sub = values[valid_mask]
    if len(sub) == 0:
        return [float(fallback), float(fallback)]
    return [float(np.percentile(sub, 2.5)), float(np.percentile(sub, 97.5))]


def _extract_cluster_arrays(vids_sorted: list[str], by_vid: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    def arr(key: str, alt: str | None = None) -> np.ndarray:
        vals = []
        for v in vids_sorted:
            d = by_vid[v]
            if key in d:
                vals.append(float(d[key]))
            elif alt and alt in d:
                vals.append(float(d[alt]))
            else:
                vals.append(0.0)
        return np.asarray(vals, dtype=float)

    return {
        "images": arr("images"),
        "tp_all": arr("tp_all", "tp"),
        "fp": arr("fp"),
        "fn_all": arr("fn_all", "fn"),
        "images_with_fp": arr("images_with_fp"),
        "spurious_fp_to_ocr": arr("spurious_fp_to_ocr"),
        "eligible_gt": arr("eligible_gt"),
        "e2e_exact": arr("e2e_exact"),
        "edit_sum": arr("edit_sum"),
        "gt_char_sum": arr("gt_char_sum"),
        "macro_cer_sum": arr("macro_cer_sum"),
        "lookalike_images": arr("lookalike_images"),
        "lookalike_fp": arr("lookalike_fp"),
        "lookalike_images_with_fp": arr("lookalike_images_with_fp"),
        "lookalike_spurious_fp_to_ocr": arr("lookalike_spurious_fp_to_ocr"),
    }


def _bootstrap_profile_from_draws(
    c: dict[str, np.ndarray],
    idx_mat: np.ndarray,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray, float | None]]]:
    def tot(k: str) -> float:
        return float(c[k].sum())

    s = {k: c[k][idx_mat].sum(axis=1) for k in c}

    tp0, fp0, fn0, img0 = tot("tp_all"), tot("fp"), tot("fn_all"), tot("images")
    gt0 = tp0 + fn0
    pred0 = tp0 + fp0
    p0 = float(tp0 / pred0) if pred0 > 0 else None
    r0 = float(tp0 / gt0) if gt0 > 0 else None
    f10 = float(2.0 * tp0 / (2.0 * tp0 + fp0 + fn0)) if gt0 > 0 else None
    fpi0 = float(fp0 / img0) if img0 > 0 else None
    ifp_r0 = float(tot("images_with_fp") / img0) if img0 > 0 else None
    sp_fpi0 = float(tot("spurious_fp_to_ocr") / img0) if img0 > 0 else None

    lk_img0 = tot("lookalike_images")
    lk_fpi0 = float(tot("lookalike_fp") / lk_img0) if lk_img0 > 0 else None
    lk_ifp0 = float(tot("lookalike_images_with_fp") / lk_img0) if lk_img0 > 0 else None
    lk_sp0 = float(tot("lookalike_spurious_fp_to_ocr") / lk_img0) if lk_img0 > 0 else None

    elig0 = tot("eligible_gt")
    chars0 = tot("gt_char_sum")
    e2e0 = float(tot("e2e_exact") / elig0) if elig0 > 0 else None
    ccer0 = float(tot("edit_sum") / chars0) if chars0 > 0 else None
    mcer0 = float(tot("macro_cer_sum") / elig0) if elig0 > 0 else None

    pred_b = s["tp_all"] + s["fp"]
    gt_b = s["tp_all"] + s["fn_all"]
    denom_f1 = 2.0 * s["tp_all"] + s["fp"] + s["fn_all"]

    p_b = np.divide(s["tp_all"], pred_b, out=np.zeros_like(pred_b), where=pred_b > 0)
    r_b = np.divide(s["tp_all"], gt_b, out=np.zeros_like(gt_b), where=gt_b > 0)
    f1_b = np.divide(2.0 * s["tp_all"], denom_f1, out=np.zeros_like(denom_f1), where=gt_b > 0)
    fpi_b = np.divide(s["fp"], s["images"], out=np.zeros_like(s["fp"]), where=s["images"] > 0)
    ifp_b = np.divide(s["images_with_fp"], s["images"], out=np.zeros_like(s["images"]), where=s["images"] > 0)
    spf_b = np.divide(s["spurious_fp_to_ocr"], s["images"], out=np.zeros_like(s["images"]), where=s["images"] > 0)

    lk_b = s["lookalike_images"]
    lk_fpi_b = np.divide(s["lookalike_fp"], lk_b, out=np.zeros_like(lk_b), where=lk_b > 0)
    lk_ifp_b = np.divide(s["lookalike_images_with_fp"], lk_b, out=np.zeros_like(lk_b), where=lk_b > 0)
    lk_sp_b = np.divide(s["lookalike_spurious_fp_to_ocr"], lk_b, out=np.zeros_like(lk_b), where=lk_b > 0)

    el_b = s["eligible_gt"]
    ch_b = s["gt_char_sum"]
    e2e_b = np.divide(s["e2e_exact"], el_b, out=np.zeros_like(el_b), where=el_b > 0)
    ccer_b = np.divide(s["edit_sum"], ch_b, out=np.zeros_like(ch_b), where=ch_b > 0)
    mcer_b = np.divide(s["macro_cer_sum"], el_b, out=np.zeros_like(el_b), where=el_b > 0)

    summary = {
        "counts": {
            "images": int(round(img0)),
            "gt_all": int(round(gt0)),
            "tp_all": int(round(tp0)),
            "fp": int(round(fp0)),
            "fn_all": int(round(fn0)),
            "eligible_gt": int(round(elig0)),
            "e2e_exact_count": int(round(tot("e2e_exact"))),
            "lookalike_images": int(round(lk_img0)),
            "lookalike_fp": int(round(tot("lookalike_fp"))),
        },
        "precision": p0,
        "precision_ci95": _ci95_conditioned(p_b, pred_b > 0, p0),
        "recall": r0,
        "recall_ci95": _ci95_conditioned(r_b, gt_b > 0, r0),
        "f1": f10,
        "f1_ci95": _ci95_conditioned(f1_b, gt_b > 0, f10),
        "fp_per_image": fpi0,
        "fp_per_image_ci95": _ci95_conditioned(fpi_b, s["images"] > 0, fpi0),
        "images_with_fp_rate": ifp_r0,
        "images_with_fp_rate_ci95": _ci95_conditioned(ifp_b, s["images"] > 0, ifp_r0),
        "spurious_fp_to_ocr_per_image": sp_fpi0,
        "spurious_fp_to_ocr_per_image_ci95": _ci95_conditioned(spf_b, s["images"] > 0, sp_fpi0),
        "lookalike_fp_per_image": lk_fpi0,
        "lookalike_fp_per_image_ci95": _ci95_conditioned(lk_fpi_b, lk_b > 0, lk_fpi0),
        "lookalike_images_with_fp_rate": lk_ifp0,
        "lookalike_images_with_fp_rate_ci95": _ci95_conditioned(lk_ifp_b, lk_b > 0, lk_ifp0),
        "lookalike_spurious_fp_to_ocr_per_image": lk_sp0,
        "lookalike_spurious_fp_to_ocr_per_image_ci95": _ci95_conditioned(lk_sp_b, lk_b > 0, lk_sp0),
        "e2e_exact": e2e0,
        "e2e_exact_ci95": _ci95_conditioned(e2e_b, el_b > 0, e2e0),
        "corpus_cer": ccer0,
        "corpus_cer_ci95": _ci95_conditioned(ccer_b, ch_b > 0, ccer0),
        "macro_cer": mcer0,
        "macro_cer_ci95": _ci95_conditioned(mcer_b, el_b > 0, mcer0),
    }
    series = {
        "precision": (p_b, pred_b > 0, p0),
        "recall": (r_b, gt_b > 0, r0),
        "f1": (f1_b, gt_b > 0, f10),
        "fp_per_image": (fpi_b, s["images"] > 0, fpi0),
        "spurious_fp_to_ocr_per_image": (spf_b, s["images"] > 0, sp_fpi0),
        "lookalike_fp_per_image": (lk_fpi_b, lk_b > 0, lk_fpi0),
        "lookalike_images_with_fp_rate": (lk_ifp_b, lk_b > 0, lk_ifp0),
        "e2e_exact": (e2e_b, el_b > 0, e2e0),
        "corpus_cer": (ccer_b, ch_b > 0, ccer0),
        "macro_cer": (mcer_b, el_b > 0, mcer0),
    }
    return summary, series


def cluster_bootstrap_single_and_diff(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, Any]],
    b_by_vid: dict[str, dict[str, Any]] | None = None,
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """2,000-resample video-cluster bootstrap for single profile A and (optionally) paired B - A."""
    vids = list(vids_sorted)
    g = len(vids)
    if g == 0:
        raise ValueError("vids_sorted must be non-empty")

    ca = _extract_cluster_arrays(vids, a_by_vid)
    n_gt_pos = int(np.sum((ca["tp_all"] + ca["fn_all"]) > 0))
    n_elig_pos = int(np.sum(ca["eligible_gt"] > 0))
    n_look_pos = int(np.sum(ca["lookalike_images"] > 0))

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, g, size=(n_boot, g))

    sum_a, ser_a = _bootstrap_profile_from_draws(ca, idx_mat)
    out: dict[str, Any] = {
        "n_clusters_all": g,
        "n_clusters_gt_pos": n_gt_pos,
        "n_clusters_eligible_pos": n_elig_pos,
        "n_clusters_lookalike_pos": n_look_pos,
        "resamples": int(n_boot),
        "seed": int(seed),
        "profile_a": sum_a,
    }

    if b_by_vid is not None:
        cb = _extract_cluster_arrays(vids, b_by_vid)
        if not np.array_equal(ca["images"], cb["images"]):
            raise ValueError("Paired profiles have different per-video image counts")
        sum_b, ser_b = _bootstrap_profile_from_draws(cb, idx_mat)
        diff: dict[str, Any] = {}
        for m_name in (
            "precision",
            "recall",
            "f1",
            "fp_per_image",
            "spurious_fp_to_ocr_per_image",
            "lookalike_fp_per_image",
            "lookalike_images_with_fp_rate",
            "e2e_exact",
            "corpus_cer",
            "macro_cer",
        ):
            va, ma, p0a = ser_a[m_name]
            vb, mb, p0b = ser_b[m_name]
            if p0a is None or p0b is None:
                diff[f"delta_{m_name}"] = None
                diff[f"delta_{m_name}_ci95"] = None
            else:
                d0 = float(p0b - p0a)
                diff[f"delta_{m_name}"] = d0
                diff[f"delta_{m_name}_ci95"] = _ci95_conditioned(vb - va, ma & mb, d0)
        out["profile_b"] = sum_b
        out["diff_b_minus_a"] = diff

    assert_no_nonfinite_numbers(out)
    return out


def per_video_paired_tests(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, Any]],
    b_by_vid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank across video clusters, cleanly excluding zero-denominator videos."""
    vids = list(vids_sorted)

    def get_tp_fp_fn(d: dict[str, Any]) -> tuple[float, float, float]:
        tp = float(d.get("tp_all", d.get("tp", 0)))
        fp = float(d.get("fp", 0))
        fn = float(d.get("fn_all", d.get("fn", 0)))
        return tp, fp, fn

    def f1_val(d: dict[str, Any]) -> float:
        tp, fp, fn = get_tp_fp_fn(d)
        denom = 2.0 * tp + fp + fn
        return float(2.0 * tp / denom) if denom > 0.0 else 0.0

    img_vids = [v for v in vids if float(a_by_vid[v].get("images", 0)) > 0]
    fpi_a = [float(a_by_vid[v].get("fp", 0)) / float(a_by_vid[v]["images"]) for v in img_vids]
    fpi_b = [float(b_by_vid[v].get("fp", 0)) / float(b_by_vid[v]["images"]) for v in img_vids]

    gt_vids = [
        v for v in vids
        if (get_tp_fp_fn(a_by_vid[v])[0] + get_tp_fp_fn(a_by_vid[v])[2]) > 0
    ]
    excluded_zero_gt = [v for v in vids if v not in gt_vids]
    f1_a = [f1_val(a_by_vid[v]) for v in gt_vids]
    f1_b = [f1_val(b_by_vid[v]) for v in gt_vids]
    rec_a = [get_tp_fp_fn(a_by_vid[v])[0] / (get_tp_fp_fn(a_by_vid[v])[0] + get_tp_fp_fn(a_by_vid[v])[2]) for v in gt_vids]
    rec_b = [get_tp_fp_fn(b_by_vid[v])[0] / (get_tp_fp_fn(b_by_vid[v])[0] + get_tp_fp_fn(b_by_vid[v])[2]) for v in gt_vids]

    elig_vids = [v for v in vids if float(a_by_vid[v].get("eligible_gt", 0)) > 0]
    excluded_zero_elig = [v for v in vids if v not in elig_vids]
    e2e_a = [float(a_by_vid[v].get("e2e_exact", 0)) / float(a_by_vid[v]["eligible_gt"]) for v in elig_vids]
    e2e_b = [float(b_by_vid[v].get("e2e_exact", 0)) / float(b_by_vid[v]["eligible_gt"]) for v in elig_vids]

    look_vids = [v for v in vids if float(a_by_vid[v].get("lookalike_images", 0)) > 0]
    lk_a = [float(a_by_vid[v].get("lookalike_fp", 0)) / float(a_by_vid[v]["lookalike_images"]) for v in look_vids]
    lk_b = [float(b_by_vid[v].get("lookalike_fp", 0)) / float(b_by_vid[v]["lookalike_images"]) for v in look_vids]

    out = {
        "detection_f1": {
            **paired_wilcoxon_and_sign_v2(f1_b, f1_a),
            "included_videos": gt_vids,
            "excluded_zero_gt_videos": excluded_zero_gt,
        },
        "e2e_exact": {
            **paired_wilcoxon_and_sign_v2(e2e_b, e2e_a),
            "included_videos": elig_vids,
            "excluded_zero_eligible_videos": excluded_zero_elig,
        },
        "detection_recall": {
            **paired_wilcoxon_and_sign_v2(rec_b, rec_a),
            "included_videos": gt_vids,
            "excluded_zero_gt_videos": excluded_zero_gt,
        },
        "fp_per_image": {
            **paired_wilcoxon_and_sign_v2(fpi_b, fpi_a),
            "included_videos": img_vids,
        },
        "lookalike_fp_per_image": {
            **paired_wilcoxon_and_sign_v2(lk_b, lk_a),
            "included_videos": look_vids,
        },
    }
    assert_no_nonfinite_numbers(out)
    return out


def compare_app_profiles_holm_m3(
    vids_sorted: list[str],
    scored_profiles: dict[str, dict[str, Any]],
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Tier-2 pre-registered paired comparisons across the 3 app-profile pairs with Holm (m = 3)."""
    pairs_out: dict[str, dict[str, Any]] = {}
    raw_p_f1: list[float] = []
    raw_p_e2e: list[float] = []
    pair_keys: list[str] = []

    for pair_key, prof_a, prof_b in PREREGISTERED_PROFILE_PAIRS:
        a_vid = scored_profiles[prof_a]["by_video"]
        b_vid = scored_profiles[prof_b]["by_video"]
        boot = cluster_bootstrap_single_and_diff(vids_sorted, a_vid, b_vid, seed=seed, n_boot=n_boot)
        wilc = per_video_paired_tests(vids_sorted, a_vid, b_vid)
        pair_keys.append(pair_key)
        raw_p_f1.append(float(wilc["detection_f1"]["primary_p"]))
        raw_p_e2e.append(float(wilc["e2e_exact"]["primary_p"]))
        pairs_out[pair_key] = {
            "profile_a": prof_a,
            "profile_b": prof_b,
            "cluster_bootstrap": boot,
            "wilcoxon": wilc,
        }

    holm_f1 = holm_adjust(raw_p_f1)
    holm_e2e = holm_adjust(raw_p_e2e)
    for pair_key, pf1_raw, pf1_adj, pe2e_raw, pe2e_adj in zip(
        pair_keys, raw_p_f1, holm_f1, raw_p_e2e, holm_e2e
    ):
        pairs_out[pair_key]["holm_m3"] = {
            "family_size_m": 3,
            "alpha": 0.05,
            "detection_f1_p_raw": pf1_raw,
            "detection_f1_p_holm": pf1_adj,
            "detection_f1_significant_005": bool(pf1_adj < 0.05),
            "e2e_exact_p_raw": pe2e_raw,
            "e2e_exact_p_holm": pe2e_adj,
            "e2e_exact_significant_005": bool(pe2e_adj < 0.05),
        }

    out = {
        "family_description": (
            "Pre-registered Tier-2 paired Wilcoxon signed-rank comparisons across G video clusters "
            "with 12-decimal tie rounding, exact signed-rank permutation (k <= 22), and Holm (m = 3)."
        ),
        "pairs": pairs_out,
    }
    assert_no_nonfinite_numbers(out)
    return out


def compute_tier3_stratified_cis(
    vids_sorted: list[str],
    scored_profile: dict[str, Any],
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, dict[str, Any]]:
    """Tier-3 pre-declared diagnostic breakdowns (95% video-cluster bootstrap CIs only, NO p-values)."""
    strata = scored_profile["strata_by_video"]
    object_only_families = {"plate_height", "layout"}
    fp_dependent_keys = (
        "precision",
        "precision_ci95",
        "f1",
        "f1_ci95",
        "fp_per_image",
        "fp_per_image_ci95",
        "images_with_fp_rate",
        "images_with_fp_rate_ci95",
        "spurious_fp_to_ocr_per_image",
        "spurious_fp_to_ocr_per_image_ci95",
    )
    out: dict[str, dict[str, Any]] = {}
    for family_name, buckets in strata.items():
        out[family_name] = {}
        for bucket_name, by_vid in buckets.items():
            boot = cluster_bootstrap_single_and_diff(vids_sorted, by_vid, None, seed=seed, n_boot=n_boot)
            prof_res = dict(boot["profile_a"])
            if family_name in object_only_families:
                for k in fp_dependent_keys:
                    prof_res[k] = None
            elif family_name == "scene_type" and bucket_name == "lookalike_zero_plate":
                prof_res["precision"] = None
                prof_res["precision_ci95"] = None
            out[family_name][bucket_name] = prof_res
    assert_no_nonfinite_numbers(out)
    return out


def score_gt_crop_ocr_diagnostic(
    records: list[dict[str, Any]],
    gt_ocr_by_object: dict[str, dict[str, Any]],
    e2e_results_by_profile: dict[str, dict[str, Any]] | None = None,
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Evaluate standalone T4 on crops cut directly from `ocr_eval_eligible` GT bboxes and
    decompose E2E errors into Detection miss vs Detection crop-localization shift vs intrinsic OCR.
    """
    vids_sorted = sorted({str(r["group_id"]) for r in records})
    by_video = {v: _empty_video_bucket() for v in vids_sorted}
    rows: list[dict[str, Any]] = []
    gt_map: dict[str, dict[str, Any]] = {}
    crop_ms_list: list[float] = []

    for rec in records:
        iid = str(rec["image_id"])
        vid = str(rec["group_id"])
        tod = str(rec.get("time_of_day", "day"))
        for gj, obj in enumerate(rec.get("objects", [])):
            if int(obj.get("class_id", 0)) != 0 or not is_object_ocr_eligible(obj):
                continue
            oid = str(obj.get("object_id", f"g{gj}"))
            key = f"{iid}:{oid}"
            item = gt_ocr_by_object[key]
            gt_text = normalize_plate_for_eval(obj.get("plate_text"))
            pred_text = normalize_plate_for_eval(item.get("transcript"))
            gt_len = len(gt_text)
            exact = int(pred_text == gt_text)
            ed = levenshtein(pred_text, gt_text)
            p_cer = float(ed / gt_len)
            if item.get("per_crop_ms") is not None:
                crop_ms_list.append(float(item["per_crop_ms"]))

            vb = by_video[vid]
            vb["images"] = max(vb["images"], 1)
            vb["eligible_gt"] += 1
            vb["e2e_exact"] += exact
            vb["edit_sum"] += ed
            vb["gt_char_sum"] += gt_len
            vb["macro_cer_sum"] += p_cer

            row = {
                "image_id": iid,
                "group_id": vid,
                "object_id": oid,
                "time_of_day": tod,
                "layout": str(obj.get("layout", "unknown")),
                "height_px": round(float(obj["bbox_xyxy"][3]) - float(obj["bbox_xyxy"][1]), 2),
                "height_bucket": plate_height_bucket(obj["bbox_xyxy"]),
                "gt_text": gt_text,
                "gt_len": gt_len,
                "pred_text": pred_text,
                "exact": exact,
                "edit_distance": ed,
                "plate_cer": p_cer,
                "ocr_score": round(float(item["score"]), 4) if item.get("score") is not None else None,
                "repack_status": str(item.get("repack_status", "")),
            }
            rows.append(row)
            gt_map[key] = row

    boot = cluster_bootstrap_single_and_diff(vids_sorted, by_video, None, seed=seed, n_boot=n_boot)["profile_a"]
    n_elig = len(rows)
    tot_exact = sum(r["exact"] for r in rows)
    tot_edit = sum(r["edit_distance"] for r in rows)
    tot_chars = sum(r["gt_len"] for r in rows)
    tot_mcer = sum(r["plate_cer"] for r in rows)

    decomp_by_prof: dict[str, dict[str, Any]] = {}
    if e2e_results_by_profile:
        for prof_name, p_res in e2e_results_by_profile.items():
            missed_det = 0
            missed_det_gt_ocr_ok = 0
            missed_det_gt_ocr_fail = 0
            crop_shift_broke_ocr = 0
            pure_ocr_fail = 0
            e2e_ok_despite_gt_fail = 0
            e2e_ok = 0
            for p_row in p_res["per_eligible_plate"]:
                key = f"{p_row['image_id']}:{p_row['object_id']}"
                g_row = gt_map[key]
                if int(p_row["e2e_exact"]) == 1:
                    e2e_ok += 1
                    if g_row["exact"] == 0:
                        e2e_ok_despite_gt_fail += 1
                else:
                    if int(p_row["det_matched"]) == 0:
                        missed_det += 1
                        if g_row["exact"] == 1:
                            missed_det_gt_ocr_ok += 1
                        else:
                            missed_det_gt_ocr_fail += 1
                    elif g_row["exact"] == 1:
                        crop_shift_broke_ocr += 1
                    else:
                        pure_ocr_fail += 1
            tot_err = n_elig - e2e_ok
            assert missed_det + crop_shift_broke_ocr + pure_ocr_fail == tot_err
            decomp_by_prof[prof_name] = {
                "eligible_gt": n_elig,
                "e2e_exact": e2e_ok,
                "total_e2e_errors": tot_err,
                "missed_by_detection": missed_det,
                "missed_by_detection_gt_crop_readable_by_t4": missed_det_gt_ocr_ok,
                "missed_by_detection_gt_crop_also_failed_t4": missed_det_gt_ocr_fail,
                "detected_but_crop_shift_broke_ocr": crop_shift_broke_ocr,
                "pure_ocr_recognition_failure": pure_ocr_fail,
                "e2e_ok_despite_gt_crop_fail": e2e_ok_despite_gt_fail,
                "share_detection_miss": float(missed_det / tot_err) if tot_err > 0 else 0.0,
                "share_detection_crop_shift": float(crop_shift_broke_ocr / tot_err) if tot_err > 0 else 0.0,
                "share_pure_ocr_failure": float(pure_ocr_fail / tot_err) if tot_err > 0 else 0.0,
            }

    out = {
        "totals": {
            "eligible_gt": n_elig,
            "exact": tot_exact,
            "exact_rate": float(tot_exact / n_elig) if n_elig > 0 else None,
            "exact_rate_ci95": boot["e2e_exact_ci95"],
            "edit_sum": tot_edit,
            "gt_char_sum": tot_chars,
            "corpus_cer": float(tot_edit / tot_chars) if tot_chars > 0 else None,
            "corpus_cer_ci95": boot["corpus_cer_ci95"],
            "macro_cer": float(tot_mcer / n_elig) if n_elig > 0 else None,
            "macro_cer_ci95": boot["macro_cer_ci95"],
            "per_crop_ms": _latency_summary(crop_ms_list),
        },
        "error_decomposition": decomp_by_prof,
        "rows": rows,
    }
    assert_no_nonfinite_numbers(out)
    return out
