"""One-shot CPU confirmatory evaluation runner for the 150-image independent street test.

Evaluates ONLY the final deployed application models:
  - D6 (`D:\\app\\models\\detection\\best.pt`, SHA-256 `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e`)
  - T4 (`D:\\app\\models\\ocr\\best.pt`, SHA-256 `873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed`)

Historical checkpoints (D3, D5, M0, M2, F) are strictly excluded from this test set.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.seal_street_test import SEAL_SCHEMA, verify_street_test_seal  # noqa: E402
from scripts.street_test.schema import sha256_file  # noqa: E402
from scripts.street_test.stats_core import (  # noqa: E402
    N_BOOT,
    PREREGISTERED_PROFILE_PAIRS,
    SEED,
    assert_no_nonfinite_numbers,
    cluster_bootstrap_single_and_diff,
    compare_app_profiles_holm_m3,
    compute_tier3_stratified_cis,
    is_object_ocr_eligible,
    score_gt_crop_ocr_diagnostic,
    score_profile_det_and_e2e,
)

APP_ROOT = Path(r"D:\app")
DEFAULT_DATASET_ROOT = Path(r"D:\TLCN\street-test-independent-202612-v001")
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "test-holdout-results"
DEFAULT_ACCESS_LOG = DEFAULT_OUT_ROOT / "street_holdout_access.jsonl"

PREREG_SCHEMA = "street-confirmatory-preregistration/1"
RAW_SCHEMA = "street-confirmatory-raw-predictions/1"
SUMMARY_SCHEMA = "street-confirmatory-summary/1"

ULTRALYTICS_RUNS: tuple[tuple[str, int], ...] = (
    ("ultralytics_1280", 1280),
    ("ultralytics_640", 640),
)
APP_PROFILES: tuple[str, ...] = (
    "standard640",
    "standard960",
    "standard1280",
    "tiled640",
)

DEFAULT_CHECKPOINTS: dict[str, dict[str, str]] = {
    "D6": {
        "code": "D6",
        "alias": "Det_M1",
        "role": "Final license plate detector deployed in D:\\app",
        "path": r"D:\app\models\detection\best.pt",
        "sha256": "cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e",
    },
    "T4": {
        "code": "T4",
        "alias": "OCR_T4",
        "role": "Final license plate character recognizer deployed in D:\\app",
        "path": r"D:\app\models\ocr\best.pt",
        "sha256": "873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _atomic_write_json(path: Path, payload: Any) -> None:
    assert_no_nonfinite_numbers(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def validate_and_verify_checkpoints(
    checkpoints: dict[str, dict[str, Any]],
    check_disk: bool = True,
) -> dict[str, dict[str, str]]:
    """Enforce that ONLY D6 and T4 are configured and verify their exact SHA-256 digests."""
    if not isinstance(checkpoints, dict) or set(checkpoints.keys()) != {"D6", "T4"}:
        got = sorted(checkpoints.keys()) if isinstance(checkpoints, dict) else type(checkpoints).__name__
        raise ValueError(
            f"ONLY_D6_AND_T4_ALLOWED: confirmatory street test only permits ['D6', 'T4'], got {got}"
        )

    verified: dict[str, dict[str, str]] = {}
    for key in ("D6", "T4"):
        spec = checkpoints[key]
        p = Path(str(spec["path"]))
        expected = str(spec["sha256"]).strip().lower()
        if len(expected) != 64:
            raise ValueError(f"Invalid expected SHA-256 for {key}: {expected!r}")
        if check_disk:
            if not p.is_file():
                raise FileNotFoundError(f"CHECKPOINT_MISSING for {key}: {p}")
            actual = sha256_file(p)
            if actual != expected:
                raise ValueError(
                    f"CHECKPOINT_SHA256_MISMATCH for {key} ({p}): expected {expected}, got {actual}"
                )
        verified[key] = {
            "code": str(spec.get("code", key)),
            "alias": str(spec.get("alias", key)),
            "role": str(spec.get("role", "")),
            "path": str(p),
            "sha256": expected,
        }
    return verified


def build_preregistration_payload(
    seal: dict[str, Any],
    checkpoints: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Construct the pre-registration specification prior to test image decoding."""
    if seal.get("schema") != SEAL_SCHEMA:
        raise ValueError(f"Invalid seal schema: {seal.get('schema')!r}")
    verified_ckpts = validate_and_verify_checkpoints(checkpoints, check_disk=False)

    payload: dict[str, Any] = {
        "schema": PREREG_SCHEMA,
        "written_at": _utc_now_iso(),
        "study_title": (
            "Independent 150-Image Vietnamese Street Out-of-Domain Confirmatory Evaluation "
            "for Final Deployed Models D6 and D6 + T4"
        ),
        "dataset_seal": {
            "seal_sha256": str(seal["seal_sha256"]),
            "sealed_at": str(seal["sealed_at"]),
            "leak_report_sha256": str(seal["leak_report_sha256"]),
            "label_audit_sha256": str(seal["label_audit_sha256"]),
            "cohort_summary": copy.deepcopy(seal["cohort_summary"]),
        },
        "frozen_models": {
            "checkpoints": verified_ckpts,
            "excluded_historical_models": ["D3", "D5", "M0", "M2", "F"],
            "selection_provenance": (
                "D6 and T4 were selected and frozen prior to constructing this test set; "
                "no threshold, weight, or preprocessing parameter is tuned on this split."
            ),
        },
        "inference_protocol": {
            "execution_rule": "Strictly one-shot CPU evaluation gated by street_holdout_access.jsonl",
            "device": "cpu",
            "detection_operating_point": {
                "conf": 0.25,
                "nms_iou": 0.70,
                "max_det": 300,
                "match_iou": 0.50,
            },
            "ultralytics_reference_runs": [
                {"id": name, "imgsz": imgsz} for name, imgsz in ULTRALYTICS_RUNS
            ],
            "app_detection_profiles": list(APP_PROFILES),
            "primary_street_app_profile": "standard1280",
            "default_app_profile": "standard640",
            "tiled640_parameters": {"tile_size": 512, "tile_overlap": 0.20, "global_nms_iou": 0.50},
            "cropping_and_ocr_contract": (
                "D:\\app DetectionWorker -> core.image_ops.crop_image(rgb, d['crop_xyxy']) -> OCRWorker (T4) "
                "evaluated in batches of batch_size = 16 crops (per_crop_ms = batch_latency_ms / len(chunk); "
                "image-level ocr_ms is the sum of per_crop_ms over detected boxes on that image, 0.0 when 0 boxes); "
                "standalone GT diagnostic crops cut via get_integer_crop_box(bbox_xyxy, w, h, margin_ratio=0.0)."
            ),
        },
        "matching_and_scoring_rules": {
            "step_1_physical_gt_matching": (
                "Greedy 1-to-1 matching across ALL physical GT plates (G_all, class_id == 0) ordered by "
                "(-confidence, pred_idx) at IoU >= 0.50 with deterministic tie-breaking by (-IoU, gt_idx). "
                "On 0-plate images, every prediction with conf >= 0.25 is an FP."
            ),
            "step_2_e2e_on_eligible_subset": (
                "Preserve the exact 1-to-1 assignment from Step 1 without re-matching on G_ocr "
                "(ocr_eval_eligible: readability == 'readable' and not out_of_alphabet). "
                "Detected TP plate: e2e_exact = 1 iff NFC uppercase transcript matches plate_text (preserving Đ != D). "
                "Missed FN plate: e2e_exact = 0, edit_distance = len(plate_text) in E2E Corpus CER, "
                "and plate_cer = 1.0 in E2E Macro CER. Physical FPs forwarded to OCRWorker are tracked in "
                "spurious_fp_to_ocr_per_image overall and separately on lookalike_zero_plate frames."
            ),
        },
        "statistical_hierarchy": {
            "experimental_unit": (
                "Video cluster group_id (street_yt_<video_id>) across G independent YouTube source videos, "
                "accounting for intra-video correlation in lighting, camera sensor, and street background."
            ),
            "cluster_bootstrap": {
                "seed": SEED,
                "resamples": N_BOOT,
                "ci_percentiles": [2.5, 97.5],
                "unit": "video_cluster",
            },
            "tier_1_primary_confirmatory_estimation": {
                "objective": "Point estimates and 95% video-cluster bootstrap confidence intervals.",
                "detection_d6_metrics": [
                    "precision",
                    "recall",
                    "f1",
                    "fp_per_image",
                    "lookalike_zero_plate.fp_per_image",
                    "lookalike_zero_plate.images_with_fp_rate",
                ],
                "e2e_d6_t4_metrics": [
                    "e2e_exact",
                    "corpus_cer",
                    "macro_cer",
                    "spurious_fp_to_ocr_per_image",
                    "latency_ms (det_ms, ocr_ms, total_ms: mean/median/p95)",
                ],
            },
            "tier_2_confirmatory_paired_profile_comparisons": {
                "test": (
                    "Two-sided paired Wilcoxon signed-rank test on video-cluster metrics, rounding non-zero "
                    "differences to 12 decimal places (np.round(nz, 12)) prior to tie/rank evaluation and "
                    "using exact tie-aware signed-rank permutation p-values for k <= 22."
                ),
                "zero_denominator_exclusion": (
                    "Zero-GT videos (gt_all == 0) are excluded from Detection F1/Recall Wilcoxon pairs; "
                    "zero-eligible videos (eligible_gt == 0) are excluded from E2E Exact Wilcoxon pairs; "
                    "all G videos are included in FP/image."
                ),
                "multiple_testing_control": {
                    "method": "Holm-Bonferroni step-down",
                    "family_size_m": 3,
                    "family_scope": "per_endpoint_family",
                    "family_definition": (
                        "Holm step-down (m = 3) applied across the 3 pre-registered app-profile pairs within "
                        "the detection_f1 family and separately across the 3 pairs within the e2e_exact family."
                    ),
                    "alpha": 0.05,
                },
                "co_primary_endpoints": ["detection_f1", "e2e_exact"],
                "pairs": [
                    {
                        "id": "standard1280_vs_standard640",
                        "profile_a": "standard640",
                        "profile_b": "standard1280",
                        "contrast": "standard1280 - standard640",
                        "rationale": "Confirmatory gain of raising street input ceiling from default 640 to 1280.",
                    },
                    {
                        "id": "tiled640_vs_standard640",
                        "profile_a": "standard640",
                        "profile_b": "tiled640",
                        "contrast": "tiled640 - standard640",
                        "rationale": "Confirmatory effect of UI-exposed 512px tiling option over default 640.",
                    },
                    {
                        "id": "tiled640_vs_standard1280",
                        "profile_a": "standard1280",
                        "profile_b": "tiled640",
                        "contrast": "tiled640 - standard1280",
                        "rationale": "Direct comparison of tiled640 vs single-pass standard1280 alongside FP and CPU cost.",
                    },
                ],
            },
            "tier_3_predeclared_diagnostic_stratification": {
                "inference_rule": (
                    "Estimation only: point estimates + 95% video-cluster bootstrap CIs; NO p-values computed."
                ),
                "profiles_stratified": ["standard1280", "standard640"],
                "dimensions": [
                    "time_of_day (day vs night)",
                    "scene_type (traffic_with_plates vs lookalike_zero_plate)",
                    "plate_height (<20px, 20-40px, >=40px)",
                    "layout (1_row vs 2_row)",
                ],
                "standalone_gt_crop_t4_diagnostic": (
                    "Evaluate T4 on exact GT crops of ocr_eval_eligible plates to partition total E2E errors into "
                    "missed_by_detection + detected_but_crop_shift_broke_ocr + pure_ocr_recognition_failure."
                ),
            },
        },
    }
    assert_no_nonfinite_numbers(payload)
    return payload


class RealAppCpuBackend:
    """Production one-shot CPU inference backend invoking Ultralytics D6, DetectionWorker, and OCRWorker."""

    def __init__(self, app_root: Path = APP_ROOT) -> None:
        self.app_root = Path(app_root)

    def __call__(
        self,
        records: list[dict[str, Any]],
        checkpoints: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        if not records:
            raise ValueError("Cannot run inference on empty record list")
        if str(self.app_root) not in sys.path:
            sys.path.insert(0, str(self.app_root))

        from core.image_ops import (  # type: ignore[import-not-found]
            clip_and_validate_box,
            crop_image,
            decode_image_file,
            get_integer_crop_box,
        )
        from pipeline.client import WorkerClient  # type: ignore[import-not-found]
        from ultralytics import YOLO  # type: ignore[import-not-found]

        det_py = self.app_root / ".venv-detection" / "Scripts" / "python.exe"
        ocr_py = self.app_root / ".venv-ocr" / "Scripts" / "python.exe"
        if not det_py.is_file():
            raise FileNotFoundError(f"Missing detection venv python: {det_py}")
        if not ocr_py.is_file():
            raise FileNotFoundError(f"Missing OCR venv python: {ocr_py}")

        d6_path = Path(checkpoints["D6"]["path"])
        t4_path = Path(checkpoints["T4"]["path"])

        tmp_dir = Path(tempfile.mkdtemp(prefix="street-confirmatory-crops-"))
        det_client = None
        ocr_client = None
        try:
            ultralytics_detections: dict[str, dict[str, Any]] = {}
            yolo_model = YOLO(str(d6_path))
            for run_name, imgsz in ULTRALYTICS_RUNS:
                yolo_model.predict(
                    records[0]["source_path"],
                    imgsz=imgsz,
                    conf=0.25,
                    iou=0.70,
                    max_det=300,
                    verbose=False,
                    device="cpu",
                )
                run_map: dict[str, Any] = {}
                for rec in records:
                    t0 = time.perf_counter()
                    res = yolo_model.predict(
                        rec["source_path"],
                        imgsz=imgsz,
                        conf=0.25,
                        iou=0.70,
                        max_det=300,
                        verbose=False,
                        device="cpu",
                    )[0]
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    dets = [
                        {
                            "box_clipped_xyxy": [float(v) for v in box],
                            "confidence": float(conf),
                        }
                        for box, conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())
                    ]
                    run_map[str(rec["image_id"])] = {"latency_ms": lat_ms, "detections": dets}
                ultralytics_detections[run_name] = run_map
            del yolo_model

            app_detections: dict[str, dict[str, Any]] = {}
            crop_queue: list[tuple[str, str, str]] = []  # (kind, key, npy_path)

            det_client = WorkerClient(
                self.app_root / "workers" / "detection_worker.py",
                "detection",
                str(det_py),
                ["--checkpoint", str(d6_path), "--device", "cpu"],
            )
            det_client.start(300)
            for prof in APP_PROFILES:
                det_client.send_request(
                    {
                        "image_path": records[0]["source_path"],
                        "conf": 0.25,
                        "iou": 0.70,
                        "max_det": 300,
                        "inference_profile": prof,
                    },
                    300,
                )
                prof_map: dict[str, Any] = {}
                for idx, rec in enumerate(records):
                    iid = str(rec["image_id"])
                    res = det_client.send_request(
                        {
                            "image_path": rec["source_path"],
                            "conf": 0.25,
                            "iou": 0.70,
                            "max_det": 300,
                            "inference_profile": prof,
                        },
                        300,
                    )
                    if res.get("status") != "success":
                        raise RuntimeError(f"DETECTION_WORKER_FAILED on {prof}/{iid}: {res}")
                    raw_dets = res.get("detections", [])
                    rgb = decode_image_file(rec["source_path"]) if raw_dets else None
                    out_dets: list[dict[str, Any]] = []
                    for di, d in enumerate(raw_dets):
                        ckey = f"{prof}:{iid}:d{di}"
                        npy_path = str(tmp_dir / f"{prof}__{idx:04d}__d{di:03d}.npy")
                        crop_rgb = crop_image(rgb, tuple(int(v) for v in d["crop_xyxy"]))
                        np.save(npy_path, crop_rgb, allow_pickle=False)
                        crop_queue.append(("det", ckey, npy_path))
                        out_dets.append(
                            {
                                "box_xyxy": [float(v) for v in d["box_xyxy"]],
                                "box_clipped_xyxy": [float(v) for v in d["box_clipped_xyxy"]],
                                "crop_xyxy": [int(v) for v in d["crop_xyxy"]],
                                "confidence": float(d["confidence"]),
                                "crop_key": ckey,
                            }
                        )
                    prof_map[iid] = {
                        "latency_ms": float(res["latency_ms"]),
                        "forward_nms_ms": float(res.get("forward_nms_ms", 0.0)),
                        "preprocess_ms": float(res.get("preprocess_ms", 0.0)),
                        "merge_ms": float(res.get("merge_ms", 0.0)),
                        "detections": out_dets,
                    }
                app_detections[prof] = prof_map

            det_client.shutdown()
            det_client = None

            for idx, rec in enumerate(records):
                iid = str(rec["image_id"])
                elig_objs = [
                    (gj, obj)
                    for gj, obj in enumerate(rec.get("objects", []))
                    if int(obj.get("class_id", 0)) == 0 and is_object_ocr_eligible(obj)
                ]
                if not elig_objs:
                    continue
                rgb = decode_image_file(rec["source_path"])
                h, w = rgb.shape[:2]
                for gj, obj in elig_objs:
                    oid = str(obj.get("object_id", f"g{gj}"))
                    clipped = clip_and_validate_box(obj["bbox_xyxy"], w, h)
                    if clipped is None:
                        raise ValueError(f"INVALID_GT_BBOX on {iid}:{oid}: {obj['bbox_xyxy']}")
                    gt_crop_box = get_integer_crop_box(clipped, w, h, margin_ratio=0.0)
                    gt_crop_rgb = crop_image(rgb, gt_crop_box)
                    gkey = f"{iid}:{oid}"
                    npy_path = str(tmp_dir / f"gt__{idx:04d}__{oid}.npy")
                    np.save(npy_path, gt_crop_rgb, allow_pickle=False)
                    crop_queue.append(("gt", gkey, npy_path))

            ocr_by_crop: dict[str, dict[str, Any]] = {}
            gt_ocr_by_object: dict[str, dict[str, Any]] = {}
            if crop_queue:
                ocr_client = WorkerClient(
                    self.app_root / "workers" / "ocr_worker.py",
                    "ocr",
                    str(ocr_py),
                    ["--checkpoint", str(t4_path), "--device", "cpu"],
                )
                ocr_client.start(300)
                ocr_client.send_request({"rgb_paths": [crop_queue[0][2]]}, 300)
                batch_size = 16
                for offset in range(0, len(crop_queue), batch_size):
                    chunk = crop_queue[offset : offset + batch_size]
                    chunk_paths = [entry[2] for entry in chunk]
                    res = ocr_client.send_request({"rgb_paths": chunk_paths}, 300)
                    if res.get("status") != "success" or len(res.get("items", [])) != len(chunk):
                        raise RuntimeError(f"OCR_WORKER_FAILED at offset {offset}: {res}")
                    per_crop_ms = float(res["latency_ms"]) / len(chunk)
                    for (kind, key, _), item in zip(chunk, res["items"]):
                        entry_out = {
                            "transcript": str(item.get("transcript", "")),
                            "score": float(item["score"]) if item.get("score") is not None else None,
                            "min_char_score": (
                                float(item["min_char_score"]) if item.get("min_char_score") is not None else None
                            ),
                            "per_crop_ms": per_crop_ms,
                            "repack_status": str(item.get("repack_status", "")),
                            "repack_reason": str(item.get("repack_reason", "")),
                        }
                        if kind == "det":
                            ocr_by_crop[key] = entry_out
                        else:
                            gt_ocr_by_object[key] = entry_out
                ocr_client.shutdown()
                ocr_client = None

            return {
                "ultralytics_detections": ultralytics_detections,
                "app_detections": app_detections,
                "ocr_by_crop": ocr_by_crop,
                "gt_ocr_by_object": gt_ocr_by_object,
            }
        finally:
            if det_client is not None:
                try:
                    det_client.shutdown()
                except Exception:
                    pass
            if ocr_client is not None:
                try:
                    ocr_client.shutdown()
                except Exception:
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_ci_pct(ci: list[float] | None) -> str:
    if not ci:
        return "—"
    return f"[{ci[0] * 100.0:.2f}%, {ci[1] * 100.0:.2f}%]"


def _fmt_ci_num(ci: list[float] | None, digits: int = 3) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _render_stats_report_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Báo cáo Thống kê Xác nhận Tập Test Đường phố Việt Nam Độc lập (`D6` & `D6 + T4`)",
        "",
        f"- **Mã lượt chạy (`run_id`):** `{summary['run_id']}`",
        f"- **Hoàn tất lúc (UTC):** `{summary['finished_at']}`",
        f"- **Mã niêm phong (`seal_sha256`):** `{summary['seal_sha256']}`",
        f"- **Số ảnh / Số cụm video:** `{summary['cohort']['images']}` ảnh / `{summary['cohort']['videos']}` cụm video "
        f"(seed `{summary['bootstrap']['seed']}`, `{summary['bootstrap']['resamples']}` lần cluster bootstrap)",
        f"- **Cơ cấu cảnh:** `{summary['cohort']['traffic_with_plates_images']}` ảnh giao thông có biển "
        f"+ `{summary['cohort']['lookalike_zero_plate_images']}` ảnh nền khó `0` biển có vật thể giống biển",
        f"- **Tổng hộp biển vật lý (`gt_all`) / Đủ điều kiện chấm OCR (`eligible_gt`):** "
        f"`{summary['cohort']['gt_all']}` / `{summary['cohort']['eligible_gt']}`",
        "",
        "## 1. Tầng 1 — Ước lượng Xác nhận Khâu Phát hiện (`D6`, KTC 95% Cluster Bootstrap)",
        "",
        "| Đường chạy / Cấu hình | TP / FP / FN | Precision (KTC 95%) | Recall (KTC 95%) | F1 (KTC 95%) | FP/ảnh toàn tập (KTC 95%) | FP/ảnh nền khó 0 biển (KTC 95%) | Ảnh nền khó có FP |",
        "|---|---|---|---|---|---|---|---|",
    ]

    t1 = summary["tier_1_confirmatory"]
    all_det_rows: list[tuple[str, dict[str, Any]]] = []
    for u_name, _ in ULTRALYTICS_RUNS:
        if u_name in t1["ultralytics"]:
            all_det_rows.append((u_name, t1["ultralytics"][u_name]))
    for prof in APP_PROFILES:
        if prof in t1["app_profiles"]:
            all_det_rows.append((prof, t1["app_profiles"][prof]))

    for label, item in all_det_rows:
        tot = item["totals"]
        lk = item["lookalike_zero_plate"]
        ci = item["cluster_bootstrap"]
        lines.append(
            f"| `{label}` | {tot['tp_all']} / {tot['fp']} / {tot['fn_all']} | "
            f"{_fmt_num(tot['precision'])} {_fmt_ci_num(ci['precision_ci95'])} | "
            f"{_fmt_num(tot['recall'])} {_fmt_ci_num(ci['recall_ci95'])} | "
            f"{_fmt_num(tot['f1'])} {_fmt_ci_num(ci['f1_ci95'])} | "
            f"{_fmt_num(tot['fp_per_image'])} {_fmt_ci_num(ci['fp_per_image_ci95'])} | "
            f"{_fmt_num(lk['fp_per_image'])} {_fmt_ci_num(ci['lookalike_fp_per_image_ci95'])} | "
            f"{lk['images_with_fp']}/{lk['images']} ({_fmt_pct(lk['images_with_fp_rate'])}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Tầng 1 — Toàn quy trình `D6 + T4` qua 4 Cấu hình Ứng dụng & Độ trễ CPU",
            "",
            "| Cấu hình | E2E Exact (KTC 95%) | E2E Corpus CER (KTC 95%) | E2E Macro CER (KTC 95%) | FP đẩy vào OCR/ảnh | Det TB/TV/p95 (ms) | OCR TB/TV/p95 (ms) | Tổng TB/TV/p95 (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for prof in APP_PROFILES:
        item = t1["app_profiles"][prof]
        tot = item["totals"]
        ci = item["cluster_bootstrap"]
        lat = item["latency_ms"]
        d_lat = lat["det_ms"]
        o_lat = lat["ocr_ms"] or {"mean": 0.0, "median": 0.0, "p95": 0.0}
        t_lat = lat["total_ms"]
        lines.append(
            f"| `{prof}` | {tot['e2e_exact']}/{tot['eligible_gt']} ({_fmt_pct(tot['e2e_exact_rate'])}) "
            f"{_fmt_ci_pct(ci['e2e_exact_ci95'])} | "
            f"{_fmt_pct(tot['corpus_cer'])} {_fmt_ci_pct(ci['corpus_cer_ci95'])} | "
            f"{_fmt_pct(tot['macro_cer'])} {_fmt_ci_pct(ci['macro_cer_ci95'])} | "
            f"{_fmt_num(tot['spurious_fp_to_ocr_per_image'])} | "
            f"{d_lat['mean']:.1f} / {d_lat['median']:.1f} / {d_lat['p95']:.1f} | "
            f"{o_lat['mean']:.1f} / {o_lat['median']:.1f} / {o_lat['p95']:.1f} | "
            f"{t_lat['mean']:.1f} / {t_lat['median']:.1f} / {t_lat['p95']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Tầng 2 — Kiểm định Có cặp Giữa Các Cấu hình Ứng dụng (Wilcoxon Cụm Video + Holm `m = 3`)",
            "",
            "| Cặp đối chiếu (`B - A`) | Δ Detection F1 (KTC 95%) | Wilcoxon F1 `p` gốc / `p_Holm` | Δ E2E Exact (KTC 95%) | Wilcoxon E2E `p` gốc / `p_Holm` | Δ FP/ảnh (KTC 95%) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for pair_key, p_item in summary["tier_2_paired_holm_m3"]["pairs"].items():
        diff = p_item["cluster_bootstrap"]["diff_b_minus_a"]
        hm = p_item["holm_m3"]
        lines.append(
            f"| `{pair_key}` | {_fmt_num(diff['delta_f1'])} {_fmt_ci_num(diff['delta_f1_ci95'])} | "
            f"`{hm['detection_f1_p_raw']:.4g}` / `{hm['detection_f1_p_holm']:.4g}` | "
            f"{_fmt_pct(diff['delta_e2e_exact'])} {_fmt_ci_pct(diff['delta_e2e_exact_ci95'])} | "
            f"`{hm['e2e_exact_p_raw']:.4g}` / `{hm['e2e_exact_p_holm']:.4g}` | "
            f"{_fmt_num(diff['delta_fp_per_image'])} {_fmt_ci_num(diff['delta_fp_per_image_ci95'])} |"
        )

    gt_diag = summary["tier_3_diagnostic"]["gt_crop_ocr_diagnostic"]
    gt_tot = gt_diag["totals"]
    lines.extend(
        [
            "",
            "## 4. Tầng 3 — Chẩn đoán Độc lập `T4` trên Crop Bbox GT `ocr_eval_eligible` & Phân rã Nguồn Lỗi",
            "",
            f"- **`T4` trên crop GT chuẩn:** `{gt_tot['exact']}/{gt_tot['eligible_gt']}` "
            f"(`{_fmt_pct(gt_tot['exact_rate'])}`, KTC 95% `{_fmt_ci_pct(gt_tot['exact_rate_ci95'])}`), "
            f"Corpus CER `{_fmt_pct(gt_tot['corpus_cer'])}` (`{_fmt_ci_pct(gt_tot['corpus_cer_ci95'])}`), "
            f"Macro CER `{_fmt_pct(gt_tot['macro_cer'])}` (`{_fmt_ci_pct(gt_tot['macro_cer_ci95'])}`).",
            "",
            "| Cấu hình | Tổng lỗi E2E | Bỏ sót khâu Phát hiện (`FN`) | Phát hiện được nhưng lệch khung cắt làm sai OCR | Lỗi bản thân `T4` (sai cả trên crop GT) |",
            "|---|---|---|---|---|",
        ]
    )
    for prof in APP_PROFILES:
        dc = gt_diag["error_decomposition"][prof]
        lines.append(
            f"| `{prof}` | {dc['total_e2e_errors']} | "
            f"{dc['missed_by_detection']} ({_fmt_pct(dc['share_detection_miss'])}) | "
            f"{dc['detected_but_crop_shift_broke_ocr']} ({_fmt_pct(dc['share_detection_crop_shift'])}) | "
            f"{dc['pure_ocr_recognition_failure']} ({_fmt_pct(dc['share_pure_ocr_failure'])}) |"
        )

    lines.extend(
        [
            "",
            "## 5. Tầng 3 — Phân tầng Chẩn đoán Khai trước (Chỉ KTC 95% Cluster Bootstrap, Không Chạy p-value)",
            "",
            "| Cấu hình | Chiều phân tầng | Nhóm | Ảnh / GT / Eligible | Precision (KTC 95%) | Recall (KTC 95%) | F1 (KTC 95%) | FP/ảnh (KTC 95%) | E2E Exact (KTC 95%) | E2E Corpus CER (KTC 95%) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    strata_by_prof = summary["tier_3_diagnostic"]["stratified_by_profile"]
    for prof in ("standard1280", "standard640"):
        if prof not in strata_by_prof:
            continue
        for dim_name in ("time_of_day", "scene_type", "plate_height", "layout"):
            buckets = strata_by_prof[prof].get(dim_name, {})
            for bkt_name, b_val in buckets.items():
                cnt = b_val["counts"]
                lines.append(
                    f"| `{prof}` | `{dim_name}` | `{bkt_name}` | "
                    f"{cnt['images']} / {cnt['gt_all']} / {cnt['eligible_gt']} | "
                    f"{_fmt_num(b_val['precision'])} {_fmt_ci_num(b_val['precision_ci95'])} | "
                    f"{_fmt_num(b_val['recall'])} {_fmt_ci_num(b_val['recall_ci95'])} | "
                    f"{_fmt_num(b_val['f1'])} {_fmt_ci_num(b_val['f1_ci95'])} | "
                    f"{_fmt_num(b_val['fp_per_image'])} {_fmt_ci_num(b_val['fp_per_image_ci95'])} | "
                    f"{_fmt_pct(b_val['e2e_exact'])} {_fmt_ci_pct(b_val['e2e_exact_ci95'])} | "
                    f"{_fmt_pct(b_val['corpus_cer'])} {_fmt_ci_pct(b_val['corpus_cer_ci95'])} |"
                )

    lines.append("")
    return "\n".join(lines)


def _max_abs_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a is b else math.inf
    if a is None or b is None:
        return 0.0 if (a is None and b is None) else math.inf
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, str) and isinstance(b, str):
        return 0.0 if a == b else math.inf
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return math.inf
        return max((_max_abs_numeric_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return math.inf
        return max((_max_abs_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    return math.inf


def materialize_outputs_from_raw(raw_payload: dict[str, Any], target_dir: Path) -> dict[str, Any]:
    """Pure deterministic calculation of all CSVs, `summary.json`, and `stats_report.md` from `raw_predictions.json`."""
    if raw_payload.get("schema") != RAW_SCHEMA:
        raise ValueError(f"Unexpected raw_predictions schema: {raw_payload.get('schema')!r}")

    records = list(raw_payload["records_snapshot"])
    records.sort(key=lambda r: str(r["image_id"]))
    vids_sorted = sorted({str(r["group_id"]) for r in records})

    ultra_raw = raw_payload["ultralytics_detections"]
    app_raw = raw_payload["app_detections"]
    ocr_by_crop = raw_payload["ocr_by_crop"]
    gt_ocr_by_object = raw_payload["gt_ocr_by_object"]

    scored_ultra: dict[str, dict[str, Any]] = {}
    tier1_ultra: dict[str, dict[str, Any]] = {}
    for run_name, _ in ULTRALYTICS_RUNS:
        sc = score_profile_det_and_e2e(records, ultra_raw[run_name], ocr_by_crop=None)
        boot = cluster_bootstrap_single_and_diff(vids_sorted, sc["by_video"], None, seed=SEED, n_boot=N_BOOT)
        scored_ultra[run_name] = sc
        tier1_ultra[run_name] = {
            "totals": sc["totals"],
            "traffic_with_plates": sc["traffic_with_plates"],
            "lookalike_zero_plate": sc["lookalike_zero_plate"],
            "latency_ms": sc["latency_ms"],
            "cluster_bootstrap": boot["profile_a"],
        }

    scored_app: dict[str, dict[str, Any]] = {}
    tier1_app: dict[str, dict[str, Any]] = {}
    for prof in APP_PROFILES:
        sc = score_profile_det_and_e2e(records, app_raw[prof], ocr_by_crop=ocr_by_crop)
        boot = cluster_bootstrap_single_and_diff(vids_sorted, sc["by_video"], None, seed=SEED, n_boot=N_BOOT)
        scored_app[prof] = sc
        tier1_app[prof] = {
            "totals": sc["totals"],
            "traffic_with_plates": sc["traffic_with_plates"],
            "lookalike_zero_plate": sc["lookalike_zero_plate"],
            "latency_ms": sc["latency_ms"],
            "cluster_bootstrap": boot["profile_a"],
        }

    tier2_holm = compare_app_profiles_holm_m3(vids_sorted, scored_app, seed=SEED, n_boot=N_BOOT)
    tier3_strata = {
        prof: compute_tier3_stratified_cis(vids_sorted, scored_app[prof], seed=SEED, n_boot=N_BOOT)
        for prof in ("standard1280", "standard640")
    }
    gt_diag = score_gt_crop_ocr_diagnostic(
        records,
        gt_ocr_by_object,
        e2e_results_by_profile=scored_app,
        seed=SEED,
        n_boot=N_BOOT,
    )

    ref_tot = scored_app["standard1280"]["totals"]
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "run_id": str(raw_payload["run_id"]),
        "started_at": str(raw_payload["started_at"]),
        "finished_at": str(raw_payload["finished_at"]),
        "seal_sha256": str(raw_payload["seal_sha256"]),
        "checkpoints": copy.deepcopy(raw_payload["checkpoints"]),
        "bootstrap": {"seed": SEED, "resamples": N_BOOT, "ci_percentiles": [2.5, 97.5]},
        "cohort": {
            "images": ref_tot["images"],
            "videos": len(vids_sorted),
            "video_group_ids": vids_sorted,
            "traffic_with_plates_images": scored_app["standard1280"]["traffic_with_plates"]["images"],
            "lookalike_zero_plate_images": scored_app["standard1280"]["lookalike_zero_plate"]["images"],
            "gt_all": ref_tot["gt_all"],
            "eligible_gt": ref_tot["eligible_gt"],
            "unreadable_gt": ref_tot["unreadable_gt"],
            "out_of_alphabet_gt": ref_tot["out_of_alphabet_gt"],
        },
        "tier_1_confirmatory": {
            "ultralytics": tier1_ultra,
            "app_profiles": tier1_app,
        },
        "tier_2_paired_holm_m3": tier2_holm,
        "tier_3_diagnostic": {
            "note": "Pre-declared diagnostic breakdowns report 95% video-cluster bootstrap CIs only (no p-values).",
            "stratified_by_profile": tier3_strata,
            "gt_crop_ocr_diagnostic": {
                "totals": gt_diag["totals"],
                "error_decomposition": gt_diag["error_decomposition"],
            },
        },
    }
    assert_no_nonfinite_numbers(summary)

    target_dir.mkdir(parents=True, exist_ok=True)

    det_img_rows: list[dict[str, Any]] = []
    det_vid_rows: list[dict[str, Any]] = []
    for setting_name, sc in (
        *((u_name, scored_ultra[u_name]) for u_name, _ in ULTRALYTICS_RUNS),
        *((prof, scored_app[prof]) for prof in APP_PROFILES),
    ):
        for r in sc["per_image"]:
            det_img_rows.append({"setting": setting_name, **r})
        for v in vids_sorted:
            vb = sc["by_video"][v]
            det_vid_rows.append(
                {
                    "setting": setting_name,
                    "group_id": v,
                    "images": vb["images"],
                    "gt_all": vb["tp_all"] + vb["fn_all"],
                    "tp_all": vb["tp_all"],
                    "fp": vb["fp"],
                    "fn_all": vb["fn_all"],
                    "images_with_fp": vb["images_with_fp"],
                    "eligible_gt": vb["eligible_gt"],
                    "e2e_exact": vb["e2e_exact"],
                    "lookalike_images": vb["lookalike_images"],
                    "lookalike_fp": vb["lookalike_fp"],
                    "spurious_fp_to_ocr": vb["spurious_fp_to_ocr"],
                }
            )

    e2e_plate_rows: list[dict[str, Any]] = []
    spurious_rows: list[dict[str, Any]] = []
    for prof in APP_PROFILES:
        for r in scored_app[prof]["per_eligible_plate"]:
            e2e_plate_rows.append({"profile": prof, **r})
        for r in scored_app[prof]["spurious_fp_rows"]:
            spurious_rows.append({"profile": prof, **r})

    _write_csv(
        target_dir / "det_per_image.csv",
        [
            "setting",
            "image_id",
            "group_id",
            "time_of_day",
            "scene_type",
            "has_lookalike_distractors",
            "gt_all",
            "tp_all",
            "fp",
            "fn_all",
            "eligible_gt",
            "tp_eligible",
            "e2e_exact",
            "spurious_fp_to_ocr",
            "det_ms",
            "ocr_ms",
            "total_ms",
        ],
        det_img_rows,
    )
    _write_csv(
        target_dir / "det_per_video.csv",
        [
            "setting",
            "group_id",
            "images",
            "gt_all",
            "tp_all",
            "fp",
            "fn_all",
            "images_with_fp",
            "eligible_gt",
            "e2e_exact",
            "lookalike_images",
            "lookalike_fp",
            "spurious_fp_to_ocr",
        ],
        det_vid_rows,
    )
    _write_csv(
        target_dir / "e2e_per_plate.csv",
        [
            "profile",
            "image_id",
            "group_id",
            "object_id",
            "time_of_day",
            "layout",
            "height_px",
            "height_bucket",
            "gt_text",
            "gt_len",
            "det_matched",
            "iou",
            "det_conf",
            "pred_text",
            "e2e_exact",
            "edit_distance",
            "plate_cer",
            "ocr_score",
            "repack_status",
        ],
        e2e_plate_rows,
    )
    _write_csv(
        target_dir / "e2e_spurious_fp_ocr.csv",
        [
            "profile",
            "image_id",
            "group_id",
            "scene_type",
            "time_of_day",
            "has_lookalike_distractors",
            "pred_idx",
            "box_xyxy",
            "det_conf",
            "pred_text",
            "ocr_score",
            "repack_status",
        ],
        spurious_rows,
    )
    _write_csv(
        target_dir / "gt_crop_ocr_diagnostic.csv",
        [
            "image_id",
            "group_id",
            "object_id",
            "time_of_day",
            "layout",
            "height_px",
            "height_bucket",
            "gt_text",
            "gt_len",
            "pred_text",
            "exact",
            "edit_distance",
            "plate_cer",
            "ocr_score",
            "repack_status",
        ],
        gt_diag["rows"],
    )

    _atomic_write_json(target_dir / "summary.json", summary)
    report_md = _render_stats_report_markdown(summary)
    (target_dir / "stats_report.md").write_text(report_md, encoding="utf-8")
    return summary


def _check_not_already_unlocked(access_log: Path, seal_sha256: str, resolved_root: str) -> None:
    if not access_log.is_file():
        return
    for line in access_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("event") in {"unlock_started", "completed"} and (
            entry.get("seal_sha256") == seal_sha256 or entry.get("root") == resolved_root
        ):
            raise RuntimeError(
                f"TEST_ALREADY_UNLOCKED: street_holdout_access.jsonl already records {entry.get('event')} "
                f"for run_id={entry.get('run_id')} at {entry.get('at')} (seal_sha256={entry.get('seal_sha256')})"
            )


def _append_access_log(access_log: Path, entry: dict[str, Any]) -> None:
    access_log.parent.mkdir(parents=True, exist_ok=True)
    with access_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()


def _allocate_run_dir(out_root: Path, prefix: str) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = _utc_stamp()
    candidate = out_root / f"{prefix}-{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = out_root / f"{prefix}-{stamp}-{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def run_confirmatory_suite(
    root: Path,
    out_root: Path = DEFAULT_OUT_ROOT,
    access_log: Path = DEFAULT_ACCESS_LOG,
    confirm_final: bool = False,
    recompute_dir: Path | None = None,
    backend: Callable[[list[dict[str, Any]], dict[str, dict[str, str]]], dict[str, Any]] | None = None,
    checkpoints: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Execute either read-only `--recompute-only` from `raw_predictions.json` or the one-shot test run."""
    out_root = Path(out_root)
    access_log = Path(access_log)

    if recompute_dir is not None:
        recompute_dir = Path(recompute_dir)
        raw_path = recompute_dir / "raw_predictions.json"
        if not raw_path.is_file():
            raise FileNotFoundError(f"RAW_PREDICTIONS_MISSING: {raw_path}")
        raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
        recomp_out = _allocate_run_dir(out_root, f"{recompute_dir.name}-recompute")
        recomp_summary = materialize_outputs_from_raw(raw_payload, recomp_out)

        orig_sum_path = recompute_dir / "summary.json"
        max_diff = 0.0
        exact_bytes = False
        if orig_sum_path.is_file():
            orig_summary = json.loads(orig_sum_path.read_text(encoding="utf-8"))
            max_diff = _max_abs_numeric_diff(orig_summary, recomp_summary)
            if not math.isfinite(max_diff) or max_diff != 0.0:
                raise ValueError(f"RECOMPUTE_PARITY_DRIFT: max_abs_numeric_diff={max_diff}")
            exact_bytes = (recomp_out / "summary.json").read_bytes() == orig_sum_path.read_bytes()

        _atomic_write_json(
            recomp_out / "recompute_parity.json",
            {
                "source_run_dir": str(recompute_dir.resolve()),
                "recomputed_at": _utc_now_iso(),
                "max_abs_numeric_diff": float(max_diff),
                "exact_match": bool(max_diff == 0.0 and exact_bytes),
            },
        )
        return recomp_out

    # --- Live One-Shot Confirmatory Path (5 Safety Gates) ---
    root = Path(root)
    if not confirm_final:
        raise PermissionError(
            "MISSING_FINAL_CONFIRMATION_FLAG: pass --i-understand-street-test-is-final to unlock the street test once."
        )

    seal_file = root / "seal.json"
    if not seal_file.is_file():
        raise FileNotFoundError(f"SEAL_MISSING: {seal_file}")
    prelim_seal = json.loads(seal_file.read_text(encoding="utf-8"))
    resolved_root = str(root.resolve())
    _check_not_already_unlocked(access_log, str(prelim_seal.get("seal_sha256", "")), resolved_root)

    verified_ckpts = validate_and_verify_checkpoints(checkpoints or DEFAULT_CHECKPOINTS, check_disk=True)
    seal = verify_street_test_seal(root)
    _check_not_already_unlocked(access_log, str(seal["seal_sha256"]), resolved_root)

    run_dir = _allocate_run_dir(out_root, "street-confirmatory")
    prereg = build_preregistration_payload(seal, verified_ckpts)
    prereg_path = run_dir / "preregistration.json"
    _atomic_write_json(prereg_path, prereg)
    prereg_sha = sha256_file(prereg_path)

    started_at = _utc_now_iso()
    _append_access_log(
        access_log,
        {
            "at": started_at,
            "event": "unlock_started",
            "run_id": run_dir.name,
            "root": resolved_root,
            "seal_sha256": seal["seal_sha256"],
            "preregistration_sha256": prereg_sha,
            "models": ["D6", "T4"],
        },
    )

    records: list[dict[str, Any]] = []
    for entry in seal["entries"]:
        rec = json.loads((root / entry["record_file"]).read_text(encoding="utf-8"))
        records.append(rec)
    records.sort(key=lambda r: str(r["image_id"]))

    active_backend = backend if backend is not None else RealAppCpuBackend()
    infer_out = active_backend(records, verified_ckpts)
    finished_at = _utc_now_iso()

    records_snapshot = [
        {
            "image_id": str(r["image_id"]),
            "group_id": str(r["group_id"]),
            "time_of_day": str(r["time_of_day"]),
            "has_lookalike_distractors": bool(r["has_lookalike_distractors"]),
            "width": int(r["width"]),
            "height": int(r["height"]),
            "note": str(r.get("note", "")),
            "objects": copy.deepcopy(r["objects"]),
        }
        for r in records
    ]

    raw_payload: dict[str, Any] = {
        "schema": RAW_SCHEMA,
        "run_id": run_dir.name,
        "started_at": started_at,
        "finished_at": finished_at,
        "seal_sha256": seal["seal_sha256"],
        "preregistration_sha256": prereg_sha,
        "checkpoints": verified_ckpts,
        "records_snapshot": records_snapshot,
        "ultralytics_detections": infer_out["ultralytics_detections"],
        "app_detections": infer_out["app_detections"],
        "ocr_by_crop": infer_out["ocr_by_crop"],
        "gt_ocr_by_object": infer_out["gt_ocr_by_object"],
    }
    raw_path = run_dir / "raw_predictions.json"
    _atomic_write_json(raw_path, raw_payload)

    written_summary = materialize_outputs_from_raw(raw_payload, run_dir)

    # Post-run read-only verification before closing the lock
    reloaded_raw = json.loads(raw_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="street-postcheck-") as post_tmp:
        check_summary = materialize_outputs_from_raw(reloaded_raw, Path(post_tmp))
        diff = _max_abs_numeric_diff(written_summary, check_summary)
        if not math.isfinite(diff) or diff != 0.0:
            raise RuntimeError(f"POSTCHECK_DETERMINISM_FAILED: diff={diff}")

    _append_access_log(
        access_log,
        {
            "at": _utc_now_iso(),
            "event": "completed",
            "run_id": run_dir.name,
            "root": resolved_root,
            "seal_sha256": seal["seal_sha256"],
            "raw_predictions_sha256": sha256_file(raw_path),
            "summary_sha256": sha256_file(run_dir / "summary.json"),
        },
    )
    return run_dir


def write_preregistration_preview(
    root: Path,
    preview_out: Path | None = None,
    checkpoints: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Read ONLY `seal.json` (zero image access, zero access-log mutation) and write preview JSON."""
    root = Path(root)
    seal_path = root / "seal.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"SEAL_MISSING: {seal_path}")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    verified_ckpts = validate_and_verify_checkpoints(checkpoints or DEFAULT_CHECKPOINTS, check_disk=True)
    payload = build_preregistration_payload(seal, verified_ckpts)
    payload["preview_only"] = True
    out_path = Path(preview_out) if preview_out is not None else (root / "preregistration-preview.json")
    _atomic_write_json(out_path, payload)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="One-shot confirmatory evaluation of D6 & D6 + T4 on the sealed 150-image street test."
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--access-log", type=Path, default=DEFAULT_ACCESS_LOG)
    ap.add_argument("--i-understand-street-test-is-final", dest="confirm_final", action="store_true")
    ap.add_argument("--write-preregistration-preview", action="store_true")
    ap.add_argument("--preview-out", type=Path, default=None)
    ap.add_argument("--recompute-only", type=Path, default=None)
    ap.add_argument("--d6-checkpoint", type=str, default=DEFAULT_CHECKPOINTS["D6"]["path"])
    ap.add_argument("--d6-sha256", type=str, default=DEFAULT_CHECKPOINTS["D6"]["sha256"])
    ap.add_argument("--t4-checkpoint", type=str, default=DEFAULT_CHECKPOINTS["T4"]["path"])
    ap.add_argument("--t4-sha256", type=str, default=DEFAULT_CHECKPOINTS["T4"]["sha256"])
    args = ap.parse_args(argv)

    ckpts = {
        "D6": {**DEFAULT_CHECKPOINTS["D6"], "path": args.d6_checkpoint, "sha256": args.d6_sha256},
        "T4": {**DEFAULT_CHECKPOINTS["T4"], "path": args.t4_checkpoint, "sha256": args.t4_sha256},
    }

    if args.write_preregistration_preview:
        out_p = write_preregistration_preview(args.root, preview_out=args.preview_out, checkpoints=ckpts)
        print(f"PREREGISTRATION_PREVIEW {out_p}", flush=True)
        return 0

    if args.recompute_only is not None:
        recomp_dir = run_confirmatory_suite(
            root=args.root,
            out_root=args.out_root,
            access_log=args.access_log,
            confirm_final=False,
            recompute_dir=args.recompute_only,
            backend=None,
            checkpoints=None,
        )
        parity = json.loads((recomp_dir / "recompute_parity.json").read_text(encoding="utf-8"))
        print(
            f"RECOMPUTED {recomp_dir} max_abs_numeric_diff={parity['max_abs_numeric_diff']:.2e} "
            f"exact_match={parity['exact_match']}",
            flush=True,
        )
        return 0

    run_dir = run_confirmatory_suite(
        root=args.root,
        out_root=args.out_root,
        access_log=args.access_log,
        confirm_final=bool(args.confirm_final),
        recompute_dir=None,
        backend=None,
        checkpoints=ckpts,
    )
    print(f"CONFIRMATORY_RUN_COMPLETE {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
