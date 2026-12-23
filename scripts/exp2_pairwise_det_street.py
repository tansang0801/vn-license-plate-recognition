"""Experiment 2: Single vs Pairwise Combined Detection (Det M0 vs Det M1 vs Det M0+M1)
on street-eval-20261106-v001 (162 complete images, 361 GT plates, plate-only labels).

Inference only on CPU using D:\\app\\.venv-detection. Tests imgsz 640 and 1280.
Compares:
  - Single M0 (conf >= 0.25)
  - Single M1 (conf >= 0.25)
  - Union + NMS (M0@0.25 + M1@0.25, iou_thr=0.55)
  - WBF Equal (w=[1,1], iou_thr=0.55, score >= 0.25)
  - WBF M1-Weighted (w=[0.35,0.65], iou_thr=0.55, score >= 0.25)
  - Consensus (both M0@0.25 and M1@0.25 match with IoU >= 0.5)
  - M1 Base + M0 High-Conf Rescue (M1@0.25 + M0@0.50, nms iou_thr=0.55)

Run:
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\exp2_pairwise_det_street.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torchvision.ops import nms

ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\pairwise-model-combination-20261214\exp2_det_street")

DET_MODELS = {
    "Det_M0": Path(r"C:\Users\PC\Downloads\model detection best\best (det-M0-bg544-20261023).pt"),
    "Det_M1": Path(r"D:\app\models\detection\best.pt"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match_preds(preds, gts, thr=0.5):
    used, tp, fp = set(), [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        best, bj = thr, -1
        for gj, g in enumerate(gts):
            if gj in used:
                continue
            v = iou(preds[pi][0], g)
            if v >= best:
                best, bj = v, gj
        if bj >= 0:
            used.add(bj)
            tp.append((pi, bj, best))
        else:
            fp.append(pi)
    fn = [j for j in range(len(gts)) if j not in used]
    return tp, fp, fn


def size_bucket(box) -> str:
    h = box[3] - box[1]
    return "small(<20px)" if h < 20 else "medium(20-40px)" if h < 40 else "large(>=40px)"


def apply_nms(preds, iou_thr=0.55):
    if not preds:
        return []
    boxes = torch.tensor([p[0] for p in preds], dtype=torch.float32)
    scores = torch.tensor([p[1] for p in preds], dtype=torch.float32)
    keep = nms(boxes, scores, iou_thr).tolist()
    return [preds[i] for i in keep]


def apply_wbf(preds_list, weights, iou_thr=0.55, score_thr=0.25):
    """Standard Weighted Boxes Fusion for single-class boxes in pixel coordinates."""
    weighted_boxes = []
    for model_idx, preds in enumerate(preds_list):
        w = weights[model_idx]
        for box, conf in preds:
            weighted_boxes.append((box, conf * w, conf, w, model_idx))
    weighted_boxes.sort(key=lambda x: -x[1])

    clusters = []  # each: {"boxes": [(box, w_conf, w)], "fused_box": [...], "models": set()}
    for box, w_conf, raw_conf, w, midx in weighted_boxes:
        best_iou, best_ci = iou_thr, -1
        for ci, cl in enumerate(clusters):
            v = iou(box, cl["fused_box"])
            if v >= best_iou:
                best_iou, best_ci = v, ci
        if best_ci < 0:
            clusters.append(
                {
                    "items": [(box, w_conf)],
                    "fused_box": list(box),
                    "models": {midx},
                }
            )
        else:
            cl = clusters[best_ci]
            cl["items"].append((box, w_conf))
            cl["models"].add(midx)
            total_w = sum(wc for _, wc in cl["items"])
            if total_w > 0:
                cl["fused_box"] = [
                    sum(b[k] * wc for b, wc in cl["items"]) / total_w for k in range(4)
                ]

    denom = sum(weights)
    out = []
    for cl in clusters:
        # WBF confidence = sum of weighted confidences / sum of all model weights
        fused_conf = sum(wc for _, wc in cl["items"]) / denom
        # Cap at 1.0 in case one model contributed two boxes in same cluster
        fused_conf = min(1.0, fused_conf)
        if fused_conf >= score_thr:
            out.append((cl["fused_box"], fused_conf))
    out.sort(key=lambda x: -x[1])
    return out


def apply_consensus(preds0, preds1, iou_thr=0.5, mode="average"):
    """Keep only boxes where M0 and M1 both agree (IoU >= iou_thr)."""
    used1 = set()
    out = []
    for b0, c0 in sorted(preds0, key=lambda x: -x[1]):
        best, bj = iou_thr, -1
        for j, (b1, c1) in enumerate(preds1):
            if j in used1:
                continue
            v = iou(b0, b1)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used1.add(bj)
            b1, c1 = preds1[bj]
            if mode == "m1_box":
                out.append((b1, (c0 + c1) / 2.0))
            else:
                w = c0 + c1
                fb = [(b0[k] * c0 + b1[k] * c1) / w for k in range(4)]
                out.append((fb, (c0 + c1) / 2.0))
    return out


def evaluate_strategy(recs, vids, preds_by_img, strategy_name, imgsz, latency_ms_mean):
    groups = {}

    def bump(key, **kw):
        g = groups.setdefault(key, {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0})
        for k, v in kw.items():
            g[k] += v

    for r, preds in zip(recs, preds_by_img):
        gts = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
        tp, fp, fn = match_preds(preds, gts, thr=0.5)
        v = vids.get(r["group_id"], {})
        tod = {"Ban đêm": "night", "Ban ngày": "day"}.get(v.get("time_of_day"), "unknown")
        for key in ("all", f"time:{tod}"):
            bump(key, images=1, gt=len(gts), tp=len(tp), fp=len(fp), fn=len(fn))
        for _, gj, _ in tp:
            bump("size:" + size_bucket(gts[gj]), gt=1, tp=1)
        for gj in fn:
            bump("size:" + size_bucket(gts[gj]), gt=1, fn=1)

    rep = {}
    for k, c in sorted(groups.items()):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * rec / (p + rec)) if (p + rec) else 0.0
        rep[k] = {
            **c,
            "precision": round(p, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fp_per_image": round(fp / c["images"], 3) if c["images"] else None,
        }
    return {
        "strategy": strategy_name,
        "imgsz": imgsz,
        "latency_ms_mean": round(latency_ms_mean, 1),
        "all": rep["all"],
        "breakdown": rep,
    }


def main() -> int:
    from ultralytics import YOLO

    vids = {}
    vl = ROOT / "youtube-video-list.json"
    if vl.is_file():
        for v in json.loads(vl.read_text(encoding="utf-8"))["videos"]:
            vids["street_yt_" + v["video_id"]] = v

    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]
    print(f"Loaded {len(recs)} complete street-eval images", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    for imgsz in (640, 1280):
        raw_preds = {}
        latencies = {}
        for mname, ckpt in DET_MODELS.items():
            model = YOLO(str(ckpt))
            img_preds = []
            lats = []
            # Warmup 2 images
            for r in recs[:2]:
                model.predict(r["source_path"], imgsz=imgsz, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu")
            for r in recs:
                t0 = time.perf_counter()
                res = model.predict(
                    r["source_path"], imgsz=imgsz, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu"
                )[0]
                lats.append((time.perf_counter() - t0) * 1000.0)
                img_preds.append(
                    [(b, float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
                )
            raw_preds[mname] = img_preds
            latencies[mname] = statistics.mean(lats)
            print(f"[imgsz={imgsz}] {mname} finished ({latencies[mname]:.1f} ms/img)", flush=True)

        m0_25 = [[(b, c) for b, c in p if c >= 0.25] for p in raw_preds["Det_M0"]]
        m1_25 = [[(b, c) for b, c in p if c >= 0.25] for p in raw_preds["Det_M1"]]
        m0_50 = [[(b, c) for b, c in p if c >= 0.50] for p in raw_preds["Det_M0"]]

        strategies = [
            ("Single Det_M0 (conf>=0.25)", m0_25, latencies["Det_M0"]),
            ("Single Det_M1 (conf>=0.25)", m1_25, latencies["Det_M1"]),
            (
                "Union+NMS (M0@0.25 + M1@0.25)",
                [apply_nms(a + b, 0.55) for a, b in zip(m0_25, m1_25)],
                latencies["Det_M0"] + latencies["Det_M1"],
            ),
            (
                "WBF Equal w=[0.5,0.5] (M0+M1)",
                [apply_wbf([a, b], [0.5, 0.5], 0.55, 0.25) for a, b in zip(raw_preds["Det_M0"], raw_preds["Det_M1"])],
                latencies["Det_M0"] + latencies["Det_M1"],
            ),
            (
                "WBF Weighted w=[0.35,0.65] (M0+M1)",
                [apply_wbf([a, b], [0.35, 0.65], 0.55, 0.25) for a, b in zip(raw_preds["Det_M0"], raw_preds["Det_M1"])],
                latencies["Det_M0"] + latencies["Det_M1"],
            ),
            (
                "Consensus (M0@0.25 & M1@0.25)",
                [apply_consensus(a, b, 0.50, mode="m1_box") for a, b in zip(m0_25, m1_25)],
                latencies["Det_M0"] + latencies["Det_M1"],
            ),
            (
                "M1@0.25 + M0@0.50 Rescue+NMS",
                [apply_nms(b + a, 0.55) for a, b in zip(m0_50, m1_25)],
                latencies["Det_M0"] + latencies["Det_M1"],
            ),
        ]

        for sname, spreds, slat in strategies:
            results.append(evaluate_strategy(recs, vids, spreds, sname, imgsz, slat))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "experiment": "Exp2 Pairwise Detection on street-eval",
        "dataset": str(ROOT),
        "images_complete": len(recs),
        "match_iou": 0.5,
        "checkpoints": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in DET_MODELS.items()},
        "created_at": stamp,
    }
    (OUT / "summary.json").write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    flat_rows = []
    for r in results:
        a = r["all"]
        bd = r["breakdown"]
        flat_rows.append(
            {
                "imgsz": r["imgsz"],
                "strategy": r["strategy"],
                "tp": a["tp"],
                "fp": a["fp"],
                "fn": a["fn"],
                "precision": a["precision"],
                "recall": a["recall"],
                "f1": a["f1"],
                "fp_per_image": a["fp_per_image"],
                "day_P": bd.get("time:day", {}).get("precision"),
                "day_R": bd.get("time:day", {}).get("recall"),
                "night_P": bd.get("time:night", {}).get("precision"),
                "night_R": bd.get("time:night", {}).get("recall"),
                "small_R": bd.get("size:small(<20px)", {}).get("recall"),
                "med_R": bd.get("size:medium(20-40px)", {}).get("recall"),
                "large_R": bd.get("size:large(>=40px)", {}).get("recall"),
                "latency_ms": r["latency_ms_mean"],
            }
        )
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0]))
        w.writeheader()
        w.writerows(flat_rows)

    print("\n=== EXP 2 SUMMARY ===", flush=True)
    for row in flat_rows:
        print(
            f"imgsz={row['imgsz']:4d} | {row['strategy']:34s} | TP={row['tp']:3d} FP={row['fp']:3d} FN={row['fn']:3d} | "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} FP/img={row['fp_per_image']:.3f} | "
            f"{row['latency_ms']}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
