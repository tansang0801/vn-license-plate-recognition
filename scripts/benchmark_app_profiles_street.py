"""Measure the APP's own detection path (DetectionWorker, letterbox, CPU) per inference profile
on the street evaluation set: precision/recall (conf 0.25, IoU 0.5) and latency per image.

  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\benchmark_app_profiles_street.py
  ... --profiles standard640 standard1280 --tag m1 --limit 20   (quick check)

Labels: records with annotation_status == complete (mostly AI_visual_review, human_confirmed=false).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, r"D:\app")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_street_eval_m0 import match  # noqa: E402

ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\street-eval-results")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", default=["standard640", "standard960", "standard1280"])
    ap.add_argument("--checkpoint", default=r"D:\app\models\detection\best.pt")
    ap.add_argument("--tag", default="m1-app")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    from workers.detection_worker import DetectionWorker
    worker = DetectionWorker(checkpoint=a.checkpoint, device="cpu")
    status = worker.initialize()
    print("worker:", status.get("status"), status.get("device", ""), flush=True)
    if status.get("status") != "ready":
        print(status)
        return 1

    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]
    if a.limit:
        recs = recs[:a.limit]

    report = {}
    for prof in a.profiles:
        tp = fp = fn = gt_n = 0
        lat = []
        # warm-up (not timed)
        worker.handle_predict({"image_path": recs[0]["source_path"], "conf": a.conf, "iou": 0.7, "max_det": 300,
                               "inference_profile": prof})
        for r in recs:
            res = worker.handle_predict({"image_path": r["source_path"], "conf": a.conf, "iou": 0.7, "max_det": 300,
                                         "inference_profile": prof})
            preds = [(d["box_clipped_xyxy"], d["confidence"]) for d in res["detections"]]
            gts = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
            t, f, n = match(preds, gts)
            tp += len(t); fp += len(f); fn += len(n); gt_n += len(gts)
            lat.append(res["latency_ms"])
        lat_s = sorted(lat)
        report[prof] = {"images": len(recs), "gt": gt_n, "tp": tp, "fp": fp, "fn": fn,
                        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                        "fp_per_image": round(fp / len(recs), 3),
                        "latency_ms_mean": round(statistics.mean(lat), 1),
                        "latency_ms_median": round(statistics.median(lat), 1),
                        "latency_ms_p95": round(lat_s[int(0.95 * (len(lat_s) - 1))], 1)}
        print(prof, report[prof], flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {"checkpoint": a.checkpoint, "sha256": hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
            "device": "cpu", "conf": a.conf, "nms_iou": 0.7, "match_iou": 0.5, "created_at": stamp,
            "path": "D:\\app DetectionWorker.handle_predict (app letterbox preprocessing)",
            "note": "Mostly AI_visual_review labels (human_confirmed=false). Latency = worker latency_ms, "
                    "includes decode+preprocess+forward+NMS, excludes process start and model load."}
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.tag}-profiles-{stamp}.json"
    out.write_text(json.dumps({"meta": meta, "results": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
