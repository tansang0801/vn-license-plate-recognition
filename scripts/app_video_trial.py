"""Try the APP's own workers (detection + OCR) on a video: sample frames, run the same per-image
path as the app (detection profile -> source crops -> OCR), write an annotated MP4, a per-detection
CSV and a summary of plate strings. Nothing is written into D:\\app. No labels -> observation only.

  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\app_video_trial.py VIDEO --start 0 --seconds 20 --fps 5
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from pipeline.client import WorkerClient  # noqa: E402
from core.image_ops import crop_image  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--profile", default="standard960")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=r"D:\ChatGPT\TLCN-KLTN\artifacts\app-video-trial-20261127-v001")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.video).stem + f"-s{int(a.start)}-{a.profile}"
    settings = json.loads((APP / "app_config.json").read_text(encoding="utf-8"))
    det = WorkerClient(APP / "workers" / "detection_worker.py", "detection", str(APP / settings["detection"]["python"]),
                       ["--checkpoint", str(APP / settings["detection"]["checkpoint"]), "--device", "cpu"])
    ocr = WorkerClient(APP / "workers" / "ocr_worker.py", "ocr", str(APP / settings["ocr"]["python"]),
                       ["--checkpoint", str(APP / settings["ocr"]["checkpoint"]), "--device", "cpu"])
    det.start(300); ocr.start(300)
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(vfps / a.fps))
    first, last = int(a.start * vfps), int((a.start + a.seconds) * vfps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    tmp = Path(tempfile.mkdtemp(prefix="appvid-"))
    writer = None
    rows, agg = [], defaultdict(lambda: {"frames": 0, "best_ocr": 0.0, "best_det": 0.0, "first_t": None})
    t_det, t_ocr, n = [], [], 0
    for fi in range(first, last):
        ok, bgr = cap.read()
        if not ok:
            break
        if (fi - first) % step:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src = tmp / "frame.npy"; np.save(src, rgb, allow_pickle=False)
        r = det.send_request({"rgb_path": str(src), "conf": a.conf, "iou": 0.7, "max_det": 300,
                              "inference_profile": a.profile}, 300)
        t_det.append(r["latency_ms"])
        dets, paths = r["detections"], []
        for i, d in enumerate(dets):
            p = tmp / f"c{i}.npy"; np.save(p, crop_image(rgb, d["crop_xyxy"]), allow_pickle=False); paths.append(str(p))
        reads = []
        if paths:
            o = ocr.send_request({"rgb_paths": paths}, 300); reads = o["items"]; t_ocr.append(o["latency_ms"])
        t = fi / vfps
        for d, rd in zip(dets, reads):
            x1, y1, x2, y2 = [int(v) for v in d["box_clipped_xyxy"]]
            text = rd["transcript"]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(bgr, f"{text} {d['confidence']:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            rows.append({"t_sec": round(t, 2), "frame": fi, "box": [x1, y1, x2, y2], "w": x2 - x1, "det_conf": round(d["confidence"], 3),
                         "text": text, "ocr_score": round(rd["score"], 3)})
            g = agg[text]; g["frames"] += 1; g["best_ocr"] = max(g["best_ocr"], rd["score"])
            g["best_det"] = max(g["best_det"], d["confidence"]); g["first_t"] = g["first_t"] if g["first_t"] is not None else round(t, 2)
        cv2.putText(bgr, f"t={t:.1f}s  {a.profile}  {len(dets)} plates", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (bgr.shape[1], bgr.shape[0]))
        writer.write(bgr); n += 1
    writer.release(); det.shutdown(); ocr.shutdown()
    with open(out / f"{stem}-detections.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["t_sec", "frame", "box", "w", "det_conf", "text", "ocr_score"]); w.writeheader(); w.writerows(rows)
    plates = sorted(({"text": k, **v} for k, v in agg.items()), key=lambda x: -x["frames"])
    summary = {"video": a.video, "start": a.start, "seconds": a.seconds, "sample_fps": a.fps, "video_fps": vfps,
               "profile": a.profile, "conf": a.conf, "frames_processed": n, "detections": len(rows),
               "det_ms_mean": round(float(np.mean(t_det)), 1) if t_det else None,
               "ocr_ms_mean_per_frame_with_plates": round(float(np.mean(t_ocr)), 1) if t_ocr else None,
               "distinct_strings": len(plates), "plates": plates,
               "created_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
               "note": "No ground truth; strings are model outputs, not verified."}
    (out / f"{stem}-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plates"}, ensure_ascii=False))
    for p in plates[:25]:
        print(p)


if __name__ == "__main__":
    raise SystemExit(main())
