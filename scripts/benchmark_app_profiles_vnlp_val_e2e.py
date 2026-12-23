"""End-to-end check of the APP's own workers (detection + OCR) per inference profile on a
seeded sample of the VNLP **validation** split (never test). Text GT = normalized_plate from
normalized_metadata.csv (structure_valid_unverified, source label), box GT = YOLO label file.

Run with the detection venv (it spawns both app workers as subprocesses, nothing written to D:\\app):
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\benchmark_app_profiles_vnlp_val_e2e.py --n 600
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from pipeline.client import WorkerClient  # noqa: E402
from core.image_ops import crop_image  # noqa: E402

PROC = Path(r"D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-processing-20261005-v001")
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\app-profile-vnlp-val-e2e-20261126-v002")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0


def norm(s):
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def lev(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]


def load_samples(n, seed):
    meta = {}
    with open(PROC / "normalized_metadata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["image_id"]] = r
    rows = []
    with open(PROC / "master_split.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "validation":
                rows.append(r)
    rows.sort(key=lambda r: r["image_id"])
    random.Random(seed).shuffle(rows)
    rows = rows[:n] if n else rows
    out = []
    for r in rows:
        m = meta[r["image_id"]]
        img = PROC / r["image"]
        with Image.open(img) as im:
            w, h = im.size
        boxes = []
        for line in (PROC / r["label"]).read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(x) for x in p[1:])
                boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
        out.append({"image_id": r["image_id"], "path": str(img), "w": w, "h": h, "gt_text": norm(m["normalized_plate"]),
                    "layout": m["relative_path"].split("/")[0], "gt_boxes": boxes})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--profiles", nargs="+", default=["standard640", "standard960", "standard1280"])
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args(argv)
    settings = json.loads((APP / "app_config.json").read_text(encoding="utf-8"))
    det = WorkerClient(APP / "workers" / "detection_worker.py", "detection", str(APP / settings["detection"]["python"]),
                       ["--checkpoint", str(APP / settings["detection"]["checkpoint"]), "--device", "cpu"])
    ocr = WorkerClient(APP / "workers" / "ocr_worker.py", "ocr", str(APP / settings["ocr"]["python"]),
                       ["--checkpoint", str(APP / settings["ocr"]["checkpoint"]), "--device", "cpu"])
    print("det:", det.start(300).get("status"), "| ocr:", ocr.start(300).get("status"), flush=True)
    samples = load_samples(a.n, a.seed)
    sizes = {}
    for s in samples:
        sizes[f"{s['w']}x{s['h']}"] = sizes.get(f"{s['w']}x{s['h']}", 0) + 1
    print("samples", len(samples), "sizes", sizes, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="appprof-"))
    per_image = []
    summary = {}
    for prof in a.profiles:
        tp = fp = fn = 0
        ious, cers, lat = [], [], []
        e2e_ok = 0
        for k, s in enumerate(samples):
            res = det.send_request({"image_path": s["path"], "conf": a.conf, "iou": 0.7, "max_det": 300,
                                    "inference_profile": prof}, 300)
            dets = res["detections"]
            lat.append(res["latency_ms"])
            rgb = np.asarray(Image.open(s["path"]).convert("RGB"))
            paths = []
            for i, d in enumerate(dets):
                p = tmp / f"{prof}-{k}-{i}.npy"
                np.save(p, crop_image(rgb, d["crop_xyxy"]), allow_pickle=False)
                paths.append(str(p))
            reads = ocr.send_request({"rgb_paths": paths}, 300)["items"] if paths else []
            used = set()
            for g in s["gt_boxes"]:
                best, bi = 0.0, -1
                for i, d in enumerate(dets):
                    if i in used:
                        continue
                    v = iou(g, d["box_clipped_xyxy"])
                    if v > best:
                        best, bi = v, i
                if best >= 0.5:
                    tp += 1
                    used.add(bi)
                    ious.append(best)
                    text = norm(reads[bi]["transcript"])
                    c = lev(text, s["gt_text"]) / max(1, len(s["gt_text"]))
                    cers.append(c)
                    ok = text == s["gt_text"]
                    e2e_ok += ok
                    d = dets[bi]
                    per_image.append({"profile": prof, "image_id": s["image_id"], "layout": s["layout"], "w": s["w"], "h": s["h"],
                                      "gt": s["gt_text"], "pred": text, "ok": int(ok), "iou": round(best, 4),
                                      "det_conf": round(d["confidence"], 4),
                                      "crop_wh": f"{d['crop_xyxy'][2]-d['crop_xyxy'][0]}x{d['crop_xyxy'][3]-d['crop_xyxy'][1]}",
                                      "n_det": len(dets)})
                else:
                    fn += 1
                    per_image.append({"profile": prof, "image_id": s["image_id"], "layout": s["layout"], "w": s["w"], "h": s["h"],
                                      "gt": s["gt_text"], "pred": "", "ok": 0, "iou": round(best, 4), "det_conf": "",
                                      "crop_wh": "", "n_det": len(dets)})
                    cers.append(1.0)
            fp += len(dets) - len(used)
            for p in paths:
                Path(p).unlink(missing_ok=True)
            if (k+1) % 100 == 0:
                print(prof, k+1, "e2e_ok", e2e_ok, flush=True)
        gt = tp + fn
        summary[prof] = {"images": len(samples), "gt": gt, "tp": tp, "fp": fp, "fn": fn,
                         "recall": round(tp/gt, 4), "precision": round(tp/max(1, tp+fp), 4),
                         "fp_per_image": round(fp/len(samples), 4),
                         "mean_iou_matched": round(statistics.mean(ious), 4) if ious else None,
                         "e2e_exact": e2e_ok, "e2e_exact_rate": round(e2e_ok/gt, 4),
                         "e2e_cer_mean": round(statistics.mean(cers), 4),
                         "det_latency_ms_mean": round(statistics.mean(lat), 1)}
        print(prof, summary[prof], flush=True)
    det.shutdown(); ocr.shutdown()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {"split": "VNLP validation (seeded sample)", "seed": a.seed, "n": len(samples), "conf": a.conf, "nms_iou": 0.7,
            "match_iou": 0.5, "detector": settings["detection"]["checkpoint"], "ocr": settings["ocr"]["checkpoint"],
            "image_sizes": sizes, "text_gt": "normalized_plate (source label, structure_valid_unverified)",
            "path": "D:\\app workers (detection_worker + ocr_worker) via WorkerClient, CPU", "created_at": stamp}
    (OUT / f"summary-{stamp}.json").write_text(json.dumps({"meta": meta, "results": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / f"per-plate-{stamp}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0]))
        w.writeheader(); w.writerows(per_image)
    print("written", OUT, stamp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
