"""Measure a plate detector on the street evaluation set (plate-only labels).

Uses records with annotation_status == "complete" in D:\\TLCN\\street-eval-20261106-v001\\records.
Matching: one-to-one greedy by confidence, IoU >= 0.5. Reports at the app operating point
(conf 0.25, imgsz 640) by default, plus breakdowns by video, day/night (from the video list),
plate size, and label origin (human vs AI). Writes a JSON report and a CSV of every FP/FN.

Run with the app's detection venv:
  D:\\app\\.venv-detection\\Scripts\\python.exe scripts\\evaluate_street_eval_m0.py
  ...  --model D:\\path\\other.pt --imgsz 960 --tag m1
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\street-eval-results")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(preds, gts, thr=0.5):
    """preds: [(box, conf)], gts: [box]. Returns (tp_pairs, fp_idx, fn_idx)."""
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


def summarize(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    c["precision"] = round(tp / (tp + fp), 4) if tp + fp else None
    c["recall"] = round(tp / (tp + fn), 4) if tp + fn else None
    c["fp_per_image"] = round(fp / c["images"], 3) if c["images"] else None
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\app\models\detection\best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tag", default="m0")
    a = ap.parse_args(argv)
    from ultralytics import YOLO

    model = YOLO(a.model)
    vids = {}
    vl = ROOT / "youtube-video-list.json"
    if vl.is_file():
        for v in json.loads(vl.read_text(encoding="utf-8"))["videos"]:
            vids["street_yt_" + v["video_id"]] = v
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]

    groups: dict[str, dict] = {}

    def bump(key, **kw):
        g = groups.setdefault(key, {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0})
        for k, v in kw.items():
            g[k] += v

    errors = []
    for r in recs:
        res = model.predict(r["source_path"], imgsz=a.imgsz, conf=a.conf, iou=0.7, max_det=300,
                            verbose=False, device="cpu")[0]
        preds = [(b, c) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
        gts = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
        tp, fp, fn = match(preds, gts)
        v = vids.get(r["group_id"], {})
        tod = {"Ban đêm": "night", "Ban ngày": "day"}.get(v.get("time_of_day"), "unknown")
        human = any(o.get("annotation_origin") == "human_review" for o in r["objects"]) or \
            any(c.get("kind") == "human" for c in (r.get("class_checks") or {}).values())
        for key in ("all", f"video:{r['group_id']}", f"time:{tod}", f"labels:{'human' if human else 'ai'}"):
            bump(key, images=1, gt=len(gts), tp=len(tp), fp=len(fp), fn=len(fn))
        for _, gj, _ in tp:
            bump("size:" + size_bucket(gts[gj]), gt=1, tp=1)
        for gj in fn:
            bump("size:" + size_bucket(gts[gj]), gt=1, fn=1)
            errors.append({"image_id": r["image_id"], "type": "FN", "box": [round(x) for x in gts[gj]],
                           "conf": "", "time": tod, "video": r["group_id"]})
        for pi in fp:
            errors.append({"image_id": r["image_id"], "type": "FP", "box": [round(x) for x in preds[pi][0]],
                           "conf": round(preds[pi][1], 3), "time": tod, "video": r["group_id"]})

    rep = {k: summarize(v) for k, v in sorted(groups.items())}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {"model": a.model, "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
            "imgsz": a.imgsz, "conf": a.conf, "nms_iou": 0.7, "match_iou": 0.5,
            "images_complete": len(recs), "created_at": stamp,
            "note": "Most labels are AI_visual_review (human_confirmed=false); see labels:human vs labels:ai."}
    base = OUT / f"{a.tag}-imgsz{a.imgsz}-conf{int(round(a.conf*100)):03d}-{stamp}"
    Path(str(base) + ".json").write_text(json.dumps({"meta": meta, "results": rep}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    with Path(str(base) + ".errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "type", "box", "conf", "time", "video"])
        w.writeheader()
        w.writerows(errors)
    print(f"model {Path(a.model).name}  imgsz {a.imgsz}  conf {a.conf}  images {len(recs)}")
    print(f"{'group':42s} {'img':>4} {'GT':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>6} {'R':>6} {'FP/img':>6}")
    for k, v in rep.items():
        if k.startswith("video:"):
            continue
        print(f"{k:42s} {v['images']:4d} {v['gt']:4d} {v['tp']:4d} {v['fp']:4d} {v['fn']:4d} "
              f"{v['precision'] if v['precision'] is not None else '-':>6} {v['recall'] if v['recall'] is not None else '-':>6} "
              f"{v['fp_per_image'] if v['fp_per_image'] is not None else '-':>6}")
    print("saved", Path(str(base) + ".json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
