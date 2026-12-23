"""Model suggestions + review views for the 6-class queue (reference only).

Runs with the app's detection venv (Ultralytics 8.3.241, CPU):

  D:\\app\\.venv-detection\\Scripts\\python.exe scripts\\suggest_multiclass_boxes.py

* Vietnamese images: COCO yolo11s proposes car / motorcycle / truck / bus.
* BDD images: the app plate model (M0) proposes plates.
Suggestions are written to <queue>/ai-review-20261106-v001/suggestions/<id>.json and
never into the records. Each image also gets a view JPEG: existing boxes solid
("E<object_id>"), suggestions dashed ("S<n>"), plus zoomed crops of plate
suggestions so small plates can be judged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

QUEUE = Path(r"D:\TLCN\hard-cases\multiclass-detection-20261104-v001")
COCO = Path(r"D:\app\reference\pretrained\yolo11s_coco_initial.pt")
PLATE = Path(r"D:\app\models\detection\best.pt")
COCO_TO_OURS = {2: 1, 3: 2, 7: 3, 5: 4}  # car, motorcycle, truck, bus
NAMES = {0: "plate", 1: "car", 2: "motorcycle", 3: "truck", 4: "bus", 5: "traffic_sign"}
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#0fb5c9"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def predict(model, path, imgsz, conf, classes=None):
    r = model.predict(str(path), imgsz=imgsz, conf=conf, iou=0.7, max_det=300,
                      classes=classes, verbose=False, device="cpu")[0]
    out = []
    for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        out.append({"cls": int(c), "conf": round(float(s), 3), "bbox_xyxy": [round(v, 1) for v in b]})
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms(cands, thr):
    keep = []
    for c in sorted(cands, key=lambda x: -x["conf"]):
        if all(iou(c["bbox_xyxy"], k["bbox_xyxy"]) < thr for k in keep):
            keep.append(c)
    return keep


def dashed_rect(d, box, color, width, dash=8):
    x1, y1, x2, y2 = box
    for (ax, ay, bx, by) in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        length = max(abs(bx - ax), abs(by - ay))
        n = max(1, int(length // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                   fill=color, width=width)


def render(rec, sugg, out_path, font):
    im = Image.open(rec["source_path"]).convert("RGB")
    scale = min(1.0, 1400 / max(im.size))
    view = im.resize((round(im.width * scale), round(im.height * scale))) if scale < 1 else im.copy()
    d = ImageDraw.Draw(view)
    lw = 2
    for o in rec["objects"]:
        b = [v * scale for v in o["bbox_xyxy"]]
        d.rectangle(b, outline=COLORS[o["class_id"]], width=lw)
        d.text((b[0] + 2, max(0, b[1] - 13)), f"E{o['object_id']}", fill=COLORS[o["class_id"]], font=font)
    for i, s in enumerate(sugg):
        b = [v * scale for v in s["bbox_xyxy"]]
        dashed_rect(d, b, COLORS[s["class_id"]], lw)
        d.text((b[0] + 2, b[3] + 1), f"S{i}", fill="#ffff00", font=font)
    crops = [(i, s) for i, s in enumerate(sugg) if s["class_id"] == 0]
    if crops:
        tiles = []
        T = 160
        for i, s in crops[:20]:
            x1, y1, x2, y2 = s["bbox_xyxy"]
            w, h = x2 - x1, y2 - y1
            m = max(w, h) * 1.2
            c = im.crop((int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(im.width, x2 + m)), int(min(im.height, y2 + m))))
            z = (T - 10) / max(c.size)
            c = c.resize((max(1, round(c.width * z)), max(1, round(c.height * z))))
            t = Image.new("RGB", (T, T + 15), "white")
            t.paste(c, (5, 15))
            # mark the suggested box inside the zoomed crop
            ox, oy = max(0, x1 - m), max(0, y1 - m)
            ImageDraw.Draw(t).rectangle([5 + (x1 - ox) * z, 15 + (y1 - oy) * z, 5 + (x2 - ox) * z, 15 + (y2 - oy) * z],
                                        outline="#ffff00", width=1)
            ImageDraw.Draw(t).text((5, 1), f"S{i} {s['conf']}", fill="black", font=font)
            tiles.append(t)
        per = max(1, view.width // T)
        rows = (len(tiles) + per - 1) // per
        strip = Image.new("RGB", (view.width, (T + 15) * rows), "white")
        for k, t in enumerate(tiles):
            strip.paste(t, ((k % per) * T, (k // per) * (T + 15)))
        canvas = Image.new("RGB", (view.width, view.height + strip.height), "white")
        canvas.paste(view, (0, 0))
        canvas.paste(strip, (0, view.height))
        view = canvas
    view.save(out_path, quality=88)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out-name", default="ai-review-20261106-v001")
    ap.add_argument("--plate-all", action="store_true", help="plate suggestions (M0) for every image")
    ap.add_argument("--no-views", action="store_true")
    args = ap.parse_args(argv)
    from ultralytics import YOLO
    q = Path(args.queue)
    out = q / args.out_name
    (out / "suggestions").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    coco, plate = YOLO(str(COCO)), YOLO(str(PLATE))
    receipt = {"coco_model": str(COCO), "coco_sha256": sha256(COCO),
               "plate_model": str(PLATE), "plate_sha256": sha256(PLATE),
               "coco": {"imgsz": 1280, "conf": 0.25, "classes": sorted(COCO_TO_OURS)},
               "plate": {"imgsz": [960, 1280], "conf": 0.05, "merge_nms_iou": 0.5, "max_per_image": 20, "applies_to": "all images" if args.plate_all else "bdd only"},
               "note": "Suggestions are reference only (annotation_origin model_suggestion); not ground truth."}
    font = ImageFont.load_default()
    ids = sorted(p.stem for p in (q / "records").glob("*.json"))
    if args.only:
        ids = [i for i in ids if i in set(args.only)]
    for n, iid in enumerate(ids, 1):
        rec = json.loads((q / "records" / f"{iid}.json").read_text(encoding="utf-8"))
        sugg = []
        if args.plate_all or rec["source_dataset"].startswith("bdd"):
            # low threshold + two input sizes for recall; the reviewer rejects false ones
            cands = predict(plate, rec["source_path"], 960, 0.05) + predict(plate, rec["source_path"], 1280, 0.05)
            for p in nms(cands, 0.5)[:20]:
                sugg.append({"class_id": 0, "conf": p["conf"], "bbox_xyxy": p["bbox_xyxy"], "model": "M0"})
        else:
            for p in predict(coco, rec["source_path"], 1280, 0.25, sorted(COCO_TO_OURS)):
                sugg.append({"class_id": COCO_TO_OURS[p["cls"]], "conf": p["conf"],
                             "bbox_xyxy": p["bbox_xyxy"], "model": "yolo11s_coco"})
        (out / "suggestions" / f"{iid}.json").write_text(json.dumps(
            {"image_id": iid, "suggestions": sugg}, ensure_ascii=False, indent=1), encoding="utf-8")
        if not args.no_views:
            render(rec, sugg, out / "views" / f"{iid}.jpg", font)
        if n % 25 == 0:
            print(n, "/", len(ids), flush=True)
    (out / "suggestion-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("done", len(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
