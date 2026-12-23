"""A2: end-to-end probe YOLO -> crop -> OCR vs crop from the labelled box, on full VNLP frames.

Inference only, no training, no test split (images come from the detector VALIDATION partition),
no data modified. Three stages (different venvs):
  python scripts/ocr_pipeline_probe.py sample              (any python; hashes originals, picks 500 images)
  D:\\app\\.venv-detection\\Scripts\\python.exe scripts/ocr_pipeline_probe.py detect
  D:\\app\\.venv-ocr\\Scripts\\python.exe scripts/ocr_pipeline_probe.py ocr
Outputs: artifacts/ocr-pipeline-probe-20261113/
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(r"D:\app")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "ocr-pipeline-probe-20261113"
DERIVED = Path(r"D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001")
VNLP = Path(r"D:\TLCN\detection")
FOLDERS = {"list_one_row.txt": "one_row", "list_two_row.txt": "two_rows", "list_two_rows_label_xe_may.txt": "two_rows_label_xe_may"}
N = 500
SEED = 20261113


def sample():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(DERIVED / "master_split.csv", encoding="utf-8-sig"))
            if r["partition"] == "validation" and r["dataset"] == "vnlp"]
    chosen = random.Random(SEED).sample(rows, N)
    want = {r["image_sha256"]: r for r in chosen}
    found = {}
    for lst, folder in FOLDERS.items():
        for line in open(VNLP / lst, encoding="utf-8"):
            name = line.strip().split("/")[-1]
            if not name:
                continue
            path = VNLP / folder / name
            if not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in want:
                found[digest] = (folder, name)
            if len(found) == len(want):
                break
        if len(found) == len(want):
            break
    out = []
    for digest, (folder, name) in found.items():
        r = want[digest]
        stem = Path(name).stem.split("_")
        x1, y1, x2, y2 = (int(v) for v in stem[-4:])
        out.append({"image_id": r["image_id"], "derived_image": str(DERIVED / r["image"]), "derived_label": str(DERIVED / r["label"]),
                    "origin_folder": folder, "origin_name": name, "plate": "_".join(stem[3:-4]).upper(),
                    "gt_box_xyxy": [x1, y1, x2, y2]})
    (OUT / "sample.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("chosen", len(chosen), "matched to original filenames", len(out))


def detect():
    sys.path.insert(0, str(APP))
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.tasks import DetectionModel
    from config import DETECTION_CHECKPOINT_PATH, DETECTION_COCO_SHA256, DETECTION_INITIAL_COCO_PATH
    from core.checkpoint_loader import compute_sha256, inspect_detection_checkpoint
    from core.image_ops import clip_and_validate_box, get_integer_crop_box, inverse_boxes, prepare_detection_tensor
    from workers.detection_worker import single_class_nms

    metadata, payload = inspect_detection_checkpoint(DETECTION_CHECKPOINT_PATH)
    if metadata["schema"] == "plate-training-state/1":
        assert compute_sha256(DETECTION_INITIAL_COCO_PATH) == DETECTION_COCO_SHA256
        original = YOLO(str(DETECTION_INITIAL_COCO_PATH)).model
        model = DetectionModel(original.yaml, ch=3, nc=1, verbose=False)
        model.load_state_dict(payload, strict=True)
    else:
        model = payload
        model.args = {**DEFAULT_CFG_DICT, **metadata["config"]}
        model.task = "detect"
    model.names = {0: "plate"}
    model = model.float().eval()
    items = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    (OUT / "yolo_crops").mkdir(exist_ok=True)
    (OUT / "gt_crops").mkdir(exist_ok=True)
    result = []
    for it in items:
        bgr = cv2.imread(it["derived_image"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        tensor, affine = prepare_detection_tensor(rgb, (640, 640))
        with torch.inference_mode():
            pred = model(torch.from_numpy(tensor).unsqueeze(0))
            det = single_class_nms(pred, {"prediction_confidence_floor": 0.001, "nms_iou": 0.7, "max_det": 300})[0].numpy()
        det = det[det[:, 4] >= 0.25]
        boxes = inverse_boxes(det[:, :4], affine)
        dets = []
        for box, d in zip(boxes, det):
            clipped = clip_and_validate_box(box, w, h)
            if clipped is not None:
                dets.append({"box": list(clipped), "conf": float(d[4]), "crop": list(get_integer_crop_box(clipped, w, h))})
        # crop from the labelled (filename) box, same integer-crop rule
        g = clip_and_validate_box(it["gt_box_xyxy"], w, h)
        gcrop = list(get_integer_crop_box(g, w, h)) if g is not None else None
        if gcrop:
            cv2.imwrite(str(OUT / "gt_crops" / f"{it['image_id']}.png"), bgr[gcrop[1]:gcrop[3], gcrop[0]:gcrop[2]])
        for k, d in enumerate(dets):
            c = d["crop"]
            cv2.imwrite(str(OUT / "yolo_crops" / f"{it['image_id']}_{k}.png"), bgr[c[1]:c[3], c[0]:c[2]])
        result.append({**it, "image_w": w, "image_h": h, "detections": dets, "gt_crop": gcrop})
    (OUT / "detections.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("detected on", len(result), "images; with >=1 detection:", sum(bool(r["detections"]) for r in result))


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ocr():
    sys.path.insert(0, str(APP))
    import cv2
    import numpy as np
    import torch
    from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state
    from core.image_ops import prepare_ocr_tensor
    from core.ocr_repack import config_from_checkpoint, repack_rgb
    from core.parseq_model import build_parseq_model
    from core.tokenizer import PlateTokenizer
    from vendor import ocr_dbscan_repack_runtime as rt

    metadata, state = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
    cfg = config_from_checkpoint(metadata["repack_config"])
    tok = PlateTokenizer()
    model = build_parseq_model()
    model.load_state_dict(unwrap_ocr_state(state), strict=True)
    inf = metadata.get("inference_config", {"decode_ar": True, "refine_iters": 1})
    model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
    model = model.float().eval()

    def read(path):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed, res = repack_rgb(rgb, cfg)
        t = torch.from_numpy(np.stack([prepare_ocr_tensor(processed)]))
        with torch.inference_mode():
            text, _ = tok.decode(model(tok, t).softmax(-1))
        return text[0], res.status, bgr.shape[1], bgr.shape[0]

    data = json.loads((OUT / "detections.json").read_text(encoding="utf-8"))
    rows = []
    for it in data:
        gt = it["plate"]
        row = {"image_id": it["image_id"], "plate": gt, "n_det": len(it["detections"]), "gt_w": 0, "gt_h": 0}
        gpath = OUT / "gt_crops" / f"{it['image_id']}.png"
        if gpath.is_file():
            g_text, g_status, row["gt_w"], row["gt_h"] = read(gpath)
            row.update({"pred_gtcrop": g_text, "exact_gtcrop": int(g_text == gt), "edit_gtcrop": rt.levenshtein_distance(gt, g_text),
                        "status_gtcrop": g_status})
        gb = it["gt_box_xyxy"]
        best = max(range(len(it["detections"])), key=lambda k: iou(it["detections"][k]["box"], gb), default=None)
        top = max(range(len(it["detections"])), key=lambda k: it["detections"][k]["conf"], default=None)
        row["best_iou"] = round(iou(it["detections"][best]["box"], gb), 4) if best is not None else 0.0
        row["top_conf_iou"] = round(iou(it["detections"][top]["box"], gb), 4) if top is not None else 0.0
        if top is not None:   # app behaviour: detections are all OCR'd; here use the top-confidence crop
            y_text, y_status, row["yolo_w"], row["yolo_h"] = read(OUT / "yolo_crops" / f"{it['image_id']}_{top}.png")
            row.update({"pred_yolocrop": y_text, "exact_yolocrop": int(y_text == gt), "edit_yolocrop": rt.levenshtein_distance(gt, y_text),
                        "status_yolocrop": y_status})
        rows.append(row)
    with (OUT / "pipeline_probe.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    n = len(rows)
    def s(key, sel=None):
        sel = rows if sel is None else sel
        return sum(r.get(key, 0) for r in sel)
    both = [r for r in rows if "exact_gtcrop" in r and "exact_yolocrop" in r]
    summary = {
        "n_images": n, "images_with_detection": sum(r["n_det"] > 0 for r in rows), "images_with_gt_crop": sum("exact_gtcrop" in r for r in rows),
        "detections_per_image_gt1": sum(r["n_det"] == 1 for r in rows), "images_with_extra_detections": sum(r["n_det"] > 1 for r in rows),
        "recall_iou50_best": sum(r["best_iou"] >= 0.5 for r in rows), "recall_iou75_best": sum(r["best_iou"] >= 0.75 for r in rows),
        "top_conf_iou50": sum(r["top_conf_iou"] >= 0.5 for r in rows),
        "mean_best_iou": round(sum(r["best_iou"] for r in rows) / n, 4),
        "gt_crop": {"exact": s("exact_gtcrop"), "edit": s("edit_gtcrop"), "n": sum("exact_gtcrop" in r for r in rows)},
        "yolo_crop_top_conf": {"exact": s("exact_yolocrop"), "edit": s("edit_yolocrop"), "n": sum("exact_yolocrop" in r for r in rows)},
        "paired": {"n": len(both), "gt_ok_yolo_wrong": sum(r["exact_gtcrop"] and not r["exact_yolocrop"] for r in both),
                   "gt_wrong_yolo_ok": sum((not r["exact_gtcrop"]) and r["exact_yolocrop"] for r in both),
                   "both_wrong": sum((not r["exact_gtcrop"]) and (not r["exact_yolocrop"]) for r in both)},
        "note": "images: detector validation partition (VNLP); plate strings from VNLP filenames (not human-reviewed); F inference only",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    {"sample": sample, "detect": detect, "ocr": ocr}[sys.argv[1]]()
