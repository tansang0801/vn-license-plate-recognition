"""Read-only audit: can VNLP plate crops (+ filename plate strings) serve as OCR data?

Does NOT train, download, or modify any source. Crops are written to a new artifacts folder.
Run with D:\\app\\.venv-ocr\\Scripts\\python.exe (CPU inference of the existing F checkpoint, read-only use of D:\\app).
Usage: python scripts/vnlp_ocr_audit.py [--n 1000] [--seed 20261111]
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(r"D:\app")
sys.path.insert(0, str(APP))

import cv2
import numpy as np

VNLP = Path(r"D:\TLCN\detection")
ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "vnlp-ocr-audit-20261111"
LISTS = {"one_row": "list_one_row.txt", "two_row": "list_two_row.txt", "two_row_moto": "list_two_rows_label_xe_may.txt"}


def parse_name(name):
    parts = Path(name).stem.split("_")
    if len(parts) < 8:
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in parts[-4:])
    except ValueError:
        return None
    return {"plate": "_".join(parts[3:-4]), "box": (x1, y1, x2, y2)}


def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (small[:, 1:] > small[:, :-1]).flatten()), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops").mkdir(exist_ok=True)

    pool = {}
    for subset, fname in LISTS.items():
        names = [line.strip().split("/")[-1] for line in open(VNLP / fname, encoding="utf-8") if line.strip()]
        pool[subset] = names
    rng = random.Random(args.seed)
    per = {"one_row": args.n * 2 // 5, "two_row": args.n * 2 // 5, "two_row_moto": args.n - 2 * (args.n * 2 // 5)}
    sample = []
    for subset, names in pool.items():
        for name in rng.sample(names, per[subset]):
            sample.append((subset, name))

    # ---- locate image files, crop, validate box convention
    folder = {"one_row": "one_row", "two_row": "two_rows", "two_row_moto": "two_rows_label_xe_may"}
    rows, box_notes = [], Counter()
    for subset, name in sample:
        meta = parse_name(name)
        path = VNLP / folder[subset] / name
        if meta is None or not path.is_file():
            box_notes["unparsable_or_missing"] += 1
            continue
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            box_notes["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = meta["box"]
        # readme says (x, y, w, h); examples only fit (x1, y1, x2, y2). Count both interpretations.
        xyxy_ok = 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        xywh_ok = 0 <= x1 and 0 <= y1 and x1 + x2 <= w and y1 + y2 <= h and x2 > 0 and y2 > 0
        box_notes["xyxy_valid"] += int(xyxy_ok)
        box_notes["xywh_valid"] += int(xywh_ok)
        if not xyxy_ok:
            box_notes["xyxy_invalid"] += 1
            continue
        crop = img[y1:y2, x1:x2]
        cid = Path(name).stem
        cv2.imwrite(str(OUT / "crops" / f"{cid}.png"), crop)  # lossless copy of the crop
        rows.append({"id": cid, "subset": subset, "plate_raw": meta["plate"], "src_w": w, "src_h": h,
                     "crop_w": x2 - x1, "crop_h": y2 - y1})
    print("sampled", len(sample), "cropped", len(rows), dict(box_notes))

    # ---- inference with F (read-only use of the app code)
    import torch
    from config import OCR_ALPHABET
    from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state
    from core.image_ops import prepare_ocr_tensor
    from core.ocr_repack import config_from_checkpoint, repack_rgb
    from core.parseq_model import build_parseq_model
    from core.tokenizer import PlateTokenizer
    from vendor import ocr_dbscan_repack_runtime as rt

    ckpt = APP / "models" / "ocr" / "best.pt"
    metadata, state = inspect_checkpoint_state(ckpt, "ocr")
    cfg = config_from_checkpoint(metadata["repack_config"])
    tokenizer = PlateTokenizer()
    model = build_parseq_model()
    model.load_state_dict(unwrap_ocr_state(state), strict=True)
    inf = metadata.get("inference_config", {"decode_ar": True, "refine_iters": 1})
    model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
    model = model.float().eval()
    alphabet = set(OCR_ALPHABET)

    started = time.perf_counter()
    for r in rows:
        bgr = cv2.imread(str(OUT / "crops" / f"{r['id']}.png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed, repack = repack_rgb(rgb, cfg)
        tensor = torch.from_numpy(np.stack([prepare_ocr_tensor(processed)]))
        with torch.inference_mode():
            probs = model(tokenizer, tensor).softmax(-1)
            pred, _ = tokenizer.decode(probs)
        gt = "".join(ch for ch in r["plate_raw"].upper() if not ch.isspace())
        r.update({"gt": gt, "pred": pred[0], "exact": int(pred[0] == gt),
                  "edit": rt.levenshtein_distance(gt, pred[0]), "gt_len": len(gt),
                  "gt_out_of_alphabet": int(any(ch not in alphabet for ch in gt)),
                  "repack_status": repack.status, "repack_reason": repack.reason,
                  "tilt_deg": float(repack.tilt_deg)})
    print(f"inference {len(rows)} crops in {time.perf_counter() - started:.0f}s (CPU)")

    # ---- near-duplicate check vs archive8 (dHash, all splits) + exact string overlap
    a8 = list(csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig")))
    a8_hash = {}
    missing = 0
    for m in a8:
        p = ARCHIVE8 / m["export_relative_path"]
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
        if im is None:
            missing += 1
            continue
        a8_hash[m["image_id"]] = (dhash(im), m["split"])
    hashes = np.array([v[0] for v in a8_hash.values()], dtype=object)
    splits = [v[1] for v in a8_hash.values()]
    a8_text = {}
    for m in a8:
        a8_text.setdefault("".join(ch for ch in m["text"].upper() if not ch.isspace()), set()).add(m["split"])
    near = {"train": 0, "validation": 0, "test": 0}
    str_overlap = 0
    for r in rows:
        g = cv2.imread(str(OUT / "crops" / f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
        d = dhash(g)
        hit = {splits[i] for i, hv in enumerate(hashes) if bin(d ^ hv).count("1") <= 4}
        r["near_dup_archive8"] = ",".join(sorted(hit))
        for sp in hit:
            near[sp] += 1
        r["string_in_archive8"] = ",".join(sorted(a8_text.get(r["gt"], [])))
        str_overlap += int(bool(r["string_in_archive8"]))

    # ---- summary
    def stats(vals):
        return {"min": min(vals), "median": statistics.median(vals), "max": max(vals)} if vals else {}

    def group(key):
        out = {}
        for k in sorted({r[key] for r in rows}):
            sel = [r for r in rows if r[key] == k]
            out[k] = {"n": len(sel), "exact": sum(r["exact"] for r in sel),
                      "exact_rate": round(sum(r["exact"] for r in sel) / len(sel), 4),
                      "edit_total": sum(r["edit"] for r in sel),
                      "cer": round(sum(r["edit"] for r in sel) / max(1, sum(r["gt_len"] for r in sel)), 4)}
        return out

    for r in rows:
        t = abs(r["tilt_deg"])
        r["tilt_bucket"] = "no_estimate" if r["repack_status"] == "fallback_original" and t == 0 else (
            "0-5" if t < 5 else "5-10" if t < 10 else "10-14" if t < 14 else ">=14")
    a8_w = [int(m["width"]) for m in a8 if m["split"] == "train"]
    summary = {
        "n_sample": len(sample), "n_cropped": len(rows), "seed": args.seed, "box_convention_counts": dict(box_notes),
        "crop_width": stats([r["crop_w"] for r in rows]), "crop_height": stats([r["crop_h"] for r in rows]),
        "archive8_train_crop_width": stats(a8_w),
        "F_on_sample": {"n": len(rows), "exact": sum(r["exact"] for r in rows),
                        "exact_rate": round(sum(r["exact"] for r in rows) / len(rows), 4),
                        "edit_total": sum(r["edit"] for r in rows),
                        "cer": round(sum(r["edit"] for r in rows) / sum(r["gt_len"] for r in rows), 4)},
        "by_subset": group("subset"), "by_repack_status": group("repack_status"), "by_tilt_bucket": group("tilt_bucket"),
        "labels_out_of_alphabet": sum(r["gt_out_of_alphabet"] for r in rows),
        "near_dup_archive8_dhash_le4": near, "archive8_images_unreadable": missing,
        "string_overlap_with_archive8": str_overlap,
        "note": "Labels come from VNLP filenames (not human-reviewed). F inference only; no training; test not used.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "sample_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
