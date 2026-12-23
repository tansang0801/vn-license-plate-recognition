"""Read-only error review for F on archive8 validation: what image actually enters the OCR?

For every validation image: objective metrics (size, blur, overexposure, contrast, tilt from repack).
For every image F reads wrong: a contact sheet with the original crop and the repacked image
(the input of the OCR) so a human can classify the cause. No training, no test split, no data change.
Run: D:\\app\\.venv-ocr\\Scripts\\python.exe scripts/ocr_error_review.py
"""
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(r"D:\app")
sys.path.insert(0, str(APP))

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
PRED = ROOT / "artifacts" / "ocr-focused-app-runtime-20261103-001" / "predictions.csv"
OUT = ROOT / "artifacts" / "ocr-error-review-20261113"


def fit(img, h, w):
    s = min(h / img.shape[0], w / img.shape[1])
    r = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), 235, np.uint8)
    canvas[:r.shape[0], :r.shape[1]] = r
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from core.checkpoint_loader import inspect_checkpoint_state
    from core.ocr_repack import config_from_checkpoint
    from vendor import ocr_dbscan_repack_runtime as rt

    meta, _ = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
    cfg = config_from_checkpoint(meta["repack_config"])
    man = {r["image_id"]: r for r in csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig"))}
    preds = list(csv.DictReader(open(PRED, encoding="utf-8-sig")))
    rows, tiles = [], []
    for p in preds:
        m = man[p["image_id"]]
        bgr = cv2.imread(str(ARCHIVE8 / m["export_relative_path"]), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rep_bgr, res = rt.repack_plate_cc_dbscan(bgr, cfg=cfg)
        row = {"image_id": p["image_id"], "gt": p["gt"], "pred": p["prediction"], "exact": int(p["exact"]),
               "edit": int(p["edit_distance"]), "width": bgr.shape[1], "height": bgr.shape[0],
               "aspect": round(bgr.shape[1] / bgr.shape[0], 3),
               "blur_lapvar": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
               "overexposed_frac": round(float((gray >= 245).mean()), 4),
               "contrast_std": round(float(gray.std()), 1), "mean_gray": round(float(gray.mean()), 1),
               "repack_status": res.status, "repack_reason": res.reason, "tilt_deg": round(float(res.tilt_deg), 2)}
        rows.append(row)
        if not row["exact"]:
            tiles.append((row, bgr, rep_bgr))
    with (OUT / "val_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # contact sheets of the wrong ones, sorted by image order; 3 columns x 7 rows per page
    per_page, cols = 21, 3
    for page in range(0, len(tiles), per_page):
        chunk = tiles[page:page + per_page]
        cells = []
        for k, (row, bgr, rep) in enumerate(chunk, page + 1):
            left = fit(bgr, 70, 150); right = fit(rep, 70, 210)
            cell = np.full((92, 380, 3), 255, np.uint8)
            cell[:70, :150] = left; cell[:70, 154:364] = right
            cv2.putText(cell, f"#{k} gt {row['gt']} | pred {row['pred']}", (2, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 190), 1)
            cv2.putText(cell, f"{row['width']}x{row['height']}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 120, 0), 1)
            cv2.putText(cell, row["repack_status"][:12], (156, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 0, 0), 1)
            cells.append(cell)
        while len(cells) % cols:
            cells.append(np.full((92, 380, 3), 255, np.uint8))
        sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
        cv2.imwrite(str(OUT / f"wrong_page_{page // per_page + 1}.png"), sheet)
    index = [{"k": k, **{key: row[key] for key in ("image_id", "gt", "pred", "edit", "width", "height", "repack_status", "tilt_deg", "blur_lapvar", "overexposed_frac", "contrast_std")}}
             for k, (row, _, _) in enumerate(tiles, 1)]
    (OUT / "wrong_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print("val", len(rows), "wrong", len(tiles), "pages", (len(tiles) + per_page - 1) // per_page)


if __name__ == "__main__":
    main()
