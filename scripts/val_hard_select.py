"""B (val_hard) step 2: pick ~250 hard YOLO crops from the pool and make blind sheets for human labelling.

Hardness is OBJECTIVE (crop width, tilt measured by the repack step) - never chosen by whether F reads it right.
Excludes crops near-duplicate (dHash) to any archive8 image (train/val/test). Reads data only; writes new files.
  D:\\app\\.venv-ocr\\Scripts\\python.exe scripts/val_hard_select.py prepare
  python scripts/val_hard_select.py score <model-csv>   (later; compares answers.csv with key / model predictions)
Output: artifacts/val-hard-20261115/ (sheets, answers_template.csv, key_private.csv = VNLP filename strings, NOT human reviewed)
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "artifacts" / "val-hard-pool-20261115"
OUT = ROOT / "artifacts" / "val-hard-20261115"
ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
SEED, PER_PAGE = 20261115, 10
QUOTA = {"small_lt45": 100, "tilt_ge6": 100, "small_45_70": 50}


def dhash(img, n=8):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (s[:, 1:] > s[:, :-1]).flatten()), 2)


def prepare():
    from core.checkpoint_loader import inspect_checkpoint_state
    from core.ocr_repack import config_from_checkpoint
    from vendor import ocr_dbscan_repack_runtime as rt

    OUT.mkdir(parents=True, exist_ok=True)
    meta, _ = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
    cfg = config_from_checkpoint(meta["repack_config"])
    man = list(csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig")))
    a8 = []
    for r in man:
        im = cv2.imread(str(ARCHIVE8 / r["export_relative_path"]), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            a8.append(dhash(im))
    a8 = np.array(a8, dtype=np.uint64)
    print("archive8 hashes", len(a8))

    def near_dup(h):
        x = a8 ^ np.uint64(h)
        return int(min(bin(int(v)).count("1") for v in x)) <= 4

    data = json.loads((POOL / "detections.json").read_text(encoding="utf-8"))
    cands, dup = [], 0
    for it in data:
        if not it["detections"]:
            continue
        top = max(range(len(it["detections"])), key=lambda k: it["detections"][k]["conf"])
        path = POOL / "yolo_crops" / f"{it['image_id']}_{top}.png"
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if near_dup(dhash(bgr)):
            dup += 1
            continue
        _, res = rt.repack_plate_cc_dbscan(bgr, cfg=cfg)
        cands.append({"image_id": it["image_id"], "crop": str(path), "plate": it["plate"], "w": bgr.shape[1], "h": bgr.shape[0],
                      "tilt": float(res.tilt_deg), "status": res.status, "conf": it["detections"][top]["conf"]})
    print("candidates", len(cands), "near-duplicates of archive8 removed", dup)

    rng = random.Random(SEED)
    rng.shuffle(cands)
    chosen, used = [], set()
    groups = {"small_lt45": lambda c: c["w"] < 45,
              "tilt_ge6": lambda c: abs(c["tilt"]) >= 6,
              "small_45_70": lambda c: 45 <= c["w"] < 70}
    counts = {}
    for g, pred in groups.items():
        n = 0
        for c in cands:
            if n >= QUOTA[g]:
                break
            if c["image_id"] not in used and pred(c):
                c["stratum"] = g
                chosen.append(c); used.add(c["image_id"]); n += 1
        counts[g] = (n, sum(pred(c) for c in cands))
    print("chosen per stratum (chosen, available):", counts, "total", len(chosen))
    rng.shuffle(chosen)

    tiles = []
    for k, c in enumerate(chosen, 1):
        c["k"] = k
        img = cv2.imread(c["crop"], cv2.IMREAD_COLOR)
        scale = max(1.0, min(130 / img.shape[0], 310 / img.shape[1]))
        big = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)  # display only
        cell = np.full((160, 330, 3), 255, np.uint8)
        h2, w2 = min(big.shape[0], 140), min(big.shape[1], 310)
        cell[10:10 + h2, 10:10 + w2] = big[:h2, :w2]
        cv2.putText(cell, f"#{k}", (2, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(cell)
    pages = (len(tiles) + PER_PAGE - 1) // PER_PAGE
    for pg in range(pages):
        cells = tiles[pg * PER_PAGE:(pg + 1) * PER_PAGE]
        while len(cells) % 2:
            cells.append(np.full((160, 330, 3), 255, np.uint8))
        cv2.imwrite(str(OUT / f"sheet_{pg + 1:02d}.png"), np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]))
    with (OUT / "answers_template.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh); w.writerow(["k", "doc_duoc (gõ chuỗi biển; ? cho ký tự không đọc được)", "khong_doc_duoc (1 nếu bỏ cuộc)"])
        for k in range(1, len(chosen) + 1):
            w.writerow([k, "", ""])
    with (OUT / "key_private.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["k", "image_id", "plate", "crop", "w", "h", "tilt", "status", "conf", "stratum"], extrasaction="ignore")
        w.writeheader(); w.writerows(sorted(chosen, key=lambda c: c["k"]))
    print("sheets", pages, "->", OUT)


if __name__ == "__main__":
    {"prepare": prepare}[sys.argv[1]]()
