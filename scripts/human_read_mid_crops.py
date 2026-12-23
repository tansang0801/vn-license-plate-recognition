"""Blind human-reading test on small validation crops (30 <= width < 45 px).

Question: if a person also misreads many of these crops, the error is a ceiling of the image information,
not a model weakness. Read-only on data; writes new files only. No training, no test split.
  python scripts/human_read_mid_crops.py prepare   -> sheets (no labels shown), answers_template.csv, key_private.csv
  python scripts/human_read_mid_crops.py score     -> compares answers.csv (filled by the reader) with the key
"""
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
PRED = ROOT / "artifacts" / "ocr-focused-app-runtime-20261103-001" / "predictions.csv"
OUT = ROOT / "artifacts" / "human-read-mid-20261115"
N, SEED, PER_PAGE = 50, 20261115, 10


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    man = {r["image_id"]: r for r in csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig"))}
    preds = {r["image_id"]: r for r in csv.DictReader(open(PRED, encoding="utf-8-sig"))}
    small = [i for i, r in man.items() if r["split"] == "validation" and 30 <= int(r["width"]) < 45 and i in preds]
    chosen = random.Random(SEED).sample(sorted(small), N)
    key, tiles = [], []
    for k, iid in enumerate(chosen, 1):
        m, p = man[iid], preds[iid]
        img = cv2.imread(str(ARCHIVE8 / m["export_relative_path"]), cv2.IMREAD_COLOR)
        scale = max(1, 130 // img.shape[0])
        big = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_CUBIC)  # display only
        cell = np.full((160, 330, 3), 255, np.uint8)
        h, w = big.shape[:2]
        h2, w2 = min(h, 140), min(w, 310)
        cell[10:10 + h2, 10:10 + w2] = big[:h2, :w2]
        cv2.putText(cell, f"#{k}", (2, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(cell)
        key.append({"k": k, "image_id": iid, "gt": p["gt"], "f_pred": p["prediction"], "f_exact": p["exact"],
                    "width": m["width"], "height": m["height"]})
    for page in range(0, N, PER_PAGE):
        cells = tiles[page:page + PER_PAGE]
        rows = [np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]
        cv2.imwrite(str(OUT / f"sheet_{page // PER_PAGE + 1}.png"), np.vstack(rows))
    with (OUT / "answers_template.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh); w.writerow(["k", "doc_duoc (gõ chuỗi biển; ghi ? cho ký tự không đọc được)", "khong_doc_duoc (1 nếu bỏ cuộc)"])
        for k in range(1, N + 1):
            w.writerow([k, "", ""])
    with (OUT / "key_private.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    print("mid validation crops (30-44 px):", len(small), "| chosen", N, "| sheets:", N // PER_PAGE)


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def score():
    key = {int(r["k"]): r for r in csv.DictReader(open(OUT / "key_private.csv", encoding="utf-8-sig"))}
    ans = {}
    for r in csv.reader(open(OUT / "answers.csv", encoding="utf-8-sig")):
        if r and r[0].isdigit():
            ans[int(r[0])] = (r[1].strip().upper().replace(" ", "") if len(r) > 1 else "", len(r) > 2 and r[2].strip() == "1")
    done = [k for k in key if k in ans and (ans[k][0] or ans[k][1])]
    h_exact = sum(ans[k][0] == key[k]["gt"] for k in done)
    h_edit = sum(lev(key[k]["gt"], ans[k][0]) for k in done)
    f_exact = sum(int(key[k]["f_exact"]) for k in done)
    f_edit = sum(lev(key[k]["gt"], key[k]["f_pred"]) for k in done)
    gave_up = sum(ans[k][1] for k in done)
    both_wrong = [k for k in done if ans[k][0] != key[k]["gt"] and not int(key[k]["f_exact"])]
    summary = {"n_scored": len(done), "human_exact": h_exact, "human_edit": h_edit, "human_gave_up": gave_up,
               "F_exact_on_same": f_exact, "F_edit_on_same": f_edit, "both_wrong": len(both_wrong),
               "human_ok_F_wrong": sum(ans[k][0] == key[k]["gt"] and not int(key[k]["f_exact"]) for k in done),
               "human_wrong_F_ok": sum(ans[k][0] != key[k]["gt"] and int(key[k]["f_exact"]) for k in done)}
    (OUT / "score.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()
