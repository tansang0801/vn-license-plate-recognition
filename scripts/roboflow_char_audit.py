"""Read-only audit of two Roboflow YOLO per-character plate datasets (no copy, no train, no download).

Reconstructs a plate string from character boxes and compares the two datasets with each other
and with archive8. Output: artifacts/roboflow-char-audit-20261111/summary.json
"""
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
DL = Path(r"C:\Users\PC\Downloads")
SETS = {"vn_ocr_plate": DL / "Viet Nam OCR plate.v1i.yolov11", "my_first_project": DL / "My First Project.v1i.yolov11"}
ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
OUT = Path(__file__).resolve().parents[1] / "artifacts" / "roboflow-char-audit-20261111"
PLATE_RE = re.compile(r"^\d{2}[A-Z]{1,2}\d{4,6}$")


def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (small[:, 1:] > small[:, :-1]).flatten()), 2)


def read_labels(path):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 5:
            boxes.append((int(p[0]), *map(float, p[1:5])))
    return boxes


def rebuild(boxes, names):
    """Return (string, n_rows). Two rows if vertical spread exceeds 0.6 median char height."""
    if not boxes:
        return "", 0
    cy = np.array([b[2] for b in boxes]); hh = np.array([b[4] for b in boxes])
    if cy.max() - cy.min() > 0.6 * float(np.median(hh)):
        mid = (cy.max() + cy.min()) / 2
        top = sorted([b for b in boxes if b[2] <= mid], key=lambda b: b[1])
        bot = sorted([b for b in boxes if b[2] > mid], key=lambda b: b[1])
        return "".join(names[b[0]] for b in top + bot), 2
    return "".join(names[b[0]] for b in sorted(boxes, key=lambda b: b[1])), 1


def load_names(root):
    text = (root / "data.yaml").read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("names:"))
    return eval(line.split(":", 1)[1].strip())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a8 = list(csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig")))
    a8_text = {}
    for m in a8:
        a8_text.setdefault("".join(ch for ch in m["text"].upper() if not ch.isspace()), set()).add(m["split"])
    a8_hash = []
    for m in a8:
        p = ARCHIVE8 / m["export_relative_path"]
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
        if im is not None:
            a8_hash.append((dhash(im), m["split"]))
    a8_h = [h for h, _ in a8_hash]; a8_s = [s for _, s in a8_hash]

    result, per_image = {}, {}
    for key, root in SETS.items():
        names = load_names(root)
        rows = []
        for split in ("train", "valid"):
            for img_path in sorted((root / split / "images").iterdir()):
                lab = root / split / "labels" / (img_path.stem + ".txt")
                boxes = read_labels(lab) if lab.is_file() else []
                im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                text, nrows = rebuild(boxes, names)
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                rows.append({"split": split, "file": img_path.name, "w": im.shape[1], "h": im.shape[0],
                             "n_boxes": len(boxes), "n_rows": nrows, "text": text,
                             "valid_format": int(bool(PLATE_RE.match(text))), "dhash": dhash(gray),
                             "sha": hashlib.sha256(img_path.read_bytes()).hexdigest()})
        per_image[key] = rows
        near = Counter(); str_ov = Counter()
        for r in rows:
            for sp in {a8_s[i] for i, h in enumerate(a8_h) if bin(r["dhash"] ^ h).count("1") <= 4}:
                near[sp] += 1
            for sp in a8_text.get(r["text"], []):
                str_ov[sp] += 1
        result[key] = {
            "images": len(rows), "by_split": dict(Counter(r["split"] for r in rows)),
            "image_width": {"min": min(r["w"] for r in rows), "median": statistics.median(r["w"] for r in rows), "max": max(r["w"] for r in rows)},
            "image_height": {"min": min(r["h"] for r in rows), "median": statistics.median(r["h"] for r in rows), "max": max(r["h"] for r in rows)},
            "boxes_per_image": {"min": min(r["n_boxes"] for r in rows), "median": statistics.median(r["n_boxes"] for r in rows), "max": max(r["n_boxes"] for r in rows)},
            "no_boxes": sum(r["n_boxes"] == 0 for r in rows), "rows_split": dict(Counter(r["n_rows"] for r in rows)),
            "rebuilt_valid_format": sum(r["valid_format"] for r in rows), "unique_strings": len({r["text"] for r in rows}),
            "string_overlap_archive8_images": dict(str_ov), "near_dup_archive8_dhash_le4": dict(near),
            "class_names": names, "sample_strings": [r["text"] for r in rows[:12]]}

    a, b = per_image["vn_ocr_plate"], per_image["my_first_project"]
    sha_a = {r["sha"] for r in a}; sha_b = {r["sha"] for r in b}
    hash_a = {r["dhash"] for r in a}; hash_b = {r["dhash"] for r in b}
    result["cross"] = {"identical_files": len(sha_a & sha_b), "identical_dhash": len(hash_a & hash_b),
                       "split_leak_within_vn_ocr_plate": len({r["sha"] for r in a if r["split"] == "train"} & {r["sha"] for r in a if r["split"] == "valid"}),
                       "split_leak_within_my_first_project": len({r["sha"] for r in b if r["split"] == "train"} & {r["sha"] for r in b if r["split"] == "valid"})}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in per_image:
        with (OUT / f"{key}_rebuilt.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            rows = [{k: v for k, v in r.items() if k not in ("dhash", "sha")} for r in per_image[key]]
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
