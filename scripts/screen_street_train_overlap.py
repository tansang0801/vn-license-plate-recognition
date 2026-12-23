"""Screen downloaded street images for duplicates before they enter TRAIN.

Compares every image in <root>/images with:
  * itself (near-duplicates inside the new set),
  * the street evaluation frames (must never leak into train),
  * earlier VN plate sets (hard cases, web candidates, full-frame review, VNLP sample).
Uses a 16x16 difference hash (256 bits) on a grey thumbnail; distance <= 20 bits is flagged.
Flags are for review; nothing is deleted. Writes overlap-screen.json.

  python -X utf8 scripts/screen_street_train_overlap.py
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

ROOT = Path(r"D:\TLCN\street-train-google-20261106-v001")
REFS = {
    "street_eval": [Path(r"D:\TLCN\street-eval-20261106-v001\frames")],
    "hard_cases": [Path(r"D:\TLCN\hard-cases\20261014-v001\originals"),
                   Path(r"D:\TLCN\hard-cases\web-candidates-20261016-v001\downloaded"),
                   Path(r"D:\TLCN\hard-cases\web-candidates-20261014-v001\unreviewed"),
                   Path(r"D:\TLCN\hard-cases\fullframe-20261025-v001\originals")],
    "vnlp_sample": [Path(r"D:\TLCN\detection")],
}
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
THR = 20


def dhash(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((17, 16), Image.BILINEAR)
        a = np.asarray(g, dtype=np.int16)
        return (a[:, 1:] > a[:, :-1]).flatten()
    except Exception:  # noqa: BLE001
        return None


def files(dirs, limit=None):
    out = [p for d in dirs if d.is_dir() for p in d.rglob("*") if p.suffix.lower() in EXTS]
    if limit and len(out) > limit:
        random.Random(0).shuffle(out)
        out = out[:limit]
    return out


def main() -> int:
    new = sorted(p for p in (ROOT / "images").iterdir() if p.suffix.lower() in EXTS)
    H = {p.name: dhash(p) for p in new}
    H = {k: v for k, v in H.items() if v is not None}
    names = sorted(H)
    M = np.stack([H[n] for n in names])
    flags = {n: [] for n in names}
    # within new set
    for i, a in enumerate(names):
        d = np.count_nonzero(M[i + 1:] != M[i], axis=1)
        for j in np.nonzero(d <= THR)[0]:
            b = names[i + 1 + j]
            flags[a].append({"with": b, "set": "new", "bits": int(d[j])})
            flags[b].append({"with": a, "set": "new", "bits": int(d[j])})
    checked = {}
    for set_name, dirs in REFS.items():
        refs = files(dirs, limit=6000 if set_name == "vnlp_sample" else None)
        checked[set_name] = len(refs)
        for rp in refs:
            h = dhash(rp)
            if h is None:
                continue
            d = np.count_nonzero(M != h, axis=1)
            for j in np.nonzero(d <= THR)[0]:
                flags[names[j]].append({"with": str(rp), "set": set_name, "bits": int(d[j])})
    flagged = {k: v for k, v in flags.items() if v}
    rep = {"threshold_bits": THR, "new_images": len(names), "reference_counts": checked,
           "flagged": flagged,
           "eval_overlap": sorted(k for k, v in flagged.items() if any(x["set"] == "street_eval" for x in v))}
    (ROOT / "overlap-screen.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("images", len(names), "refs", checked)
    print("flagged", len(flagged), "eval overlap", len(rep["eval_overlap"]))
    from collections import Counter
    print(Counter(x["set"] for v in flagged.values() for x in v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
