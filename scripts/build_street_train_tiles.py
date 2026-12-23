"""Cut reviewed street TRAIN images into 640x640 YOLO tiles (plate class 0).

Each complete record is resized so its long side equals each scale in SCALES (default 1280 and
1920, i.e. the size range the app sees at imgsz 1280), then cut into 640x640 tiles with 20 %
overlap. A plate box is kept (clipped) when >= 60 % of its area is inside the tile; a tile that
cuts a plate to between 0 % and 60 % is dropped so no half-plate becomes a wrong negative.
Tiles without plates are background: at most BG_PER_IMAGE per image and scale are kept.

Source images are only read. Output (refuses to overwrite):
  <out>/images/*.jpg, <out>/labels/*.txt, <out>/manifest.json, <out>/preview/*.jpg (sample overlays)

  python -X utf8 scripts/build_street_train_tiles.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw

SRC = Path(r"D:\TLCN\street-train-google-20261106-v001")
OUT = Path(r"D:\TLCN\derived\street-train-tiles-20261107-v001")
TILE, OVERLAP, SCALES = 640, 0.2, (1280, 1920)
MIN_VIS, BG_PER_IMAGE, MIN_SIDE = 0.6, 2, 4


def starts(length: int) -> list[int]:
    if length <= TILE:
        return [0]
    step = int(TILE * (1 - OVERLAP))
    s = list(range(0, length - TILE + 1, step))
    if s[-1] != length - TILE:
        s.append(length - TILE)
    return s


def tile_boxes(boxes, x0, y0):
    """Return (kept_boxes, bad) for tile at (x0,y0); bad=True if a plate is cut below MIN_VIS."""
    kept, bad = [], False
    for b in boxes:
        ix1, iy1 = max(b[0], x0), max(b[1], y0)
        ix2, iy2 = min(b[2], x0 + TILE), min(b[3], y0 + TILE)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if inter <= 0:
            continue
        if inter / area < MIN_VIS:
            bad = True
            continue
        if ix2 - ix1 < MIN_SIDE or iy2 - iy1 < MIN_SIDE:
            continue
        kept.append([ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0])
    return kept, bad


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} exists; refusing to overwrite")
    for d in ("images", "labels", "preview"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261107)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((SRC / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]
    items, stats = [], {"images": len(recs), "plate_tiles": 0, "bg_tiles": 0, "dropped_cut": 0, "boxes": 0}
    for r in recs:
        im = Image.open(r["source_path"]).convert("RGB")
        W, H = im.size
        plates = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
        for scale in SCALES:
            z = scale / max(W, H)
            w, h = round(W * z), round(H * z)
            sim = im.resize((w, h), Image.LANCZOS)
            sb = [[v * z for v in b] for b in plates]
            pos, bg = [], []
            for y0 in starts(h):
                for x0 in starts(w):
                    kept, bad = tile_boxes(sb, x0, y0)
                    if bad:
                        stats["dropped_cut"] += 1
                        continue
                    (pos if kept else bg).append((x0, y0, kept))
            rng.shuffle(bg)
            for x0, y0, kept in pos + bg[:BG_PER_IMAGE]:
                crop = sim.crop((x0, y0, x0 + TILE, y0 + TILE))
                if crop.size != (TILE, TILE):  # pad small images
                    pad = Image.new("RGB", (TILE, TILE), (114, 114, 114))
                    pad.paste(crop, (0, 0))
                    crop = pad
                tid = f"{r['image_id']}_s{scale}_x{x0}_y{y0}"
                crop.save(OUT / "images" / f"{tid}.jpg", quality=95)
                lines = [f"0 {(b[0]+b[2])/2/TILE:.6f} {(b[1]+b[3])/2/TILE:.6f} {(b[2]-b[0])/TILE:.6f} {(b[3]-b[1])/TILE:.6f}"
                         for b in kept]
                (OUT / "labels" / f"{tid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                stats["plate_tiles" if kept else "bg_tiles"] += 1
                stats["boxes"] += len(kept)
                items.append({"tile_id": tid, "source_image_id": r["image_id"], "group_id": r["group_id"],
                              "scale": scale, "x0": x0, "y0": y0, "boxes": len(kept), "split": "train"})
    for it in rng.sample(items, min(24, len(items))):
        p = OUT / "images" / f"{it['tile_id']}.jpg"
        im = Image.open(p).convert("RGB")
        d = ImageDraw.Draw(im)
        for line in (OUT / "labels" / f"{it['tile_id']}.txt").read_text().split():
            pass
        for ln in (OUT / "labels" / f"{it['tile_id']}.txt").read_text().splitlines():
            _, cx, cy, bw, bh = map(float, ln.split())
            d.rectangle([(cx - bw / 2) * TILE, (cy - bh / 2) * TILE, (cx + bw / 2) * TILE, (cy + bh / 2) * TILE],
                        outline="yellow", width=2)
        im.save(OUT / "preview" / p.name, quality=80)
    manifest = {"schema": "street-train-tiles/1", "source": str(SRC), "tile": TILE, "overlap": OVERLAP,
                "scales_long_side": SCALES, "min_visible_fraction": MIN_VIS, "bg_per_image_scale": BG_PER_IMAGE,
                "seed": 20261107, "stats": stats, "tiles": items,
                "label_origin": "human_review (user 'sang')", "split": "train only"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(stats, "tiles", len(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
