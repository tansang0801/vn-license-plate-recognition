"""Task 2a of the 6-class plan: build the pilot review queue (read-only on sources).

Picks about 300 full images:
  * Vietnamese images that already have plate boxes (user-reviewed or AI-reviewed);
    the five vehicle/sign classes still need labels.
  * BDD100K images that already have vehicle/sign boxes; plates still need a check.
    Motorcycle, bus, truck and night frames are favoured. Images used by earlier
    experiments are skipped.

Each image becomes one record file under <out>/records/. Source images are only
referenced, never copied or changed. Run:

  python -X utf8 scripts/prepare_multiclass_detection_review.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.multiclass_detection.contract import (  # noqa: E402
    ALL_CLASS_IDS, CLASS_NAMES, SCHEMA, map_bdd_category, validate_record,
)
from scripts.audit_multiclass_detection_sources import iter_bdd_frames  # noqa: E402

AUDIT_DIR = ROOT / "artifacts" / "multiclass-detection-20261104-v001"
HC = Path(r"D:\TLCN\hard-cases")

DEFAULT_CONFIG = {
    "out": r"D:\TLCN\hard-cases\multiclass-detection-20261104-v001",
    "seed": "multiclass-pilot-20261106",
    "bdd_root": r"C:\Users\PC\Downloads\bdd100k\bdd100k",
    "bdd_labels": {
        "train": r"C:\Users\PC\Downloads\bdd100k\bdd100k\labels\bdd100k_labels_images_train.json",
        "val": r"C:\Users\PC\Downloads\bdd100k\bdd100k\labels\bdd100k_labels_images_val.json",
    },
    "frame_index": str(AUDIT_DIR / "bdd-frame-index.jsonl.gz"),
    "source_audit": str(AUDIT_DIR / "source-audit.json"),
    # BDD quotas: train-pool picks by priority, then fill; val-pool picks
    "bdd_train_quota": {"motorcycle": 45, "bus": 20, "truck": 20, "fill": 15},
    "bdd_val_quota": {"motorcycle": 10, "fill": 20},
    "vn_hardcase_root": str(HC / "20261014-v001"),
    "vn_web_root": str(HC / "web-candidates-20261016-v001"),
    "vn_web_annotations": str(HC / "combined-supplement-20261016-v002-all135" / "package" / "annotations-new135.json"),
    "vn_fullframe_root": str(HC / "fullframe-20261025-v001"),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rank(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def new_record(image_id, source_path, width, height, source_dataset, group_id,
               allowed_splits, objects, checked, class_checks, meta) -> dict:
    return {
        "schema": SCHEMA,
        "image_id": image_id,
        "source_path": str(source_path),
        "width": int(width),
        "height": int(height),
        "source_dataset": source_dataset,
        "group_id": group_id,
        "split": "unassigned",
        "allowed_splits": allowed_splits,
        "annotation_status": "pending",
        "objects": objects,
        "labels_complete_for_classes": sorted(checked),
        "class_checks": class_checks,
        "source_meta": meta,
        "revision": 0,
        "history": [{"revision": 0, "at": now(), "event": "imported"}],
    }


def clip_box(box, w, h):
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def plate_objects(boxes, w, h, origin, confirmed, reviewer, prefix="p"):
    out, dropped = [], 0
    for i, b in enumerate(boxes or []):
        c = clip_box(b, w, h)
        if c is None:
            dropped += 1
            continue
        out.append({"object_id": f"{prefix}{i + 1}", "class_id": 0, "class_name": "plate",
                    "bbox_xyxy": c, "annotation_origin": origin,
                    "human_confirmed": confirmed, "reviewer": reviewer})
    return out, dropped


# ------------------------------------------------------------------ Vietnam

def vn_hardcase(cfg) -> list[dict]:
    """74 images whose plates the user reviewed in the 2026-10-14 tool."""
    root = Path(cfg["vn_hardcase_root"])
    rows = {r["image_id"]: r for r in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["rows"]}
    dec = json.loads((root / "review-progress.json").read_text(encoding="utf-8"))["decisions"]
    out = []
    for iid, d in sorted(dec.items()):
        if d.get("status") != "approved" or not d.get("all_instances_confirmed"):
            continue
        row = rows[iid]
        path = root / row["relative_path"]
        objs, dropped = plate_objects(d["boxes"], row["width"], row["height"],
                                      "human_review", True, d.get("reviewer", "user"))
        out.append(new_record(
            f"vn_{iid}", path, row["width"], row["height"], "vn_hardcase_20261014",
            d.get("group_id") or iid, ["train", "validation"], objs, [0],
            {"0": {"by": d.get("reviewer", "user"), "kind": "human", "at": d.get("reviewed_at"),
                   "source": "hard-cases/20261014-v001 review"}},
            {"name": row.get("name"), "image_sha256": row.get("image_sha256"),
             "boxes_dropped_on_clip": dropped,
             "history_note": "Used in the 2026-10-17 hard-case fine-tune (train)."}))
    return out


def vn_web(cfg) -> list[dict]:
    """135 web images with AI plate boxes; only 'labeled' ones (80) are taken."""
    root = Path(cfg["vn_web_root"])
    ann = json.loads(Path(cfg["vn_web_annotations"]).read_text(encoding="utf-8"))
    items = ann["images"].values() if isinstance(ann["images"], dict) else ann["images"]
    out = []
    for it in sorted(items, key=lambda x: x["index"]):
        if it.get("status") != "labeled":
            continue
        path = root / it["file"]
        objs, dropped = plate_objects(it["boxes_xyxy"], it["width"], it["height"],
                                      "AI_visual_review", False, ann.get("annotator", "AI"))
        out.append(new_record(
            f"web_{Path(it['file']).stem}", path, it["width"], it["height"], "vn_web_20261016",
            it.get("group_id") or Path(it["file"]).stem, ["train", "validation"], objs, [0],
            {"0": {"by": ann.get("annotator", "AI"), "kind": "ai", "at": None,
                   "source": "annotations-new135.json status=labeled"}},
            {"image_sha256": it.get("sha256"), "boxes_dropped_on_clip": dropped,
             "history_note": "Used in the 2026-10-17 hard-case fine-tune (train)."}))
    return out


def vn_fullframe(cfg) -> list[dict]:
    """Full-frame app images: AI 'approved' (plates) and 'negative' (no plate)."""
    root = Path(cfg["vn_fullframe_root"])
    rows = {r["image_id"]: r for r in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["rows"]}
    ann = json.loads((root / "ai-review-20261025-v001" / "annotations.json").read_text(encoding="utf-8"))
    out = []
    for it in ann["items"]:
        if it.get("status") not in {"approved", "negative"}:
            continue
        row = rows.get(it["image_id"])
        if row is None:
            continue
        objs, dropped = plate_objects(it.get("boxes") or [], row["width"], row["height"],
                                      "AI_visual_review", False, "Codex AI")
        out.append(new_record(
            f"ff_{it['image_id']}", root / row["relative_path"], row["width"], row["height"],
            "vn_fullframe_20261025", it.get("group_id") or it["image_id"],
            ["train", "validation"], objs, [0],
            {"0": {"by": "Codex AI", "kind": "ai", "at": it.get("reviewed_at"),
                   "source": f"fullframe AI review status={it['status']}"}},
            {"image_sha256": it.get("image_sha256"), "boxes_dropped_on_clip": dropped,
             "ai_note": it.get("note"),
             "history_note": "App debug image (2026-10-25); train/development only."}))
    return out


# ------------------------------------------------------------------ BDD

def pick_bdd(cfg, barred: set[str]) -> list[dict]:
    seed = cfg["seed"]
    pools = {"train": [], "val": []}
    with gzip.open(cfg["frame_index"], "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["image_exists"] or r["name"] in barred or not any(r["counts"]):
                continue
            pools[r["bdd_split"]].append(r)
    chosen = []

    def take(pool, cond, n, tag):
        cands = sorted((r for r in pool if cond(r) and r["name"] not in taken),
                       key=lambda r: rank(seed, r["name"]))
        # roughly 40% night where possible
        night = [r for r in cands if r["timeofday"] == "night"]
        other = [r for r in cands if r["timeofday"] != "night"]
        n_night = min(len(night), round(n * 0.4))
        pick = night[:n_night] + other[: n - n_night]
        if len(pick) < n:
            pick += [r for r in night[n_night:]][: n - len(pick)]
        for r in pick:
            taken.add(r["name"])
            chosen.append((r, tag))

    taken: set[str] = set()
    q = cfg["bdd_train_quota"]
    take(pools["train"], lambda r: r["counts"][2] > 0, q["motorcycle"], "motorcycle")
    take(pools["train"], lambda r: r["counts"][4] > 0, q["bus"], "bus")
    take(pools["train"], lambda r: r["counts"][3] > 0, q["truck"], "truck")
    take(pools["train"], lambda r: True, q["fill"], "random")
    q = cfg["bdd_val_quota"]
    take(pools["val"], lambda r: r["counts"][2] > 0, q["motorcycle"], "motorcycle")
    take(pools["val"], lambda r: True, q["fill"], "random")
    return [dict(r, pick_reason=tag) for r, tag in chosen]


def bdd_records(cfg, picks: list[dict]) -> list[dict]:
    from PIL import Image
    want = {(p["bdd_split"], p["name"]): p for p in picks}
    found = {}
    for split, label_path in cfg["bdd_labels"].items():
        names = {n for s, n in want if s == split}
        if not names:
            continue
        for frame in iter_bdd_frames(Path(label_path)):
            if frame.get("name") in names:
                found[(split, frame["name"])] = frame
                if sum(1 for k in found if k[0] == split) == len(names):
                    break
    out = []
    for key, p in want.items():
        split, name = key
        frame = found[key]
        path = Path(cfg["bdd_root"]) / "images" / "100k" / split / name
        with Image.open(path) as im:
            w, h = im.size
        objs, dropped = [], 0
        for lab in frame.get("labels") or []:
            cid = map_bdd_category(lab.get("category"))
            if cid is None or not lab.get("box2d"):
                continue
            b = lab["box2d"]
            c = clip_box([b["x1"], b["y1"], b["x2"], b["y2"]], w, h)
            if c is None:
                dropped += 1
                continue
            objs.append({"object_id": f"b{lab.get('id', len(objs))}", "class_id": cid,
                         "class_name": CLASS_NAMES[cid], "bbox_xyxy": c,
                         "annotation_origin": "BDD100K_source", "human_confirmed": False,
                         "reviewer": "BDD100K"})
        attrs = frame.get("attributes") or {}
        checks = {str(c): {"by": "BDD100K", "kind": "source", "at": None,
                           "source": "BDD100K det labels (not re-verified here)"} for c in range(1, 6)}
        out.append(new_record(
            f"bdd_{Path(name).stem}", path, w, h, f"bdd100k_{split}", p["group_id"],
            ["train", "validation", "test"] if split == "train" else ["validation", "test"],
            objs, [1, 2, 3, 4, 5], checks,
            {"bdd_split": split, "timeofday": attrs.get("timeofday"), "scene": attrs.get("scene"),
             "weather": attrs.get("weather"), "pick_reason": p["pick_reason"],
             "boxes_dropped_on_clip": dropped}))
    return out


# ------------------------------------------------------------------ write

def atomic_write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_review_queue(config: dict) -> Path:
    out = Path(config["out"])
    rec_dir = out / "records"
    if rec_dir.exists() and any(rec_dir.iterdir()):
        raise FileExistsError(f"{rec_dir} already has records; refusing to overwrite review work")
    audit = json.loads(Path(config["source_audit"]).read_text(encoding="utf-8"))
    barred = set(audit["bdd_history"]["per_image_roles"])  # every BDD image used before

    records = vn_hardcase(config) + vn_web(config) + vn_fullframe(config)
    records += bdd_records(config, pick_bdd(config, barred))

    seen, problems = set(), []
    for r in records:
        if r["image_id"] in seen:
            problems.append(f"duplicate image_id {r['image_id']}")
        seen.add(r["image_id"])
        try:
            validate_record(r, check_files=True)
        except ValueError as e:
            problems.append(str(e))
    if problems:
        raise ValueError("queue has problems:\n" + "\n".join(problems[:30]))

    rec_dir.mkdir(parents=True, exist_ok=True)
    for r in records:
        atomic_write_json(rec_dir / f"{r['image_id']}.json", r)
    counts = {}
    for r in records:
        counts[r["source_dataset"]] = counts.get(r["source_dataset"], 0) + 1
    boxes = [0] * 6
    for r in records:
        for o in r["objects"]:
            boxes[o["class_id"]] += 1
    queue = {
        "schema": "multiclass-review-queue/1",
        "created_at": now(),
        "config": config,
        "source_audit_sha256": hashlib.sha256(Path(config["source_audit"]).read_bytes()).hexdigest(),
        "records": len(records),
        "by_source": counts,
        "prefilled_boxes": {CLASS_NAMES[c]: boxes[c] for c in ALL_CLASS_IDS},
        "order": [r["image_id"] for r in records],
        "excluded_from_pilot": {
            "bdd_images_with_history": len(barred),
            "vn_web_needs_review_or_excluded": "50 draft + 5 excluded web images not taken",
            "vn_fullframe_uncertain_excluded": "uncertain/excluded full-frame items not taken",
        },
        "note": "Pilot queue. Nothing is complete yet; every image still needs the missing classes checked.",
    }
    atomic_write_json(out / "queue.json", queue)
    (out / "history.jsonl").touch()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_CONFIG["out"])
    args = ap.parse_args(argv)
    cfg = dict(DEFAULT_CONFIG, out=args.out)
    out = build_review_queue(cfg)
    q = json.loads((out / "queue.json").read_text(encoding="utf-8"))
    print("records:", q["records"], q["by_source"])
    print("prefilled boxes:", q["prefilled_boxes"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
