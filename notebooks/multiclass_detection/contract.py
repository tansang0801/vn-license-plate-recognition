"""Class map and record schema for the 6-class plate detection dataset.

A record is one full image. It may enter a dataset only when every one of the
six target classes has been checked on that image ("labels complete").
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

SCHEMA = "multiclass-plate-record/1"

CLASS_NAMES: dict[int, str] = {
    0: "plate",
    1: "car",
    2: "motorcycle",
    3: "truck",
    4: "bus",
    5: "traffic_sign",
}
ALL_CLASS_IDS: tuple[int, ...] = tuple(sorted(CLASS_NAMES))
PLATE_ID = 0

# BDD100K detection categories -> our class ids. BDD has no plate class, so
# nothing maps to 0. Everything not listed (person, rider, bike, train,
# traffic light, lane, drivable area, ...) is ignored.
BDD_CATEGORY_MAP: dict[str, int] = {
    "car": 1,
    "motor": 2,
    "motorcycle": 2,
    "truck": 3,
    "bus": 4,
    "traffic sign": 5,
    "traffic_sign": 5,
}

ANNOTATION_ORIGINS = {
    "BDD100K_source",      # box copied from the BDD label file
    "legacy_plate_label",  # plate box from an earlier one-class dataset
    "AI_visual_review",    # drawn or confirmed by an AI reviewer
    "human_review",        # drawn or confirmed by the user
    "model_suggestion",    # detector output; reference only, never ground truth
}
RECORD_STATUSES = {"pending", "in_review", "complete", "uncertain", "excluded"}
SPLITS = {"unassigned", "train", "validation", "test"}


def map_bdd_category(name: str) -> int | None:
    """Return our class id for a BDD category name, or None if not a target."""
    if not isinstance(name, str):
        return None
    return BDD_CATEGORY_MAP.get(name.strip().lower())


def class_map_document() -> dict:
    return {
        "schema": "multiclass-plate-class-map/1",
        "names": {str(k): v for k, v in CLASS_NAMES.items()},
        "plate_id": PLATE_ID,
        "bdd_category_map": dict(BDD_CATEGORY_MAP),
        "bdd_ignored_examples": ["person", "rider", "bike", "train", "traffic light",
                                 "lane", "drivable area"],
    }


def _fail(record_id: str, message: str) -> None:
    raise ValueError(f"{record_id}: {message}")


def validate_object(obj: dict, width: int, height: int, record_id: str = "?") -> None:
    """Check one object. Raises ValueError with the reason."""
    oid = obj.get("object_id", "?")
    where = f"{record_id}/{oid}"
    for key in ("object_id", "class_id", "bbox_xyxy", "annotation_origin", "human_confirmed"):
        if key not in obj:
            _fail(where, f"missing field {key!r}")
    cid = obj["class_id"]
    if isinstance(cid, bool) or not isinstance(cid, int) or cid not in CLASS_NAMES:
        _fail(where, f"class_id {cid!r} is not one of {list(ALL_CLASS_IDS)}")
    if "class_name" in obj and obj["class_name"] != CLASS_NAMES[cid]:
        _fail(where, f"class_name {obj['class_name']!r} does not match id {cid}")
    origin = obj["annotation_origin"]
    if origin not in ANNOTATION_ORIGINS:
        _fail(where, f"unknown annotation_origin {origin!r}")
    if not isinstance(obj["human_confirmed"], bool):
        _fail(where, "human_confirmed must be true/false")
    if obj["human_confirmed"] and origin != "human_review":
        _fail(where, f"human_confirmed=true is only allowed for human_review, not {origin}")
    box = obj["bbox_xyxy"]
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        _fail(where, "bbox_xyxy must have 4 numbers")
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        _fail(where, "bbox_xyxy has non-numeric values")
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        _fail(where, "bbox_xyxy has NaN/inf")
    if x2 <= x1 or y2 <= y1:
        _fail(where, f"bbox_xyxy is empty or reversed: {box}")
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        _fail(where, f"bbox_xyxy {box} is outside the image {width}x{height}")


def validate_record(record: dict, check_files: bool = False) -> None:
    """Check one image record. Raises ValueError with the reason."""
    rid = str(record.get("image_id", "?"))
    for key in ("image_id", "source_path", "width", "height", "source_dataset",
                "group_id", "split", "annotation_status", "objects",
                "labels_complete_for_classes"):
        if key not in record:
            _fail(rid, f"missing field {key!r}")
    w, h = record["width"], record["height"]
    if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
        _fail(rid, f"bad image size {w}x{h}")
    if record["split"] not in SPLITS:
        _fail(rid, f"unknown split {record['split']!r}")
    if record["annotation_status"] not in RECORD_STATUSES:
        _fail(rid, f"unknown annotation_status {record['annotation_status']!r}")
    done = record["labels_complete_for_classes"]
    if not isinstance(done, list) or any(c not in CLASS_NAMES for c in done):
        _fail(rid, f"labels_complete_for_classes has unknown ids: {done!r}")
    if check_files and not Path(record["source_path"]).is_file():
        _fail(rid, f"image file not found: {record['source_path']}")
    seen = set()
    for obj in record["objects"]:
        validate_object(obj, w, h, rid)
        if obj["object_id"] in seen:
            _fail(rid, f"duplicate object_id {obj['object_id']!r}")
        seen.add(obj["object_id"])


def export_blockers(record: dict) -> list[str]:
    """Reasons this record may not go into a training/evaluation dataset."""
    reasons = []
    if record.get("annotation_status") != "complete":
        reasons.append(f"status is {record.get('annotation_status')!r}, not 'complete'")
    done = set(record.get("labels_complete_for_classes") or [])
    missing = [CLASS_NAMES[c] for c in ALL_CLASS_IDS if c not in done]
    if missing:
        reasons.append("classes not checked yet: " + ", ".join(missing))
    if record.get("split") not in {"train", "validation", "test"}:
        reasons.append("no split assigned")
    if any(o.get("annotation_origin") == "model_suggestion" for o in record.get("objects", [])):
        reasons.append("contains unreviewed model suggestions")
    return reasons


def split_conflicts(records: Iterable[dict]) -> dict[str, list[str]]:
    """Groups (same video/scene/parent) whose records sit in more than one split."""
    by_group: dict[str, set[str]] = {}
    for r in records:
        if r.get("split") in {"train", "validation", "test"}:
            by_group.setdefault(r["group_id"], set()).add(r["split"])
    return {g: sorted(s) for g, s in by_group.items() if len(s) > 1}


def assert_exportable(records: list[dict], check_files: bool = True) -> None:
    """Raise ValueError unless every record is valid, complete, and splits are clean."""
    problems = []
    for r in records:
        try:
            validate_record(r, check_files=check_files)
        except ValueError as e:
            problems.append(str(e))
            continue
        for reason in export_blockers(r):
            problems.append(f"{r['image_id']}: {reason}")
    for group, splits in split_conflicts(records).items():
        problems.append(f"group {group} is split across {splits}")
    if problems:
        raise ValueError(f"{len(problems)} problem(s):\n" + "\n".join(problems[:50]))
