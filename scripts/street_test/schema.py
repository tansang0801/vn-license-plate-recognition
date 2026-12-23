"""Schema, validation, and cohort audit for street-test-record/1 (150-image street confirmatory test).

Enforces:
- 34-character NFC Vietnamese license plate alphabet (OCR_ALPHABET, preserving 'Đ' != 'D').
- Strict separation between Step 3A AI visual pre-draft (AI_visual_review, human_confirmed=False,
  annotation_status='in_review') and Step 3B human scroll confirmation (human_review,
  human_confirmed=True, annotation_status='complete').
- Intra-image duplicate/overlap rejection (IoU >= 0.80) and SHA-256 source image parity.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Sequence
import unicodedata

from PIL import Image

SCHEMA = "street-test-record/1"
AUDIT_SCHEMA = "street-test-label-audit/1"

OCR_ALPHABET: str = unicodedata.normalize("NFC", "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ")
assert len(OCR_ALPHABET) == 34 and "Đ" in OCR_ALPHABET and "D" in OCR_ALPHABET

PLATE_CLASS_ID = 0
PLATE_CLASS_NAME = "plate"

RECORD_STATUSES = {"pending", "in_review", "complete", "excluded"}
ANNOTATION_ORIGINS = {"AI_visual_review", "human_review"}
REVIEWER_KINDS = {"ai", "human"}
TIME_OF_DAY_VALUES = {"day", "night"}
READABILITY_VALUES = {"readable", "unreadable"}
LAYOUT_VALUES = {"1_row", "2_row", "unknown"}
READABLE_LAYOUT_VALUES = {"1_row", "2_row"}
MAX_INTRA_IMAGE_IOU = 0.80

_STRIP_CHARS = set(".-_")


def _fail(where: str, message: str) -> None:
    raise ValueError(f"{where}: {message}")


def sha256_file(path: Path, block_size: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_plate_input(raw: str) -> str:
    """Normalize raw plate text to NFC uppercase ('đ' -> 'Đ'), stripping spaces, '.', '-', and '_'.

    Leaves invalid symbols such as '?' intact so object validation rejects uncertain transcripts.
    """
    if raw is None:
        return ""
    s = unicodedata.normalize("NFC", str(raw))
    cleaned = "".join(ch for ch in s if not ch.isspace() and ch not in _STRIP_CHARS)
    cleaned = cleaned.replace("đ", "Đ").upper()
    return unicodedata.normalize("NFC", cleaned)


def parse_time_of_day(raw: str | None, default: str | None = "day") -> str:
    """Normalize English/Vietnamese time-of-day labels to 'day' or 'night'."""
    if raw is None or not str(raw).strip():
        if default in TIME_OF_DAY_VALUES:
            return default
        raise ValueError(f"time_of_day is required (expected one of {sorted(TIME_OF_DAY_VALUES)})")
    s = unicodedata.normalize("NFC", str(raw)).strip().lower()
    if s in TIME_OF_DAY_VALUES:
        return s
    if any(tok in s for tok in ("đêm", "dem", "night", "tối", "toi", "khuya")):
        return "night"
    if any(tok in s for tok in ("ngày", "ngay", "day", "sáng", "sang", "trưa", "trua", "chiều", "chieu")):
        return "day"
    if default in TIME_OF_DAY_VALUES:
        return default
    raise ValueError(f"invalid time_of_day {raw!r}; expected 'day' or 'night'")


def bbox_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def validate_street_test_object(
    obj: dict,
    width: int,
    height: int,
    record_id: str = "?",
    require_human_confirmed: bool = False,
) -> None:
    """Validate one license plate annotation object against Spec Section 4.1 & 4.2."""
    if not isinstance(obj, dict):
        _fail(record_id, "object entry must be a dict")
    oid = str(obj.get("object_id") or "?")
    where = f"{record_id}/{oid}"

    required_keys = (
        "object_id",
        "class_id",
        "class_name",
        "bbox_xyxy",
        "annotation_origin",
        "human_confirmed",
        "readability",
        "out_of_alphabet",
        "ocr_eval_eligible",
        "plate_text",
        "layout",
    )
    for key in required_keys:
        if key not in obj:
            _fail(where, f"missing field {key!r}")

    if not isinstance(obj["object_id"], str) or not obj["object_id"].strip():
        _fail(where, "object_id must be a non-empty string")

    cid = obj["class_id"]
    if isinstance(cid, bool) or not isinstance(cid, int) or cid != PLATE_CLASS_ID:
        _fail(where, f"class_id must be {PLATE_CLASS_ID}, got {cid!r}")
    if obj["class_name"] != PLATE_CLASS_NAME:
        _fail(where, f"class_name must be {PLATE_CLASS_NAME!r}, got {obj['class_name']!r}")

    origin = obj["annotation_origin"]
    if origin not in ANNOTATION_ORIGINS:
        _fail(where, f"annotation_origin must be one of {sorted(ANNOTATION_ORIGINS)}, got {origin!r}")

    hc = obj["human_confirmed"]
    if not isinstance(hc, bool):
        _fail(where, "human_confirmed must be a boolean")
    if origin == "AI_visual_review" and hc is True:
        _fail(where, "AI_visual_review object cannot have human_confirmed=True")
    if origin == "human_review" and hc is not True:
        _fail(where, "human_review object must have human_confirmed=True")
    if require_human_confirmed and (not hc or origin != "human_review"):
        _fail(where, f"require_human_confirmed violated (origin={origin!r}, human_confirmed={hc!r})")

    box = obj["bbox_xyxy"]
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        _fail(where, "bbox_xyxy must be a 4-element list [x1, y1, x2, y2]")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        _fail(where, "bbox_xyxy must contain 4 numeric values")
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        _fail(where, "bbox_xyxy contains NaN or Inf")
    if x2 <= x1 or y2 <= y1:
        _fail(where, f"bbox_xyxy is empty or inverted: {list(box)}")
    if x1 < 0.0 or y1 < 0.0 or x2 > float(width) or y2 > float(height):
        _fail(where, f"bbox_xyxy {list(box)} exceeds image bounds {width}x{height}")

    readability = obj["readability"]
    if readability not in READABILITY_VALUES:
        _fail(where, f"readability must be one of {sorted(READABILITY_VALUES)}, got {readability!r}")

    ooa = obj["out_of_alphabet"]
    if not isinstance(ooa, bool):
        _fail(where, "out_of_alphabet must be a boolean")

    elig = obj["ocr_eval_eligible"]
    if not isinstance(elig, bool):
        _fail(where, "ocr_eval_eligible must be a boolean")
    expected_elig = (readability == "readable") and (not ooa)
    if elig != expected_elig:
        _fail(
            where,
            f"ocr_eval_eligible must be {expected_elig} for readability={readability!r}, "
            f"out_of_alphabet={ooa!r}",
        )

    text = obj["plate_text"]
    if not isinstance(text, str):
        _fail(where, "plate_text must be a string")
    if unicodedata.normalize("NFC", text) != text:
        _fail(where, "plate_text must be Unicode NFC normalized")
    if "?" in text:
        _fail(where, "plate_text must not contain '?' uncertainty markers")
    if normalize_plate_input(text) != text:
        _fail(where, f"plate_text {text!r} must be normalized uppercase without spaces or separators")

    layout = obj["layout"]
    if layout not in LAYOUT_VALUES:
        _fail(where, f"layout must be one of {sorted(LAYOUT_VALUES)}, got {layout!r}")

    if readability == "readable":
        if layout not in READABLE_LAYOUT_VALUES:
            _fail(where, f"readable plate layout must be '1_row' or '2_row', got {layout!r}")
        if not ooa:
            if not (4 <= len(text) <= 15):
                _fail(where, f"standard readable plate_text length must be 4..15, got {len(text)} ({text!r})")
            outside = sorted(set(text) - set(OCR_ALPHABET))
            if outside:
                _fail(
                    where,
                    f"plate_text {text!r} contains characters {outside} outside 34-char OCR_ALPHABET "
                    "while out_of_alphabet=False",
                )
        else:
            if not (2 <= len(text) <= 25):
                _fail(where, f"out_of_alphabet readable plate_text length must be 2..25, got {len(text)} ({text!r})")
            if not all(ch.isalnum() for ch in text):
                _fail(where, f"out_of_alphabet plate_text {text!r} must be alphanumeric")
            if set(text) <= set(OCR_ALPHABET):
                _fail(
                    where,
                    f"out_of_alphabet=True is not allowed when all characters of {text!r} belong to OCR_ALPHABET",
                )
    else:
        # readability == "unreadable"
        if ooa is not False:
            _fail(where, "unreadable plate must have out_of_alphabet=False")
        if text != "":
            _fail(where, f"unreadable plate must have empty plate_text '', got {text!r}")


def validate_street_test_record(record: dict, check_files: bool = False) -> None:
    """Validate one street-test-record/1 image record."""
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    rid = str(record.get("image_id") or "?")

    required_keys = (
        "schema",
        "image_id",
        "source_path",
        "image_sha256",
        "width",
        "height",
        "source_dataset",
        "group_id",
        "split",
        "time_of_day",
        "has_lookalike_distractors",
        "annotation_status",
        "labels_complete_for_classes",
        "class_checks",
        "objects",
        "revision",
        "history",
        "note",
    )
    for key in required_keys:
        if key not in record:
            _fail(rid, f"missing field {key!r}")

    if record["schema"] != SCHEMA:
        _fail(rid, f"schema must be {SCHEMA!r}, got {record['schema']!r}")
    for str_key in ("image_id", "source_path", "source_dataset", "group_id"):
        if not isinstance(record[str_key], str) or not record[str_key].strip():
            _fail(rid, f"{str_key} must be a non-empty string")

    img_sha = record["image_sha256"]
    if (
        not isinstance(img_sha, str)
        or len(img_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in img_sha)
    ):
        _fail(rid, f"image_sha256 must be a 64-char lowercase hex string, got {img_sha!r}")

    w, h = record["width"], record["height"]
    if isinstance(w, bool) or isinstance(h, bool) or not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
        _fail(rid, f"width/height must be positive ints, got {w!r}x{h!r}")

    if record["split"] != "test":
        _fail(rid, f"split must be 'test', got {record['split']!r}")

    if record["time_of_day"] not in TIME_OF_DAY_VALUES:
        _fail(rid, f"time_of_day must be 'day' or 'night', got {record['time_of_day']!r}")

    if not isinstance(record["has_lookalike_distractors"], bool):
        _fail(rid, "has_lookalike_distractors must be a boolean")

    status = record["annotation_status"]
    if status not in RECORD_STATUSES:
        _fail(rid, f"annotation_status must be one of {sorted(RECORD_STATUSES)}, got {status!r}")

    done_classes = record["labels_complete_for_classes"]
    if not isinstance(done_classes, list) or any(
        isinstance(c, bool) or not isinstance(c, int) or c != PLATE_CLASS_ID for c in done_classes
    ):
        _fail(rid, f"labels_complete_for_classes must be [] or [0], got {done_classes!r}")
    if len(done_classes) != len(set(done_classes)):
        _fail(rid, f"duplicate entries in labels_complete_for_classes: {done_classes!r}")

    checks = record["class_checks"]
    if not isinstance(checks, dict):
        _fail(rid, "class_checks must be a dict")
    for ck, cv in checks.items():
        if ck != "0" or not isinstance(cv, dict):
            _fail(rid, f"invalid class_checks entry {ck!r}: {cv!r}")
        if cv.get("kind") not in REVIEWER_KINDS or not str(cv.get("by") or "").strip():
            _fail(rid, f"class_checks['0'] must specify valid 'kind' in {sorted(REVIEWER_KINDS)} and 'by'")

    rev = record["revision"]
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
        _fail(rid, f"revision must be a non-negative integer, got {rev!r}")

    history = record["history"]
    if not isinstance(history, list):
        _fail(rid, "history must be a list")
    for h_entry in history:
        if not isinstance(h_entry, dict):
            _fail(rid, "history entries must be dicts")
        if h_entry.get("reviewer_kind") == "ai" and h_entry.get("status") == "complete":
            _fail(rid, "AI reviewer cannot mark a record complete")

    note = record["note"]
    if not isinstance(note, str):
        _fail(rid, "note must be a string")

    objs = record["objects"]
    if not isinstance(objs, list):
        _fail(rid, "objects must be a list")

    if status == "complete":
        if done_classes != [PLATE_CLASS_ID]:
            _fail(rid, "complete record must have labels_complete_for_classes == [0]")
        chk0 = checks.get("0")
        if not chk0 or chk0.get("kind") != "human":
            _fail(rid, "complete record must be confirmed by a human reviewer (AI cannot mark complete)")
        if history and history[-1].get("reviewer_kind") == "ai":
            _fail(rid, "AI reviewer cannot produce a complete record")

    if len(objs) == 0 and record["has_lookalike_distractors"] and status in {"in_review", "complete"}:
        if not note.strip():
            _fail(rid, "0-plate lookalike frame (has_lookalike_distractors=True) must describe distractors in note")

    require_hc = status == "complete"
    seen_ids: set[str] = set()
    for obj in objs:
        validate_street_test_object(obj, w, h, record_id=rid, require_human_confirmed=require_hc)
        if obj["object_id"] in seen_ids:
            _fail(rid, f"duplicate object_id {obj['object_id']!r}")
        seen_ids.add(obj["object_id"])

    # Reject intra-image duplicate / overlapping boxes with IoU >= 0.80
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            iou = bbox_iou_xyxy(objs[i]["bbox_xyxy"], objs[j]["bbox_xyxy"])
            if iou >= MAX_INTRA_IMAGE_IOU:
                _fail(
                    rid,
                    f"overlapping boxes {objs[i]['object_id']} and {objs[j]['object_id']} "
                    f"have IoU={iou:.3f} >= {MAX_INTRA_IMAGE_IOU:.2f}",
                )

    if check_files:
        src = Path(record["source_path"])
        if not src.is_file():
            _fail(rid, f"source image file not found: {src}")
        actual_sha = sha256_file(src)
        if actual_sha != img_sha:
            _fail(rid, f"source image sha256 mismatch: expected {img_sha}, got {actual_sha}")
        with Image.open(src) as im:
            im_w, im_h = im.size
        if (im_w, im_h) != (w, h):
            _fail(rid, f"source image size {im_w}x{im_h} does not match record {w}x{h}")


def audit_label_directory(
    root: Path,
    expected_complete_images: int = 150,
    min_complete_videos: int = 18,
    min_lookalike_zero_plate_images: int = 20,
) -> dict:
    """Audit all street-test-record/1 files in <root>/records, write label-audit-report.json, and return report."""
    root = Path(root)
    rec_dir = root / "records"

    status_counts = {"pending": 0, "in_review": 0, "complete": 0, "excluded": 0, "uncertain": 0}
    time_of_day_counts = {"day": 0, "night": 0}
    layout_counts = {"1_row": 0, "2_row": 0, "unknown": 0}
    complete_groups: set[str] = set()
    traffic_with_plates_images = 0
    zero_plate_images = 0
    lookalike_zero_plate_images = 0
    total_objects = 0
    human_confirmed_objects = 0
    unconfirmed_objects = 0
    readable_objects = 0
    ocr_eval_eligible_objects = 0
    out_of_alphabet_objects = 0
    unreadable_objects = 0
    overlapping_box_pairs_ge_080 = 0
    sha256_mismatches: list[str] = []
    missing_files: list[str] = []
    validation_errors: list[str] = []
    failure_reasons: list[str] = []

    rec_files = sorted(rec_dir.glob("*.json")) if rec_dir.is_dir() else []
    if not rec_files:
        failure_reasons.append(f"no record JSON files found in {rec_dir}")

    manifest_path = root / "frames-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_ids = {
            f["image_id"]
            for v in manifest.get("videos", [])
            for f in v.get("frames", [])
            if "image_id" in f
        }
        record_ids = {p.stem for p in rec_files}
        missing_from_records = sorted(manifest_ids - record_ids)
        extra_in_records = sorted(record_ids - manifest_ids)
        if missing_from_records:
            failure_reasons.append(f"missing {len(missing_from_records)} records from frames-manifest.json")
        if extra_in_records:
            failure_reasons.append(f"found {len(extra_in_records)} unexpected records not in frames-manifest.json")

    for rec_path in rec_files:
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        except Exception as exc:
            validation_errors.append(f"{rec_path.name}: invalid JSON ({exc})")
            continue

        iid = str(rec.get("image_id") or rec_path.stem)
        st = str(rec.get("annotation_status") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1

        objs = rec.get("objects") if isinstance(rec.get("objects"), list) else []
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                try:
                    if bbox_iou_xyxy(objs[i]["bbox_xyxy"], objs[j]["bbox_xyxy"]) >= MAX_INTRA_IMAGE_IOU:
                        overlapping_box_pairs_ge_080 += 1
                except Exception:
                    pass

        src_path = Path(str(rec.get("source_path") or ""))
        if not src_path.is_file():
            missing_files.append(iid)
        else:
            actual_sha = sha256_file(src_path)
            if actual_sha != rec.get("image_sha256"):
                sha256_mismatches.append(iid)

        try:
            validate_street_test_record(rec, check_files=True)
        except ValueError as exc:
            validation_errors.append(str(exc))
            continue

        if st == "complete":
            complete_groups.add(rec["group_id"])
            time_of_day_counts[rec["time_of_day"]] = time_of_day_counts.get(rec["time_of_day"], 0) + 1
            if len(objs) > 0:
                traffic_with_plates_images += 1
            else:
                zero_plate_images += 1
                if rec["has_lookalike_distractors"] and bool(rec["note"].strip()):
                    lookalike_zero_plate_images += 1

            for obj in objs:
                total_objects += 1
                if obj["human_confirmed"] is True and obj["annotation_origin"] == "human_review":
                    human_confirmed_objects += 1
                else:
                    unconfirmed_objects += 1
                layout_counts[obj["layout"]] = layout_counts.get(obj["layout"], 0) + 1
                if obj["readability"] == "readable":
                    readable_objects += 1
                    if obj["out_of_alphabet"]:
                        out_of_alphabet_objects += 1
                    if obj["ocr_eval_eligible"]:
                        ocr_eval_eligible_objects += 1
                else:
                    unreadable_objects += 1

    complete_images = status_counts.get("complete", 0)
    complete_videos = len(complete_groups)

    if validation_errors:
        failure_reasons.append(f"{len(validation_errors)} record validation error(s)")
    if missing_files:
        failure_reasons.append(f"{len(missing_files)} missing source image file(s)")
    if sha256_mismatches:
        failure_reasons.append(f"{len(sha256_mismatches)} source image SHA-256 mismatch(es)")
    if overlapping_box_pairs_ge_080 > 0:
        failure_reasons.append(f"{overlapping_box_pairs_ge_080} intra-image box pair(s) have IoU >= 0.80")
    if status_counts.get("pending", 0) != 0:
        failure_reasons.append(f"pending records remaining: {status_counts['pending']}")
    if status_counts.get("in_review", 0) != 0:
        failure_reasons.append(f"in_review records remaining: {status_counts['in_review']}")
    if status_counts.get("uncertain", 0) != 0:
        failure_reasons.append(f"uncertain records present: {status_counts['uncertain']}")
    if status_counts.get("excluded", 0) != 0:
        failure_reasons.append(f"excluded records present: {status_counts['excluded']}")
    if complete_images != expected_complete_images:
        failure_reasons.append(
            f"complete_images={complete_images} != expected_complete_images={expected_complete_images}"
        )
    if complete_videos < min_complete_videos:
        failure_reasons.append(f"complete_videos={complete_videos} < min_complete_videos={min_complete_videos}")
    if lookalike_zero_plate_images < min_lookalike_zero_plate_images:
        failure_reasons.append(
            f"lookalike_zero_plate_images={lookalike_zero_plate_images} < "
            f"min_lookalike_zero_plate_images={min_lookalike_zero_plate_images}"
        )
    if unconfirmed_objects > 0:
        failure_reasons.append(f"{unconfirmed_objects} object(s) in complete records lack human_confirmed=True")

    report = {
        "schema": AUDIT_SCHEMA,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root.resolve()),
        "passed": len(failure_reasons) == 0,
        "expected_complete_images": expected_complete_images,
        "min_complete_videos": min_complete_videos,
        "min_lookalike_zero_plate_images": min_lookalike_zero_plate_images,
        "total_records": len(rec_files),
        "status_counts": status_counts,
        "complete_images": complete_images,
        "complete_videos": complete_videos,
        "complete_group_ids": sorted(complete_groups),
        "time_of_day_counts": time_of_day_counts,
        "traffic_with_plates_images": traffic_with_plates_images,
        "zero_plate_images": zero_plate_images,
        "lookalike_zero_plate_images": lookalike_zero_plate_images,
        "total_objects": total_objects,
        "human_confirmed_objects": human_confirmed_objects,
        "unconfirmed_objects": unconfirmed_objects,
        "all_human_confirmed": (unconfirmed_objects == 0 and complete_images > 0),
        "readable_objects": readable_objects,
        "ocr_eval_eligible_objects": ocr_eval_eligible_objects,
        "out_of_alphabet_objects": out_of_alphabet_objects,
        "unreadable_objects": unreadable_objects,
        "layout_counts": layout_counts,
        "overlapping_box_pairs_ge_080": overlapping_box_pairs_ge_080,
        "sha256_mismatches": sha256_mismatches,
        "missing_files": missing_files,
        "validation_errors": validation_errors,
        "failure_reasons": failure_reasons,
    }

    if root.is_dir():
        out_path = root / "label-audit-report.json"
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)

    return report
