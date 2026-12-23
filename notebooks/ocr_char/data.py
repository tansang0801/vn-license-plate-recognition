"""Validate immutable character annotations and derive safe YOLO inputs on CPU.

No existing annotations, source image bytes or split memberships are modified.
An accepted record is a promise of complete reviewed character annotation.
"""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

from PIL import Image

from .common import ALPHABET, VERSION, read_json, require, safe_path, sha256, write_json

SCHEMA = "ocr-char-dataset/1"
_HEX = re.compile(r"^[0-9a-fA-F]{64}$")


def _hex(value, field):
    require(isinstance(value, str) and bool(_HEX.fullmatch(value)), f"{field} must be a SHA-256 hex digest")


def _test_gate(records, allow_test):
    require(isinstance(records, list), "manifest records must be a list")
    require(allow_test or not any(isinstance(r, dict) and r.get("split") == "test" for r in records),
            "Dataset contains test records; set allow_test=True only after the frozen test protocol is authorized")


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _required(item, keys, description):
    require(isinstance(item, dict), f"{description} must be an object")
    missing = sorted(set(keys) - item.keys())
    require(not missing, f"{description} missing fields {missing}; complete the annotation package before training")


def _reference_gate(manifest, reference, diagnostic, allow_test=False):
    """Compare claimed membership with a separately trusted, pinned parent cohort.

    This function performs no image IO and is also used before ZIP extraction.
    Test reference entries deliberately contain no transcript ground truth.
    """
    if reference is None:
        return
    _required(reference, ("schema", "parent_manifest_sha256", "records", "blocked_test"), "trusted reference")
    require(reference["schema"] == "ocr-char-parent-cohort/1", "Unsupported trusted reference cohort schema")
    _hex(reference["parent_manifest_sha256"], "trusted reference parent_manifest_sha256")
    require(manifest.get("parent_manifest_sha256") == reference["parent_manifest_sha256"],
            "Annotation parent digest disagrees with trusted reference parent_manifest_sha256")
    trusted = reference["records"]
    require(isinstance(trusted, dict) and bool(trusted), "Trusted reference records must be a nonempty image_id mapping")
    blocked = reference["blocked_test"]
    _required(blocked, ("groups", "image_sha256"), "trusted reference blocked_test")
    require(isinstance(blocked["groups"], list) and all(isinstance(v, str) for v in blocked["groups"]),
            "Trusted reference blocked_test groups must be a string list")
    require(isinstance(blocked["image_sha256"], list), "Trusted reference blocked_test image_sha256 must be a list")
    for digest in blocked["image_sha256"]:
        _hex(digest, "trusted reference blocked_test image_sha256")
    test_groups = set(blocked["groups"])
    test_hashes = {v.lower() for v in blocked["image_sha256"]}
    expected_ids = {"validation": set(), "test": set()}
    base_fields = ("image_sha256", "width", "height", "group_id", "split", "source_kind")
    for image_id, expected in trusted.items():
        require(isinstance(image_id, str) and bool(image_id), "Trusted reference image_id keys must be nonempty strings")
        _required(expected, base_fields, f"trusted reference record {image_id}")
        require(expected["split"] in ("train", "validation", "test"), "Trusted reference split is invalid")
        _hex(expected["image_sha256"], "trusted reference image_sha256")
        if expected["split"] in expected_ids:
            expected_ids[expected["split"]].add(image_id)
        if expected["split"] != "test":
            _required(expected, ("text",), f"trusted reference record {image_id}")
        else:
            # Block relabelled test membership even if the blocked lists omit it.
            test_groups.add(expected["group_id"])
            test_hashes.add(expected["image_sha256"].lower())
    actual_ids = {"validation": set(), "test": set()}
    records = manifest.get("records")
    require(isinstance(records, list), "manifest records must be a list")
    for record in records:
        _required(record, ("image_id", "image_sha256", "width", "height", "group_id", "split", "source_kind", "text"), "annotation reference comparison")
        require(isinstance(record["image_id"], str) and isinstance(record["group_id"], str)
                and isinstance(record["image_sha256"], str), "Invalid annotation reference identity fields")
        if record["split"] != "test":
            require(record["group_id"] not in test_groups, "Annotation claims a blocked test group in a non-test split")
            require(record["image_sha256"].lower() not in test_hashes, "Annotation claims a blocked test image hash in a non-test split")
        image_id = record["image_id"]
        require(image_id in trusted, f"Annotation image_id is outside the trusted reference cohort: {image_id}")
        expected = trusted[image_id]
        fields = base_fields + (() if expected["split"] == "test" else ("text",))
        for field in fields:
            require(record[field] == expected[field], f"Annotation disagrees with trusted reference {field}: {image_id}")
        if expected["split"] in actual_ids:
            actual_ids[expected["split"]].add(image_id)
    if not diagnostic:
        test_only = bool(records) and all(r["split"] == "test" for r in records)
        if not test_only:
            require(actual_ids["validation"] == expected_ids["validation"],
                    "Validation cohort differs from the full trusted reference validation ID set; retain all OCR validation records or explicitly set diagnostic=True for a non-reportable subset")
        if allow_test:
            require(actual_ids["test"] == expected_ids["test"],
                    "Test cohort differs from the full trusted reference test ID set; use diagnostic=True only for an explicit diagnostic subset")


def _characters(record):
    """Check accepted annotations, never interpreting partial labels as negatives."""
    chars = record["characters"]
    require(isinstance(chars, list), "characters must be a list")
    if record["annotation_status"] != "accepted":
        return
    require(bool(chars) and len(chars) == len(record["text"]),
            f"Accepted annotation must be complete and match transcript: {record['image_id']}")
    char_ids, reading_indices, rows, class_boxes = set(), set(), set(), set()
    for char in chars:
        _required(char, ("char_id", "class_id", "character", "bbox_xyxy_native", "row_index", "reading_index"), "character annotation")
        require(isinstance(char["char_id"], str) and bool(char["char_id"]) and char["char_id"] not in char_ids,
                "char_id must be nonempty and unique within each image")
        char_ids.add(char["char_id"])
        class_id = char["class_id"]
        require(_integer(class_id) and 0 <= class_id < len(ALPHABET)
                and char["character"] == ALPHABET[class_id], "Character/class_id mapping disagrees with the 34-class alphabet (D=13, J=18, Đ=33)")
        order, row = char["reading_index"], char["row_index"]
        require(_integer(order) and order >= 0 and order not in reading_indices,
                "reading_index must be unique nonnegative integers")
        require(_integer(row) and row in (0, 1), "row_index must be 0 or 1")
        reading_indices.add(order)
        rows.add(row)
        box = char["bbox_xyxy_native"]
        require(isinstance(box, (list, tuple)) and len(box) == 4
                and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in box),
                "bbox_xyxy_native must contain four finite numeric coordinates")
        x1, y1, x2, y2 = box
        require(0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"],
                "bbox_xyxy_native must have positive area inside native image dimensions")
        class_box = (class_id, *box)
        require(class_box not in class_boxes,
                "Duplicate character class and bbox would be silently removed by the Ultralytics label loader; review this annotation")
        class_boxes.add(class_box)
    require(reading_indices == set(range(len(chars))), "reading_index must be contiguous starting at 0")
    ordered = sorted(chars, key=lambda char: char["reading_index"])
    require("".join(char["character"] for char in ordered) == record["text"],
            f"Reviewed character order does not equal transcript: {record['image_id']}")
    require(record["layout"] in ("one_row", "two_rows"), "Accepted annotations need reviewed one_row/two_rows layout")
    expected_rows = {0} if record["layout"] == "one_row" else {0, 1}
    require(rows == expected_rows and [c["row_index"] for c in ordered] == sorted(c["row_index"] for c in ordered),
            "row_index/reading_index disagree with reviewed layout")


def validate_dataset(root, allow_test=False, reference=None, diagnostic=False):
    """Return verified cohorts; test membership is checked before any image IO.

    Split leakage is checked by parent group, source byte hash, and decoded RGB
    pixels. These checks cannot prove independence of unrecorded full scenes.
    """
    root = Path(root).resolve()
    manifest_path = safe_path(root, "manifest.json")
    require(manifest_path.is_file(), f"Missing annotation manifest.json at {root}. Supply an ocr-char-dataset/1 package with reviewed character boxes; transcripts alone cannot train the character detector.")
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read annotation manifest.json: {exc}") from exc
    _required(manifest, ("schema_version", "dataset_version", "parent_manifest_sha256", "alphabet", "records"), "manifest")
    _test_gate(manifest["records"], allow_test)
    _reference_gate(manifest, reference, diagnostic, allow_test=allow_test)
    require(manifest["schema_version"] == SCHEMA, f"manifest schema_version must be {SCHEMA}")
    require(isinstance(manifest["dataset_version"], str) and bool(manifest["dataset_version"].strip()), "dataset_version must be a nonempty string")
    _hex(manifest["parent_manifest_sha256"], "parent_manifest_sha256")
    require(manifest["alphabet"] == ALPHABET, "manifest alphabet must match the exact 34-class alphabet")
    records = manifest["records"]
    require(bool(records), "Annotation records are empty; annotate and review a train/validation cohort first")
    ids, paths = set(), set()
    split_keys = {"group": {}, "image hash": {}, "pixel hash": {}}
    # Metadata first, so the test gate and annotation errors never need image IO.
    for record in records:
        _required(record, ("image_id", "image", "image_sha256", "width", "height", "group_id", "split", "source_kind", "text", "layout", "annotation_status", "characters"), "image annotation")
        for field in ("image_id", "group_id", "image"):
            require(isinstance(record[field], str) and bool(record[field].strip()), f"{field} must be a nonempty string")
        require(record["image_id"] not in ids, "image_id must be unique")
        ids.add(record["image_id"])
        path = safe_path(root, record["image"])
        require(path not in paths, "image paths must be unique")
        paths.add(path)
        _hex(record["image_sha256"], "image_sha256")
        require(record["split"] in ("train", "validation", "test"), "split must be train, validation or test")
        require(record["source_kind"] == "cropped", "source_kind must be cropped; full-scene annotations require a separate protocol")
        require(all(_integer(record[k]) and record[k] > 0 for k in ("width", "height")), "width/height must be positive integer dimensions")
        require(record["width"] >= 10 and record["height"] >= 10,
                "Native image dimensions must both be at least 10 pixels; Ultralytics drops smaller images. Review this sample in a versioned dataset before training/evaluation")
        require(isinstance(record["text"], str) and bool(record["text"])
                and all(c in ALPHABET for c in record["text"]), "text must be a nonempty transcript in the exact alphabet; resolve unsupported characters by review")
        require(record["layout"] in ("one_row", "two_rows", "unknown"), "layout must be one_row, two_rows or unknown")
        require(record["annotation_status"] in ("accepted", "needs_review", "draft"), "annotation_status must be accepted, needs_review or draft")
        _characters(record)
        for kind, value in (("group", record["group_id"]), ("image hash", record["image_sha256"].lower())):
            old_split = split_keys[kind].setdefault(value, record["split"])
            require(old_split == record["split"], f"Cross-split leakage by {kind}: {record['image_id']}")
    for record in records:
        path = safe_path(root, record["image"])
        require(path.is_file(), f"Missing image for annotation {record['image_id']}: {path}")
        require(sha256(path) == record["image_sha256"].lower(), f"Image hash mismatch: {record['image_id']}")
        try:
            with Image.open(path) as image:
                require(image.size == (record["width"], record["height"]), f"Image dimensions mismatch: {record['image_id']}")
                require(image.getexif().get(274) in (None, 1),
                        f"EXIF orientation must be absent or 1: {record['image_id']}. Create a versioned dataset normalization with rechecked native boxes, image hashes and dimensions before export; source bytes are never auto-rotated.")
                rgb = image.convert("RGB")
                pixel_hash = hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode() + rgb.tobytes()).hexdigest()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot decode native image {record['image_id']}: {exc}") from exc
        old_split = split_keys["pixel hash"].setdefault(pixel_hash, record["split"])
        require(old_split == record["split"], f"Cross-split leakage by decoded pixel hash: {record['image_id']}")
    train = [r for r in records if r["split"] == "train" and r["annotation_status"] == "accepted"]
    validation = [r for r in records if r["split"] == "validation" and r["annotation_status"] == "accepted"]
    ocr_validation = [r for r in records if r["split"] == "validation"]
    tests = [r for r in records if r["split"] == "test"]
    counts = {"train": len(train), "validation": len(validation), "ocr_validation": len(ocr_validation), "test": len(tests), "records": len(records)}
    counts["class_counts"], counts["missing_classes"] = {}, {}
    for split, cohort in (("train", train), ("validation", validation)):
        support = Counter(c["character"] for r in cohort for c in r["characters"])
        counts["class_counts"][split] = {c: support[c] for c in ALPHABET}
        counts["missing_classes"][split] = [c for c in ALPHABET if not support[c]]
    counts["annotation_status"] = dict(Counter(r["annotation_status"] for r in records))
    manifest_hash = sha256(manifest_path)
    identity = hashlib.sha256(f"{VERSION}:{manifest_hash}".encode()).hexdigest()
    return {"root": root, "records": records, "train": train, "validation": validation,
            "ocr_validation": ocr_validation, "test": tests, "manifest_sha256": manifest_hash,
            "identity": identity, "counts": counts, "allow_test": bool(allow_test),
            "reference": copy.deepcopy(reference), "diagnostic": bool(diagnostic)}


def export_yolo(ctx, work):
    """Create a new receipted derivative; verify identical repeat calls in place."""
    # Revalidate sources to detect modifications since the readiness check.
    checked = validate_dataset(ctx["root"], allow_test=ctx.get("allow_test", False),
                               reference=ctx.get("reference"), diagnostic=ctx.get("diagnostic", False))
    require(checked["identity"] == ctx["identity"], "Dataset manifest changed since validation; validate the new annotation version")
    require(checked["train"] and checked["validation"], "Annotation readiness gate: accepted complete character annotations are required in both train and validation; review the missing cohort before export/training")
    work = Path(work).absolute()
    require(not work.is_symlink(), "Derived export path must not be a symlink")
    work = work.resolve()
    require(work != checked["root"] and not checked["root"].is_relative_to(work)
            and not work.is_relative_to(checked["root"]), "Derived export must be separate from the immutable dataset root")
    receipt_path = work / "export-receipt.json"
    if work.exists():
        require(receipt_path.is_file(), f"Existing export has no receipt: {work}. Choose a new work directory; do not overwrite partial artifacts")
        receipt = read_json(receipt_path)
        require(receipt.get("identity") == checked["identity"] and receipt.get("version") == VERSION,
                "Existing export receipt belongs to a different dataset identity/version; choose a new work directory")
        files = receipt.get("files", {})
        require(isinstance(files, dict) and "data.yaml" in files and len(files) > 1, "Invalid export receipt file inventory")
        actual = {p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file() and p != receipt_path}
        label_caches = {"labels/train.cache", "labels/val.cache"}
        require(set(files).issubset(actual) and actual - set(files) <= label_caches,
                "Export files differ from receipt inventory; choose a new work directory")
        for name in actual - set(files):
            safe_path(work, name)
        for name, digest in files.items():
            path = safe_path(work, name)
            require(path.is_file() and sha256(path) == digest, f"Export hash mismatch; artifact modified since receipt: {name}")
        return work / "data.yaml"
    work.mkdir(parents=True, exist_ok=False)
    for split, cohort in (("train", checked["train"]), ("val", checked["validation"])):
        (work / "images" / split).mkdir(parents=True)
        (work / "labels" / split).mkdir(parents=True)
        for index, record in enumerate(cohort):
            # Generated names avoid unsafe IDs and basename collisions.
            source = safe_path(checked["root"], record["image"])
            suffix = source.suffix.lower()
            require(suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"), f"Unsupported YOLO image extension: {source.name}")
            stem = f"{index:08d}"
            shutil.copyfile(source, work / "images" / split / f"{stem}{suffix}")
            lines = []
            for char in sorted(record["characters"], key=lambda c: c["reading_index"]):
                x1, y1, x2, y2 = char["bbox_xyxy_native"]
                w, h = record["width"], record["height"]
                values = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
                lines.append(f"{char['class_id']} " + " ".join(f"{v:.12g}" for v in values))
            (work / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    yaml = "path: " + json.dumps(str(work), ensure_ascii=False) + "\ntrain: images/train\nval: images/val\nnc: 34\nnames:\n"
    yaml += "".join(f"  {i}: '{char}'\n" for i, char in enumerate(ALPHABET))
    (work / "data.yaml").write_text(yaml, encoding="utf-8")
    write_json(work / "annotation-receipt.json", {"schema_version": "ocr-char-export/1", "manifest_sha256": checked["manifest_sha256"], "identity": checked["identity"], "counts": checked["counts"], "records": checked["records"]})
    files = {p.relative_to(work).as_posix(): sha256(p) for p in sorted(work.rglob("*")) if p.is_file()}
    write_json(receipt_path, {"version": VERSION, "identity": checked["identity"], "files": files})
    return work / "data.yaml"


def stage_archive(archive, destination, expected_sha256, allow_test=False, reference=None, diagnostic=False):
    """Checksum/preflight a local ZIP before creating a new destination.

    Archives may contain manifest.json at root or in a single wrapper folder.
    Existing and partial destinations are retained and must be reviewed manually.
    """
    _hex(expected_sha256, "expected archive hash")
    archive, destination = Path(archive).resolve(), Path(destination).absolute()
    require(archive.is_file(), f"Archive is missing: {archive}; copy the authorized annotation ZIP locally first")
    require(sha256(archive) == expected_sha256.lower(), "Archive checksum/hash mismatch; do not extract unverified annotation bytes")
    require(not destination.exists() and not destination.is_symlink(), f"Destination already exists: {destination}. Choose a new directory or inspect partial staging manually")
    try:
        with zipfile.ZipFile(archive) as z:
            entries = z.infolist()
            require(len(entries) <= 200_000, "Archive entry count exceeds the staging limit")
            total, seen, manifest_entries = 0, set(), []
            file_paths, parent_paths = set(), set()
            for info in entries:
                name = info.filename.rstrip("/")
                safe_path(destination, name)
                canonical = PurePosixPath(name).as_posix().casefold()
                require(canonical not in seen, f"Duplicate archive path: {name}")
                seen.add(canonical)
                parents = {str(p).casefold() for p in PurePosixPath(name).parents if str(p) != "."}
                require(not parents.intersection(file_paths) and not (not info.is_dir() and canonical in parent_paths),
                        f"Archive file/directory path conflict: {name}")
                parent_paths.update(parents)
                if not info.is_dir():
                    file_paths.add(canonical)
                mode = (info.external_attr >> 16) & 0xFFFF
                require(not stat.S_ISLNK(mode) and (stat.S_IFMT(mode) in (0, stat.S_IFREG, stat.S_IFDIR)), f"Archive links/special files are forbidden: {name}")
                require(not info.flag_bits & 1, f"Encrypted archive payload is unsupported: {name}")
                require(allow_test or not any(p.casefold() in ("test", "tests", "testing") for p in PurePosixPath(name).parts[:-1] + ((PurePosixPath(name).name,) if info.is_dir() else ())),
                        "Archive contains test payload; allow_test=True is required before extraction")
                total += info.file_size
                require(info.file_size <= 2 * 1024**3 and total <= 20 * 1024**3,
                        "Archive declared uncompressed size exceeds staging limit")
                require(info.file_size <= 1024**2 or info.file_size / max(info.compress_size, 1) <= 1000,
                        "Archive compression ratio exceeds staging limit")
                if PurePosixPath(name).name == "manifest.json" and not info.is_dir():
                    require(info.file_size <= 256 * 1024**2, "Annotation manifest is too large")
                    manifest_entries.append(info)
            require(len(manifest_entries) == 1, "Archive must contain exactly one annotation manifest.json")
            manifest_info = manifest_entries[0]
            manifest = json.loads(z.read(manifest_info).decode("utf-8"))
            require(isinstance(manifest, dict), "Archive manifest must be an object")
            _test_gate(manifest.get("records"), allow_test)
            _reference_gate(manifest, reference, diagnostic, allow_test=allow_test)
            prefix = PurePosixPath(manifest_info.filename).parent
            require(str(prefix) == "." or all(PurePosixPath(i.filename).is_relative_to(prefix) for i in entries),
                    "Archive payload must share the annotation manifest root")
            # No extractall: every member is validated and copied explicitly.
            destination.mkdir(parents=True, exist_ok=False)
            for info in entries:
                target = safe_path(destination, info.filename.rstrip("/"))
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, 1024 * 1024)
    except (zipfile.BadZipFile, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid annotation ZIP: {exc}; inspect any partial destination before retrying") from exc
    root = destination if str(prefix) == "." else safe_path(destination, str(prefix))
    validate_dataset(root, allow_test=allow_test, reference=reference, diagnostic=diagnostic)
    return root.resolve()
