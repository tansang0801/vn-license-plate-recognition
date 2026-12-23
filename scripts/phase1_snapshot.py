"""Build a read-only Phase 1 snapshot for the Vietnamese plate sources.

The source tree is never written. All derived artifacts are staged outside the raw
root and published under a content-addressed snapshot directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
import tempfile
import unicodedata
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Sequence

from PIL import Image, UnidentifiedImageError


SCHEMA_VERSION = "p01.1.0.0"
POLICY_VERSION = "p01-policy-draft-v1"
CANONICAL_SERIALIZATION = "cs1"
SOURCE_IDS = tuple(f"data{index}" for index in range(1, 7))
REPORT_RELATIVE = PurePosixPath("audit/_raw/_report")
READ_CHUNK_SIZE = 1024 * 1024

ENUMS: dict[str, list[str]] = {
    "verification_status": ["verified", "not-verified"],
    "pairing_status": ["paired", "missing", "orphan", "ambiguous", "not_applicable"],
    "decode_status": ["valid_image", "decode_failed", "not_applicable"],
    "file_kind": ["image", "label", "yaml", "readme", "other"],
    "gate_status": ["PASS", "FAIL", "BLOCKED", "NOT_RUN"],
    "status": ["include", "exclude", "conditional", "pending-review"],
    "use_type": ["positive", "negative", "hard-negative", "auxiliary", "OCR-only"],
    "review_status": [
        "pending-review",
        "reviewed",
        "needs-adjudication",
        "approved",
        "rejected",
        "deferred",
    ],
    "relation_type": [
        "same_bytes",
        "same_frame_variant",
        "same_identity",
        "same_sequence",
        "same_camera",
        "uncertain_relation",
        "rejected_match",
    ],
    "edge_status": ["candidate", "confirmed", "rejected", "deferred"],
    "split": ["train", "val", "test"],
    "coverage_status": ["sufficient", "limited", "absent"],
    "quality_assessment": ["unusable", "difficult-but-valid", "good-quality", "unknown"],
    "promotion_status": ["not-ready", "data-ready", "benchmark-ready"],
}

REASON_CODES = {
    "SOURCE_DRIFT": "Source path, bytes, size, or mtime changed.",
    "SNAPSHOT_VERIFIED": "File matched the locked snapshot and audit evidence.",
    "AUDIT_MISMATCH": "Current observation differs from the existing audit.",
    "PATH_COLLISION": "NFC/case-folded relative paths collide.",
    "PAIR_MISSING": "An image has no unique corresponding label.",
    "PAIR_ORPHAN": "A label has no unique corresponding image.",
    "PAIR_AMBIGUOUS": "Pairing key maps to more than one candidate.",
    "SCHEMA_INVALID": "Artifact or source record violates the contract.",
    "READ_ERROR": "A file could not be read or decoded as required.",
    "EVIDENCE_MISSING": "Required hashed evidence is missing.",
    "VN_TARGET_CONFIRMED": "Human-confirmed Vietnamese target.",
    "NON_TARGET_CONFIRMED": "Human-confirmed non-target.",
    "SEMANTIC_UNKNOWN": "Semantic target status remains unknown.",
    "FOREIGN_EXCLUDED": "Foreign plate excluded by approved policy.",
    "FOREIGN_HARD_NEGATIVE": "Foreign plate approved as hard negative.",
    "MIXED_COUNTRY": "Image contains mixed country semantics.",
    "DEPICTED_AUXILIARY": "Depicted plate retained only as auxiliary data.",
    "LOOSE_AUXILIARY": "Loose plate retained only as auxiliary data.",
    "COLLAGE_AUXILIARY": "Collage retained only as auxiliary data.",
    "OCR_ONLY": "Source or item is restricted to OCR use.",
    "NEW_PLATE_ANNOTATION_REQUIRED": "A new whole-plate annotation is required.",
    "CLASS_MAPPING_UNKNOWN": "Class meaning has not been approved.",
    "LICENSE_CONFLICT": "Source license metadata conflicts.",
    "USAGE_NOT_VERIFIED": "Intended use or usage rights are not verified.",
    "VARIANT_SUSPECTED": "Variant lineage is suspected, not confirmed.",
    "VARIANT_CONFIRMED": "Variant lineage is confirmed.",
    "ORIGINAL_NOT_VERIFIED": "Original pre-transform image is not verified.",
    "STRETCH_TRAIN_ONLY": "Stretched source is restricted to train by policy.",
    "EXACT_BYTES": "Files have exact matching bytes.",
    "PHASH_CANDIDATE": "pHash created a relation candidate.",
    "METADATA_CANDIDATE": "Metadata created a relation candidate.",
    "ORB_CANDIDATE": "ORB created a relation candidate.",
    "RELATION_CONFIRMED": "Relation was human-confirmed.",
    "RELATION_REJECTED": "Relation was human-rejected.",
    "RELATION_UNRESOLVED": "Relation remains unresolved.",
    "GRAPH_BRIDGE_REVIEW": "Graph bridge requires review.",
    "LABEL_CONFLICT": "Annotations conflict for related occurrences.",
    "REPRESENTATIVE_SELECTED": "Representative was selected with evidence.",
    "REDUNDANT_OCCURRENCE": "Occurrence was approved as redundant.",
    "POLYGON_TO_BOX": "Approved polygon was converted to a box.",
    "POLYGON_OUT_OF_RANGE": "Polygon contains out-of-range coordinates.",
    "GEOMETRY_INVALID": "Annotation geometry is invalid.",
    "ROUNDTRIP_FAILED": "Annotation serialization round-trip failed.",
    "DUPLICATE_BOX": "Duplicate annotation box requires disposition.",
    "MISSING_ANNOTATION": "Expected target annotation is missing.",
    "EMPTY_NEGATIVE_CONFIRMED": "Empty label was confirmed as a negative.",
    "EMPTY_AMBIGUOUS": "Empty label remains ambiguous.",
    "ANNOTATION_APPROVED": "Annotation was human-approved.",
    "TRUNCATED": "Target is truncated at an image boundary.",
    "OCCLUDED": "Target is occluded.",
    "UNREADABLE_LOCALIZABLE": "Target is unreadable but localizable.",
    "QUALITY_REVIEW_SIGNAL": "Metric is a review signal only.",
    "DIFFICULT_VALID": "Difficult image was retained as valid.",
    "UNUSABLE_CONFIRMED": "Image was human-confirmed unusable.",
    "PIXEL_ANALYSIS": "Record contains plate-pixel analysis.",
    "RESOLUTION_PENDING": "Input resolution remains unapproved.",
    "COVERAGE_GAP": "Required coverage is missing or limited.",
    "SAMPLE_SELECTED": "Record was selected under a reproducible sample rule.",
    "NEW_ACQUISITION_REQUIRED": "A new acquisition is required.",
    "NEGATIVE_CONFIRMED": "Negative role was human-confirmed.",
    "HARD_NEGATIVE_CONFIRMED": "Hard-negative role was human-confirmed.",
    "INCLUDE_APPROVED": "Inclusion was human-approved.",
    "EXCLUDED_DEFERRED": "Exclusion or deferral was recorded.",
    "CALIBRATION_EXCLUDED_FROM_TEST": "Calibration family is forbidden from test.",
    "GROUP_ASSIGNED": "Leakage group was assigned atomically.",
    "SPLIT_INFEASIBLE": "Approved split constraints are infeasible.",
    "LEAKAGE_FOUND": "Cross-split leakage was found.",
    "TEST_CONTAMINATED": "Test independence was compromised.",
    "BUILD_VERIFIED": "Dataset build was reproduced and verified.",
    "BUILD_MISMATCH": "Dataset rebuild differs from its receipt.",
    "PUBLISH_BLOCKED": "Dataset publication is blocked.",
    "ROLLBACK_POINTER": "Artifact records a rollback pointer.",
    "BASELINE_INVALIDATED": "Baseline evidence no longer matches inputs.",
    "GATE_FAILED": "One or more required gates failed.",
    "HUMAN_SIGNOFF_MISSING": "Required human sign-off is absent.",
    "PROMOTION_APPROVED": "Promotion was approved by the responsible humans.",
}

MANIFEST_FIELDS = [
    "schema_version",
    "snapshot_id",
    "artifact_version",
    "policy_version",
    "reason_codes",
    "evidence_refs",
    "verification_status",
    "supersedes_id",
    "source_file_id",
    "source_id",
    "relative_path",
    "absolute_path",
    "path_collision_key",
    "file_kind",
    "source_sha256",
    "size_bytes",
    "mtime_ns",
    "audit_file_id",
    "decode_status",
    "format",
    "mode",
    "frames",
    "decode_error",
    "warnings",
    "changed_during_read",
    "width",
    "height",
    "exif_orientation",
    "image_id",
    "content_id",
    "old_split",
    "paired_label_file_id",
    "pairing_status",
]


class Phase1Error(RuntimeError):
    """Base error for Phase 1 execution failures."""


class SnapshotDrift(Phase1Error):
    """Raised when raw content changes during a read."""


class PairingError(Phase1Error):
    """Raised when eligible image-label pairing is not one-to-one."""


class SchemaError(Phase1Error):
    """Raised when generated data violates the Phase 1 contract."""


@dataclass(frozen=True)
class Config:
    raw_root: Path
    audit_root: Path
    output_root: Path
    owner: str | None = None
    intended_use: str | None = None
    calibration_definition: str | None = None
    semantic_scope: str | None = None


@dataclass
class FileRecord:
    source_file_id: str
    source_id: str
    relative_path: str
    absolute_path: str
    path_collision_key: str
    file_kind: str
    source_sha256: str
    size_bytes: int
    mtime_ns: int
    audit_file_id: str | None
    decode_status: str
    format: str | None
    mode: str | None
    frames: int | None
    decode_error: str | None
    warnings: list[str]
    changed_during_read: bool
    width: int | None
    height: int | None
    exif_orientation: int | None
    image_id: str | None
    content_id: str | None
    old_split: str | None
    paired_label_file_id: str | None = None
    pairing_status: str = "not_applicable"
    reason_codes: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    verification_status: str = "not-verified"


@dataclass(frozen=True)
class AuditRow:
    file_id: str
    relative_path: str
    sha256: str
    size_bytes: int
    mtime_ns: int
    decode_status: str
    width: int | None
    height: int | None
    format: str | None
    frames: int | None
    mode: str | None


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def normalize_relative(path: str | Path) -> str:
    text = str(path).replace("\\", "/")
    normalized = PurePosixPath(text).as_posix()
    if normalized.startswith("../") or normalized == ".." or "/../" in normalized:
        raise SchemaError(f"Relative path escapes root: {path}")
    return normalized


def collision_key(relative_path: str) -> str:
    return unicodedata.normalize("NFC", relative_path).casefold()


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def validate_roots(config: Config) -> None:
    raw = config.raw_root.resolve(strict=True)
    audit = config.audit_root.resolve(strict=True)
    output = config.output_root.resolve(strict=False)
    if not is_relative_to(audit, raw):
        raise SchemaError(f"Audit root is outside raw root: {audit}")
    if is_relative_to(output, raw) or output == raw:
        raise SchemaError(f"Output root resolves inside raw root: {output}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(READ_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_files(root: Path, excluded_root: Path | None = None) -> Iterator[Path]:
    root = root.resolve(strict=True)
    excluded = excluded_root.resolve(strict=True) if excluded_root else None
    stack = [root]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            ordered = sorted(entries, key=lambda entry: unicodedata.normalize("NFC", entry.name))
        for entry in reversed(ordered):
            path = Path(entry.path)
            if excluded is not None and (path.resolve(strict=False) == excluded or is_relative_to(path.resolve(strict=False), excluded)):
                continue
            if entry.is_symlink():
                raise SchemaError(f"Symlink/reparse entry is not allowed: {path}")
            entry_stat = entry.stat(follow_symlinks=False)
            if getattr(entry_stat, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                raise SchemaError(f"Reparse entry is not allowed: {path}")
            if entry.is_dir(follow_symlinks=False):
                stack.append(path)
            elif entry.is_file(follow_symlinks=False):
                yield path
            else:
                raise SchemaError(f"Unsupported filesystem entry: {path}")


def optional_int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None


def optional_text(value: str | None) -> str | None:
    return value if value not in (None, "") else None


def load_audit_inventory(path: Path) -> dict[str, AuditRow]:
    required = {
        "file_id",
        "relative_path",
        "sha256",
        "size_bytes",
        "mtime_ns",
        "decode_status",
        "width",
        "height",
        "format",
        "frames",
        "mode",
    }
    result: dict[str, AuditRow] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise SchemaError(f"Audit inventory schema missing fields: {sorted(required)}")
        for row in reader:
            relative = normalize_relative(row["relative_path"])
            if relative in result:
                raise SchemaError(f"Duplicate audit relative_path: {relative}")
            result[relative] = AuditRow(
                file_id=row["file_id"],
                relative_path=relative,
                sha256=row["sha256"].lower(),
                size_bytes=int(row["size_bytes"]),
                mtime_ns=int(row["mtime_ns"]),
                decode_status=row["decode_status"],
                width=optional_int(row["width"]),
                height=optional_int(row["height"]),
                format=optional_text(row["format"]),
                frames=optional_int(row["frames"]),
                mode=optional_text(row["mode"]),
            )
    return result


def source_and_split(relative_path: str) -> tuple[str, str | None]:
    parts = PurePosixPath(relative_path).parts
    if not parts or parts[0] not in SOURCE_IDS:
        raise SchemaError(f"Unregistered source path: {relative_path}")
    source = parts[0]
    split: str | None = None
    if source in {"data1", "data2", "data4", "data5"} and len(parts) >= 3:
        if parts[1] in {"train", "valid", "val", "test"} and parts[2] in {"images", "labels"}:
            split = "val" if parts[1] == "valid" else parts[1]
    elif source in {"data3", "data6"} and len(parts) >= 3:
        if parts[1] in {"images", "labels"} and parts[2] in {"train", "valid", "val", "test"}:
            split = "val" if parts[2] == "valid" else parts[2]
    return source, split


def structural_kind(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    lowered_name = path.name.casefold()
    parts = tuple(part.casefold() for part in path.parts)
    if "labels" in parts and path.suffix.casefold() == ".txt":
        return "label"
    if path.suffix.casefold() in {".yaml", ".yml"}:
        return "yaml"
    if lowered_name.startswith("readme"):
        return "readme"
    return "other"


def decode_file(path: Path, expected_non_image: bool) -> dict[str, Any]:
    caught: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("always")
            with Image.open(path) as image:
                image_format = image.format
                image.verify()
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode = image.mode
                frames = getattr(image, "n_frames", 1)
                orientation = image.getexif().get(274)
            caught = [f"{item.category.__name__}: {item.message}" for item in warning_records]
        if width <= 0 or height <= 0 or frames <= 0:
            raise OSError("Image dimensions and frame count must be positive")
        return {
            "decode_status": "valid_image",
            "format": image_format,
            "mode": mode,
            "frames": int(frames),
            "decode_error": None,
            "warnings": caught,
            "width": int(width),
            "height": int(height),
            "exif_orientation": int(orientation) if orientation is not None else None,
        }
    except UnidentifiedImageError as exc:
        if expected_non_image:
            return {
                "decode_status": "not_applicable",
                "format": None,
                "mode": None,
                "frames": None,
                "decode_error": None,
                "warnings": caught,
                "width": None,
                "height": None,
                "exif_orientation": None,
            }
        return {
            "decode_status": "decode_failed",
            "format": None,
            "mode": None,
            "frames": None,
            "decode_error": f"{type(exc).__name__}: {exc}",
            "warnings": caught,
            "width": None,
            "height": None,
            "exif_orientation": None,
        }
    except (OSError, ValueError, SyntaxError) as exc:
        return {
            "decode_status": "decode_failed",
            "format": None,
            "mode": None,
            "frames": None,
            "decode_error": f"{type(exc).__name__}: {exc}",
            "warnings": caught,
            "width": None,
            "height": None,
            "exif_orientation": None,
        }


def source_file_id(source_id: str, relative_path: str, sha256: str) -> str:
    return hashlib.sha256(canonical_bytes([source_id, relative_path, sha256])).hexdigest()


def scan_sources(config: Config, audit: dict[str, AuditRow]) -> tuple[list[FileRecord], list[dict[str, Any]]]:
    records: list[FileRecord] = []
    deltas: list[dict[str, Any]] = []
    observed_paths: set[str] = set()
    collision_paths: dict[str, str] = {}
    for path in regular_files(config.raw_root, config.audit_root):
        resolved = path.resolve(strict=True)
        if not is_relative_to(resolved, config.raw_root.resolve(strict=True)):
            raise SchemaError(f"Resolved source escapes raw root: {path}")
        relative = normalize_relative(path.relative_to(config.raw_root))
        observed_paths.add(relative)
        key = collision_key(relative)
        previous = collision_paths.get(key)
        if previous is not None and previous != relative:
            raise SchemaError(f"PATH_COLLISION: {previous!r} and {relative!r}")
        collision_paths[key] = relative
        source, old_split = source_and_split(relative)
        kind = structural_kind(relative)
        before = path.stat()
        digest = file_sha256(path)
        decoded = decode_file(path, expected_non_image=kind != "other")
        after = path.stat()
        changed = before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
        if changed:
            raise SnapshotDrift(f"SOURCE_DRIFT during read: {path}")
        if decoded["decode_status"] == "valid_image":
            kind = "image"
        elif kind == "other":
            decoded["decode_status"] = "decode_failed"
            if decoded["decode_error"] is None:
                decoded["decode_error"] = "Unrecognized regular file has no registered non-image kind"
        audit_row = audit.get(relative)
        evidence_refs = [f"audit:inventory:{audit_row.file_id}"] if audit_row else []
        reasons: list[str] = []
        verification = "not-verified"
        if audit_row is None:
            reasons.extend(["AUDIT_MISMATCH", "EVIDENCE_MISSING"])
        else:
            comparisons = {
                "sha256": (audit_row.sha256, digest),
                "size_bytes": (audit_row.size_bytes, before.st_size),
                "mtime_ns": (audit_row.mtime_ns, before.st_mtime_ns),
            }
            mismatches = {name: values for name, values in comparisons.items() if values[0] != values[1]}
            if mismatches:
                reasons.extend(["SOURCE_DRIFT", "AUDIT_MISMATCH"])
                for metric, (expected, observed) in mismatches.items():
                    deltas.append(
                        {
                            "source_ref": evidence_refs[0],
                            "metric": metric,
                            "expected": expected,
                            "observed": observed,
                            "severity": "blocker",
                            "resolution": "new_snapshot_required",
                            "approved_by": None,
                        }
                    )
            else:
                reasons.append("SNAPSHOT_VERIFIED")
                verification = "verified"
            audit_decode = "not_applicable" if audit_row.decode_status == "non_image_or_unrecognized" else audit_row.decode_status
            decode_comparisons = {
                "decode_status": (audit_decode, decoded["decode_status"]),
                "format": (audit_row.format, decoded["format"]),
                "width": (audit_row.width, decoded["width"]),
                "height": (audit_row.height, decoded["height"]),
                "frames": (audit_row.frames, decoded["frames"]),
                "mode": (audit_row.mode, decoded["mode"]),
            }
            for metric, (expected, observed) in decode_comparisons.items():
                if expected != observed:
                    deltas.append(
                        {
                            "source_ref": evidence_refs[0],
                            "metric": metric,
                            "expected": expected,
                            "observed": observed,
                            "severity": "blocker",
                            "resolution": "pending-review",
                            "approved_by": None,
                        }
                    )
                    if "AUDIT_MISMATCH" not in reasons:
                        reasons.append("AUDIT_MISMATCH")
                    verification = "not-verified"
        file_id = source_file_id(source, relative, digest)
        records.append(
            FileRecord(
                source_file_id=file_id,
                source_id=source,
                relative_path=relative,
                absolute_path=str(resolved),
                path_collision_key=key,
                file_kind=kind,
                source_sha256=digest,
                size_bytes=before.st_size,
                mtime_ns=before.st_mtime_ns,
                audit_file_id=audit_row.file_id if audit_row else None,
                decode_status=decoded["decode_status"],
                format=decoded["format"],
                mode=decoded["mode"],
                frames=decoded["frames"],
                decode_error=decoded["decode_error"],
                warnings=decoded["warnings"],
                changed_during_read=changed,
                width=decoded["width"],
                height=decoded["height"],
                exif_orientation=decoded["exif_orientation"],
                image_id=file_id if kind == "image" else None,
                content_id=digest if kind == "image" else None,
                old_split=old_split,
                reason_codes=sorted(set(reasons)),
                evidence_refs=evidence_refs,
                verification_status=verification,
            )
        )
    for relative, audit_row in audit.items():
        if relative not in observed_paths:
            deltas.append(
                {
                    "source_ref": f"audit:inventory:{audit_row.file_id}",
                    "metric": "path_removed",
                    "expected": relative,
                    "observed": None,
                    "severity": "blocker",
                    "resolution": "new_snapshot_required",
                    "approved_by": None,
                }
            )
    records.sort(key=lambda record: (record.source_id, record.relative_path))
    return records, deltas


def pairing_key(relative_path: str, file_kind: str) -> tuple[str, str, str] | None:
    path = PurePosixPath(relative_path)
    parts = path.parts
    if not parts or parts[0] not in SOURCE_IDS or file_kind not in {"image", "label"}:
        return None
    source = parts[0]
    expected_folder = "images" if file_kind == "image" else "labels"
    if source in {"data1", "data2", "data4", "data5"}:
        if len(parts) < 4 or parts[2].casefold() != expected_folder:
            return None
        split = "val" if parts[1].casefold() == "valid" else parts[1].casefold()
        tail = PurePosixPath(*parts[3:])
    else:
        if len(parts) < 4 or parts[1].casefold() != expected_folder:
            return None
        split = "val" if parts[2].casefold() == "valid" else parts[2].casefold()
        tail = PurePosixPath(*parts[3:])
    if split not in {"train", "val", "test"}:
        return None
    stem_path = tail.with_suffix("").as_posix()
    return source, split, unicodedata.normalize("NFC", stem_path).casefold()


def apply_pairing(records: list[FileRecord]) -> list[dict[str, Any]]:
    images: dict[tuple[str, str, str], list[FileRecord]] = {}
    labels: dict[tuple[str, str, str], list[FileRecord]] = {}
    issues: list[dict[str, Any]] = []
    for record in records:
        key = pairing_key(record.relative_path, record.file_kind)
        if record.file_kind in {"image", "label"} and key is None:
            record.pairing_status = "missing" if record.file_kind == "image" else "orphan"
            code = "PAIR_MISSING" if record.file_kind == "image" else "PAIR_ORPHAN"
            record.reason_codes = sorted(set(record.reason_codes + [code]))
            issues.append({"source_file_id": record.source_file_id, "relative_path": record.relative_path, "reason_code": code})
        elif key is not None:
            (images if record.file_kind == "image" else labels).setdefault(key, []).append(record)
    for key in sorted(set(images) | set(labels)):
        image_rows = images.get(key, [])
        label_rows = labels.get(key, [])
        if len(image_rows) == 1 and len(label_rows) == 1:
            image = image_rows[0]
            label = label_rows[0]
            image.paired_label_file_id = label.source_file_id
            image.pairing_status = "paired"
            label.pairing_status = "paired"
            continue
        if not label_rows:
            status, code = "missing", "PAIR_MISSING"
            affected = image_rows
        elif not image_rows:
            status, code = "orphan", "PAIR_ORPHAN"
            affected = label_rows
        else:
            status, code = "ambiguous", "PAIR_AMBIGUOUS"
            affected = image_rows + label_rows
        for record in affected:
            record.pairing_status = status
            record.reason_codes = sorted(set(record.reason_codes + [code]))
            issues.append(
                {
                    "source_file_id": record.source_file_id,
                    "relative_path": record.relative_path,
                    "reason_code": code,
                    "pairing_key": list(key),
                    "image_candidates": [item.source_file_id for item in image_rows],
                    "label_candidates": [item.source_file_id for item in label_rows],
                }
            )
    return issues


def locked_record(record: FileRecord) -> dict[str, Any]:
    value = asdict(record)
    value.pop("absolute_path")
    return value


def snapshot_fingerprint(records: Sequence[FileRecord]) -> str:
    payload = [
        [record.relative_path, record.source_sha256, record.size_bytes, record.mtime_ns]
        for record in sorted(records, key=lambda item: item.relative_path)
    ]
    return canonical_hash(payload)


def report_state(audit_root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in regular_files(audit_root):
        before = path.stat()
        digest = file_sha256(path)
        after = path.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise SnapshotDrift(f"Audit report changed during read: {path}")
        rows.append(
            {
                "relative_path": normalize_relative(path.relative_to(audit_root)),
                "sha256": digest,
                "size_bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns,
            }
        )
    return sorted(rows, key=lambda row: row["relative_path"])


def verify_report_manifest(audit_root: Path, state: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest_path = audit_root / "report_manifest.csv"
    if not manifest_path.is_file():
        return [{"metric": "report_manifest_missing", "severity": "blocker"}]
    actual = {row["relative_path"]: row for row in state}
    deltas: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            relative = normalize_relative(row["report_file"])
            observed = actual.get(relative)
            if observed is None:
                deltas.append({"metric": "report_file_missing", "expected": relative, "observed": None, "severity": "blocker"})
                continue
            for metric, expected in (("sha256", row["sha256"].lower()), ("size_bytes", int(row["size_bytes"]))):
                if observed[metric] != expected:
                    deltas.append(
                        {
                            "metric": f"report_{metric}",
                            "expected": expected,
                            "observed": observed[metric],
                            "report_file": relative,
                            "severity": "blocker",
                        }
                    )
    return deltas


def state_payload(records: Sequence[FileRecord], reports: list[dict[str, Any]], observed_at: str) -> dict[str, Any]:
    source_rows = sorted(
        [record.relative_path, record.source_sha256, record.size_bytes, record.mtime_ns]
        for record in records
    )
    report_rows = sorted(
        [row["relative_path"], row["sha256"], row["size_bytes"], row["mtime_ns"]]
        for row in reports
    )
    tree_rows = source_rows + [
        [f"{REPORT_RELATIVE.as_posix()}/{row[0]}", row[1], row[2], row[3]]
        for row in report_rows
    ]
    tree_rows.sort()
    return {
        "observed_at": observed_at,
        "source_file_count": len(source_rows),
        "report_file_count": len(report_rows),
        "source_fingerprint": canonical_hash(source_rows),
        "report_fingerprint": canonical_hash(report_rows),
        "tree_fingerprint": canonical_hash(tree_rows),
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def truthy(value: str) -> bool:
    return value.casefold() in {"1", "true", "yes"}


def audit_metric_reconciliation(
    audit_root: Path,
    records: Sequence[FileRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exact = read_csv_rows(audit_root / "exact_duplicate_groups.csv")
    exact_conflicts = read_csv_rows(audit_root / "exact_duplicate_label_disagreements.csv")
    near_groups = read_csv_rows(audit_root / "near_duplicate_groups.csv")
    near_edges = read_csv_rows(audit_root / "near_duplicate_edges.csv")
    phash = read_csv_rows(audit_root / "phash_candidate_pairs.csv")
    labels = read_csv_rows(audit_root / "existing_label_audit.csv")
    review_queue = read_csv_rows(audit_root / "manual_review_queue.csv")
    visual_samples = read_csv_rows(audit_root / "manual_stratified_sample_review.csv")
    image_counts = {
        source: sum(record.file_kind == "image" and record.source_id == source for record in records)
        for source in SOURCE_IDS
    }
    exact_cross = {
        row["group_id"] for row in exact if truthy(row["cross_old_split"])
    }
    near_cross = {
        row["group_id"] for row in near_groups if truthy(row["cross_old_split"])
    }
    observed = {
        "source_files": len(records),
        "valid_images": sum(record.file_kind == "image" for record in records),
        **{f"{source}_images": count for source, count in image_counts.items()},
        "exact_groups": len({row["group_id"] for row in exact}),
        "exact_members": len(exact),
        "exact_redundant_bytes": sum(
            int(next(row["group_size"] for row in exact if row["group_id"] == group_id)) - 1
            for group_id in {row["group_id"] for row in exact}
        ),
        "exact_label_conflict_groups": len({row["exact_group_id"] for row in exact_conflicts}),
        "exact_cross_old_split_groups": len(exact_cross),
        "near_groups": len({row["group_id"] for row in near_groups}),
        "near_members": len(near_groups),
        "near_edges": len(near_edges),
        "near_cross_old_split_groups": len(near_cross),
        "phash_candidates": len(phash),
        "phash_unconfirmed": sum(row["final_status"] == "similarity_only_unconfirmed" for row in phash),
        "empty_labels": sum(truthy(row["empty"]) for row in labels),
        "polygon_issue_files": sum(bool(row["syntax_issues"].strip()) for row in labels),
        "manual_review_queue": len(review_queue),
        "visual_samples": len(visual_samples),
    }
    expected = {
        "source_files": 24211,
        "valid_images": 12099,
        "data1_images": 1005,
        "data2_images": 976,
        "data3_images": 4578,
        "data4_images": 1748,
        "data5_images": 1510,
        "data6_images": 2282,
        "exact_groups": 43,
        "exact_members": 87,
        "exact_redundant_bytes": 44,
        "exact_label_conflict_groups": 43,
        "exact_cross_old_split_groups": 15,
        "near_groups": 797,
        "near_members": 2001,
        "near_edges": 1617,
        "near_cross_old_split_groups": 257,
        "phash_candidates": 93599,
        "phash_unconfirmed": 91982,
        "empty_labels": 50,
        "polygon_issue_files": 6,
        "manual_review_queue": 8399,
        "visual_samples": 155,
    }
    results = [
        {"metric": metric, "expected": expected[metric], "observed": observed[metric], "matched": expected[metric] == observed[metric]}
        for metric in expected
    ]
    deltas = [
        {
            "source_ref": f"audit:metric:{item['metric']}",
            "metric": item["metric"],
            "expected": item["expected"],
            "observed": item["observed"],
            "severity": "blocker",
            "resolution": "pending-review",
            "approved_by": None,
        }
        for item in results
        if not item["matched"]
    ]
    return results, deltas


def contract_core() -> dict[str, Any]:
    common = {
        "schema_version": ("string", False, "P01", "Known schema revision"),
        "snapshot_id": ("string", False, "P01", "Full locked snapshot digest"),
        "artifact_version": ("string", False, "artifact owner", "Canonical payload digest"),
        "policy_version": ("string", False, "P01/human", "No implicit code policy"),
        "reason_codes": ("array[string]", False, "producer", "Registry values only"),
        "evidence_refs": ("array[string]", False, "producer", "Registered hashed evidence"),
        "verification_status": ("enum", False, "producer/reviewer", "verified or not-verified"),
        "supersedes_id": ("string", True, "producer", "Append-only revision link"),
    }
    manifest = {
        "source_file_id": ("string", False, "P01", "SHA256 canonical source/path/content tuple"),
        "source_id": ("string", False, "source registry", "data1 through data6"),
        "relative_path": ("string", False, "walk", "Forward slash, no parent traversal"),
        "absolute_path": ("string", False, "P01", "Resolves inside raw; excluded from digests"),
        "path_collision_key": ("string", False, "P01", "NFC(relative_path).casefold()"),
        "file_kind": ("enum", False, "adapter/decoder", "Registered file kind"),
        "source_sha256": ("hex64", False, "P01", "Full byte digest"),
        "size_bytes": ("int64", False, "stat", "Non-negative and stable during read"),
        "mtime_ns": ("int64", False, "stat", "Integer nanoseconds and stable during read"),
        "audit_file_id": ("string", True, "audit", "FK to audit inventory when available"),
        "decode_status": ("enum", False, "decoder", "No silent decode failure"),
        "format": ("string", True, "decoder", "Content-derived image format"),
        "mode": ("string", True, "decoder", "Stored image mode"),
        "frames": ("int", True, "decoder", "Positive for images"),
        "decode_error": ("string", True, "decoder", "Cause retained on failure"),
        "warnings": ("array[string]", False, "decoder", "All decoder warnings"),
        "changed_during_read": ("bool", False, "P01", "True blocks snapshot"),
        "width": ("int", True, "decoder", "Positive for valid images"),
        "height": ("int", True, "decoder", "Positive for valid images"),
        "exif_orientation": ("int", True, "decoder", "Unknown remains null"),
        "image_id": ("string", True, "P01", "Equals source_file_id for images"),
        "content_id": ("hex64", True, "P01", "Equals source_sha256 for images"),
        "old_split": ("string", True, "adapter", "Provenance only"),
        "paired_label_file_id": ("string", True, "pairing", "FK to unique label"),
        "pairing_status": ("enum", False, "P01", "Registered pairing status"),
    }
    fields = {
        name: {"type": values[0], "nullable": values[1], "owner_phase": values[2], "invariant": values[3]}
        for name, values in {**common, **manifest}.items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "canonical_serialization": CANONICAL_SERIALIZATION,
        "fields": fields,
        "enums": ENUMS,
        "reason_code_registry": REASON_CODES,
        "source_registry": list(SOURCE_IDS),
        "snapshot_hash_excludes": ["snapshot_id", "artifact_version", "absolute_path", "run_metadata"],
    }


def validate_records(records: Sequence[FileRecord]) -> list[str]:
    errors: list[str] = []
    ids: set[str] = set()
    collisions: set[str] = set()
    labels = {record.source_file_id for record in records if record.file_kind == "label"}
    for record in records:
        if record.source_file_id in ids:
            errors.append(f"duplicate source_file_id:{record.source_file_id}")
        ids.add(record.source_file_id)
        if record.path_collision_key in collisions:
            errors.append(f"duplicate path_collision_key:{record.path_collision_key}")
        collisions.add(record.path_collision_key)
        if record.source_id not in SOURCE_IDS:
            errors.append(f"unknown source_id:{record.source_id}")
        if record.decode_status not in ENUMS["decode_status"]:
            errors.append(f"unknown decode_status:{record.relative_path}")
        if record.file_kind not in ENUMS["file_kind"]:
            errors.append(f"unknown file_kind:{record.relative_path}")
        if record.pairing_status not in ENUMS["pairing_status"]:
            errors.append(f"unknown pairing_status:{record.relative_path}")
        if any(reason not in REASON_CODES for reason in record.reason_codes):
            errors.append(f"unknown reason code:{record.relative_path}")
        if record.file_kind == "image":
            if record.image_id != record.source_file_id or record.content_id != record.source_sha256:
                errors.append(f"invalid image/content id:{record.relative_path}")
            if not record.width or not record.height or not record.frames:
                errors.append(f"invalid image dimensions:{record.relative_path}")
            if record.pairing_status == "paired" and record.paired_label_file_id not in labels:
                errors.append(f"invalid paired label FK:{record.relative_path}")
        if record.changed_during_read:
            errors.append(f"changed during read:{record.relative_path}")
    return errors


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_bytes(value) + b"\n")


def csv_value(value: Any) -> str | int:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return canonical_bytes(value).decode("utf-8")
    return value


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: csv_value(row.get(name)) for name in fieldnames})


def artifact_version(payload: Any, inputs: dict[str, str]) -> str:
    return canonical_hash({"payload": payload, "input_versions": inputs})


def build_manifest_rows(records: Sequence[FileRecord], snapshot_id: str) -> tuple[list[dict[str, Any]], str]:
    payload = [locked_record(record) for record in records]
    version = artifact_version(payload, {"snapshot_id": snapshot_id, "schema_version": SCHEMA_VERSION})
    rows = []
    for record in records:
        row = {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": version,
            "policy_version": POLICY_VERSION,
            "reason_codes": record.reason_codes,
            "evidence_refs": record.evidence_refs,
            "verification_status": record.verification_status,
            "supersedes_id": None,
            **asdict(record),
        }
        row.pop("reason_codes", None)
        row.pop("evidence_refs", None)
        row.pop("verification_status", None)
        row.update(
            reason_codes=record.reason_codes,
            evidence_refs=record.evidence_refs,
            verification_status=record.verification_status,
        )
        rows.append(row)
    return rows, version


def evidence_entries(
    audit: dict[str, AuditRow],
    reports: list[dict[str, Any]],
    snapshot_id: str,
    observed_at: str,
) -> tuple[list[dict[str, Any]], str]:
    base: list[dict[str, Any]] = []
    audit_inventory_path = next((row for row in reports if row["relative_path"] == "inventory.csv"), None)
    if audit_inventory_path is None:
        raise SchemaError("EVIDENCE_MISSING: audit inventory hash is unavailable")
    inventory_uri = "D:/Plate-Data/audit/_raw/_report/inventory.csv"
    for row in sorted(audit.values(), key=lambda item: item.file_id):
        base.append(
            {
                "evidence_ref": f"audit:inventory:{row.file_id}",
                "uri": inventory_uri,
                "sha256": audit_inventory_path["sha256"],
                "selector": f"file_id={row.file_id}",
                "observed_at": observed_at,
                "producer_phase": "P01",
            }
        )
    for row in reports:
        ref = f"audit:report:{canonical_hash(row['relative_path'])[:16]}"
        base.append(
            {
                "evidence_ref": ref,
                "uri": f"D:/Plate-Data/audit/_raw/_report/{row['relative_path']}",
                "sha256": row["sha256"],
                "selector": None,
                "observed_at": observed_at,
                "producer_phase": "P01",
            }
        )
    version = artifact_version(base, {"snapshot_id": snapshot_id})
    entries = [
        {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": version,
            "policy_version": POLICY_VERSION,
            "reason_codes": [],
            "evidence_refs": [],
            "verification_status": "verified",
            "supersedes_id": None,
            **item,
        }
        for item in base
    ]
    return entries, version


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("wb") as handle:
        for row in rows:
            handle.write(canonical_bytes(row) + b"\n")


def integrity_rows(
    records: Sequence[FileRecord],
    observed: dict[str, dict[str, Any]],
    snapshot_id: str,
    check_time: str,
) -> tuple[list[dict[str, Any]], str]:
    payload = []
    evidence_by_id = {record.source_file_id: record.evidence_refs for record in records}
    for record in records:
        current = observed.get(record.relative_path)
        passed = current is not None and all(
            (
                current["sha256"] == record.source_sha256,
                current["size_bytes"] == record.size_bytes,
                current["mtime_ns"] == record.mtime_ns,
            )
        )
        payload.append(
            {
                "source_file_id": record.source_file_id,
                "expected_sha256": record.source_sha256,
                "observed_sha256": current["sha256"] if current else None,
                "expected_size_bytes": record.size_bytes,
                "observed_size_bytes": current["size_bytes"] if current else None,
                "expected_mtime_ns": record.mtime_ns,
                "observed_mtime_ns": current["mtime_ns"] if current else None,
                "check_time": check_time,
                "gate_status": "PASS" if passed else "FAIL",
            }
        )
    version = artifact_version(payload, {"snapshot_id": snapshot_id})
    rows = [
        {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": version,
            "policy_version": POLICY_VERSION,
            "reason_codes": ["SNAPSHOT_VERIFIED"] if row["gate_status"] == "PASS" else ["SOURCE_DRIFT"],
            "evidence_refs": evidence_by_id[row["source_file_id"]],
            "verification_status": "verified" if row["gate_status"] == "PASS" else "not-verified",
            "supersedes_id": None,
            **row,
        }
        for row in payload
    ]
    return rows, version


def rescan_integrity(config: Config) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    source: dict[str, dict[str, Any]] = {}
    for path in regular_files(config.raw_root, config.audit_root):
        before = path.stat()
        digest = file_sha256(path)
        after = path.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise SnapshotDrift(f"SOURCE_DRIFT during final verification: {path}")
        relative = normalize_relative(path.relative_to(config.raw_root))
        source[relative] = {
            "relative_path": relative,
            "sha256": digest,
            "size_bytes": before.st_size,
            "mtime_ns": before.st_mtime_ns,
        }
    return source, report_state(config.audit_root)


def check_result(check_id: str, passed: bool, evidence_refs: list[str], details: dict[str, Any]) -> dict[str, Any]:
    return {"check_id": check_id, "passed": passed, "evidence_refs": evidence_refs, "details": details}


def run(config: Config) -> Path:
    validate_roots(config)
    observed_at = now_iso()
    audit_inventory_path = config.audit_root / "inventory.csv"
    audit = load_audit_inventory(audit_inventory_path)
    reports_before = report_state(config.audit_root)
    report_deltas = verify_report_manifest(config.audit_root, reports_before)
    records, source_deltas = scan_sources(config, audit)
    pairing_issues = apply_pairing(records)
    schema_errors = validate_records(records)
    decode_failures = [record.relative_path for record in records if record.decode_status == "decode_failed"]
    audit_metrics, metric_deltas = audit_metric_reconciliation(config.audit_root, records)
    all_audit_deltas = source_deltas + report_deltas + metric_deltas
    audit_blockers = [delta for delta in all_audit_deltas if delta.get("severity") == "blocker"]
    contract = contract_core()
    snapshot_payload = {
        "schema_version": SCHEMA_VERSION,
        "canonical_serialization": CANONICAL_SERIALIZATION,
        "contract_core_sha256": canonical_hash(contract),
        "inventory_config": {
            "raw_root_name": config.raw_root.name,
            "excluded_subtree": REPORT_RELATIVE.as_posix(),
            "source_ids": list(SOURCE_IDS),
            "walk_follow_reparse": False,
            "read_chunk_size": READ_CHUNK_SIZE,
        },
        "records": [locked_record(record) for record in records],
    }
    snapshot_id = canonical_hash(snapshot_payload)
    before_state = state_payload(records, reports_before, observed_at)
    manifest_rows, manifest_version = build_manifest_rows(records, snapshot_id)
    evidence_rows, evidence_version = evidence_entries(audit, reports_before, snapshot_id, observed_at)

    config.output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".p01-stage-", dir=config.output_root))
    destination = config.output_root / "snapshots" / snapshot_id
    if destination.exists():
        shutil.rmtree(stage)
        raise Phase1Error(f"Immutable snapshot already exists: {destination}")
    try:
        write_json(stage / "contract.json", {
            **contract,
            "snapshot_id": snapshot_id,
            "artifact_version": artifact_version(contract, {"snapshot_id": snapshot_id}),
            "policy_version": POLICY_VERSION,
        })
        policy_core = {
            "target_class_id": 0,
            "target_class_name": "plate_vn",
            "semantic_scope": config.semantic_scope if config.semantic_scope is not None else "not-verified",
            "intended_use": config.intended_use if config.intended_use is not None else "not-verified",
            "calibration_definition": config.calibration_definition if config.calibration_definition is not None else "not-verified",
            "approvals": [],
            "owner": config.owner,
            "verification_status": "not-verified",
        }
        policy = {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": artifact_version(policy_core, {"snapshot_id": snapshot_id}),
            "policy_version": POLICY_VERSION,
            **policy_core,
        }
        write_json(stage / "policy.json", policy)
        write_csv(stage / "source_snapshot_manifest.csv", MANIFEST_FIELDS, manifest_rows)
        write_jsonl(stage / "evidence_registry.jsonl", evidence_rows)
        delta_payload = {
            "check_time": observed_at,
            "differences": [
                {"check_time": observed_at, **delta}
                for delta in all_audit_deltas
            ],
            "summary": {
                "source_records": len(records),
                "audit_records": len(audit),
                "report_records": len(reports_before),
                "blocker_count": len(audit_blockers),
            },
        }
        write_json(stage / "audit_delta.json", {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": artifact_version(delta_payload, {"snapshot_id": snapshot_id}),
            "policy_version": POLICY_VERSION,
            **delta_payload,
        })
        pairing_payload = {
            "snapshot_id": snapshot_id,
            "images": sum(record.file_kind == "image" for record in records),
            "labels": sum(record.file_kind == "label" for record in records),
            "paired_images": sum(record.file_kind == "image" and record.pairing_status == "paired" for record in records),
            "paired_labels": sum(record.file_kind == "label" and record.pairing_status == "paired" for record in records),
            "issues": pairing_issues,
        }
        write_json(stage / "pairing_evidence.json", {
            "schema_version": SCHEMA_VERSION,
            "artifact_version": artifact_version(pairing_payload, {"snapshot_id": snapshot_id}),
            "policy_version": POLICY_VERSION,
            **pairing_payload,
        })
        write_json(stage / "audit_reconciliation.json", {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": artifact_version(
                {"source_deltas": source_deltas, "report_deltas": report_deltas, "metric_deltas": metric_deltas},
                {"snapshot_id": snapshot_id},
            ),
            "policy_version": POLICY_VERSION,
            "audit_inventory_sha256": file_sha256(audit_inventory_path),
            "audit_inventory_rows": len(audit),
            "observed_source_rows": len(records),
            "source_deltas": source_deltas,
            "report_manifest_deltas": report_deltas,
            "metric_reconciliation": audit_metrics,
            "metric_deltas": metric_deltas,
            "known_unresolved_metadata": [
                {
                    "source_id": "data2",
                    "reason_codes": ["LICENSE_CONFLICT", "USAGE_NOT_VERIFIED"],
                    "evidence": ["data2/data.yaml: roboflow.license=Private", "data2/README.dataset.txt: License=undefined"],
                },
                {
                    "source_id": "data3",
                    "reason_codes": ["USAGE_NOT_VERIFIED", "CLASS_MAPPING_UNKNOWN"],
                    "evidence": ["No equivalent source license metadata", "BSD/BSV mapping is not approved"],
                },
                {
                    "source_id": "data6",
                    "reason_codes": ["USAGE_NOT_VERIFIED", "CLASS_MAPPING_UNKNOWN", "OCR_ONLY"],
                    "evidence": ["No equivalent source license metadata", "No detector class schema"],
                },
            ],
        })
        write_json(stage / "raw_state_before.json", before_state)
        decision_log = (
            "# Phase 1 preprocessing decision log\n\n"
            f"- snapshot_id: `{snapshot_id}`\n"
            f"- policy_version: `{POLICY_VERSION}`\n"
            f"- actor: `{config.owner if config.owner else 'not-verified'}`\n"
            "- approved preprocessing decisions: none\n"
            "- semantic adjudication: not performed\n"
            "- class mapping adjudication: not performed\n"
            "- duplicate relation adjudication: not performed\n"
            "- license adjudication: not performed\n"
            "- rollback: select a prior immutable snapshot only after its source-integrity check passes\n"
            "- supersedes_id: null\n"
        )
        (stage / "preprocessing_decision_log.md").write_text(decision_log, encoding="utf-8", newline="\n")

        source_after, reports_after = rescan_integrity(config)
        after_records = [
            FileRecord(
                **{
                    **asdict(record),
                    "source_sha256": source_after.get(record.relative_path, {}).get("sha256", ""),
                    "size_bytes": source_after.get(record.relative_path, {}).get("size_bytes", -1),
                    "mtime_ns": source_after.get(record.relative_path, {}).get("mtime_ns", -1),
                }
            )
            for record in records
        ]
        after_state = state_payload(after_records, reports_after, now_iso())
        write_json(stage / "raw_state_after.json", after_state)
        integrity, integrity_version = integrity_rows(records, source_after, snapshot_id, after_state["observed_at"])
        integrity_fields = [
            "schema_version", "snapshot_id", "artifact_version", "policy_version", "reason_codes",
            "evidence_refs", "verification_status", "supersedes_id", "source_file_id",
            "expected_sha256", "observed_sha256", "expected_size_bytes", "observed_size_bytes",
            "expected_mtime_ns", "observed_mtime_ns", "check_time", "gate_status",
        ]
        write_csv(stage / "source_integrity_verification.csv", integrity_fields, integrity)
        raw_unchanged = (
            before_state["source_fingerprint"] == after_state["source_fingerprint"]
            and before_state["report_fingerprint"] == after_state["report_fingerprint"]
            and before_state["tree_fingerprint"] == after_state["tree_fingerprint"]
            and all(row["gate_status"] == "PASS" for row in integrity)
        )
        inventory_ref = f"audit:report:{canonical_hash('inventory.csv')[:16]}"
        label_audit_ref = f"audit:report:{canonical_hash('existing_label_audit.csv')[:16]}"
        report_manifest_ref = f"audit:report:{canonical_hash('report_manifest.csv')[:16]}"
        machine_checks = [
            check_result("P01_OUTPUT_OUTSIDE_RAW", True, [inventory_ref], {"output_root": str(config.output_root.resolve())}),
            check_result("P01_INVENTORY_COMPLETE", len(records) == len(audit), [inventory_ref], {"observed": len(records), "audit": len(audit)}),
            check_result("P01_READ_DECODE", not decode_failures, [inventory_ref], {"decode_failures": decode_failures}),
            check_result("P01_PATH_COLLISION", not schema_errors or not any("collision" in item for item in schema_errors), [inventory_ref], {"schema_errors": schema_errors}),
            check_result("P01_AUDIT_RECONCILIATION", not audit_blockers, [inventory_ref, report_manifest_ref], {"blocker_count": len(audit_blockers)}),
            check_result("P01_PAIRING_BIJECTION", not pairing_issues, [inventory_ref, label_audit_ref], {"issue_count": len(pairing_issues)}),
            check_result("P01_SCHEMA_VALID", not schema_errors, [inventory_ref], {"errors": schema_errors}),
            check_result("P01_CANONICAL_REPLAY", canonical_hash(snapshot_payload) == snapshot_id, [inventory_ref], {"snapshot_id": snapshot_id}),
            check_result("P01_SOURCE_INTEGRITY_AFTER", raw_unchanged, [inventory_ref, report_manifest_ref], {"before": before_state, "after": after_state}),
        ]
        blockers: list[str] = []
        if not all(item["passed"] for item in machine_checks):
            blockers.append("GATE_FAILED: one or more automated Phase 1 checks failed")
        if config.owner is None:
            blockers.append("HUMAN_SIGNOFF_MISSING: Phase 1 snapshot/contract owner is not assigned")
        if config.intended_use is None:
            blockers.append("USAGE_NOT_VERIFIED: intended_use has not been supplied or approved")
        if config.semantic_scope is None:
            blockers.append("HUMAN_SIGNOFF_MISSING: semantic_scope has not been supplied or approved")
        if config.calibration_definition is None:
            blockers.append("HUMAN_SIGNOFF_MISSING: calibration_definition has not been supplied or approved")
        blockers.append("LICENSE_CONFLICT: data2 declares Private in data.yaml and undefined in README.dataset.txt")
        gate_status = "PASS" if not blockers else "BLOCKED"
        gate_payload = {
            "phase_id": "P01",
            "gate_status": gate_status,
            "P01_READY": gate_status,
            "input_hashes": {
                "snapshot_id": snapshot_id,
                "contract_core": canonical_hash(contract),
                "audit_inventory": file_sha256(audit_inventory_path),
                "source_before": before_state["source_fingerprint"],
                "source_after": after_state["source_fingerprint"],
                "report_before": before_state["report_fingerprint"],
                "report_after": after_state["report_fingerprint"],
                "manifest_artifact": manifest_version,
                "evidence_registry_artifact": evidence_version,
                "integrity_artifact": integrity_version,
            },
            "check_results": machine_checks,
            "blockers": blockers,
            "owner": config.owner,
        }
        write_json(stage / "phase_01_gate.json", {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "artifact_version": artifact_version(gate_payload, {"snapshot_id": snapshot_id}),
            "policy_version": POLICY_VERSION,
            **gate_payload,
        })
        summary = {
            "snapshot_id": snapshot_id,
            "P01_READY": gate_status,
            "source_files": len(records),
            "valid_images": sum(record.file_kind == "image" for record in records),
            "labels": sum(record.file_kind == "label" for record in records),
            "audit_report_files": len(reports_before),
            "pairing_issues": len(pairing_issues),
            "audit_blockers": len(audit_blockers),
            "decode_failures": len(decode_failures),
            "schema_errors": len(schema_errors),
            "raw_before_after_equal": raw_unchanged,
            "blockers": blockers,
        }
        write_json(stage / "summary.json", summary)
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage.replace(destination)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(canonical_bytes({"artifact_dir": str(destination), **summary}).decode("utf-8"))
    return destination


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path(r"D:\Plate-Data"))
    parser.add_argument("--audit-root", type=Path, default=Path(r"D:\Plate-Data\audit\_raw\_report"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "dataset-plan" / "phase-01",
    )
    parser.add_argument("--owner")
    parser.add_argument("--intended-use")
    parser.add_argument("--calibration-definition")
    parser.add_argument("--semantic-scope")
    args = parser.parse_args(argv)
    return Config(
        raw_root=args.raw_root,
        audit_root=args.audit_root,
        output_root=args.output_root,
        owner=args.owner,
        intended_use=args.intended_use,
        calibration_definition=args.calibration_definition,
        semantic_scope=args.semantic_scope,
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        run(parse_args(argv))
    except Phase1Error as exc:
        print(canonical_bytes({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}).decode("utf-8"))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
