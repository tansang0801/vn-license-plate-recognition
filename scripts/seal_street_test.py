"""Cryptographic sealing (`seal.json`) for the 150-image independent street confirmatory test.

Refuses to seal unless BOTH:
  1. `leak-check-report.json` exists and reports `"passed": true`.
  2. `audit_label_directory()` passes (`150` complete images, `0` pending/in_review/excluded,
     `>= 18` video clusters, `>= 20` 0-plate lookalike frames with notes, `100%` human_confirmed,
     `0` intra-image box overlaps `IoU >= 0.80`, and exact source image SHA-256 parity).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.street_test.schema import (  # noqa: E402
    audit_label_directory,
    sha256_file,
    validate_street_test_record,
)

SEAL_SCHEMA = "street-test-seal/1"


def _compute_canonical_seal_sha256(leak_report_sha256: str, entries: list[dict[str, Any]]) -> str:
    canonical_payload = {
        "schema": SEAL_SCHEMA,
        "leak_report_sha256": leak_report_sha256,
        "entries": entries,
    }
    blob = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def create_street_test_seal(
    root: Path,
    expected_complete_images: int = 150,
    min_complete_videos: int = 18,
    min_lookalike_zero_plate_images: int = 20,
) -> dict[str, Any]:
    """Audit leak & label gates, hash all 150 images and records, and write immutable `seal.json`."""
    root = Path(root)
    seal_path = root / "seal.json"
    if seal_path.exists():
        raise FileExistsError(f"SEAL_ALREADY_EXISTS: {seal_path}")

    leak_path = root / "leak-check-report.json"
    if not leak_path.is_file():
        raise ValueError(f"LEAK_CHECK_NOT_PASSED: missing {leak_path}")
    leak_report = json.loads(leak_path.read_text(encoding="utf-8"))
    if leak_report.get("passed") is not True:
        raise ValueError(f"LEAK_CHECK_NOT_PASSED: leak-check-report.json passed={leak_report.get('passed')!r}")
    leak_report_sha256 = sha256_file(leak_path)

    audit = audit_label_directory(
        root,
        expected_complete_images=expected_complete_images,
        min_complete_videos=min_complete_videos,
        min_lookalike_zero_plate_images=min_lookalike_zero_plate_images,
    )
    if audit.get("passed") is not True:
        raise ValueError(f"LABEL_AUDIT_FAILED: {audit.get('failure_reasons')}")
    label_audit_sha256 = sha256_file(root / "label-audit-report.json")

    manifest_path = root / "frames-manifest.json"
    frames_manifest_sha256 = sha256_file(manifest_path) if manifest_path.is_file() else None

    rec_files = sorted((root / "records").glob("*.json"))
    entries: list[dict[str, Any]] = []
    for rec_path in rec_files:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        validate_street_test_record(rec, check_files=True)
        if rec["annotation_status"] != "complete":
            raise ValueError(f"LABEL_AUDIT_FAILED: {rec['image_id']} status is {rec['annotation_status']!r}")
        src_path = Path(rec["source_path"])
        img_sha = sha256_file(src_path)
        if img_sha != rec["image_sha256"]:
            raise ValueError(f"LABEL_AUDIT_FAILED: {rec['image_id']} image_sha256 mismatch")
        entries.append(
            {
                "image_id": str(rec["image_id"]),
                "group_id": str(rec["group_id"]),
                "time_of_day": str(rec["time_of_day"]),
                "has_lookalike_distractors": bool(rec["has_lookalike_distractors"]),
                "width": int(rec["width"]),
                "height": int(rec["height"]),
                "record_file": f"records/{rec_path.name}",
                "record_sha256": sha256_file(rec_path),
                "image_sha256": img_sha,
                "gt_all_count": len(rec["objects"]),
                "ocr_eval_eligible_count": sum(1 for o in rec["objects"] if bool(o["ocr_eval_eligible"])),
            }
        )

    entries.sort(key=lambda e: e["image_id"])
    seal_sha256 = _compute_canonical_seal_sha256(leak_report_sha256, entries)

    seal: dict[str, Any] = {
        "schema": SEAL_SCHEMA,
        "sealed_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root.resolve()),
        "seal_sha256": seal_sha256,
        "leak_report_sha256": leak_report_sha256,
        "label_audit_sha256": label_audit_sha256,
        "frames_manifest_sha256": frames_manifest_sha256,
        "cohort_summary": {
            "complete_images": int(audit["complete_images"]),
            "complete_videos": int(audit["complete_videos"]),
            "complete_group_ids": list(audit["complete_group_ids"]),
            "time_of_day_counts": dict(audit["time_of_day_counts"]),
            "traffic_with_plates_images": int(audit["traffic_with_plates_images"]),
            "zero_plate_images": int(audit["zero_plate_images"]),
            "lookalike_zero_plate_images": int(audit["lookalike_zero_plate_images"]),
            "total_objects": int(audit["total_objects"]),
            "human_confirmed_objects": int(audit["human_confirmed_objects"]),
            "readable_objects": int(audit["readable_objects"]),
            "ocr_eval_eligible_objects": int(audit["ocr_eval_eligible_objects"]),
            "out_of_alphabet_objects": int(audit["out_of_alphabet_objects"]),
            "unreadable_objects": int(audit["unreadable_objects"]),
            "layout_counts": dict(audit["layout_counts"]),
        },
        "entries": entries,
    }

    tmp_path = seal_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(seal, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_path, seal_path)
    return seal


def verify_street_test_seal(root: Path) -> dict[str, Any]:
    """Verify 100% cryptographic parity of `seal.json`, `leak-check-report.json`, all records, and all frames."""
    root = Path(root)
    seal_path = root / "seal.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"SEAL_MISSING: {seal_path}")

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("schema") != SEAL_SCHEMA:
        raise ValueError(f"SEAL_DRIFT: unexpected schema {seal.get('schema')!r}")

    leak_path = root / "leak-check-report.json"
    if not leak_path.is_file() or sha256_file(leak_path) != seal.get("leak_report_sha256"):
        raise ValueError("SEAL_DRIFT: leak-check-report.json missing or modified since sealing")
    leak_report = json.loads(leak_path.read_text(encoding="utf-8"))
    if leak_report.get("passed") is not True:
        raise ValueError("SEAL_DRIFT: leak-check-report.json does not report passed=true")

    entries = seal.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("SEAL_DRIFT: seal entries list is empty or malformed")

    expected_sha = _compute_canonical_seal_sha256(str(seal["leak_report_sha256"]), entries)
    if expected_sha != seal.get("seal_sha256"):
        raise ValueError(
            f"SEAL_DRIFT: seal_sha256 mismatch (expected {expected_sha}, recorded {seal.get('seal_sha256')})"
        )

    actual_rec_relpaths = sorted(f"records/{p.name}" for p in (root / "records").glob("*.json"))
    sealed_rec_relpaths = sorted(str(e["record_file"]) for e in entries)
    if actual_rec_relpaths != sealed_rec_relpaths:
        raise ValueError("SEAL_DRIFT: record file set on disk differs from sealed entries")

    for entry in entries:
        rec_path = root / entry["record_file"]
        if not rec_path.is_file() or sha256_file(rec_path) != entry["record_sha256"]:
            raise ValueError(f"SEAL_DRIFT: record JSON modified or missing for {entry['image_id']}")
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("annotation_status") != "complete":
            raise ValueError(f"SEAL_DRIFT: record {entry['image_id']} is not complete")
        src_path = Path(rec["source_path"])
        if not src_path.is_file():
            raise ValueError(f"SEAL_DRIFT: source image missing for {entry['image_id']}: {src_path}")
        if sha256_file(src_path) != entry["image_sha256"] or rec.get("image_sha256") != entry["image_sha256"]:
            raise ValueError(f"SEAL_DRIFT: source image SHA-256 mismatch for {entry['image_id']}")
        try:
            validate_street_test_record(rec, check_files=True)
        except ValueError as exc:
            raise ValueError(f"SEAL_DRIFT: record validation failed for {entry['image_id']}: {exc}") from exc

    return seal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Create or verify cryptographic seal.json for the 150-image street test.")
    ap.add_argument("--root", type=Path, default=Path(r"D:\TLCN\street-test-independent-202612-v001"))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--expected-images", type=int, default=150)
    ap.add_argument("--min-videos", type=int, default=18)
    ap.add_argument("--min-lookalike-zero-plate", type=int, default=20)
    args = ap.parse_args(argv)

    if args.verify_only:
        seal = verify_street_test_seal(args.root)
        print(f"VERIFIED seal_sha256={seal['seal_sha256']} images={len(seal['entries'])}", flush=True)
        return 0

    seal = create_street_test_seal(
        args.root,
        expected_complete_images=args.expected_images,
        min_complete_videos=args.min_videos,
        min_lookalike_zero_plate_images=args.min_lookalike_zero_plate,
    )
    print(f"SEALED {args.root / 'seal.json'} seal_sha256={seal['seal_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
