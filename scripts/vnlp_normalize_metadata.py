"""S4: normalize frozen S3 metadata without rewriting source images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import vnlp_build_manifest as s2
from scripts import vnlp_snapshot as s1


SNAPSHOT = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
PLATE = re.compile(r"[0-9]{2}[A-Z]{1,2}[0-9]{4,6}\Z")
FIELDS = (
    "image_id", "snapshot_id", "relative_path", "source_sha256", "content_id",
    "width", "height", "raw_plate", "s3_derived_plate", "normalized_plate",
    "plate_validation_status", "transformation_rule_codes", "transformation_steps",
    "raw_bbox_xyxy", "approved_bbox_xyxy", "orientation_transform", "review_status",
    "s3_include_status", "include_status", "decision_id", "decision_basis",
    "s3_acceptance_basis", "s3_review_reason", "s2_review_reasons",
    "reviewer", "reviewed_at_utc", "evidence_refs", "reason_codes",
)


def checked_file(folder: Path, checks: dict, name: str) -> Path:
    path = folder / name
    if s2.sha_file(path) != checks.get("output_sha256", {}).get(name):
        raise ValueError(f"INPUT_HASH_MISMATCH: {path}")
    return path


def checked_package(folder: Path, step: str) -> dict:
    checks = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
    if checks.get("status") != "PASS" or checks.get("step") != step or checks.get("snapshot_id") != SNAPSHOT:
        raise ValueError(f"INPUT_GATE_MISMATCH: {folder}")
    return checks


def normalize(text: str) -> tuple[str, list[dict[str, str]]]:
    steps = []
    after = unicodedata.normalize("NFC", text)
    if after != text:
        steps.append({"rule": "nfc", "before": text, "after": after})
        text = after
    for rule, after in (("strip", text.strip()), ("upper", text.upper())):
        if after != text:
            steps.append({"rule": rule, "before": text, "after": after})
            text = after
    after = text.translate(str.maketrans("", "", " \t-."))
    if after != text:
        steps.append({"rule": "remove_listed_separators", "before": text, "after": after})
    return after, steps


def bbox(value: str, width: int, height: int) -> tuple[int, int, int, int]:
    try:
        box = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise ValueError("BBOX_FORMAT") from exc
    if len(box) != 4 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError("BBOX_FRAME_MISMATCH")
    return box


def orientation_affine(exif: int, width: int, height: int) -> tuple[tuple[int, ...], tuple[int, int]]:
    """Map pixel-edge coordinates for the supported EXIF rotations."""
    transforms = {
        1: ((1, 0, 0, 0, 1, 0), (width, height)),
        3: ((-1, 0, width, 0, -1, height), (width, height)),
        6: ((0, -1, height, 1, 0, 0), (height, width)),
        8: ((0, 1, 0, -1, 0, width), (height, width)),
    }
    return transforms[exif]


def transform_bbox(box: tuple[int, int, int, int], affine: tuple[int, ...]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    a, b, c, d, e, f = affine
    corners = ((x1, y1), (x2, y1), (x1, y2), (x2, y2))
    mapped = [(a * x + b * y + c, d * x + e * y + f) for x, y in corners]
    return min(x for x, _ in mapped), min(y for _, y in mapped), max(x for x, _ in mapped), max(y for _, y in mapped)


def orientation_evidence(source_root: Path, row: dict) -> dict:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    path = source_root / s1.relative_path(row["relative_path"])
    if s2.sha_file(path) != row["source_sha256"]:
        raise ValueError("ORIENTATION_SOURCE_DRIFT")
    with Image.open(path) as pil:
        exif = pil.getexif().get(274, 1)
        pillow_raw = pil.size
        pillow_transposed = ImageOps.exif_transpose(pil).size
    encoded = np.fromfile(path, dtype=np.uint8)
    cv_raw = cv2.imdecode(encoded, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    cv_default = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if cv_raw is None or cv_default is None:
        raise ValueError("ORIENTATION_DECODE_FAILED")
    box = bbox(row["raw_bbox_xyxy"], *pillow_raw)
    if (pillow_raw != (int(row["width"]), int(row["height"])) or
            cv_raw.shape[1::-1] != pillow_raw or
            pillow_transposed != orientation_affine(exif, *pillow_raw)[1]):
        raise ValueError("ORIENTATION_FRAME_MISMATCH")
    return {
        "image_id": row["image_id"], "source_sha256": row["source_sha256"],
        "s3_include_status": row["include_status"], "exif_orientation": exif,
        "pillow_raw_wh": pillow_raw, "pillow_exif_transposed_wh": pillow_transposed,
        "opencv_ignore_orientation_wh": cv_raw.shape[1::-1],
        "opencv_default_wh": cv_default.shape[1::-1], "source_bbox_xyxy": box,
        "action": "preserve_source_frame_rejected_in_s3",
    }


def metadata_row(s3: dict, source: dict, decision: dict | None, queue: dict | None,
                 evidence: dict[str, str]) -> dict:
    if (s3["image_id"] != source["image_id"] or s3["relative_path"] != source["relative_path"] or
            s3["source_sha256"] != source["source_sha256"] or s3["raw_plate"] != source["raw_plate"] or
            s3["snapshot_id"] != source["snapshot_id"]):
        raise ValueError(f"S2_S3_ROW_MISMATCH: {s3['image_id']}")
    width, height = int(source["width"]), int(source["height"])
    raw_box = ",".join(source[k] for k in ("x1", "y1", "x2", "y2"))
    if s3["raw_bbox_xyxy"] != raw_box:
        raise ValueError("RAW_BBOX_CHANGED")
    bbox(raw_box, width, height)
    bbox(s3["derived_bbox_xyxy"], width, height)
    steps = []
    before = s3["raw_plate"]
    proposal = s3["review_proposed_plate"]
    if decision:
        if (decision["decision_id"] != s3["decision_id"] or
                decision["proposed_plate"] != proposal or
                decision["proposed_bbox_xyxy"] != s3["review_proposed_bbox_xyxy"] or
                decision["status"] != s3["review_status"] or
                decision["reviewer"] != s3["reviewer"] or
                decision["reviewed_at_utc"] != s3["reviewed_at_utc"] or
                decision["source_sha256"] != s3["source_sha256"]):
            raise ValueError("S3_DECISION_MISMATCH")
        refs = [decision[k] for k in ("evidence_image", "evidence_crop", "evidence_overlay")]
        if any(not evidence.get(ref) for ref in refs):
            raise ValueError("DECISION_EVIDENCE_MISSING")
    else:
        if s3["decision_id"] or proposal or s3["review_proposed_bbox_xyxy"]:
            raise ValueError("UNLINKED_S3_CHANGE")
        refs = []
    if proposal and s3["review_status"] == "corrected_in_derived" and proposal != before:
        steps.append({"rule": "s3_reviewer_proposal", "before": before, "after": proposal})
        before = proposal
    if s3["plate_before_text_rules"] != before:
        raise ValueError("S3_PLATE_CHAIN_MISMATCH")
    if "remove_leading_letters" in s3["plate_text_rule_codes"].split("|"):
        if not decision or s3["review_status"] != "corrected_in_derived":
            raise ValueError("UNSUPPORTED_S3_PREFIX_REMOVAL")
        after = re.sub(r"^[A-Za-z]+", "", before)
        if after == before:
            raise ValueError("S3_PREFIX_RULE_NOOP")
        steps.append({"rule": "s3_remove_leading_letters_decision_only", "before": before, "after": after})
        before = after
    normalized, normal_steps = normalize(before)
    steps.extend(normal_steps)
    # S3's only global text rule is uppercase; separators/NFC/strip belong to S4.
    s3_expected = before.upper()
    if s3["derived_plate"] != s3_expected:
        raise ValueError("S3_DERIVED_PLATE_MISMATCH")
    if s3["derived_bbox_xyxy"] != raw_box and (not decision or
            s3["derived_bbox_xyxy"] != decision["proposed_bbox_xyxy"]):
        raise ValueError("BBOX_CORRECTION_WITHOUT_DECISION")
    issues = []
    if not normalized:
        issues.append("EMPTY_PLATE")
    if not PLATE.fullmatch(normalized):
        issues.append("PLATE_STRUCTURE_INVALID")
    if any(ord(ch) > 127 for ch in normalized):
        issues.append("NON_ASCII_PLATE")
    reviewed_ambiguous_character = bool(decision and proposal and proposal != s3["raw_plate"] and
                                        s3["review_status"] == "corrected_in_derived")
    if (PLATE.fullmatch(normalized) and re.match(r"^[0-9]{2}[A-Z]*[OI]", normalized)
            and not reviewed_ambiguous_character):
        issues.append("OCR_OI_AMBIGUOUS")
    if queue and "unknown_province_prefix" in queue["reason_codes"].split("|") and not decision:
        issues.append("UNKNOWN_PREFIX_WITHOUT_INDIVIDUAL_DECISION")
    if s3["include_status"] == "excluded_reviewer_rejected":
        status = "needs_review" if issues else "structure_valid_unverified"
        include = s3["include_status"]
        issues.append("S3_REVIEWER_REJECTED")
    elif issues:
        status = "needs_review"
        include = "quarantined_s4_plate_review"
    else:
        status = "verified" if decision and s3["review_status"] == "corrected_in_derived" and any(
            step["rule"].startswith("s3_") for step in steps) else "structure_valid_unverified"
        include = "accepted_for_next_stage"
    decision_basis = "individual_s3_decision" if decision else (
        "s3_group_visual_attestation" if s3["review_status"] == "approved_by_user_visual_check"
        else "s3_unflagged_policy")
    return {
        "image_id": s3["image_id"], "snapshot_id": SNAPSHOT, "relative_path": s3["relative_path"],
        "source_sha256": s3["source_sha256"], "content_id": source["content_id"],
        "width": source["width"], "height": source["height"], "raw_plate": s3["raw_plate"],
        "s3_derived_plate": s3["derived_plate"], "normalized_plate": normalized,
        "plate_validation_status": status,
        "transformation_rule_codes": "|".join(step["rule"] for step in steps) or "identity",
        "transformation_steps": json.dumps(steps, ensure_ascii=False, separators=(",", ":")),
        "raw_bbox_xyxy": raw_box, "approved_bbox_xyxy": s3["derived_bbox_xyxy"],
        "orientation_transform": "identity_source_pixel_frame", "review_status": s3["review_status"],
        "s3_include_status": s3["include_status"], "include_status": include,
        "decision_id": s3["decision_id"], "decision_basis": decision_basis,
        "s3_acceptance_basis": s3.get("acceptance_basis", ""),
        "s3_review_reason": s3.get("review_reason", ""),
        "s2_review_reasons": s3.get("s2_review_reasons", ""),
        "reviewer": s3["reviewer"], "reviewed_at_utc": s3["reviewed_at_utc"],
        "evidence_refs": "|".join(f"{ref};sha256={evidence[ref]}" for ref in refs),
        "reason_codes": "|".join(issues),
    }


def csv_bytes(rows: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def run(s1_dir: Path, s2_dir: Path, s3_dir: Path, closure_dir: Path,
        decisions_dir: Path, output: Path) -> dict:
    for path in (s1_dir, s2_dir, s3_dir, closure_dir, decisions_dir, output):
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("PATH_INVALID")
        s1.assert_no_reparse_components(path)
    target = output.resolve(strict=False)
    if output.exists() or not output.parent.is_dir():
        raise ValueError("OUTPUT_EXISTS_OR_PARENT_MISSING")
    for protected in (Path(r"D:\TLCN\detection"), s1_dir, s2_dir, s3_dir, closure_dir, decisions_dir):
        root = protected.resolve(strict=True)
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError("OUTPUT_OVERLAP")
    snap, _, _ = s2.validate_s1(s1_dir, 37297)
    if snap["snapshot_id"] != SNAPSHOT:
        raise ValueError("SNAPSHOT_MISMATCH")
    s2_checks = checked_package(s2_dir, "S2")
    s3_checks = checked_package(s3_dir, "S3-apply-review-and-plate-rules")
    closure = checked_package(closure_dir, "S3-closure")
    decisions_checks = checked_package(decisions_dir, "S3")
    if (s2_checks["images_manifest_sha256"] != s3_checks["input_s2_manifest_sha256"] or
            s3_checks["output_sha256"]["adjudicated_metadata.csv"] != closure["input_applied_metadata_sha256"] or
            s3_checks["input_s3_decisions_sha256"] != decisions_checks["output_sha256"]["review_decisions.csv"] or
            closure["input_decisions_sha256"] != decisions_checks["output_sha256"]["review_decisions.csv"] or
            closure.get("closure_status") != "complete_under_user_authorized_review_policy" or
            closure.get("accepted_for_next_stage") != 37258 or closure.get("excluded") != 39):
        raise ValueError("INPUT_PROVENANCE_MISMATCH")
    s2_path = s2_dir / "images_manifest.csv"
    if s2.sha_file(s2_path) != s2_checks["images_manifest_sha256"]:
        raise ValueError("S2_MANIFEST_HASH_MISMATCH")
    paths = {
        "s3_adjudicated": checked_file(s3_dir, s3_checks, "adjudicated_metadata.csv"),
        "s3_accepted": checked_file(s3_dir, s3_checks, "accepted_metadata.csv"),
        "s3_attestation": checked_file(s3_dir, s3_checks, "user_review_attestation.json"),
        "closure_exception": checked_file(closure_dir, closure, "review_policy_exception.json"),
        "closure_second_review": checked_file(closure_dir, closure, "second_review_exception.csv"),
        "decisions": checked_file(decisions_dir, decisions_checks, "review_decisions.csv"),
        "queue": checked_file(decisions_dir, decisions_checks, "review_queue.csv"),
        "evidence": checked_file(decisions_dir, decisions_checks, "evidence_manifest.csv"),
    }
    sources = s2.read_csv(s2_path, set(s2.MANIFEST_FIELDS))
    s3_rows = s2.read_csv(paths["s3_adjudicated"], {"image_id", "raw_plate", "derived_plate"})
    accepted = s2.read_csv(paths["s3_accepted"], {"image_id", "include_status"})
    decisions = s2.read_csv(paths["decisions"], {"image_id", "decision_id", "status"})
    queue = s2.read_csv(paths["queue"], {"image_id", "reason_codes"})
    evidence_rows = s2.read_csv(paths["evidence"], {"relative_path", "sha256"})
    by_source = {r["image_id"]: r for r in sources}
    by_decision = {r["image_id"]: r for r in decisions}
    by_queue = {r["image_id"]: r for r in queue}
    evidence = {r["relative_path"]: r["sha256"] for r in evidence_rows}
    if (not (len(sources) == len(s3_rows) == 37297) or len(by_source) != 37297 or
            len({r["image_id"] for r in s3_rows}) != 37297 or
            len(accepted) != 37258 or len({r["image_id"] for r in accepted}) != 37258 or
            {r["image_id"] for r in accepted} != {r["image_id"] for r in s3_rows if r["include_status"] == "accepted_for_next_stage"} or
            len(decisions) != len(by_decision) != 206 or len(queue) != len(by_queue) != 979 or
            len(evidence_rows) != len(evidence)):
        raise ValueError("INPUT_ROW_ACCOUNTING")
    for decision in decisions:
        for field in ("evidence_image", "evidence_crop", "evidence_overlay"):
            ref = s1.relative_path(decision[field])
            if not ref.startswith("review/") or s2.sha_file(decisions_dir / ref) != evidence.get(ref):
                raise ValueError(f"DECISION_EVIDENCE_HASH_MISMATCH: {decision['image_id']}")
    output_rows = [metadata_row(row, by_source[row["image_id"]], by_decision.get(row["image_id"]),
                                by_queue.get(row["image_id"]), evidence) for row in s3_rows]
    policy_ids = {
        "s3_group_visual_attestation": "S3-ATTESTATION-SHA256-" + s2.sha_file(paths["s3_attestation"]),
        "s3_unflagged_policy": "S3-APPLIED-CHECKS-SHA256-" + s2.sha_file(s3_dir / "checks.json"),
    }
    for row in output_rows:
        if not row["decision_id"]:
            row["decision_id"] = policy_ids[row["decision_basis"]]
    by_s3 = {r["image_id"]: r for r in s3_rows}
    for row in accepted:
        if row != by_s3[row["image_id"]]:
            raise ValueError("ACCEPTED_S3_ROW_MISMATCH")
    source_root = Path(r"D:\TLCN\detection")
    orientation_rows = [row for row in s3_rows if "manual_orientation_flag" in row["s2_review_reasons"].split("|")]
    if len(orientation_rows) != 1 or any(r["include_status"] != "excluded_reviewer_rejected" for r in orientation_rows):
        raise ValueError("ORIENTATION_APPROVAL_REQUIRES_IMPLEMENTED_DERIVATIVE_AND_SIGNOFF")
    orientation = {"snapshot_id": SNAPSHOT, "default_transform": "identity_source_pixel_frame",
                   "rotated_derivatives": 0, "accepted_with_orientation_flag": 0,
                   "checked_source_images": [orientation_evidence(source_root, r | {
                       "width": by_source[r["image_id"]]["width"],
                       "height": by_source[r["image_id"]]["height"]}) for r in orientation_rows],
                   "status": "PASS"}
    counts = Counter(row["include_status"] for row in output_rows)
    validation = Counter(row["plate_validation_status"] for row in output_rows)
    rules = Counter(rule for row in output_rows for rule in row["transformation_rule_codes"].split("|") if rule != "identity")
    reasons = Counter(reason for row in output_rows for reason in row["reason_codes"].split("|") if reason)
    if (len(output_rows) != 37297 or counts["excluded_reviewer_rejected"] != 39 or
            counts["accepted_for_next_stage"] + counts["quarantined_s4_plate_review"] != 37258 or
            any(not row["decision_id"] or not row["normalized_plate"] or row["plate_validation_status"] == "needs_review"
                for row in output_rows if row["include_status"] == "accepted_for_next_stage")):
        raise ValueError("G09_FAIL")
    metadata = csv_bytes(output_rows)
    orientation_bytes = s1.canonical_bytes(orientation) + b"\n"
    provenance = {
        "schema_version": "vnlp-normalized-metadata/1", "snapshot_id": SNAPSHOT,
        "inputs_sha256": {"s2_images_manifest.csv": s2.sha_file(s2_path),
                          **{key: s2.sha_file(path) for key, path in paths.items()}},
        "code_sha256": s2.sha_file(Path(__file__)), "python": os.sys.version.split()[0],
        "policy": "NFC.strip.upper; remove only space/tab/hyphen/dot; S3 proposal and prefix exception require per-image evidence",
        "decision_id_semantics": "S3-* individual reviewer IDs or content-addressed S3 attestation/applied-policy IDs; policy IDs do not imply individual review",
        "source_image_hash_scope": "only one S3 orientation-flagged image; no full source rescan",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance_bytes = s1.canonical_bytes(provenance) + b"\n"
    checks = {"step": "S4-normalize-metadata", "status": "PASS", "snapshot_id": SNAPSHOT,
              "gates": {"G09": "PASS", "G10": "PASS"}, "image_rows": 37297,
              "s3_accepted": 37258, "s3_excluded": 39,
              "include_status_counts": dict(sorted(counts.items())),
              "plate_validation_status_counts": dict(sorted(validation.items())),
              "transformation_rule_counts": dict(sorted(rules.items())),
              "reason_code_counts": dict(sorted(reasons.items())),
              "rotated_derivatives": 0,
              "output_sha256": {"normalized_metadata.csv": hashlib.sha256(metadata).hexdigest(),
                                "orientation_checks.json": hashlib.sha256(orientation_bytes).hexdigest(),
                                "provenance.json": hashlib.sha256(provenance_bytes).hexdigest()}}
    with tempfile.TemporaryDirectory(prefix=".vnlp-s4-", dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / "normalized_metadata.csv").write_bytes(metadata)
        (stage / "orientation_checks.json").write_bytes(orientation_bytes)
        (stage / "provenance.json").write_bytes(provenance_bytes)
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        (stage / "run.jsonl").write_bytes(s1.canonical_bytes({"event": "published", "snapshot_id": SNAPSHOT,
            "input_rows": 37297, "output_rows": 37297, "gates": checks["gates"]}) + b"\n")
        if output.exists():
            raise ValueError("OUTPUT_EXISTS")
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s1", "s2", "s3", "closure", "decisions", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.s1, args.s2, args.s3, args.closure, args.decisions, args.output),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
