"""Apply recorded S3 decisions and user plate-text rules to an immutable metadata version."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import vnlp_adjudicate as s3
from scripts import vnlp_build_manifest as s2
from scripts import vnlp_pending_plate_rules as plate_rules
from scripts import vnlp_snapshot as s1


FIELDS = ("image_id", "snapshot_id", "relative_path", "source_sha256", "raw_plate",
          "review_proposed_plate", "plate_before_text_rules", "derived_plate",
          "plate_text_rule_codes", "raw_bbox_xyxy", "review_proposed_bbox_xyxy",
          "derived_bbox_xyxy", "review_status", "include_status", "decision_id",
          "reviewer", "reviewed_at_utc", "review_reason", "acceptance_basis", "exact_duplicate_group",
          "near_duplicate_groups", "s2_review_reasons")
RETENTION_INSTRUCTION = (
    "Keep all 773 queue images without an individual review decision; "
    "apply the recorded decisions to the other 206 images."
)
USER_VISUAL_REVIEW_STATEMENT = (
    "I checked all 773 images; none has a serious defect. The issues observed "
    "were blurred plates and repeated plate numbers. Keep all 773 images."
)


def bbox(value: str, width: int, height: int) -> str:
    try:
        x1, y1, x2, y2 = (int(x.strip()) for x in value.split(","))
    except ValueError as exc:
        raise ValueError(f"BBOX_FORMAT: {value!r}") from exc
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"BBOX_BOUNDS: {value!r} in {width}x{height}")
    return f"{x1},{y1},{x2},{y2}"


def applied_row(source: dict, decision: dict | None, *,
                retain_undecided: bool = False, queued: bool = False,
                user_reviewed_queue: bool = False) -> dict:
    raw_box = ",".join(source[k] for k in ("x1", "y1", "x2", "y2"))
    raw_box = bbox(raw_box, int(source["width"]), int(source["height"]))
    review_status = (decision["status"] if decision else
                     "approved_by_user_visual_check" if user_reviewed_queue and queued else
                     "retained_by_user_instruction" if retain_undecided and queued else
                     "not_in_review_queue" if retain_undecided else "pending_review")
    proposed_plate = decision["proposed_plate"] if decision else ""
    proposed_box = decision["proposed_bbox_xyxy"] if decision else ""
    plate_before = proposed_plate if review_status == "corrected_in_derived" and proposed_plate else source["raw_plate"]
    derived_plate, rule_codes = plate_rules.apply_plate_rules(plate_before)
    derived_box = bbox(proposed_box or raw_box, int(source["width"]), int(source["height"]))
    include = {"approved": "accepted_for_next_stage", "corrected_in_derived": "accepted_for_next_stage",
               "rejected_for_detection": "excluded_reviewer_rejected",
               "uncertain": "quarantined_uncertain", "pending_review": "quarantined_pending_review",
               "approved_by_user_visual_check": "accepted_for_next_stage",
               "retained_by_user_instruction": "accepted_for_next_stage",
               "not_in_review_queue": "accepted_for_next_stage"}[review_status]
    basis = ("individual_review_decision" if decision else
             "user_attested_visual_check_all_773" if user_reviewed_queue and queued else
             "user_bulk_retention_instruction" if retain_undecided and queued else
             "not_flagged_for_s3_review" if retain_undecided else "pending_review")
    return {"image_id": source["image_id"], "snapshot_id": source["snapshot_id"],
            "relative_path": source["relative_path"], "source_sha256": source["source_sha256"],
            "raw_plate": source["raw_plate"], "review_proposed_plate": proposed_plate,
            "plate_before_text_rules": plate_before, "derived_plate": derived_plate,
            "plate_text_rule_codes": rule_codes, "raw_bbox_xyxy": raw_box,
            "review_proposed_bbox_xyxy": proposed_box, "derived_bbox_xyxy": derived_box,
            "review_status": review_status, "include_status": include,
            "decision_id": decision["decision_id"] if decision else "",
            "reviewer": decision["reviewer"] if decision else "",
            "reviewed_at_utc": decision["reviewed_at_utc"] if decision else "",
            "review_reason": decision["reason"] if decision else "",
            "acceptance_basis": basis,
            "exact_duplicate_group": source["exact_duplicate_group"],
            "near_duplicate_groups": source["near_duplicate_groups"],
            "s2_review_reasons": source["review_reasons"]}


def run(s1_dir: Path, s2_dir: Path, s3_dir: Path, output: Path,
        retain_undecided: bool = False, user_reviewed_queue: bool = False) -> dict:
    if user_reviewed_queue and not retain_undecided:
        raise ValueError("USER_REVIEW_REQUIRES_RETENTION")
    for path in (s1_dir, s2_dir, s3_dir, output):
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"PATH_INVALID: {path}")
        s1.assert_no_reparse_components(path)
    target = output.resolve(strict=False)
    source_root = Path(r"D:\TLCN\detection").resolve()
    if (output.exists() or not output.parent.is_dir() or target.is_relative_to(source_root)
            or source_root.is_relative_to(target)):
        raise ValueError(f"OUTPUT_INVALID: {output}")
    for root in (s1_dir, s2_dir, s3_dir):
        resolved = root.resolve()
        if target.is_relative_to(resolved) or resolved.is_relative_to(target):
            raise ValueError(f"OUTPUT_OVERLAP: {output}")

    snapshot, _, _ = s2.validate_s1(s1_dir, 37297)
    s2_checks = json.loads((s2_dir / "checks.json").read_text(encoding="utf-8"))
    s3_checks = json.loads((s3_dir / "checks.json").read_text(encoding="utf-8"))
    manifest_path = s2_dir / "images_manifest.csv"
    decisions_path = s3_dir / "review_decisions.csv"
    queue_path = s3_dir / "review_queue.csv"
    if not (s2_checks.get("status") == s3_checks.get("status") == "PASS" and
            s2_checks.get("snapshot_id") == s3_checks.get("snapshot_id") == snapshot["snapshot_id"] and
            s2.sha_file(manifest_path) == s2_checks.get("images_manifest_sha256") and
            s2.sha_file(decisions_path) == s3_checks.get("output_sha256", {}).get("review_decisions.csv") and
            s2.sha_file(queue_path) == s3_checks.get("output_sha256", {}).get("review_queue.csv") and
            s2.sha_file(s3_dir / "evidence_manifest.csv") == s3_checks.get("output_sha256", {}).get("evidence_manifest.csv")):
        raise ValueError("INPUT_HASH_OR_SNAPSHOT_MISMATCH")
    sources = s2.read_csv(manifest_path, set(s2.MANIFEST_FIELDS))
    decisions = s2.read_csv(decisions_path, set(s3.DECISION_FIELDS))
    queue = s2.read_csv(queue_path, set(s3.QUEUE_FIELDS))
    queue_ids = {row["image_id"] for row in queue}
    grouped = s3.valid_decisions(sources, decisions)
    if (len(sources) != 37297 or len(grouped) != len(decisions) or
            len(queue_ids) != len(queue) or not set(grouped) <= queue_ids or
            len(queue) != s3_checks.get("queue_images")):
        raise ValueError("INPUT_ACCOUNTING")
    evidence_hashes = {r["relative_path"]: r["sha256"] for r in s2.read_csv(
        s3_dir / "evidence_manifest.csv", set(s3.EVIDENCE_FIELDS))}
    for d in decisions:
        if not s3.evidence_exists(s3_dir, d, evidence_hashes):
            raise ValueError(f"EVIDENCE_MISMATCH: {d['image_id']}")
        d["_evidence_ok"] = True
        if s3.decision_state({"review_reasons": ""}, [d])[0] == "quarantined" and d["status"] != "uncertain":
            raise ValueError(f"DECISION_INVALID: {d['image_id']}")

    undecided_queue = queue_ids - set(grouped)
    if retain_undecided and (len(queue) != 979 or len(grouped) != 206 or len(undecided_queue) != 773):
        raise ValueError("BULK_RETENTION_SCOPE_MISMATCH")
    rows = [applied_row(source, grouped.get(source["image_id"], [None])[0],
                        retain_undecided=retain_undecided,
                        queued=source["image_id"] in queue_ids,
                        user_reviewed_queue=user_reviewed_queue) for source in sources]
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("IMAGE_ID_COLLISION")
    changed = [r for r in rows if r["derived_plate"] != r["raw_plate"] or
               r["derived_bbox_xyxy"] != r["raw_bbox_xyxy"]]
    bulk_retained = [r for r in rows if r["review_status"] in
                     {"retained_by_user_instruction", "approved_by_user_visual_check"}]
    accepted = [r for r in rows if r["include_status"] == "accepted_for_next_stage"]
    counts = Counter(r["review_status"] for r in rows)
    include_counts = Counter(r["include_status"] for r in rows)
    rule_counts = Counter(rule for r in rows for rule in r["plate_text_rule_codes"].split("|") if rule)
    files = {"adjudicated_metadata.csv": s2.csv_bytes(rows, FIELDS),
             "changed_metadata.csv": s2.csv_bytes(changed, FIELDS)}
    if retain_undecided:
        files["bulk_retained_queue.csv"] = s2.csv_bytes(bulk_retained, FIELDS)
        files["accepted_metadata.csv"] = s2.csv_bytes(accepted, FIELDS)
    if user_reviewed_queue:
        attestation = {
            "scope": "773 queue images without individual decisions in the S3 source package",
            "source_s3_queue_sha256": s3_checks["output_sha256"]["review_queue.csv"],
            "source_s3_decisions_sha256": s3_checks["output_sha256"]["review_decisions.csv"],
            "statement": USER_VISUAL_REVIEW_STATEMENT,
            "decision": "retain_all_773",
            "reported_issues_across_group": ["blurred_plate", "repeated_plate_number"],
            "issue_assignments_per_image": "not_recorded",
            "individual_review_timestamps": "not_recorded",
            "second_reviewer_attestation": "not_recorded",
        }
        files["user_review_attestation.json"] = s1.canonical_bytes(attestation) + b"\n"
    checks = {"step": "S3-apply-review-and-plate-rules", "status": "PASS",
              "snapshot_id": snapshot["snapshot_id"],
              "input_s2_manifest_sha256": s2_checks["images_manifest_sha256"],
              "input_s3_decisions_sha256": s3_checks["output_sha256"]["review_decisions.csv"],
              "input_s3_evidence_manifest_sha256": s3_checks["output_sha256"]["evidence_manifest.csv"],
              "image_rows": len(rows), "decision_rows": len(decisions),
              "queue_images": len(queue), "bulk_retained_queue_images": len(bulk_retained),
              "retention_instruction": RETENTION_INSTRUCTION if retain_undecided else "",
              "user_visual_review_attested": user_reviewed_queue,
              "input_s3_queue_sha256": s3_checks["output_sha256"]["review_queue.csv"],
              "review_status_counts": dict(counts), "include_status_counts": dict(include_counts),
              "plate_text_rule_counts": dict(rule_counts), "changed_metadata_rows": len(changed),
              "same_plate_images_removed": 0, "source_images_opened": 0,
              "output_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
              "code_sha256": s2.sha_file(Path(__file__)),
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    with tempfile.TemporaryDirectory(prefix=".vnlp-s3-applied-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        (stage / "README.md").write_text(
            "# S3 review decisions and plate text rules\n\nFor every source image, apply the saved "
            "reviewer's proposed plate/bbox first, then remove initial ASCII letters and uppercase "
            "the remaining plate text. Raw labels and review proposals are preserved in separate columns. " +
            ("The user reports having visually checked all 773 remaining queue images and "
             "retains them despite blurred or repeated plate numbers. This is a group attestation; "
             "per-image issue assignments and review timestamps were not recorded. "
             if user_reviewed_queue else
             "The 773 queue images without individual decisions are retained by the user's "
             "bulk instruction, without claiming individual visual review. "
             if retain_undecided else "Unreviewed images remain quarantined. ") +
            ("Other unflagged images are retained. " if retain_undecided else "") +
            "Reviewer-rejected images remain excluded. "
            "No same-plate images are removed. No source file or YOLO label is written.\n",
            encoding="utf-8")
        if output.exists():
            raise ValueError(f"OUTPUT_EXISTS: {output}")
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s1", "s2", "s3", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--retain-undecided", action="store_true")
    parser.add_argument("--user-reviewed-queue", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.s1, args.s2, args.s3, args.output,
                         args.retain_undecided, args.user_reviewed_queue),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
