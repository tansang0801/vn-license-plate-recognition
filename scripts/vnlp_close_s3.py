"""Close S3 under the user's explicit exception to the second-review requirement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import vnlp_build_manifest as s2
from scripts import vnlp_snapshot as s1


EXCEPTION_FIELDS = ("image_id", "relative_path", "source_sha256", "reason_codes",
                    "final_review_status", "include_status", "acceptance_basis",
                    "individual_reviewer", "exception_basis")
USER_EXCEPTION = "không cần, tôi đã xem kỹ rồi"


def checked_file(folder: Path, checks: dict, name: str) -> Path:
    path = folder / name
    expected = checks.get("output_sha256", {}).get(name)
    if not expected or s2.sha_file(path) != expected:
        raise ValueError(f"INPUT_FILE_HASH_MISMATCH: {path}")
    return path


def run(original_s3: Path, decisions_s3: Path, applied_s3: Path, output: Path) -> dict:
    for path in (original_s3, decisions_s3, applied_s3, output):
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"PATH_INVALID: {path}")
        s1.assert_no_reparse_components(path)
    if output.exists() or not output.parent.is_dir():
        raise ValueError(f"OUTPUT_INVALID: {output}")
    target = output.resolve(strict=False)
    for source in (original_s3, decisions_s3, applied_s3, Path(r"D:\TLCN\detection")):
        resolved = source.resolve()
        if target.is_relative_to(resolved) or resolved.is_relative_to(target):
            raise ValueError(f"OUTPUT_OVERLAP: {output}")

    original_checks = json.loads((original_s3 / "checks.json").read_text(encoding="utf-8"))
    decision_checks = json.loads((decisions_s3 / "checks.json").read_text(encoding="utf-8"))
    applied_checks = json.loads((applied_s3 / "checks.json").read_text(encoding="utf-8"))
    snapshot_ids = {c.get("snapshot_id") for c in (original_checks, decision_checks, applied_checks)}
    if (len(snapshot_ids) != 1 or None in snapshot_ids or
            any(c.get("status") != "PASS" for c in (original_checks, decision_checks, applied_checks)) or
            original_checks.get("step") != "S3" or decision_checks.get("step") != "S3" or
            applied_checks.get("step") != "S3-apply-review-and-plate-rules" or
            not applied_checks.get("user_visual_review_attested") or
            original_checks.get("queue_images") != decision_checks.get("queue_images") != 979 or
            applied_checks.get("input_s3_decisions_sha256") !=
            decision_checks.get("output_sha256", {}).get("review_decisions.csv")):
        raise ValueError("INPUT_PACKAGE_INVALID")
    original_queue = s2.read_csv(checked_file(original_s3, original_checks, "review_queue.csv"),
                                 {"image_id", "relative_path", "source_sha256", "reason_codes",
                                  "needs_second_reviewer"})
    decisions = s2.read_csv(checked_file(decisions_s3, decision_checks, "review_decisions.csv"),
                            {"image_id", "status", "second_reviewer", "second_reviewed_at_utc"})
    metadata = s2.read_csv(checked_file(applied_s3, applied_checks, "adjudicated_metadata.csv"),
                           {"image_id", "relative_path", "source_sha256", "review_status",
                            "include_status", "acceptance_basis", "reviewer"})
    checked_file(applied_s3, applied_checks, "user_review_attestation.json")
    if (len(original_queue) != 979 or len(decisions) != 206 or len(metadata) != 37297 or
            len({r["image_id"] for r in original_queue}) != 979 or
            len({r["image_id"] for r in decisions}) != 206 or
            len({r["image_id"] for r in metadata}) != 37297):
        raise ValueError("ROW_ACCOUNTING")
    by_id = {r["image_id"]: r for r in metadata}
    decision_ids = {r["image_id"] for r in decisions}
    if (not decision_ids <= {r["image_id"] for r in original_queue} or
            Counter(r["include_status"] for r in metadata) !=
            {"accepted_for_next_stage": 37258, "excluded_reviewer_rejected": 39} or
            Counter(r["review_status"] for r in metadata) !=
            {"approved": 140, "corrected_in_derived": 27,
             "rejected_for_detection": 39, "approved_by_user_visual_check": 773,
             "not_in_review_queue": 36318}):
        raise ValueError("FINAL_STATE_ACCOUNTING")
    flagged = [r for r in original_queue if r["needs_second_reviewer"] == "yes"]
    if len(flagged) != 140 or any(r["needs_second_reviewer"] not in {"yes", "no"} for r in original_queue):
        raise ValueError("SECOND_REVIEW_FLAG_ACCOUNTING")
    if any(d["second_reviewer"] or d["second_reviewed_at_utc"] for d in decisions):
        raise ValueError("UNEXPECTED_SECOND_REVIEW_RECORD")
    exceptions = []
    for flag in flagged:
        row = by_id.get(flag["image_id"])
        if (row is None or row["relative_path"] != flag["relative_path"] or
                row["source_sha256"] != flag["source_sha256"] or
                row["include_status"] not in
                {"accepted_for_next_stage", "excluded_reviewer_rejected"}):
            raise ValueError(f"FLAG_SOURCE_MISMATCH: {flag['image_id']}")
        exceptions.append({"image_id": row["image_id"],
                           "relative_path": row["relative_path"],
                           "source_sha256": row["source_sha256"],
                           "reason_codes": flag["reason_codes"],
                           "final_review_status": row["review_status"],
                           "include_status": row["include_status"],
                           "acceptance_basis": row["acceptance_basis"],
                           "individual_reviewer": row["reviewer"],
                           "exception_basis": "user_waived_independent_second_review"})
    exception_counts = Counter("recorded_decision" if r["image_id"] in decision_ids else
                               "user_group_visual_check" for r in exceptions)
    if exception_counts != {"recorded_decision": 127, "user_group_visual_check": 13}:
        raise ValueError("SECOND_REVIEW_SCOPE_MISMATCH")

    policy = {"decision": "waive_independent_second_review_for_140_originally_flagged_images",
              "user_statement": USER_EXCEPTION,
              "scope": "140 rows flagged needs_second_reviewer=yes in original S3 queue",
              "exception_counts": dict(exception_counts),
              "independent_second_reviewer_recorded": 0,
              "meaning": "Owner accepts the existing visual checks and decisions; no second review is claimed."}
    files = {"second_review_exception.csv": s2.csv_bytes(exceptions, EXCEPTION_FIELDS),
             "review_policy_exception.json": s1.canonical_bytes(policy) + b"\n"}
    checks = {"step": "S3-closure", "status": "PASS",
              "closure_status": "complete_under_user_authorized_review_policy",
              "snapshot_id": applied_checks["snapshot_id"],
              "input_original_queue_sha256": original_checks["output_sha256"]["review_queue.csv"],
              "input_decisions_sha256": decision_checks["output_sha256"]["review_decisions.csv"],
              "input_applied_metadata_sha256": applied_checks["output_sha256"]["adjudicated_metadata.csv"],
              "input_visual_review_attestation_sha256":
                  applied_checks["output_sha256"]["user_review_attestation.json"],
              "source_image_rows": len(metadata), "review_queue_rows": len(original_queue),
              "recorded_decisions": len(decisions), "user_group_reviewed": 773,
              "second_review_rule_exceptions": len(exceptions),
              "accepted_for_next_stage": 37258, "excluded": 39, "pending": 0,
              "output_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
              "code_sha256": s2.sha_file(Path(__file__)),
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    with tempfile.TemporaryDirectory(prefix=".vnlp-s3-closure-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        (stage / "README.md").write_text(
            "# S3 closure\n\nThe owner reports reviewing all 773 remaining queue images and "
            "explicitly waives the original independent second-review requirement for the "
            "140 flagged images. Their identities and final outcomes are in "
            "`second_review_exception.csv`. This records a policy exception and does not "
            "claim that an independent second review occurred. The approved metadata is in "
            f"`{applied_s3 / 'adjudicated_metadata.csv'}`. Source images are unchanged.\n",
            encoding="utf-8")
        if output.exists():
            raise ValueError(f"OUTPUT_EXISTS: {output}")
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-s3", "decisions-s3", "applied-s3", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.original_s3, args.decisions_s3, args.applied_s3, args.output),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
