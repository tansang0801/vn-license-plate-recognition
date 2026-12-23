"""Apply user-specified plate text rules to unreviewed VNLP labels in a new sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import vnlp_adjudicate as s3
from scripts import vnlp_build_manifest as s2
from scripts import vnlp_snapshot as s1


FIELDS = ("image_id", "relative_path", "source_sha256", "raw_plate", "derived_plate",
          "rule_codes", "review_status", "source_manifest_status")


def apply_plate_rules(raw: str) -> tuple[str, str]:
    without_prefix = re.sub(r"^[A-Za-z]+", "", raw)
    if not without_prefix:
        raise ValueError(f"Plate would become empty: {raw!r}")
    result = without_prefix.upper()
    rules = []
    if without_prefix != raw:
        rules.append("remove_leading_letters")
    if result != without_prefix:
        rules.append("uppercase_letters")
    return result, "|".join(rules)


def run(s1_dir: Path, s2_dir: Path, package: Path, decisions_path: Path, output: Path) -> dict:
    for path in (s1_dir, s2_dir, package, decisions_path, output):
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"PATH_INVALID: {path}")
        s1.assert_no_reparse_components(path)
    target = output.resolve(strict=False)
    source_root = Path(r"D:\TLCN\detection").resolve()
    if (output.exists() or not output.parent.is_dir() or target.is_relative_to(source_root)
            or source_root.is_relative_to(target)):
        raise ValueError(f"OUTPUT_INVALID: {output}")
    for root in (s1_dir, s2_dir, package):
        resolved = root.resolve()
        if target.is_relative_to(resolved) or resolved.is_relative_to(target):
            raise ValueError(f"OUTPUT_OVERLAP: {output}")

    snapshot, _, _ = s2.validate_s1(s1_dir, 37297)
    s2_checks = json.loads((s2_dir / "checks.json").read_text(encoding="utf-8"))
    package_checks = json.loads((package / "checks.json").read_text(encoding="utf-8"))
    manifest_path = s2_dir / "images_manifest.csv"
    queue_path = package / "review_queue.csv"
    if not (s2_checks.get("status") == "PASS" and
            s2_checks.get("snapshot_id") == snapshot["snapshot_id"] and
            s2.sha_file(manifest_path) == s2_checks.get("images_manifest_sha256") and
            package_checks.get("snapshot_id") == snapshot["snapshot_id"] and
            s2.sha_file(queue_path) == package_checks.get("output_sha256", {}).get("review_queue.csv")):
        raise ValueError("INPUT_HASH_OR_SNAPSHOT_MISMATCH")
    rows = s2.read_csv(manifest_path, set(s2.MANIFEST_FIELDS))
    queue = {r["image_id"]: r for r in s2.read_csv(queue_path, set(s3.QUEUE_FIELDS))}
    decisions = s2.read_csv(decisions_path, set(s3.DECISION_FIELDS))
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows) or len(queue) != package_checks["queue_images"]:
        raise ValueError("INPUT_ID_COLLISION")
    grouped = s3.valid_decisions(rows, decisions)
    if any(iid not in queue or len(group) != 1 for iid, group in grouped.items()):
        raise ValueError("REVIEW_RECORD_OUTSIDE_QUEUE_OR_REPEATED")
    evidence_hashes = {r["relative_path"]: r["sha256"] for r in s2.read_csv(
        package / "evidence_manifest.csv", set(s3.EVIDENCE_FIELDS))}
    if any(not s3.evidence_exists(package, d, evidence_hashes) for d in decisions):
        raise ValueError("REVIEW_EVIDENCE_MISMATCH")

    pending = []
    changed = []
    counts = Counter()
    for row in rows:
        if row["image_id"] in grouped:
            continue
        derived, rules = apply_plate_rules(row["raw_plate"])
        result = {"image_id": row["image_id"], "relative_path": row["relative_path"],
                  "source_sha256": row["source_sha256"], "raw_plate": row["raw_plate"],
                  "derived_plate": derived, "rule_codes": rules,
                  "review_status": "pending_review", "source_manifest_status": row["status"]}
        pending.append(result)
        if rules:
            changed.append(result)
            counts.update(rules.split("|"))
    if len(pending) + len(grouped) != 37297:
        raise ValueError("ACCOUNTING_MISMATCH")

    files = {"pending_plate_manifest.csv": s2.csv_bytes(pending, FIELDS),
             "plate_corrections.csv": s2.csv_bytes(changed, FIELDS)}
    checks = {"step": "S3-pending-plate-rules", "status": "PASS",
              "snapshot_id": snapshot["snapshot_id"],
              "input_s2_manifest_sha256": s2_checks["images_manifest_sha256"],
              "input_review_queue_sha256": package_checks["output_sha256"]["review_queue.csv"],
              "input_decisions_sha256": s2.sha_file(decisions_path),
              "input_evidence_manifest_sha256": s2.sha_file(package / "evidence_manifest.csv"),
              "recorded_review_images_unchanged": len(grouped),
              "unreviewed_images": len(pending), "corrected_pending_images": len(changed),
              "rule_counts": dict(counts), "same_plate_images_removed": 0,
              "source_images_opened": 0, "source_images_modified": 0,
              "output_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
              "code_sha256": s2.sha_file(Path(__file__)),
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    with tempfile.TemporaryDirectory(prefix=".vnlp-s3-plate-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        (stage / "README.md").write_text(
            "# Pending plate text rules\n\nOnly images without a saved review decision appear here. "
            "`derived_plate` removes initial ASCII letters and uppercases remaining letters. "
            "`raw_plate` and all source images remain unchanged. These labels remain pending review. "
            "No image is removed because it shares a plate with another image.\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"OUTPUT_EXISTS: {output}")
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s1", "s2", "package", "decisions", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.s1, args.s2, args.package, args.decisions, args.output),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
