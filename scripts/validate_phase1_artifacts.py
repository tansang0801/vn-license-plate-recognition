"""Independently validate a generated Phase 1 artifact bundle."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

from phase1_snapshot import (
    ENUMS,
    MANIFEST_FIELDS,
    REASON_CODES,
    SCHEMA_VERSION,
    SOURCE_IDS,
    collision_key,
    source_file_id,
)


EXPECTED_SOURCE_FINGERPRINT = "1cba20e3c18cd6b2621db8a7943b148e26587493bdb8413011f76bbfebf765fd"
EXPECTED_TREE_FINGERPRINT = "29fa0490550d5236098985d44e797b87ee9864b363e193efacda3f69c5861bf3"
REQUIRED_FILES = {
    "audit_delta.json",
    "audit_reconciliation.json",
    "contract.json",
    "evidence_registry.jsonl",
    "pairing_evidence.json",
    "phase_01_gate.json",
    "policy.json",
    "preprocessing_decision_log.md",
    "raw_state_after.json",
    "raw_state_before.json",
    "source_integrity_verification.csv",
    "source_snapshot_manifest.csv",
    "summary.json",
}


class ValidationFailure(RuntimeError):
    """Raised when a Phase 1 artifact assertion fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationFailure(message)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def load_json_array(value: str, field: str) -> list[Any]:
    parsed = json.loads(value)
    require(isinstance(parsed, list), f"Expected JSON array in {field}")
    return parsed


def validate(snapshot_dir: Path) -> dict[str, Any]:
    snapshot_dir = snapshot_dir.resolve(strict=True)
    present = {path.name for path in snapshot_dir.iterdir() if path.is_file()}
    require(REQUIRED_FILES.issubset(present), f"Missing artifacts: {sorted(REQUIRED_FILES - present)}")

    contract = load_json(snapshot_dir / "contract.json")
    policy = load_json(snapshot_dir / "policy.json")
    gate = load_json(snapshot_dir / "phase_01_gate.json")
    summary = load_json(snapshot_dir / "summary.json")
    before = load_json(snapshot_dir / "raw_state_before.json")
    after = load_json(snapshot_dir / "raw_state_after.json")
    delta = load_json(snapshot_dir / "audit_delta.json")
    reconciliation = load_json(snapshot_dir / "audit_reconciliation.json")
    pairing = load_json(snapshot_dir / "pairing_evidence.json")

    snapshot_id = summary["snapshot_id"]
    require(snapshot_dir.name == snapshot_id, "Snapshot directory name does not match snapshot_id")
    for document in (contract, policy, gate, delta, reconciliation, pairing):
        require(document["schema_version"] == SCHEMA_VERSION, "Schema version mismatch")
        require(document["snapshot_id"] == snapshot_id, "Cross-artifact snapshot_id mismatch")

    require(before["source_fingerprint"] == after["source_fingerprint"], "Source fingerprint changed")
    require(before["report_fingerprint"] == after["report_fingerprint"], "Report fingerprint changed")
    require(before["tree_fingerprint"] == after["tree_fingerprint"], "Tree fingerprint changed")
    require(before["source_fingerprint"] == EXPECTED_SOURCE_FINGERPRINT, "Source fingerprint differs from Phase 1 specification")
    require(before["tree_fingerprint"] == EXPECTED_TREE_FINGERPRINT, "Tree fingerprint differs from Phase 1 specification")
    require(before["source_file_count"] == 24211, "Unexpected source count")
    require(before["report_file_count"] == 64, "Unexpected audit report count")

    evidence_ids: set[str] = set()
    with (snapshot_dir / "evidence_registry.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            require(row["snapshot_id"] == snapshot_id, f"Evidence snapshot mismatch at line {line_number}")
            evidence_ref = row["evidence_ref"]
            require(evidence_ref not in evidence_ids, f"Duplicate evidence_ref: {evidence_ref}")
            evidence_ids.add(evidence_ref)
    require(len(evidence_ids) == 24275, "Evidence registry must contain 24,211 row refs and 64 report refs")

    manifest_ids: set[str] = set()
    collision_keys: set[str] = set()
    label_ids: set[str] = set()
    image_pairs: list[str] = []
    counts = {kind: 0 for kind in ENUMS["file_kind"]}
    with (snapshot_dir / "source_snapshot_manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == MANIFEST_FIELDS, "Manifest header differs from contract")
        rows = list(reader)
    for row in rows:
        require(row["schema_version"] == SCHEMA_VERSION, "Manifest schema mismatch")
        require(row["snapshot_id"] == snapshot_id, "Manifest snapshot mismatch")
        require(row["source_id"] in SOURCE_IDS, f"Unknown source: {row['source_id']}")
        expected_id = source_file_id(row["source_id"], row["relative_path"], row["source_sha256"])
        require(row["source_file_id"] == expected_id, f"source_file_id mismatch: {row['relative_path']}")
        require(row["source_file_id"] not in manifest_ids, f"Duplicate source_file_id: {row['source_file_id']}")
        manifest_ids.add(row["source_file_id"])
        expected_collision = collision_key(row["relative_path"])
        require(row["path_collision_key"] == expected_collision, f"Collision key mismatch: {row['relative_path']}")
        require(expected_collision not in collision_keys, f"Path collision: {row['relative_path']}")
        collision_keys.add(expected_collision)
        require(row["file_kind"] in ENUMS["file_kind"], "Unknown file kind")
        require(row["decode_status"] in ENUMS["decode_status"], "Unknown decode status")
        require(row["pairing_status"] in ENUMS["pairing_status"], "Unknown pairing status")
        reasons = load_json_array(row["reason_codes"], "reason_codes")
        refs = load_json_array(row["evidence_refs"], "evidence_refs")
        require(all(reason in REASON_CODES for reason in reasons), f"Unknown reason code: {row['relative_path']}")
        require(bool(refs) and all(ref in evidence_ids for ref in refs), f"Missing/unregistered evidence: {row['relative_path']}")
        counts[row["file_kind"]] += 1
        if row["file_kind"] == "label":
            label_ids.add(row["source_file_id"])
        elif row["file_kind"] == "image":
            require(row["image_id"] == row["source_file_id"], "image_id mismatch")
            require(row["content_id"] == row["source_sha256"], "content_id mismatch")
            require(row["pairing_status"] == "paired", f"Unpaired image: {row['relative_path']}")
            image_pairs.append(row["paired_label_file_id"])
    require(len(rows) == 24211, "Manifest row count mismatch")
    require(counts == {"image": 12099, "label": 12099, "yaml": 5, "readme": 8, "other": 0}, f"File-kind counts mismatch: {counts}")
    require(len(image_pairs) == len(set(image_pairs)) == 12099, "Image-label relation is not bijective")
    require(set(image_pairs) == label_ids, "Image-label FK coverage mismatch")

    with (snapshot_dir / "source_integrity_verification.csv").open("r", encoding="utf-8", newline="") as handle:
        integrity = list(csv.DictReader(handle))
    require(len(integrity) == 24211, "Integrity row count mismatch")
    for row in integrity:
        require(row["gate_status"] == "PASS", f"Integrity failure: {row['source_file_id']}")
        require(row["expected_sha256"] == row["observed_sha256"], "Integrity SHA mismatch")
        require(row["expected_size_bytes"] == row["observed_size_bytes"], "Integrity size mismatch")
        require(row["expected_mtime_ns"] == row["observed_mtime_ns"], "Integrity mtime mismatch")
        refs = load_json_array(row["evidence_refs"], "integrity.evidence_refs")
        require(bool(refs) and all(ref in evidence_ids for ref in refs), "Integrity evidence is missing")

    require(delta["summary"]["blocker_count"] == 0 and not delta["differences"], "Audit delta is not clean")
    require(not reconciliation["source_deltas"], "Source/audit reconciliation has deltas")
    require(not reconciliation["report_manifest_deltas"], "Report manifest reconciliation has deltas")
    require(not reconciliation["metric_deltas"], "Audit metric reconciliation has deltas")
    require(len(reconciliation["metric_reconciliation"]) == 23, "Audit metric set is incomplete")
    require(all(item["matched"] for item in reconciliation["metric_reconciliation"]), "Audit metric mismatch")
    require(pairing["issues"] == [] and pairing["paired_images"] == pairing["paired_labels"] == 12099, "Pairing evidence failed")

    check_ids = {item["check_id"] for item in gate["check_results"]}
    require(len(check_ids) == 9, "Phase gate automated check set is incomplete")
    for check in gate["check_results"]:
        require(check["passed"], f"Automated gate failed: {check['check_id']}")
        require(bool(check["evidence_refs"]), f"Gate check lacks evidence: {check['check_id']}")
        require(all(ref in evidence_ids for ref in check["evidence_refs"]), f"Gate check has unknown evidence: {check['check_id']}")
    require(gate["gate_status"] == gate["P01_READY"] == summary["P01_READY"], "Gate status mismatch")
    require(gate["gate_status"] == "BLOCKED", "Current unapproved policy must remain fail-closed")
    require(gate["owner"] is None and policy["owner"] is None, "Human owner was inferred")
    require(policy["approvals"] == [] and policy["verification_status"] == "not-verified", "Human approval was inferred")
    require(len(gate["blockers"]) == 5, "Expected product blockers are incomplete")

    return {
        "status": "PASS",
        "snapshot_id": snapshot_id,
        "automated_checks": 9,
        "manifest_rows": len(rows),
        "evidence_rows": len(evidence_ids),
        "integrity_rows": len(integrity),
        "audit_metrics": len(reconciliation["metric_reconciliation"]),
        "P01_READY": gate["P01_READY"],
        "product_blockers": gate["blockers"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = validate(args.snapshot_dir)
    except (ValidationFailure, json.JSONDecodeError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
