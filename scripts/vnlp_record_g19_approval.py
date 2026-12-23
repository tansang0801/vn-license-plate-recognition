"""Record the owner's G19 design approval in a new immutable S8 version.

This migration records the actual chat statement. Unspecified settings remain
pending; G20 splitting authorization cannot be inferred from G19 approval.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from scripts.vnlp_build_manifest import require, sha_file
from scripts.vnlp_preregister_benchmark import (
    BASE, S7, SNAPSHOT, check_file, load, no_split_directories, validate_design,
)
from scripts.vnlp_snapshot import assert_no_reparse_components, canonical_bytes, write_json

STATEMENT = "tôi duyệt g19, triển khai đi"
THREAD = "01a0eb8c-026e-7d00-87d0-23e7252f9582"


def approved_design(previous: dict, version: str, recorded_at: str) -> dict:
    validate_design(previous)
    protocol = copy.deepcopy(previous)
    protocol.update(protocol_version=version, created_at_utc=recorded_at,
                    status="design_approved_pending_configuration",
                    previous_protocol_version=previous["protocol_version"],
                    design_approval_record="g19_design_approval.json")
    protocol["preregistration"].update(
        timing="Owner approved the presented G19 design before any benchmark results; exact missing settings remain pending",
        activation="Keep this design approval. Resolve mandatory settings and any new owner tradeoffs before G19 PASS. G20 requires its own written group-splitting authorization. Publish amendments as new versions.")
    split = protocol["split_policy"]
    split.update(ratios=split["ratio_proposal"], ratio_status="approved_in_g19_design",
                 assignment_status="design_approved_pending_imbalance_and_test_custody")
    uncertainty = protocol["uncertainty"]
    uncertainty.update(status="design_approved_pending_variance_support_and_multiplicity_settings",
                       confidence_level=uncertainty["proposal_confidence_level"],
                       bootstrap_replicates=uncertainty["proposal_bootstrap_replicates"],
                       training_seeds=uncertainty["training_seeds_proposal"],
                       additional_paired_seeds=uncertainty["additional_paired_seeds_proposal"])
    protocol["slices"]["status"] = "definitions_approved_in_g19_design"
    for branch in protocol["experiments"]:
        if branch["id"] != "B4":
            branch["status"] = "design_approved_execution_configuration_pending"
    decisions = protocol.pop("pending_decisions")
    for decision in decisions:
        if decision["id"] == "D07":
            decision.update(status="approved_in_g19_design", owner="user_in_current_chat",
                            evidence="g19_design_approval.json")
        elif decision["id"] in {"D02", "D08"}:
            decision.update(status="partially_resolved", owner="user_in_current_chat")
            decision["remaining"] = (
                "Numeric acceptable split imbalance and test custodian/access enforcement"
                if decision["id"] == "D02" else
                "Numeric high-variance trigger, minimum group support, compute cap and confirmatory multiplicity policy"
            )
    protocol["decision_register"] = decisions
    protocol["pending_decisions"] = [d for d in decisions if d["status"] != "approved_in_g19_design"]
    return protocol


def publish(previous: Path, output: Path) -> dict:
    require(previous == BASE / f"{SNAPSHOT}-s8-v1", "PARENT", "This approval refers to the presented S8 v1")
    require(output.is_absolute() and output.parent == BASE and
            output.name.startswith(f"{SNAPSHOT}-s8-v") and
            output.name.removeprefix(f"{SNAPSHOT}-s8-v").isdigit(), "OUTPUT", "New S8 version required")
    assert_no_reparse_components(output)
    require(not output.exists(), "OUTPUT_EXISTS", str(output))
    parent_checks = load(previous / "checks.json")
    inputs = [check_file(previous / "checks.json")]
    for name, expected in parent_checks["output_sha256"].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, "PATH_ESCAPE", name)
        inputs.append(check_file(previous / name, expected))
    prior = load(previous / "benchmark/protocol.json")
    expected_parent = "014039de22000005404881b3005d1a13b138c0fedc6e97d0baa4c0c10000782d"
    require(sha_file(previous / "benchmark/protocol.json") == expected_parent, "APPROVAL_BINDING", "Presented protocol hash")
    for field, digest in (("export_manifest", "dataset_sha256"), ("group_map", "group_map_sha256"),
                           ("graph_policy", "group_policy_sha256")):
        inputs.append(check_file(Path(prior["dataset"][field]), prior["dataset"][digest]))
    s7 = load(S7 / "checks.json")
    inputs.append(check_file(S7 / "checks.json", prior["dataset"]["s7_checks_sha256"]))
    inputs.extend(check_file(S7 / name, digest) for name, digest in s7["output_sha256"].items())
    scope_checks = [no_split_directories(Path(prior["dataset"]["dataset_root"]))]
    now = datetime.now(timezone.utc).isoformat()
    protocol = approved_design(prior, output.name, now)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=BASE))
    (stage / "benchmark").mkdir()
    shutil.copyfile(previous / "benchmark/accepted_ids.csv", stage / "benchmark/accepted_ids.csv")
    shutil.copyfile(previous / "evidence_s1_s7.json", stage / "evidence_s1_s7.json")
    write_json(stage / "benchmark/protocol.json", protocol)
    protocol_hash = sha_file(stage / "benchmark/protocol.json")
    write_json(stage / "g19_design_approval.json", {
        "schema_version": "vnlp-g19-design-approval/1", "status": "approved",
        "owner": "user_in_current_chat", "owner_statement": STATEMENT,
        "evidence_kind": "explicit user message in current Codex chat", "thread_id": THREAD,
        "recorded_at_utc": now, "message_timestamp_utc": None,
        "timestamp_note": "Recording time is known; the original user message timestamp was not exposed",
        "reviewed_protocol_sha256": expected_parent, "recorded_protocol_sha256": protocol_hash,
        "dataset_sha256": prior["dataset"]["dataset_sha256"],
        "group_policy_sha256": prior["dataset"]["group_policy_sha256"],
        "scope": "G19 presented design and specified proposals; implement the protocol record",
        "specified_proposals_approved": ["group-based 80/10/10 target and seed 20260923",
            "B1-B5 design with B3 eligibility conditions and B4 inactive", "specified metrics and analytical slices",
            "95% paired group bootstrap, 2000 draws, 3 initial paired seeds and at most 2 additional paired seeds"],
        "not_specified_by_approval": "Null configurations, numeric thresholds, GPU/time budget, B3 subset and B5 schedule remain pending",
        "g19_gate_pass_claimed": False, "g20_splitting_authorized": False,
        "benchmark_or_training_authorized": False})
    approval = load(previous / "approval_record.json")
    approval.update(record_created_at_utc=now, protocol_sha256=protocol_hash, protocol_version=output.name,
                    g19_design_approval="g19_design_approval.json")
    write_json(stage / "approval_record.json", approval)
    write_json(stage / "pending_decisions.json", {"protocol_sha256": protocol_hash,
               "decisions": protocol["pending_decisions"], "resolved_decisions": ["D07"],
               "partially_resolved_decisions": ["D02", "D08"]})
    (stage / "reviewer_summary.md").write_text(f"""# S8 — đã ghi nhận duyệt thiết kế G19

Người dùng: “{STATEMENT}”. Bằng chứng: g19_design_approval.json.
Phê duyệt thiết kế đã được ghi nhận, không cần xin lại cùng phê duyệt này.

- Protocol mới: {output.name}
- SHA-256: {protocol_hash}
- Bản được trình bày và duyệt: {previous.name}, hash {expected_parent}.
- Giữ 37.229 accepted IDs, 20.893 group có ảnh accepted; seed 20260923.
- Ghi nhận đề xuất 80/10/10, thiết kế B1–B5, metric/slice và CI 95%, 2000 bootstrap, lịch 3+2 seed theo phạm vi đã trình bày.
- B3 vẫn cần tập con đủ điều kiện hoặc quyết định hoãn; B4 không áp dụng; B5 chưa có lịch scale cụ thể.

G19: **PENDING_CONFIGURATION** — phê duyệt thiết kế đã có, nhưng chưa thể PASS khi còn thiếu cấu hình model/weights/framework, GPU, training budget, optimizer/batch, evaluator và ngưỡng quyết định.
G20: **PENDING_OWNER_DECISION** — chưa có phê duyệt riêng cho chia tập theo group.

Các ngưỡng chưa có giá trị không được suy ra từ câu duyệt thiết kế. Xem pending_decisions.json.
Đang cần thông tin nơi chạy/GPU/ngân sách thời gian và ưu tiên chất lượng–tốc độ để hoàn thiện cấu hình cụ thể.
Dataset, nhãn, group map và S1–S7 giữ nguyên. Split chưa tạo; test_sealed=false. Chưa chạy benchmark/train.
""", encoding="utf-8")
    write_json(stage / "provenance.json", {"schema_version": "vnlp-s8-approval-provenance/1",
        "snapshot_id": SNAPSHOT, "step": "S8-record-G19-design-approval", "created_at_utc": now,
        "previous_version": previous.as_posix(), "previous_protocol_sha256": expected_parent,
        "protocol_sha256": protocol_hash, "code_sha256": sha_file(Path(__file__)),
        "inputs": inputs, "inherited_evidence": "evidence_s1_s7.json is unchanged from verified S8 v1",
        "source_images_rehashed": 0, "derived_images_decoded": 0})
    (stage / "run.jsonl").write_bytes(canonical_bytes({"timestamp_utc": now, "step": "S8",
        "image_id": None, "reason_code": "G19_DESIGN_APPROVAL_RECORDED", "severity": "info",
        "input_hash": expected_parent, "output_hash": protocol_hash}) + b"\n")
    no_split_directories(stage)
    gates = {"G19": "PENDING_CONFIGURATION", "G20": "PENDING_OWNER_DECISION"}
    write_json(stage / "checks.json", {"schema_version": "vnlp-s8-checks/1", "snapshot_id": SNAPSHOT,
        "step": "S8", "status": "PENDING_CONFIGURATION", "mechanical_checks_status": "PASS",
        "gates": gates, "g19_owner_design_approval": "approved", "integrity_errors": 0,
        "test_sealed": False, "no_new_split": True, "scope_checks": scope_checks,
        "blocking_decisions": [d["id"] for d in protocol["pending_decisions"]],
        "output_sha256": {p.relative_to(stage).as_posix(): sha_file(p) for p in sorted(stage.rglob('*')) if p.is_file()}})
    stage.rename(output)
    return {"output": output.as_posix(), "protocol_sha256": protocol_hash, "gates": gates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(publish(args.previous, args.output))
