"""S8 draft only. Verify published evidence and publish protocol; never split/train.

Run from project root: py -3.11 -m scripts.vnlp_preregister_benchmark --output ...
No approval command: actual owner decisions require a new, reviewed version.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from scripts.vnlp_build_manifest import read_csv, require, sha_file
from scripts.vnlp_snapshot import assert_no_reparse_components, canonical_bytes, write_json

SNAPSHOT = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
BASE = Path("D:/TLCN/derived/vnlp-yolo")
PROJECT = Path(__file__).resolve().parents[1]
S7 = BASE / f"{SNAPSHOT}-s7-v1"
S5 = BASE / f"{SNAPSHOT}-s5-v3"
DESIGN = PROJECT / "artifacts/vnlp-s8-draft/protocol_design.json"
AUDIT = Path("D:/TLCN/detection/audit/_raw_report")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_file(path: Path, expected: str | None = None) -> dict:
    require(path.is_absolute() and not any(p.startswith('.') for p in path.parts),
            "UNPUBLISHED_INPUT", str(path))
    assert_no_reparse_components(path)
    before = path.stat()
    digest = sha_file(path)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino), "INPUT_CHANGED", str(path))
    require(expected is None or digest == expected, "HASH_MISMATCH", str(path))
    return {"path": path.as_posix(), "sha256": digest, "size_bytes": after.st_size}


def no_split_directories(root: Path) -> dict:
    """Inspect only this published VNLP root, never hidden staging or other datasets."""
    found = []
    for current, directories, _ in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories if not name.startswith('.')]
        for name in directories:
            path = Path(current) / name
            assert_no_reparse_components(path)
            if name.casefold() in {"train", "val", "validation", "test"}:
                found.append(path.as_posix())
    require(not found, "SPLIT_DIRECTORY_EXISTS", str(found))
    return {"root": root.as_posix(), "forbidden_directory_count": 0}


def validate_design(protocol: dict) -> None:
    require(protocol["seed"] == 20260923, "SEED", "S8 seed")
    require(protocol["status"] == "draft_pending_owner_decision", "DRAFT", "No implicit approval")
    require(protocol["results"] is None and protocol["selected_preprocessing"] is None,
            "SCOPE", "No benchmark results or selection in S8")
    split = protocol["split_policy"]
    require(split["status"] == "not_created" and split["test_sealed"] is False and
            split["test_manifest"] is None and split["master_split_manifest"] is None,
            "SPLIT_STATE", "No split or sealed test exists")
    experiments = protocol["experiments"]
    require([b["id"] for b in experiments] == [f"B{i}" for i in range(1, 6)],
            "BRANCHES", "B1-B5 required")
    for branch in experiments:
        require(all(branch.get(k) for k in ("hypothesis", "baseline", "arms", "independent_variables",
                    "fixed_conditions", "decision_rule", "budget", "variance_rule")),
                "BRANCH_SCHEMA", branch["id"])
    require(experiments[1]["arms"] == [512, 640, 768], "SIZES", "Experimental candidates only")
    require(experiments[3]["status"] == "not_applicable_no_eligible_rotated_derivatives",
            "ORIENTATION", "No eligible B4")
    require({d["id"] for d in protocol["pending_decisions"]} == {f"D{i:02}" for i in range(1, 12)},
            "DECISIONS", "All owner decisions explicit")
    require(all(d["status"] == "pending_owner_decision" and d["owner"] is None
                for d in protocol["pending_decisions"]), "APPROVAL", "No invented owner approval")


def verify_inputs() -> tuple[dict, dict, list[dict]]:
    checks = load(S7 / "checks.json")
    require(checks["status"] == "PASS" and checks["hard_errors"] == 0 and
            checks["gates"] == {"G17": "PASS", "G18": "PASS"}, "S7_GATE", "S7 must pass")
    inputs = [check_file(S7 / "checks.json")]
    for name, digest in checks["output_sha256"].items():
        require(Path(name).name == name, "PATH_ESCAPE", name)
        inputs.append(check_file(S7 / name, digest))
    candidate, validation, lineage = [load(S7 / name) for name in
                                      ("candidate.json", "validation.json", "lineage.json")]
    require(candidate["snapshot_id"] == validation["snapshot_id"] == checks["snapshot_id"] == SNAPSHOT,
            "SNAPSHOT", "S7 snapshot mismatch")
    require(candidate["status"] == validation["status"] == "PASS" and validation["hard_errors"] == 0,
            "CANDIDATE", "Published candidate required")
    lineage_digest = hashlib.sha256(canonical_bytes(sorted(lineage["files"],
                                   key=lambda r: (r["role"], r["path"])))).hexdigest()
    require(lineage_digest == lineage["sha256"] == candidate["lineage_sha256"] == validation["lineage_sha256"],
            "LINEAGE", "Logical lineage hash differs from lineage.json file hash by design")
    for field, filename in (("validation_sha256", "validation.json"),
                            ("checksum_manifest_sha256", "checksum_manifest.csv")):
        require(candidate[field] == checks["output_sha256"][filename], "CANDIDATE_HASH", field)
    # S7 has already verified all source/derived bytes and decoded all accepted images.
    # Reverify referenced reports/manifests/code/review evidence, never dataset pixels.
    seen = {r["path"]: r for r in inputs}
    for row in lineage["files"]:
        path = Path(row["path"])
        require(not (path.parent.name in {"images", "labels"}), "UNEXPECTED_DATA_READ", str(path))
        if row["path"] not in seen:
            seen[row["path"]] = check_file(path, row["sha256"])
        require(seen[row["path"]]["sha256"] == row["sha256"], "LINEAGE_REFERENCE", row["role"])
    inputs = list(seen.values())
    s6 = Path(candidate["dataset_root"])
    require(candidate["dataset_kind"] == "unsplit_reference" and s6.parent == BASE and
            s6.name == f"{SNAPSHOT}-s6-v1", "DATASET_ROOT", "Use candidate.dataset_root")
    require(candidate["export_manifest_sha256"] == sha_file(s6 / "export_manifest.csv"),
            "EXPORT_HASH", "S6 manifest")
    prior_gates = {}
    gate_sources = []
    for row in lineage["files"]:
        if row["role"] in {"s1/checks.json", "s2/checks.json", "decisions/checks.json", "s3/checks.json",
                           "closure/checks.json", "s4/checks.json", "s5/checks.json", "s6/checks.json"}:
            data = load(Path(row["path"]))
            require(data["status"] == "PASS" and data["snapshot_id"] == SNAPSHOT,
                    "UPSTREAM_GATE", row["role"])
            prior_gates.update(data.get("gates", {}))
            gate_sources.append({"role": row["role"], "path": row["path"], "sha256": row["sha256"],
                                 "status": data["status"], "gates": data.get("gates", {})})
    prior_gates.update(checks["gates"])
    require(prior_gates == {f"G{i:02}": "PASS" for i in range(1, 19)}, "UPSTREAM_GATE", "G01-G18")
    graph = load(S5 / "graph_policy.json")
    require(graph["snapshot_id"] == SNAPSHOT and graph["graph_policy_version"] == "vnlp-leakage-graph/1",
            "GRAPH", "Frozen S5 v3 policy")
    exports = read_csv(s6 / "export_manifest.csv", {"image_id", "group_id", "include_status"})
    groups = read_csv(S5 / "image_group_map.csv", {"image_id", "group_id", "include_status", "graph_policy_version"})
    group_map = {r["image_id"]: r for r in groups}
    require(len(group_map) == len(groups) == validation["counts"]["images_accounted"], "GROUP_MAP", "Unique full IDs")
    require(len({r["image_id"] for r in exports}) == len(exports) == validation["counts"]["exported"],
            "ACCEPTED_IDS", "Unique accepted IDs")
    for row in exports:
        mapped = group_map[row["image_id"]]
        require(row["include_status"] == mapped["include_status"] == "accepted_for_next_stage" and
                row["group_id"] == mapped["group_id"] and mapped["graph_policy_version"] == graph["graph_policy_version"],
                "ACCEPTED_GROUP", row["image_id"])
    require({r["image_id"] for r in exports} ==
            {r["image_id"] for r in groups if r["include_status"] == "accepted_for_next_stage"},
            "ACCEPTED_SET", "Export and group map accepted sets differ")
    orientation_path = next(Path(r["path"]) for r in lineage["files"] if r["role"] == "s4/orientation_checks.json")
    orientation = load(orientation_path)
    require(orientation["rotated_derivatives"] == orientation["accepted_with_orientation_flag"] == 0,
            "B4_ELIGIBILITY", "Revise protocol if rotated derivatives exist")
    evidence = {"schema_version": "vnlp-s8-evidence/1", "snapshot_id": SNAPSHOT,
                "verification_scope": "Published S7 artifacts and referenced lineage artifacts; no source or S6 image/label rehash/decode",
                "s7_artifact_count": len(checks["output_sha256"]), "lineage_record_count": len(lineage["files"]),
                "logical_lineage_sha256": lineage_digest, "gate_sources": gate_sources, "upstream_gates": prior_gates,
                "s7_validation_counts": validation["counts"], "excluded_by_status": validation["excluded_by_status"],
                "accepted_count": len(exports), "accepted_group_count": len({r["group_id"] for r in exports}),
                "total_group_count": len({r["group_id"] for r in groups}), "rotated_derivatives": 0,
                "split_directory_checks": [no_split_directories(root) for root in (s6, S5, S7)],
                "existing_approvals": [
                    {"scope": "Retain 773 S3 images", "source_role": "s3/user_review_attestation.json"},
                    {"scope": "Waive independent second review for 140 S3 queue rows", "source_role": "closure/review_policy_exception.json"},
                    {"scope": "BBox visual review of all 39 S6 overlays", "source_role": "s6/overlay_attestation"}],
                "approval_limit": "These attestations do not approve splitting, benchmark settings, pilot or training",
                "source_validation_inherited_from": load(S7 / "provenance.json")["finished_at_utc"],
                "limitation": "Current source/S6 pixel bytes not re-read; full byte/decode claims are inherited from hash-verified S7 evidence"}
    binding = {"snapshot_id": SNAPSHOT, "dataset_version": s6.name, "dataset_root": s6.as_posix(),
               "s7_candidate_version": candidate["candidate_version"],
               "candidate_sha256": sha_file(S7 / "candidate.json"),
               "dataset_hash_kind": "sha256 of immutable S6 export_manifest.csv containing image/label digests",
               "dataset_sha256": candidate["export_manifest_sha256"],
               "export_manifest": (s6 / "export_manifest.csv").as_posix(),
               "s7_checks_sha256": sha_file(S7 / "checks.json"), "lineage_sha256": lineage_digest,
               "lineage_file_sha256": checks["output_sha256"]["lineage.json"],
               "graph_policy_version": graph["graph_policy_version"],
               "graph_policy": (S5 / "graph_policy.json").as_posix(),
               "group_policy_sha256": sha_file(S5 / "graph_policy.json"),
               "group_map": (S5 / "image_group_map.csv").as_posix(),
               "group_map_sha256": sha_file(S5 / "image_group_map.csv"),
               "accepted_count": len(exports), "accepted_group_count": evidence["accepted_group_count"]}
    evidence["verified_inputs"] = inputs
    return binding, evidence, exports


def publish(output: Path) -> dict:
    require(output.is_absolute() and output.parent == BASE and output.name.startswith(f"{SNAPSHOT}-s8-v") and
            output.name.removeprefix(f"{SNAPSHOT}-s8-v").isdigit(), "OUTPUT", "New S8 version under derived root")
    assert_no_reparse_components(output)
    require(not output.exists(), "OUTPUT_EXISTS", str(output))
    design = load(DESIGN)
    validate_design(design)
    binding, evidence, exports = verify_inputs()
    extra_inputs = [DESIGN, Path(__file__), PROJECT / "scripts/vnlp_snapshot.py",
                    PROJECT / "scripts/vnlp_build_manifest.py", PROJECT / "tests/test_vnlp_preregister_benchmark.py",
                    AUDIT / "10_preprocessing_plan.md", AUDIT / "preprocessing_acceptance_matrix.csv",
                    AUDIT / "image_quality_metrics.csv", AUDIT / "manual_review_results.csv"]
    evidence["verified_inputs"].extend(check_file(p) for p in extra_inputs)
    now = datetime.now(timezone.utc).isoformat()
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=BASE))
    (stage / "benchmark").mkdir()
    with (stage / "benchmark/accepted_ids.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "group_id"])
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in sorted(exports, key=lambda r: r["image_id"]))
    binding.update(accepted_ids="benchmark/accepted_ids.csv",
                   accepted_ids_sha256=sha_file(stage / "benchmark/accepted_ids.csv"))
    protocol = dict(design, protocol_version=output.name, created_at_utc=now, dataset=binding)
    protocol["slice_evidence"] = [{"path": p.as_posix(), "sha256": sha_file(p)} for p in
                                  (AUDIT / "image_quality_metrics.csv", AUDIT / "manual_review_results.csv")]
    validate_design(protocol)
    write_json(stage / "benchmark/protocol.json", protocol)
    protocol_hash = sha_file(stage / "benchmark/protocol.json")
    approval = {"schema_version": "vnlp-s8-approval/1", "status": "pending_owner_decision",
                "record_created_at_utc": now, "owner": None, "approved_at_utc": None,
                "owner_statement": None, "approval_evidence": None,
                "dataset_version": binding["dataset_version"], "dataset_sha256": binding["dataset_sha256"],
                "dataset_hash_kind": binding["dataset_hash_kind"], "snapshot_id": SNAPSHOT,
                "protocol_sha256": protocol_hash, "protocol_version": output.name,
                "group_policy_sha256": binding["group_policy_sha256"], "group_map_sha256": binding["group_map_sha256"],
                "requested_scope": "Only transition to a future group-based splitting task after all hard gates pass",
                "authorized_actions": [], "not_authorized": ["image-random split", "microbenchmark", "pilot", "training", "final preprocessing selection"],
                "conditions": ["All pending mandatory protocol decisions resolved in a new approved immutable version",
                               "G01-G19 PASS and hash-bound written owner approval for G20",
                               "No existing train/val/test directories in this VNLP dataset output"],
                "no_inferred_signature": True}
    write_json(stage / "approval_record.json", approval)
    write_json(stage / "pending_decisions.json", {"protocol_sha256": protocol_hash, "decisions": protocol["pending_decisions"]})
    evidence["verified_at_utc"] = now
    write_json(stage / "evidence_s1_s7.json", evidence)
    rows = ["| ID | Quyết định cần chủ sở hữu chốt |", "|---|---|"]
    rows.extend(f"| {d['id']} | {d['topic']}: {d['required']} |" for d in protocol["pending_decisions"])
    summary = f"""# S8 — bản protocol chờ duyệt

Version: `{output.name}`. Protocol SHA-256: `{protocol_hash}`.

S7 và các artifact lineage đã kiểm hash; G01–G18 PASS theo bằng chứng đã xuất bản. Dataset lấy từ candidate.json: `{binding['dataset_root']}`.
37.229 accepted trong {binding['accepted_group_count']:,} group có ảnh accepted; 29 quarantine và 39 rejected. Graph đầy đủ có 20.923 group/37.297 node, giữ cả node excluded để không phá cầu chống leakage. S8 không rehash/decode lại toàn dataset.

## Nội dung preregister

- B1: ảnh gốc + runtime letterbox làm baseline; so resize méo và offline letterbox ở cùng target.
- B2: 512/640/768 là các điểm thí nghiệm, chưa chọn size cuối.
- B3: chỉ accepted IDs; nếu có subset reviewer duyệt, dùng cùng master group split/validation và ghi membership là biến độc lập. Quyết định giữ 773 ảnh S3 vẫn giữ nguyên.
- B4: chưa áp dụng vì rotated_derivatives=0; không có kết quả giả.
- B5: single/multi-scale cùng điều kiện và ngân sách; lịch multi-scale còn chờ.
- Khóa model/weights/optimizer/budget/augmentation/hardware/loader; kiểm RGB, float/255, stride và bbox affine trước benchmark.
- Metric validation mAP50-95, recall biển nhỏ và folder/prefix/layout đã xem ảnh/tối-sáng; p50/p95 load, throughput, RAM/VRAM/storage. CI theo group và delta ghép cặp, không bootstrap ảnh độc lập.

## Trạng thái gate

**G19: PENDING_OWNER_DECISION. G20: PENDING_OWNER_DECISION. Không được bắt đầu chia tập.**
Kiểm cấu trúc draft PASS không đồng nghĩa protocol đã được duyệt. Test/split manifest chưa tạo; test_sealed=false. Chính sách tương lai yêu cầu khóa validation và niêm phong test ngay sau split, trước benchmark.
Ma trận dùng cụm “test sealed”; theo thứ tự S8 trước split, ở đây chỉ preregister nghĩa vụ đó. Việc niêm phong thực tế là gate sau split, chưa được tuyên bố PASS.

## Đã có phê duyệt trong bằng chứng

Giữ 773 ảnh review; miễn reviewer thứ hai cho 140 hàng; duyệt bbox 39 overlay S6. Phạm vi này không phê duyệt chia tập hoặc train. Accepted nhãn detection không đồng nghĩa mọi plate/layout đều đã xác minh; layout chỉ dùng mẫu audit có quan sát ảnh/crop, phần còn lại unknown.

## Quyết định còn chờ

Mọi giá trị trong phần proposal (80/10/10, CI 95%, 2000 bootstrap, lịch seed) chỉ là đề xuất để review. Owner/timestamp phê duyệt còn null. Các ngưỡng quality/latency/VRAM chưa được điền.

{chr(10).join(rows)}

## Điều kiện bàn giao bước chia tập

Chốt D02–D11 và ghi protocol version mới trước kết quả; G19 phải PASS. Chủ sở hữu duyệt bằng văn bản D01, gắn dataset/protocol/group-policy hash và thời điểm thực; khi đó G20 mới PASS. Quyền chỉ chuyển sang tác vụ chia theo group, không cấp quyền pilot/train. Sau split phải kiểm group disjointness, khóa validation và ghi bằng chứng test sealed trước benchmark.

Đối chiếu `benchmark/protocol.json`, `approval_record.json`, `pending_decisions.json`, `evidence_s1_s7.json`, `checks.json` và `provenance.json`. Rollback bằng chọn version trước; không sửa S1–S7 hoặc ghi đè version này.
"""
    (stage / "reviewer_summary.md").write_text(summary, encoding="utf-8")
    write_json(stage / "provenance.json", {
        "schema_version": "vnlp-s8-provenance/1", "snapshot_id": SNAPSHOT, "step": "S8-preregister-benchmark",
        "created_at_utc": now, "output_version": output.name, "protocol_sha256": protocol_hash,
        "config_hash": sha_file(DESIGN), "code_hash": sha_file(Path(__file__)),
        "input_manifest_sha256": binding["dataset_sha256"], "output_manifest": "benchmark/accepted_ids.csv",
        "output_manifest_sha256": binding["accepted_ids_sha256"], "python": platform.python_version(),
        "inputs": evidence["verified_inputs"], "evidence_sha256": sha_file(stage / "evidence_s1_s7.json"),
        "skills": ["ecc:mle-workflow (data/experiment contract)", "ecc:benchmark-methodology (consistent evidence only; no brand rubric)",
                   "ponytail full", "ecc:python-patterns", "ponytail-review"],
        "scope": "S8 draft artifact publication only; no execution authorization",
        "approval_required_by": "User S8 instruction and preprocessing_acceptance_matrix.csv G20; G19 requires resolved mandatory protocol decisions"})
    (stage / "run.jsonl").write_bytes(canonical_bytes({"timestamp_utc": now, "step": "S8", "image_id": None,
        "reason_code": "DRAFT_PUBLISHED_PENDING_OWNER_DECISION", "severity": "info",
        "input_hash": binding["dataset_sha256"], "output_hash": protocol_hash}) + b"\n")
    check_result = {"schema_version": "vnlp-s8-checks/1", "snapshot_id": SNAPSHOT, "step": "S8",
                    "status": "PENDING_OWNER_DECISION", "mechanical_checks_status": "PASS", "integrity_errors": 0,
                    "gates": {"G19": "PENDING_OWNER_DECISION", "G20": "PENDING_OWNER_DECISION"},
                    "blocking_decisions": [d["id"] for d in protocol["pending_decisions"]],
                    "protocol_schema_checked": True, "s7_artifacts_rehashed": len(load(S7 / "checks.json")["output_sha256"]),
                    "upstream_gates": evidence["upstream_gates"], "no_new_split": True, "test_sealed": False,
                    "source_images_rehashed_in_s8": 0, "derived_images_decoded_in_s8": 0,
                    "scope_checks": evidence["split_directory_checks"] + [no_split_directories(stage)],
                    "output_sha256": {p.relative_to(stage).as_posix(): sha_file(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
    # The scan ran on staging; record its final public location without claiming a split.
    check_result["scope_checks"][-1]["root"] = output.as_posix()
    write_json(stage / "checks.json", check_result)
    stage.rename(output)  # Windows rename refuses an existing destination.
    return {"output": output.as_posix(), "protocol_sha256": protocol_hash,
            "gates": check_result["gates"], "accepted_count": len(exports)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.output), ensure_ascii=False, indent=2))
