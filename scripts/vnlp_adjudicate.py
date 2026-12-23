"""S3 only: freeze a review queue and evidence package; never sign human decisions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from scripts import vnlp_build_manifest as s2
from scripts import vnlp_snapshot as s1


SCHEMA = "vnlp-adjudication/2"
QUEUE_FIELDS = ("image_id", "relative_path", "source_sha256", "priority", "reason_codes",
                "evidence_refs", "exact_group", "exact_peer_paths", "exact_conflict_kind",
                "near_groups", "raw_plate", "raw_bbox_xyxy", "review_status",
                "needs_second_reviewer", "image", "overlay", "crop")
PROPOSAL_FIELDS = ("image_id", "relative_path", "proposal_status", "proposed_action",
                   "basis", "image", "overlay", "crop")
DECISION_FIELDS = ("decision_id", "image_id", "relative_path", "source_sha256", "raw_plate",
                   "raw_bbox_xyxy", "proposed_plate", "proposed_bbox_xyxy", "status",
                   "reason", "evidence_image", "evidence_crop", "evidence_overlay",
                   "reviewer", "reviewed_at_utc", "second_reviewer", "second_reviewed_at_utc")
QUARANTINE_FIELDS = ("image_id", "relative_path", "source_sha256", "exact_group", "status",
                     "reason_codes", "decision_ids", "review_queue")
EDGE_FIELDS = ("group_id", "image_id_a", "image_id_b", "path_a", "path_b", "hamming_distance",
               "status", "evidence_ref")
EVIDENCE_FIELDS = ("relative_path", "sha256")
STATUSES = {"approved", "corrected_in_derived", "uncertain", "rejected_for_detection"}
PRIORITY = {"exact_duplicate_conflict": 1, "filename_plate_mismatch_visual": 1,
            "manual_orientation_flag": 1, "huge_bbox_area_ratio": 1,
            "unusual_plate_pattern": 2, "unknown_province_prefix": 2,
            "suspected_too_dark_outlier": 3, "suspected_too_bright_outlier": 3,
            "suspected_low_contrast_outlier": 3, "suspected_blur_outlier": 3,
            "rare_resolution": 3, "audit_blur_slice": 3, "near_duplicate_candidate": 4}


def require(ok: bool, code: str, detail: str) -> None:
    if not ok:
        raise ValueError(f"{code}: {detail}")


def exact_conflicts(rows: list[dict]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["exact_duplicate_group"]:
            groups[row["exact_duplicate_group"]].append(row)
    kinds = {}
    for group, members in groups.items():
        plates = {m["raw_plate"] for m in members}
        boxes = {tuple(m[k] for k in ("x1", "y1", "x2", "y2")) for m in members}
        kinds[group] = "plate_and_bbox" if len(plates) > 1 and len(boxes) > 1 else (
            "plate_only" if len(plates) > 1 else "bbox_only" if len(boxes) > 1 else "none")
    return groups, kinds


def valid_decisions(rows: list[dict], decisions: list[dict]) -> dict[str, list[dict]]:
    by_id = {r["image_id"]: r for r in rows}
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for d in decisions:
        iid = d["image_id"]
        require(iid in by_id and d["decision_id"] and d["decision_id"] not in seen,
                "DECISION_ID", iid)
        seen.add(d["decision_id"])
        source = by_id[iid]
        require(d["relative_path"] == source["relative_path"] and
                d["source_sha256"] == source["source_sha256"] and
                d["raw_plate"] == source["raw_plate"] and
                d["raw_bbox_xyxy"] == ",".join(source[k] for k in ("x1", "y1", "x2", "y2")),
                "DECISION_SOURCE", iid)
        require(d["status"] in STATUSES, "DECISION_STATUS", iid)
        grouped[iid].append(d)
    return grouped


def decision_state(source: dict, decisions: list[dict]) -> tuple[str, str]:
    if not decisions:
        return "pending_review", "no_signed_decision"
    for d in decisions:
        if not d.get("_evidence_ok") or not all(d[k] for k in ("reviewer", "reviewed_at_utc",
                                  "evidence_image", "evidence_crop", "evidence_overlay")):
            return "quarantined", "incomplete_decision"
        try:
            parsed = datetime.fromisoformat(d["reviewed_at_utc"].replace("Z", "+00:00"))
        except ValueError:
            return "quarantined", "invalid_decision_time"
        if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
            return "quarantined", "invalid_decision_time"
        if d["status"] == "corrected_in_derived" and not (d["proposed_plate"] or d["proposed_bbox_xyxy"]):
            return "quarantined", "missing_proposal"
    if len({d["status"] for d in decisions}) > 1 or len({(d["proposed_plate"], d["proposed_bbox_xyxy"]) for d in decisions}) > 1:
        return "quarantined", "reviewer_disagreement"
    status = decisions[0]["status"]
    return ("quarantined", "uncertain_label") if status == "uncertain" else (status, "signed_decision")


def evidence_exists(base: Path, decision: dict, expected_hashes: dict[str, str] | None = None) -> bool:
    for key in ("evidence_image", "evidence_crop", "evidence_overlay"):
        raw = decision.get(key, "")
        if not raw:
            return False
        try:
            rel = s1.relative_path(raw)
        except s1.SnapshotError:
            return False
        path = (base / Path(*rel.split("/"))).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            return False
        if expected_hashes is not None and (rel not in expected_hashes or
                                            s2.sha_file(path) != expected_hashes[rel]):
            return False
    return True


def overlay(source_root: Path, row: dict, target: Path) -> tuple[str, str, str]:
    path = source_root.joinpath(*row["relative_path"].split("/"))
    require(path.resolve().is_relative_to(source_root.resolve()), "SOURCE_PATH", row["image_id"])
    stat = path.stat()
    require(stat.st_size == int(row["source_size_bytes"]) and
            stat.st_mtime_ns == int(row["source_mtime_ns"]), "SOURCE_DRIFT", row["image_id"])
    require(s2.sha_file(path) == row["source_sha256"], "SOURCE_DRIFT", row["image_id"])
    try:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
    except OSError as exc:
        raise ValueError(f"SOURCE_DECODE: {row['image_id']}") from exc
    require(image.size == (int(row["width"]), int(row["height"])),
            "ORIENTATION_FRAME", row["image_id"])
    x1, y1, x2, y2 = (int(row[k]) for k in ("x1", "y1", "x2", "y2"))
    crop = image.crop((x1, y1, x2, y2))
    crop.thumbnail((640, 320))
    plain = image.copy()
    plain.thumbnail((960, 720))
    draw = ImageDraw.Draw(image)
    draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, image.width // 320))
    image.thumbnail((960, 720))
    image_name = f"review/{row['image_id']}_image.jpg"
    overlay_name = f"review/{row['image_id']}_overlay.jpg"
    crop_name = f"review/{row['image_id']}_crop.jpg"
    plain.save(target / image_name, quality=85)
    image.save(target / overlay_name, quality=85)
    crop.save(target / crop_name, quality=90)
    return image_name, overlay_name, crop_name


def run(s1_dir: Path, s2_dir: Path, audit: Path, source_root: Path, output: Path,
        decisions_path: Path | None = None, evidence_package: Path | None = None) -> dict:
    for p in (s1_dir, s2_dir, audit, source_root, output):
        require(p.is_absolute() and ".." not in p.parts, "PATH_INVALID", str(p))
        s1.assert_no_reparse_components(p)
    out = output.resolve(strict=False)
    require(not output.exists() and output.parent.is_dir(), "OUTPUT_EXISTS_OR_PARENT", str(output))
    for root in (source_root, s1_dir, s2_dir, audit):
        resolved = root.resolve()
        require(not out.is_relative_to(resolved) and not resolved.is_relative_to(out),
                "OUTPUT_OVERLAP", str(output))
    snap, _, _ = s2.validate_s1(s1_dir, 37297)
    check = json.loads((s2_dir / "checks.json").read_text(encoding="utf-8"))
    require(check.get("status") == "PASS" and check.get("step") == "S2" and
            check.get("gates") == {"G04": "PASS", "G05": "PASS"} and
            check.get("snapshot_id") == snap["snapshot_id"] and
            check.get("input_manifest_sha256") == snap["source_files_csv_sha256"] and
            s2.sha_file(s2_dir / "images_manifest.csv") == check.get("images_manifest_sha256"),
            "S2_INVALID", str(s2_dir))
    for name, expected in check["input_audit_sha256"].items():
        require(s2.sha_file(audit / name) == expected, "AUDIT_DRIFT", name)
    rows = s2.read_csv(s2_dir / "images_manifest.csv", set(s2.MANIFEST_FIELDS))
    require(len(rows) == len({r["image_id"] for r in rows}) == 37297 and
            {r["snapshot_id"] for r in rows} == {snap["snapshot_id"]}, "S2_ROWS", str(s2_dir))
    by_path = {r["relative_path"]: r for r in rows}
    require(len(by_path) == len(rows), "S2_PATHS", str(s2_dir))
    blur_paths = {r["relative_path"] for r in s2.read_csv(
        audit / "manual_review_queue.csv", {"relative_path", "blur_stratum", "review_id"})
        if r["blur_stratum"] == "suspected_blur"}
    require(len(blur_paths) == 99 and blur_paths <= by_path.keys(), "BLUR_SLICE", str(len(blur_paths)))
    for path in blur_paths:
        row = by_path[path]
        row["review_reasons"] = "|".join(sorted(set(filter(None, row["review_reasons"].split("|"))) |
                                           {"audit_blur_slice"}))
        row["evidence_refs"] += f"|manual_review_queue.csv:relative_path={path}"
        row["status"] = "pending_review"
    exact_rows = s2.read_csv(audit / "exact_duplicate_groups.csv", {"group_id", "member_path", "sha256"})
    issue_rows = s2.read_csv(audit / "annotation_issues.csv", {"relative_path", "issue_type"})
    abnormal = {r["relative_path"] for r in issue_rows
                if r["issue_type"] == "unusual_plate_pattern"}
    mismatch = {r["relative_path"] for r in issue_rows
                if r["issue_type"] == "filename_plate_mismatch_visual"}
    exact, kinds = exact_conflicts(rows)
    require(len(exact) == 31 and len(exact_rows) == 62 and
            all(len(m) == 2 and kinds[g] != "none" for g, m in exact.items()) and
            {r["member_path"] for r in exact_rows} == {m["relative_path"] for members in exact.values() for m in members} and
            len(abnormal) == 41 and len(mismatch) == 5, "AUDIT_COVERAGE", "exact/abnormal/mismatch")
    flagged = [r for r in rows if r["status"] == "pending_review"]
    require(len(flagged) >= 912 and all(r["review_reasons"] for r in flagged), "S2_FLAGS", str(len(flagged)))
    decisions = s2.read_csv(decisions_path, set(DECISION_FIELDS)) if decisions_path else []
    require(not decisions_path or evidence_package is not None, "EVIDENCE_PACKAGE_REQUIRED", "--evidence-package")
    if evidence_package:
        require(evidence_package.is_absolute() and ".." not in evidence_package.parts,
                "PATH_INVALID", str(evidence_package))
        s1.assert_no_reparse_components(evidence_package)
    evidence_hashes = {}
    if evidence_package and (evidence_package / "evidence_manifest.csv").is_file():
        evidence_hashes = {r["relative_path"]: r["sha256"] for r in s2.read_csv(
            evidence_package / "evidence_manifest.csv", set(EVIDENCE_FIELDS))}
    for d in decisions:
        d["_evidence_ok"] = bool(evidence_hashes) and evidence_exists(evidence_package, d, evidence_hashes)
    decisions_by_id = valid_decisions(rows, decisions)
    queue = []
    quarantine = []
    state_counts = Counter()
    for row in rows:
        ds = decisions_by_id.get(row["image_id"], [])
        status, reason = decision_state(row, ds)
        state_counts[status] += 1
        if status in {"pending_review", "quarantined"}:
            quarantine.append({"image_id": row["image_id"], "relative_path": row["relative_path"],
                               "source_sha256": row["source_sha256"], "exact_group": row["exact_duplicate_group"],
                               "status": status, "reason_codes": "|".join(filter(None, (row["review_reasons"], reason))),
                               "decision_ids": "|".join(d["decision_id"] for d in ds),
                               "review_queue": "yes" if row["status"] == "pending_review" else "no"})
        if row["status"] != "pending_review":
            continue
        reasons = row["review_reasons"].split("|")
        peers = exact.get(row["exact_duplicate_group"], [])
        queue.append({"image_id": row["image_id"], "relative_path": row["relative_path"],
                      "source_sha256": row["source_sha256"],
                      "priority": min(PRIORITY.get(r, 3) for r in reasons),
                      "reason_codes": row["review_reasons"], "evidence_refs": row["evidence_refs"],
                      "exact_group": row["exact_duplicate_group"],
                      "exact_peer_paths": "|".join(m["relative_path"] for m in peers if m is not row),
                      "exact_conflict_kind": kinds.get(row["exact_duplicate_group"], ""),
                      "near_groups": row["near_duplicate_groups"], "raw_plate": row["raw_plate"],
                      "raw_bbox_xyxy": ",".join(row[k] for k in ("x1", "y1", "x2", "y2")),
                      "review_status": status,
                      "needs_second_reviewer": "no",
                      "image": "", "overlay": "", "crop": ""})
    queue.sort(key=lambda r: (r["priority"], r["relative_path"]))
    require(len(queue) == len(flagged) and not any(
        r["review_status"] == "approved" and r["image_id"] not in decisions_by_id for r in queue),
            "QUEUE_CONTRACT", str(len(queue)))
    # Only audited near-group edges are candidates. pHash alone never confirms/removes a pair.
    near_members: dict[str, set[str]] = defaultdict(set)
    for r in queue:
        for group in filter(None, r["near_groups"].split("|")):
            near_members[group].add(r["relative_path"])
    path_groups: dict[str, set[str]] = defaultdict(set)
    for group, members in near_members.items():
        for path in members:
            path_groups[path].add(group)
    edges = []
    for pair in s2.read_csv(audit / "phash_candidate_pairs.csv", {"path_a", "path_b", "hamming_distance", "same_plate"}):
        common = path_groups.get(pair["path_a"], set()) & path_groups.get(pair["path_b"], set())
        if pair["same_plate"] == "True":
            for group in sorted(common):
                edges.append({"group_id": group, "image_id_a": by_path[pair["path_a"]]["image_id"],
                              "image_id_b": by_path[pair["path_b"]]["image_id"],
                              "path_a": pair["path_a"], "path_b": pair["path_b"],
                              "hamming_distance": pair["hamming_distance"], "status": "candidate",
                              "evidence_ref": f"phash_candidate_pairs.csv:{pair['path_a']}|{pair['path_b']}"})
    with tempfile.TemporaryDirectory(prefix=".vnlp-s3-", dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / "review").mkdir()
        # Opening the queue images is the sole source-image read in S3.
        for q in queue:
            q["image"], q["overlay"], q["crop"] = overlay(source_root, by_path[q["relative_path"]], stage)
        evidence = [{"relative_path": name, "sha256": s2.sha_file(stage / name)} for q in queue
                    for name in (q["image"], q["overlay"], q["crop"])]
        proposals = []
        for q in queue:
            reasons = set(q["reason_codes"].split("|"))
            action = ("compare both annotations and seek second reviewer" if "exact_duplicate_conflict" in reasons else
                      "inspect plate characters against crop; seek second reviewer" if reasons &
                      {"unusual_plate_pattern", "unknown_province_prefix", "filename_plate_mismatch_visual"} else
                      "check bbox and source orientation against overlay" if reasons &
                      {"huge_bbox_area_ratio", "manual_orientation_flag"} else
                      "compare near variants; retain until edge review" if "near_duplicate_candidate" in reasons else
                      "assess image and crop quality; metric is only a flag")
            proposals.append({"image_id": q["image_id"], "relative_path": q["relative_path"],
                              "proposal_status": "unverified_candidate", "proposed_action": action,
                              "basis": q["reason_codes"] + "|" + q["evidence_refs"],
                              "image": q["image"], "overlay": q["overlay"], "crop": q["crop"]})
        files = {"review_queue.csv": s2.csv_bytes(queue, QUEUE_FIELDS),
                 "review_decisions.csv": s2.csv_bytes([{k: d[k] for k in DECISION_FIELDS} for d in decisions], DECISION_FIELDS),
                 "quarantine_manifest.csv": s2.csv_bytes(quarantine, QUARANTINE_FIELDS),
                 "near_edge_review.csv": s2.csv_bytes(edges, EDGE_FIELDS),
                 "review_proposals.csv": s2.csv_bytes(proposals, PROPOSAL_FIELDS),
                 "evidence_manifest.csv": s2.csv_bytes(evidence, EVIDENCE_FIELDS)}
        for name, data in files.items():
            (stage / name).write_bytes(data)
        quarantined_ids = {x["image_id"] for x in quarantine}
        group_status = {g: all(m["image_id"] in quarantined_ids or
                                   decisions_by_id.get(m["image_id"]) for m in members)
                        for g, members in exact.items()}
        require(all(group_status.values()), "G06", "coverage")
        covered = {q["relative_path"] for q in queue}
        orientation = {r["relative_path"] for r in rows if "manual_orientation_flag" in r["review_reasons"]}
        big_bbox = {r["relative_path"] for r in rows if "huge_bbox_area_ratio" in r["review_reasons"]}
        failures = {r["relative_path"] for r in rows if "bbox_failure" in r["review_reasons"] or "decode_failure" in r["review_reasons"]}
        gates = {"G06": "PASS" if all(group_status.values()) else "FAIL",
                 "G07": "PASS" if abnormal <= covered else "FAIL",
                 "G08": "PASS" if mismatch | orientation | big_bbox | failures <= covered and
                 all(q["image"] and q["overlay"] and q["crop"] for q in queue if q["relative_path"] in mismatch | orientation | big_bbox | failures)
                 else "FAIL"}
        require(all(v == "PASS" for v in gates.values()), "GATE", str(gates))
        checks = {"step": "S3", "schema_version": SCHEMA, "status": "PASS", "snapshot_id": snap["snapshot_id"],
                  "gates": gates, "input_s1_source_manifest_sha256": snap["source_files_csv_sha256"],
                  "input_s2_manifest_sha256": check["images_manifest_sha256"],
                  "input_audit_sha256": check["input_audit_sha256"],
                  "additional_audit_sha256": {name: s2.sha_file(audit / name) for name in
                                              ("manual_review_queue.csv", "phash_candidate_pairs.csv")},
                  "source_images_opened_and_rehashed": len(queue), "queue_images": len(queue),
                  "quarantine_images": len(quarantine), "decision_rows": len(decisions),
                  "state_counts": dict(state_counts), "exact_groups": len(exact),
                  "exact_member_paths": sum(map(len, exact.values())), "abnormal_plate_paths": len(abnormal),
                  "unknown_prefix_paths": sum("unknown_province_prefix" in r["review_reasons"] for r in rows),
                  "mismatch_paths": len(mismatch), "orientation_paths": len(orientation),
                  "large_bbox_paths": len(big_bbox), "new_failure_paths": len(failures),
                  "blur_slice_paths": len(blur_paths),
                  "near_candidate_groups": len(near_members), "near_candidate_edges": len(edges),
                  "second_reviewer_queue_images": sum(q["needs_second_reviewer"] == "yes" for q in queue),
                  "output_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
                  "code_sha256": s2.sha_file(Path(__file__)),
                  "created_at_utc": datetime.now(timezone.utc).isoformat()}
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        (stage / "README.md").write_text(
            "# S3 review package\n\nQueue rows link to an image, bbox overlay and crop in `review/`. "
            "Open `review_queue.csv`, sorted by priority. Compare both members of each exact group; "
            "do not pick a winner by filename. `near_edge_review.csv` contains candidates only. "
            "`review_decisions.csv` is intentionally empty until signed human review. "
            "One reviewer may decide without a written reason; evidence image paths are recorded automatically. "
            "Place completed decisions in a separate CSV and rerun with `--decisions` plus "
            "`--evidence-package` pointing here; publish to a new output version. "
            "The prior manual audit is evidence, not a signed S3 decision.\n",
            encoding="utf-8")
        require(not output.exists(), "OUTPUT_EXISTS", str(output))
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s1", "s2", "audit", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--evidence-package", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.s1, args.s2, args.audit, args.source, args.output,
                         args.decisions, args.evidence_package),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
