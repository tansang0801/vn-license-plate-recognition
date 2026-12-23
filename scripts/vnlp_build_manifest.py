"""S2 only: build a frozen, evidence-linked VNLP image manifest from S1 and audit CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scripts import vnlp_snapshot as s1


SCHEMA = "vnlp-images-manifest/1"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
MANIFEST_FIELDS = (
    "image_id", "content_id", "snapshot_id", "relative_path", "source_size_bytes",
    "source_mtime_ns", "source_sha256", "raw_token_1", "raw_token_2", "raw_token_3",
    "raw_plate", "x1", "y1", "x2", "y2", "width", "height", "status",
    "review_reasons", "audit_annotation_issues", "audit_quality_flags",
    "exact_duplicate_group", "near_duplicate_groups", "manual_review_id", "evidence_refs",
)


class ManifestError(RuntimeError):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


def require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise ManifestError(code, detail)


def sha_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(path: Path, required: set[str], *, allow_bom_empty: bool = False) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        require(len(fields) == len(set(fields)) and required <= set(fields), "CSV_SCHEMA", path.name)
        rows = []
        for line, row in enumerate(reader, 2):
            if allow_bom_empty and all(not (value or "").strip("\ufeff \t\r\n") for value in row.values()):
                rows.append({"__empty_bom_line__": str(line)})
                continue
            require(None not in row and all(value is not None for value in row.values()),
                    "CSV_ROW", f"{path.name}:{line}")
            rows.append(row)
    return rows


def path_key(raw: str, seen: set[str], origin: str) -> str:
    try:
        path = s1.relative_path(raw)
    except s1.SnapshotError as exc:
        raise ManifestError("PATH_INVALID", f"{origin}: {raw!r}") from exc
    key = path.casefold()
    require(key not in seen, "PATH_COLLISION", f"{origin}: {path}")
    seen.add(key)
    return path


def image_id(path: str, sha: str) -> str:
    require(bool(HEX64.fullmatch(sha)), "SHA_INVALID", path)
    normalized = s1.relative_path(path)
    return hashlib.sha256(("VNLP\0" + normalized + "\0" + sha).encode("utf-8")).hexdigest()


def parse_name(path: str) -> tuple[str, str, str, str, int, int, int, int]:
    name = path.rsplit("/", 1)[-1]
    require(name.lower().endswith(".jpg"), "FILENAME", path)
    tokens = name[:-4].split("_")
    require(len(tokens) == 8 and all(tokens), "FILENAME_TOKENS", path)
    require(all(re.fullmatch(r"[0-9]+", value) for value in tokens[4:]), "FILENAME_BBOX", path)
    return (*tokens[:4], *(int(value) for value in tokens[4:]))


def boolean(value: str, origin: str) -> bool:
    require(value in ("True", "False"), "CSV_BOOL", f"{origin}: {value!r}")
    return value == "True"


def indexed(rows: list[dict[str, str]], source: dict[str, dict], name: str,
            *, sha_field: str | None = None, allow_repeat: bool = False) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        raw = row.get("relative_path", row.get("member_path", ""))
        path = s1.relative_path(raw)
        require(path in source and source[path]["role"] == "image", "AUDIT_JOIN", f"{name}: {path}")
        if sha_field:
            require(row[sha_field] == source[path]["sha256"], "AUDIT_SHA", f"{name}: {path}")
        if not allow_repeat:
            path_key(raw, seen, name)
        result[path].append(row)
    return result


def validate_s1(folder: Path, expected_images: int) -> tuple[dict, dict[str, dict], dict]:
    checks = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
    snap = json.loads((folder / "source_snapshot.json").read_text(encoding="utf-8"))
    require(checks.get("status") == "PASS" and checks.get("step") == "S1" and
            checks.get("gates") == {"G01": "PASS", "G02": "PASS", "G03": "PASS"},
            "S1_STATUS", str(folder))
    manifest = snap.get("canonical_manifest", {})
    digest = s1.digest(manifest)
    require(manifest.get("schema_version") == s1.SCHEMA_VERSION and
            manifest.get("serialization_version") == s1.SERIALIZATION_VERSION and
            all(value == digest for value in (snap.get("snapshot_id"),
                snap.get("canonical_manifest_sha256"), checks.get("snapshot_id"),
                checks.get("canonical_manifest_sha256"))), "S1_HASH", str(folder))
    csv_path = folder / "source_files.csv"
    require(sha_file(csv_path) == snap.get("source_files_csv_sha256"), "S1_CSV_HASH", str(csv_path))
    records = manifest.get("records")
    require(isinstance(records, list) and len(records) == checks.get("file_count"), "S1_COUNT", str(folder))
    source: dict[str, dict] = {}
    seen: set[str] = set()
    for record in records:
        path = path_key(record["relative_path"], seen, "S1")
        require(path == record["relative_path"] and bool(HEX64.fullmatch(record["sha256"])) and
                record["role"] in ("image", "non_image") and
                isinstance(record["size_bytes"], int) and record["size_bytes"] >= 0 and
                isinstance(record["mtime_ns"], int) and record["mtime_ns"] >= 0,
                "S1_RECORD", path)
        source[path] = record
    require([r["relative_path"] for r in records] == sorted(source, key=lambda p: p.encode("utf-8")),
            "S1_ORDER", str(folder))
    csv_rows = read_csv(csv_path, set(s1.FIELDS))
    require(len(csv_rows) == len(records), "S1_CSV_COUNT", str(csv_path))
    for csv_row, record in zip(csv_rows, records):
        require(csv_row == {key: str(record[key]) for key in s1.FIELDS}, "S1_CSV_ROW", record["relative_path"])
    image_count = sum(r["role"] == "image" for r in records)
    require(image_count == expected_images == checks.get("image_count") and
            len(records) - image_count == 4, "S1_ROLE_COUNT", str(folder))
    return snap, source, checks


def build_rows(snap: dict, source: dict[str, dict], audit: Path) -> tuple[list[dict], list[dict], dict]:
    quality_path = audit / "image_quality_metrics.csv"
    quality_rows = read_csv(quality_path, {"relative_path", "sha256", "size_bytes", "mtime_ns",
        "field_count", "is_image_extension", "parse_ok", "decode_ok", "xyxy_valid", "plate_pattern_ok",
        "plate_raw", "x1", "y1", "c3", "c4",
        "width", "height", "annotation_issues", "quality_flags", "exact_duplicate_group"})
    quality = indexed(quality_rows, source, quality_path.name, sha_field="sha256")
    require(len(quality) == sum(r["role"] == "image" for r in source.values()), "QUALITY_COUNT", quality_path.name)
    issue_path = audit / "annotation_issues.csv"
    issue_rows = read_csv(issue_path, {"relative_path", "issue_type", "status", "details", "plate_normalized", "coordinates"})
    issues = indexed(issue_rows, source, issue_path.name, allow_repeat=True)
    manual_path = audit / "manual_review_results.csv"
    manual_rows = read_csv(manual_path, {"review_id", "relative_path", "filename_plate_matches_if_readable",
        "tilted", "suitable_for_labeling_or_training", "review_status"})
    manual = indexed(manual_rows, source, manual_path.name)
    exact_path = audit / "exact_duplicate_groups.csv"
    exact_rows = read_csv(exact_path, {"group_id", "sha256", "member_path", "label_conflict_within_group"})
    exact = indexed(exact_rows, source, exact_path.name, sha_field="sha256")
    near_path = audit / "near_duplicate_groups.csv"
    near_rows = read_csv(near_path, {"group_id", "member_path", "member_sha256"})
    near = indexed(near_rows, source, near_path.name, sha_field="member_sha256")
    for path, entries in near.items():
        require(len(entries) == len({r["group_id"] for r in entries}), "AUDIT_DUPLICATE", f"near: {path}")
    metadata_path = audit / "audit_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    scan_count = metadata["counts"]["annotation_issue_rows"]
    scan_flags = Counter((path, flag) for path, rows in quality.items()
                         for flag in rows[0]["annotation_issues"].split("|") if flag)
    algorithmic = Counter((path, row["issue_type"]) for path, rows in issues.items()
                          for row in rows if row["status"] == "algorithmic_flag")
    additions = [(path, row) for path, rows in issues.items() for row in rows
                 if row["issue_type"] == "filename_plate_mismatch_visual" and row["status"] == "manually_confirmed"]
    manual_mismatch = {path for path, rows in manual.items()
                       if rows[0]["filename_plate_matches_if_readable"] == "khong"}
    require(scan_flags == algorithmic and sum(scan_flags.values()) == scan_count and
            len(issue_rows) == scan_count + len(additions) and len(additions) == 5 and
            {path for path, _ in additions} == manual_mismatch,
            "ISSUE_RECONCILIATION", f"scan={scan_count} csv={len(issue_rows)} additions={len(additions)}")
    augmentation_path = audit / "suspected_augmentation_or_synthetic.csv"
    augmentation = read_csv(augmentation_path, {"relative_path", "signals", "matched_keywords", "interpretation"}, allow_bom_empty=True)
    require(len(augmentation) == 1 and "__empty_bom_line__" in augmentation[0],
            "AUGMENTATION_RECONCILIATION", augmentation_path.name)
    ledger = [{"discrepancy_id": "annotation_scan_to_current", "kind": "count_reconciliation",
               "relative_path": "", "audit_record": f"audit_metadata.json:counts.annotation_issue_rows={scan_count}",
               "explanation": f"annotation_issues.csv={len(issue_rows)}: {len(additions)} manual mismatch additions",
               "resolution": "accounted_no_baseline_change"}]
    for path, _ in sorted(additions):
        ledger.append({"discrepancy_id": "manual_mismatch", "kind": "post_scan_addition", "relative_path": path,
                       "audit_record": f"annotation_issues.csv:filename_plate_mismatch_visual;manual_review_results.csv:{manual[path][0]['review_id']}",
                       "explanation": "manually_confirmed mismatch added after scan metadata count",
                       "resolution": "pending_review_no_label_change"})
    ledger.append({"discrepancy_id": "augmentation_bom", "kind": "formatting_empty_row", "relative_path": "",
                   "audit_record": f"suspected_augmentation_or_synthetic.csv:line={augmentation[0]['__empty_bom_line__']}",
                   "explanation": "BOM-only empty record; zero synthetic image matches",
                   "resolution": "ignored_empty_row_no_baseline_change"})
    rows = []
    ids: set[str] = set()
    for path in sorted(quality, key=lambda p: p.encode("utf-8")):
        source_row = source[path]
        q = quality[path][0]
        parsed = parse_name(path)
        require(q["size_bytes"] == str(source_row["size_bytes"]) and
                q["mtime_ns"] == str(source_row["mtime_ns"]) and
                q["field_count"] == "8" and
                all(boolean(q[field], f"{path}:{field}") for field in
                    ("is_image_extension", "parse_ok", "decode_ok", "xyxy_valid")) and
                q["plate_raw"] == parsed[3] and
                [q[field] for field in ("x1", "y1", "c3", "c4")] == [str(n) for n in parsed[4:]],
                "QUALITY_CONTRACT", path)
        width, height = int(q["width"]), int(q["height"])
        boolean(q["plate_pattern_ok"], f"{path}:plate_pattern_ok")
        require(width > 0 and height > 0 and 0 <= parsed[4] < parsed[6] <= width and
                0 <= parsed[5] < parsed[7] <= height, "BBOX_CONTRACT", path)
        iid = image_id(path, source_row["sha256"])
        require(iid not in ids, "IMAGE_ID_COLLISION", path)
        ids.add(iid)
        reasons = sorted({*(r["issue_type"] for r in issues.get(path, [])),
                          *(q["quality_flags"].split("|") if q["quality_flags"] else []),
                          *(["exact_duplicate_conflict"] if path in exact else []),
                          *(["near_duplicate_candidate"] if path in near else []),
                          *(["manual_orientation_flag"] if path in manual and manual[path][0]["tilted"] == "co_xoay_90_do" else [])})
        refs = [f"image_quality_metrics.csv:relative_path={path};sha256={source_row['sha256']}"]
        if path in issues: refs.append(f"annotation_issues.csv:relative_path={path}")
        if path in exact: refs.append(f"exact_duplicate_groups.csv:member_path={path};sha256={source_row['sha256']}")
        if path in near: refs.append(f"near_duplicate_groups.csv:member_path={path};member_sha256={source_row['sha256']}")
        if path in manual: refs.append(f"manual_review_results.csv:review_id={manual[path][0]['review_id']}")
        rows.append(dict(zip(MANIFEST_FIELDS, (iid, source_row["sha256"], snap["snapshot_id"], path,
            source_row["size_bytes"], source_row["mtime_ns"], source_row["sha256"], *parsed[:4],
            *parsed[4:], width, height, "pending_review" if reasons else "eligible_provisional",
            "|".join(reasons), q["annotation_issues"], q["quality_flags"], q["exact_duplicate_group"],
            "|".join(sorted(r["group_id"] for r in near.get(path, []))),
            manual[path][0]["review_id"] if path in manual else "", "|".join(refs)))))
    require(len(rows) == len(ids) == 37297 and all(r["status"] in ("eligible_provisional", "pending_review") for r in rows),
            "G04", f"rows={len(rows)} ids={len(ids)}")
    counts = {"image_rows": len(rows), "unique_image_ids": len(ids), "non_image_excluded": 4,
              "audit_quality_rows": len(quality_rows), "audit_issue_rows": len(issue_rows),
              "audit_scan_issue_rows": scan_count, "manual_mismatch_additions": len(additions),
              "augmentation_bom_empty_rows": 1,
              "status_counts": dict(Counter(r["status"] for r in rows))}
    return rows, ledger, counts


def csv_bytes(rows: list[dict], fields: tuple[str, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def run(s1_folder: Path, audit: Path, output: Path) -> dict:
    for folder in (s1_folder, audit, output):
        require(folder.is_absolute() and ".." not in folder.parts, "PATH_INVALID", str(folder))
        s1.assert_no_reparse_components(folder)
    source_root = Path(r"D:\TLCN\detection").resolve()
    resolved = output.resolve(strict=False)
    require(not resolved.is_relative_to(source_root) and not source_root.is_relative_to(resolved),
            "OUTPUT_OVERLAP", str(output))
    require(not resolved.is_relative_to(s1_folder.resolve()) and
            not resolved.is_relative_to(audit.resolve()), "OUTPUT_OVERLAP", str(output))
    require(not output.exists(), "OUTPUT_EXISTS", str(output))
    snap, source, _ = validate_s1(s1_folder, 37297)
    require(sha_file(audit / "inventory.csv") == snap.get("audit_csv_sha256"),
            "AUDIT_INVENTORY_HASH", str(audit / "inventory.csv"))
    rows, ledger, counts = build_rows(snap, source, audit)
    manifest_bytes = csv_bytes(rows, MANIFEST_FIELDS)
    ledger_fields = ("discrepancy_id", "kind", "relative_path", "audit_record", "explanation", "resolution")
    ledger_bytes = csv_bytes(ledger, ledger_fields)
    input_hashes = {name: sha_file(audit / name) for name in (
        "image_quality_metrics.csv", "annotation_issues.csv", "manual_review_results.csv",
        "exact_duplicate_groups.csv", "near_duplicate_groups.csv", "audit_metadata.json",
        "suspected_augmentation_or_synthetic.csv")}
    checks = {"step": "S2", "schema_version": SCHEMA, "status": "PASS", "snapshot_id": snap["snapshot_id"],
              "input_manifest_sha256": snap["source_files_csv_sha256"], "input_audit_sha256": input_hashes,
              "config_hash": s1.digest({"schema_version": SCHEMA, "review_flags": "audit/1"}),
              "code_hash": sha_file(Path(__file__)), "gates": {"G04": "PASS", "G05": "PASS"}, **counts,
              "images_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "discrepancy_ledger_sha256": hashlib.sha256(ledger_bytes).hexdigest()}
    require(output.parent.is_dir(), "OUTPUT_PARENT", str(output.parent))
    with tempfile.TemporaryDirectory(prefix=".vnlp-s2-", dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / "images_manifest.csv").write_bytes(manifest_bytes)
        (stage / "discrepancy_ledger.csv").write_bytes(ledger_bytes)
        (stage / "checks.json").write_bytes(s1.canonical_bytes(checks) + b"\n")
        events = [{"utc": datetime.now(timezone.utc).isoformat(), "step": "S2", "reason_code": gate,
                   "severity": "info", "snapshot_id": snap["snapshot_id"],
                   "input_manifest_sha256": snap["source_files_csv_sha256"],
                   "output_manifest_sha256": checks["images_manifest_sha256"]} for gate in ("G04_PASS", "G05_PASS")]
        (stage / "run.jsonl").write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8")
        require(not output.exists(), "OUTPUT_EXISTS", str(output))
        os.rename(stage, output)
    return {"output": str(output), **checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.s1, args.audit, args.output), ensure_ascii=False, sort_keys=True))
    except (ManifestError, s1.SnapshotError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"S2 failed: {exc}\n")


if __name__ == "__main__":
    main()
