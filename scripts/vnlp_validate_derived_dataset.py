"""S7 independent, read-only VNLP validator; publishes a reference candidate only on PASS.

No pipeline module is imported. Source bytes, lineage, graph, and exported labels
are independently checked. Failed reports are retained without candidate.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from PIL import Image, __version__ as PILLOW_VERSION

SNAPSHOT = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
BASE = Path(r"D:\TLCN\derived\vnlp-yolo")
SOURCE = Path(r"D:\TLCN\detection")
SCHEMA = "vnlp-validate-derived-dataset/1"
ACCEPT = "accepted_for_next_stage"
IDENTITY = "identity_source_pixel_frame"
GRAPH_POLICY = "vnlp-leakage-graph/1"
EDGE_POLICY = "minimal decimal-size rounding inward only when an exact frame edge would exceed [0,1]; source bbox unchanged"
HEX = re.compile(r"[0-9a-f]{64}\Z")


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha(path: Path) -> str:
    before = path.stat()
    with path.open("rb") as stream:
        result = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("FILE_CHANGED_DURING_READ")
    return result


def no_links(path: Path) -> None:
    for component in (path, *path.parents):
        info = component.lstat()
        if component.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("PATH_LINK")
    if path.is_file() and path.stat().st_nlink > 1:
        raise ValueError("PATH_HARDLINK")


def safe_path(root: Path, relative: str) -> Path:
    parts = relative.split("/")
    if (not relative or "\\" in relative or ":" in relative or
            any(p in ("", ".", "..") or p.endswith((".", " ")) for p in parts) or
            unicodedata.normalize("NFC", relative) != relative):
        raise ValueError("PATH_ESCAPE")
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("PATH_ESCAPE")
    no_links(path)
    return path


def read_json(path: Path) -> dict:
    no_links(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    no_links(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV_SCHEMA")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV_MALFORMED")
    return rows


def write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical(value) + b"\n")


@dataclass
class Report:
    errors: list[dict] = field(default_factory=list)
    checksums: list[dict] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    max_error: Decimal = Decimal(0)
    overlay: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "FAIL" if self.errors else "PASS"

    def check(self, valid: bool, code: str, context: str = "", gate: str = "G17") -> bool:
        if not valid:
            self.errors.append(dict(reason_code=code, context=context, gate=gate, severity="hard_error"))
        return valid

    def verify(self, path: Path, expected: str | None, role: str, *, gate: str = "G17") -> str:
        try:
            no_links(path)
            digest = sha(path)
            self.check(expected is None or digest == expected, "LINEAGE_HASH_MISMATCH", role, gate)
            self.checksums.append(dict(role=role, path=path.as_posix(), sha256=digest,
                                       expected_sha256=expected or "", size_bytes=path.stat().st_size))
            return digest
        except (OSError, ValueError) as exc:
            self.check(False, "LINEAGE_FILE_UNREADABLE", f"{role}: {type(exc).__name__}", gate)
            return ""


def check_snapshot(value: dict, snapshot: str, report: Report, context: str) -> None:
    report.check(value.get("snapshot_id") == snapshot, "SNAPSHOT_MISMATCH", context)


def check_policy(value: dict, report: Report) -> None:
    report.check(value.get("graph_policy_version") == GRAPH_POLICY, "GRAPH_POLICY_MISMATCH")


def index_rows(rows: list[dict], key: str, report: Report, context: str) -> dict[str, dict]:
    indexed = {row[key]: row for row in rows}
    report.check(len(indexed) == len(rows), "DUPLICATE_KEY", context)
    return indexed


def inspect_label(text: str, box: tuple[int, ...], width: int, height: int) -> tuple[Decimal, int]:
    """Parse and invert Decimal coordinates; check quantization via error intervals.

    This does not reproduce or call the exporter's float/format/size-decrement loop.
    A size outside nearest-rounding bounds is legal only by one minimal quantum at
    an actual frame edge, and only if the previous quantum was out of bounds.
    """
    if len(text.splitlines()) != 1:
        raise ValueError("LABEL_LINES")
    tokens = text.split()
    if len(tokens) != 5:
        raise ValueError("LABEL_FIELDS")
    if tokens[0] != "0":
        raise ValueError("LABEL_CLASS")
    try:
        values = tuple(Decimal(t) for t in tokens[1:])
    except InvalidOperation as exc:
        raise ValueError("LABEL_NUMBER") from exc
    if not all(v.is_finite() for v in values):
        raise ValueError("LABEL_NONFINITE")
    cx, cy, bw, bh = values
    if not (all(0 <= v <= 1 for v in values) and bw > 0 and bh > 0):
        raise ValueError("LABEL_RANGE")
    corners = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    if not all(0 <= v <= 1 for v in corners):
        raise ValueError("LABEL_RANGE")
    if not (len(box) == 4 and width > 0 and height > 0 and
            0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError("APPROVED_BBOX_INVALID")
    inverse = tuple(v * size for v, size in zip(corners, (width, height, width, height)))
    error = max(abs(v - b) for v, b in zip(inverse, box))
    if error > Decimal("0.5"):
        raise ValueError("BBOX_ROUND_TRIP")
    quantum = Decimal("0.0000000001")
    adjusted = 0
    with localcontext() as context:
        context.prec = 50
        for axis, size in enumerate((width, height)):
            lo, hi = box[axis], box[axis + 2]
            center, span = values[axis], values[axis + 2]
            exact_center = Decimal(lo + hi) / (2 * size)
            exact_span = Decimal(hi - lo) / size
            if abs(center - exact_center) > quantum / 2:
                raise ValueError("EDGE_SERIALIZATION_MISMATCH")
            if abs(span - exact_span) > quantum / 2:
                previous = span + quantum
                if not ((lo == 0 or hi == size) and abs(previous - exact_span) <= quantum / 2 and
                        (center - previous / 2 < 0 or center + previous / 2 > 1)):
                    raise ValueError("EDGE_SERIALIZATION_MISMATCH")
                adjusted += 1
    if any(not re.fullmatch(r"[01]\.\d{10}", t) for t in tokens[1:]):
        raise ValueError("LABEL_PRECISION")
    return error, adjusted


def scan_export_files(root: Path, folder: str, report: Report) -> set[str]:
    found = set()
    try:
        no_links(root / folder)
        for directory, dirs, files in os.walk(root / folder, followlinks=False):
            for name in dirs + files:
                path = Path(directory) / name
                relative = path.relative_to(root).as_posix()
                try:
                    safe_path(root, relative)
                except (OSError, ValueError) as exc:
                    report.check(False, str(exc) if isinstance(exc, ValueError) else "FILE_UNREADABLE", relative)
                    if name in dirs:
                        dirs.remove(name)
                if name in files:
                    found.add(relative)
                else:
                    report.check(False, "EXTRA_DIRECTORY", relative)
    except (OSError, ValueError) as exc:
        report.check(False, str(exc) if isinstance(exc, ValueError) else "MISSING_DIRECTORY", folder)
    report.check(len({s.casefold() for s in found}) == len(found), "PATH_CASE_COLLISION", folder)
    return found


def validate_exports(root: Path, exports: list[dict], excluded: list[dict], metadata: dict,
                     groups: dict, report: Report) -> None:
    actual = scan_export_files(root, "images", report) | scan_export_files(root, "labels", report)
    expected = {r[key] for r in exports for key in ("image", "label")}
    for name in sorted(actual - expected):
        report.check(False, "EXTRA_FILE", name)
    for name in sorted(expected - actual):
        report.check(False, "MISSING_FILE", name)
    by_export = index_rows(exports, "image_id", report, "exports")
    by_excluded = index_rows(excluded, "image_id", report, "quarantine")
    report.check(not by_export.keys() & by_excluded.keys() and
                 by_export.keys() | by_excluded.keys() == metadata.keys(), "ACCOUNTING_MISMATCH")
    for row in excluded:
        image_id = row["image_id"]
        source = metadata.get(image_id, {})
        report.check(bool(row.get("reason_codes")), "QUARANTINE_REASON_MISSING", image_id)
        report.check(row.get("include_status") != ACCEPT, "EXCLUDED_STATUS_INVALID", image_id)
        for key in ("include_status", "reason_codes", "decision_id", "review_status", "plate_validation_status"):
            report.check(row.get(key) == source.get(key), "QUARANTINE_JOIN_MISMATCH", f"{image_id}:{key}")
        report.check(row.get("group_id") == groups.get(image_id, {}).get("group_id"), "GROUP_JOIN_MISMATCH", image_id)
    for number, row in enumerate(exports, 1):
        image_id = row["image_id"]
        source = metadata.get(image_id, {})
        report.check(bool(HEX.fullmatch(image_id)), "IMAGE_ID_INVALID", image_id)
        report.check(row.get("group_id") == groups.get(image_id, {}).get("group_id"), "GROUP_JOIN_MISMATCH", image_id)
        report.check(source.get("include_status") == row.get("include_status") == ACCEPT,
                     "EXCLUDED_IMAGE_EXPORTED", image_id)
        for key in ("source_sha256", "width", "height", "approved_bbox_xyxy", "decision_id", "review_status", "plate_validation_status"):
            report.check(row.get(key) == source.get(key), "EXPORT_METADATA_MISMATCH", f"{image_id}:{key}")
        report.check(source.get("orientation_transform") == IDENTITY, "ORIENTATION_UNSUPPORTED", image_id)
        image_data = label_data = None
        for key, extension in (("image", "jpg"), ("label", "txt")):
            relative = row[key]
            report.check(relative == f"{key}s/{image_id}.{extension}", "PAIR_PATH_MISMATCH", image_id)
            try:
                path = safe_path(root, relative)
                before = path.stat()
                data = path.read_bytes()
                after = path.stat()
                report.check((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                             "FILE_CHANGED_DURING_READ", image_id)
                digest = hashlib.sha256(data).hexdigest()
                report.stats[f"{key}s_rehashed"] += 1
                report.check(digest == row[f"{key}_sha256"], f"{key.upper()}_HASH_MISMATCH", image_id)
                report.checksums.append(dict(role=f"s6_{key}", path=path.as_posix(), sha256=digest,
                                            expected_sha256=row[f"{key}_sha256"], size_bytes=len(data)))
                if key == "image":
                    image_data = data
                    report.check(digest == source.get("source_sha256"), "SOURCE_COPY_HASH_MISMATCH", image_id)
                    report.check(len(data) == int(row["image_bytes"]), "IMAGE_SIZE_BYTES_MISMATCH", image_id)
                else:
                    label_data = data
            except (OSError, ValueError) as exc:
                report.check(False, str(exc) if isinstance(exc, ValueError) else "FILE_UNREADABLE", image_id)
        width, height = int(source.get("width", 0)), int(source.get("height", 0))
        if image_data is not None:
            try:
                with Image.open(io.BytesIO(image_data)) as image:
                    image.load()  # Full pixel decode; no EXIF transpose.
                    report.stats["images_decoded"] += 1
                    report.check(image.size == (width, height), "IMAGE_DIMENSIONS_MISMATCH", image_id, "G18")
                    report.check(image.format == "JPEG", "IMAGE_FORMAT_MISMATCH", image_id, "G18")
            except (OSError, ValueError, Image.DecompressionBombError):
                report.check(False, "IMAGE_DECODE_FAILED", image_id, "G18")
        if label_data is not None:
            try:
                box = tuple(int(v) for v in source["approved_bbox_xyxy"].split(","))
                error, adjusted = inspect_label(label_data.decode("ascii"), box, width, height)
                report.max_error = max(report.max_error, error)
                report.stats["labels_validated"] += 1
                report.stats["edge_adjusted_axes"] += adjusted
                report.stats["edge_adjusted_labels"] += bool(adjusted)
            except (ValueError, KeyError) as exc:
                code = str(exc) if re.fullmatch(r"[A-Z_]+", str(exc)) else "LABEL_PARSE_FAILED"
                report.check(False, code, image_id)
        if number % 5000 == 0:
            print(f"S7 decoded/hashed {number}/{len(exports)} exported pairs", flush=True)
    report.stats.update(exported=len(exports), excluded=len(excluded), images_accounted=len(metadata))


def validate_duplicates(rows: list[dict], decisions: dict, report: Report) -> None:
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["source_sha256"]].append(row)
    for members in by_hash.values():
        if len(members) < 2:
            continue
        report.stats["exact_duplicate_groups"] += 1
        for row in members:
            decision = decisions.get(row["image_id"], {})
            resolved = (decision.get("status") in ("approved", "corrected_in_derived", "rejected_for_detection") and
                        bool(decision.get("reviewer")) and bool(decision.get("reviewed_at_utc")) and
                        decision.get("decision_id") == row.get("decision_id") and
                        decision.get("status") == row.get("review_status"))
            quarantined = row.get("include_status", "").startswith("quarantined_") and bool(row.get("reason_codes"))
            report.check(resolved or quarantined, "DUPLICATE_UNRESOLVED", row["image_id"])


def validate_graph(metadata: dict, mapping: list[dict], edges: list[dict], groups_rows: list[dict],
                   report: Report) -> dict:
    groups = index_rows(mapping, "image_id", report, "group map")
    report.check(groups.keys() == metadata.keys(), "GROUP_ACCOUNTING")
    members = defaultdict(list)
    adjacency = {image_id: set() for image_id in metadata}
    for row in mapping:
        image_id = row["image_id"]
        check_policy(row, report)
        report.check(row["include_status"] == metadata.get(image_id, {}).get("include_status"), "GROUP_STATUS_MISMATCH", image_id)
        members[row["group_id"]].append(image_id)
    for group_id, ids in members.items():
        digest = hashlib.sha256()
        for token in (GRAPH_POLICY, *sorted(ids)):
            encoded = token.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big") + encoded)
        report.check(digest.hexdigest() == group_id, "GROUP_ID_HASH_MISMATCH", group_id)
    seen_edges = set()
    for edge in edges:
        a, b = edge["image_id_a"], edge["image_id_b"]
        check_policy(edge, report)
        key = (*sorted((a, b)), edge["edge_type"])
        report.check(key not in seen_edges, "DUPLICATE_GRAPH_EDGE", a)
        seen_edges.add(key)
        if not report.check(a in groups and b in groups and a != b, "EDGE_ENDPOINT_INVALID", a):
            continue
        report.check(edge["status"] in ("confirmed", "candidate", "rejected") and edge["union"] in ("yes", "no"), "EDGE_STATUS_INVALID", a)
        if edge["union"] == "yes":
            report.check(edge["status"] != "rejected", "REJECTED_EDGE_RETAINED", a)
            report.check(groups[a]["group_id"] == groups[b]["group_id"], "RETAINED_EDGE_SPLIT", a)
            adjacency[a].add(b)
            adjacency[b].add(a)
            report.stats[f"retained_{edge['edge_type']}_edges"] += 1
    # Reconstruct connected components to detect unjustified merged groups, too.
    remaining = set(metadata)
    while remaining:
        start = remaining.pop()
        component, stack = {start}, [start]
        while stack:
            for neighbor in adjacency[stack.pop()] - component:
                component.add(neighbor)
                remaining.discard(neighbor)
                stack.append(neighbor)
        report.check(component == set(members[groups.get(start, {}).get("group_id", "")]), "GROUP_COMPONENT_MISMATCH", start)
    listed = index_rows(groups_rows, "group_id", report, "groups")
    report.check(listed.keys() == members.keys(), "GROUP_TABLE_MISMATCH")
    for group_id, ids in members.items():
        row = listed.get(group_id, {})
        report.check(int(row.get("size", -1)) == len(ids), "GROUP_SIZE_MISMATCH", group_id)
    by_hash = defaultdict(list)
    for row in metadata.values():
        by_hash[row["source_sha256"]].append(row["image_id"])
    for ids in by_hash.values():
        report.check(len({groups.get(i, {}).get("group_id") for i in ids}) == 1, "EXACT_DUPLICATE_SPLIT", ids[0])
    report.stats["groups"] = len(members)
    return groups


def validate_lineage(base: Path, source: Path, s6: Path, report: Report) -> tuple[dict, dict, list[dict]]:
    """Resolve the exact published ancestry, never search hidden staging packages."""
    folders = {key: base / (SNAPSHOT + suffix) for key, suffix in {
        "s1": "", "s2": "-s2-v2", "decisions": "-s3-v5", "s3": "-s3-applied-v3",
        "closure": "-s3-closure-v1", "s4": "-s4-v4", "s5": "-s5-v3"}.items()}
    folders["s6"] = s6
    expected_gates = {"s1": ("G01", "G02", "G03"), "s2": ("G04", "G05"),
                      "decisions": ("G06", "G07", "G08"), "s3": (), "closure": (),
                      "s4": ("G09", "G10"), "s5": ("G11", "G12"), "s6": ("G13", "G14", "G15", "G16")}
    checks = {}
    for key, folder in folders.items():
        report.verify(folder / "checks.json", None, f"{key}/checks.json")
        checks[key] = read_json(folder / "checks.json")
        check_snapshot(checks[key], SNAPSHOT, report, key)
        report.check(checks[key].get("status") == "PASS" and
                     all(checks[key].get("gates", {}).get(g) == "PASS" for g in expected_gates[key]),
                     "INPUT_GATE_FAILED", key)
        for name, digest in checks[key].get("output_sha256", {}).items():
            report.verify(safe_path(folder, name), digest, f"{key}/{name}")
    snapshot = read_json(folders["s1"] / "source_snapshot.json")
    config = read_json(folders["s1"] / "config.json")
    for name in ("source_snapshot.json", "config.json"):
        report.verify(folders["s1"] / name, None, f"s1/{name}")
    check_snapshot(snapshot, SNAPSHOT, report, "s1 snapshot")
    report.check(hashlib.sha256(canonical(snapshot["canonical_manifest"])).hexdigest() ==
                 snapshot["canonical_manifest_sha256"] == SNAPSHOT == checks["s1"]["canonical_manifest_sha256"],
                 "SNAPSHOT_CANONICAL_HASH_MISMATCH")
    report.check(hashlib.sha256(canonical(config["config"])).hexdigest() ==
                 config["config_hash"] == snapshot["config_hash"], "CONFIG_HASH_MISMATCH", "s1")
    report.check(config["code_hash"] == snapshot["code_hash"], "CODE_HASH_MISMATCH", "s1")
    report.verify(folders["s1"] / "source_files.csv", snapshot["source_files_csv_sha256"], "s1/source_files.csv")
    report.verify(source / "audit/_raw_report/inventory.csv", config["config"]["audit_csv_sha256"], "s1/audit_inventory")
    report.check(snapshot["audit_csv_sha256"] == config["config"]["audit_csv_sha256"], "LINEAGE_HASH_MISMATCH", "s1 audit")
    sources = read_csv(folders["s1"] / "source_files.csv")
    typed_sources = [{k: int(v) if k in ("size_bytes", "mtime_ns") else v for k, v in row.items()} for row in sources]
    report.check(typed_sources == snapshot["canonical_manifest"]["records"], "SNAPSHOT_RECORDS_MISMATCH")
    report.check(len(sources) == 37301 and sum(r["role"] == "image" for r in sources) == 37297,
                 "SOURCE_ACCOUNTING_MISMATCH")
    provenance = {key: read_json(folders[key] / "provenance.json") for key in ("s4", "s5", "s6")}
    scripts = Path(__file__).parent
    for key, filename, digest in (
        ("s1", "vnlp_snapshot.py", snapshot["code_hash"]),
        ("s2", "vnlp_build_manifest.py", checks["s2"]["code_hash"]),
        ("decisions", "vnlp_adjudicate.py", checks["decisions"]["code_sha256"]),
        ("s3", "vnlp_apply_review_rules.py", checks["s3"]["code_sha256"]),
        ("closure", "vnlp_close_s3.py", checks["closure"]["code_sha256"]),
        ("s4", "vnlp_normalize_metadata.py", provenance["s4"]["code_sha256"]),
        ("s5", "vnlp_build_leakage_graph.py", provenance["s5"]["code_sha256"]),
        ("s6", "vnlp_convert_labels.py", provenance["s6"]["code_sha256"]),
    ):
        # Read code bytes only: never execute/import the converter or its helpers.
        report.verify(scripts / filename, digest, f"{key}/code")
    for key, p in provenance.items():
        check_snapshot(p, SNAPSHOT, report, f"{key}/provenance")
        for dependency, digest in p.get("input_checks_sha256", {}).items():
            dependency_key = "decisions" if key == "s5" and dependency == "s3" else dependency
            report.verify(folders[dependency_key] / "checks.json", digest, f"{key}/input_checks/{dependency}")
    p4, p5, p6 = (provenance[key] for key in ("s4", "s5", "s6"))
    paths4 = {
        "s2_images_manifest.csv": folders["s2"] / "images_manifest.csv",
        "s3_adjudicated": folders["s3"] / "adjudicated_metadata.csv",
        "s3_accepted": folders["s3"] / "accepted_metadata.csv",
        "s3_attestation": folders["s3"] / "user_review_attestation.json",
        "closure_exception": folders["closure"] / "review_policy_exception.json",
        "closure_second_review": folders["closure"] / "second_review_exception.csv",
        "decisions": folders["decisions"] / "review_decisions.csv",
        "queue": folders["decisions"] / "review_queue.csv",
        "evidence": folders["decisions"] / "evidence_manifest.csv",
    }
    audit = source / "audit/_raw_report"
    paths5 = {"s4_metadata": folders["s4"] / "normalized_metadata.csv",
              "s4_provenance": folders["s4"] / "provenance.json",
              "s3_near": folders["decisions"] / "near_edge_review.csv",
              "audit_exact": audit / "exact_duplicate_groups.csv", "audit_near": audit / "phash_candidate_pairs.csv",
              "audit_repeated": audit / "repeated_plate_groups.csv"}
    for key, paths, p in (("s4", paths4, p4), ("s5", paths5, p5)):
        report.check(paths.keys() == p["inputs_sha256"].keys(), "LINEAGE_INPUT_SET_MISMATCH", key)
        for name, path in paths.items():
            report.verify(path, p["inputs_sha256"].get(name, ""), f"{key}/input/{name}")
    report.verify(paths4["s2_images_manifest.csv"], checks["s2"]["images_manifest_sha256"], "s2/manifest")
    report.check(hashlib.sha256(canonical({"schema_version": "vnlp-images-manifest/1", "review_flags": "audit/1"})).hexdigest()
                 == checks["s2"]["config_hash"], "CONFIG_HASH_MISMATCH", "s2")
    report.verify(folders["s2"] / "discrepancy_ledger.csv", checks["s2"]["discrepancy_ledger_sha256"], "s2/discrepancy_ledger")
    # Verify the explicit S2/S3 references supporting S4's decision IDs.
    links = {
        "input_manifest_sha256": folders["s1"] / "source_files.csv",
        "input_s1_source_manifest_sha256": folders["s1"] / "source_files.csv",
        "input_s2_manifest_sha256": paths4["s2_images_manifest.csv"],
        "input_s3_decisions_sha256": paths4["decisions"], "input_decisions_sha256": paths4["decisions"],
        "input_s3_evidence_manifest_sha256": paths4["evidence"], "input_s3_queue_sha256": paths4["queue"],
        "input_applied_metadata_sha256": paths4["s3_adjudicated"],
        "input_visual_review_attestation_sha256": paths4["s3_attestation"],
        "input_original_queue_sha256": base / f"{SNAPSHOT}-s3-v4/review_queue.csv",
    }
    for key in ("s2", "decisions", "s3", "closure"):
        for name, path in links.items():
            if name in checks[key]:
                report.verify(path, checks[key][name], f"{key}/{name}")
        for field_name in ("input_audit_sha256", "additional_audit_sha256"):
            for name, digest in checks[key].get(field_name, {}).items():
                report.verify(safe_path(audit, name), digest, f"{key}/audit/{name}")
    group_attestation = read_json(paths4["s3_attestation"])
    report.verify(paths4["decisions"], group_attestation["source_s3_decisions_sha256"], "s3/attestation_decisions")
    report.verify(paths4["queue"], group_attestation["source_s3_queue_sha256"], "s3/attestation_queue")
    report.check(group_attestation.get("decision") == "retain_all_773" and bool(group_attestation.get("statement")),
                 "GROUP_REVIEW_ATTESTATION_INVALID")
    report.verify(folders["s4"] / "normalized_metadata.csv", p6["input_metadata_sha256"], "s6/input_metadata")
    report.verify(folders["s5"] / "image_group_map.csv", p6["input_group_map_sha256"], "s6/input_group_map")
    report.verify(folders["s5"] / "graph_policy.json", p5["graph_policy_sha256"], "s5/graph_policy")
    policy = read_json(folders["s5"] / "graph_policy.json")
    check_snapshot(policy, SNAPSHOT, report, "graph policy")
    check_policy(policy, report)
    check_policy(p5, report)
    v6 = read_json(s6 / "validation.json")
    check_snapshot(v6, SNAPSHOT, report, "s6 validation")
    report.check(p6.get("schema_version") == "vnlp-convert-labels/1" and
                 p6.get("edge_serialization") == EDGE_POLICY and p6.get("review_seed") == 20260923 and
                 p6.get("source_copy_policy") == "byte_copy; source_and_copy_sha256_verified" and
                 v6.get("precision_decimals") == 10, "S6_CONFIG_MISMATCH")
    # S6 has no standalone config.json: these hashed provenance/validation fields
    # and the recorded code bytes constitute its effective configuration.
    report.overlay["s6_effective_config_sha256"] = hashlib.sha256(canonical({
        "schema_version": p6["schema_version"], "edge_serialization": p6["edge_serialization"],
        "review_seed": p6["review_seed"], "source_copy_policy": p6["source_copy_policy"],
        "precision_decimals": v6["precision_decimals"]})).hexdigest()
    metadata_rows = read_csv(folders["s4"] / "normalized_metadata.csv")
    metadata = index_rows(metadata_rows, "image_id", report, "s4")
    prior = index_rows(read_csv(paths4["s3_adjudicated"]), "image_id", report, "s3")
    original = index_rows(read_csv(paths4["s2_images_manifest.csv"]), "image_id", report, "s2")
    decisions = index_rows(read_csv(paths4["decisions"]), "image_id", report, "decisions")
    source_rows = index_rows(sources, "relative_path", report, "source paths")
    report.check(len(metadata) == 37297 and metadata.keys() == prior.keys() == original.keys(), "METADATA_ACCOUNTING")
    policy_ids = {"s3_group_visual_attestation": "S3-ATTESTATION-SHA256-" + p4["inputs_sha256"]["s3_attestation"],
                  "s3_unflagged_policy": "S3-APPLIED-CHECKS-SHA256-" + sha(folders["s3"] / "checks.json")}
    for image_id, row in metadata.items():
        previous, raw = prior.get(image_id, {}), original.get(image_id, {})
        check_snapshot(row, SNAPSHOT, report, image_id)
        check_snapshot(previous, SNAPSHOT, report, image_id)
        path, source_sha = row["relative_path"], row["source_sha256"]
        expected_id = hashlib.sha256(("VNLP\0" + unicodedata.normalize("NFC", path) + "\0" + source_sha).encode()).hexdigest()
        report.check(expected_id == image_id, "IMAGE_ID_HASH_MISMATCH", image_id)
        report.check(source_rows.get(path, {}).get("sha256") == source_sha == row["content_id"] == previous.get("source_sha256"),
                     "SOURCE_METADATA_MISMATCH", image_id)
        report.check(row["approved_bbox_xyxy"] == previous.get("derived_bbox_xyxy") and
                     row["review_status"] == previous.get("review_status") and
                     row["s3_include_status"] == previous.get("include_status"), "S3_S4_DECISION_MISMATCH", image_id)
        report.check(all(row.get(k) == raw.get(k) for k in ("relative_path", "width", "height", "source_sha256")) and
                     row["raw_bbox_xyxy"] == ",".join(raw.get(k, "") for k in ("x1", "y1", "x2", "y2")),
                     "S2_S4_RAW_MISMATCH", image_id)
        expected_decision = previous.get("decision_id") or policy_ids.get(row["decision_basis"])
        report.check(bool(expected_decision) and row["decision_id"] == expected_decision, "DECISION_ID_MISMATCH", image_id)
        if previous.get("decision_id"):
            decision = decisions.get(image_id, {})
            approved_box = decision.get("proposed_bbox_xyxy") or decision.get("raw_bbox_xyxy")
            report.check(decision.get("decision_id") == expected_decision and decision.get("status") == row["review_status"] and
                         approved_box == row["approved_bbox_xyxy"] and bool(decision.get("reviewer")) and
                         bool(decision.get("reviewed_at_utc")), "INDIVIDUAL_DECISION_MISMATCH", image_id)
        if row["include_status"] == ACCEPT:
            report.check(row["plate_validation_status"] != "needs_review" and row["review_status"] not in
                         ("pending_review", "uncertain", "rejected_for_detection") and bool(row["decision_id"]),
                         "ACCEPTED_REVIEW_UNRESOLVED", image_id)
        report.check(row["orientation_transform"] == IDENTITY, "ORIENTATION_UNSUPPORTED", image_id)
    evidence = index_rows(read_csv(paths4["evidence"]), "relative_path", report, "s3 evidence")
    for decision in decisions.values():
        for key in ("evidence_image", "evidence_crop", "evidence_overlay"):
            name = decision[key]
            report.verify(safe_path(folders["decisions"], name), evidence.get(name, {}).get("sha256", ""), "s3/evidence/" + name)
    exceptions = index_rows(read_csv(paths4["closure_second_review"]), "image_id", report, "second-review exception")
    waiver = read_json(paths4["closure_exception"])
    report.check(waiver.get("decision") == "waive_independent_second_review_for_140_originally_flagged_images" and
                 bool(waiver.get("user_statement")), "SECOND_REVIEW_WAIVER_INVALID")
    queue = read_csv(paths4["queue"])
    for row in queue:
        if row["exact_group"]:
            decision = decisions.get(row["image_id"], {})
            report.check(bool(decision.get("second_reviewer")) or row["image_id"] in exceptions,
                         "DUPLICATE_SECOND_REVIEW_UNRESOLVED", row["image_id"])
    validate_duplicates(metadata_rows, decisions, report)
    groups = validate_graph(metadata, read_csv(folders["s5"] / "image_group_map.csv"),
                            read_csv(folders["s5"] / "leakage_edges.csv"), read_csv(folders["s5"] / "groups.csv"), report)
    # Every retained eligible near pair in the S3 review must still be grouped.
    for edge in read_csv(paths5["s3_near"]):
        a, b = edge["image_id_a"], edge["image_id_b"]
        left, right = metadata[a], metadata[b]
        if (edge["status"] != "rejected" and left["normalized_plate"] == right["normalized_plate"] and
                left["plate_validation_status"] in ("verified", "structure_valid_unverified") and
                right["plate_validation_status"] in ("verified", "structure_valid_unverified")):
            report.check(groups[a]["group_id"] == groups[b]["group_id"], "NEAR_REVIEW_EDGE_SPLIT", a)
    return metadata, groups, sources


def validate_sources(source: Path, sources: list[dict], report: Report) -> None:
    expected = {r["relative_path"] for r in sources}
    actual = set()
    for directory, dirs, files in os.walk(source, followlinks=False):
        if Path(directory) == source:
            dirs[:] = [d for d in dirs if d.casefold() != "audit"]
        for name in list(dirs):
            try:
                no_links(Path(directory) / name)
            except (OSError, ValueError):
                report.check(False, "SOURCE_LINK", "source directory")
                dirs.remove(name)
        actual.update((Path(directory) / name).relative_to(source).as_posix() for name in files)
    report.check(actual == expected, "SOURCE_FILE_SET_MISMATCH")
    for number, row in enumerate(sources, 1):
        try:
            path = safe_path(source, row["relative_path"])
            digest = report.verify(path, row["sha256"], "source/" + row["role"])
            if digest:
                report.stats["source_files_rehashed"] += 1
                report.stats["source_images_rehashed"] += row["role"] == "image"
            report.check(path.stat().st_size == int(row["size_bytes"]), "SOURCE_SIZE_MISMATCH")
        except (OSError, ValueError) as exc:
            report.check(False, "SOURCE_FILE_UNREADABLE", type(exc).__name__)
        if number % 5000 == 0:
            print(f"S7 source rehash {number}/{len(sources)}", flush=True)


def validate_overlays(s6: Path, metadata: dict, report: Report) -> None:
    first_error = len(report.errors)
    evidence = read_json(s6 / "overlay_evidence.json")
    signoff = read_json(s6 / "overlay_signoff.json")
    attestation = read_json(s6 / "overlay_review_attestation.json")
    evidence_hash = sha(s6 / "overlay_evidence.json")
    report.verify(s6 / "overlay_review_attestation.json", None, "s6/overlay_attestation", gate="G18")
    report.check(signoff.get("evidence_sha256") == evidence_hash == attestation.get("overlay_evidence_sha256"),
                 "OVERLAY_EVIDENCE_HASH_MISMATCH", gate="G18")
    report.check(attestation.get("checks_sha256") == sha(s6 / "checks.json"), "OVERLAY_CHECKS_HASH_MISMATCH", gate="G18")
    report.check(attestation.get("snapshot_id") == SNAPSHOT and attestation.get("dataset_version") == s6.name,
                 "OVERLAY_SNAPSHOT_MISMATCH", gate="G18")
    items = evidence["items"]
    selected = {item["image_id"] for item in items}
    mandatory = {i for i, row in metadata.items() if row["raw_bbox_xyxy"] != row["approved_bbox_xyxy"] or
                 row["orientation_transform"] != IDENTITY}
    strata = Counter()
    covered = Counter()
    for row in metadata.values():
        strata[f"{row['relative_path'].split('/')[0]}|{row['include_status']}|{row['review_status']}"] += 1
    report.check(len(selected) == len(items) == evidence.get("sampled_images") == attestation.get("reviewed_overlay_count"),
                 "OVERLAY_COUNT_MISMATCH", gate="G18")
    report.check(mandatory <= selected and len(mandatory) == evidence.get("mandatory_corrected_cases"),
                 "OVERLAY_MANDATORY_MISSING", gate="G18")
    required_paths = set()
    for item in items:
        image_id = item["image_id"]
        row = metadata.get(image_id)
        if not report.check(row is not None, "OVERLAY_UNKNOWN_IMAGE", image_id, "G18"):
            continue
        stratum = f"{row['relative_path'].split('/')[0]}|{row['include_status']}|{row['review_status']}"
        covered[stratum] += 1
        report.check(item["stratum"] == stratum and
                     item["bbox_corrected"] == (row["raw_bbox_xyxy"] != row["approved_bbox_xyxy"]) and
                     item["orientation_corrected"] == (row["orientation_transform"] != IDENTITY),
                     "OVERLAY_METADATA_MISMATCH", image_id, "G18")
        report.check(item["overlay"] == f"overlay_review/{image_id}.jpg", "OVERLAY_PATH_MISMATCH", image_id, "G18")
        required_paths.add(item["overlay"])
        try:
            path = safe_path(s6, item["overlay"])
            report.verify(path, item["overlay_sha256"], "s6/overlay/" + image_id, gate="G18")
            with Image.open(path) as image:
                image.load()
                report.check(image.size == (int(row["width"]), int(row["height"])), "OVERLAY_DIMENSION_MISMATCH", image_id, "G18")
                report.stats["overlays_decoded"] += 1
        except (OSError, ValueError, Image.DecompressionBombError):
            report.check(False, "OVERLAY_FILE_INVALID", image_id, "G18")
    report.check(scan_export_files(s6, "overlay_review", report) == required_paths,
                 "OVERLAY_FILE_SET_MISMATCH", gate="G18")
    missing_strata = sorted(k for k, count in strata.items() if covered[k] < min(2, count))
    report.check(not missing_strata and evidence.get("strata") == len(strata) and evidence.get("seed") == 20260923,
                 "OVERLAY_STRATA_MISSING", gate="G18")
    scope = f"bbox visual review of all {len(items)} S6 overlay images"
    report.check(attestation.get("status") == "approved" and bool(attestation.get("reviewer")) and
                 bool(attestation.get("reviewer_statement", "").strip()) and attestation.get("scope") == scope and
                 attestation.get("schema_version") == "vnlp-s6-overlay-attestation/1", "OVERLAY_ATTESTATION_INVALID", gate="G18")
    try:
        attested = datetime.fromisoformat(attestation["attested_at_utc"])
        created = datetime.fromisoformat(read_json(s6 / "provenance.json")["created_at_utc"])
        report.check(attested.tzinfo is not None and attested >= created, "OVERLAY_ATTESTATION_TIME", gate="G18")
    except (ValueError, KeyError, TypeError):
        report.check(False, "OVERLAY_ATTESTATION_TIME", gate="G18")
    report.overlay.update(
        status="approved" if len(report.errors) == first_error else "FAIL",
        evidence_sha256=evidence_hash, attestation_sha256=sha(s6 / "overlay_review_attestation.json"),
        legacy_signoff_status=signoff.get("status"), authoritative_record="overlay_review_attestation.json",
        reviewer=attestation.get("reviewer"), reviewer_statement=attestation.get("reviewer_statement"),
        scope=attestation.get("scope"), reviewed_overlay_count=len(items),
        exported_overlay_count=sum(metadata.get(i, {}).get("include_status") == ACCEPT for i in selected),
        mandatory_corrected_ids=sorted(mandatory), missing_mandatory_ids=sorted(mandatory - selected),
        strata_definition="source folder | S4 include status | S3 review status", strata_count=len(strata),
        strata_covered=dict(sorted(covered.items())), missing_strata=missing_strata,
        evidence_path=(s6 / "overlay_evidence.json").as_posix(),
        attestation_path=(s6 / "overlay_review_attestation.json").as_posix(),
        items=items,
        interpretation="Later approved attestation binds the unchanged evidence and S6 checks; legacy pending signoff is retained.",
    )


def output_path(output: Path, base: Path, protected: tuple[Path, ...]) -> Path:
    output = output.absolute()
    no_links(output.parent)
    if output.exists() or output.is_symlink():
        raise ValueError("OUTPUT_ALREADY_EXISTS")
    if (output.parent.resolve() != base.resolve() or
            not re.fullmatch(re.escape(SNAPSHOT) + r"-s7-v[1-9][0-9]*", output.name)):
        raise ValueError("OUTPUT_VERSION_PATH_INVALID")
    resolved = output.resolve()
    for path in protected:
        path = path.resolve()
        if resolved.is_relative_to(path) or path.is_relative_to(resolved):
            raise ValueError("OUTPUT_OVERLAPS_INPUT")
    return resolved


def run(output: Path, base: Path = BASE, source: Path = SOURCE, s6: Path | None = None) -> dict:
    no_links(base)
    no_links(source)
    base, source = base.resolve(strict=True), source.resolve(strict=True)
    s6 = (s6 or base / f"{SNAPSHOT}-s6-v1").absolute()
    no_links(s6)
    if s6.name.startswith(".") or s6.parent.resolve() != base:
        raise ValueError("S6_PUBLISHED_PATH_REQUIRED")
    output = output_path(output, base, (source, s6))
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=base))
    code_bytes = Path(__file__).read_bytes()
    code_digest = hashlib.sha256(code_bytes).hexdigest()
    (stage / "validator_source.py").write_bytes(code_bytes)
    report = Report()
    expected_root = {"images", "labels", "overlay_review", "checks.json", "validation.json", "provenance.json",
                     "export_manifest.csv", "quarantine_manifest.csv", "overlay_evidence.json", "overlay_signoff.json",
                     "overlay_review_attestation.json", "run.jsonl"}
    report.check({p.name for p in s6.iterdir()} == expected_root, "S6_FILE_SET_MISMATCH")
    started = datetime.now(timezone.utc).isoformat()
    config = dict(schema_version=SCHEMA, snapshot_id=SNAPSHOT, s6=s6.as_posix(), source=source.as_posix(),
                  expected_images=37297, expected_exported=37229, expected_excluded=68,
                  label_precision=10, max_round_trip_error_pixels="0.5", graph_policy=GRAPH_POLICY,
                  source_rehash="all snapshot files excluding audit", candidate_kind="immutable S6 reference; unsplit")
    write_json(stage / "config.json", config)
    metadata, groups, sources = {}, {}, []
    try:
        metadata, groups, sources = validate_lineage(base, source, s6, report)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        report.check(False, "LINEAGE_INPUT_INVALID", f"{type(exc).__name__}: {exc}")
    if metadata:
        for phase, action in (
            ("sources", lambda: validate_sources(source, sources, report)),
            ("exports", lambda: validate_exports(s6, read_csv(s6 / "export_manifest.csv"),
                                                read_csv(s6 / "quarantine_manifest.csv"), metadata, groups, report)),
            ("overlay", lambda: validate_overlays(s6, metadata, report)),
        ):
            try:
                action()
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                report.check(False, "VALIDATION_INPUT_INVALID", f"{phase}: {type(exc).__name__}: {exc}",
                             "G18" if phase == "overlay" else "G17")
    report.check(report.stats["exported"] == 37229 and report.stats["excluded"] == 68 and
                 report.stats["images_accounted"] == 37297, "ACCOUNTING_TOTAL_MISMATCH")
    report.check(report.stats["images_rehashed"] == report.stats["labels_rehashed"] ==
                 report.stats["labels_validated"] == 37229, "EXPORTED_VALIDATION_INCOMPLETE")
    report.check(report.stats["images_decoded"] == 37229, "DECODE_INCOMPLETE", gate="G18")
    report.check(report.overlay.get("status") == "approved", "OVERLAY_SIGNOFF_INCOMPLETE", gate="G18")
    report.check(sha(Path(__file__)) == code_digest, "VALIDATOR_CODE_CHANGED_DURING_RUN")
    # Rehash small lineage artifacts again after the long scan, catching mid-run changes.
    lineage = [r for r in report.checksums if r["role"] not in ("s6_image", "s6_label") and not r["role"].startswith("source/")]
    for record in lineage:
        try:
            report.check(sha(Path(record["path"])) == record["sha256"], "LINEAGE_CHANGED_DURING_RUN", record["role"])
        except OSError:
            report.check(False, "LINEAGE_CHANGED_DURING_RUN", record["role"])
    lineage_digest = hashlib.sha256(canonical(sorted(lineage, key=lambda r: (r["role"], r["path"])))).hexdigest()
    reasons = Counter(e["reason_code"] for e in report.errors)
    gates = {g: "FAIL" if any(e["gate"] == g for e in report.errors) else "PASS" for g in ("G17", "G18")}
    excluded_status = Counter(r["include_status"] for r in metadata.values() if r["include_status"] != ACCEPT)
    excluded_reasons = Counter(reason for r in metadata.values() if r["include_status"] != ACCEPT
                               for reason in r["reason_codes"].split("|") if reason)
    validation = dict(schema_version=SCHEMA, step="S7-validate-derived-dataset", snapshot_id=SNAPSHOT,
                      status=report.status, gates=gates, hard_errors=len(report.errors), errors_by_reason=dict(reasons),
                      counts=dict(report.stats), max_round_trip_error_pixels=str(report.max_error),
                      excluded_by_status=dict(excluded_status), excluded_by_reason=dict(excluded_reasons),
                      overlay_attestation_status=report.overlay.get("status", "unverified"),
                      lineage_sha256=lineage_digest, candidate_published=report.status == "PASS",
                      input_dataset=s6.as_posix(), errors=report.errors)
    write_json(stage / "validation.json", validation)
    write_json(stage / "overlay_review_summary.json", report.overlay)
    write_json(stage / "lineage.json", dict(sha256=lineage_digest, files=lineage))
    with (stage / "checksum_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("role", "path", "sha256", "expected_sha256", "size_bytes"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(report.checksums, key=lambda r: (r["role"], r["path"])))
    provenance = dict(schema_version=SCHEMA, snapshot_id=SNAPSHOT, started_at_utc=started,
                      finished_at_utc=datetime.now(timezone.utc).isoformat(), code_sha256=code_digest,
                      code_path=Path(__file__).resolve().as_posix(), archived_code="validator_source.py",
                      config_sha256=sha(stage / "config.json"), lineage_sha256=lineage_digest,
                      input_s6=s6.as_posix(), checksum_manifest_sha256=sha(stage / "checksum_manifest.csv"),
                      python=platform.python_version(), pillow=PILLOW_VERSION, platform=platform.platform(),
                      independence="stdlib and Pillow only; no S1-S6 imports; Decimal inverse and quantization-interval checks",
                      scope="S7 only; no split, augmentation, benchmark preregistration or training")
    write_json(stage / "provenance.json", provenance)
    if report.status == "PASS" and all(status == "PASS" for status in gates.values()):
        write_json(stage / "candidate.json", dict(schema_version=SCHEMA, snapshot_id=SNAPSHOT,
                   candidate_version=output.name, status="PASS", gates=gates, dataset_root=s6.as_posix(),
                   dataset_kind="unsplit_reference", lineage_sha256=lineage_digest,
                   export_manifest_sha256=sha(s6 / "export_manifest.csv"),
                   checksum_manifest_sha256=provenance["checksum_manifest_sha256"],
                   validation_sha256=sha(stage / "validation.json"), next_step="S8 requires a separate task"))
    events = [dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), step="S7", **e) for e in report.errors]
    events.append(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), step="S7", status=report.status,
                       reason_code="VALIDATION_COMPLETE", input_hash=lineage_digest,
                       output_hash=sha(stage / "validation.json")))
    (stage / "run.jsonl").write_bytes(b"".join(canonical(e) + b"\n" for e in events))
    hashes = {path.name: sha(path) for path in sorted(stage.iterdir()) if path.is_file()}
    write_json(stage / "checks.json", dict(step="S7-validate-derived-dataset", status=report.status,
               snapshot_id=SNAPSHOT, gates=gates, hard_errors=len(report.errors), output_sha256=hashes))
    if output.exists():
        raise ValueError(f"OUTPUT_ALREADY_EXISTS; retained_stage={stage}")
    os.rename(stage, output)
    return validation | {"output": output.as_posix()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base", default=BASE, type=Path)
    parser.add_argument("--source-root", default=SOURCE, type=Path)
    parser.add_argument("--s6", type=Path)
    args = parser.parse_args()
    result = run(args.output, args.base, args.source_root, args.s6)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
