"""S5: build a versioned leakage graph from frozen S4/S3 metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SNAPSHOT = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
POLICY_VERSION = "vnlp-leakage-graph/1"
EDGE_FIELDS = ("image_id_a", "image_id_b", "edge_type", "evidence_ref", "confidence",
               "status", "union", "reason", "graph_policy_version")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"INPUT_SCHEMA_MISMATCH: {path}")
        result = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in result):
        raise ValueError(f"INPUT_MALFORMED_CSV: {path}")
    return result


def encoded(*values: str) -> bytes:
    """Length prefix each UTF-8 field, including the policy version."""
    return b"".join(len(part).to_bytes(8, "big") + part for value in values
                    for part in [value.encode("utf-8")])


def group_id(members: list[str]) -> str:
    return hashlib.sha256(encoded(POLICY_VERSION, *sorted(members))).hexdigest()


def csv_bytes(records: list[dict], fields: tuple[str, ...]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8")


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


class Components:
    def __init__(self, ids: set[str]) -> None:
        self.parent = {image_id: image_id for image_id in ids}
        self.size = {image_id: 1 for image_id in ids}

    def find(self, image_id: str) -> str:
        parent = self.parent[image_id]
        if parent != image_id:
            self.parent[image_id] = self.find(parent)
        return self.parent[image_id]

    def union(self, a: str, b: str) -> int:
        a, b = self.find(a), self.find(b)
        if a == b:
            return self.size[a]
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return self.size[a]


def build(metadata: list[dict[str, str]], near: list[dict[str, str]],
          phash: dict[tuple[str, str], tuple[str, str]],
          exact: dict[str, tuple[str, str]], repeated: dict[str, str]) -> tuple[list[dict], list[dict], list[dict], dict]:
    by_id = {row["image_id"]: row for row in metadata}
    if len(by_id) != len(metadata) or any(row["snapshot_id"] != SNAPSHOT for row in metadata):
        raise ValueError("S4_NODE_ID_OR_SNAPSHOT_MISMATCH")
    paths = {row["relative_path"]: row for row in metadata}
    if len(paths) != len(metadata):
        raise ValueError("S4_PATH_COLLISION")
    for row in metadata:
        if not row["source_sha256"] or row["content_id"] != row["source_sha256"]:
            raise ValueError("S4_CONTENT_SHA_MISMATCH")
    graph = Components(set(by_id))
    edges: dict[tuple[str, str, str], dict] = {}
    duplicate_evidence = 0
    bridge_warnings = []

    def add(a: str, b: str, kind: str, evidence: str, confidence: str,
            status: str, do_union: bool, reason: str) -> None:
        nonlocal duplicate_evidence
        if a == b or a not in by_id or b not in by_id:
            raise ValueError("EDGE_ENDPOINT_INVALID")
        a, b = sorted((a, b))
        key = (a, b, kind)
        edge = dict(zip(EDGE_FIELDS, (a, b, kind, evidence, confidence, status,
                                      "yes" if do_union else "no", reason, POLICY_VERSION)))
        if key in edges:
            if edges[key] != edge:
                raise ValueError("CONFLICTING_DUPLICATE_EDGE")
            duplicate_evidence += 1
            return
        edges[key] = edge
        if do_union:
            before_a, before_b = graph.find(a), graph.find(b)
            size_a, size_b = graph.size[before_a], graph.size[before_b]
            size = graph.union(a, b)
            if before_a != before_b and size >= 8:
                bridge_warnings.append({"image_id_a": a, "image_id_b": b,
                                        "component_sizes_before": [size_a, size_b],
                                        "new_component_size": size, "edge_type": kind})

    by_sha = defaultdict(list)
    by_plate = defaultdict(list)
    for row in metadata:
        by_sha[row["source_sha256"]].append(row["image_id"])
        if row["plate_validation_status"] in {"verified", "structure_valid_unverified"} and row["normalized_plate"]:
            by_plate[row["normalized_plate"]].append(row["image_id"])
    for digest, members in sorted(by_sha.items()):
        members.sort()
        for other in members[1:]:
            a = by_id[members[0]]
            b = by_id[other]
            for row in (a, b):
                audit = exact.get(row["relative_path"])
                if audit and audit[0] != digest:
                    raise ValueError("AUDIT_EXACT_SHA_MISMATCH")
            refs = sorted({exact[row["relative_path"]][1] for row in (a, b)
                           if row["relative_path"] in exact})
            add(members[0], other, "same_bytes", f"S4:source_sha256:{digest}" +
                ("|audit:exact_duplicate_groups.csv:" + ",".join(refs) if refs else ""),
                "confirmed_sha256", "confirmed", True, "identical_source_bytes_even_if_quarantined")
    for plate, members in sorted(by_plate.items()):
        members.sort()
        for other in members[1:]:
            a, b = by_id[members[0]], by_id[other]
            verified = all(row["plate_validation_status"] == "verified" for row in (a, b))
            refs = sorted({row["relative_path"] for row in (a, b)
                           if repeated.get(row["relative_path"]) == plate})
            add(members[0], other, "same_plate", "S4:normalized_plate:" + plate +
                ("|audit:repeated_plate_groups.csv:" + ",".join(refs) if refs else ""),
                "reviewer_verified_plate" if verified else "structural_plate_only",
                "confirmed" if verified else "candidate", True,
                "verified_plate_leakage_group" if verified else
                "conservative_same_plate_group;plate_may_be_reused_or_misread")
    for row in sorted(near, key=lambda x: tuple(sorted((x["image_id_a"], x["image_id_b"])))):
        a, b = row["image_id_a"], row["image_id_b"]
        if a not in by_id or b not in by_id or row["status"] not in {"candidate", "confirmed", "rejected"}:
            raise ValueError("S3_NEAR_EDGE_INVALID")
        distance = int(row["hamming_distance"])
        pair = tuple(sorted((row["path_a"], row["path_b"])))
        audit = phash.get(pair)
        if (not audit or audit[0] != str(distance) or not 0 <= distance <= 12 or
                {row["path_a"], row["path_b"]} != {by_id[a]["relative_path"], by_id[b]["relative_path"]} or
                audit[1] != "True"):
            raise ValueError("S3_NEAR_AUDIT_EVIDENCE_MISMATCH")
        if by_id[a]["source_sha256"] == by_id[b]["source_sha256"]:
            raise ValueError("S3_NEAR_EDGE_SAME_BYTES")
        pa, pb = by_id[a], by_id[b]
        same_plate = (pa["normalized_plate"] == pb["normalized_plate"] and
                      bool(pa["normalized_plate"]) and
                      all(x["plate_validation_status"] in {"verified", "structure_valid_unverified"} for x in (pa, pb)))
        retained = row["status"] != "rejected" and same_plate
        status = row["status"] if retained else "rejected"
        reason = ("s3_rejected" if row["status"] == "rejected" else
                  "s4_plate_mismatch_or_needs_review" if not same_plate else
                  "phash_le_12_and_same_s4_plate;conservative_variant_group")
        add(a, b, "near_variant", "S3:near_edge_review.csv:" + row["group_id"] +
            "|audit:" + row["evidence_ref"] +
            "|distance:" + str(distance),
            "confirmed_review_and_plate" if status == "confirmed" else
            "candidate_phash_and_structural_plate" if retained else "rejected",
            status, retained, reason)
    ordered = [edges[key] for key in sorted(edges)]
    components = defaultdict(list)
    for image_id in sorted(by_id):
        components[graph.find(image_id)].append(image_id)
    group_rows = []
    map_rows = []
    for members in components.values():
        gid = group_id(members)
        included = Counter(by_id[image_id]["include_status"] for image_id in members)
        group_rows.append({"group_id": gid, "size": len(members), "first_image_id": members[0],
                           "accepted": included["accepted_for_next_stage"],
                           "quarantined": included["quarantined_s4_plate_review"],
                           "excluded": included["excluded_reviewer_rejected"],
                           "graph_policy_version": POLICY_VERSION})
        map_rows.extend({"image_id": image_id, "group_id": gid,
                         "include_status": by_id[image_id]["include_status"],
                         "graph_policy_version": POLICY_VERSION} for image_id in members)
    group_rows.sort(key=lambda x: x["group_id"])
    map_rows.sort(key=lambda x: x["image_id"])
    mapping = {row["image_id"]: row["group_id"] for row in map_rows}
    retained_broken = [e for e in ordered if e["union"] == "yes" and mapping[e["image_id_a"]] != mapping[e["image_id_b"]]]
    sizes = Counter(row["size"] for row in group_rows)
    large = [row for row in group_rows if row["size"] >= 8]
    mixed_plate = []
    for members in components.values():
        plates = sorted({by_id[image_id]["normalized_plate"] for image_id in members
                         if by_id[image_id]["normalized_plate"]})
        if len(plates) > 1:
            mixed_plate.append({"group_id": group_id(members), "size": len(members),
                                "plate_count": len(plates), "plates": plates})
    mixed_plate.sort(key=lambda x: x["group_id"])
    stats = {"nodes": len(metadata), "groups": len(group_rows),
             "size_distribution": dict(sorted(sizes.items())),
             "largest_group_size": max(sizes, default=0),
             "largest_group_ids": sorted(row["group_id"] for row in group_rows if row["size"] == max(sizes, default=0)),
             "large_component_threshold": 8, "large_components": large,
             "large_bridge_warnings": bridge_warnings,
             "mixed_plate_bridge_chains": mixed_plate,
             "edge_counts": {"|".join(key): count for key, count in sorted(Counter(
                 (e["edge_type"], e["status"], e["union"]) for e in ordered).items())},
             "duplicate_edge_records_collapsed": duplicate_evidence,
             "retained_edges_split": len(retained_broken)}
    return ordered, group_rows, map_rows, stats


def run(s4_dir: Path, s3_dir: Path, audit_dir: Path, output: Path) -> dict:
    for source in (s4_dir, s3_dir, audit_dir):
        if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents or output.resolve() in source.resolve().parents:
            raise ValueError("OUTPUT_OVERLAPS_INPUT")
    if output.exists():
        raise ValueError("OUTPUT_EXISTS")
    s4 = json.loads((s4_dir / "checks.json").read_text(encoding="utf-8"))
    s3 = json.loads((s3_dir / "checks.json").read_text(encoding="utf-8"))
    if (s4.get("snapshot_id") != SNAPSHOT or s3.get("snapshot_id") != SNAPSHOT or
            s4.get("status") != "PASS" or s3.get("status") != "PASS" or
            s4.get("gates") != {"G09": "PASS", "G10": "PASS"} or
            any(s3.get("gates", {}).get(g) != "PASS" for g in ("G06", "G07", "G08")) or
            s4.get("image_rows") != 37297):
        raise ValueError("INPUT_GATE_OR_SNAPSHOT_MISMATCH")
    input_paths = {"s4_metadata": s4_dir / "normalized_metadata.csv",
                   "s4_provenance": s4_dir / "provenance.json",
                   "s3_near": s3_dir / "near_edge_review.csv",
                   "audit_exact": audit_dir / "exact_duplicate_groups.csv",
                   "audit_near": audit_dir / "phash_candidate_pairs.csv",
                   "audit_repeated": audit_dir / "repeated_plate_groups.csv"}
    hashes = {name: sha(path) for name, path in input_paths.items()}
    if (hashes["s4_metadata"] != s4["output_sha256"].get("normalized_metadata.csv") or
            hashes["s4_provenance"] != s4["output_sha256"].get("provenance.json") or
            hashes["s3_near"] != s3["output_sha256"].get("near_edge_review.csv") or
            hashes["audit_exact"] != s3["input_audit_sha256"].get("exact_duplicate_groups.csv") or
            hashes["audit_near"] != s3["additional_audit_sha256"].get("phash_candidate_pairs.csv")):
        raise ValueError("INPUT_HASH_MISMATCH")
    provenance_s4 = json.loads(input_paths["s4_provenance"].read_text(encoding="utf-8"))
    if provenance_s4.get("snapshot_id") != SNAPSHOT or provenance_s4.get("schema_version") != "vnlp-normalized-metadata/1":
        raise ValueError("S4_PROVENANCE_MISMATCH")
    metadata = rows(input_paths["s4_metadata"], {"image_id", "snapshot_id", "relative_path", "source_sha256",
                                                  "content_id", "normalized_plate", "plate_validation_status", "include_status"})
    near = rows(input_paths["s3_near"], {"group_id", "image_id_a", "image_id_b", "path_a", "path_b",
                                               "hamming_distance", "status", "evidence_ref"})
    exact_rows = rows(input_paths["audit_exact"], {"group_id", "sha256", "member_path"})
    exact = {r["member_path"]: (r["sha256"], r["group_id"]) for r in exact_rows}
    if len(exact) != len(exact_rows):
        raise ValueError("AUDIT_EXACT_DUPLICATE_PATH")
    by_path = {r["relative_path"]: r for r in metadata}
    if len(by_path) != len(metadata) or any(path not in by_path or by_path[path]["source_sha256"] != digest
                                            for path, (digest, _) in exact.items()):
        raise ValueError("AUDIT_EXACT_S4_MISMATCH")
    repeated_rows = rows(input_paths["audit_repeated"], {"plate_normalized", "member_path"})
    repeated = {r["member_path"]: r["plate_normalized"] for r in repeated_rows}
    if len(repeated) != len(repeated_rows):
        raise ValueError("AUDIT_REPEATED_DUPLICATE_PATH")
    wanted = {tuple(sorted((r["path_a"], r["path_b"]))) for r in near}
    phash = {}
    for r in rows(input_paths["audit_near"], {"path_a", "path_b", "hamming_distance", "same_plate", "exact_duplicate"}):
        pair = tuple(sorted((r["path_a"], r["path_b"])))
        if pair in wanted:
            if pair in phash or r["same_plate"] != "True" or r["exact_duplicate"] != "False":
                raise ValueError("AUDIT_NEAR_PAIR_INVALID")
            phash[pair] = (r["hamming_distance"], r["same_plate"])
    if len(phash) != len(wanted):
        raise ValueError("S3_NEAR_AUDIT_PAIR_MISSING")
    edges, groups, mapping, stats = build(metadata, near, phash, exact, repeated)
    if (len(metadata) != 37297 or len(mapping) != 37297 or len({r["image_id"] for r in mapping}) != 37297 or
            sum(r["size"] for r in groups) != 37297 or stats["retained_edges_split"] or
            Counter(r["include_status"] for r in mapping) != s4["include_status_counts"]):
        raise ValueError("G11_FAIL")
    if any(not all(edge[field] for field in EDGE_FIELDS) for edge in edges) or any(
            edge["edge_type"] == "same_capture_sequence" for edge in edges):
        raise ValueError("G12_FAIL")
    policy = {"graph_policy_version": POLICY_VERSION, "snapshot_id": SNAPSHOT,
              "node_grain": "one S4 image_id including quarantined and excluded",
              "same_bytes": "source_sha256/content_id equality, all include statuses; confirmed",
              "same_plate": "same nonempty S4 normalized_plate; verified or structure_valid_unverified only; union conservatively even if excluded; structural matches are candidate, not vehicle identity proof",
              "near_variant": "S3 reviewed pair with audit pHash Hamming <=12, different source SHA, and matching S4 normalized_plate with both statuses verified or structure_valid_unverified; candidate union conservatively; rejected edges never union",
              "same_capture_sequence": "disabled: three filename tokens have no verified capture semantics",
              "deduplication": "one edge per sorted endpoint pair and type; duplicate identical evidence collapsed; conflicting evidence fails closed; same bytes and same plate can coexist",
              "group_id_schema": "SHA256 of 8-byte big-endian length-prefixed UTF-8 policy version followed by each sorted image_id",
              "large_component_threshold": 8,
              "bridge_warning": "any retained edge joining components to size >=8; mixed normalized plates in one component are also reported; connected endpoints need not resemble each other"}
    payload = {"leakage_edges.csv": csv_bytes(edges, EDGE_FIELDS),
               "groups.csv": csv_bytes(groups, ("group_id", "size", "first_image_id", "accepted", "quarantined", "excluded", "graph_policy_version")),
               "image_group_map.csv": csv_bytes(mapping, ("image_id", "group_id", "include_status", "graph_policy_version")),
               "graph_policy.json": json_bytes(policy)}
    provenance = {"schema_version": "vnlp-leakage-graph/1", "snapshot_id": SNAPSHOT,
                  "graph_policy_version": POLICY_VERSION, "graph_policy_sha256": hashlib.sha256(payload["graph_policy.json"]).hexdigest(),
                  "group_id_schema": policy["group_id_schema"], "inputs_sha256": hashes,
                  "input_checks_sha256": {"s4": sha(s4_dir / "checks.json"), "s3": sha(s3_dir / "checks.json")},
                  "code_sha256": sha(Path(__file__)), "python": os.sys.version.split()[0],
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "source_image_hash_scope": "none; metadata and audit CSV only"}
    payload["provenance.json"] = json_bytes(provenance)
    checks = {"step": "S5-build-leakage-graph", "status": "PASS", "snapshot_id": SNAPSHOT,
              "gates": {"G11": "PASS", "G12": "PASS"}, **stats,
              "output_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in payload.items()}}
    payload["checks.json"] = json_bytes(checks)
    payload["run.jsonl"] = json_bytes({"event": "published", "step": checks["step"],
                                       "snapshot_id": SNAPSHOT, "gates": checks["gates"],
                                       "nodes": stats["nodes"], "groups": stats["groups"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vnlp-s5-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for name, content in payload.items():
            (stage / name).write_bytes(content)
        if output.exists():
            raise ValueError("OUTPUT_EXISTS")
        os.rename(stage, output)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("s4", "s3", "audit", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    checks = run(args.s4, args.s3, args.audit, args.output)
    print(json.dumps({"gates": checks["gates"], "nodes": checks["nodes"],
                      "groups": checks["groups"], "largest_group_size": checks["largest_group_size"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
