"""Small graph fixture for S5 leakage decisions and deterministic IDs."""

import random

from scripts import vnlp_build_leakage_graph as s5


def fixture():
    metadata = []
    for plate, prefix in (("36A12345", "a"), ("36B12345", "b")):
        for index in range(1, 5):
            image_id = f"{prefix}{index}"
            digest = "shared" if image_id in {"a4", "b1"} else image_id
            metadata.append({"image_id": image_id, "snapshot_id": s5.SNAPSHOT,
                             "relative_path": f"folder/{image_id}.jpg", "source_sha256": digest,
                             "content_id": digest, "normalized_plate": plate,
                             "plate_validation_status": "structure_valid_unverified",
                             "include_status": "accepted_for_next_stage"})
    for image_id in ("n1", "n2"):
        metadata.append({"image_id": image_id, "snapshot_id": s5.SNAPSHOT,
                         "relative_path": f"folder/{image_id}.jpg", "source_sha256": image_id,
                         "content_id": image_id, "normalized_plate": "36C12345",
                         "plate_validation_status": "needs_review",
                         "include_status": "quarantined_s4_plate_review"})
    near = [
        {"group_id": "ND1", "image_id_a": "a2", "image_id_b": "a3",
         "path_a": "folder/a2.jpg", "path_b": "folder/a3.jpg", "hamming_distance": "8",
         "status": "candidate", "evidence_ref": "pair-a"},
        {"group_id": "ND2", "image_id_a": "n1", "image_id_b": "n2",
         "path_a": "folder/n1.jpg", "path_b": "folder/n2.jpg", "hamming_distance": "10",
         "status": "rejected", "evidence_ref": "pair-n"},
    ]
    phash = {("folder/a2.jpg", "folder/a3.jpg"): ("8", "True"),
             ("folder/n1.jpg", "folder/n2.jpg"): ("10", "True")}
    exact = {"folder/a4.jpg": ("shared", "EX1"),
             "folder/b1.jpg": ("shared", "EX1")}
    return metadata, near, phash, exact


def test_graph_fixture_shuffle_and_policy():
    metadata, near, phash, exact = fixture()
    edges, groups, mapping, stats = s5.build(metadata, near, phash, exact, {})
    by_id = {row["image_id"]: row["group_id"] for row in mapping}
    assert len(mapping) == len(metadata) == len(by_id)
    assert len({by_id[f"a{i}"] for i in range(1, 5)} | {by_id[f"b{i}"] for i in range(1, 5)}) == 1
    assert by_id["n1"] != by_id["n2"]
    assert all(row["include_status"] == "quarantined_s4_plate_review" for row in mapping if row["image_id"].startswith("n"))
    assert any(edge["edge_type"] == "same_bytes" and edge["union"] == "yes" for edge in edges)
    assert any(edge["edge_type"] == "near_variant" and edge["status"] == "candidate" and edge["union"] == "yes" for edge in edges)
    assert any(edge["edge_type"] == "near_variant" and edge["status"] == "rejected" and edge["union"] == "no" for edge in edges)
    assert stats["largest_group_size"] == 8
    assert stats["large_bridge_warnings"]
    assert stats["mixed_plate_bridge_chains"]
    random.Random(42).shuffle(metadata)
    random.Random(42).shuffle(near)
    edges2, groups2, mapping2, stats2 = s5.build(metadata, near, phash, exact, {})
    assert (edges2, groups2, mapping2, stats2) == (edges, groups, mapping, stats)


def test_group_id_encoding_has_no_separator_ambiguity():
    assert s5.group_id(["ab", "c"]) != s5.group_id(["a", "bc"])
