"""S7 fault injection, with hand-written labels; never import the exporter."""

import hashlib
from decimal import Decimal

import pytest
from PIL import Image

from scripts import vnlp_validate_derived_dataset as s7


@pytest.fixture
def dataset(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    image_id = "a" * 64
    image = tmp_path / "images" / f"{image_id}.jpg"
    label = tmp_path / "labels" / f"{image_id}.txt"
    Image.new("RGB", (100, 80), "white").save(image)
    label.write_text("0 0.5000000000 0.5000000000 0.6000000000 0.5000000000\n")
    metadata = dict(image_id=image_id, width="100", height="80",
                    approved_bbox_xyxy="20,20,80,60", source_sha256=s7.sha(image),
                    include_status=s7.ACCEPT, decision_id="decision-a", review_status="approved",
                    plate_validation_status="verified", orientation_transform=s7.IDENTITY)
    record = metadata | dict(group_id="b" * 64, image=f"images/{image_id}.jpg",
                            label=f"labels/{image_id}.txt", image_sha256=s7.sha(image),
                            image_bytes=str(image.stat().st_size), label_sha256=s7.sha(label))
    return tmp_path, metadata, record, image, label


def validate_fixture(dataset):
    root, metadata, record, _, _ = dataset
    report = s7.Report()
    s7.validate_exports(root, [record], [], {metadata["image_id"]: metadata},
                        {metadata["image_id"]: {"group_id": "b" * 64}}, report)
    return report


def test_clean_pair_decodes_and_hashes(dataset):
    report = validate_fixture(dataset)
    assert not report.errors
    assert report.stats["images_decoded"] == 1
    assert report.stats["images_rehashed"] == report.stats["labels_rehashed"] == 1


@pytest.mark.parametrize("fault,code", [
    ("image_byte", "IMAGE_HASH_MISMATCH"), ("label_byte", "LABEL_HASH_MISMATCH"),
    ("missing_label", "MISSING_FILE"), ("extra", "EXTRA_FILE"),
    ("class", "LABEL_CLASS"), ("nan", "LABEL_NONFINITE"),
    ("bounds", "LABEL_RANGE"), ("round_trip", "BBOX_ROUND_TRIP"),
    ("escape", "PATH_ESCAPE"), ("group", "GROUP_JOIN_MISMATCH"),
    ("geometry", "EDGE_SERIALIZATION_MISMATCH"), ("decode", "IMAGE_DECODE_FAILED"),
])
def test_injected_export_fault_fails(dataset, fault, code):
    root, _, record, image, label = dataset
    if fault == "image_byte":
        image.write_bytes(image.read_bytes() + b"corruption")
    elif fault == "label_byte":
        label.write_bytes(label.read_bytes() + b" ")
    elif fault == "missing_label":
        label.unlink()
    elif fault == "extra":
        (root / "images" / "unexpected.bin").write_bytes(b"extra")
    elif fault == "escape":
        record["label"] = "../outside.txt"
    elif fault == "group":
        record["group_id"] = "c" * 64
    elif fault == "decode":
        image.write_bytes(b"not a JPEG")
    else:
        labels = {"class": "1 .5 .5 .6 .5\n", "nan": "0 NaN .5 .6 .5\n",
                  "bounds": "0 .9 .5 .6 .5\n", "round_trip": "0 .6 .5 .6 .5\n",
                  "geometry": "0 .5001000000 .5000000000 .6000000000 .5000000000\n"}
        label.write_text(labels[fault])
        record["label_sha256"] = hashlib.sha256(label.read_bytes()).hexdigest()
    report = validate_fixture(dataset)
    assert code in {e["reason_code"] for e in report.errors}
    assert report.status == "FAIL"


@pytest.mark.parametrize("text,code", [
    ("0 .5 .5 .2 .2\n\n", "LABEL_LINES"), ("0 .5 .5 .2\n", "LABEL_FIELDS"),
    ("0 .5 .5 Infinity .2\n", "LABEL_NONFINITE"), ("0 .5 .5 0 .2\n", "LABEL_RANGE"),
    ("0 1e99999999999999999 .5 .2 .2\n", "LABEL_RANGE"),
])
def test_parser_rejects_malformed(text, code):
    with pytest.raises(ValueError, match=code):
        s7.inspect_label(text, (40, 40, 60, 60), 100, 100)


def test_exact_edge_inward_quantum_is_allowed_but_extra_clipping_is_not():
    box = (64, 229, 480, 302)
    text = "0 0.5666666667 0.4148437500 0.8666666666 0.1140625000\n"
    error, adjusted = s7.inspect_label(text, box, 480, 640)
    assert error <= Decimal("0.00000005")
    assert adjusted == 1
    with pytest.raises(ValueError, match="EDGE_SERIALIZATION_MISMATCH"):
        s7.inspect_label(text.replace("0.8666666666", "0.8666666665"), box, 480, 640)


@pytest.mark.parametrize("path", ["../a", "images/../../a", "C:/a", "images\\a", "/a", "images/./a", "images/a:stream"])
def test_path_escape(path, tmp_path):
    with pytest.raises(ValueError, match="PATH_ESCAPE"):
        s7.safe_path(tmp_path, path)


def test_snapshot_and_policy_faults():
    report = s7.Report()
    s7.check_snapshot({"snapshot_id": "wrong"}, s7.SNAPSHOT, report, "fixture")
    s7.check_policy({"graph_policy_version": "wrong"}, report)
    assert {e["reason_code"] for e in report.errors} == {"SNAPSHOT_MISMATCH", "GRAPH_POLICY_MISMATCH"}


def test_unresolved_duplicate_fails():
    rows = [{"image_id": c * 64, "source_sha256": "d" * 64,
             "include_status": s7.ACCEPT, "review_status": "pending_review", "decision_id": ""}
            for c in "ab"]
    report = s7.Report()
    s7.validate_duplicates(rows, {}, report)
    assert "DUPLICATE_UNRESOLVED" in {e["reason_code"] for e in report.errors}


def test_hash_verification_reads_bytes(tmp_path):
    file = tmp_path / "input.json"
    file.write_bytes(b"original")
    expected = s7.sha(file)
    file.write_bytes(b"modified")
    report = s7.Report()
    report.verify(file, expected, "lineage")
    assert report.status == "FAIL"
    assert report.errors[0]["reason_code"] == "LINEAGE_HASH_MISMATCH"


@pytest.fixture
def overlay_dataset(tmp_path):
    root = tmp_path / "s6-published"
    (root / "overlay_review").mkdir(parents=True)
    metadata, items = {}, []
    for letter in "ab":
        image_id = letter * 64
        metadata[image_id] = dict(relative_path=f"one_row/{letter}.jpg", include_status=s7.ACCEPT,
                                  review_status="approved", raw_bbox_xyxy="20,20,80,60",
                                  approved_bbox_xyxy="21,20,80,60" if letter == "a" else "20,20,80,60",
                                  orientation_transform=s7.IDENTITY, width="100", height="80")
        file = root / "overlay_review" / f"{image_id}.jpg"
        Image.new("RGB", (100, 80)).save(file)
        items.append(dict(image_id=image_id, overlay=f"overlay_review/{image_id}.jpg",
                          overlay_sha256=s7.sha(file), bbox_corrected=letter == "a", orientation_corrected=False,
                          stratum=f"one_row|{s7.ACCEPT}|approved"))
    s7.write_json(root / "checks.json", {})
    s7.write_json(root / "provenance.json", {"created_at_utc": "2026-09-27T00:00:00+00:00"})
    s7.write_json(root / "overlay_evidence.json", dict(items=items, mandatory_corrected_cases=1,
                                                     sampled_images=2, seed=20260923, strata=1))
    s7.write_json(root / "overlay_signoff.json", dict(status="pending_manual_review",
                                                    evidence_sha256=s7.sha(root / "overlay_evidence.json")))
    s7.write_json(root / "overlay_review_attestation.json", dict(
        status="approved", reviewer="fixture reviewer", reviewer_statement="Reviewed every overlay; boxes correct.",
        scope="bbox visual review of all 2 S6 overlay images", schema_version="vnlp-s6-overlay-attestation/1",
        snapshot_id=s7.SNAPSHOT, dataset_version=root.name, reviewed_overlay_count=2,
        attested_at_utc="2026-09-27T01:00:00+00:00", checks_sha256=s7.sha(root / "checks.json"),
        overlay_evidence_sha256=s7.sha(root / "overlay_evidence.json")))
    return root, metadata


def test_later_approved_attestation_resolves_pending_signoff(overlay_dataset):
    root, metadata = overlay_dataset
    report = s7.Report()
    s7.validate_overlays(root, metadata, report)
    assert report.status == "PASS"
    assert report.overlay["status"] == "approved"
    assert report.overlay["mandatory_corrected_ids"] == ["a" * 64]


@pytest.mark.parametrize("fault,code", [
    ("missing_corrected", "OVERLAY_MANDATORY_MISSING"), ("hash", "LINEAGE_HASH_MISMATCH"),
    ("snapshot", "OVERLAY_SNAPSHOT_MISMATCH"), ("scope", "OVERLAY_ATTESTATION_INVALID"),
    ("reviewer", "OVERLAY_ATTESTATION_INVALID"), ("checks", "OVERLAY_CHECKS_HASH_MISMATCH"),
])
def test_overlay_attestation_faults(overlay_dataset, fault, code):
    root, metadata = overlay_dataset
    if fault == "hash":
        path = root / "overlay_review" / ("a" * 64 + ".jpg")
        path.write_bytes(path.read_bytes() + b"tampered")
    elif fault == "missing_corrected":
        evidence = s7.read_json(root / "overlay_evidence.json")
        evidence["items"] = evidence["items"][1:]
        evidence["sampled_images"] = 1
        s7.write_json(root / "overlay_evidence.json", evidence)
    else:
        attestation = s7.read_json(root / "overlay_review_attestation.json")
        key = {"snapshot": "snapshot_id", "scope": "scope", "reviewer": "reviewer", "checks": "checks_sha256"}[fault]
        attestation[key] = "" if fault == "reviewer" else "wrong"
        s7.write_json(root / "overlay_review_attestation.json", attestation)
    report = s7.Report()
    s7.validate_overlays(root, metadata, report)
    assert report.status == "FAIL"
    assert code in {e["reason_code"] for e in report.errors}


def test_retained_edge_cannot_split_groups():
    ids = ["a" * 64, "b" * 64]
    metadata = {i: dict(image_id=i, include_status=s7.ACCEPT, source_sha256="c" * 64) for i in ids}
    mapping = [dict(image_id=i, group_id=i, include_status=s7.ACCEPT, graph_policy_version=s7.GRAPH_POLICY) for i in ids]
    edges = [dict(image_id_a=ids[0], image_id_b=ids[1], edge_type="near_variant", union="yes",
                  status="candidate", graph_policy_version=s7.GRAPH_POLICY)]
    report = s7.Report()
    s7.validate_graph(metadata, mapping, edges, [], report)
    assert "RETAINED_EDGE_SPLIT" in {e["reason_code"] for e in report.errors}


def test_hardlink_is_rejected(dataset):
    root, _, _, image, _ = dataset
    link = root / "hardlink.jpg"
    link.hardlink_to(image)
    report = validate_fixture(dataset)
    assert "PATH_HARDLINK" in {e["reason_code"] for e in report.errors}


def test_failure_keeps_report_without_publishing_candidate(tmp_path, monkeypatch):
    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()
    s6 = base / (s7.SNAPSHOT + "-s6-v1")
    s6.mkdir()
    output = base / (s7.SNAPSHOT + "-s7-v1")

    def invalid_lineage(*args):
        raise ValueError("fixture invalid snapshot")

    monkeypatch.setattr(s7, "validate_lineage", invalid_lineage)
    result = s7.run(output, base, source, s6)
    assert result["status"] == "FAIL"
    assert result["gates"] == {"G17": "FAIL", "G18": "FAIL"}
    assert (output / "validation.json").is_file()
    assert not (output / "candidate.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        s7.run(output, base, source, s6)


def test_output_overlap_rejected(tmp_path):
    base = tmp_path / "source"
    base.mkdir()
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_INPUT"):
        s7.output_path(base / (s7.SNAPSHOT + "-s7-v1"), base, (base,))
