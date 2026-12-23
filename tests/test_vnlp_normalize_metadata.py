"""S4 contract checks, using only generated metadata and tiny images."""

import io

import pytest
from PIL import Image, ImageOps

from scripts import vnlp_normalize_metadata as s4


@pytest.mark.parametrize("raw, expected, rules", [
    (" 36a-12.345\t", "36A12345", ["strip", "upper", "remove_listed_separators"]),
    ("36A12345", "36A12345", []),
    ("e\u0301", "É", ["nfc", "upper"]),
    ("36A/12345", "36A/12345", []),
])
def test_normalize(raw, expected, rules):
    normalized, steps = s4.normalize(raw)
    assert normalized == expected
    assert [step["rule"] for step in steps] == rules
    if steps:
        assert steps[0]["before"] == raw
        assert steps[-1]["after"] == expected


def records(raw="36a12345", proposal="", decision_id="", rule_codes="", status="not_in_review_queue"):
    source = {"image_id": "id", "snapshot_id": s4.SNAPSHOT, "relative_path": "one_row/a.jpg",
              "source_sha256": "a" * 64, "content_id": "a" * 64, "raw_plate": raw,
              "x1": "2", "y1": "3", "x2": "9", "y2": "8", "width": "12", "height": "10"}
    before = proposal if proposal and status == "corrected_in_derived" else raw
    s3 = {"image_id": "id", "snapshot_id": s4.SNAPSHOT, "relative_path": "one_row/a.jpg",
          "source_sha256": "a" * 64, "raw_plate": raw, "review_proposed_plate": proposal,
          "plate_before_text_rules": before, "derived_plate": before.upper(),
          "plate_text_rule_codes": rule_codes, "raw_bbox_xyxy": "2,3,9,8",
          "review_proposed_bbox_xyxy": "", "derived_bbox_xyxy": "2,3,9,8",
          "review_status": status, "include_status": "accepted_for_next_stage",
          "decision_id": decision_id, "reviewer": "R" if decision_id else "",
          "reviewed_at_utc": "2026-09-26T00:00:00Z" if decision_id else ""}
    decision = None
    evidence = {}
    if decision_id:
        decision = {"decision_id": decision_id, "proposed_plate": proposal,
                    "proposed_bbox_xyxy": "", "status": status, "reviewer": "R",
                    "reviewed_at_utc": "2026-09-26T00:00:00Z", "source_sha256": "a" * 64,
                    "evidence_image": "review/image.jpg", "evidence_crop": "review/crop.jpg",
                    "evidence_overlay": "review/overlay.jpg"}
        evidence = {name: "b" * 64 for name in
                    ("review/image.jpg", "review/crop.jpg", "review/overlay.jpg")}
    return s3, source, decision, evidence


def test_status_and_idempotence():
    s3, source, decision, evidence = records()
    row = s4.metadata_row(s3, source, decision, None, evidence)
    assert row["raw_plate"] == "36a12345"
    assert row["normalized_plate"] == "36A12345"
    assert row["plate_validation_status"] == "structure_valid_unverified"
    assert s4.normalize(row["normalized_plate"])[0] == row["normalized_plate"]


@pytest.mark.parametrize("raw", ["36O12345", "36I12345", "36012345", "36112345",
                                 "36A/12345", "36A1234?", "B36A12345"])
def test_ambiguous_or_invalid_quarantined(raw):
    s3, source, decision, evidence = records(raw)
    row = s4.metadata_row(s3, source, decision, None, evidence)
    assert row["plate_validation_status"] == "needs_review"
    assert row["include_status"] == "quarantined_s4_plate_review"
    assert row["reason_codes"]


def test_reviewer_correction_requires_decision():
    s3, source, decision, evidence = records("36A1234", "36A12345", "S3-id", status="corrected_in_derived")
    assert s4.metadata_row(s3, source, decision, None, evidence)["plate_validation_status"] == "verified"
    with pytest.raises(ValueError, match="UNLINKED_S3_CHANGE"):
        s4.metadata_row(s3, source, None, None, evidence)


def test_specific_reviewer_correction_resolves_ambiguous_letter():
    s3, source, decision, evidence = records("36012345", "36O12345", "S3-id",
                                            status="corrected_in_derived")
    row = s4.metadata_row(s3, source, decision, None, evidence)
    assert row["plate_validation_status"] == "verified"
    assert row["normalized_plate"] == "36O12345"


def test_s3_prefix_exception_needs_evidence_and_is_not_general_rule():
    s3, source, decision, evidence = records("B36A12345", "B36A12345", "S3-id",
                                            "remove_leading_letters", "corrected_in_derived")
    s3["derived_plate"] = "36A12345"
    row = s4.metadata_row(s3, source, decision, None, evidence)
    assert row["normalized_plate"] == "36A12345"
    assert "s3_remove_leading_letters_decision_only" in row["transformation_rule_codes"]
    with pytest.raises(ValueError, match="UNLINKED_S3_CHANGE"):
        s4.metadata_row(s3, source, None, None, evidence)


@pytest.mark.parametrize("exif", [1, 3, 6, 8])
def test_exif_affine_maps_asymmetric_four_corner_bbox(exif):
    image = Image.new("RGB", (11, 7))
    image.putpixel((2, 1), (255, 0, 0))
    image.putpixel((8, 5), (0, 255, 0))
    metadata = Image.Exif()
    metadata[274] = exif
    memory = io.BytesIO()
    image.save(memory, format="JPEG", exif=metadata)
    memory.seek(0)
    with Image.open(memory) as loaded:
        expected_size = ImageOps.exif_transpose(loaded).size
    affine, new_size = s4.orientation_affine(exif, 11, 7)
    assert new_size == expected_size
    box = (1, 2, 7, 5)
    mapped = s4.transform_bbox(box, affine)
    assert mapped == {1: (1, 2, 7, 5), 3: (4, 2, 10, 5),
                      6: (2, 1, 5, 7), 8: (2, 4, 5, 10)}[exif]
    corners = ((1, 2), (7, 2), (1, 5), (7, 5))
    a, b, c, d, e, f = affine
    points = [(a * x + b * y + c, d * x + e * y + f) for x, y in corners]
    assert mapped == (min(x for x, _ in points), min(y for _, y in points),
                      max(x for x, _ in points), max(y for _, y in points))
    assert s4.bbox(",".join(map(str, mapped)), *new_size) == mapped
