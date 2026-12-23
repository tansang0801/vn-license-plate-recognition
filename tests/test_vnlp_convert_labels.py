"""Small S6 contract fixtures; run before the full export."""

from decimal import Decimal

import pytest

from scripts import vnlp_convert_labels as s6


@pytest.mark.parametrize("box", [(0, 0, 1, 1), (5151, 3863, 5152, 3864),
                                  (0, 3863, 5152, 3864), (5151, 0, 5152, 3864)])
def test_edges_and_large_frame_round_trip(box):
    label = s6.make_label(box, 5152, 3864, 10)
    assert label.startswith("0 ")
    assert s6.inspect_label(label, box, 5152, 3864) <= Decimal("0.5")


@pytest.mark.parametrize("box", [(1, 1, 1, 2), (0, 2, 1, 2),
                                  (-1, 0, 2, 2), (0, 0, 5153, 2),
                                  (0, 0, float("nan"), 2)])
def test_invalid_bbox_is_rejected(box):
    with pytest.raises(ValueError, match="BBOX_"):
        s6.make_label(box, 5152, 3864, 10)


def test_rounding_and_missing_pair():
    box = (1, 1, 3, 3)
    assert s6.inspect_label(s6.make_label(box, 5152, 3864, 10), box, 5152, 3864) <= Decimal("0.5")
    with pytest.raises(ValueError, match="LABEL_"):
        s6.inspect_label("0 0.5 0.5 0.0 0.5\n", box, 5152, 3864)
    with pytest.raises(ValueError, match="PAIR_"):
        s6.check_pairs({"a.jpg"}, set())


def test_decimal_rounding_keeps_exact_frame_edge_in_range():
    box = (64, 229, 480, 302)
    label = s6.make_label(box, 480, 640, 10)
    assert s6.inspect_label(label, box, 480, 640) <= Decimal("0.5")


def test_status_and_group_fail_closed():
    with pytest.raises(ValueError, match="STATUS_"):
        s6.check_status({"s3_include_status": "excluded_reviewer_rejected",
                         "include_status": "accepted_for_next_stage"}, "accepted_for_next_stage")
    with pytest.raises(ValueError, match="GROUP_"):
        s6.check_group("a", {})


def test_source_drift(tmp_path):
    source = tmp_path / "source.jpg"
    target = tmp_path / "copy.jpg"
    source.write_bytes(b"source")
    with pytest.raises(ValueError, match="SOURCE_DRIFT"):
        s6.copy_checked(source, target, "0" * 64)
    assert not target.exists()
