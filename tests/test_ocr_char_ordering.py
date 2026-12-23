"""CPU fixtures for geometry, cache integrity, and corpus metric accounting."""

import copy
import csv
import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebooks.ocr_char.common import ALPHABET
from notebooks.ocr_char.evaluation import compare_predictions, edit_counts, evaluate_cache
from notebooks.ocr_char.ordering import order_detections, stable_nms


def detection(identity, char, x, y, confidence=.9, width=4, box_height=4):
    return {"detection_id": identity, "bbox_xyxy_native": [x, y, x + width, y + box_height],
            "class_id": ALPHABET.index(char), "character": char, "confidence": confidence}


def record(identity, text, layout="unknown", **kwargs):
    return {"image_id": identity, "text": text, "height": 100, "width": 100,
            "group_id": identity, "layout": layout, "annotation_status": "accepted", **kwargs}


def test_two_rows_offset_x_and_unicode():
    boxes = [detection("b", "D", 70, 10), detection("a", "Đ", 50, 10),
             detection("d", "2", 30, 60), detection("c", "1", 10, 60)]
    before = copy.deepcopy(boxes)
    assert order_detections(boxes, 100, "C0")["prediction"] == "12ĐD"
    for arm in ("C1", "C2"):
        result = order_detections(boxes, 100, arm)
        assert result["prediction"] == "ĐD12"
        assert result["row_assignment"] == {"a": 0, "b": 0, "c": 1, "d": 1}
        assert result["method_used"] == arm
    assert boxes == before


@pytest.mark.parametrize("arm", ["C0", "C1", "C2"])
def test_empty_singleton_and_native_height(arm):
    empty = order_detections([], 100, arm)
    assert empty["prediction"] == "" and empty["status"] == "no_detection"
    one = order_detections([detection("only", "Đ", 0, 0)], 100, arm)
    assert one["prediction"] == "Đ" and one["status"] == "insufficient_geometry"
    assert one["row_assignment"] == {"only": None}
    with pytest.raises(ValueError, match="height"):
        order_detections([], 0, arm)
    with pytest.raises(ValueError, match="native image height"):
        order_detections([detection("only", "A", 0, 98)], 100, arm)


def test_single_row_never_forced_to_two():
    boxes = [detection(str(i), str(i), i * 10, 20 + (i % 2)) for i in range(5)]
    for arm in ("C1", "C2"):
        result = order_detections(boxes[::-1], 100, arm)
        assert result["prediction"] == "01234"
        assert set(result["row_assignment"].values()) == {0}


def test_noise_fallback_retains_all_and_singleton_row():
    boxes = [detection("top", "A", 40, 10), detection("lower1", "1", 10, 60), detection("lower2", "2", 30, 60)]
    result = order_detections(boxes, 100)
    assert result["prediction"] == "A12"
    assert result["cluster_labels"]["top"] == -1
    assert result["fallback_reason"] == "dbscan_noise"
    assert result["method_used"] == "C1"
    assert set(result["ordered_detection_ids"]) == {d["detection_id"] for d in boxes}
    assert len(result["ordered_detection_ids"]) == len(boxes)


def test_bridge_span_gate_falls_back_without_losing_boxes():
    boxes = [detection(str(i), str(i), 50 - i * 5, i * 10) for i in range(6)]
    result = order_detections(boxes, 100, eps=.11)
    assert set(result["cluster_labels"].values()) == {0}
    assert result["status"] == "ambiguous_geometry"
    assert result["method_used"] == "C0"
    assert "dbscan_row_span_exceeded" in result["fallback_reason"]
    assert result["prediction"] == "543210"
    assert sorted(result["ordered_detection_ids"]) == sorted(d["detection_id"] for d in boxes)


def test_three_clusters_fall_back_to_all_boxes():
    boxes = [detection(str(i), str(i), i * 10, y) for i, y in enumerate([0, 1, 40, 41, 80, 81])]
    result = order_detections(boxes, 100)
    assert len(set(result["cluster_labels"].values())) == 3
    assert "dbscan_cluster_count_3" in result["fallback_reason"]
    assert result["status"] == "ambiguous_geometry"
    assert len(result["prediction"]) == 6


def test_close_dbscan_groups_fail_gap_gate_and_rule_accepts_single_row():
    boxes = [detection(str(i), str(i), i * 10, y) for i, y in enumerate([10, 11, 18, 19])]
    result = order_detections(boxes, 100, eps=.02)
    assert result["fallback_reason"] == "dbscan_row_gap_too_small"
    assert result["method_used"] == "C1"
    assert set(result["row_assignment"].values()) == {0}


def test_exact_span_and_gap_boundaries_use_native_geometry():
    # Binary floating subtraction of .30 - .20 can be below .10; native
    # coordinate differences keep the C1/C2 gate boundaries consistent.
    boxes = [detection("a", "A", 10, 18), detection("b", "B", 20, 18),
             detection("c", "C", 10, 28), detection("d", "D", 20, 28)]
    for arm in ("C1", "C2"):
        result = order_detections(boxes, 100, arm)
        assert set(result["row_assignment"].values()) == {0, 1}
        assert result["method_used"] == arm


def test_permutations_and_shared_border_are_deterministic():
    # Density-connected bridge and ties exercise canonical DBSCAN inputs.
    boxes = [detection("d", "D", 10, 20), detection("c", "C", 10, 20),
             detection("b", "B", 30, 25), detection("a", "A", 40, 30)]
    reference = order_detections(boxes, 100, eps=.06)
    for permutation in itertools.permutations(boxes):
        assert order_detections(permutation, 100, eps=.06) == reference
    assert reference["prediction"].startswith("CD")


def test_nms_class_agnostic_ties_confidence_boundary_and_identity():
    d = detection("d", "Đ", 10, 10, .8)
    a = detection("a", "A", 10, 10, .8)
    a_tie = detection("a2", "A", 10, 10, .8)
    keep_threshold = detection("threshold", "1", 50, 10, .25)
    rejected = detection("low", "2", 70, 10, .249)
    boxes = [d, a, a_tie, keep_threshold, rejected]
    original = copy.deepcopy(boxes)
    for permutation in itertools.permutations(boxes):
        kept = stable_nms(permutation)
        assert [item["detection_id"] for item in kept] == ["a", "threshold"]
        assert kept[0] is a
    assert boxes == original
    # Strict > policy preserves fully overlapping detections at threshold 1.
    assert len(stable_nms([d, a], iou=1)) == 2


@pytest.mark.parametrize("changes", [
    {"class_id": 18, "character": "D"}, {"class_id": True},
    {"confidence": float("nan")}, {"confidence": 1.01},
    {"bbox_xyxy_native": [0, 0, float("inf"), 5]},
    {"bbox_xyxy_native": [-1, 0, 5, 5]}, {"bbox_xyxy_native": [0, 0, 0, 5]},
    {"detection_id": ""},
])
def test_invalid_detection_rejected_before_nms_and_order(changes):
    bad = {**detection("bad", "A", 0, 0), **changes}
    with pytest.raises(ValueError):
        stable_nms([bad])
    with pytest.raises(ValueError):
        order_detections([bad], 100)


def test_duplicate_identity_is_not_silently_suppressed():
    box = detection("same", "A", 0, 0)
    with pytest.raises(ValueError, match="unique"):
        stable_nms([box, box])
    with pytest.raises(ValueError, match="unique"):
        order_detections([box, box], 100)


@pytest.mark.parametrize("gt,pred,expected", [
    ("ĐD", "DD", {"edit_distance": 1, "substitutions": 1, "insertions": 0, "deletions": 0}),
    ("ABC", "", {"edit_distance": 3, "substitutions": 0, "insertions": 0, "deletions": 3}),
    ("", "ABC", {"edit_distance": 3, "substitutions": 0, "insertions": 3, "deletions": 0}),
    ("AB", "BA", {"edit_distance": 2, "substitutions": 2, "insertions": 0, "deletions": 0}),
])
def test_edit_alignment_counts(gt, pred, expected):
    assert edit_counts(gt, pred) == expected


def test_corpus_denominator_failures_unknown_and_artifacts(tmp_path):
    records = [record("correct", "Đ", "one_row"), record("miss", "12", "two_rows"),
               record("failure", "ABC", inference_error="decoder failed"), record("extra", "A")]
    cache = {"correct": [detection("a", "Đ", 5, 5)], "miss": [], "failure": [],
             "extra": [detection("a", "A", 5, 5), detection("b", "B", 15, 5)]}
    original = copy.deepcopy(cache)
    summary = evaluate_cache(records, cache, tmp_path)
    assert cache == original
    for arm in ("C0", "C1", "C2"):
        metric = summary["arms"][arm]
        assert metric["total"] == 4 and metric["correct"] == 1
        assert metric["exact_accuracy"] == .25
        assert metric["cer"] == pytest.approx(6 / 7)
        assert metric["total_gt_characters"] == 7
        assert metric["deletions"] == 5 and metric["insertions"] == 1
        assert metric["no_detection_count"] == 2
        assert metric["inference_error_count"] == 1
        assert metric["layouts"]["unknown"]["total"] == 2
        # A singleton does not confidently establish a row count.
        assert metric["row_count"] == {"support": 2, "correct": 0, "accuracy": 0}
        with (tmp_path / f"predictions-validation-{arm}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 4 and rows[2]["status"] == "inference_error"
        assert {row["cache_hash"] for row in rows} == {summary["cache_hash"]}
    assert summary["layout_support"] == {"one_row": 1, "two_rows": 1, "unknown": 2}
    assert json.loads((tmp_path / "validation-summary.json").read_text(encoding="utf-8")) == summary
    for name in ("figures/ocr-accuracy.png", "figures/cer.png", "results.md"):
        assert (tmp_path / name).is_file()


def test_corpus_cer_is_not_mean_per_image_or_normalized_edit_distance(tmp_path):
    records = [record("short", "1"), record("long", "123456789")]
    cache = {"short": [detection(str(i), "1", i * 5, 5) for i in range(4)], "long": []}
    summary = evaluate_cache(records, cache, tmp_path)
    assert summary["arms"]["C2"]["cer"] == pytest.approx(12 / 10)


def test_draft_layout_requires_explicit_human_verification(tmp_path):
    records = [record("draft", "1", "two_rows", annotation_status="draft"),
               record("review", "2", "two_rows", annotation_status="needs_review"),
               record("human", "3", "one_row", annotation_status="draft", layout_verification="human_confirmed"),
               record("generic", "4", "two_rows", annotation_status="draft", layout_verification="verified")]
    cache = {r["image_id"]: [] for r in records}
    summary = evaluate_cache(records, cache, tmp_path)
    assert summary["layout_support"] == {"one_row": 1, "two_rows": 0, "unknown": 3}
    for arm in ("C0", "C1", "C2"):
        metric = summary["arms"][arm]
        assert metric["total"] == 4 and metric["cer"] == 1
        assert metric["row_count"]["support"] == 1
        assert metric["layouts"]["unknown"]["total"] == 3


@pytest.mark.parametrize("records,cache", [
    ([record("a", "1")], {}), ([record("a", "1")], {"a": [], "extra": []}),
    ([record("a", "1"), record("a", "1")], {"a": []}),
])
def test_exact_cohort_ids_required(records, cache, tmp_path):
    with pytest.raises(ValueError):
        evaluate_cache(records, cache, tmp_path)


def test_paired_improvement_and_actual_crop_overlay(tmp_path):
    from PIL import Image
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (100, 100), "white").save(root / "crop.png")
    records = [record("rows", "A12", "two_rows", image="crop.png")]
    cache = {"rows": [detection("a", "A", 50, 10), detection("b", "1", 10, 60), detection("c", "2", 30, 60)]}
    # C1 and C2 agree and improve on sort-x; select the actual improved crop.
    summary = evaluate_cache(records, cache, tmp_path / "out", root=root)
    assert summary["paired"]["C0_vs_C2"]["left_wrong_right_correct"] == ["rows"]
    assert len(summary["case_studies"]) == 1
    assert summary["arms"]["C2"]["fallback_count"] == 1
    # Deliberate wrong GT is only an evaluator fixture, never ordering input.
    records[0]["text"] = "B12"
    summary = evaluate_cache(records, cache, tmp_path / "out", root=root)
    assert summary["case_studies"] == [{"image_id": "rows", "figure": "figures/case-000.png"}]
    assert (tmp_path / "out/figures/case-000.png").is_file()


def test_compare_predictions_requires_complete_matching_cohort(tmp_path):
    path = tmp_path / "baseline.csv"
    path.write_text("image_id,prediction,ground_truth\na,Đ,Đ\nb,,12\n", encoding="utf-8")
    records = [record("a", "Đ"), record("b", "12")]
    summary = compare_predictions(records, path)
    assert summary["correct"] == 1 and summary["total"] == 2
    assert summary["cer"] == pytest.approx(2 / 3)
    path.write_text("image_id,prediction\na,Đ\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every cohort"):
        compare_predictions(records, path)
