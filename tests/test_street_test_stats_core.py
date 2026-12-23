from __future__ import annotations

import math
import unicodedata

import numpy as np
import pytest
from scipy.stats import wilcoxon

from scripts.street_test.stats_core import (
    SEED,
    N_BOOT,
    assert_no_nonfinite_numbers,
    cluster_bootstrap_single_and_diff,
    compare_app_profiles_holm_m3,
    compute_tier3_stratified_cis,
    exact_perm_wilcoxon_p,
    holm_adjust,
    match_detections_all_gt,
    paired_wilcoxon_and_sign_v2,
    score_gt_crop_ocr_diagnostic,
    score_profile_det_and_e2e,
)


def test_match_detections_all_gt_greedy_confidence_and_tie_break():
    assert SEED == 20261110 and N_BOOT == 2000
    gt_objects = [
        {"object_id": "g0", "class_id": 0, "bbox_xyxy": [0.0, 0.0, 100.0, 40.0]},
        {"object_id": "g1", "class_id": 0, "bbox_xyxy": [0.0, 0.0, 100.0, 40.0]},
        {"object_id": "g2", "class_id": 0, "bbox_xyxy": [200.0, 0.0, 300.0, 40.0]},
    ]
    preds = [
        # Lower conf pred0 overlaps g0/g1 at IoU 1.0, should wait for higher conf pred1
        ([0.0, 0.0, 100.0, 40.0], 0.60),
        # Higher conf pred1 overlaps g0 and g1 equally -> tie breaks to smaller gt_idx (0)
        ([0.0, 0.0, 100.0, 40.0], 0.90),
        # Exact boundary IoU == 0.50 on g2: box [200,0,250,40] has inter=2000, union=4000 -> 0.50
        ([200.0, 0.0, 250.0, 40.0], 0.50),
        # Below threshold IoU < 0.50 -> FP
        ([400.0, 0.0, 450.0, 40.0], 0.95),
    ]
    m = match_detections_all_gt(preds, gt_objects, iou_thr=0.50)
    assert m["tp"] == 3 and m["fp"] == 1 and m["fn"] == 0 and m["gt"] == 3
    assert m["pred_to_gt"][1][0] == 0  # higher conf pred1 took g0
    assert m["pred_to_gt"][0][0] == 1  # lower conf pred0 took g1
    assert m["pred_to_gt"][2][0] == 2 and m["pred_to_gt"][2][1] == pytest.approx(0.50)
    assert m["fp_pred_indices"] == [3]
    assert m["fn_gt_indices"] == []


def test_e2e_matching_all_gt_and_hard_negative_lookalike_fp_breakdown():
    recs = [
        # img1: traffic frame with 1 unreadable plate [0,0,100,40], 1 adjacent readable plate [30,0,130,40],
        # and 1 out_of_alphabet diplomatic plate [200,0,300,40]
        {
            "image_id": "img1",
            "group_id": "v1",
            "time_of_day": "day",
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "object_id": "r1",
                    "class_id": 0,
                    "bbox_xyxy": [0, 0, 100, 40],
                    "readability": "unreadable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": False,
                    "plate_text": "",
                    "layout": "unknown",
                },
                {
                    "object_id": "r2",
                    "class_id": 0,
                    "bbox_xyxy": [30, 0, 130, 40],
                    "readability": "readable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": True,
                    "plate_text": "59A12345",
                    "layout": "2_row",
                },
                {
                    "object_id": "r3",
                    "class_id": 0,
                    "bbox_xyxy": [200, 0, 300, 40],
                    "readability": "readable",
                    "out_of_alphabet": True,
                    "ocr_eval_eligible": False,
                    "plate_text": "80NN123OW",
                    "layout": "1_row",
                },
            ],
        },
        # img2: 0-plate hard-negative look-alike frame where detector fires 2 false boxes on shop signs
        {
            "image_id": "img2",
            "group_id": "v2",
            "time_of_day": "night",
            "has_lookalike_distractors": True,
            "objects": [],
        },
        # img3: traffic frame with Đ stroke distinction ("60MĐ10215" vs predicted "60MD10215")
        {
            "image_id": "img3",
            "group_id": "v1",
            "time_of_day": "day",
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "object_id": "r4",
                    "class_id": 0,
                    "bbox_xyxy": [10, 10, 110, 35],
                    "readability": "readable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": True,
                    "plate_text": unicodedata.normalize("NFC", "60MĐ10215"),
                    "layout": "2_row",
                }
            ],
        },
    ]
    det = {
        "img1": {
            "latency_ms": 100.0,
            "detections": [
                {"box_clipped_xyxy": [2, 0, 102, 40], "confidence": 0.9, "crop_path": "c0"},
                {"box_clipped_xyxy": [201, 0, 300, 40], "confidence": 0.85, "crop_path": "c_ooa"},
            ],
        },
        "img2": {
            "latency_ms": 110.0,
            "detections": [
                {"box_clipped_xyxy": [10, 10, 80, 40], "confidence": 0.6, "crop_path": "c1"},
                {"box_clipped_xyxy": [200, 50, 270, 80], "confidence": 0.4, "crop_path": "c2"},
            ],
        },
        "img3": {
            "latency_ms": 90.0,
            "detections": [
                {"box_clipped_xyxy": [10, 10, 110, 35], "confidence": 0.95, "crop_path": "c3"},
            ],
        },
    }
    ocr = {
        "c0": {"transcript": "59A12345", "score": 0.99, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c_ooa": {"transcript": "80NN1230V", "score": 0.70, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c1": {"transcript": "09091234", "score": 0.81, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c2": {"transcript": "123A4567", "score": 0.75, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c3": {"transcript": "60MD10215", "score": 0.91, "per_crop_ms": 40.0, "repack_status": "repacked"},
    }
    res = score_profile_det_and_e2e(recs, det, ocr)
    # Physical GT matching: r1 matched c0, r3 matched c_ooa, r4 matched c3; r2 missed (FN).
    assert res["totals"]["gt_all"] == 4
    assert res["totals"]["tp_all"] == 3 and res["totals"]["fp"] == 2 and res["totals"]["fn_all"] == 1
    assert res["totals"]["eligible_gt"] == 2
    # c0 matched unreadable r1 (NOT readable r2), and c3 predicted D instead of Đ -> 0 exact
    assert res["totals"]["e2e_exact"] == 0
    # Edit sum: missed r2 ("59A12345" -> 8) + c3 ("60MD10215" vs "60MĐ10215" -> 1) = 9 over 8 + 9 = 17 chars
    assert res["totals"]["edit_sum"] == 9 and res["totals"]["gt_char_sum"] == 17
    assert res["totals"]["corpus_cer"] == pytest.approx(9.0 / 17.0)
    assert res["totals"]["macro_cer"] == pytest.approx((1.0 + 1.0 / 9.0) / 2.0)
    # Spurious FP to OCR counts ONLY physical FPs (c1, c2), NOT c0 or c_ooa
    assert res["totals"]["spurious_fp_to_ocr"] == 2
    assert res["lookalike_zero_plate"]["images"] == 1
    assert res["lookalike_zero_plate"]["fp"] == 2 and res["lookalike_zero_plate"]["images_with_fp"] == 1
    assert res["lookalike_zero_plate"]["spurious_fp_to_ocr"] == 2
    assert res["traffic_with_plates"]["images"] == 2
    assert res["traffic_with_plates"]["fp"] == 0 and res["traffic_with_plates"]["spurious_fp_to_ocr"] == 0
    assert res["latency_ms"]["det_ms"]["mean"] == pytest.approx(100.0)


def test_wilcoxon_rational_tie_rounding_k20_and_zero_gt_lookalike_videos():
    a = [0.0, 4.0 / 18.0] + [0.5] * 18
    b = [2.0 / 9.0, 2.0 / 18.0] + [0.5] * 18
    assert paired_wilcoxon_and_sign_v2(b, a)["primary_p"] == pytest.approx(1.0)

    # IEEE-754 float64 drift check: 5/9 - 4/9 == 0.11111111111111116 vs 1/9 == 0.1111111111111111.
    # Without np.round(nz, 12), +1/9 gets rank 6 instead of tied rank 3.5 (changing p from 14/64 to 34/64).
    a_tie = [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0]
    b_tie = [5.0 / 9.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    w_tie = paired_wilcoxon_and_sign_v2(b_tie, a_tie)
    assert w_tie["primary_p"] == pytest.approx(14.0 / 64.0)

    diffs_20 = np.array([-0.1 * (i + 1) for i in range(19)] + [0.05], dtype=float)
    p20 = exact_perm_wilcoxon_p(diffs_20, max_k=22)
    assert p20 is not None and 0.0 < p20 < 0.001 and math.isfinite(p20)
    # Untied exact permutation must match scipy exact Wilcoxon
    assert p20 == pytest.approx(wilcoxon(diffs_20, method="exact").pvalue)
    assert holm_adjust([0.01, 0.04, 0.20]) == pytest.approx([0.03, 0.08, 0.20])

    # 20 videos where 2 videos are dedicated 0-plate lookalike storefront videos (all_gt == 0, eligible_gt == 0)
    vids = [f"v{i:02d}" for i in range(20)]
    p640 = {
        v: {
            "images": 7,
            "tp_all": (0 if i < 2 else 4),
            "fp": 2,
            "fn_all": (0 if i < 2 else 6),
            "eligible_gt": (0 if i < 2 else 5),
            "e2e_exact": (0 if i < 2 else 2),
            "edit_sum": (0 if i < 2 else 16),
            "gt_char_sum": (0 if i < 2 else 40),
            "macro_cer_sum": (0.0 if i < 2 else 2.0),
            "lookalike_images": (7 if i < 2 else 0),
            "lookalike_fp": (2 if i < 2 else 0),
        }
        for i, v in enumerate(vids)
    }
    p1280 = {
        v: {
            **p640[v],
            "tp_all": (0 if i < 2 else 8),
            "fp": 1,
            "fn_all": (0 if i < 2 else 2),
            "e2e_exact": (0 if i < 2 else 4),
            "edit_sum": (0 if i < 2 else 6),
            "macro_cer_sum": (0.0 if i < 2 else 0.75),
            "lookalike_fp": (1 if i < 2 else 0),
        }
        for i, v in enumerate(vids)
    }
    out = cluster_bootstrap_single_and_diff(vids, p640, p1280)
    assert out["n_clusters_all"] == 20 and out["n_clusters_gt_pos"] == 18
    assert all(math.isfinite(x) for x in out["diff_b_minus_a"]["delta_e2e_exact_ci95"])
    assert out["profile_a"]["lookalike_fp_per_image_ci95"] == pytest.approx([2.0 / 7.0, 2.0 / 7.0])


def test_exact_perm_wilcoxon_chunked_k22_and_max_k_cap():
    diffs_22 = np.array([(-1.0 if i < 20 else 1.0) * (i + 1) * 0.05 for i in range(22)], dtype=float)
    p22 = exact_perm_wilcoxon_p(diffs_22, max_k=22, chunk_bits=16)
    assert p22 is not None and math.isfinite(p22)
    assert p22 == pytest.approx(wilcoxon(diffs_22, method="exact").pvalue)
    assert exact_perm_wilcoxon_p(np.ones(23), max_k=22) is None


def test_holm_m3_profile_comparisons_and_gt_crop_ocr_diagnostic():
    vids = [f"v{i:02d}" for i in range(18)]
    by_prof = {}
    for prof, tp_val, fp_val, ex_val in (
        ("standard640", 3, 2, 2),
        ("standard960", 5, 1, 4),
        ("standard1280", 8, 1, 7),
        ("tiled640", 7, 3, 6),
    ):
        by_prof[prof] = {
            "by_video": {
                v: {
                    "images": 8,
                    "tp_all": (0 if i == 0 else tp_val),
                    "fp": fp_val,
                    "fn_all": (0 if i == 0 else 10 - tp_val),
                    "eligible_gt": (0 if i == 0 else 8),
                    "e2e_exact": (0 if i == 0 else ex_val),
                    "edit_sum": (0 if i == 0 else (8 - ex_val) * 2),
                    "gt_char_sum": (0 if i == 0 else 64),
                    "macro_cer_sum": (0.0 if i == 0 else (8 - ex_val) * 0.25),
                    "lookalike_images": (8 if i == 0 else 0),
                    "lookalike_fp": (fp_val if i == 0 else 0),
                }
                for i, v in enumerate(vids)
            }
        }
    comp = compare_app_profiles_holm_m3(vids, by_prof)
    assert list(comp["pairs"].keys()) == [
        "standard1280_vs_standard640",
        "tiled640_vs_standard640",
        "tiled640_vs_standard1280",
    ]
    for pair_key, p_res in comp["pairs"].items():
        assert p_res["wilcoxon"]["detection_f1"]["n_pairs"] == 17
        assert p_res["wilcoxon"]["e2e_exact"]["n_pairs"] == 17
        assert 0.0 <= p_res["holm_m3"]["detection_f1_p_holm"] <= 1.0
        assert 0.0 <= p_res["holm_m3"]["e2e_exact_p_holm"] <= 1.0

    # GT-crop T4 diagnostic error decomposition
    recs = [
        {
            "image_id": "i1",
            "group_id": "v01",
            "time_of_day": "day",
            "objects": [
                # Plate 1: missed by det, GT crop OCR succeeds -> missed_by_detection
                {"object_id": "r1", "class_id": 0, "bbox_xyxy": [0, 0, 50, 20],
                 "readability": "readable", "out_of_alphabet": False, "ocr_eval_eligible": True,
                 "plate_text": "51F11111", "layout": "1_row"},
                # Plate 2: detected, E2E wrong, GT crop OCR succeeds -> detected_but_crop_shift_broke_ocr
                {"object_id": "r2", "class_id": 0, "bbox_xyxy": [100, 0, 150, 20],
                 "readability": "readable", "out_of_alphabet": False, "ocr_eval_eligible": True,
                 "plate_text": "51F22222", "layout": "1_row"},
                # Plate 3: detected, E2E wrong, GT crop OCR also wrong -> pure_ocr_recognition_failure
                {"object_id": "r3", "class_id": 0, "bbox_xyxy": [200, 0, 250, 20],
                 "readability": "readable", "out_of_alphabet": False, "ocr_eval_eligible": True,
                 "plate_text": "51F33333", "layout": "1_row"},
            ],
        }
    ]
    det_i1 = {
        "i1": {
            "latency_ms": 80.0,
            "detections": [
                {"box_clipped_xyxy": [100, 0, 150, 20], "confidence": 0.9, "crop_path": "d2"},
                {"box_clipped_xyxy": [200, 0, 250, 20], "confidence": 0.9, "crop_path": "d3"},
            ],
        }
    }
    ocr_det = {
        "d2": {"transcript": "51F2222", "score": 0.8, "per_crop_ms": 20.0},
        "d3": {"transcript": "51F99999", "score": 0.7, "per_crop_ms": 20.0},
    }
    prof_scored = score_profile_det_and_e2e(recs, det_i1, ocr_det)
    gt_ocr = {
        "i1:r1": {"transcript": "51F11111", "score": 0.99, "per_crop_ms": 18.0},
        "i1:r2": {"transcript": "51F22222", "score": 0.95, "per_crop_ms": 18.0},
        "i1:r3": {"transcript": "51F99999", "score": 0.70, "per_crop_ms": 18.0},
    }
    diag = score_gt_crop_ocr_diagnostic(recs, gt_ocr, {"standard1280": prof_scored})
    assert diag["totals"]["eligible_gt"] == 3 and diag["totals"]["exact"] == 2
    decomp = diag["error_decomposition"]["standard1280"]
    assert decomp["total_e2e_errors"] == 3
    assert decomp["missed_by_detection"] == 1
    assert decomp["detected_but_crop_shift_broke_ocr"] == 1
    assert decomp["pure_ocr_recognition_failure"] == 1

    tier3 = compute_tier3_stratified_cis(["v01"], prof_scored)
    assert set(tier3.keys()) == {"time_of_day", "scene_type", "plate_height", "layout"}
    assert tier3["time_of_day"]["day"]["counts"]["eligible_gt"] == 3
    assert tier3["time_of_day"]["day"]["precision"] == pytest.approx(1.0)
    # Object-level strata (plate_height, layout) cannot assign unmatched image FPs -> precision/f1 must be None
    assert tier3["layout"]["1_row"]["recall"] == pytest.approx(2.0 / 3.0)
    assert tier3["layout"]["1_row"]["precision"] is None
    assert tier3["layout"]["1_row"]["f1"] is None
    assert tier3["plate_height"]["large(>=40px)"]["precision"] is None
    # Zero-prediction stratum (lookalike_zero_plate with 0 FP) and lookalike_zero_plate with FP > 0
    # must both report precision=None, precision_ci95=None (structural 0-GT stratum).
    assert tier3["scene_type"]["lookalike_zero_plate"]["precision"] is None
    assert tier3["scene_type"]["lookalike_zero_plate"]["precision_ci95"] is None

    recs_lk = [
        {"image_id": "lk1", "group_id": "v_lk1", "time_of_day": "night", "has_lookalike_distractors": True, "objects": []},
        {"image_id": "lk2", "group_id": "v_lk2", "time_of_day": "day", "has_lookalike_distractors": True, "objects": []},
    ]
    det_lk_zero = {
        "lk1": {"latency_ms": 50.0, "detections": []},
        "lk2": {"latency_ms": 50.0, "detections": []},
    }
    scored_lk_zero = score_profile_det_and_e2e(recs_lk, det_lk_zero)
    boot_zero = cluster_bootstrap_single_and_diff(["v_lk1", "v_lk2"], scored_lk_zero["by_video"])
    assert boot_zero["profile_a"]["precision"] is None
    assert boot_zero["profile_a"]["precision_ci95"] is None

    det_lk_fp = {
        "lk1": {"latency_ms": 50.0, "detections": [{"box_clipped_xyxy": [10, 10, 60, 30], "confidence": 0.4}]},
        "lk2": {"latency_ms": 50.0, "detections": []},
    }
    scored_lk_fp = score_profile_det_and_e2e(recs_lk, det_lk_fp)
    tier3_lk_fp = compute_tier3_stratified_cis(["v_lk1", "v_lk2"], scored_lk_fp)
    assert tier3_lk_fp["scene_type"]["lookalike_zero_plate"]["fp_per_image"] == pytest.approx(0.5)
    assert tier3_lk_fp["scene_type"]["lookalike_zero_plate"]["precision"] is None
    assert tier3_lk_fp["scene_type"]["lookalike_zero_plate"]["precision_ci95"] is None
    assert "primary_p" not in str(tier3)


def test_assert_no_nonfinite_numbers_rejects_nan_and_inf():
    with pytest.raises(ValueError, match="Non-finite"):
        assert_no_nonfinite_numbers({"nested": [1.0, float("nan")]})
    with pytest.raises(ValueError, match="Non-finite"):
        assert_no_nonfinite_numbers({"arr": np.array([0.0, np.inf])})

