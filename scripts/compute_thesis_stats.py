"""Reproducible statistical analysis for the TLCN-KLTN thesis (Chapter 4).

Computes all confidence intervals and paired hypothesis tests with fixed RNG seed
(20261110) and 2,000 bootstrap resamples, strictly without modifying any source
data or running any inference on the two locked test splits.

Sections:
  Part A (100% from existing saved artifacts — NO model inference):
    A1. 162 VN street-eval images (D6 vs D5 at imgsz 1280 & 640):
        - 18-video cluster bootstrap (2,000 resamples, seed 20261110) for D5, D6, and D6 - D5
          (Precision, Recall, F1, FP/image, relative FP reduction).
        - Paired Wilcoxon signed-rank + exact sign test across 18 videos (17 with GT > 0 for R/F1).
        - Sensitivity analysis on 8 videos containing 52 human-reviewed images (113 plates).
    A2. 600 VNLP validation E2E sample (exp1_e2e_vnlp + app-profile v001/v002):
        - Plate-string cluster structure (550 unique GT plates across 600 images).
        - 550-cluster bootstrap (2,000 resamples) for Delta Acc & Delta CER + reference McNemar:
          * D6 vs D5 per OCR (M0, M2, F, T4, Cascade, ScoreMax) + within-D6 OCR progression.
          * D6 + T4 profiles 640 vs 1280 & 640 vs 960 (before and after no-upscale fix).
    A3. 646 archive8 OCR validation (validation / exploratory):
        - Bootstrap 95% CI (Acc, CER, Delta Acc, Delta CER) for M0, M2, F, T4 (+ T1 ref).
        - Exact two-sided McNemar + Holm adjustment for both 6-pair all-pairwise family
          and 3-pair sequential adjacent chain (M2 vs M0, F vs M2, T4 vs F).
        - Practical combinations: Cascade(T4->M0 | score<0.90) vs T4,
          Format+ScoreMax(M0, M2) vs M2, Format+ScoreMax(M0, T4) vs T4
          (Oracle reported as complementary counts +7 / +12 only; NO McNemar on Oracle).
        - Table 4.17 equal-coverage consensus gate comparison:
          * M0 + T4 (agree & >=0.95, 505/646 = 78.2%) vs T4 single top-505 (score >= 0.9810).
          * M0 + M2 (agree & >=0.95, 517/646 = 80.0%) vs M2 single top-517 (score >= 0.9803).
          * Bootstrap 95% CIs + paired McNemar on overall leaked-error indicator (n = 646).
    A4. 654 archive8 OCR locked test (READ-ONLY verification of saved test_predictions.csv):
        - Exact 100% reproduction of Table 4.9, 4 published McNemar pairs, Holm 4-pair p-values,
          and Delta CER 95% CIs (seed 20261110). NO new post-hoc tests added on test.

  Part B (local CPU inference ONLY on dev/background-holdout — NEVER test):
    B5. 162 VN street-eval images — Table 4.16 (D5 + D6 pairwise at imgsz 1280):
        - Reproduces 100% of Table 4.16 TP/FP/FN counts, saves per-image & per-18-video JSON
          (street_pairwise_per_video.json), computes 18-video cluster bootstrap + paired Wilcoxon
          for Two-Zone(0.45) - D6, Two-Zone(0.35) - D6, Consensus(1-to-1) - D6 (+ extras & 8-vid human check).
    B6. 109 BDD100K background holdout images — Table 4.4 (D3 vs D5 vs D6, imgsz 640, NMS 0.70):
        - Uses exact colab_background_finetune.py square-letterbox protocol (reproducing D3 & D5
          100% identically with Table 4.4), adds D6, saves bdd109_per_image.csv, and computes
          paired McNemar (images_with_fp) + paired Wilcoxon (FP/image) + bootstrap 95% CIs
          for D5 vs D3, D6 vs D5, and D6 vs D3 at thresholds 0.25 / 0.40 / 0.50.

Run (uses D:\\app\\.venv-detection for exact Ultralytics/OpenCV parity with exp2 & exp4):
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\compute_thesis_stats.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

# ---------------------------------------------------------------------------
# Constants & Paths (READ-ONLY inputs, NEW output directory only)
# ---------------------------------------------------------------------------
REPO = Path(r"D:\ChatGPT\TLCN-KLTN")
OUT_DIR = REPO / "artifacts" / "thesis-stats-20261215"

SEED = 20261110
N_BOOT = 2000

STREET_ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
STREET_EVAL_DIR = REPO / "artifacts" / "street-eval-results"
STREET_FILES = {
    ("D5", 640): (
        STREET_EVAL_DIR / "m0-imgsz640-conf025-run1.json",
        STREET_EVAL_DIR / "m0-imgsz640-conf025-run1.errors.csv",
    ),
    ("D5", 1280): (
        STREET_EVAL_DIR / "m0-1280-imgsz1280-conf025-20261107T033810Z.json",
        STREET_EVAL_DIR / "m0-1280-imgsz1280-conf025-20261107T033810Z.errors.csv",
    ),
    ("D6", 640): (
        STREET_EVAL_DIR / "m1-640-imgsz640-conf025-20261107T150316Z.json",
        STREET_EVAL_DIR / "m1-640-imgsz640-conf025-20261107T150316Z.errors.csv",
    ),
    ("D6", 1280): (
        STREET_EVAL_DIR / "m1-1280-imgsz1280-conf025-20261107T150157Z.json",
        STREET_EVAL_DIR / "m1-1280-imgsz1280-conf025-20261107T150157Z.errors.csv",
    ),
}

EXP1_PER_PLATE = REPO / "artifacts" / "pairwise-model-combination-20261214" / "exp1_e2e_vnlp" / "per_plate.csv"
EXP1_SUMMARY = REPO / "artifacts" / "pairwise-model-combination-20261214" / "exp1_e2e_vnlp" / "summary.csv"
V001_PER_PLATE = REPO / "artifacts" / "app-profile-vnlp-val-e2e-20261126-v001" / "per-plate-20261126T150548Z.csv"
V001_SUMMARY = REPO / "artifacts" / "app-profile-vnlp-val-e2e-20261126-v001" / "summary-20261126T150548Z.json"
V002_PER_PLATE = REPO / "artifacts" / "app-profile-vnlp-val-e2e-20261126-v002" / "per-plate-20261126T151444Z.csv"
V002_SUMMARY = REPO / "artifacts" / "app-profile-vnlp-val-e2e-20261126-v002" / "summary-20261126T151444Z.json"

EXP3_PER_CROP = REPO / "artifacts" / "pairwise-model-combination-20261214" / "exp3_ocr_val" / "per_crop_predictions.csv"
VAL_REAL_T4 = REPO / "artifacts" / "val-real-t4-20261118" / "val_real_predictions.csv"

OCR_TEST_DIR = REPO / "artifacts" / "test-holdout-results" / "ocr-test-20261110T140254Z"
OCR_TEST_CSV = OCR_TEST_DIR / "test_predictions.csv"
OCR_TEST_SUMMARY = OCR_TEST_DIR / "summary.json"

BDD109_ROOT = Path(r"D:\TLCN\derived\vnlp-bdd-background\20261023-v001")
BG_RUNTIME_DIR = REPO / "artifacts" / "background-finetune-20261023-v001"

DET_CKPTS = {
    "D3": (
        Path(r"C:\Users\PC\Downloads\model detection best\best (det-03-augB-20261011).pt"),
        "0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3",
    ),
    "D5": (
        Path(r"C:\Users\PC\Downloads\model detection best\best (det-M0-bg544-20261023).pt"),
        "7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f",
    ),
    "D6": (
        Path(r"D:\app\models\detection\best.pt"),
        "cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e",
    ),
}

VN_PLATE_RE = re.compile(r"^(?:\d{2}[A-ZĐ]{1,2}\d{4,5}|\d{2}[A-ZĐ]\d{5,6}|[A-Z]{2}\d{4,6})$")


# ---------------------------------------------------------------------------
# Generic Helpers & Statistical Primitives
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def valid_vn(s: str) -> bool:
    return bool(VN_PLATE_RE.match(s))


def ci95(arr: np.ndarray | list[float]) -> list[float]:
    a = np.asarray(arr, dtype=float)
    assert len(a) > 0 and np.isfinite(a).all(), "Non-finite values in bootstrap CI"
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def mcnemar_exact(b_wins: int, a_wins: int) -> dict[str, Any]:
    """Exact two-sided McNemar test: b_wins = (B=1, A=0), a_wins = (B=0, A=1)."""
    d = int(b_wins) + int(a_wins)
    if d == 0:
        p = 1.0
    else:
        k = min(int(b_wins), int(a_wins))
        p = min(1.0, 2.0 * sum(math.comb(d, i) for i in range(k + 1)) / (2 ** d))
    return {
        "b_wins": int(b_wins),
        "a_wins": int(a_wins),
        "discordant": int(d),
        "p_exact": float(p),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def exact_perm_wilcoxon_p(nonzero_diffs: np.ndarray) -> float | None:
    """Exact tie-aware two-sided signed-rank permutation p-value (for k <= 18)."""
    k = len(nonzero_diffs)
    if k == 0:
        return 1.0
    if k > 18:
        return None
    ranks = rankdata(np.abs(nonzero_diffs))
    total_r = float(np.sum(ranks))
    w_pos = float(np.sum(ranks[nonzero_diffs > 0]))
    w_obs = min(w_pos, total_r - w_pos)
    # Enumerate all 2^k sign assignments in vectorized chunks
    n_comb = 1 << k
    idx = np.arange(n_comb, dtype=np.uint32)[:, None]
    bits = (idx >> np.arange(k, dtype=np.uint32)) & 1
    w_all = bits @ ranks
    w_min = np.minimum(w_all, total_r - w_all)
    p = float(np.mean(w_min <= w_obs + 1e-12))
    return min(1.0, p)


def paired_wilcoxon_and_sign(b_vals: list[float], a_vals: list[float], tol: float = 1e-12) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test + exact binomial sign test for diff = b - a."""
    assert len(b_vals) == len(a_vals)
    b_arr = np.asarray(b_vals, dtype=float)
    a_arr = np.asarray(a_vals, dtype=float)
    diff = b_arr - a_arr
    n_total = int(len(diff))
    n_pos = int(np.sum(diff > tol))
    n_neg = int(np.sum(diff < -tol))
    n_zero = n_total - n_pos - n_neg
    nz = diff[np.abs(diff) > tol]
    k = len(nz)
    sign_p = mcnemar_exact(n_pos, n_neg)["p_exact"]

    if k == 0:
        w_stat = 0.0
        w_p = 1.0
        w_method = "degenerate_all_zero"
        perm_p = 1.0
    else:
        # Round to 12 decimals BEFORE ranking/wilcoxon so exact rational ties
        # (e.g., +8/9 vs -8/9, +1/13 vs -1/13, 3/10, 1/10) are not broken by ~1e-16 IEEE-754 drift.
        nz = np.round(nz, 12)
        abs_nz = np.abs(nz)
        has_ties = len(np.unique(abs_nz)) < k
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="auto")
        w_stat = float(res.statistic)
        w_p = float(res.pvalue)
        if not has_ties and k <= 50:
            w_method = "exact"
        elif has_ties and k <= 13:
            w_method = "exact_perm"
        else:
            w_method = "asymptotic"
        perm_p = exact_perm_wilcoxon_p(nz)

    assert math.isfinite(w_stat) and math.isfinite(w_p) and math.isfinite(sign_p)
    return {
        "n_pairs": n_total,
        "n_increased": n_pos,
        "n_decreased": n_neg,
        "n_tied": n_zero,
        "n_nonzero": int(k),
        "mean_diff": float(np.mean(diff)) if n_total else 0.0,
        "median_diff": float(np.median(diff)) if n_total else 0.0,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "wilcoxon_method": w_method,
        "wilcoxon_exact_perm_p": perm_p,
        "sign_test_p": float(sign_p),
    }


def det_metrics(tp: int, fp: int, fn: int, images: int) -> dict[str, float | int | None]:
    gt = tp + fn
    p = tp / (tp + fp) if (tp + fp) > 0 else None
    r = tp / gt if gt > 0 else None
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if gt > 0 else None
    fp_img = fp / images if images > 0 else None
    return {
        "images": int(images),
        "gt": int(gt),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": p,
        "recall": r,
        "f1": f1,
        "fp_per_image": fp_img,
    }


def cluster_bootstrap_det_diff(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, int]],
    b_by_vid: dict[str, dict[str, int]],
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Cluster bootstrap over video clusters for models A, B and paired difference B - A."""
    g = len(vids_sorted)
    a_img = np.array([a_by_vid[v]["images"] for v in vids_sorted], dtype=float)
    a_tp = np.array([a_by_vid[v]["tp"] for v in vids_sorted], dtype=float)
    a_fp = np.array([a_by_vid[v]["fp"] for v in vids_sorted], dtype=float)
    a_fn = np.array([a_by_vid[v]["fn"] for v in vids_sorted], dtype=float)

    b_img = np.array([b_by_vid[v]["images"] for v in vids_sorted], dtype=float)
    b_tp = np.array([b_by_vid[v]["tp"] for v in vids_sorted], dtype=float)
    b_fp = np.array([b_by_vid[v]["fp"] for v in vids_sorted], dtype=float)
    b_fn = np.array([b_by_vid[v]["fn"] for v in vids_sorted], dtype=float)
    assert np.array_equal(a_img, b_img)

    def calc_metrics(tp: float, fp: float, fn: float, imgs: float) -> tuple[float, float, float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        fpi = fp / imgs if imgs > 0 else 0.0
        return p, r, f1, fpi

    pa0, ra0, f1a0, fpia0 = calc_metrics(a_tp.sum(), a_fp.sum(), a_fn.sum(), a_img.sum())
    pb0, rb0, f1b0, fpib0 = calc_metrics(b_tp.sum(), b_fp.sum(), b_fn.sum(), b_img.sum())
    fp_rel0 = (b_fp.sum() - a_fp.sum()) / a_fp.sum() * 100.0 if a_fp.sum() > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, g, size=(n_boot, g))

    sa_img = a_img[idx_mat].sum(axis=1)
    sa_tp = a_tp[idx_mat].sum(axis=1)
    sa_fp = a_fp[idx_mat].sum(axis=1)
    sa_fn = a_fn[idx_mat].sum(axis=1)

    sb_img = b_img[idx_mat].sum(axis=1)
    sb_tp = b_tp[idx_mat].sum(axis=1)
    sb_fp = b_fp[idx_mat].sum(axis=1)
    sb_fn = b_fn[idx_mat].sum(axis=1)

    def vec_metrics(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, imgs: np.ndarray):
        p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2.0 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
        fpi = np.divide(fp, imgs, out=np.zeros_like(fp), where=imgs > 0)
        return p, r, f1, fpi

    pa, ra, f1a, fpia = vec_metrics(sa_tp, sa_fp, sa_fn, sa_img)
    pb, rb, f1b, fpib = vec_metrics(sb_tp, sb_fp, sb_fn, sb_img)
    fp_rel = np.divide(sb_fp - sa_fp, sa_fp, out=np.zeros_like(sb_fp), where=sa_fp > 0) * 100.0

    return {
        "n_clusters": g,
        "resamples": n_boot,
        "seed": seed,
        "model_a": {
            "counts": {"images": int(a_img.sum()), "gt": int((a_tp + a_fn).sum()),
                       "tp": int(a_tp.sum()), "fp": int(a_fp.sum()), "fn": int(a_fn.sum())},
            "precision": pa0, "precision_ci95": ci95(pa),
            "recall": ra0, "recall_ci95": ci95(ra),
            "f1": f1a0, "f1_ci95": ci95(f1a),
            "fp_per_image": fpia0, "fp_per_image_ci95": ci95(fpia),
        },
        "model_b": {
            "counts": {"images": int(b_img.sum()), "gt": int((b_tp + b_fn).sum()),
                       "tp": int(b_tp.sum()), "fp": int(b_fp.sum()), "fn": int(b_fn.sum())},
            "precision": pb0, "precision_ci95": ci95(pb),
            "recall": rb0, "recall_ci95": ci95(rb),
            "f1": f1b0, "f1_ci95": ci95(f1b),
            "fp_per_image": fpib0, "fp_per_image_ci95": ci95(fpib),
        },
        "diff_b_minus_a": {
            "delta_precision": pb0 - pa0, "delta_precision_ci95": ci95(pb - pa),
            "delta_recall": rb0 - ra0, "delta_recall_ci95": ci95(rb - ra),
            "delta_f1": f1b0 - f1a0, "delta_f1_ci95": ci95(f1b - f1a),
            "delta_fp_per_image": fpib0 - fpia0, "delta_fp_per_image_ci95": ci95(fpib - fpia),
            "fp_change_pct": float(fp_rel0), "fp_change_pct_ci95": ci95(fp_rel),
        },
    }


def per_video_wilcoxon_bundle(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, int]],
    b_by_vid: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Paired Wilcoxon + sign test across video clusters for FP/img, Precision, Recall, F1."""
    # FP/image: valid on all videos with images > 0
    fpi_a = [a_by_vid[v]["fp"] / a_by_vid[v]["images"] for v in vids_sorted]
    fpi_b = [b_by_vid[v]["fp"] / b_by_vid[v]["images"] for v in vids_sorted]

    # Precision: valid on videos where BOTH models have (tp + fp) > 0
    p_vids = [v for v in vids_sorted if (a_by_vid[v]["tp"] + a_by_vid[v]["fp"]) > 0 and (b_by_vid[v]["tp"] + b_by_vid[v]["fp"]) > 0]
    p_a = [a_by_vid[v]["tp"] / (a_by_vid[v]["tp"] + a_by_vid[v]["fp"]) for v in p_vids]
    p_b = [b_by_vid[v]["tp"] / (b_by_vid[v]["tp"] + b_by_vid[v]["fp"]) for v in p_vids]

    # Precision restricted to videos with GT > 0 and preds > 0
    p_gt_vids = [v for v in p_vids if (a_by_vid[v]["tp"] + a_by_vid[v]["fn"]) > 0]
    p_gt_a = [a_by_vid[v]["tp"] / (a_by_vid[v]["tp"] + a_by_vid[v]["fp"]) for v in p_gt_vids]
    p_gt_b = [b_by_vid[v]["tp"] / (b_by_vid[v]["tp"] + b_by_vid[v]["fp"]) for v in p_gt_vids]

    # Recall & F1: valid on videos with GT > 0
    gt_vids = [v for v in vids_sorted if (a_by_vid[v]["tp"] + a_by_vid[v]["fn"]) > 0]
    r_a = [a_by_vid[v]["tp"] / (a_by_vid[v]["tp"] + a_by_vid[v]["fn"]) for v in gt_vids]
    r_b = [b_by_vid[v]["tp"] / (b_by_vid[v]["tp"] + b_by_vid[v]["fn"]) for v in gt_vids]

    def f1_of(c: dict[str, int]) -> float:
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) > 0 else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) > 0 else 0.0
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    f1_a = [f1_of(a_by_vid[v]) for v in gt_vids]
    f1_b = [f1_of(b_by_vid[v]) for v in gt_vids]

    excluded_no_gt = [v for v in vids_sorted if v not in gt_vids]
    excluded_no_pred = [v for v in vids_sorted if v not in p_vids]

    return {
        "fp_per_image": paired_wilcoxon_and_sign(fpi_b, fpi_a),
        "precision_all_with_pred": {
            **paired_wilcoxon_and_sign(p_b, p_a),
            "excluded_no_pred_videos": excluded_no_pred,
        },
        "precision_gt_pos": {
            **paired_wilcoxon_and_sign(p_gt_b, p_gt_a),
            "excluded_videos": [v for v in vids_sorted if v not in p_gt_vids],
        },
        "recall": {
            **paired_wilcoxon_and_sign(r_b, r_a),
            "excluded_zero_gt_videos": excluded_no_gt,
        },
        "f1": {
            **paired_wilcoxon_and_sign(f1_b, f1_a),
            "excluded_zero_gt_videos": excluded_no_gt,
        },
    }


# ---------------------------------------------------------------------------
# PART A.1 — 162 Street-Eval Images (D6 vs D5 at 1280 & 640 + 8-vid human)
# ---------------------------------------------------------------------------
def run_part_a1_street_eval() -> dict[str, Any]:
    print("[Part A.1] Street-eval 162 images (D6 vs D5 at 1280 & 640 + 8-vid human sensitivity)...", flush=True)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((STREET_ROOT / "records").glob("*.json"))]
    comp = [r for r in recs if r["annotation_status"] == "complete"]
    assert len(comp) == 162, f"Expected 162 complete records, got {len(comp)}"

    rec_by_id = {}
    for r in comp:
        gt = sum(1 for o in r["objects"] if o["class_id"] == 0)
        kind = r.get("class_checks", {}).get("0", {}).get("kind")
        assert kind in ("human", "ai"), f"Unexpected label kind {kind} on {r['image_id']}"
        rec_by_id[r["image_id"]] = {
            "image_id": r["image_id"],
            "video": r["group_id"],
            "gt": gt,
            "is_human": kind == "human",
        }

    human_ids = {iid for iid, info in rec_by_id.items() if info["is_human"]}
    assert len(human_ids) == 52
    assert sum(rec_by_id[i]["gt"] for i in human_ids) == 113
    all_vids = sorted({info["video"] for info in rec_by_id.values()})
    human_vids = sorted({rec_by_id[i]["video"] for i in human_ids})
    assert len(all_vids) == 18 and len(human_vids) == 8

    # Reconstruct per-image counts for each (model, imgsz) and assert 100% match with JSON
    per_vid_all: dict[tuple[str, int], dict[str, dict[str, int]]] = {}
    per_vid_human: dict[tuple[str, int], dict[str, dict[str, int]]] = {}

    for (model_name, imgsz), (jpath, epath) in STREET_FILES.items():
        official = json.loads(jpath.read_text(encoding="utf-8"))["results"]
        fp_by_img: Counter[str] = Counter()
        fn_by_img: Counter[str] = Counter()
        with epath.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                iid = row["image_id"]
                assert iid in rec_by_id
                if row["type"] == "FP":
                    fp_by_img[iid] += 1
                elif row["type"] == "FN":
                    fn_by_img[iid] += 1
                else:
                    raise ValueError(f"Unknown error type {row['type']}")

        vid_all = {v: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0} for v in all_vids}
        vid_hum = {v: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0} for v in human_vids}
        for iid, info in rec_by_id.items():
            gt = info["gt"]
            fn = fn_by_img[iid]
            fp = fp_by_img[iid]
            tp = gt - fn
            assert tp >= 0
            v = info["video"]
            for d, cond in ((vid_all, True), (vid_hum, info["is_human"])):
                if cond:
                    d[v]["images"] += 1
                    d[v]["gt"] += gt
                    d[v]["tp"] += tp
                    d[v]["fp"] += fp
                    d[v]["fn"] += fn

        # Strict assertion against official JSON (all, every video:*, labels:human)
        for v in all_vids:
            ov = official[f"video:{v}"]
            rv = vid_all[v]
            for k in ("images", "gt", "tp", "fp", "fn"):
                assert rv[k] == ov[k], f"Mismatch {model_name}@{imgsz} {v}.{k}: {rv[k]} vs {ov[k]}"
        for k in ("images", "gt", "tp", "fp", "fn"):
            assert sum(vid_all[v][k] for v in all_vids) == official["all"][k]
            assert sum(vid_hum[v][k] for v in human_vids) == official["labels:human"][k]

        per_vid_all[(model_name, imgsz)] = vid_all
        per_vid_human[(model_name, imgsz)] = vid_hum

    out: dict[str, Any] = {
        "dataset": str(STREET_ROOT),
        "role": "out_of_domain_development_set (used to select D6 and app profile; NOT independent test)",
        "images_total": 162,
        "plates_total": 361,
        "videos_total": 18,
        "human_reviewed_images": 52,
        "human_reviewed_plates": 113,
        "human_reviewed_videos": 8,
        "mixed_human_ai_videos": sorted([
            v for v in human_vids
            if per_vid_human[("D6", 1280)][v]["images"] < per_vid_all[("D6", 1280)][v]["images"]
        ]),
        "verified_against_official_json": True,
        "by_imgsz": {},
        "human_sensitivity_8_videos": {},
    }

    for imgsz in (1280, 640):
        a = per_vid_all[("D5", imgsz)]
        b = per_vid_all[("D6", imgsz)]
        out["by_imgsz"][str(imgsz)] = {
            "cluster_bootstrap_18_videos": cluster_bootstrap_det_diff(all_vids, a, b, seed=SEED, n_boot=N_BOOT),
            "wilcoxon_18_videos": per_video_wilcoxon_bundle(all_vids, a, b),
            "per_video_table": [
                {
                    "video": v,
                    "d5": det_metrics(a[v]["tp"], a[v]["fp"], a[v]["fn"], a[v]["images"]),
                    "d6": det_metrics(b[v]["tp"], b[v]["fp"], b[v]["fn"], b[v]["images"]),
                    "delta_fp_per_image": (b[v]["fp"] - a[v]["fp"]) / a[v]["images"],
                }
                for v in all_vids
            ],
        }

        ha = per_vid_human[("D5", imgsz)]
        hb = per_vid_human[("D6", imgsz)]
        out["human_sensitivity_8_videos"][str(imgsz)] = {
            "note": "52 human-reviewed images (113 plates) grouped into 8 videos; NO i.i.d. plate-level McNemar; bootstrap CI on G=8 is indicative only.",
            "cluster_bootstrap_8_videos_indicative": cluster_bootstrap_det_diff(human_vids, ha, hb, seed=SEED, n_boot=N_BOOT),
            "wilcoxon_and_sign_8_videos": per_video_wilcoxon_bundle(human_vids, ha, hb),
            "per_video_table": [
                {
                    "video": v,
                    "human_images": ha[v]["images"],
                    "total_images_in_video": per_vid_all[("D6", imgsz)][v]["images"],
                    "gt_plates": ha[v]["gt"],
                    "d5": det_metrics(ha[v]["tp"], ha[v]["fp"], ha[v]["fn"], ha[v]["images"]),
                    "d6": det_metrics(hb[v]["tp"], hb[v]["fp"], hb[v]["fn"], hb[v]["images"]),
                    "delta_fp_per_image": (hb[v]["fp"] - ha[v]["fp"]) / ha[v]["images"],
                }
                for v in human_vids
            ],
        }

    return out


# ---------------------------------------------------------------------------
# PART A.2 — 600 VNLP Validation E2E (550 plate-string clusters)
# ---------------------------------------------------------------------------
def cluster_bootstrap_e2e_pair(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired cluster bootstrap over unique GT plate strings + reference plate-level McNemar."""
    assert len(rows_a) == len(rows_b) == 600
    clusters: dict[str, list[int]] = defaultdict(list)
    ok_a = np.zeros(len(rows_a), dtype=float)
    ok_b = np.zeros(len(rows_b), dtype=float)
    cer_a = np.zeros(len(rows_a), dtype=float)
    cer_b = np.zeros(len(rows_b), dtype=float)

    for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        assert ra["image_id"] == rb["image_id"] and ra["gt"] == rb["gt"]
        gt = ra["gt"]
        clusters[gt].append(i)
        ok_a[i] = float(int(ra["ok"]))
        ok_b[i] = float(int(rb["ok"]))
        # Unmatched (det_conf == "") gets CER = 1.0, matching benchmark_app_profiles & exp1
        cer_a[i] = 1.0 if ra["det_conf"] == "" else lev(ra["pred"], gt) / max(1, len(gt))
        cer_b[i] = 1.0 if rb["det_conf"] == "" else lev(rb["pred"], gt) / max(1, len(gt))

    # Reference McNemar (plate-level, ignoring 50 repeated plate strings)
    b_wins = int(np.sum((ok_b == 1) & (ok_a == 0)))
    a_wins = int(np.sum((ok_a == 1) & (ok_b == 0)))
    mc = mcnemar_exact(b_wins, a_wins)

    # Pre-aggregate per cluster: (n_i, sum_ok_a, sum_ok_b, sum_cer_a, sum_cer_b)
    keys = sorted(clusters.keys())
    g = len(keys)
    c_n = np.array([len(clusters[k]) for k in keys], dtype=float)
    c_oka = np.array([ok_a[clusters[k]].sum() for k in keys], dtype=float)
    c_okb = np.array([ok_b[clusters[k]].sum() for k in keys], dtype=float)
    c_cera = np.array([cer_a[clusters[k]].sum() for k in keys], dtype=float)
    c_cerb = np.array([cer_b[clusters[k]].sum() for k in keys], dtype=float)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, g, size=(n_boot, g))
    sn = c_n[idx_mat].sum(axis=1)
    acc_a_boot = c_oka[idx_mat].sum(axis=1) / sn
    acc_b_boot = c_okb[idx_mat].sum(axis=1) / sn
    cer_a_boot = c_cera[idx_mat].sum(axis=1) / sn
    cer_b_boot = c_cerb[idx_mat].sum(axis=1) / sn

    acc_a0 = float(ok_a.mean())
    acc_b0 = float(ok_b.mean())
    cer_a0 = float(cer_a.mean())
    cer_b0 = float(cer_b.mean())

    return {
        "n_plates": 600,
        "n_clusters": g,
        "a_exact": int(ok_a.sum()),
        "b_exact": int(ok_b.sum()),
        "a_acc": acc_a0,
        "a_acc_ci95": ci95(acc_a_boot),
        "b_acc": acc_b0,
        "b_acc_ci95": ci95(acc_b_boot),
        "delta_acc_b_minus_a": acc_b0 - acc_a0,
        "delta_acc_ci95": ci95(acc_b_boot - acc_a_boot),
        "a_cer_mean": cer_a0,
        "a_cer_mean_ci95": ci95(cer_a_boot),
        "b_cer_mean": cer_b0,
        "b_cer_mean_ci95": ci95(cer_b_boot),
        "delta_cer_b_minus_a": cer_b0 - cer_a0,
        "delta_cer_ci95": ci95(cer_b_boot - cer_a_boot),
        "mcnemar_plate_level_reference": mc,
    }


def run_part_a2_vnlp_e2e() -> dict[str, Any]:
    print("[Part A.2] 600 VNLP validation E2E (550 plate-string clusters)...", flush=True)
    # Load exp1_e2e_vnlp/per_plate.csv
    by_combo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with EXP1_PER_PLATE.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            by_combo[r["combo"]].append(r)
    for k in by_combo:
        by_combo[k].sort(key=lambda r: r["image_id"])

    # Verify exact match with exp1 summary.csv (Table 4.15)
    with EXP1_SUMMARY.open(encoding="utf-8-sig") as f:
        exp1_sum = {r["combo"]: r for r in csv.DictReader(f)}
    for combo, rows in by_combo.items():
        assert len(rows) == 600
        exact = sum(int(r["ok"]) for r in rows)
        cer_mean = np.mean([1.0 if r["det_conf"] == "" else lev(r["pred"], r["gt"]) / max(1, len(r["gt"])) for r in rows])
        assert exact == int(exp1_sum[combo]["e2e_exact"]), f"Exact mismatch {combo}"
        assert abs(round(float(cer_mean), 4) - float(exp1_sum[combo]["e2e_cer_mean"])) <= 1e-4, f"CER mismatch {combo}"

    # Cluster structure check
    ref_rows = by_combo["Det_M1 + OCR_T4"]
    gt_counts = Counter(r["gt"] for r in ref_rows)
    mult_dist = dict(sorted(Counter(gt_counts.values()).items()))
    assert len(gt_counts) == 550

    # D6 vs D5 per OCR (Table 4.15)
    d6_vs_d5_pairs = [
        ("D6_vs_D5_on_M0", "Det_M0 + OCR_M0", "Det_M1 + OCR_M0"),
        ("D6_vs_D5_on_M2", "Det_M0 + OCR_M2", "Det_M1 + OCR_M2"),
        ("D6_vs_D5_on_F", "Det_M0 + OCR_F", "Det_M1 + OCR_F"),
        ("D6_vs_D5_on_T4", "Det_M0 + OCR_T4", "Det_M1 + OCR_T4"),
        ("D6_vs_D5_on_Cascade_M2_M0", "Det_M0 + Cascade(M2->M0_fb)", "Det_M1 + Cascade(M2->M0_fb)"),
        ("D6_vs_D5_on_ScoreMax_M2_M0", "Det_M0 + ScoreMax(M2,M0)", "Det_M1 + ScoreMax(M2,M0)"),
    ]
    d6_vs_d5 = {}
    for label, a_name, b_name in d6_vs_d5_pairs:
        d6_vs_d5[label] = {
            "model_a": a_name,
            "model_b": b_name,
            **cluster_bootstrap_e2e_pair(by_combo[a_name], by_combo[b_name], seed=SEED, n_boot=N_BOOT),
        }
    # Holm across the 4 single-OCR D6 vs D5 pairs
    four_keys = ["D6_vs_D5_on_M0", "D6_vs_D5_on_M2", "D6_vs_D5_on_F", "D6_vs_D5_on_T4"]
    p4_holm = holm_adjust([d6_vs_d5[k]["mcnemar_plate_level_reference"]["p_exact"] for k in four_keys])
    for k, ph in zip(four_keys, p4_holm):
        d6_vs_d5[k]["mcnemar_p_holm_4single_ocr"] = float(ph)

    # Within D6: OCR progression on 600 VNLP val E2E
    within_d6_pairs = [
        ("D6_T4_vs_D6_M0", "Det_M1 + OCR_M0", "Det_M1 + OCR_T4"),
        ("D6_T4_vs_D6_M2", "Det_M1 + OCR_M2", "Det_M1 + OCR_T4"),
        ("D6_T4_vs_D6_F", "Det_M1 + OCR_F", "Det_M1 + OCR_T4"),
        ("D6_M2_vs_D6_M0", "Det_M1 + OCR_M0", "Det_M1 + OCR_M2"),
        ("D6_CascadeM2M0_vs_D6_M2", "Det_M1 + OCR_M2", "Det_M1 + Cascade(M2->M0_fb)"),
    ]
    within_d6 = {
        label: {"model_a": a_name, "model_b": b_name, **cluster_bootstrap_e2e_pair(by_combo[a_name], by_combo[b_name], seed=SEED, n_boot=N_BOOT)}
        for label, a_name, b_name in within_d6_pairs
    }

    # Table 4.13: D6 + T4 profiles before fix (v001) & after fix (v002)
    def load_profile_csv(path: Path, sum_path: Path) -> dict[str, list[dict[str, Any]]]:
        by_prof: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                by_prof[r["profile"]].append(r)
        s = json.loads(sum_path.read_text(encoding="utf-8"))["results"]
        for prof, rows in by_prof.items():
            rows.sort(key=lambda r: r["image_id"])
            assert len(rows) == 600
            exact = sum(int(r["ok"]) for r in rows)
            cer_mean = np.mean([1.0 if r["det_conf"] == "" else lev(r["pred"], r["gt"]) / max(1, len(r["gt"])) for r in rows])
            assert exact == s[prof]["e2e_exact"], f"Mismatch {path.name} {prof}"
            assert abs(round(float(cer_mean), 4) - s[prof]["e2e_cer_mean"]) <= 1e-4
        return by_prof

    v001 = load_profile_csv(V001_PER_PLATE, V001_SUMMARY)
    v002 = load_profile_csv(V002_PER_PLATE, V002_SUMMARY)

    profile_comps = {
        "before_fix_640_vs_1280": cluster_bootstrap_e2e_pair(v001["standard1280"], v001["standard640"], seed=SEED, n_boot=N_BOOT),
        "before_fix_640_vs_960": cluster_bootstrap_e2e_pair(v001["standard960"], v001["standard640"], seed=SEED, n_boot=N_BOOT),
        "before_fix_960_vs_1280": cluster_bootstrap_e2e_pair(v001["standard1280"], v001["standard960"], seed=SEED, n_boot=N_BOOT),
        "after_fix_640_vs_1280": cluster_bootstrap_e2e_pair(v002["standard1280"], v002["standard640"], seed=SEED, n_boot=N_BOOT),
        "after_fix_640_vs_960": cluster_bootstrap_e2e_pair(v002["standard960"], v002["standard640"], seed=SEED, n_boot=N_BOOT),
        "after_vs_before_fix_at_1280": cluster_bootstrap_e2e_pair(v001["standard1280"], v002["standard1280"], seed=SEED, n_boot=N_BOOT),
        "after_vs_before_fix_at_960": cluster_bootstrap_e2e_pair(v001["standard960"], v002["standard960"], seed=SEED, n_boot=N_BOOT),
        "after_vs_before_fix_at_640": cluster_bootstrap_e2e_pair(v001["standard640"], v002["standard640"], seed=SEED, n_boot=N_BOOT),
    }
    # Assert known discordant counts in chuong-4.md:L284,L316
    assert profile_comps["before_fix_640_vs_1280"]["mcnemar_plate_level_reference"]["b_wins"] == 245
    assert profile_comps["before_fix_640_vs_1280"]["mcnemar_plate_level_reference"]["a_wins"] == 6
    assert profile_comps["before_fix_640_vs_960"]["mcnemar_plate_level_reference"]["b_wins"] == 75
    assert profile_comps["before_fix_640_vs_960"]["mcnemar_plate_level_reference"]["a_wins"] == 5
    assert profile_comps["after_fix_640_vs_1280"]["mcnemar_plate_level_reference"]["discordant"] == 0

    return {
        "dataset": "VNLP validation seeded sample (n=600, seed=20261126; source plate strings unreviewed)",
        "role": "validation / exploratory (used to select default app profile standard640)",
        "cluster_structure": {
            "total_images": 600,
            "unique_gt_plates": len(gt_counts),
            "multiplicity_distribution": {str(k): v for k, v in mult_dist.items()},
            "repeated_images_in_multiframe_plates": sum(c for c in gt_counts.values() if c > 1),
        },
        "table_4_15_d6_vs_d5": d6_vs_d5,
        "table_4_15_within_d6_ocr": within_d6,
        "table_4_13_profiles_d6_t4": profile_comps,
    }


# ---------------------------------------------------------------------------
# PART A.3 — 646 Archive8 OCR Validation (Exploratory + Table 4.17 Equal-Cov)
# ---------------------------------------------------------------------------
def ocr_pair_stats(
    gt_lens: np.ndarray,
    exact_a: np.ndarray,
    edit_a: np.ndarray,
    exact_b: np.ndarray,
    edit_b: np.ndarray,
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired McNemar + bootstrap 95% CI for Delta Acc and Delta CER (B - A)."""
    n = len(gt_lens)
    total_chars = float(gt_lens.sum())
    b_wins = int(np.sum((exact_b == 1) & (exact_a == 0)))
    a_wins = int(np.sum((exact_a == 1) & (exact_b == 0)))
    mc = mcnemar_exact(b_wins, a_wins)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    d_acc_boot = exact_b[idx_mat].mean(axis=1) - exact_a[idx_mat].mean(axis=1)
    d_cer_boot = (edit_b[idx_mat].sum(axis=1) - edit_a[idx_mat].sum(axis=1)) / gt_lens[idx_mat].sum(axis=1)

    return {
        "a_exact": int(exact_a.sum()),
        "b_exact": int(exact_b.sum()),
        "a_acc": float(exact_a.mean()),
        "b_acc": float(exact_b.mean()),
        "delta_acc": float(exact_b.mean() - exact_a.mean()),
        "delta_acc_ci95": ci95(d_acc_boot),
        "a_edit": int(edit_a.sum()),
        "b_edit": int(edit_b.sum()),
        "delta_edit": int(edit_b.sum() - edit_a.sum()),
        "a_cer": float(edit_a.sum() / total_chars),
        "b_cer": float(edit_b.sum() / total_chars),
        "delta_cer": float((edit_b.sum() - edit_a.sum()) / total_chars),
        "delta_cer_ci95": ci95(d_cer_boot),
        "mcnemar": mc,
    }


def eval_equal_coverage_gate(
    rows: list[dict[str, Any]],
    pair_a: str,
    pair_b: str,
    single_m: str,
    score_thr: float = 0.95,
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Compare Dual Consensus Gate (A == B & both >= score_thr) vs Single model at exact same coverage K."""
    n = len(rows)
    pair_acc_mask = np.array([
        (r[f"{pair_a}_text"] == r[f"{pair_b}_text"])
        and float(r[f"{pair_a}_score"]) >= score_thr
        and float(r[f"{pair_b}_score"]) >= score_thr
        for r in rows
    ], dtype=bool)
    # When A == B, pair_ok == exact of A == exact of B
    pair_ok_all = np.array([int(r[f"{pair_b}_exact"]) for r in rows], dtype=int)
    single_ok_all = np.array([int(r[f"{single_m}_exact"]) for r in rows], dtype=int)
    single_scores = np.array([float(r[f"{single_m}_score"]) for r in rows], dtype=float)

    k = int(pair_acc_mask.sum())
    order = np.argsort(-single_scores, kind="mergesort")
    kth_score = float(single_scores[order[k - 1]])
    next_score = float(single_scores[order[k]]) if k < n else -1.0
    n_gt = int(np.sum(single_scores > kth_score))
    n_eq = int(np.sum(single_scores == kth_score))
    n_ge = int(np.sum(single_scores >= kth_score))
    has_tie_at_cutoff = (n_ge != k)

    # Single gate mask at exact cutoff (when no tie, score >= kth_score selects exact top K)
    single_top_mask = np.zeros(n, dtype=bool)
    single_top_mask[order[:k]] = True
    if not has_tie_at_cutoff:
        assert np.array_equal(single_top_mask, single_scores >= kth_score)

    # Point metrics
    p_ok = int(np.sum(pair_acc_mask & (pair_ok_all == 1)))
    p_err = k - p_ok
    s_ok = int(np.sum(single_top_mask & (single_ok_all == 1)))
    s_err = k - s_ok

    p_acc = p_ok / k
    p_leak = p_err / k
    s_acc = s_ok / k
    s_leak = s_err / k

    # Overlap & symmetric difference
    both_acc = pair_acc_mask & single_top_mask
    only_pair = pair_acc_mask & (~single_top_mask)
    only_single = (~pair_acc_mask) & single_top_mask

    # Paired leaked-error indicator across all n = 646 images:
    # I_leaked = 1 if accepted by gate AND wrong, else 0.
    # Because both gates accept the exact same K samples, paired McNemar on I_leaked tests
    # whether the dual consensus gate leaks fewer errors at identical coverage!
    p_leaked_vec = (pair_acc_mask & (pair_ok_all == 0)).astype(int)
    s_leaked_vec = (single_top_mask & (single_ok_all == 0)).astype(int)
    # "pair wins" = single leaked & pair did not leak; "single wins" = pair leaked & single did not leak
    pair_catches_single_leaks = int(np.sum((s_leaked_vec == 1) & (p_leaked_vec == 0)))
    single_catches_pair_leaks = int(np.sum((p_leaked_vec == 1) & (s_leaked_vec == 0)))
    mc_leaked = mcnemar_exact(pair_catches_single_leaks, single_catches_pair_leaks)

    # Bootstrap 1: Fixed-threshold operational bootstrap (pair gate vs single score >= kth_score)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))

    p_m_b = pair_acc_mask[idx_mat]
    p_ok_b = (pair_acc_mask & (pair_ok_all == 1))[idx_mat].sum(axis=1)
    p_n_b = p_m_b.sum(axis=1)
    p_err_b = p_n_b - p_ok_b
    p_acc_b = p_ok_b / p_n_b
    p_leak_b = p_err_b / p_n_b
    p_ov_err_b = p_err_b / n

    s_m_b = single_top_mask[idx_mat]
    s_ok_b = (single_top_mask & (single_ok_all == 1))[idx_mat].sum(axis=1)
    s_n_b = s_m_b.sum(axis=1)
    s_err_b = s_n_b - s_ok_b
    s_acc_b = s_ok_b / s_n_b
    s_leak_b = s_err_b / s_n_b
    s_ov_err_b = s_err_b / n

    # Bootstrap 2: Within-bootstrap exact rank-matched coverage (each draw matches single's top-K_b
    # where K_b = pair's accepted count in that bootstrap sample)
    # Using exact same idx_mat so directly comparable!
    rm_s_leak_b = np.zeros(n_boot, dtype=float)
    rm_s_acc_b = np.zeros(n_boot, dtype=float)
    for b_i in range(n_boot):
        kb = int(p_n_b[b_i])
        sc = single_scores[idx_mat[b_i]]
        okv = single_ok_all[idx_mat[b_i]]
        # Deterministic tie-handling via average over tied items at cutoff if tie appears inside resample
        ord_b = np.argsort(-sc, kind="mergesort")
        thr_b = sc[ord_b[kb - 1]]
        strictly_above = sc > thr_b
        at_thr = sc == thr_b
        n_above = int(strictly_above.sum())
        rem = kb - n_above
        ok_above = float(okv[strictly_above].sum())
        ok_at = float(okv[at_thr].mean()) * rem if rem > 0 else 0.0
        ok_tot = ok_above + ok_at
        rm_s_acc_b[b_i] = ok_tot / kb
        rm_s_leak_b[b_i] = 1.0 - rm_s_acc_b[b_i]

    return {
        "pair_label": f"{pair_a} + {pair_b} (agree & both >= {score_thr})",
        "single_label": f"{single_m} top-{k} (score >= {kth_score:.4f})",
        "coverage_count": k,
        "coverage_pct": 100.0 * k / n,
        "single_cutoff_score": kth_score,
        "single_next_score": next_score,
        "tie_check": {
            "count_strictly_above_cutoff": n_gt,
            "count_equal_cutoff": n_eq,
            "count_ge_cutoff": n_ge,
            "has_tie_at_cutoff": has_tie_at_cutoff,
        },
        "pair_gate": {
            "autopass_count": k,
            "autopass_ok": p_ok,
            "autopass_err": p_err,
            "autopass_acc": p_acc,
            "autopass_acc_ci95": ci95(p_acc_b),
            "error_leakage_rate": p_leak,
            "error_leakage_rate_ci95": ci95(p_leak_b),
            "overall_leaked_error_rate": p_err / n,
            "overall_leaked_error_rate_ci95": ci95(p_ov_err_b),
        },
        "single_equal_cov_gate": {
            "autopass_count": k,
            "autopass_ok": s_ok,
            "autopass_err": s_err,
            "autopass_acc": s_acc,
            "autopass_acc_ci95_fixed_thr": ci95(s_acc_b),
            "autopass_acc_ci95_rank_matched": ci95(rm_s_acc_b),
            "error_leakage_rate": s_leak,
            "error_leakage_rate_ci95_fixed_thr": ci95(s_leak_b),
            "error_leakage_rate_ci95_rank_matched": ci95(rm_s_leak_b),
            "overall_leaked_error_rate": s_err / n,
            "overall_leaked_error_rate_ci95": ci95(s_ov_err_b),
        },
        "diff_pair_minus_single": {
            "delta_autopass_acc": p_acc - s_acc,
            "delta_autopass_acc_ci95_fixed_thr": ci95(p_acc_b - s_acc_b),
            "delta_autopass_acc_ci95_rank_matched": ci95(p_acc_b - rm_s_acc_b),
            "delta_error_leakage_rate": p_leak - s_leak,
            "delta_error_leakage_rate_ci95_fixed_thr": ci95(p_leak_b - s_leak_b),
            "delta_error_leakage_rate_ci95_rank_matched": ci95(p_leak_b - rm_s_leak_b),
            "relative_leakage_change_pct": (p_leak - s_leak) / s_leak * 100.0 if s_leak > 0 else 0.0,
            "delta_overall_leaked_err": (p_err - s_err) / n,
            "delta_overall_leaked_err_ci95": ci95(p_ov_err_b - s_ov_err_b),
        },
        "overlap_and_mcnemar_leaked_error_n646": {
            "intersection_count": int(both_acc.sum()),
            "intersection_errors_both": int(np.sum(both_acc & (pair_ok_all == 0))),
            "only_pair_accepted_count": int(only_pair.sum()),
            "only_pair_accepted_errors": int(np.sum(only_pair & (pair_ok_all == 0))),
            "only_single_accepted_count": int(only_single.sum()),
            "only_single_accepted_errors": int(np.sum(only_single & (single_ok_all == 0))),
            "mcnemar_leaked_error_n646": {
                "pair_avoids_single_leaks": pair_catches_single_leaks,
                "single_avoids_pair_leaks": single_catches_pair_leaks,
                "discordant": mc_leaked["discordant"],
                "p_exact": mc_leaked["p_exact"],
            },
        },
    }


def run_part_a3_ocr_val() -> dict[str, Any]:
    print("[Part A.3] 646 archive8 OCR validation (exploratory + Table 4.17 equal-coverage)...", flush=True)
    rows = list(csv.DictReader(EXP3_PER_CROP.open(encoding="utf-8-sig")))
    vr_rows = list(csv.DictReader(VAL_REAL_T4.open(encoding="utf-8-sig")))
    assert len(rows) == 646 and len(vr_rows) == 646
    rows.sort(key=lambda r: r["image_id"])
    vr_by_id = {r["image_id"]: r for r in vr_rows}

    # Cross-check 100% agreement between exp3_ocr_val and val_real_t4 on F & T4
    for r in rows:
        v = vr_by_id[r["image_id"]]
        assert r["gt_text"] == v["gt"]
        assert r["OCR_F_text"] == v["F"] and int(r["OCR_F_exact"]) == int(v["F_ok"])
        assert r["OCR_T4_text"] == v["T4"] and int(r["OCR_T4_exact"]) == int(v["T4_ok"])

    gt_texts = [r["gt_text"] for r in rows]
    gt_lens = np.array([len(g) for g in gt_texts], dtype=float)
    total_chars = int(gt_lens.sum())
    assert total_chars == 5254

    # Extract arrays for M0, M2, F, T4 (+ T1 from val_real_t4)
    models_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for short, col in [("M0", "OCR_M0"), ("M2", "OCR_M2"), ("F", "OCR_F"), ("T4", "OCR_T4")]:
        ex = np.array([int(r[f"{col}_exact"]) for r in rows], dtype=int)
        ed = np.array([lev(r[f"{col}_text"], r["gt_text"]) for r in rows], dtype=int)
        models_data[short] = (ex, ed)
    # T1 reference from val_real_t4
    t1_ex = np.array([int(vr_by_id[r["image_id"]]["T1_ok"]) for r in rows], dtype=int)
    t1_ed = np.array([int(vr_by_id[r["image_id"]]["T1_edit"]) for r in rows], dtype=int)
    models_data["T1_ref15nov"] = (t1_ex, t1_ed)

    # Assert exact reproduction of Table 4.6
    expected_val = {"M0": (514, 343), "M2": (526, 345), "F": (523, 333), "T4": (530, 310), "T1_ref15nov": (530, 319)}
    for m, (exp_ok, exp_ed) in expected_val.items():
        ex, ed = models_data[m]
        assert int(ex.sum()) == exp_ok and int(ed.sum()) == exp_ed, f"Val mismatch {m}: {ex.sum()}/{ed.sum()}"

    # Single-model bootstrap 95% CI
    single_stats = {}
    for m in ["M0", "M2", "F", "T4", "T1_ref15nov"]:
        ex, ed = models_data[m]
        rng = np.random.default_rng(SEED)
        idx_mat = rng.integers(0, len(rows), size=(N_BOOT, len(rows)))
        acc_b = ex[idx_mat].mean(axis=1)
        cer_b = ed[idx_mat].sum(axis=1) / gt_lens[idx_mat].sum(axis=1)
        single_stats[m] = {
            "samples": len(rows),
            "exact_matches": int(ex.sum()),
            "exact_acc": float(ex.mean()),
            "exact_acc_ci95": ci95(acc_b),
            "total_edit": int(ed.sum()),
            "total_chars": total_chars,
            "cer": float(ed.sum() / total_chars),
            "cer_ci95": ci95(cer_b),
        }

    # Main chain 6 pairwise comparisons + Holm (6-pair family & 3-pair adjacent family)
    pair_specs = [
        ("M2_vs_M0", "M0", "M2"),
        ("F_vs_M0", "M0", "F"),
        ("T4_vs_M0", "M0", "T4"),
        ("F_vs_M2", "M2", "F"),
        ("T4_vs_M2", "M2", "T4"),
        ("T4_vs_F", "F", "T4"),
    ]
    main_pairs = {}
    for label, a_m, b_m in pair_specs:
        ex_a, ed_a = models_data[a_m]
        ex_b, ed_b = models_data[b_m]
        main_pairs[label] = {
            "model_a": a_m,
            "model_b": b_m,
            **ocr_pair_stats(gt_lens, ex_a, ed_a, ex_b, ed_b, seed=SEED, n_boot=N_BOOT),
        }

    # Holm 6-pair family
    keys6 = [p[0] for p in pair_specs]
    p6_holm = holm_adjust([main_pairs[k]["mcnemar"]["p_exact"] for k in keys6])
    for k, ph in zip(keys6, p6_holm):
        main_pairs[k]["p_holm_6pair_all"] = float(ph)

    # Holm 3-pair sequential adjacent chain family: M2 vs M0, F vs M2, T4 vs F
    keys3 = ["M2_vs_M0", "F_vs_M2", "T4_vs_F"]
    p3_holm = holm_adjust([main_pairs[k]["mcnemar"]["p_exact"] for k in keys3])
    for k, ph in zip(keys3, p3_holm):
        main_pairs[k]["p_holm_3pair_adjacent"] = float(ph)

    # Reference T4 vs T1 (15/11)
    t4_vs_t1 = ocr_pair_stats(gt_lens, *models_data["T1_ref15nov"], *models_data["T4"], seed=SEED, n_boot=N_BOOT)
    assert t4_vs_t1["mcnemar"]["b_wins"] == 6 and t4_vs_t1["mcnemar"]["a_wins"] == 6

    # Practical OCR combinations (Cascade & Format+ScoreMax + ScoreMax; NO McNemar on Oracle!)
    def build_combo_preds(kind: str, a_col: str, b_col: str, gate_thr: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        ex_out, ed_out = [], []
        for r in rows:
            gt = r["gt_text"]
            ta, tb = r[f"{a_col}_text"], r[f"{b_col}_text"]
            sa, sb = float(r[f"{a_col}_score"]), float(r[f"{b_col}_score"])
            if kind == "cascade_score":
                # Primary is a_col, secondary is b_col; trigger when primary score < gate_thr
                if sa < gate_thr:
                    pick = ta if sa >= sb else tb
                else:
                    pick = ta
            elif kind == "scoremax":
                pick = ta if sa >= sb else tb
            elif kind == "format_scoremax":
                va, vb = valid_vn(ta), valid_vn(tb)
                if va and not vb:
                    pick = ta
                elif vb and not va:
                    pick = tb
                else:
                    pick = ta if sa >= sb else tb
            else:
                raise ValueError(kind)
            ex_out.append(int(pick == gt))
            ed_out.append(lev(pick, gt))
        return np.array(ex_out, dtype=int), np.array(ed_out, dtype=int)

    casc_t4_m0 = build_combo_preds("cascade_score", "OCR_T4", "OCR_M0", 0.90)
    fmt_m0_m2 = build_combo_preds("format_scoremax", "OCR_M0", "OCR_M2")
    fmt_m0_t4 = build_combo_preds("format_scoremax", "OCR_M0", "OCR_T4")
    smax_m0_m2 = build_combo_preds("scoremax", "OCR_M0", "OCR_M2")
    smax_m0_t4 = build_combo_preds("scoremax", "OCR_M0", "OCR_T4")

    # Verify exact reproduction with exp3 & exp4 CSVs
    assert int(casc_t4_m0[0].sum()) == 532 and int(casc_t4_m0[1].sum()) == 304
    assert int(fmt_m0_m2[0].sum()) == 527 and int(fmt_m0_m2[1].sum()) == 325
    assert int(fmt_m0_t4[0].sum()) == 531 and int(fmt_m0_t4[1].sum()) == 312
    assert int(smax_m0_m2[0].sum()) == 526 and int(smax_m0_m2[1].sum()) == 326
    assert int(smax_m0_t4[0].sum()) == 531 and int(smax_m0_t4[1].sum()) == 305

    practical_combos = {
        "Cascade_T4_to_M0_lt090_vs_T4": {
            "trigger_count": int(sum(float(r["OCR_T4_score"]) < 0.90 for r in rows)),
            "trigger_rate_pct": 100.0 * sum(float(r["OCR_T4_score"]) < 0.90 for r in rows) / len(rows),
            **ocr_pair_stats(gt_lens, *models_data["T4"], *casc_t4_m0, seed=SEED, n_boot=N_BOOT),
        },
        "FormatScoreMax_M0_M2_vs_M2": ocr_pair_stats(gt_lens, *models_data["M2"], *fmt_m0_m2, seed=SEED, n_boot=N_BOOT),
        "FormatScoreMax_M0_M2_vs_M0": ocr_pair_stats(gt_lens, *models_data["M0"], *fmt_m0_m2, seed=SEED, n_boot=N_BOOT),
        "FormatScoreMax_M0_T4_vs_T4": ocr_pair_stats(gt_lens, *models_data["T4"], *fmt_m0_t4, seed=SEED, n_boot=N_BOOT),
        "ScoreMax_M0_M2_vs_M2": ocr_pair_stats(gt_lens, *models_data["M2"], *smax_m0_m2, seed=SEED, n_boot=N_BOOT),
        "ScoreMax_M0_T4_vs_T4": ocr_pair_stats(gt_lens, *models_data["T4"], *smax_m0_t4, seed=SEED, n_boot=N_BOOT),
    }

    # Oracle complementary counts ONLY (NO McNemar!)
    ex_m0, _ = models_data["M0"]
    ex_m2, _ = models_data["M2"]
    ex_t4, _ = models_data["T4"]
    oracle_m0_m2 = int(np.sum((ex_m0 == 1) | (ex_m2 == 1)))
    oracle_m0_t4 = int(np.sum((ex_m0 == 1) | (ex_t4 == 1)))
    comp_m0_over_m2 = int(np.sum((ex_m0 == 1) & (ex_m2 == 0)))
    comp_m0_over_t4 = int(np.sum((ex_m0 == 1) & (ex_t4 == 0)))
    assert oracle_m0_m2 == 533 and comp_m0_over_m2 == 7
    assert oracle_m0_t4 == 542 and comp_m0_over_t4 == 12
    oracle_descriptive_only = {
        "note": "Oracle is a theoretical upper bound (0 losses by construction); McNemar is intentionally NOT computed.",
        "Oracle_M0_M2": {
            "exact_matches": oracle_m0_m2,
            "exact_acc": oracle_m0_m2 / len(rows),
            "complementary_m0_correct_when_m2_wrong": comp_m0_over_m2,
        },
        "Oracle_M0_T4": {
            "exact_matches": oracle_m0_t4,
            "exact_acc": oracle_m0_t4 / len(rows),
            "complementary_m0_correct_when_t4_wrong": comp_m0_over_t4,
        },
    }

    # Table 4.17: All 8 rows with bootstrap 95% CIs + Equal-coverage comparisons
    table_4_17_rows = {}
    for m_short, m_col in [("M0", "OCR_M0"), ("M2", "OCR_M2"), ("F", "OCR_F"), ("T4", "OCR_T4")]:
        acc_mask = np.array([float(r[f"{m_col}_score"]) >= 0.95 for r in rows], dtype=bool)
        ok_vec = np.array([int(r[f"{m_col}_exact"]) for r in rows], dtype=int)
        k = int(acc_mask.sum())
        ok_k = int(np.sum(acc_mask & (ok_vec == 1)))
        rng = np.random.default_rng(SEED)
        idx_mat = rng.integers(0, len(rows), size=(N_BOOT, len(rows)))
        kn = acc_mask[idx_mat].sum(axis=1)
        kok = (acc_mask & (ok_vec == 1))[idx_mat].sum(axis=1)
        table_4_17_rows[f"Single_{m_short}_ge095"] = {
            "autopass_count": k, "coverage_pct": 100.0 * k / len(rows),
            "autopass_ok": ok_k, "autopass_err": k - ok_k,
            "autopass_acc": ok_k / k, "autopass_acc_ci95": ci95(kok / kn),
            "error_leakage_rate": (k - ok_k) / k, "error_leakage_rate_ci95": ci95((kn - kok) / kn),
        }
    for label, a_col, b_col in [
        ("Consensus_M0_M2_ge095", "OCR_M0", "OCR_M2"),
        ("Consensus_M2_T4_ge095", "OCR_M2", "OCR_T4"),
        ("Consensus_F_T4_ge095", "OCR_F", "OCR_T4"),
        ("Consensus_M0_T4_ge095", "OCR_M0", "OCR_T4"),
    ]:
        acc_mask = np.array([
            r[f"{a_col}_text"] == r[f"{b_col}_text"]
            and float(r[f"{a_col}_score"]) >= 0.95
            and float(r[f"{b_col}_score"]) >= 0.95
            for r in rows
        ], dtype=bool)
        ok_vec = np.array([int(r[f"{b_col}_exact"]) for r in rows], dtype=int)
        k = int(acc_mask.sum())
        ok_k = int(np.sum(acc_mask & (ok_vec == 1)))
        rng = np.random.default_rng(SEED)
        idx_mat = rng.integers(0, len(rows), size=(N_BOOT, len(rows)))
        kn = acc_mask[idx_mat].sum(axis=1)
        kok = (acc_mask & (ok_vec == 1))[idx_mat].sum(axis=1)
        table_4_17_rows[label] = {
            "autopass_count": k, "coverage_pct": 100.0 * k / len(rows),
            "autopass_ok": ok_k, "autopass_err": k - ok_k,
            "autopass_acc": ok_k / k, "autopass_acc_ci95": ci95(kok / kn),
            "error_leakage_rate": (k - ok_k) / k, "error_leakage_rate_ci95": ci95((kn - kok) / kn),
        }

    # Verify Table 4.17 point numbers
    assert table_4_17_rows["Single_T4_ge095"]["autopass_count"] == 541 and table_4_17_rows["Single_T4_ge095"]["autopass_ok"] == 513
    assert table_4_17_rows["Consensus_M0_T4_ge095"]["autopass_count"] == 505 and table_4_17_rows["Consensus_M0_T4_ge095"]["autopass_ok"] == 488
    assert table_4_17_rows["Consensus_M0_M2_ge095"]["autopass_count"] == 517 and table_4_17_rows["Consensus_M0_M2_ge095"]["autopass_ok"] == 492

    equal_coverage = {
        "M0_T4_vs_T4_equal_cov_505": eval_equal_coverage_gate(rows, "OCR_M0", "OCR_T4", "OCR_T4", 0.95, SEED, N_BOOT),
        "M0_M2_vs_M2_equal_cov_517": eval_equal_coverage_gate(rows, "OCR_M0", "OCR_M2", "OCR_M2", 0.95, SEED, N_BOOT),
        "M2_T4_vs_T4_equal_cov_522": eval_equal_coverage_gate(rows, "OCR_M2", "OCR_T4", "OCR_T4", 0.95, SEED, N_BOOT),
        "F_T4_vs_T4_equal_cov_525": eval_equal_coverage_gate(rows, "OCR_F", "OCR_T4", "OCR_T4", 0.95, SEED, N_BOOT),
    }

    return {
        "dataset": "archive8 OCR validation (646 real crops, 5,254 GT chars; batch-confirmed labels)",
        "role": "validation / exploratory (subject to model-selection bias; NOT locked test)",
        "verified_exp3_vs_val_real_t4_zero_diff": True,
        "single_models": single_stats,
        "main_chain_pairwise": main_pairs,
        "reference_T4_vs_T1_15nov": t4_vs_t1,
        "practical_combinations": practical_combos,
        "oracle_descriptive_only": oracle_descriptive_only,
        "table_4_17_gates_with_ci": table_4_17_rows,
        "table_4_17_equal_coverage_comparisons": equal_coverage,
    }


# ---------------------------------------------------------------------------
# PART A.4 — 654 Archive8 OCR Locked Test (READ-ONLY exact re-verification)
# ---------------------------------------------------------------------------
def run_part_a4_ocr_test_recheck() -> dict[str, Any]:
    print("[Part A.4] 654 archive8 OCR locked test (read-only re-verification of published results)...", flush=True)
    rows = list(csv.DictReader(OCR_TEST_CSV.open(encoding="utf-8-sig")))
    official = json.loads(OCR_TEST_SUMMARY.read_text(encoding="utf-8"))
    assert len(rows) == 654

    gt_lens = np.array([len(r["gt_text"]) for r in rows], dtype=float)
    assert int(gt_lens.sum()) == 5317

    # Reproduce exact RNG stream from scripts/evaluate_ocr_test_holdout.py:L261-272
    rng = np.random.default_rng(SEED)
    model_names = ["F", "M2_refine2", "M2", "M0"]
    recomputed_models = {}
    max_abs_diff = 0.0

    for m in model_names:
        ex = np.array([int(r[f"{m}_exact"]) for r in rows], dtype=float)
        ed = np.array([int(r[f"{m}_edit"]) for r in rows], dtype=float)
        accs, cers = [], []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(rows), len(rows))
            accs.append(ex[idx].mean())
            cers.append(ed[idx].sum() / gt_lens[idx].sum())
        acc_ci = [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]
        cer_ci = [float(np.percentile(cers, 2.5)), float(np.percentile(cers, 97.5))]
        acc_pt = float(ex.mean())
        cer_pt = float(ed.sum() / gt_lens.sum())

        off_m = official["results"][m]
        assert int(ex.sum()) == off_m["metrics"]["exact_matches"]
        assert int(ed.sum()) == off_m["metrics"]["edit_distance"]
        for got, exp in [
            (acc_pt, off_m["metrics"]["exact_accuracy"]),
            (cer_pt, off_m["metrics"]["cer"]),
            (acc_ci[0], off_m["ci"]["exact_accuracy_ci95"][0]),
            (acc_ci[1], off_m["ci"]["exact_accuracy_ci95"][1]),
            (cer_ci[0], off_m["ci"]["cer_ci95"][0]),
            (cer_ci[1], off_m["ci"]["cer_ci95"][1]),
        ]:
            max_abs_diff = max(max_abs_diff, abs(got - exp))

        recomputed_models[m] = {
            "exact_matches": int(ex.sum()),
            "exact_accuracy": acc_pt,
            "exact_accuracy_ci95": acc_ci,
            "edit_distance": int(ed.sum()),
            "cer": cer_pt,
            "cer_ci95": cer_ci,
        }

    pair_order = [
        ("F_vs_M0", "M0", "F"),
        ("M2_vs_M0", "M0", "M2"),
        ("M2_refine2_vs_M0", "M0", "M2_refine2"),
        ("F_vs_M2_refine2", "M2_refine2", "F"),
    ]
    recomputed_pairs = {}
    for pname, a_m, b_m in pair_order:
        ex_a = np.array([int(r[f"{a_m}_exact"]) for r in rows], dtype=int)
        ex_b = np.array([int(r[f"{b_m}_exact"]) for r in rows], dtype=int)
        ed_a = np.array([int(r[f"{a_m}_edit"]) for r in rows], dtype=float)
        ed_b = np.array([int(r[f"{b_m}_edit"]) for r in rows], dtype=float)
        mc = mcnemar_exact(int(np.sum((ex_b == 1) & (ex_a == 0))), int(np.sum((ex_a == 1) & (ex_b == 0))))
        diffs = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(rows), len(rows))
            diffs.append((ed_b[idx].sum() - ed_a[idx].sum()) / gt_lens[idx].sum())
        d_cer = float((ed_b.sum() - ed_a.sum()) / gt_lens.sum())
        d_cer_ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

        off_p = official["paired"][pname]
        assert mc["b_wins"] == off_p["fixed_by_b"] and mc["a_wins"] == off_p["broken_by_b"]
        for got, exp in [
            (mc["p_exact"], off_p["mcnemar_exact_p"]),
            (d_cer, off_p["cer_diff_b_minus_a"]),
            (d_cer_ci[0], off_p["cer_diff_ci95"][0]),
            (d_cer_ci[1], off_p["cer_diff_ci95"][1]),
        ]:
            max_abs_diff = max(max_abs_diff, abs(got - exp))

        recomputed_pairs[pname] = {
            "fixed_by_b": mc["b_wins"],
            "broken_by_b": mc["a_wins"],
            "discordant": mc["discordant"],
            "mcnemar_exact_p": mc["p_exact"],
            "edit_distance_diff": int(ed_b.sum() - ed_a.sum()),
            "cer_diff_b_minus_a": d_cer,
            "cer_diff_ci95": d_cer_ci,
        }

    p_holm_4 = holm_adjust([recomputed_pairs[p[0]]["mcnemar_exact_p"] for p in pair_order])
    for (pname, _, _), ph in zip(pair_order, p_holm_4):
        recomputed_pairs[pname]["mcnemar_p_holm_4"] = float(ph)

    assert max_abs_diff < 1e-12, f"OCR test recheck drift: {max_abs_diff}"
    return {
        "dataset": "archive8 OCR locked test (654 real crops, 5,317 GT chars; opened once 2026-11-10; READ-ONLY verification)",
        "role": "confirmatory_locked_test (exact reproduction only; NO new post-hoc tests added)",
        "max_abs_diff_vs_official_summary_json": max_abs_diff,
        "exact_match_confirmed": True,
        "models": recomputed_models,
        "paired_4_published": recomputed_pairs,
    }


# ---------------------------------------------------------------------------
# PART B.5 — 162 Street-Eval Pairwise Detection (Table 4.16, imgsz 1280)
# ---------------------------------------------------------------------------
def iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match_preds_det(preds, gts, thr: float = 0.5):
    used, tp, fp = set(), [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        best, bj = thr, -1
        for gj, g in enumerate(gts):
            if gj in used:
                continue
            v = iou_xyxy(preds[pi][0], g)
            if v >= best:
                best, bj = v, gj
        if bj >= 0:
            used.add(bj)
            tp.append((pi, bj, best))
        else:
            fp.append(pi)
    fn = [j for j in range(len(gts)) if j not in used]
    return tp, fp, fn


def apply_nms_det(preds, iou_thr: float = 0.55):
    import torch
    from torchvision.ops import nms
    if not preds:
        return []
    boxes = torch.tensor([p[0] for p in preds], dtype=torch.float32)
    scores = torch.tensor([p[1] for p in preds], dtype=torch.float32)
    keep = nms(boxes, scores, iou_thr).tolist()
    return [preds[i] for i in keep]


def apply_wbf_det(preds_list, weights, iou_thr: float = 0.55, score_thr: float = 0.25):
    weighted_boxes = []
    for model_idx, preds in enumerate(preds_list):
        w = weights[model_idx]
        for box, conf in preds:
            weighted_boxes.append((box, conf * w, conf, w, model_idx))
    weighted_boxes.sort(key=lambda x: -x[1])
    clusters = []
    for box, w_conf, raw_conf, w, midx in weighted_boxes:
        best_iou, best_ci = iou_thr, -1
        for ci, cl in enumerate(clusters):
            v = iou_xyxy(box, cl["fused_box"])
            if v >= best_iou:
                best_iou, best_ci = v, ci
        if best_ci < 0:
            clusters.append({"items": [(box, w_conf)], "fused_box": list(box), "models": {midx}})
        else:
            cl = clusters[best_ci]
            cl["items"].append((box, w_conf))
            cl["models"].add(midx)
            total_w = sum(wc for _, wc in cl["items"])
            if total_w > 0:
                cl["fused_box"] = [sum(b[k] * wc for b, wc in cl["items"]) / total_w for k in range(4)]
    denom = sum(weights)
    out = []
    for cl in clusters:
        fused_conf = min(1.0, sum(wc for _, wc in cl["items"]) / denom)
        if fused_conf >= score_thr:
            out.append((cl["fused_box"], fused_conf))
    out.sort(key=lambda x: -x[1])
    return out


def apply_consensus_1to1(preds0, preds1, iou_thr: float = 0.50):
    """Exact 1-to-1 greedy consensus matching exp2_pairwise_det_street.py (mode='m1_box')."""
    used1 = set()
    out = []
    for b0, c0 in sorted(preds0, key=lambda x: -x[1]):
        best, bj = iou_thr, -1
        for j, (b1, c1) in enumerate(preds1):
            if j in used1:
                continue
            v = iou_xyxy(b0, b1)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used1.add(bj)
            b1, c1 = preds1[bj]
            out.append((b1, (c0 + c1) / 2.0))
    return out


def two_zone_filter(p1, p0, hi_thr: float, lo_thr: float, m0_thr: float, iou_thr: float = 0.50):
    """Exact two-zone filter matching exp4_practical_combinations.py."""
    out = []
    for b1, c1 in p1:
        if c1 >= hi_thr:
            out.append((b1, c1))
        elif c1 >= lo_thr:
            if any(iou_xyxy(b1, b0) >= iou_thr for b0, c0 in p0 if c0 >= m0_thr):
                out.append((b1, c1))
    return out


def run_part_b5_street_pairwise() -> dict[str, Any]:
    print("[Part B.5] 162 street-eval pairwise detection (Table 4.16, imgsz 1280)...", flush=True)
    d5_path, d5_sha = DET_CKPTS["D5"]
    d6_path, d6_sha = DET_CKPTS["D6"]
    if not (STREET_ROOT.is_dir() and d5_path.is_file() and d6_path.is_file()):
        return {"status": "missing_local_assets"}
    assert sha256_file(d5_path) == d5_sha
    assert sha256_file(d6_path) == d6_sha

    from ultralytics import YOLO

    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((STREET_ROOT / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]
    assert len(recs) == 162

    raw_preds: dict[str, list[list[tuple[list[float], float]]]] = {}
    lat_ms: dict[str, float] = {}
    for name, ckpt in [("D5", d5_path), ("D6", d6_path)]:
        model = YOLO(str(ckpt))
        for r in recs[:2]:
            model.predict(r["source_path"], imgsz=1280, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu")
        preds_all = []
        t_list = []
        for r in recs:
            t0 = time.perf_counter()
            res = model.predict(r["source_path"], imgsz=1280, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu")[0]
            t_list.append((time.perf_counter() - t0) * 1000.0)
            preds_all.append([(b, float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())])
        raw_preds[name] = preds_all
        lat_ms[name] = float(np.mean(t_list))
        print(f"  [B.5] {name}@1280 finished ({lat_ms[name]:.1f} ms/img)", flush=True)

    d5_25 = [[(b, c) for b, c in p if c >= 0.25] for p in raw_preds["D5"]]
    d6_25 = [[(b, c) for b, c in p if c >= 0.25] for p in raw_preds["D6"]]

    strategy_preds = {
        "Single_D5": d5_25,
        "Single_D6": d6_25,
        "Union_NMS": [apply_nms_det(a + b, 0.55) for a, b in zip(d5_25, d6_25)],
        "WBF_Weighted_035_065": [apply_wbf_det([a, b], [0.35, 0.65], 0.55, 0.25) for a, b in zip(raw_preds["D5"], raw_preds["D6"])],
        "Consensus_1to1": [apply_consensus_1to1(a, b, 0.50) for a, b in zip(d5_25, d6_25)],
        "TwoZone_045": [two_zone_filter(p1, p0, 0.45, 0.25, 0.25, 0.50) for p1, p0 in zip(raw_preds["D6"], raw_preds["D5"])],
        "TwoZone_035": [two_zone_filter(p1, p0, 0.35, 0.15, 0.25, 0.50) for p1, p0 in zip(raw_preds["D6"], raw_preds["D5"])],
        # Supplemental strategies from exp4 for completeness
        "TwoZone_040": [two_zone_filter(p1, p0, 0.40, 0.20, 0.25, 0.50) for p1, p0 in zip(raw_preds["D6"], raw_preds["D5"])],
        "Consensus_many_to_one_exp4": [two_zone_filter(p1, p0, 2.0, 0.25, 0.25, 0.50) for p1, p0 in zip(raw_preds["D6"], raw_preds["D5"])],
    }

    # Exact assertions against Table 4.16 (chuong-4.md:L351-357)
    expected_table_4_16 = {
        "Single_D5": (259, 381, 102),
        "Single_D6": (256, 111, 105),
        "Union_NMS": (282, 387, 79),
        "WBF_Weighted_035_065": (260, 132, 101),
        "Consensus_1to1": (232, 61, 129),
        "TwoZone_045": (246, 77, 115),
        "TwoZone_035": (261, 115, 100),
        "TwoZone_040": (251, 93, 110),
        "Consensus_many_to_one_exp4": (232, 63, 129),
    }

    all_vids = sorted({r["group_id"] for r in recs})
    human_vids = sorted({r["group_id"] for r in recs if r.get("class_checks", {}).get("0", {}).get("kind") == "human"})
    assert len(all_vids) == 18 and len(human_vids) == 8

    per_video_by_strat: dict[str, dict[str, dict[str, int]]] = {}
    per_video_human_by_strat: dict[str, dict[str, dict[str, int]]] = {}
    per_image_by_strat: dict[str, list[dict[str, Any]]] = {}
    strategy_totals: dict[str, dict[str, Any]] = {}

    for sname, spreds in strategy_preds.items():
        vid_all = {v: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0} for v in all_vids}
        vid_hum = {v: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0} for v in human_vids}
        img_rows = []
        tot_tp = tot_fp = tot_fn = 0
        for r, preds in zip(recs, spreds):
            gts = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
            tp_m, fp_m, fn_m = match_preds_det(preds, gts, thr=0.5)
            tp, fp, fn = len(tp_m), len(fp_m), len(fn_m)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            v = r["group_id"]
            is_h = r.get("class_checks", {}).get("0", {}).get("kind") == "human"
            vid_all[v]["images"] += 1
            vid_all[v]["gt"] += len(gts)
            vid_all[v]["tp"] += tp
            vid_all[v]["fp"] += fp
            vid_all[v]["fn"] += fn
            if is_h:
                vid_hum[v]["images"] += 1
                vid_hum[v]["gt"] += len(gts)
                vid_hum[v]["tp"] += tp
                vid_hum[v]["fp"] += fp
                vid_hum[v]["fn"] += fn
            img_rows.append({
                "image_id": r["image_id"],
                "video": v,
                "is_human": is_h,
                "gt": len(gts),
                "n_preds": len(preds),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })

        exp_tp, exp_fp, exp_fn = expected_table_4_16[sname]
        assert (tot_tp, tot_fp, tot_fn) == (exp_tp, exp_fp, exp_fn), (
            f"Table 4.16 mismatch on {sname}: got {(tot_tp, tot_fp, tot_fn)} vs expected {(exp_tp, exp_fp, exp_fn)}"
        )
        per_video_by_strat[sname] = vid_all
        per_video_human_by_strat[sname] = vid_hum
        per_image_by_strat[sname] = img_rows
        strategy_totals[sname] = det_metrics(tot_tp, tot_fp, tot_fn, len(recs))

    # Save street_pairwise_per_video.json
    per_video_payload = {
        "meta": {
            "dataset": str(STREET_ROOT),
            "images": 162,
            "gt_plates": 361,
            "videos": 18,
            "imgsz": 1280,
            "conf_raw": 0.05,
            "nms_iou": 0.70,
            "match_iou": 0.50,
            "checkpoints": {
                "D5": {"path": str(d5_path), "sha256": d5_sha},
                "D6": {"path": str(d6_path), "sha256": d6_sha},
            },
            "latency_ms_cpu": lat_ms,
            "table_4_16_exact_match": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "totals": strategy_totals,
        "per_video": {
            sname: {
                v: det_metrics(c["tp"], c["fp"], c["fn"], c["images"])
                for v, c in per_video_by_strat[sname].items()
            }
            for sname in strategy_preds
        },
        "per_image": per_image_by_strat,
    }
    (OUT_DIR / "street_pairwise_per_video.json").write_text(
        json.dumps(per_video_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Paired comparisons vs Single_D6 (cluster bootstrap 18 videos + Wilcoxon 18 videos)
    comp_targets = [
        ("TwoZone_045_minus_D6", "TwoZone_045"),
        ("TwoZone_035_minus_D6", "TwoZone_035"),
        ("Consensus_1to1_minus_D6", "Consensus_1to1"),
        ("TwoZone_040_minus_D6", "TwoZone_040"),
        ("WBF_Weighted_minus_D6", "WBF_Weighted_035_065"),
        ("Union_NMS_minus_D6", "Union_NMS"),
    ]
    vs_d6 = {}
    vs_d6_human8 = {}
    for label, sname in comp_targets:
        vs_d6[label] = {
            "strategy": sname,
            "baseline": "Single_D6",
            "cluster_bootstrap_18_videos": cluster_bootstrap_det_diff(
                all_vids, per_video_by_strat["Single_D6"], per_video_by_strat[sname], seed=SEED, n_boot=N_BOOT
            ),
            "wilcoxon_18_videos": per_video_wilcoxon_bundle(
                all_vids, per_video_by_strat["Single_D6"], per_video_by_strat[sname]
            ),
        }
        if sname in ("TwoZone_045", "TwoZone_035", "Consensus_1to1"):
            vs_d6_human8[label] = {
                "strategy": sname,
                "baseline": "Single_D6",
                "cluster_bootstrap_8_videos_indicative": cluster_bootstrap_det_diff(
                    human_vids, per_video_human_by_strat["Single_D6"], per_video_human_by_strat[sname], seed=SEED, n_boot=N_BOOT
                ),
                "wilcoxon_and_sign_8_videos": per_video_wilcoxon_bundle(
                    human_vids, per_video_human_by_strat["Single_D6"], per_video_human_by_strat[sname]
                ),
            }

    return {
        "status": "completed",
        "table_4_16_exact_match": True,
        "output_file": "artifacts/thesis-stats-20261215/street_pairwise_per_video.json",
        "latency_ms_cpu": lat_ms,
        "totals": strategy_totals,
        "comparisons_vs_D6_18_videos": vs_d6,
        "comparisons_vs_D6_human_8_videos": vs_d6_human8,
    }


# ---------------------------------------------------------------------------
# PART B.6 — 109 BDD100K Background Holdout (Table 4.4: D3 vs D5 vs D6)
# ---------------------------------------------------------------------------
def run_part_b6_bdd109() -> dict[str, Any]:
    print("[Part B.6] 109 BDD100K background holdout (Table 4.4: D3 vs D5 vs D6)...", flush=True)
    master_csv = BDD109_ROOT / "master_split.csv"
    if not (master_csv.is_file() and all(p.is_file() for p, _ in DET_CKPTS.values())):
        return {"status": "missing_local_assets"}
    for name, (p, expected_sha) in DET_CKPTS.items():
        assert sha256_file(p) == expected_sha, f"SHA mismatch for {name}"

    if str(BG_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(BG_RUNTIME_DIR))
    import cv2
    import plate_geometry_augmentation as geometry
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.nms import non_max_suppression

    bg_rows = [
        r for r in csv.DictReader(master_csv.open(encoding="utf-8-sig"))
        if r["partition"] == "background_holdout"
    ]
    assert len(bg_rows) == 109
    assert len({r["group_id"] for r in bg_rows}) == 109

    # Decode & verify SHA-256 of all 109 images (read-only) using exact colab_background_finetune.py protocol
    tensors = []
    for r in bg_rows:
        img_path = BDD109_ROOT / r["image"]
        assert img_path.is_file(), f"Missing BDD holdout image {img_path}"
        raw_bytes = img_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == r["image_sha256"]
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert bgr is not None and bgr.shape[:2] == (int(r["height"]), int(r["width"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mat = geometry.letterbox_matrix(rgb.shape[:2])
        canvas = geometry.warp_original(rgb, mat)
        img = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / np.float32(255.0)
        tensors.append(torch.from_numpy(img).unsqueeze(0))

    thresholds = (0.25, 0.40, 0.50)
    per_model_scores: dict[str, list[list[float]]] = {}
    for mname in ("D3", "D5", "D6"):
        ckpt_path, _ = DET_CKPTS[mname]
        official = YOLO(str(ckpt_path))
        model = official.model.to(torch.device("cpu")).float().eval()
        all_scores = []
        for ten in tensors:
            with torch.inference_mode():
                raw = model(ten)
                det = non_max_suppression(raw, conf_thres=0.001, iou_thres=0.7, nc=1, max_det=300)[0]
            scores = [float(v) for v in det[:, 4].detach().cpu().tolist()] if len(det) else []
            all_scores.append(scores)
        per_model_scores[mname] = all_scores
        print(f"  [B.6] {mname} finished on 109 BDD holdout images", flush=True)

    # Save bdd109_per_image.csv
    csv_rows = []
    for i, r in enumerate(bg_rows):
        row_out: dict[str, Any] = {
            "image_id": r["image_id"],
            "group_id": r["group_id"],
            "source_image": r["source_image"],
            "width": int(r["width"]),
            "height": int(r["height"]),
        }
        for mname in ("D3", "D5", "D6"):
            sc = per_model_scores[mname][i]
            row_out[f"{mname}_max_conf"] = round(max(sc), 6) if sc else 0.0
            for t in thresholds:
                t_tag = f"{int(round(t * 100)):02d}"
                cnt = sum(v >= t for v in sc)
                row_out[f"{mname}_fp_{t_tag}"] = cnt
                row_out[f"{mname}_has_fp_{t_tag}"] = int(cnt > 0)
        csv_rows.append(row_out)

    csv_path = OUT_DIR / "bdd109_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    # Compute summaries & assert 100% match with Table 4.4 for D3 and D5
    expected_table_4_4 = {
        ("D3", 0.25): (78, 61),
        ("D3", 0.40): (53, 46),
        ("D3", 0.50): (40, 38),
        ("D5", 0.25): (3, 2),
        ("D5", 0.40): (2, 2),
        ("D5", 0.50): (2, 2),
    }

    by_threshold: dict[str, Any] = {}
    for t in thresholds:
        t_key = f"{t:.2f}"
        t_tag = f"{int(round(t * 100)):02d}"
        models_t = {}
        vecs_cnt: dict[str, np.ndarray] = {}
        vecs_has: dict[str, np.ndarray] = {}

        for mname in ("D3", "D5", "D6"):
            cnts = np.array([row[f"{mname}_fp_{t_tag}"] for row in csv_rows], dtype=int)
            has = np.array([row[f"{mname}_has_fp_{t_tag}"] for row in csv_rows], dtype=int)
            vecs_cnt[mname] = cnts
            vecs_has[mname] = has
            fp_tot = int(cnts.sum())
            imgs_fp = int(has.sum())
            if (mname, t) in expected_table_4_4:
                assert (fp_tot, imgs_fp) == expected_table_4_4[(mname, t)], (
                    f"Table 4.4 mismatch {mname}@{t}: got {(fp_tot, imgs_fp)} vs {expected_table_4_4[(mname, t)]}"
                )
            rng = np.random.default_rng(SEED)
            idx_mat = rng.integers(0, 109, size=(N_BOOT, 109))
            models_t[mname] = {
                "fp_total": fp_tot,
                "fp_per_image": fp_tot / 109.0,
                "fp_per_image_ci95": ci95(cnts[idx_mat].mean(axis=1)),
                "images_with_fp": imgs_fp,
                "image_fp_rate": imgs_fp / 109.0,
                "image_fp_rate_ci95": ci95(has[idx_mat].mean(axis=1)),
            }

        pairs_t = {}
        for plabel, a_m, b_m in [("D5_vs_D3", "D3", "D5"), ("D6_vs_D5", "D5", "D6"), ("D6_vs_D3", "D3", "D6")]:
            ca, cb = vecs_cnt[a_m], vecs_cnt[b_m]
            ha, hb = vecs_has[a_m], vecs_has[b_m]
            # For images_with_fp (lower is better):
            # fixed_by_b = (A had FP, B has 0 FP); broken_by_b = (A had 0 FP, B has FP)
            fixed_by_b = int(np.sum((ha == 1) & (hb == 0)))
            broken_by_b = int(np.sum((ha == 0) & (hb == 1)))
            mc = mcnemar_exact(fixed_by_b, broken_by_b)
            wx = paired_wilcoxon_and_sign(cb.tolist(), ca.tolist())

            rng = np.random.default_rng(SEED)
            idx_mat = rng.integers(0, 109, size=(N_BOOT, 109))
            d_fpi_b = cb[idx_mat].mean(axis=1) - ca[idx_mat].mean(axis=1)
            d_rate_b = hb[idx_mat].mean(axis=1) - ha[idx_mat].mean(axis=1)

            pairs_t[plabel] = {
                "model_a": a_m,
                "model_b": b_m,
                "delta_fp_total": int(cb.sum() - ca.sum()),
                "fp_change_pct": (float(cb.sum() - ca.sum()) / float(ca.sum()) * 100.0) if ca.sum() > 0 else 0.0,
                "delta_fp_per_image": float((cb.sum() - ca.sum()) / 109.0),
                "delta_fp_per_image_ci95": ci95(d_fpi_b),
                "delta_images_with_fp": int(hb.sum() - ha.sum()),
                "delta_image_fp_rate": float((hb.sum() - ha.sum()) / 109.0),
                "delta_image_fp_rate_ci95": ci95(d_rate_b),
                "mcnemar_images_with_fp": {
                    "cleared_by_b_a1_b0": fixed_by_b,
                    "new_fp_in_b_a0_b1": broken_by_b,
                    "both_fp_a1_b1": int(np.sum((ha == 1) & (hb == 1))),
                    "both_clean_a0_b0": int(np.sum((ha == 0) & (hb == 0))),
                    "discordant": mc["discordant"],
                    "p_exact": mc["p_exact"],
                },
                "wilcoxon_fp_per_image_n109": wx,
            }

        by_threshold[t_key] = {"models": models_t, "paired": pairs_t}

    return {
        "status": "completed",
        "dataset": str(BDD109_ROOT),
        "images": 109,
        "unique_group_ids": 109,
        "protocol": "Exact colab_background_finetune.py evaluate_backgrounds (640x640 square letterbox warp_original, FP32, conf_thres=0.001, NMS iou=0.70, max_det=300)",
        "table_4_4_d3_d5_exact_match": True,
        "output_csv": "artifacts/thesis-stats-20261215/bdd109_per_image.csv",
        "checkpoints": {k: {"path": str(p), "sha256": s} for k, (p, s) in DET_CKPTS.items()},
        "by_threshold": by_threshold,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------
def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_opt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def fmt_ci(val: float, ci: list[float], pct: bool = False, digits: int = 3, signed: bool = False) -> str:
    mult = 100.0 if pct else 1.0
    unit = "%" if pct else ""
    sign = "+" if signed else ""
    return f"{val * mult:{sign}.{digits}f}{unit} [{ci[0] * mult:{sign}.{digits}f}; {ci[1] * mult:{sign}.{digits}f}]{unit}"


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Báo cáo thống kê tái lập cho Chương 4 — TLCN-KLTN (2026-12-15)")
    add("")
    add(f"- **Script tái lập:** `scripts/compute_thesis_stats.py`")
    add(f"- **Seed cố định:** `{SEED}` | **Số lần bootstrap:** `{N_BOOT}` (bách phân vị 2,5%–97,5%)")
    add(f"- **Thời điểm tạo:** `{summary['meta']['created_at']}`")
    add(f"- **Nguyên tắc khóa tập test:** KHÔNG chạy lại suy luận trên 2 tập test khóa (`VNLP test 3.722 ảnh` và `archive8 OCR test 654 biển`). Mục A.4 chỉ đọc tệp `test_predictions.csv` đã lưu ngày 10/11/2026 để tái kiểm khớp 100% 4 cặp đã công bố.")
    add(f"- **Phân tách vai trò:**")
    add(f"  - **Xác nhận (Confirmatory — tập test khóa):** Mục A.4 (`654` ảnh test archive8, mở 1 lần ngày 10/11/2026).")
    add(f"  - **Khám phá / Phát triển (Validation / Dev — chịu thiên lệch chọn mô hình):** Mục A.1, A.2, A.3, B.5, B.6.")
    add("")

    # --- A.1 ---
    a1 = summary["part_a1_street_eval"]
    add("## A.1. 162 ảnh đường phố Việt Nam (`D6 vs D5`, Ultralytics `conf 0,25`, `NMS 0,70`, `IoU 0,50`)")
    add("")
    add("*Vai trò: tập phát triển ngoài miền (18 video, 361 biển; 52 ảnh đã kiểm thủ công + 110 ảnh nhãn đề xuất). Khớp 100% với 4 tệp JSON chính thức (`verified_against_official_json = true`).*")
    add("")
    add("### A.1.1. Cluster bootstrap 2.000 lần theo 18 video (cả `imgsz 1280` và `imgsz 640`)")
    add("")
    add("| Cỡ ảnh | Chỉ số | `D5` (KTC 95%) | `D6` (KTC 95%) | Hiệu `D6 − D5` (KTC 95%) |")
    add("|---|---|---|---|---|")
    for imgsz in ("1280", "640"):
        cb = a1["by_imgsz"][imgsz]["cluster_bootstrap_18_videos"]
        ma, mb, df = cb["model_a"], cb["model_b"], cb["diff_b_minus_a"]
        add(f"| `{imgsz}` | Precision | {fmt_ci(ma['precision'], ma['precision_ci95'])} | {fmt_ci(mb['precision'], mb['precision_ci95'])} | {fmt_ci(df['delta_precision'], df['delta_precision_ci95'], signed=True)} |")
        add(f"| `{imgsz}` | Recall | {fmt_ci(ma['recall'], ma['recall_ci95'])} | {fmt_ci(mb['recall'], mb['recall_ci95'])} | {fmt_ci(df['delta_recall'], df['delta_recall_ci95'], signed=True)} |")
        add(f"| `{imgsz}` | F1 | {fmt_ci(ma['f1'], ma['f1_ci95'])} | {fmt_ci(mb['f1'], mb['f1_ci95'])} | {fmt_ci(df['delta_f1'], df['delta_f1_ci95'], signed=True)} |")
        add(f"| `{imgsz}` | FP/ảnh | {fmt_ci(ma['fp_per_image'], ma['fp_per_image_ci95'])} | {fmt_ci(mb['fp_per_image'], mb['fp_per_image_ci95'])} | {fmt_ci(df['delta_fp_per_image'], df['delta_fp_per_image_ci95'], signed=True)} |")
        add(f"| `{imgsz}` | Thay đổi FP (%) | `{ma['counts']['fp']}` khung | `{mb['counts']['fp']}` khung | {df['fp_change_pct']:+.2f}% [{df['fp_change_pct_ci95'][0]:+.2f}%; {df['fp_change_pct_ci95'][1]:+.2f}%] |")
    add("")

    add("### A.1.2. Kiểm định Wilcoxon signed-rank có cặp theo 18 video (`D6 vs D5`)")
    add("")
    add("*Lưu ý: video `street_yt_lhuwnBDGcP8` có `0` biển nhãn (`gt = 0`), nên Recall và F1 kiểm định trên `G = 17` video có `gt > 0` (Precision trên `G = 18` và `G = 17` cho cùng thống kê Wilcoxon do `ΔP = 0` trên video này).*")
    add("")
    add("| Cỡ ảnh | Chỉ số | Số video `G` | Tăng / Giảm / Bằng (`D6−D5`) | Trung vị `Δ` | Wilcoxon `W` | `p` (Wilcoxon) | `p` (Exact perm) | `p` (Sign test) |")
    add("|---|---|---|---|---|---|---|---|---|")
    for imgsz in ("1280", "640"):
        wx_b = a1["by_imgsz"][imgsz]["wilcoxon_18_videos"]
        for mlabel, mkey in [("FP/ảnh", "fp_per_image"), ("Precision", "precision_all_with_pred"), ("Recall (`gt>0`)", "recall"), ("F1 (`gt>0`)", "f1")]:
            w = wx_b[mkey]
            perm_s = fmt_p(w["wilcoxon_exact_perm_p"]) if w["wilcoxon_exact_perm_p"] is not None else "—"
            add(f"| `{imgsz}` | {mlabel} | {w['n_pairs']} | {w['n_increased']} / {w['n_decreased']} / {w['n_tied']} | {w['median_diff']:+.4f} | {w['wilcoxon_stat']:.1f} | {fmt_p(w['wilcoxon_p'])} | {perm_s} | {fmt_p(w['sign_test_p'])} |")
    add("")

    add("### A.1.3. Phân tích độ nhạy trên `8` video chứa `52` ảnh đã kiểm thủ công (`113` biển)")
    add("")
    add("*Lưu ý: 2 trong 8 video là video hỗn hợp (`street_yt_Fgqq5i1o0j8`: 3/8 ảnh kiểm; `street_yt_X9FtFgX7W2g`: 3/9 ảnh kiểm). KHÔNG dùng McNemar i.i.d. trên 113 hay 361 biển; chỉ dùng kiểm định phi tham số có cặp ở mức cụm `G = 8` video.*")
    add("")
    for imgsz in ("1280", "640"):
        hs = a1["human_sensitivity_8_videos"][imgsz]
        cb8 = hs["cluster_bootstrap_8_videos_indicative"]
        wx8 = hs["wilcoxon_and_sign_8_videos"]
        add(f"#### Cỡ ảnh `{imgsz}` — Từng video trong 8 video (`52` ảnh, `113` biển)")
        add("")
        add("| Video | Ảnh kiểm / Tổng | Biển GT | `D5` TP/FP/FN | `D5` P / R / F1 / FP/ảnh | `D6` TP/FP/FN | `D6` P / R / F1 / FP/ảnh | `ΔFP/ảnh` |")
        add("|---|---|---|---|---|---|---|---|")
        for row in hs["per_video_table"]:
            d5, d6 = row["d5"], row["d6"]
            add(
                f"| `{row['video']}` | {row['human_images']}/{row['total_images_in_video']} | {row['gt_plates']} | "
                f"{d5['tp']}/{d5['fp']}/{d5['fn']} | {fmt_opt(d5['precision'])} / {fmt_opt(d5['recall'])} / {fmt_opt(d5['f1'])} / {fmt_opt(d5['fp_per_image'], 2)} | "
                f"{d6['tp']}/{d6['fp']}/{d6['fn']} | {fmt_opt(d6['precision'])} / {fmt_opt(d6['recall'])} / {fmt_opt(d6['f1'])} / {fmt_opt(d6['fp_per_image'], 2)} | "
                f"{row['delta_fp_per_image']:+.2f} |"
            )
        add("")
        add(
            f"- **Gộp 52 ảnh (`{imgsz}`):** `D5` TP/FP/FN = `{cb8['model_a']['counts']['tp']}/{cb8['model_a']['counts']['fp']}/{cb8['model_a']['counts']['fn']}` "
            f"(P `{cb8['model_a']['precision']:.4f}`, R `{cb8['model_a']['recall']:.4f}`, F1 `{cb8['model_a']['f1']:.4f}`, FP/ảnh `{cb8['model_a']['fp_per_image']:.3f}`) "
            f"→ `D6` `{cb8['model_b']['counts']['tp']}/{cb8['model_b']['counts']['fp']}/{cb8['model_b']['counts']['fn']}` "
            f"(P `{cb8['model_b']['precision']:.4f}`, R `{cb8['model_b']['recall']:.4f}`, F1 `{cb8['model_b']['f1']:.4f}`, FP/ảnh `{cb8['model_b']['fp_per_image']:.3f}`)."
        )
        for mlabel, mkey in [("FP/ảnh", "fp_per_image"), ("Precision", "precision_all_with_pred"), ("Recall", "recall"), ("F1", "f1")]:
            w = wx8[mkey]
            perm_s = fmt_p(w["wilcoxon_exact_perm_p"]) if w["wilcoxon_exact_perm_p"] is not None else "—"
            excl = w.get("excluded_no_pred_videos") or []
            excl_note = f" *(loại {', '.join(excl)} do 0 khung dự đoán)*" if excl else ""
            add(f"- **Kiểm định có cặp `G = {w['n_pairs']}` ({mlabel}){excl_note}:** tăng {w['n_increased']} / giảm {w['n_decreased']} / bằng {w['n_tied']}, trung vị Δ `{w['median_diff']:+.4f}`, Wilcoxon `W = {w['wilcoxon_stat']:.1f}` (`p = {fmt_p(w['wilcoxon_p'])}`, method `{w['wilcoxon_method']}`, exact perm `p = {perm_s}`), Sign test `p = {fmt_p(w['sign_test_p'])}`.")
        add("")

    # --- A.2 ---
    a2 = summary["part_a2_vnlp_e2e"]
    cs = a2["cluster_structure"]
    add("## A.2. 600 ảnh mẫu VNLP validation E2E (`550` cụm biển số duy nhất)")
    add("")
    add(f"*Vai trò: validation / exploratory (`seed = 20261126`). Cấu trúc cụm theo `gt`: **{cs['unique_gt_plates']}** chuỗi biển duy nhất trong {cs['total_images']} ảnh (phân bố bội số: `{cs['multiplicity_distribution']}`, tức `{cs['repeated_images_in_multiframe_plates']}` ảnh thuộc các biển xuất hiện ≥ 2 lần).*")
    add("")
    add("### A.2.1. So sánh `D6 vs D5` trên từng OCR (Bảng 4.15, `standard640`)")
    add("")
    add("| Cặp so sánh (`B vs A`) | `A` đúng | `B` đúng | `ΔAcc` (KTC cụm 95%) | `ΔCER TB` (KTC cụm 95%) | McNemar (tham khảo) | `p_Holm` (4 OCR đơn) |")
    add("|---|---|---|---|---|---|---|")
    for k, v in a2["table_4_15_d6_vs_d5"].items():
        mc = v["mcnemar_plate_level_reference"]
        ph = fmt_p(v["mcnemar_p_holm_4single_ocr"]) if "mcnemar_p_holm_4single_ocr" in v else "—"
        add(
            f"| `{v['model_b']}` vs `{v['model_a']}` | {v['a_exact']}/600 ({v['a_acc']*100:.2f}%) | {v['b_exact']}/600 ({v['b_acc']*100:.2f}%) | "
            f"{fmt_ci(v['delta_acc_b_minus_a'], v['delta_acc_ci95'], pct=True, digits=2, signed=True)} | "
            f"{fmt_ci(v['delta_cer_b_minus_a'], v['delta_cer_ci95'], pct=True, digits=2, signed=True)} | "
            f"`{mc['b_wins']}/{mc['a_wins']}`, `p = {fmt_p(mc['p_exact'])}` | {ph} |"
        )
    add("")

    add("### A.2.2. Tiến trình OCR trong cùng `D6` (Bảng 4.15) và Cấu hình `D6 + T4` `640 vs 960/1280` (Bảng 4.13)")
    add("")
    add("| So sánh (`B vs A`) | `A` đúng | `B` đúng | `ΔAcc` (KTC cụm 95%) | `ΔCER TB` (KTC cụm 95%) | McNemar (tham khảo) |")
    add("|---|---|---|---|---|---|")
    for label, v in a2["table_4_15_within_d6_ocr"].items():
        mc = v["mcnemar_plate_level_reference"]
        add(
            f"| `{v['model_b']}` vs `{v['model_a']}` | {v['a_exact']}/600 | {v['b_exact']}/600 | "
            f"{fmt_ci(v['delta_acc_b_minus_a'], v['delta_acc_ci95'], pct=True, digits=2, signed=True)} | "
            f"{fmt_ci(v['delta_cer_b_minus_a'], v['delta_cer_ci95'], pct=True, digits=2, signed=True)} | "
            f"`{mc['b_wins']}/{mc['a_wins']}`, `p = {fmt_p(mc['p_exact'])}` |"
        )
    for label, v in a2["table_4_13_profiles_d6_t4"].items():
        mc = v["mcnemar_plate_level_reference"]
        add(
            f"| Bảng 4.13 `{label}` | {v['a_exact']}/600 | {v['b_exact']}/600 | "
            f"{fmt_ci(v['delta_acc_b_minus_a'], v['delta_acc_ci95'], pct=True, digits=2, signed=True)} | "
            f"{fmt_ci(v['delta_cer_b_minus_a'], v['delta_cer_ci95'], pct=True, digits=2, signed=True)} | "
            f"`{mc['b_wins']}/{mc['a_wins']}`, `p = {fmt_p(mc['p_exact'])}` |"
        )
    add("")

    # --- A.3 ---
    a3 = summary["part_a3_ocr_val"]
    add("## A.3. 646 ảnh archive8 OCR validation (`validation / exploratory`)")
    add("")
    add("*Cảnh báo vai trò: toàn bộ số liệu mục A.3 thuộc tập **validation / exploratory** (chịu thiên lệch chọn mô hình; xác nhận giữ nguyên nhãn theo lô, 5.254 ký tự). Khớp 0 sai khác giữa `exp3_ocr_val` và `val-real-t4-20261118`.*")
    add("")
    add("### A.3.1. Chỉ số đơn lẻ + Bootstrap KTC 95% (2.000 lần, seed `20261110`)")
    add("")
    add("| Mô hình | Biển đúng | Độ chính xác (KTC 95%) | Edit | CER (KTC 95%) |")
    add("|---|---|---|---|---|")
    for m in ("M0", "M2", "F", "T4", "T1_ref15nov"):
        s = a3["single_models"][m]
        add(f"| `{m}` | {s['exact_matches']}/646 | {fmt_ci(s['exact_acc'], s['exact_acc_ci95'], pct=True, digits=2)} | {s['total_edit']} | {fmt_ci(s['cer'], s['cer_ci95'], pct=True, digits=2)} |")
    add("")

    add("### A.3.2. So sánh cặp chuỗi chính `{M0, M2, F, T4}` (McNemar + Holm 6 cặp & 3 cặp liền kề + ΔCER KTC 95%)")
    add("")
    add("| Cặp (`B vs A`) | `W/L` (`d`) | `p_raw` | `p_Holm` (6 cặp) | `p_Holm` (3 cặp liền kề) | `ΔAcc` (KTC 95%) | `ΔEdit` | `ΔCER` (KTC 95%) |")
    add("|---|---|---|---|---|---|---|---|")
    for k, v in a3["main_chain_pairwise"].items():
        mc = v["mcnemar"]
        p3 = fmt_p(v["p_holm_3pair_adjacent"]) if "p_holm_3pair_adjacent" in v else "—"
        add(
            f"| `{v['model_b']} vs {v['model_a']}` | `{mc['b_wins']}/{mc['a_wins']}` ({mc['discordant']}) | {fmt_p(mc['p_exact'])} | "
            f"{fmt_p(v['p_holm_6pair_all'])} | {p3} | "
            f"{fmt_ci(v['delta_acc'], v['delta_acc_ci95'], pct=True, digits=2, signed=True)} | {v['delta_edit']:+d} | "
            f"{fmt_ci(v['delta_cer'], v['delta_cer_ci95'], pct=True, digits=2, signed=True)} |"
        )
    vt1 = a3["reference_T4_vs_T1_15nov"]
    add(
        f"| *Đối chiếu `T4 vs T1 (15/11)`* | `{vt1['mcnemar']['b_wins']}/{vt1['mcnemar']['a_wins']}` ({vt1['mcnemar']['discordant']}) | {fmt_p(vt1['mcnemar']['p_exact'])} | — | — | "
        f"{fmt_ci(vt1['delta_acc'], vt1['delta_acc_ci95'], pct=True, digits=2, signed=True)} | {vt1['delta_edit']:+d} | "
        f"{fmt_ci(vt1['delta_cer'], vt1['delta_cer_ci95'], pct=True, digits=2, signed=True)} |"
    )
    add("")

    add("### A.3.3. Kết hợp OCR thực dụng (`Cascade`, `Format+ScoreMax`) và trần `Oracle` (KHÔNG tính McNemar cho Oracle)")
    add("")
    add("| Phương án (`B vs A`) | `A` đúng / Edit | `B` đúng / Edit | `W/L` (`p_raw`) | `ΔAcc` (KTC 95%) | `ΔCER` (KTC 95%) |")
    add("|---|---|---|---|---|---|")
    for label, v in a3["practical_combinations"].items():
        mc = v["mcnemar"]
        add(
            f"| `{label}` | {v['a_exact']} / {v['a_edit']} | {v['b_exact']} / {v['b_edit']} | "
            f"`{mc['b_wins']}/{mc['a_wins']}` (`p = {fmt_p(mc['p_exact'])}`) | "
            f"{fmt_ci(v['delta_acc'], v['delta_acc_ci95'], pct=True, digits=2, signed=True)} | "
            f"{fmt_ci(v['delta_cer'], v['delta_cer_ci95'], pct=True, digits=2, signed=True)} |"
        )
    od = a3["oracle_descriptive_only"]
    add("")
    add(
        f"- **Trần lý thuyết *Oracle* (chỉ mô tả, KHÔNG dùng McNemar):** "
        f"`Oracle(M0, M2)` = `{od['Oracle_M0_M2']['exact_matches']}/646` (`{od['Oracle_M0_M2']['exact_acc']*100:.2f}%`, `M0` bù trừ **+{od['Oracle_M0_M2']['complementary_m0_correct_when_m2_wrong']}** biển `M2` sai); "
        f"`Oracle(M0, T4)` = `{od['Oracle_M0_T4']['exact_matches']}/646` (`{od['Oracle_M0_T4']['exact_acc']*100:.2f}%`, `M0` bù trừ **+{od['Oracle_M0_T4']['complementary_m0_correct_when_t4_wrong']}** biển `T4` sai)."
    )
    add("")

    add("### A.3.4. KTC 95% của 8 cơ chế Bảng 4.17 và so sánh ngang độ phủ (Cổng đồng thuận đôi một vs Đơn lẻ ngang độ phủ)")
    add("")
    add("| Cơ chế (Bảng 4.17) | Độ phủ | Đúng / Tự động | Độ chính xác tự động (KTC 95%) | Tỉ lệ lọt lỗi (KTC 95%) |")
    add("|---|---|---|---|---|")
    for k, g in a3["table_4_17_gates_with_ci"].items():
        add(
            f"| `{k}` | {g['autopass_count']}/646 ({g['coverage_pct']:.1f}%) | {g['autopass_ok']}/{g['autopass_count']} | "
            f"{fmt_ci(g['autopass_acc'], g['autopass_acc_ci95'], pct=True, digits=2)} | "
            f"{fmt_ci(g['error_leakage_rate'], g['error_leakage_rate_ci95'], pct=True, digits=2)} |"
        )
    add("")
    add("| Cặp ngang độ phủ | Độ phủ | Ngưỡng đơn lẻ (tie?) | Độ chính xác tự động (KTC 95%) | Tỉ lệ lọt lỗi (KTC 95%) | Hiệu tỉ lệ lọt lỗi `Đôi − Đơn` (KTC 95% cố định / rank-matched) | McNemar lọt lỗi trên `n=646` |")
    add("|---|---|---|---|---|---|---|")
    for k, eq in a3["table_4_17_equal_coverage_comparisons"].items():
        pg, sg, df = eq["pair_gate"], eq["single_equal_cov_gate"], eq["diff_pair_minus_single"]
        om = eq["overlap_and_mcnemar_leaked_error_n646"]
        mc = om["mcnemar_leaked_error_n646"]
        tie_str = "CÓ TIE" if eq["tie_check"]["has_tie_at_cutoff"] else "0 tie"
        add(
            f"| **`{k}`**<br>Đôi: `{eq['pair_label']}`<br>Đơn: `{eq['single_label']}` | "
            f"{eq['coverage_count']}/646 ({eq['coverage_pct']:.1f}%) | "
            f"`≥ {eq['single_cutoff_score']:.4f}` (kế `{eq['single_next_score']:.4f}`, {tie_str}) | "
            f"Đôi: {pg['autopass_ok']}/{pg['autopass_count']} ({fmt_ci(pg['autopass_acc'], pg['autopass_acc_ci95'], pct=True, digits=2)})<br>"
            f"Đơn: {sg['autopass_ok']}/{sg['autopass_count']} ({fmt_ci(sg['autopass_acc'], sg['autopass_acc_ci95_fixed_thr'], pct=True, digits=2)}) | "
            f"Đôi: {pg['autopass_err']}/{pg['autopass_count']} ({fmt_ci(pg['error_leakage_rate'], pg['error_leakage_rate_ci95'], pct=True, digits=2)})<br>"
            f"Đơn: {sg['autopass_err']}/{sg['autopass_count']} ({fmt_ci(sg['error_leakage_rate'], sg['error_leakage_rate_ci95_fixed_thr'], pct=True, digits=2)}) | "
            f"{fmt_ci(df['delta_error_leakage_rate'], df['delta_error_leakage_rate_ci95_fixed_thr'], pct=True, digits=2, signed=True)} (thay đổi tương đối `{df['relative_leakage_change_pct']:+.1f}%`)<br>"
            f"Rank-matched: [{df['delta_error_leakage_rate_ci95_rank_matched'][0]*100:+.2f}%; {df['delta_error_leakage_rate_ci95_rank_matched'][1]*100:+.2f}%] | "
            f"Giao: `{om['intersection_count']}` (lỗi `{om['intersection_errors_both']}`)<br>"
            f"Đôi tránh / Đơn tránh: `{mc['pair_avoids_single_leaks']}/{mc['single_avoids_pair_leaks']}`, **`p = {fmt_p(mc['p_exact'])}`** |"
        )
    add("")

    # --- A.4 ---
    a4 = summary["part_a4_ocr_test_recheck"]
    add("## A.4. Tái kiểm tập test khóa archive8 OCR (`654` biển, `5.317` ký tự — CHỈ ĐỌC)")
    add("")
    add(f"- **Xác nhận khớp 100% với `summary.json` ngày 10/11/2026:** sai khác tuyệt đối lớn nhất = `{a4['max_abs_diff_vs_official_summary_json']:.2e}` (`exact_match_confirmed = {a4['exact_match_confirmed']}`). KHÔNG thêm kiểm định mới.")
    add("")
    add("| Mô hình | Biển đúng | Độ chính xác (KTC 95%) | Edit | CER (KTC 95%) |")
    add("|---|---|---|---|---|")
    for m in ("F", "M2_refine2", "M2", "M0"):
        s = a4["models"][m]
        add(f"| `{m}` | {s['exact_matches']}/654 | {fmt_ci(s['exact_accuracy'], s['exact_accuracy_ci95'], pct=True, digits=2)} | {s['edit_distance']} | {fmt_ci(s['cer'], s['cer_ci95'], pct=True, digits=2)} |")
    add("")
    add("| 4 cặp đã công bố | `W/L` (`d`) | `p_raw` | `p_Holm` (4 cặp) | `ΔEdit` | `ΔCER` (KTC 95%) |")
    add("|---|---|---|---|---|---|")
    for pname, v in a4["paired_4_published"].items():
        add(f"| `{pname}` | `{v['fixed_by_b']}/{v['broken_by_b']}` ({v['discordant']}) | {fmt_p(v['mcnemar_exact_p'])} | {fmt_p(v['mcnemar_p_holm_4'])} | {v['edit_distance_diff']:+d} | {fmt_ci(v['cer_diff_b_minus_a'], v['cer_diff_ci95'], pct=True, digits=2, signed=True)} |")
    add("")

    # --- B.5 ---
    b5 = summary["part_b5_street_pairwise"]
    add("## B.5. 162 ảnh đường phố — Bảng 4.16 (`D5 + D6` kết hợp đôi một ở `imgsz 1280`)")
    add("")
    if b5["status"] != "completed":
        add(f"- **Trạng thái:** `{b5['status']}`")
    else:
        add(f"- **Trạng thái:** Hoàn tất suy luận CPU, **khớp 100% TP/FP/FN Bảng 4.16** (`table_4_16_exact_match = true`). Tệp mức ảnh & 18 video: `{b5['output_file']}`.")
        add("")
        add("### B.5.1. Cluster bootstrap 2.000 lần (18 video) và Wilcoxon có cặp theo 18 video (`Chiến lược − D6 đơn lẻ`)")
        add("")
        add("| So sánh (`Chiến lược − D6`) | TP/FP/FN | `ΔPrecision` (KTC 95%) | `ΔRecall` (KTC 95%) | `ΔF1` (KTC 95%) | `ΔFP/ảnh` (KTC 95%) | Wilcoxon 18 video (`FP/ảnh` / `P` / `R` / `F1`) |")
        add("|---|---|---|---|---|---|---|")
        for label in ("TwoZone_045_minus_D6", "TwoZone_035_minus_D6", "Consensus_1to1_minus_D6", "TwoZone_040_minus_D6", "WBF_Weighted_minus_D6", "Union_NMS_minus_D6"):
            v = b5["comparisons_vs_D6_18_videos"][label]
            cb = v["cluster_bootstrap_18_videos"]
            df = cb["diff_b_minus_a"]
            cnt = cb["model_b"]["counts"]
            wx = v["wilcoxon_18_videos"]
            wf = wx["fp_per_image"]
            wp = wx["precision_all_with_pred"]
            wr = wx["recall"]
            wf1 = wx["f1"]
            wx_str = (
                f"FP/ảnh (`giảm/tăng/bằng`): `{wf['n_decreased']}/{wf['n_increased']}/{wf['n_tied']}`, `p={fmt_p(wf['wilcoxon_p'])}` (perm `{fmt_p(wf['wilcoxon_exact_perm_p'])}`); "
                f"P({wp['n_pairs']}): `p={fmt_p(wp['wilcoxon_p'])}`; "
                f"R({wr['n_pairs']}): `p={fmt_p(wr['wilcoxon_p'])}`; "
                f"F1({wf1['n_pairs']}): `p={fmt_p(wf1['wilcoxon_p'])}`"
            )
            add(
                f"| `{label}` | {cnt['tp']}/{cnt['fp']}/{cnt['fn']} | "
                f"{fmt_ci(df['delta_precision'], df['delta_precision_ci95'], signed=True)} | "
                f"{fmt_ci(df['delta_recall'], df['delta_recall_ci95'], signed=True)} | "
                f"{fmt_ci(df['delta_f1'], df['delta_f1_ci95'], signed=True)} | "
                f"{fmt_ci(df['delta_fp_per_image'], df['delta_fp_per_image_ci95'], signed=True)} | "
                f"{wx_str} |"
            )
        add("")
        add("### B.5.2. Kiểm tra độ nhạy trên 8 video / 52 ảnh đã kiểm thủ công (`Bảng 4.16` vs `D6`)")
        add("")
        add("| So sánh (52 ảnh đã kiểm, `G=8`) | TP/FP/FN | `ΔP` | `ΔR` | `ΔF1` | `ΔFP/ảnh` | Wilcoxon `G=8` FP/ảnh (`giảm/tăng/bằng`, `p` / sign `p`) |")
        add("|---|---|---|---|---|---|---|")
        for label, v in b5["comparisons_vs_D6_human_8_videos"].items():
            cb = v["cluster_bootstrap_8_videos_indicative"]
            df = cb["diff_b_minus_a"]
            cnt = cb["model_b"]["counts"]
            wf = v["wilcoxon_and_sign_8_videos"]["fp_per_image"]
            add(
                f"| `{label}` | {cnt['tp']}/{cnt['fp']}/{cnt['fn']} | "
                f"{df['delta_precision']:+.4f} | {df['delta_recall']:+.4f} | {df['delta_f1']:+.4f} | {df['delta_fp_per_image']:+.3f} | "
                f"`{wf['n_decreased']}/{wf['n_increased']}/{wf['n_tied']}`, `p={fmt_p(wf['wilcoxon_p'])}` (perm `{fmt_p(wf['wilcoxon_exact_perm_p'])}`, sign `{fmt_p(wf['sign_test_p'])}`) |"
            )
    add("")

    # --- B.6 ---
    b6 = summary["part_b6_bdd109"]
    add("## B.6. 109 ảnh nền holdout BDD100K — Bảng 4.4 (`D3 vs D5 vs D6`, `imgsz 640`, `NMS 0,70`)")
    add("")
    if b6["status"] != "completed":
        add(f"- **Trạng thái:** `{b6['status']}`")
    else:
        add(f"- **Trạng thái:** Hoàn tất suy luận CPU đồng chuẩn theo đúng quy trình `colab_background_finetune.py` (`warp_original` 640×640, FP32, `conf_thres=0,001`, `NMS 0,70`), **khớp 100% Bảng 4.4 cho `D3` và `D5`**, bổ sung đầy đủ `D6` (cả `fp_total` lẫn `images_with_fp`). Tệp mức ảnh: `{b6['output_csv']}` (`109` `group_id` duy nhất, không cụm trùng).")
        add("")
        add("### B.6.1. Bảng 4.4 mở rộng (`D3`, `D5`, `D6`) trên 109 ảnh nền holdout")
        add("")
        add("| Ngưỡng conf | `D3` khung (ảnh có FP) | `D5` khung (ảnh có FP) | `D6` khung (ảnh có FP) | `D3` FP/ảnh (KTC 95%) | `D5` FP/ảnh (KTC 95%) | `D6` FP/ảnh (KTC 95%) |")
        add("|---|---|---|---|---|---|---|")
        for tk in ("0.25", "0.40", "0.50"):
            ms = b6["by_threshold"][tk]["models"]
            add(
                f"| `{tk}` | {ms['D3']['fp_total']} ({ms['D3']['images_with_fp']}) | "
                f"{ms['D5']['fp_total']} ({ms['D5']['images_with_fp']}) | "
                f"{ms['D6']['fp_total']} ({ms['D6']['images_with_fp']}) | "
                f"{fmt_ci(ms['D3']['fp_per_image'], ms['D3']['fp_per_image_ci95'])} | "
                f"{fmt_ci(ms['D5']['fp_per_image'], ms['D5']['fp_per_image_ci95'])} | "
                f"{fmt_ci(ms['D6']['fp_per_image'], ms['D6']['fp_per_image_ci95'])} |"
            )
        add("")
        add("### B.6.2. Kiểm định có cặp trên 109 ảnh (`McNemar` cho ảnh có FP + `Wilcoxon` cho FP/ảnh)")
        add("")
        add("| Ngưỡng | Cặp (`B vs A`) | `Δkhung` (`%`) | `ΔFP/ảnh` (KTC 95%) | McNemar `images_with_fp` (`A1B0 / A0B1`, `p`) | Wilcoxon `FP/ảnh` (`giảm/tăng/bằng`, `W`, `p`, sign `p`) |")
        add("|---|---|---|---|---|---|")
        for tk in ("0.25", "0.40", "0.50"):
            ps = b6["by_threshold"][tk]["paired"]
            for pk in ("D5_vs_D3", "D6_vs_D5", "D6_vs_D3"):
                v = ps[pk]
                mc = v["mcnemar_images_with_fp"]
                wx = v["wilcoxon_fp_per_image_n109"]
                add(
                    f"| `{tk}` | `{pk}` | {v['delta_fp_total']:+d} ({v['fp_change_pct']:+.2f}%) | "
                    f"{fmt_ci(v['delta_fp_per_image'], v['delta_fp_per_image_ci95'], signed=True)} | "
                    f"`{mc['cleared_by_b_a1_b0']}/{mc['new_fp_in_b_a0_b1']}`, `p = {fmt_p(mc['p_exact'])}` | "
                    f"`{wx['n_decreased']}/{wx['n_increased']}/{wx['n_tied']}`, `W = {wx['wilcoxon_stat']:.1f}`, `p = {fmt_p(wx['wilcoxon_p'])}` (sign `{fmt_p(wx['sign_test_p'])}`) |"
                )
    add("")
    return "\n".join(lines) + "\n"


def validate_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            validate_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validate_no_nan(v, f"{path}[{i}]")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute reproducible thesis statistical report.")
    ap.add_argument("--skip-part-b", action="store_true", help="Skip CPU inference in Part B (for fast dry checks).")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    summary: dict[str, Any] = {
        "meta": {
            "script": "scripts/compute_thesis_stats.py",
            "seed": SEED,
            "bootstrap_resamples": N_BOOT,
            "ci_method": "percentile_2.5_97.5",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python_executable": sys.executable,
            "locked_test_inference_run": False,
        },
        "part_a1_street_eval": run_part_a1_street_eval(),
        "part_a2_vnlp_e2e": run_part_a2_vnlp_e2e(),
        "part_a3_ocr_val": run_part_a3_ocr_val(),
        "part_a4_ocr_test_recheck": run_part_a4_ocr_test_recheck(),
    }

    if args.skip_part_b:
        summary["part_b5_street_pairwise"] = {"status": "skipped_by_flag"}
        summary["part_b6_bdd109"] = {"status": "skipped_by_flag"}
    else:
        summary["part_b5_street_pairwise"] = run_part_b5_street_pairwise()
        summary["part_b6_bdd109"] = run_part_b6_bdd109()

    summary["meta"]["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    validate_no_nan(summary)

    (OUT_DIR / "stats_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_md = render_markdown_report(summary)
    (OUT_DIR / "stats_report.md").write_text(report_md, encoding="utf-8")

    print(f"\n[DONE] All assertions passed, 0 NaNs/Infs. Elapsed: {summary['meta']['elapsed_seconds']}s", flush=True)
    print(f"  JSON:   {OUT_DIR / 'stats_summary.json'}", flush=True)
    print(f"  Report: {OUT_DIR / 'stats_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
