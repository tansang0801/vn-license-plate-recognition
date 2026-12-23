"""One-shot CPU post-hoc baseline control runner (`D5` & `D5 + T4`) on the 150-image independent street test.

Methodological discipline:
  - Evaluates ONLY historical baseline detector `D5` (`Det_M0`, bg544, SHA-256 `7e861ab3...`) paired with `T4`
    (`873e62db...`) at the exact fixed operating point (`conf = 0.25`, `nms_iou = 0.70`, `match_iou = 0.50`).
  - NEVER re-runs `D6`, NEVER re-runs `T4` on `D6` crops, NEVER re-runs `T4` on GT crops, and NEVER modifies
    any file inside the locked confirmatory directory `street-confirmatory-20261216T005119Z/`.
  - Reads `D6` and `D6 + T4` predictions directly from `street-confirmatory-20261216T005119Z/raw_predictions.json`
    after verifying its exact 64-hex SHA-256 (`0543c8bc...`).
  - Appends transparent audit entries (`posthoc_d5_control_started` and `posthoc_d5_control_completed`) to
    `artifacts/test-holdout-results/street_holdout_access.jsonl` and blocks any second live execution.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import math
import shutil
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_street_confirmatory_test import (  # noqa: E402
    APP_ROOT,
    DEFAULT_ACCESS_LOG,
    DEFAULT_DATASET_ROOT,
    DEFAULT_OUT_ROOT,
    RAW_SCHEMA as D6_RAW_SCHEMA,
    ULTRALYTICS_RUNS,
    _allocate_run_dir,
    _append_access_log,
    _atomic_write_json,
    _fmt_ci_num,
    _fmt_ci_pct,
    _fmt_num,
    _fmt_pct,
    _max_abs_numeric_diff,
    _utc_now_iso,
    _write_csv,
)
from scripts.seal_street_test import SEAL_SCHEMA, verify_street_test_seal  # noqa: E402
from scripts.street_test.schema import sha256_file  # noqa: E402
from scripts.street_test.stats_core import (  # noqa: E402
    N_BOOT,
    SEED,
    assert_no_nonfinite_numbers,
    cluster_bootstrap_single_and_diff,
    compute_iou,
    compute_tier3_stratified_cis,
    holm_adjust,
    paired_wilcoxon_and_sign_v2,
    score_gt_crop_ocr_diagnostic,
    score_profile_det_and_e2e,
)

POSTHOC_PROTOCOL_SCHEMA = "street-posthoc-d5-protocol/1"
POSTHOC_RAW_SCHEMA = "street-posthoc-d5-raw-predictions/1"
POSTHOC_SUMMARY_SCHEMA = "street-posthoc-d6-vs-d5-summary/1"

POSTHOC_DET_RUNS: tuple[str, ...] = (
    "ultralytics_1280",
    "ultralytics_640",
    "standard1280",
    "standard640",
)
POSTHOC_APP_PROFILES: tuple[str, ...] = (
    "standard1280",
    "standard640",
)
TWO_ZONE_SETTINGS: tuple[str, ...] = (
    "ultralytics_1280",
    "standard1280",
)

DEFAULT_D6_CONFIRMATORY_DIR = DEFAULT_OUT_ROOT / "street-confirmatory-20261216T005119Z"
DEFAULT_D6_RAW_SHA256 = "0543c8bceebef6955db065aa24824fd382c4207dcbf06060b8a6190bd8eb7b43"
DEFAULT_AUTHORIZATION_REASON = (
    "User explicitly authorized a one-shot post-hoc baseline control run of frozen historical detector D5 "
    "(7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f) at fixed conf=0.25, nms_iou=0.70, "
    "match_iou=0.50 against locked D6 confirmatory predictions (street-confirmatory-20261216T005119Z) "
    "with d6_rerun=false and threshold_tuning=false."
)

DEFAULT_POSTHOC_CHECKPOINTS: dict[str, dict[str, str]] = {
    "D5": {
        "code": "D5",
        "alias": "Det_M0",
        "role": "Post-hoc baseline detector (BDD100K bg544 fine-tuned prior to street-x3 D6)",
        "path": r"C:\Users\PC\Downloads\model detection best\best (det-M0-bg544-20261023).pt",
        "sha256": "7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f",
    },
    "T4": {
        "code": "T4",
        "alias": "OCR_T4",
        "role": "Final license plate character recognizer deployed in D:\\app",
        "path": r"D:\app\models\ocr\best.pt",
        "sha256": "873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed",
    },
}


def validate_posthoc_d5_checkpoints(
    checkpoints: dict[str, dict[str, Any]],
    check_disk: bool = True,
) -> dict[str, dict[str, str]]:
    """Enforce that ONLY D5 and T4 are configured and verify their exact 64-hex SHA-256 digests."""
    if not isinstance(checkpoints, dict) or set(checkpoints.keys()) != {"D5", "T4"}:
        got = sorted(checkpoints.keys()) if isinstance(checkpoints, dict) else type(checkpoints).__name__
        raise ValueError(
            f"ONLY_D5_AND_T4_ALLOWED: post-hoc D5 control only permits ['D5', 'T4'] (D6 must not be re-run), got {got}"
        )

    verified: dict[str, dict[str, str]] = {}
    for key in ("D5", "T4"):
        spec = checkpoints[key]
        p = Path(str(spec["path"]))
        expected = str(spec["sha256"]).strip().lower()
        if len(expected) != 64:
            raise ValueError(f"Invalid expected SHA-256 for {key}: {expected!r}")
        if check_disk:
            if not p.is_file():
                raise FileNotFoundError(f"CHECKPOINT_MISSING for {key}: {p}")
            actual = sha256_file(p)
            if actual != expected:
                raise ValueError(
                    f"CHECKPOINT_SHA256_MISMATCH for {key} ({p}): expected {expected}, got {actual}"
                )
        verified[key] = {
            "code": str(spec.get("code", key)),
            "alias": str(spec.get("alias", key)),
            "role": str(spec.get("role", "")),
            "path": str(p),
            "sha256": expected,
        }
    return verified


def verify_locked_d6_raw_predictions(
    d6_raw_path: Path,
    expected_sha256: str,
    expected_seal_sha256: str,
) -> dict[str, Any]:
    """Read-only verification of locked D6 `raw_predictions.json` digest, schema, and dataset seal."""
    d6_raw_path = Path(d6_raw_path)
    if not d6_raw_path.is_file():
        raise FileNotFoundError(f"D6_RAW_PREDICTIONS_MISSING: {d6_raw_path}")
    exp = str(expected_sha256).strip().lower()
    if len(exp) != 64:
        raise ValueError(f"Invalid expected D6 raw SHA-256: {exp!r}")
    actual = sha256_file(d6_raw_path)
    if actual != exp:
        raise ValueError(
            f"D6_RAW_SHA256_MISMATCH ({d6_raw_path}): expected {exp}, got {actual}"
        )
    import json

    payload = json.loads(d6_raw_path.read_text(encoding="utf-8"))
    if payload.get("schema") != D6_RAW_SCHEMA:
        raise ValueError(f"Unexpected D6 raw schema: {payload.get('schema')!r}")
    if str(payload.get("seal_sha256")) != str(expected_seal_sha256):
        raise ValueError(
            f"D6_SEAL_MISMATCH: D6 raw seal {payload.get('seal_sha256')} != dataset seal {expected_seal_sha256}"
        )
    return payload


def _det_box(det: dict[str, Any]) -> list[float]:
    return [float(v) for v in (det.get("box_clipped_xyxy") or det["box_xyxy"])]


def filter_two_zone_detections(
    d6_det_by_image: dict[str, dict[str, Any]],
    d5_det_by_image: dict[str, dict[str, Any]],
    hi_thr: float = 0.45,
    lo_thr: float = 0.25,
    d5_thr: float = 0.25,
    iou_thr: float = 0.50,
) -> dict[str, dict[str, Any]]:
    """Apply `exp4_practical_combinations.two_zone_filter` to saved D6 & D5 boxes, preserving D6 `crop_key`."""
    if set(d6_det_by_image.keys()) != set(d5_det_by_image.keys()):
        raise ValueError("Mismatched image_ids between D6 and D5 detection maps")
    out: dict[str, dict[str, Any]] = {}
    for iid, d6_rec in d6_det_by_image.items():
        d5_rec = d5_det_by_image[iid]
        d5_boxes = [
            _det_box(d0)
            for d0 in d5_rec.get("detections", [])
            if float(d0["confidence"]) >= d5_thr
        ]
        kept: list[dict[str, Any]] = []
        for d1 in d6_rec.get("detections", []):
            c1 = float(d1["confidence"])
            if c1 >= hi_thr:
                kept.append(copy.deepcopy(d1))
            elif c1 >= lo_thr:
                b1 = _det_box(d1)
                if any(compute_iou(b1, b0) >= iou_thr for b0 in d5_boxes):
                    kept.append(copy.deepcopy(d1))
        out[iid] = {
            "latency_ms": float(d6_rec.get("latency_ms", 0.0)) + float(d5_rec.get("latency_ms", 0.0)),
            "detections": kept,
        }
    return out


def filter_consensus_1to1_detections(
    d6_det_by_image: dict[str, dict[str, Any]],
    d5_det_by_image: dict[str, dict[str, Any]],
    d6_thr: float = 0.25,
    d5_thr: float = 0.25,
    iou_thr: float = 0.50,
) -> dict[str, dict[str, Any]]:
    """Greedy 1-to-1 consensus (`compute_thesis_stats.apply_consensus_1to1`), keeping D6 box & `crop_key`."""
    if set(d6_det_by_image.keys()) != set(d5_det_by_image.keys()):
        raise ValueError("Mismatched image_ids between D6 and D5 detection maps")
    out: dict[str, dict[str, Any]] = {}
    for iid, d6_rec in d6_det_by_image.items():
        d5_rec = d5_det_by_image[iid]
        d5_cands = [
            (i0, d0)
            for i0, d0 in enumerate(d5_rec.get("detections", []))
            if float(d0["confidence"]) >= d5_thr
        ]
        d5_cands.sort(key=lambda x: (-float(x[1]["confidence"]), x[0]))
        d6_cands = [
            (i1, d1)
            for i1, d1 in enumerate(d6_rec.get("detections", []))
            if float(d1["confidence"]) >= d6_thr
        ]
        used_d6: set[int] = set()
        kept: list[dict[str, Any]] = []
        for _, d0 in d5_cands:
            b0 = _det_box(d0)
            c0 = float(d0["confidence"])
            best_matches: list[tuple[float, int, dict[str, Any]]] = []
            for i1, d1 in d6_cands:
                if i1 in used_d6:
                    continue
                v = compute_iou(b0, _det_box(d1))
                if v >= iou_thr:
                    best_matches.append((-v, i1, d1))
            if best_matches:
                _, best_i1, best_d1 = min(best_matches, key=lambda t: (t[0], t[1]))
                used_d6.add(best_i1)
                merged = copy.deepcopy(best_d1)
                merged["confidence"] = (c0 + float(best_d1["confidence"])) / 2.0
                kept.append(merged)
        out[iid] = {
            "latency_ms": float(d6_rec.get("latency_ms", 0.0)) + float(d5_rec.get("latency_ms", 0.0)),
            "detections": kept,
        }
    return out


def build_posthoc_protocol_payload(
    seal: dict[str, Any],
    checkpoints: dict[str, dict[str, Any]],
    d6_ref_meta: dict[str, Any],
    authorization_reason: str = DEFAULT_AUTHORIZATION_REASON,
) -> dict[str, Any]:
    """Document the post-hoc D5 baseline control specification cleanly separate from preregistration."""
    if seal.get("schema") != SEAL_SCHEMA:
        raise ValueError(f"Invalid seal schema: {seal.get('schema')!r}")
    verified_ckpts = validate_posthoc_d5_checkpoints(checkpoints, check_disk=False)
    payload: dict[str, Any] = {
        "schema": POSTHOC_PROTOCOL_SCHEMA,
        "written_at": _utc_now_iso(),
        "study_title": (
            "Post-Hoc Historical Baseline Control (D5 & D5 + T4, Plus Saved-Box Two-Zone Gate 0.45) "
            "Against Locked Confirmatory Predictions (D6 & D6 + T4) on the 150-Image Street Test"
        ),
        "methodological_status": {
            "role": "post_hoc_baseline_control",
            "distinct_from_preregistration": True,
            "d6_rerun": False,
            "t4_on_d6_crops_rerun": False,
            "gt_crop_t4_rerun": False,
            "threshold_tuning": False,
            "authorization_reason": str(authorization_reason),
        },
        "dataset_seal": {
            "seal_sha256": str(seal["seal_sha256"]),
            "sealed_at": str(seal["sealed_at"]),
            "leak_report_sha256": str(seal["leak_report_sha256"]),
            "label_audit_sha256": str(seal["label_audit_sha256"]),
        },
        "locked_d6_confirmatory_reference": copy.deepcopy(d6_ref_meta),
        "checkpoints_evaluated": verified_ckpts,
        "inference_protocol": {
            "execution_rule": "Strictly one-shot CPU evaluation of D5 gated by street_holdout_access.jsonl",
            "device": "cpu",
            "detection_operating_point": {
                "conf": 0.25,
                "nms_iou": 0.70,
                "max_det": 300,
                "match_iou": 0.50,
            },
            "d5_ultralytics_runs": [{"id": name, "imgsz": imgsz} for name, imgsz in ULTRALYTICS_RUNS],
            "d5_app_profiles_with_t4_ocr": list(POSTHOC_APP_PROFILES),
            "saved_box_posthoc_combinations_1280": [
                {
                    "id": "TwoZone_045",
                    "rule": "Keep D6 >= 0.45 directly; keep 0.25 <= D6 < 0.45 iff IoU >= 0.50 with any D5 >= 0.25 box.",
                    "settings": list(TWO_ZONE_SETTINGS),
                    "e2e_ocr_reuse": "On standard1280, reuses saved T4 transcripts on kept D6 crop_keys (0 OCR rerun).",
                },
                {
                    "id": "Consensus",
                    "rule": "exp4 two_zone_filter(hi_thr=2.0, lo_thr=0.25, m0_thr=0.25, iou_thr=0.50).",
                    "settings": list(TWO_ZONE_SETTINGS),
                },
                {
                    "id": "Consensus_1to1",
                    "rule": "Greedy 1-to-1 consensus matching D5 >= 0.25 to D6 >= 0.25 at IoU >= 0.50.",
                    "settings": list(TWO_ZONE_SETTINGS),
                },
            ],
        },
        "statistical_protocol": {
            "experimental_unit": "Video cluster group_id (20 independent YouTube source videos)",
            "cluster_bootstrap": {"seed": SEED, "resamples": N_BOOT, "ci_percentiles": [2.5, 97.5]},
            "paired_wilcoxon": (
                "Two-sided paired Wilcoxon signed-rank on video-cluster metrics with 12-decimal tie rounding "
                "(np.round(nz, 12)) and exact signed-rank permutation p-values for k <= 22."
            ),
            "multiple_testing": {
                "d6_minus_d5_detection_4_runs": "Holm step-down (m = 4) per endpoint across ultralytics_1280/640 & standard1280/640",
                "d6_t4_minus_d5_t4_e2e_2_profiles": "Holm step-down (m = 2) per endpoint across standard1280 & standard640",
                "two_zone_and_consensus_2_settings": "Holm step-down (m = 2) per strategy & endpoint across ultralytics_1280 & standard1280",
            },
        },
    }
    assert_no_nonfinite_numbers(payload)
    return payload


class RealPosthocD5CpuBackend:
    """One-shot CPU inference backend invoking Ultralytics D5, DetectionWorker (D5), and OCRWorker (T4)."""

    def __init__(self, app_root: Path = APP_ROOT) -> None:
        self.app_root = Path(app_root)

    def __call__(
        self,
        records: list[dict[str, Any]],
        checkpoints: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        if not records:
            raise ValueError("Cannot run D5 post-hoc inference on empty record list")
        if set(checkpoints.keys()) != {"D5", "T4"}:
            raise ValueError(f"ONLY_D5_AND_T4_ALLOWED in backend, got {sorted(checkpoints.keys())}")
        if str(self.app_root) not in sys.path:
            sys.path.insert(0, str(self.app_root))

        from core.image_ops import crop_image, decode_image_file  # type: ignore[import-not-found]
        from pipeline.client import WorkerClient  # type: ignore[import-not-found]
        from ultralytics import YOLO  # type: ignore[import-not-found]

        det_py = self.app_root / ".venv-detection" / "Scripts" / "python.exe"
        ocr_py = self.app_root / ".venv-ocr" / "Scripts" / "python.exe"
        if not det_py.is_file():
            raise FileNotFoundError(f"Missing detection venv python: {det_py}")
        if not ocr_py.is_file():
            raise FileNotFoundError(f"Missing OCR venv python: {ocr_py}")

        d5_path = Path(checkpoints["D5"]["path"])
        t4_path = Path(checkpoints["T4"]["path"])

        tmp_dir = Path(tempfile.mkdtemp(prefix="street-posthoc-d5-crops-"))
        det_client = None
        ocr_client = None
        try:
            ultralytics_detections: dict[str, dict[str, Any]] = {}
            yolo_model = YOLO(str(d5_path))
            for run_name, imgsz in ULTRALYTICS_RUNS:
                yolo_model.predict(
                    records[0]["source_path"],
                    imgsz=imgsz,
                    conf=0.25,
                    iou=0.70,
                    max_det=300,
                    verbose=False,
                    device="cpu",
                )
                run_map: dict[str, Any] = {}
                for rec in records:
                    t0 = time.perf_counter()
                    res = yolo_model.predict(
                        rec["source_path"],
                        imgsz=imgsz,
                        conf=0.25,
                        iou=0.70,
                        max_det=300,
                        verbose=False,
                        device="cpu",
                    )[0]
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    dets = [
                        {
                            "box_clipped_xyxy": [float(v) for v in box],
                            "confidence": float(conf),
                        }
                        for box, conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())
                    ]
                    run_map[str(rec["image_id"])] = {"latency_ms": lat_ms, "detections": dets}
                ultralytics_detections[run_name] = run_map
            del yolo_model

            app_detections: dict[str, dict[str, Any]] = {}
            crop_queue: list[tuple[str, str]] = []  # (ckey, npy_path)

            det_client = WorkerClient(
                self.app_root / "workers" / "detection_worker.py",
                "detection",
                str(det_py),
                ["--checkpoint", str(d5_path), "--device", "cpu"],
            )
            det_client.start(300)
            for prof in POSTHOC_APP_PROFILES:
                det_client.send_request(
                    {
                        "image_path": records[0]["source_path"],
                        "conf": 0.25,
                        "iou": 0.70,
                        "max_det": 300,
                        "inference_profile": prof,
                    },
                    300,
                )
                prof_map: dict[str, Any] = {}
                for idx, rec in enumerate(records):
                    iid = str(rec["image_id"])
                    res = det_client.send_request(
                        {
                            "image_path": rec["source_path"],
                            "conf": 0.25,
                            "iou": 0.70,
                            "max_det": 300,
                            "inference_profile": prof,
                        },
                        300,
                    )
                    if res.get("status") != "success":
                        raise RuntimeError(f"DETECTION_WORKER_FAILED on D5/{prof}/{iid}: {res}")
                    raw_dets = res.get("detections", [])
                    rgb = decode_image_file(rec["source_path"]) if raw_dets else None
                    out_dets: list[dict[str, Any]] = []
                    for di, d in enumerate(raw_dets):
                        ckey = f"d5:{prof}:{iid}:d{di}"
                        npy_path = str(tmp_dir / f"d5__{prof}__{idx:04d}__d{di:03d}.npy")
                        crop_rgb = crop_image(rgb, tuple(int(v) for v in d["crop_xyxy"]))
                        np.save(npy_path, crop_rgb, allow_pickle=False)
                        crop_queue.append((ckey, npy_path))
                        out_dets.append(
                            {
                                "box_xyxy": [float(v) for v in d["box_xyxy"]],
                                "box_clipped_xyxy": [float(v) for v in d["box_clipped_xyxy"]],
                                "crop_xyxy": [int(v) for v in d["crop_xyxy"]],
                                "confidence": float(d["confidence"]),
                                "crop_key": ckey,
                            }
                        )
                    prof_map[iid] = {
                        "latency_ms": float(res["latency_ms"]),
                        "forward_nms_ms": float(res.get("forward_nms_ms", 0.0)),
                        "preprocess_ms": float(res.get("preprocess_ms", 0.0)),
                        "merge_ms": float(res.get("merge_ms", 0.0)),
                        "detections": out_dets,
                    }
                app_detections[prof] = prof_map

            det_client.shutdown()
            det_client = None

            ocr_by_crop: dict[str, dict[str, Any]] = {}
            if crop_queue:
                ocr_client = WorkerClient(
                    self.app_root / "workers" / "ocr_worker.py",
                    "ocr",
                    str(ocr_py),
                    ["--checkpoint", str(t4_path), "--device", "cpu"],
                )
                ocr_client.start(300)
                ocr_client.send_request({"rgb_paths": [crop_queue[0][1]]}, 300)
                batch_size = 16
                for offset in range(0, len(crop_queue), batch_size):
                    chunk = crop_queue[offset : offset + batch_size]
                    chunk_paths = [entry[1] for entry in chunk]
                    res = ocr_client.send_request({"rgb_paths": chunk_paths}, 300)
                    if res.get("status") != "success" or len(res.get("items", [])) != len(chunk):
                        raise RuntimeError(f"OCR_WORKER_FAILED on D5 crops at offset {offset}: {res}")
                    per_crop_ms = float(res["latency_ms"]) / len(chunk)
                    for (ckey, _), item in zip(chunk, res["items"]):
                        ocr_by_crop[ckey] = {
                            "transcript": str(item.get("transcript", "")),
                            "score": float(item["score"]) if item.get("score") is not None else None,
                            "min_char_score": (
                                float(item["min_char_score"]) if item.get("min_char_score") is not None else None
                            ),
                            "per_crop_ms": per_crop_ms,
                            "repack_status": str(item.get("repack_status", "")),
                            "repack_reason": str(item.get("repack_reason", "")),
                        }
                ocr_client.shutdown()
                ocr_client = None

            return {
                "ultralytics_detections": ultralytics_detections,
                "app_detections": app_detections,
                "ocr_by_crop": ocr_by_crop,
            }
        finally:
            if det_client is not None:
                try:
                    det_client.shutdown()
                except Exception:
                    pass
            if ocr_client is not None:
                try:
                    ocr_client.shutdown()
                except Exception:
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _exact_two_sided_mcnemar(b_wins: int, a_wins: int) -> dict[str, Any]:
    d = int(b_wins) + int(a_wins)
    if d == 0:
        p = 1.0
    else:
        k = min(int(b_wins), int(a_wins))
        p = float(min(1.0, 2.0 * sum(math.comb(d, i) for i in range(k + 1)) / (2 ** d)))
    return {
        "b_wins": int(b_wins),
        "a_wins": int(a_wins),
        "discordant": int(d),
        "p_exact": p,
    }


def _relative_reduction_bootstrap(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, Any]],
    b_by_vid: dict[str, dict[str, Any]],
    field: str,
    seed: int = SEED,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Compute `% reduction = (sum_A - sum_B) / sum_A * 100` and signed `% change` with 95% cluster-bootstrap CI."""
    g = len(vids_sorted)
    arr_a = np.asarray([float(a_by_vid[v].get(field, 0.0)) for v in vids_sorted], dtype=float)
    arr_b = np.asarray([float(b_by_vid[v].get(field, 0.0)) for v in vids_sorted], dtype=float)
    tot_a = float(arr_a.sum())
    tot_b = float(arr_b.sum())
    if tot_a <= 0.0:
        return {
            "a_total": int(round(tot_a)),
            "b_total": int(round(tot_b)),
            "reduction_pct": None,
            "reduction_pct_ci95": None,
            "change_pct": None,
            "change_pct_ci95": None,
        }

    red0 = float((tot_a - tot_b) / tot_a * 100.0)
    chg0 = float((tot_b - tot_a) / tot_a * 100.0)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, g, size=(n_boot, g))
    sa = arr_a[idx_mat].sum(axis=1)
    sb = arr_b[idx_mat].sum(axis=1)
    valid = sa > 0.0
    if not np.any(valid):
        red_ci = [red0, red0]
        chg_ci = [chg0, chg0]
    else:
        red_draws = (sa[valid] - sb[valid]) / sa[valid] * 100.0
        chg_draws = -red_draws
        red_ci = [float(np.percentile(red_draws, 2.5)), float(np.percentile(red_draws, 97.5))]
        chg_ci = [float(np.percentile(chg_draws, 2.5)), float(np.percentile(chg_draws, 97.5))]
    return {
        "a_total": int(round(tot_a)),
        "b_total": int(round(tot_b)),
        "reduction_pct": red0,
        "reduction_pct_ci95": red_ci,
        "change_pct": chg0,
        "change_pct_ci95": chg_ci,
    }


def _paired_video_wilcoxon_suite(
    vids_sorted: list[str],
    a_by_vid: dict[str, dict[str, Any]],
    b_by_vid: dict[str, dict[str, Any]],
    include_e2e: bool = False,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank across video clusters (`diff = B - A`) with 12-decimal tie rounding."""
    img_vids = [v for v in vids_sorted if float(a_by_vid[v]["images"]) > 0]
    fpi_a = [float(a_by_vid[v]["fp"]) / float(a_by_vid[v]["images"]) for v in img_vids]
    fpi_b = [float(b_by_vid[v]["fp"]) / float(b_by_vid[v]["images"]) for v in img_vids]

    look_vids = [v for v in vids_sorted if float(a_by_vid[v]["lookalike_images"]) > 0]
    lk_fpi_a = [float(a_by_vid[v]["lookalike_fp"]) / float(a_by_vid[v]["lookalike_images"]) for v in look_vids]
    lk_fpi_b = [float(b_by_vid[v]["lookalike_fp"]) / float(b_by_vid[v]["lookalike_images"]) for v in look_vids]
    lk_ifp_a = [
        float(a_by_vid[v]["lookalike_images_with_fp"]) / float(a_by_vid[v]["lookalike_images"]) for v in look_vids
    ]
    lk_ifp_b = [
        float(b_by_vid[v]["lookalike_images_with_fp"]) / float(b_by_vid[v]["lookalike_images"]) for v in look_vids
    ]

    p_vids = [
        v
        for v in vids_sorted
        if (a_by_vid[v]["tp_all"] + a_by_vid[v]["fp"]) > 0 and (b_by_vid[v]["tp_all"] + b_by_vid[v]["fp"]) > 0
    ]
    prec_a = [float(a_by_vid[v]["tp_all"]) / float(a_by_vid[v]["tp_all"] + a_by_vid[v]["fp"]) for v in p_vids]
    prec_b = [float(b_by_vid[v]["tp_all"]) / float(b_by_vid[v]["tp_all"] + b_by_vid[v]["fp"]) for v in p_vids]

    gt_vids = [v for v in vids_sorted if (a_by_vid[v]["tp_all"] + a_by_vid[v]["fn_all"]) > 0]
    excluded_zero_gt = [v for v in vids_sorted if v not in gt_vids]
    p_gt_vids = [v for v in gt_vids if v in p_vids]
    prec_gt_a = [float(a_by_vid[v]["tp_all"]) / float(a_by_vid[v]["tp_all"] + a_by_vid[v]["fp"]) for v in p_gt_vids]
    prec_gt_b = [float(b_by_vid[v]["tp_all"]) / float(b_by_vid[v]["tp_all"] + b_by_vid[v]["fp"]) for v in p_gt_vids]

    rec_a = [float(a_by_vid[v]["tp_all"]) / float(a_by_vid[v]["tp_all"] + a_by_vid[v]["fn_all"]) for v in gt_vids]
    rec_b = [float(b_by_vid[v]["tp_all"]) / float(b_by_vid[v]["tp_all"] + b_by_vid[v]["fn_all"]) for v in gt_vids]

    def _f1(d: dict[str, Any]) -> float:
        denom = 2.0 * float(d["tp_all"]) + float(d["fp"]) + float(d["fn_all"])
        return float(2.0 * float(d["tp_all"]) / denom) if denom > 0.0 else 0.0

    f1_a = [_f1(a_by_vid[v]) for v in gt_vids]
    f1_b = [_f1(b_by_vid[v]) for v in gt_vids]

    out: dict[str, Any] = {
        "fp_per_image": {**paired_wilcoxon_and_sign_v2(fpi_b, fpi_a), "included_videos": img_vids},
        "lookalike_fp_per_image": {**paired_wilcoxon_and_sign_v2(lk_fpi_b, lk_fpi_a), "included_videos": look_vids},
        "lookalike_images_with_fp_rate": {
            **paired_wilcoxon_and_sign_v2(lk_ifp_b, lk_ifp_a),
            "included_videos": look_vids,
        },
        "detection_precision": {
            **paired_wilcoxon_and_sign_v2(prec_b, prec_a),
            "included_videos": p_vids,
            "excluded_zero_pred_videos": [v for v in vids_sorted if v not in p_vids],
        },
        "detection_precision_gt_pos": {
            **paired_wilcoxon_and_sign_v2(prec_gt_b, prec_gt_a),
            "included_videos": p_gt_vids,
        },
        "detection_recall": {
            **paired_wilcoxon_and_sign_v2(rec_b, rec_a),
            "included_videos": gt_vids,
            "excluded_zero_gt_videos": excluded_zero_gt,
        },
        "detection_f1": {
            **paired_wilcoxon_and_sign_v2(f1_b, f1_a),
            "included_videos": gt_vids,
            "excluded_zero_gt_videos": excluded_zero_gt,
        },
    }

    if include_e2e:
        sp_a = [float(a_by_vid[v]["spurious_fp_to_ocr"]) / float(a_by_vid[v]["images"]) for v in img_vids]
        sp_b = [float(b_by_vid[v]["spurious_fp_to_ocr"]) / float(b_by_vid[v]["images"]) for v in img_vids]
        lk_sp_a = [
            float(a_by_vid[v]["lookalike_spurious_fp_to_ocr"]) / float(a_by_vid[v]["lookalike_images"])
            for v in look_vids
        ]
        lk_sp_b = [
            float(b_by_vid[v]["lookalike_spurious_fp_to_ocr"]) / float(b_by_vid[v]["lookalike_images"])
            for v in look_vids
        ]
        elig_vids = [v for v in vids_sorted if float(a_by_vid[v]["eligible_gt"]) > 0]
        excl_elig = [v for v in vids_sorted if v not in elig_vids]
        e2e_a = [float(a_by_vid[v]["e2e_exact"]) / float(a_by_vid[v]["eligible_gt"]) for v in elig_vids]
        e2e_b = [float(b_by_vid[v]["e2e_exact"]) / float(b_by_vid[v]["eligible_gt"]) for v in elig_vids]
        ccer_a = [float(a_by_vid[v]["edit_sum"]) / float(a_by_vid[v]["gt_char_sum"]) for v in elig_vids]
        ccer_b = [float(b_by_vid[v]["edit_sum"]) / float(b_by_vid[v]["gt_char_sum"]) for v in elig_vids]
        mcer_a = [float(a_by_vid[v]["macro_cer_sum"]) / float(a_by_vid[v]["eligible_gt"]) for v in elig_vids]
        mcer_b = [float(b_by_vid[v]["macro_cer_sum"]) / float(b_by_vid[v]["eligible_gt"]) for v in elig_vids]

        out["spurious_fp_to_ocr_per_image"] = {
            **paired_wilcoxon_and_sign_v2(sp_b, sp_a),
            "included_videos": img_vids,
        }
        out["lookalike_spurious_fp_to_ocr_per_image"] = {
            **paired_wilcoxon_and_sign_v2(lk_sp_b, lk_sp_a),
            "included_videos": look_vids,
        }
        out["e2e_exact"] = {
            **paired_wilcoxon_and_sign_v2(e2e_b, e2e_a),
            "included_videos": elig_vids,
            "excluded_zero_eligible_videos": excl_elig,
        }
        out["corpus_cer"] = {
            **paired_wilcoxon_and_sign_v2(ccer_b, ccer_a),
            "included_videos": elig_vids,
            "excluded_zero_eligible_videos": excl_elig,
        }
        out["macro_cer"] = {
            **paired_wilcoxon_and_sign_v2(mcer_b, mcer_a),
            "included_videos": elig_vids,
            "excluded_zero_eligible_videos": excl_elig,
        }

    assert_no_nonfinite_numbers(out)
    return out


def _lookalike_image_mcnemar(
    scored_a: dict[str, Any],
    scored_b: dict[str, Any],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    a_imgs = {r["image_id"]: r for r in scored_a["per_image"] if r["scene_type"] == "lookalike_zero_plate"}
    b_imgs = {r["image_id"]: r for r in scored_b["per_image"] if r["scene_type"] == "lookalike_zero_plate"}
    assert set(a_imgs.keys()) == set(b_imgs.keys())
    both_fp = neither_fp = a_only_fp = b_only_fp = 0
    for iid in sorted(a_imgs.keys()):
        af = int(a_imgs[iid]["fp"] > 0)
        bf = int(b_imgs[iid]["fp"] > 0)
        if af and bf:
            both_fp += 1
        elif (not af) and (not bf):
            neither_fp += 1
        elif af and (not bf):
            a_only_fp += 1
        else:
            b_only_fp += 1
    mc = _exact_two_sided_mcnemar(a_only_fp, b_only_fp)
    return {
        "n_lookalike_images": len(a_imgs),
        f"{label_a}_images_with_fp": both_fp + a_only_fp,
        f"{label_b}_images_with_fp": both_fp + b_only_fp,
        "both_have_fp": both_fp,
        "neither_has_fp": neither_fp,
        f"{label_b}_eliminated_fp ({label_a}=1,{label_b}=0)": a_only_fp,
        f"{label_b}_added_fp ({label_a}=0,{label_b}=1)": b_only_fp,
        "discordant": mc["discordant"],
        "p_exact_two_sided": mc["p_exact"],
        "note": (
            "Reference exact two-sided McNemar on image-level FP presence across the 35 lookalike_zero_plate "
            "frames (primary cluster-aware test is video-cluster Wilcoxon)."
        ),
    }


def _eligible_plate_e2e_mcnemar(
    scored_a: dict[str, Any],
    scored_b: dict[str, Any],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    a_pl = {(r["image_id"], r["object_id"]): r for r in scored_a["per_eligible_plate"]}
    b_pl = {(r["image_id"], r["object_id"]): r for r in scored_b["per_eligible_plate"]}
    assert set(a_pl.keys()) == set(b_pl.keys())
    both_ok = both_err = b_only_ok = a_only_ok = 0
    for k in sorted(a_pl.keys()):
        ao = int(a_pl[k]["e2e_exact"])
        bo = int(b_pl[k]["e2e_exact"])
        if ao and bo:
            both_ok += 1
        elif (not ao) and (not bo):
            both_err += 1
        elif bo and (not ao):
            b_only_ok += 1
        else:
            a_only_ok += 1
    mc = _exact_two_sided_mcnemar(b_only_ok, a_only_ok)
    return {
        "n_eligible_plates": len(a_pl),
        f"{label_a}_exact": both_ok + a_only_ok,
        f"{label_b}_exact": both_ok + b_only_ok,
        "both_exact": both_ok,
        "both_wrong": both_err,
        f"{label_b}_only_exact": b_only_ok,
        f"{label_a}_only_exact": a_only_ok,
        "discordant": mc["discordant"],
        "p_exact_two_sided": mc["p_exact"],
        "note": "Reference plate-level exact two-sided McNemar across the 35 ocr_eval_eligible plates.",
    }


def _compute_paired_strata_cis(
    vids_sorted: list[str],
    scored_a: dict[str, Any],
    scored_b: dict[str, Any],
    has_e2e: bool,
) -> dict[str, dict[str, Any]]:
    """Paired B - A cluster-bootstrap CIs across pre-declared strata (`plate_height`, `time_of_day`, etc.)."""
    object_only_families = {"plate_height", "layout"}
    fp_single_keys = (
        "precision",
        "precision_ci95",
        "f1",
        "f1_ci95",
        "fp_per_image",
        "fp_per_image_ci95",
        "images_with_fp_rate",
        "images_with_fp_rate_ci95",
        "spurious_fp_to_ocr_per_image",
        "spurious_fp_to_ocr_per_image_ci95",
    )
    fp_diff_keys = (
        "delta_precision",
        "delta_precision_ci95",
        "delta_f1",
        "delta_f1_ci95",
        "delta_fp_per_image",
        "delta_fp_per_image_ci95",
        "delta_spurious_fp_to_ocr_per_image",
        "delta_spurious_fp_to_ocr_per_image_ci95",
    )
    e2e_single_keys = (
        "e2e_exact",
        "e2e_exact_ci95",
        "corpus_cer",
        "corpus_cer_ci95",
        "macro_cer",
        "macro_cer_ci95",
    )
    e2e_diff_keys = (
        "delta_e2e_exact",
        "delta_e2e_exact_ci95",
        "delta_corpus_cer",
        "delta_corpus_cer_ci95",
        "delta_macro_cer",
        "delta_macro_cer_ci95",
    )

    out: dict[str, dict[str, Any]] = {}
    for fam, a_buckets in scored_a["strata_by_video"].items():
        b_buckets = scored_b["strata_by_video"][fam]
        out[fam] = {}
        for bkt_name, a_vid in a_buckets.items():
            b_vid = b_buckets[bkt_name]
            boot = cluster_bootstrap_single_and_diff(vids_sorted, a_vid, b_vid, seed=SEED, n_boot=N_BOOT)
            pa = dict(boot["profile_a"])
            pb = dict(boot["profile_b"])
            df = dict(boot["diff_b_minus_a"])
            if fam in object_only_families:
                for k in fp_single_keys:
                    pa[k] = None
                    pb[k] = None
                for k in fp_diff_keys:
                    df[k] = None
            elif fam == "scene_type" and bkt_name == "lookalike_zero_plate":
                for k in ("precision", "precision_ci95"):
                    pa[k] = None
                    pb[k] = None
                for k in ("delta_precision", "delta_precision_ci95"):
                    df[k] = None
            if not has_e2e:
                for k in e2e_single_keys:
                    pa[k] = None
                    pb[k] = None
                for k in e2e_diff_keys:
                    df[k] = None
            out[fam][bkt_name] = {
                "model_a": pa,
                "model_b": pb,
                "diff_b_minus_a": df,
            }
    assert_no_nonfinite_numbers(out)
    return out


def _single_model_bundle(vids_sorted: list[str], sc: dict[str, Any], has_e2e: bool) -> dict[str, Any]:
    boot = cluster_bootstrap_single_and_diff(vids_sorted, sc["by_video"], None, seed=SEED, n_boot=N_BOOT)
    strata = compute_tier3_stratified_cis(vids_sorted, sc, seed=SEED, n_boot=N_BOOT)
    if not has_e2e:
        for fam_dict in strata.values():
            for bkt in fam_dict.values():
                for k in ("e2e_exact", "e2e_exact_ci95", "corpus_cer", "corpus_cer_ci95", "macro_cer", "macro_cer_ci95"):
                    bkt[k] = None
    return {
        "totals": sc["totals"],
        "traffic_with_plates": sc["traffic_with_plates"],
        "lookalike_zero_plate": sc["lookalike_zero_plate"],
        "latency_ms": sc["latency_ms"],
        "cluster_bootstrap": boot["profile_a"],
        "stratified": strata,
    }


def _render_posthoc_report_markdown(summary: dict[str, Any]) -> str:
    coh = summary["cohort"]
    lines: list[str] = [
        "# Báo cáo Đối chứng Mô hình Cơ sở Hậu nghiệm (`D5` vs `D6` đã khóa) trên 150 Ảnh Test Đường phố Độc lập",
        "",
        "> **Phân định phương pháp luận:** Lượt mở khóa đăng ký trước (`street-confirmatory-20261216T005119Z`) chỉ đánh giá",
        "> hệ thống triển khai cuối `D6` và `D6 + T4`. Toàn bộ số đo `D5`, `D5 + T4`, `Two-Zone Gate (0,45)` và `Consensus`",
        "> dưới đây là **phép đo đối chứng mô hình cơ sở bổ sung hậu nghiệm (*post-hoc baseline control*)** trên trọng số `D5`",
        "> cố định (`7e861ab3…`) tại cùng điểm vận hành `conf = 0,25`, `NMS = 0,70`, `IoU = 0,50` (`d6_rerun = false`,",
        "> `threshold_tuning = false`).",
        "",
        f"- **Mã lượt chạy hậu nghiệm (`run_id`):** `{summary['run_id']}`",
        f"- **Đối chiếu với lượt xác nhận `D6` đã khóa:** `{summary['d6_confirmatory_reference']['run_id']}` "
        f"(`raw_predictions_sha256 = {summary['d6_confirmatory_reference']['raw_predictions_sha256']}`)",
        f"- **Mã niêm phong tập test (`seal_sha256`):** `{summary['seal_sha256']}`",
        f"- **Trọng số kiểm chứng SHA-256:** `D5 = {summary['checkpoints']['D5']['sha256']}`, "
        f"`T4 = {summary['checkpoints']['T4']['sha256']}`",
        f"- **Quy mô tập test:** `{coh['images']}` ảnh / `{coh['videos']}` cụm video "
        f"(`{coh['traffic_with_plates_images']}` ảnh giao thông có biển + `{coh['lookalike_zero_plate_images']}` ảnh nền khó `0` biển; "
        f"`{coh['gt_all']}` hộp biển vật lý, `{coh['eligible_gt']}` biển `ocr_eval_eligible` / `{coh['gt_char_sum']}` ký tự; "
        f"bootstrap `{summary['bootstrap']['resamples']}` lần, `seed = {summary['bootstrap']['seed']}`).",
        "",
        "## 1. Khâu Phát hiện: `D5` (Đối chứng Hậu nghiệm) so với `D6` (Đã khóa) trên 4 Đường chạy",
        "",
        "| Đường chạy | Mô hình | TP / FP / FN | Precision (KTC 95%) | Recall (KTC 95%) | F1 (KTC 95%) | FP/ảnh toàn tập (KTC 95%) | FP/ảnh nền khó 0 biển (KTC 95%) | Ảnh nền khó có FP |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run_key in POSTHOC_DET_RUNS:
        for m_code in ("D5", "D6"):
            mb = summary["models"][m_code][run_key]
            tot = mb["totals"]
            lk = mb["lookalike_zero_plate"]
            ci = mb["cluster_bootstrap"]
            lines.append(
                f"| `{run_key}` | `{m_code}` | {tot['tp_all']} / {tot['fp']} / {tot['fn_all']} | "
                f"{_fmt_num(tot['precision'])} {_fmt_ci_num(ci['precision_ci95'])} | "
                f"{_fmt_num(tot['recall'])} {_fmt_ci_num(ci['recall_ci95'])} | "
                f"{_fmt_num(tot['f1'])} {_fmt_ci_num(ci['f1_ci95'])} | "
                f"{_fmt_num(tot['fp_per_image'])} {_fmt_ci_num(ci['fp_per_image_ci95'])} | "
                f"{_fmt_num(lk['fp_per_image'])} {_fmt_ci_num(ci['lookalike_fp_per_image_ci95'])} | "
                f"{lk['images_with_fp']}/{lk['images']} ({_fmt_pct(lk['images_with_fp_rate'])}) |"
            )

    lines.extend(
        [
            "",
            "### Kiểm định Có cặp `D6 - D5` (Cluster Bootstrap 20 Video + Wilcoxon Chính xác + Holm `m = 4`)",
            "",
            "| Đường chạy | % Giảm tổng FP (KTC 95%) | ΔFP/ảnh (`p_raw` / `p_Holm`) | ΔFP/ảnh nền khó (`p_raw` / `p_Holm`) | McNemar 35 ảnh nền khó (`D5->0` / `0->D6`, `p`) | ΔPrecision (`p_raw` / `p_Holm`) | ΔRecall (`p_raw` / `p_Holm`) | ΔF1 (`p_raw` / `p_Holm`) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for run_key in POSTHOC_DET_RUNS:
        comp = summary["paired_d6_minus_d5"]["detection_runs"][run_key]
        diff = comp["cluster_bootstrap"]["diff_b_minus_a"]
        hm = comp["holm_m4_across_4_runs"]
        mc = comp["lookalike_zero_plate_mcnemar"]
        d5_to_0 = mc["D6_eliminated_fp (D5=1,D6=0)"]
        z_to_d6 = mc["D6_added_fp (D5=0,D6=1)"]
        red_ci = comp["fp_reduction_pct_ci95"]
        red_str = (
            f"{comp['fp_reduction_pct']:.2f}% [{red_ci[0]:.2f}%, {red_ci[1]:.2f}%]"
            if comp["fp_reduction_pct"] is not None and red_ci is not None
            else "—"
        )
        lines.append(
            f"| `{run_key}` | {red_str} | "
            f"{_fmt_num(diff['delta_fp_per_image'])} {_fmt_ci_num(diff['delta_fp_per_image_ci95'])} "
            f"(`{hm['fp_per_image_p_raw']:.4g}` / `{hm['fp_per_image_p_holm']:.4g}`) | "
            f"{_fmt_num(diff['delta_lookalike_fp_per_image'])} {_fmt_ci_num(diff['delta_lookalike_fp_per_image_ci95'])} "
            f"(`{hm['lookalike_fp_per_image_p_raw']:.4g}` / `{hm['lookalike_fp_per_image_p_holm']:.4g}`) | "
            f"`{d5_to_0}/{z_to_d6}` (`p={mc['p_exact_two_sided']:.4g}`) | "
            f"{_fmt_num(diff['delta_precision'])} {_fmt_ci_num(diff['delta_precision_ci95'])} "
            f"(`{hm['detection_precision_p_raw']:.4g}` / `{hm['detection_precision_p_holm']:.4g}`) | "
            f"{_fmt_num(diff['delta_recall'])} {_fmt_ci_num(diff['delta_recall_ci95'])} "
            f"(`{hm['detection_recall_p_raw']:.4g}` / `{hm['detection_recall_p_holm']:.4g}`) | "
            f"{_fmt_num(diff['delta_f1'])} {_fmt_ci_num(diff['delta_f1_ci95'])} "
            f"(`{hm['detection_f1_p_raw']:.4g}` / `{hm['detection_f1_p_holm']:.4g}`) |"
        )

    lines.extend(
        [
            "",
            "## 2. Toàn quy trình `(D6 + T4)` so với `(D5 + T4)` ở `standard1280` & `standard640`",
            "",
            "| Cấu hình | Hệ thống | E2E Exact (KTC 95%) | Corpus CER (KTC 95%) | Macro CER (KTC 95%) | Lỗi E2E (`FN` / Lệch cắt / `T4`) | FP đẩy sang OCR/ảnh | CPU Det / OCR / Tổng TB (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for prof in POSTHOC_APP_PROFILES:
        e2e_c = summary["paired_d6_minus_d5"]["e2e_app_profiles"][prof]
        for m_code, dc_key in (("D5", "d5_error_decomposition"), ("D6", "d6_error_decomposition")):
            mb = summary["models"][m_code][prof]
            tot = mb["totals"]
            ci = mb["cluster_bootstrap"]
            dc = e2e_c[dc_key]
            lat = mb["latency_ms"]
            o_mean = lat["ocr_ms"]["mean"] if lat["ocr_ms"] else 0.0
            lines.append(
                f"| `{prof}` | `{m_code} + T4` | "
                f"{tot['e2e_exact']}/{tot['eligible_gt']} ({_fmt_pct(tot['e2e_exact_rate'])}) {_fmt_ci_pct(ci['e2e_exact_ci95'])} | "
                f"{_fmt_pct(tot['corpus_cer'])} {_fmt_ci_pct(ci['corpus_cer_ci95'])} | "
                f"{_fmt_pct(tot['macro_cer'])} {_fmt_ci_pct(ci['macro_cer_ci95'])} | "
                f"{dc['total_e2e_errors']} (`{dc['missed_by_detection']}` / `{dc['detected_but_crop_shift_broke_ocr']}` / `{dc['pure_ocr_recognition_failure']}`) | "
                f"{_fmt_num(tot['spurious_fp_to_ocr_per_image'])} (`{tot['spurious_fp_to_ocr']}` khung) | "
                f"{lat['det_ms']['mean']:.1f} / {o_mean:.1f} / {lat['total_ms']['mean']:.1f} |"
            )

    lines.extend(
        [
            "",
            "### Hiệu số Có cặp `(D6 + T4) - (D5 + T4)` (Holm `m = 2`)",
            "",
            "| Cấu hình | ΔE2E Exact (`p_raw` / `p_Holm`) | ΔCorpus CER (`p_raw` / `p_Holm`) | ΔFP đẩy sang OCR/ảnh (`p_raw` / `p_Holm`) | % Giảm FP đẩy sang OCR (KTC 95%) | ΔOCR ms/ảnh (TB) | ΔTổng CPU ms/ảnh (TB) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for prof in POSTHOC_APP_PROFILES:
        e2e_c = summary["paired_d6_minus_d5"]["e2e_app_profiles"][prof]
        diff = e2e_c["cluster_bootstrap"]["diff_b_minus_a"]
        hm = e2e_c["holm_m2_across_app_profiles"]
        sp = e2e_c["spurious_fp_to_ocr"]
        lat_d = e2e_c["latency_comparison_ms"]
        sp_red = (
            f"{sp['reduction_pct']:.2f}% [{sp['reduction_pct_ci95'][0]:.2f}%, {sp['reduction_pct_ci95'][1]:.2f}%]"
            if sp["reduction_pct"] is not None and sp["reduction_pct_ci95"] is not None
            else "—"
        )
        lines.append(
            f"| `{prof}` | {_fmt_pct(diff['delta_e2e_exact'])} {_fmt_ci_pct(diff['delta_e2e_exact_ci95'])} "
            f"(`{hm['e2e_exact_p_raw']:.4g}` / `{hm['e2e_exact_p_holm']:.4g}`) | "
            f"{_fmt_pct(diff['delta_corpus_cer'])} {_fmt_ci_pct(diff['delta_corpus_cer_ci95'])} "
            f"(`{hm['corpus_cer_p_raw']:.4g}` / `{hm['corpus_cer_p_holm']:.4g}`) | "
            f"{_fmt_num(diff['delta_spurious_fp_to_ocr_per_image'])} {_fmt_ci_num(diff['delta_spurious_fp_to_ocr_per_image_ci95'])} "
            f"(`{hm['spurious_fp_to_ocr_p_raw']:.4g}` / `{hm['spurious_fp_to_ocr_p_holm']:.4g}`) | "
            f"{sp_red} | {lat_d['delta_ocr_ms_mean']:+.1f} ms | {lat_d['delta_total_ms_mean']:+.1f} ms |"
        )

    lines.extend(
        [
            "",
            "## 3. Lọc Hai Vùng `Two-Zone Gate (0,45)` và `Consensus` Tính từ Khung Đã Lưu ở Cỡ `1280`",
            "",
            "| Đường chạy | Phương án | TP / FP / FN | Precision | Recall | F1 | FP/ảnh (Nền khó) | E2E Exact (+T4) | ΔFP/ảnh (`p_raw`) | ΔPrecision (`p_raw`) | ΔRecall (`p_raw`) | ΔF1 (`p_raw`) | ΔE2E Exact (`p_raw`) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for setting in TWO_ZONE_SETTINGS:
        d6_m = summary["models"]["D6"][setting]
        d6_t = d6_m["totals"]
        d6_lk = d6_m["lookalike_zero_plate"]
        d6_e2e = (
            f"{d6_t['e2e_exact']}/{d6_t['eligible_gt']} ({_fmt_pct(d6_t['e2e_exact_rate'])})"
            if d6_t["e2e_exact"] is not None
            else "—"
        )
        lines.append(
            f"| `{setting}` | `Single D6` | {d6_t['tp_all']} / {d6_t['fp']} / {d6_t['fn_all']} | "
            f"{_fmt_num(d6_t['precision'])} | {_fmt_num(d6_t['recall'])} | {_fmt_num(d6_t['f1'])} | "
            f"{_fmt_num(d6_t['fp_per_image'])} ({_fmt_num(d6_lk['fp_per_image'])}) | {d6_e2e} | — | — | — | — | — |"
        )
        for strat_name, pair_key in (
            ("TwoZone_045", "TwoZone_045_minus_D6"),
            ("Consensus", "Consensus_minus_D6"),
            ("Consensus_1to1", "Consensus_1to1_minus_D6"),
        ):
            pc = summary["paired_two_zone_and_consensus_vs_d6"][setting][pair_key]
            st = pc["strategy_totals"]
            slk = pc["strategy_lookalike_zero_plate"]
            df = pc["cluster_bootstrap"]["diff_b_minus_a"]
            wc = pc["wilcoxon"]
            e2e_str = (
                f"{st['e2e_exact']}/{st['eligible_gt']} ({_fmt_pct(st['e2e_exact_rate'])})"
                if st["e2e_exact"] is not None
                else "—"
            )
            d_e2e_str = (
                f"{_fmt_pct(df['delta_e2e_exact'])} {_fmt_ci_pct(df['delta_e2e_exact_ci95'])} "
                f"(`p={wc['e2e_exact']['primary_p']:.4g}`)"
                if st["e2e_exact"] is not None
                else "—"
            )
            lines.append(
                f"| `{setting}` | `{strat_name}` | {st['tp_all']} / {st['fp']} / {st['fn_all']} | "
                f"{_fmt_num(st['precision'])} | {_fmt_num(st['recall'])} | {_fmt_num(st['f1'])} | "
                f"{_fmt_num(st['fp_per_image'])} ({_fmt_num(slk['fp_per_image'])}) | {e2e_str} | "
                f"{_fmt_num(df['delta_fp_per_image'])} {_fmt_ci_num(df['delta_fp_per_image_ci95'])} (`p={wc['fp_per_image']['primary_p']:.4g}`) | "
                f"{_fmt_num(df['delta_precision'])} {_fmt_ci_num(df['delta_precision_ci95'])} (`p={wc['detection_precision']['primary_p']:.4g}`) | "
                f"{_fmt_num(df['delta_recall'])} {_fmt_ci_num(df['delta_recall_ci95'])} (`p={wc['detection_recall']['primary_p']:.4g}`) | "
                f"{_fmt_num(df['delta_f1'])} {_fmt_ci_num(df['delta_f1_ci95'])} (`p={wc['detection_f1']['primary_p']:.4g}`) | "
                f"{d_e2e_str} |"
            )

    lines.extend(
        [
            "",
            "## 4. Phân tầng Chiều cao Biển số & Ngày/Đêm (`standard1280` & `standard640`, KTC 95% Cluster Bootstrap)",
            "",
            "| Cấu hình | Chiều | Nhóm | Ảnh / GT / Eligible | `D5` -> `D6` Precision | `D5` -> `D6` Recall (`ΔRecall`) | `D5` -> `D6` F1 (`ΔF1`) | `D5` -> `D6` FP/ảnh (`ΔFP/ảnh`) | `D5+T4` -> `D6+T4` E2E |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for prof in POSTHOC_APP_PROFILES:
        st_comp = summary["paired_d6_minus_d5"]["detection_runs"][prof]["stratified_comparison"]
        for dim_name in ("plate_height", "time_of_day", "scene_type"):
            for bkt_name, b_item in st_comp[dim_name].items():
                ma = b_item["model_a"]
                mb = b_item["model_b"]
                df = b_item["diff_b_minus_a"]
                cnt = mb["counts"]
                p_cell = (
                    f"{_fmt_num(ma['precision'])} -> {_fmt_num(mb['precision'])}"
                    if mb["precision"] is not None
                    else "—"
                )
                r_cell = (
                    f"{_fmt_num(ma['recall'])} -> {_fmt_num(mb['recall'])} ({_fmt_num(df['delta_recall'])} {_fmt_ci_num(df['delta_recall_ci95'])})"
                    if mb["recall"] is not None
                    else "—"
                )
                f1_cell = (
                    f"{_fmt_num(ma['f1'])} -> {_fmt_num(mb['f1'])} ({_fmt_num(df['delta_f1'])} {_fmt_ci_num(df['delta_f1_ci95'])})"
                    if mb["f1"] is not None
                    else "—"
                )
                fp_cell = (
                    f"{_fmt_num(ma['fp_per_image'])} -> {_fmt_num(mb['fp_per_image'])} ({_fmt_num(df['delta_fp_per_image'])} {_fmt_ci_num(df['delta_fp_per_image_ci95'])})"
                    if mb["fp_per_image"] is not None
                    else "—"
                )
                e2e_cell = (
                    f"{_fmt_pct(ma['e2e_exact'])} -> {_fmt_pct(mb['e2e_exact'])}"
                    if cnt["eligible_gt"] > 0
                    else "—"
                )
                lines.append(
                    f"| `{prof}` | `{dim_name}` | `{bkt_name}` | "
                    f"{cnt['images']} / {cnt['gt_all']} / {cnt['eligible_gt']} | "
                    f"{p_cell} | {r_cell} | {f1_cell} | {fp_cell} | {e2e_cell} |"
                )

    lines.append("")
    return "\n".join(lines)


def materialize_posthoc_outputs(d5_raw_payload: dict[str, Any], target_dir: Path) -> dict[str, Any]:
    """Pure deterministic computation of `d6_vs_d5_summary.json`, `d6_vs_d5_report.md`, and CSVs."""
    if d5_raw_payload.get("schema") != POSTHOC_RAW_SCHEMA:
        raise ValueError(f"Unexpected post-hoc raw schema: {d5_raw_payload.get('schema')!r}")

    records = list(d5_raw_payload["records_snapshot"])
    records.sort(key=lambda r: str(r["image_id"]))
    vids_sorted = sorted({str(r["group_id"]) for r in records})

    d6_ref = d5_raw_payload["d6_confirmatory_reference"]
    d6_ultra = d6_ref["ultralytics_detections"]
    d6_app = d6_ref["app_detections"]
    d6_ocr = d6_ref["ocr_by_crop"]
    gt_ocr = d6_ref["gt_ocr_by_object"]

    d5_ultra = d5_raw_payload["d5_ultralytics_detections"]
    d5_app = d5_raw_payload["d5_app_detections"]
    d5_ocr = d5_raw_payload["d5_ocr_by_crop"]

    scored_d5: dict[str, dict[str, Any]] = {}
    scored_d6: dict[str, dict[str, Any]] = {}
    models_out: dict[str, dict[str, Any]] = {
        "D5": {},
        "D6": {},
        "TwoZone_045": {},
        "Consensus": {},
        "Consensus_1to1": {},
    }

    for u_name, _ in ULTRALYTICS_RUNS:
        scored_d5[u_name] = score_profile_det_and_e2e(records, d5_ultra[u_name], ocr_by_crop=None)
        scored_d6[u_name] = score_profile_det_and_e2e(records, d6_ultra[u_name], ocr_by_crop=None)
        models_out["D5"][u_name] = _single_model_bundle(vids_sorted, scored_d5[u_name], has_e2e=False)
        models_out["D6"][u_name] = _single_model_bundle(vids_sorted, scored_d6[u_name], has_e2e=False)

    for prof in POSTHOC_APP_PROFILES:
        scored_d5[prof] = score_profile_det_and_e2e(records, d5_app[prof], ocr_by_crop=d5_ocr)
        scored_d6[prof] = score_profile_det_and_e2e(records, d6_app[prof], ocr_by_crop=d6_ocr)
        models_out["D5"][prof] = _single_model_bundle(vids_sorted, scored_d5[prof], has_e2e=True)
        models_out["D6"][prof] = _single_model_bundle(vids_sorted, scored_d6[prof], has_e2e=True)

    # Error decompositions via standalone GT-crop T4 diagnostic (already locked in D6 raw_predictions)
    gt_diag_d5 = score_gt_crop_ocr_diagnostic(
        records,
        gt_ocr,
        e2e_results_by_profile={p: scored_d5[p] for p in POSTHOC_APP_PROFILES},
        seed=SEED,
        n_boot=N_BOOT,
    )
    gt_diag_d6 = score_gt_crop_ocr_diagnostic(
        records,
        gt_ocr,
        e2e_results_by_profile={p: scored_d6[p] for p in POSTHOC_APP_PROFILES},
        seed=SEED,
        n_boot=N_BOOT,
    )

    # Paired D6 - D5 across all 4 detection runs + Holm m = 4 per endpoint
    det_runs_comp: dict[str, dict[str, Any]] = {}
    for run_key in POSTHOC_DET_RUNS:
        has_e2e = run_key in POSTHOC_APP_PROFILES
        sc5 = scored_d5[run_key]
        sc6 = scored_d6[run_key]
        boot = cluster_bootstrap_single_and_diff(
            vids_sorted, sc5["by_video"], sc6["by_video"], seed=SEED, n_boot=N_BOOT
        )
        wilc = _paired_video_wilcoxon_suite(
            vids_sorted, sc5["by_video"], sc6["by_video"], include_e2e=has_e2e
        )
        fp_red = _relative_reduction_bootstrap(vids_sorted, sc5["by_video"], sc6["by_video"], "fp")
        lk_red = _relative_reduction_bootstrap(vids_sorted, sc5["by_video"], sc6["by_video"], "lookalike_fp")
        mc_lk = _lookalike_image_mcnemar(sc5, sc6, "D5", "D6")
        strata_comp = _compute_paired_strata_cis(vids_sorted, sc5, sc6, has_e2e=has_e2e)
        det_runs_comp[run_key] = {
            "contrast": "D6 - D5",
            "d5_totals": sc5["totals"],
            "d6_totals": sc6["totals"],
            "d5_lookalike_zero_plate": sc5["lookalike_zero_plate"],
            "d6_lookalike_zero_plate": sc6["lookalike_zero_plate"],
            "fp_reduction_pct": fp_red["reduction_pct"],
            "fp_reduction_pct_ci95": fp_red["reduction_pct_ci95"],
            "fp_change_pct": fp_red["change_pct"],
            "fp_change_pct_ci95": fp_red["change_pct_ci95"],
            "lookalike_fp_reduction_pct": lk_red["reduction_pct"],
            "lookalike_fp_reduction_pct_ci95": lk_red["reduction_pct_ci95"],
            "cluster_bootstrap": boot,
            "wilcoxon": wilc,
            "lookalike_zero_plate_mcnemar": mc_lk,
            "stratified_comparison": strata_comp,
        }

    for ep_name, w_key in (
        ("fp_per_image", "fp_per_image"),
        ("lookalike_fp_per_image", "lookalike_fp_per_image"),
        ("detection_precision", "detection_precision"),
        ("detection_recall", "detection_recall"),
        ("detection_f1", "detection_f1"),
    ):
        raw_ps = [float(det_runs_comp[rk]["wilcoxon"][w_key]["primary_p"]) for rk in POSTHOC_DET_RUNS]
        adj_ps = holm_adjust(raw_ps)
        for rk, pr, pa in zip(POSTHOC_DET_RUNS, raw_ps, adj_ps):
            hm = det_runs_comp[rk].setdefault("holm_m4_across_4_runs", {"family_size_m": 4, "alpha": 0.05})
            hm[f"{ep_name}_p_raw"] = pr
            hm[f"{ep_name}_p_holm"] = pa
            hm[f"{ep_name}_significant_005"] = bool(pa < 0.05)

    # Paired E2E (D6 + T4) - (D5 + T4) across standard1280 & standard640 + Holm m = 2
    e2e_comp: dict[str, dict[str, Any]] = {}
    for prof in POSTHOC_APP_PROFILES:
        sc5 = scored_d5[prof]
        sc6 = scored_d6[prof]
        comp_det = det_runs_comp[prof]
        sp_red = _relative_reduction_bootstrap(vids_sorted, sc5["by_video"], sc6["by_video"], "spurious_fp_to_ocr")
        lk_sp_red = _relative_reduction_bootstrap(
            vids_sorted, sc5["by_video"], sc6["by_video"], "lookalike_spurious_fp_to_ocr"
        )
        lat5 = sc5["latency_ms"]
        lat6 = sc6["latency_ms"]
        o5 = lat5["ocr_ms"] or {"mean": 0.0, "median": 0.0, "p95": 0.0}
        o6 = lat6["ocr_ms"] or {"mean": 0.0, "median": 0.0, "p95": 0.0}
        e2e_comp[prof] = {
            "contrast": "(D6 + T4) - (D5 + T4)",
            "d5_totals": sc5["totals"],
            "d6_totals": sc6["totals"],
            "cluster_bootstrap": comp_det["cluster_bootstrap"],
            "wilcoxon": {
                k: comp_det["wilcoxon"][k]
                for k in (
                    "e2e_exact",
                    "corpus_cer",
                    "macro_cer",
                    "spurious_fp_to_ocr_per_image",
                    "lookalike_spurious_fp_to_ocr_per_image",
                )
            },
            "plate_level_e2e_mcnemar": _eligible_plate_e2e_mcnemar(sc5, sc6, "D5_T4", "D6_T4"),
            "d5_error_decomposition": gt_diag_d5["error_decomposition"][prof],
            "d6_error_decomposition": gt_diag_d6["error_decomposition"][prof],
            "spurious_fp_to_ocr": {
                "d5_total": sc5["totals"]["spurious_fp_to_ocr"],
                "d6_total": sc6["totals"]["spurious_fp_to_ocr"],
                "d5_per_image": sc5["totals"]["spurious_fp_to_ocr_per_image"],
                "d6_per_image": sc6["totals"]["spurious_fp_to_ocr_per_image"],
                "delta_per_image": comp_det["cluster_bootstrap"]["diff_b_minus_a"][
                    "delta_spurious_fp_to_ocr_per_image"
                ],
                "delta_per_image_ci95": comp_det["cluster_bootstrap"]["diff_b_minus_a"][
                    "delta_spurious_fp_to_ocr_per_image_ci95"
                ],
                "reduction_pct": sp_red["reduction_pct"],
                "reduction_pct_ci95": sp_red["reduction_pct_ci95"],
                "lookalike_d5_total": sc5["lookalike_zero_plate"]["spurious_fp_to_ocr"],
                "lookalike_d6_total": sc6["lookalike_zero_plate"]["spurious_fp_to_ocr"],
                "lookalike_d5_per_image": sc5["lookalike_zero_plate"]["spurious_fp_to_ocr_per_image"],
                "lookalike_d6_per_image": sc6["lookalike_zero_plate"]["spurious_fp_to_ocr_per_image"],
                "lookalike_reduction_pct": lk_sp_red["reduction_pct"],
                "lookalike_reduction_pct_ci95": lk_sp_red["reduction_pct_ci95"],
            },
            "latency_comparison_ms": {
                "d5_t4": lat5,
                "d6_t4": lat6,
                "delta_det_ms_mean": float(lat6["det_ms"]["mean"] - lat5["det_ms"]["mean"]),
                "delta_ocr_ms_mean": float(o6["mean"] - o5["mean"]),
                "delta_total_ms_mean": float(lat6["total_ms"]["mean"] - lat5["total_ms"]["mean"]),
                "delta_det_ms_median": float(lat6["det_ms"]["median"] - lat5["det_ms"]["median"]),
                "delta_ocr_ms_median": float(o6["median"] - o5["median"]),
                "delta_total_ms_median": float(lat6["total_ms"]["median"] - lat5["total_ms"]["median"]),
            },
        }

    for ep_name, w_key in (
        ("e2e_exact", "e2e_exact"),
        ("corpus_cer", "corpus_cer"),
        ("macro_cer", "macro_cer"),
        ("spurious_fp_to_ocr", "spurious_fp_to_ocr_per_image"),
    ):
        raw_ps = [float(e2e_comp[pf]["wilcoxon"][w_key]["primary_p"]) for pf in POSTHOC_APP_PROFILES]
        adj_ps = holm_adjust(raw_ps)
        for pf, pr, pa in zip(POSTHOC_APP_PROFILES, raw_ps, adj_ps):
            hm = e2e_comp[pf].setdefault("holm_m2_across_app_profiles", {"family_size_m": 2, "alpha": 0.05})
            hm[f"{ep_name}_p_raw"] = pr
            hm[f"{ep_name}_p_holm"] = pa
            hm[f"{ep_name}_significant_005"] = bool(pa < 0.05)

    # Saved-box Two-Zone Gate (0.45), Consensus, and Consensus_1to1 on ultralytics_1280 & standard1280
    scored_combos: dict[str, dict[str, dict[str, Any]]] = {
        "TwoZone_045": {},
        "Consensus": {},
        "Consensus_1to1": {},
    }
    combo_vs_d6: dict[str, dict[str, Any]] = {s: {} for s in TWO_ZONE_SETTINGS}

    for setting in TWO_ZONE_SETTINGS:
        has_e2e = setting == "standard1280"
        d6_map = d6_app["standard1280"] if has_e2e else d6_ultra["ultralytics_1280"]
        d5_map = d5_app["standard1280"] if has_e2e else d5_ultra["ultralytics_1280"]
        ocr_ref = d6_ocr if has_e2e else None

        tz_map = filter_two_zone_detections(d6_map, d5_map, hi_thr=0.45, lo_thr=0.25, d5_thr=0.25, iou_thr=0.50)
        cs_map = filter_two_zone_detections(d6_map, d5_map, hi_thr=2.0, lo_thr=0.25, d5_thr=0.25, iou_thr=0.50)
        c1_map = filter_consensus_1to1_detections(d6_map, d5_map, d6_thr=0.25, d5_thr=0.25, iou_thr=0.50)

        for strat_name, smap in (
            ("TwoZone_045", tz_map),
            ("Consensus", cs_map),
            ("Consensus_1to1", c1_map),
        ):
            sc_s = score_profile_det_and_e2e(records, smap, ocr_by_crop=ocr_ref)
            scored_combos[strat_name][setting] = sc_s
            models_out[strat_name][setting] = _single_model_bundle(vids_sorted, sc_s, has_e2e=has_e2e)

            sc6 = scored_d6[setting]
            boot = cluster_bootstrap_single_and_diff(
                vids_sorted, sc6["by_video"], sc_s["by_video"], seed=SEED, n_boot=N_BOOT
            )
            wilc = _paired_video_wilcoxon_suite(
                vids_sorted, sc6["by_video"], sc_s["by_video"], include_e2e=has_e2e
            )
            fp_red = _relative_reduction_bootstrap(vids_sorted, sc6["by_video"], sc_s["by_video"], "fp")
            item: dict[str, Any] = {
                "contrast": f"{strat_name} - D6",
                "d6_totals": sc6["totals"],
                "strategy_totals": sc_s["totals"],
                "d6_lookalike_zero_plate": sc6["lookalike_zero_plate"],
                "strategy_lookalike_zero_plate": sc_s["lookalike_zero_plate"],
                "fp_reduction_vs_d6_pct": fp_red["reduction_pct"],
                "fp_reduction_vs_d6_pct_ci95": fp_red["reduction_pct_ci95"],
                "cluster_bootstrap": boot,
                "wilcoxon": wilc,
                "lookalike_zero_plate_mcnemar": _lookalike_image_mcnemar(sc6, sc_s, "D6", strat_name),
            }
            if has_e2e:
                gt_diag_combo = score_gt_crop_ocr_diagnostic(
                    records,
                    gt_ocr,
                    e2e_results_by_profile={strat_name: sc_s},
                    seed=SEED,
                    n_boot=N_BOOT,
                )
                item["strategy_error_decomposition"] = gt_diag_combo["error_decomposition"][strat_name]
                item["plate_level_e2e_mcnemar"] = _eligible_plate_e2e_mcnemar(sc6, sc_s, "D6_T4", f"{strat_name}_T4")
                item["latency_ms"] = sc_s["latency_ms"]
            combo_vs_d6[setting][f"{strat_name}_minus_D6"] = item

    for strat_name in ("TwoZone_045", "Consensus", "Consensus_1to1"):
        pkey = f"{strat_name}_minus_D6"
        for ep_name, w_key in (
            ("fp_per_image", "fp_per_image"),
            ("detection_precision", "detection_precision"),
            ("detection_recall", "detection_recall"),
            ("detection_f1", "detection_f1"),
        ):
            raw_ps = [float(combo_vs_d6[st][pkey]["wilcoxon"][w_key]["primary_p"]) for st in TWO_ZONE_SETTINGS]
            adj_ps = holm_adjust(raw_ps)
            for st, pr, pa in zip(TWO_ZONE_SETTINGS, raw_ps, adj_ps):
                hm = combo_vs_d6[st][pkey].setdefault("holm_m2_across_1280_settings", {"family_size_m": 2, "alpha": 0.05})
                hm[f"{ep_name}_p_raw"] = pr
                hm[f"{ep_name}_p_holm"] = pa
                hm[f"{ep_name}_significant_005"] = bool(pa < 0.05)

    ref_tot = scored_d6["standard1280"]["totals"]
    summary: dict[str, Any] = {
        "schema": POSTHOC_SUMMARY_SCHEMA,
        "run_id": str(d5_raw_payload["run_id"]),
        "started_at": str(d5_raw_payload["started_at"]),
        "finished_at": str(d5_raw_payload["finished_at"]),
        "methodological_status": {
            "role": "post_hoc_baseline_control",
            "distinct_from_preregistration": True,
            "d6_rerun": False,
            "t4_on_d6_crops_rerun": False,
            "gt_crop_t4_rerun": False,
            "threshold_tuning": False,
        },
        "seal_sha256": str(d5_raw_payload["seal_sha256"]),
        "protocol_sha256": str(d5_raw_payload["protocol_sha256"]),
        "d6_confirmatory_reference": {
            "run_id": str(d6_ref["run_id"]),
            "raw_predictions_path": str(d6_ref["raw_predictions_path"]),
            "raw_predictions_sha256": str(d6_ref["raw_predictions_sha256"]),
            "summary_sha256": str(d6_ref["summary_sha256"]),
        },
        "checkpoints": copy.deepcopy(d5_raw_payload["checkpoints"]),
        "bootstrap": {"seed": SEED, "resamples": N_BOOT, "ci_percentiles": [2.5, 97.5]},
        "cohort": {
            "images": ref_tot["images"],
            "videos": len(vids_sorted),
            "video_group_ids": vids_sorted,
            "traffic_with_plates_images": scored_d6["standard1280"]["traffic_with_plates"]["images"],
            "lookalike_zero_plate_images": scored_d6["standard1280"]["lookalike_zero_plate"]["images"],
            "gt_all": ref_tot["gt_all"],
            "eligible_gt": ref_tot["eligible_gt"],
            "gt_char_sum": ref_tot["gt_char_sum"],
            "unreadable_gt": ref_tot["unreadable_gt"],
            "out_of_alphabet_gt": ref_tot["out_of_alphabet_gt"],
        },
        "gt_crop_ocr_diagnostic_totals": gt_diag_d6["totals"],
        "models": models_out,
        "paired_d6_minus_d5": {
            "detection_runs": det_runs_comp,
            "e2e_app_profiles": e2e_comp,
        },
        "paired_two_zone_and_consensus_vs_d6": combo_vs_d6,
    }
    assert_no_nonfinite_numbers(summary)

    target_dir.mkdir(parents=True, exist_ok=True)

    # Materialize d6_vs_d5_per_video.csv
    vid_rows: list[dict[str, Any]] = []
    for run_key in POSTHOC_DET_RUNS:
        has_tz = run_key in TWO_ZONE_SETTINGS
        for v in vids_sorted:
            b5 = scored_d5[run_key]["by_video"][v]
            b6 = scored_d6[run_key]["by_video"][v]
            btz = scored_combos["TwoZone_045"][run_key]["by_video"][v] if has_tz else None
            bcs = scored_combos["Consensus"][run_key]["by_video"][v] if has_tz else None
            imgs = b6["images"]
            vid_rows.append(
                {
                    "setting": run_key,
                    "group_id": v,
                    "images": imgs,
                    "gt_all": b6["tp_all"] + b6["fn_all"],
                    "d5_tp": b5["tp_all"],
                    "d5_fp": b5["fp"],
                    "d5_fn": b5["fn_all"],
                    "d6_tp": b6["tp_all"],
                    "d6_fp": b6["fp"],
                    "d6_fn": b6["fn_all"],
                    "delta_fp_d6_minus_d5": b6["fp"] - b5["fp"],
                    "delta_fp_per_image_d6_minus_d5": round((b6["fp"] - b5["fp"]) / imgs, 6) if imgs else 0.0,
                    "lookalike_images": b6["lookalike_images"],
                    "d5_lookalike_fp": b5["lookalike_fp"],
                    "d6_lookalike_fp": b6["lookalike_fp"],
                    "eligible_gt": b6["eligible_gt"],
                    "d5_e2e_exact": b5["e2e_exact"] if run_key in POSTHOC_APP_PROFILES else None,
                    "d6_e2e_exact": b6["e2e_exact"] if run_key in POSTHOC_APP_PROFILES else None,
                    "d5_spurious_fp_to_ocr": b5["spurious_fp_to_ocr"] if run_key in POSTHOC_APP_PROFILES else None,
                    "d6_spurious_fp_to_ocr": b6["spurious_fp_to_ocr"] if run_key in POSTHOC_APP_PROFILES else None,
                    "two_zone_045_tp": btz["tp_all"] if btz is not None else None,
                    "two_zone_045_fp": btz["fp"] if btz is not None else None,
                    "two_zone_045_e2e_exact": (
                        btz["e2e_exact"] if (btz is not None and run_key == "standard1280") else None
                    ),
                    "consensus_tp": bcs["tp_all"] if bcs is not None else None,
                    "consensus_fp": bcs["fp"] if bcs is not None else None,
                }
            )
    _write_csv(
        target_dir / "d6_vs_d5_per_video.csv",
        [
            "setting",
            "group_id",
            "images",
            "gt_all",
            "d5_tp",
            "d5_fp",
            "d5_fn",
            "d6_tp",
            "d6_fp",
            "d6_fn",
            "delta_fp_d6_minus_d5",
            "delta_fp_per_image_d6_minus_d5",
            "lookalike_images",
            "d5_lookalike_fp",
            "d6_lookalike_fp",
            "eligible_gt",
            "d5_e2e_exact",
            "d6_e2e_exact",
            "d5_spurious_fp_to_ocr",
            "d6_spurious_fp_to_ocr",
            "two_zone_045_tp",
            "two_zone_045_fp",
            "two_zone_045_e2e_exact",
            "consensus_tp",
            "consensus_fp",
        ],
        vid_rows,
    )

    # Materialize d6_vs_d5_e2e_per_plate.csv
    gt_row_map = {(r["image_id"], r["object_id"]): r for r in gt_diag_d6["rows"]}
    plate_rows: list[dict[str, Any]] = []
    for prof in POSTHOC_APP_PROFILES:
        d5_pl = {(r["image_id"], r["object_id"]): r for r in scored_d5[prof]["per_eligible_plate"]}
        d6_pl = {(r["image_id"], r["object_id"]): r for r in scored_d6[prof]["per_eligible_plate"]}
        tz_pl = (
            {(r["image_id"], r["object_id"]): r for r in scored_combos["TwoZone_045"]["standard1280"]["per_eligible_plate"]}
            if prof == "standard1280"
            else {}
        )
        for key in sorted(d6_pl.keys()):
            r5 = d5_pl[key]
            r6 = d6_pl[key]
            rg = gt_row_map[key]
            rtz = tz_pl.get(key)
            plate_rows.append(
                {
                    "profile": prof,
                    "image_id": r6["image_id"],
                    "group_id": r6["group_id"],
                    "object_id": r6["object_id"],
                    "time_of_day": r6["time_of_day"],
                    "layout": r6["layout"],
                    "height_px": r6["height_px"],
                    "height_bucket": r6["height_bucket"],
                    "gt_text": r6["gt_text"],
                    "gt_len": r6["gt_len"],
                    "gt_crop_t4_pred": rg["pred_text"],
                    "gt_crop_t4_exact": rg["exact"],
                    "d5_det_matched": r5["det_matched"],
                    "d5_iou": r5["iou"],
                    "d5_det_conf": r5["det_conf"],
                    "d5_pred_text": r5["pred_text"],
                    "d5_e2e_exact": r5["e2e_exact"],
                    "d5_edit_distance": r5["edit_distance"],
                    "d6_det_matched": r6["det_matched"],
                    "d6_iou": r6["iou"],
                    "d6_det_conf": r6["det_conf"],
                    "d6_pred_text": r6["pred_text"],
                    "d6_e2e_exact": r6["e2e_exact"],
                    "d6_edit_distance": r6["edit_distance"],
                    "two_zone_045_det_matched": rtz["det_matched"] if rtz is not None else None,
                    "two_zone_045_e2e_exact": rtz["e2e_exact"] if rtz is not None else None,
                }
            )
    _write_csv(
        target_dir / "d6_vs_d5_e2e_per_plate.csv",
        [
            "profile",
            "image_id",
            "group_id",
            "object_id",
            "time_of_day",
            "layout",
            "height_px",
            "height_bucket",
            "gt_text",
            "gt_len",
            "gt_crop_t4_pred",
            "gt_crop_t4_exact",
            "d5_det_matched",
            "d5_iou",
            "d5_det_conf",
            "d5_pred_text",
            "d5_e2e_exact",
            "d5_edit_distance",
            "d6_det_matched",
            "d6_iou",
            "d6_det_conf",
            "d6_pred_text",
            "d6_e2e_exact",
            "d6_edit_distance",
            "two_zone_045_det_matched",
            "two_zone_045_e2e_exact",
        ],
        plate_rows,
    )

    _atomic_write_json(target_dir / "d6_vs_d5_summary.json", summary)
    report_md = _render_posthoc_report_markdown(summary)
    (target_dir / "d6_vs_d5_report.md").write_text(report_md, encoding="utf-8")
    return summary


def _check_posthoc_d5_not_already_run(access_log: Path, seal_sha256: str, resolved_root: str) -> None:
    if not access_log.is_file():
        raise RuntimeError(
            f"CONFIRMATORY_NOT_COMPLETED: missing street_holdout_access.jsonl ({access_log}); "
            "cannot run post-hoc D5 control before confirmatory D6 evaluation has completed."
        )
    import json

    has_confirmatory_completed = False
    for line in access_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        matches_dataset = entry.get("seal_sha256") == seal_sha256 or entry.get("root") == resolved_root
        if not matches_dataset:
            continue
        if entry.get("event") == "completed":
            has_confirmatory_completed = True
        if entry.get("event") in {"posthoc_d5_control_started", "posthoc_d5_control_completed"}:
            raise RuntimeError(
                f"POSTHOC_D5_ALREADY_RUN: street_holdout_access.jsonl already records {entry.get('event')} "
                f"for run_id={entry.get('run_id')} at {entry.get('at')} (seal_sha256={entry.get('seal_sha256')})"
            )
    if not has_confirmatory_completed:
        raise RuntimeError(
            f"CONFIRMATORY_NOT_COMPLETED: street_holdout_access.jsonl has no 'completed' confirmatory event "
            f"for seal_sha256={seal_sha256}."
        )


def run_posthoc_d5_suite(
    root: Path = DEFAULT_DATASET_ROOT,
    d6_confirmatory_dir: Path = DEFAULT_D6_CONFIRMATORY_DIR,
    expected_d6_raw_sha256: str = DEFAULT_D6_RAW_SHA256,
    out_root: Path = DEFAULT_OUT_ROOT,
    access_log: Path = DEFAULT_ACCESS_LOG,
    confirm_one_shot: bool = False,
    recompute_dir: Path | None = None,
    backend: Callable[[list[dict[str, Any]], dict[str, dict[str, str]]], dict[str, Any]] | None = None,
    checkpoints: dict[str, dict[str, Any]] | None = None,
    authorization_reason: str = DEFAULT_AUTHORIZATION_REASON,
) -> Path:
    """Execute either read-only `--recompute-only` or the one-shot post-hoc D5 control evaluation."""
    import json

    out_root = Path(out_root)
    access_log = Path(access_log)

    if recompute_dir is not None:
        recompute_dir = Path(recompute_dir)
        raw_path = recompute_dir / "d5_raw_predictions.json"
        if not raw_path.is_file():
            raise FileNotFoundError(f"POSTHOC_D5_RAW_PREDICTIONS_MISSING: {raw_path}")
        raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
        recomp_out = _allocate_run_dir(out_root, f"{recompute_dir.name}-recompute")
        recomp_summary = materialize_posthoc_outputs(raw_payload, recomp_out)

        orig_sum_path = recompute_dir / "d6_vs_d5_summary.json"
        max_diff = 0.0
        exact_bytes = False
        if orig_sum_path.is_file():
            orig_summary = json.loads(orig_sum_path.read_text(encoding="utf-8"))
            max_diff = _max_abs_numeric_diff(orig_summary, recomp_summary)
            if not math.isfinite(max_diff) or max_diff != 0.0:
                raise ValueError(f"RECOMPUTE_PARITY_DRIFT: max_abs_numeric_diff={max_diff}")
            exact_bytes = (recomp_out / "d6_vs_d5_summary.json").read_bytes() == orig_sum_path.read_bytes()

        _atomic_write_json(
            recomp_out / "recompute_parity.json",
            {
                "source_run_dir": str(recompute_dir.resolve()),
                "recomputed_at": _utc_now_iso(),
                "max_abs_numeric_diff": float(max_diff),
                "exact_match": bool(max_diff == 0.0 and exact_bytes),
            },
        )
        return recomp_out

    # --- Live One-Shot Post-Hoc D5 Path ---
    if not confirm_one_shot:
        raise PermissionError(
            "MISSING_ONE_SHOT_CONFIRMATION_FLAG: pass --i-understand-posthoc-d5-is-one-shot to run D5 control once."
        )

    root = Path(root)
    d6_confirmatory_dir = Path(d6_confirmatory_dir)
    seal_file = root / "seal.json"
    if not seal_file.is_file():
        raise FileNotFoundError(f"SEAL_MISSING: {seal_file}")
    prelim_seal = json.loads(seal_file.read_text(encoding="utf-8"))
    resolved_root = str(root.resolve())
    _check_posthoc_d5_not_already_run(access_log, str(prelim_seal.get("seal_sha256", "")), resolved_root)

    verified_ckpts = validate_posthoc_d5_checkpoints(
        checkpoints or DEFAULT_POSTHOC_CHECKPOINTS, check_disk=True
    )
    seal = verify_street_test_seal(root)
    _check_posthoc_d5_not_already_run(access_log, str(seal["seal_sha256"]), resolved_root)

    d6_raw_path = d6_confirmatory_dir / "raw_predictions.json"
    d6_sum_path = d6_confirmatory_dir / "summary.json"
    if not d6_sum_path.is_file():
        raise FileNotFoundError(f"D6_SUMMARY_MISSING: {d6_sum_path}")
    d6_raw = verify_locked_d6_raw_predictions(
        d6_raw_path=d6_raw_path,
        expected_sha256=expected_d6_raw_sha256,
        expected_seal_sha256=str(seal["seal_sha256"]),
    )
    d6_sum_sha = sha256_file(d6_sum_path)
    d6_raw_sha = sha256_file(d6_raw_path)

    records: list[dict[str, Any]] = []
    for entry in seal["entries"]:
        rec = json.loads((root / entry["record_file"]).read_text(encoding="utf-8"))
        records.append(rec)
    records.sort(key=lambda r: str(r["image_id"]))

    sealed_ids = [str(r["image_id"]) for r in records]
    d6_snap_ids = sorted(str(r["image_id"]) for r in d6_raw["records_snapshot"])
    if sealed_ids != d6_snap_ids:
        raise ValueError("D6_RECORDS_MISMATCH: locked D6 image_ids do not match sealed street test records")

    d6_ref_meta = {
        "run_id": str(d6_raw["run_id"]),
        "raw_predictions_path": str(d6_raw_path.resolve()),
        "raw_predictions_sha256": d6_raw_sha,
        "summary_sha256": d6_sum_sha,
    }
    run_dir = _allocate_run_dir(out_root, "street-posthoc-d5-control")
    protocol = build_posthoc_protocol_payload(
        seal=seal,
        checkpoints=verified_ckpts,
        d6_ref_meta=d6_ref_meta,
        authorization_reason=authorization_reason,
    )
    protocol_path = run_dir / "posthoc_protocol.json"
    _atomic_write_json(protocol_path, protocol)
    protocol_sha = sha256_file(protocol_path)

    started_at = _utc_now_iso()
    _append_access_log(
        access_log,
        {
            "at": started_at,
            "event": "posthoc_d5_control_started",
            "run_id": run_dir.name,
            "root": resolved_root,
            "seal_sha256": seal["seal_sha256"],
            "protocol_sha256": protocol_sha,
            "d6_confirmatory_run_id": str(d6_raw["run_id"]),
            "d6_raw_predictions_sha256": d6_raw_sha,
            "models": ["D5", "T4"],
            "d6_rerun": False,
            "threshold_tuning": False,
            "authorization_reason": str(authorization_reason),
        },
    )

    active_backend = backend if backend is not None else RealPosthocD5CpuBackend()
    infer_out = active_backend(records, verified_ckpts)
    finished_at = _utc_now_iso()

    # Embed only the D6 slices compared here so --recompute-only is 100% self-contained
    d6_kept_ocr_keys: set[str] = set()
    for prof in POSTHOC_APP_PROFILES:
        for img_entry in d6_raw["app_detections"][prof].values():
            for det in img_entry.get("detections", []):
                if det.get("crop_key"):
                    d6_kept_ocr_keys.add(str(det["crop_key"]))
    d6_ocr_subset = {k: v for k, v in d6_raw["ocr_by_crop"].items() if k in d6_kept_ocr_keys}

    records_snapshot = [
        {
            "image_id": str(r["image_id"]),
            "group_id": str(r["group_id"]),
            "time_of_day": str(r["time_of_day"]),
            "has_lookalike_distractors": bool(r["has_lookalike_distractors"]),
            "width": int(r["width"]),
            "height": int(r["height"]),
            "note": str(r.get("note", "")),
            "objects": copy.deepcopy(r["objects"]),
        }
        for r in records
    ]

    d5_raw_payload: dict[str, Any] = {
        "schema": POSTHOC_RAW_SCHEMA,
        "run_id": run_dir.name,
        "started_at": started_at,
        "finished_at": finished_at,
        "seal_sha256": seal["seal_sha256"],
        "protocol_sha256": protocol_sha,
        "checkpoints": verified_ckpts,
        "records_snapshot": records_snapshot,
        "d6_confirmatory_reference": {
            **d6_ref_meta,
            "ultralytics_detections": {
                u_name: copy.deepcopy(d6_raw["ultralytics_detections"][u_name]) for u_name, _ in ULTRALYTICS_RUNS
            },
            "app_detections": {
                prof: copy.deepcopy(d6_raw["app_detections"][prof]) for prof in POSTHOC_APP_PROFILES
            },
            "ocr_by_crop": copy.deepcopy(d6_ocr_subset),
            "gt_ocr_by_object": copy.deepcopy(d6_raw["gt_ocr_by_object"]),
        },
        "d5_ultralytics_detections": infer_out["ultralytics_detections"],
        "d5_app_detections": infer_out["app_detections"],
        "d5_ocr_by_crop": infer_out["ocr_by_crop"],
    }
    d5_raw_path = run_dir / "d5_raw_predictions.json"
    _atomic_write_json(d5_raw_path, d5_raw_payload)

    written_summary = materialize_posthoc_outputs(d5_raw_payload, run_dir)

    # Determinism, D6 summary zero-diff parity, & locked-D6 immutability postcheck before recording completion
    reloaded_raw = json.loads(d5_raw_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="street-posthoc-d5-check-") as post_tmp:
        check_summary = materialize_posthoc_outputs(reloaded_raw, Path(post_tmp))
        diff = _max_abs_numeric_diff(written_summary, check_summary)
        if not math.isfinite(diff) or diff != 0.0:
            raise RuntimeError(f"POSTCHECK_DETERMINISM_FAILED: diff={diff}")
    locked_d6_summary = json.loads(d6_sum_path.read_text(encoding="utf-8"))
    for u_name, _ in ULTRALYTICS_RUNS:
        for k in ("totals", "traffic_with_plates", "lookalike_zero_plate", "latency_ms", "cluster_bootstrap"):
            d6_diff = _max_abs_numeric_diff(
                written_summary["models"]["D6"][u_name][k],
                locked_d6_summary["tier_1_confirmatory"]["ultralytics"][u_name][k],
            )
            if not math.isfinite(d6_diff) or d6_diff != 0.0:
                raise RuntimeError(f"D6_PARITY_DRIFT on {u_name}.{k}: diff={d6_diff}")
    for prof in POSTHOC_APP_PROFILES:
        for k in ("totals", "traffic_with_plates", "lookalike_zero_plate", "latency_ms", "cluster_bootstrap"):
            d6_diff = _max_abs_numeric_diff(
                written_summary["models"]["D6"][prof][k],
                locked_d6_summary["tier_1_confirmatory"]["app_profiles"][prof][k],
            )
            if not math.isfinite(d6_diff) or d6_diff != 0.0:
                raise RuntimeError(f"D6_PARITY_DRIFT on {prof}.{k}: diff={d6_diff}")
    if sha256_file(d6_raw_path) != d6_raw_sha or sha256_file(d6_sum_path) != d6_sum_sha:
        raise RuntimeError("LOCKED_D6_ARTIFACT_MODIFIED: SHA-256 drift detected on locked D6 directory!")

    _append_access_log(
        access_log,
        {
            "at": _utc_now_iso(),
            "event": "posthoc_d5_control_completed",
            "run_id": run_dir.name,
            "root": resolved_root,
            "seal_sha256": seal["seal_sha256"],
            "d6_confirmatory_run_id": str(d6_raw["run_id"]),
            "d6_raw_predictions_sha256": d6_raw_sha,
            "d5_raw_predictions_sha256": sha256_file(d5_raw_path),
            "d6_vs_d5_summary_sha256": sha256_file(run_dir / "d6_vs_d5_summary.json"),
            "models": ["D5", "T4"],
            "d6_rerun": False,
            "threshold_tuning": False,
            "authorization_reason": str(authorization_reason),
        },
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    import json

    ap = argparse.ArgumentParser(
        description="One-shot post-hoc D5 baseline control against locked D6 predictions on the 150-image street test."
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT)
    ap.add_argument("--d6-confirmatory-dir", type=Path, default=DEFAULT_D6_CONFIRMATORY_DIR)
    ap.add_argument("--expected-d6-raw-sha256", type=str, default=DEFAULT_D6_RAW_SHA256)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--access-log", type=Path, default=DEFAULT_ACCESS_LOG)
    ap.add_argument("--i-understand-posthoc-d5-is-one-shot", dest="confirm_one_shot", action="store_true")
    ap.add_argument("--recompute-only", type=Path, default=None)
    ap.add_argument("--d5-checkpoint", type=str, default=DEFAULT_POSTHOC_CHECKPOINTS["D5"]["path"])
    ap.add_argument("--d5-sha256", type=str, default=DEFAULT_POSTHOC_CHECKPOINTS["D5"]["sha256"])
    ap.add_argument("--t4-checkpoint", type=str, default=DEFAULT_POSTHOC_CHECKPOINTS["T4"]["path"])
    ap.add_argument("--t4-sha256", type=str, default=DEFAULT_POSTHOC_CHECKPOINTS["T4"]["sha256"])
    args = ap.parse_args(argv)

    if args.recompute_only is not None:
        recomp_dir = run_posthoc_d5_suite(
            root=args.root,
            out_root=args.out_root,
            access_log=args.access_log,
            confirm_one_shot=False,
            recompute_dir=args.recompute_only,
            backend=None,
            checkpoints=None,
        )
        parity = json.loads((recomp_dir / "recompute_parity.json").read_text(encoding="utf-8"))
        print(
            f"RECOMPUTED_POSTHOC_D5 {recomp_dir} max_abs_numeric_diff={parity['max_abs_numeric_diff']:.2e} "
            f"exact_match={parity['exact_match']}",
            flush=True,
        )
        return 0

    ckpts = {
        "D5": {**DEFAULT_POSTHOC_CHECKPOINTS["D5"], "path": args.d5_checkpoint, "sha256": args.d5_sha256},
        "T4": {**DEFAULT_POSTHOC_CHECKPOINTS["T4"], "path": args.t4_checkpoint, "sha256": args.t4_sha256},
    }
    run_dir = run_posthoc_d5_suite(
        root=args.root,
        d6_confirmatory_dir=args.d6_confirmatory_dir,
        expected_d6_raw_sha256=args.expected_d6_raw_sha256,
        out_root=args.out_root,
        access_log=args.access_log,
        confirm_one_shot=bool(args.confirm_one_shot),
        recompute_dir=None,
        backend=None,
        checkpoints=ckpts,
    )
    print(f"POSTHOC_D5_CONTROL_COMPLETE {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
