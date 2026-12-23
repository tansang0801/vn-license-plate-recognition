"""TDD suite for one-shot post-hoc D5 baseline control evaluation on the 150-image street test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile as _tempfile
import types

import numpy as np
from PIL import Image
import pytest

from scripts.run_street_confirmatory_test import run_confirmatory_suite
from scripts.run_street_posthoc_d5_control import (
    RealPosthocD5CpuBackend,
    build_posthoc_protocol_payload,
    filter_consensus_1to1_detections,
    filter_two_zone_detections,
    main as posthoc_main,
    run_posthoc_d5_suite,
    validate_posthoc_d5_checkpoints,
)
from scripts.seal_street_test import create_street_test_seal
from scripts.street_test.stats_core import assert_no_nonfinite_numbers, score_profile_det_and_e2e


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dummy_all_checkpoints(tmp_path: Path) -> dict[str, dict[str, str]]:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    d5_p = ckpt_dir / "d5_best.pt"
    d6_p = ckpt_dir / "d6_best.pt"
    t4_p = ckpt_dir / "t4_best.pt"
    d5_p.write_bytes(b"dummy-d5-bg544-weights")
    d6_p.write_bytes(b"dummy-d6-street-weights")
    t4_p.write_bytes(b"dummy-t4-ocr-weights")
    return {
        "D5": {
            "code": "D5",
            "alias": "Det_M0",
            "role": "Post-hoc baseline detector (bg544)",
            "path": str(d5_p),
            "sha256": _sha256(d5_p),
        },
        "D6": {
            "code": "D6",
            "alias": "Det_M1",
            "role": "Final deployed detector",
            "path": str(d6_p),
            "sha256": _sha256(d6_p),
        },
        "T4": {
            "code": "T4",
            "alias": "OCR_T4",
            "role": "Final deployed OCR",
            "path": str(t4_p),
            "sha256": _sha256(t4_p),
        },
    }


def _make_synthetic_street_dataset(root: Path, n_traffic: int = 4, n_lookalike: int = 3) -> Path:
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "records").mkdir(parents=True, exist_ok=True)

    videos_manifest = []
    total_frames = n_traffic + n_lookalike
    for idx in range(total_frames):
        iid = f"img_{idx:03d}"
        vid_id = f"vid{idx:08d}"
        group_id = f"street_yt_{vid_id}"
        tod = "day" if idx % 2 == 0 else "night"
        img_path = root / "frames" / f"{iid}.jpg"
        Image.new("RGB", (640, 360), (25 + idx * 10, 60, 90)).save(img_path, quality=95)
        img_sha = _sha256(img_path)

        videos_manifest.append(
            {
                "video": f"yt_{vid_id}_seg1_0-10.mp4",
                "video_sha256": "b" * 64,
                "group_id": group_id,
                "frames": [
                    {
                        "image_id": iid,
                        "file": f"frames/{iid}.jpg",
                        "frame_index": 1,
                        "time_s": 2.0,
                        "width": 640,
                        "height": 360,
                        "sharpness": 160.0,
                        "sha256": img_sha,
                    }
                ],
            }
        )

        is_traffic = idx < n_traffic
        if is_traffic:
            # Include large (>=40px), medium (20-40px), and small (<20px) plates across traffic frames
            large_or_med_box = (
                [40.0, 100.0, 140.0, 148.0] if idx % 2 == 0 else [40.0, 100.0, 140.0, 128.0]
            )
            objs = [
                {
                    "object_id": "r1",
                    "class_id": 0,
                    "class_name": "plate",
                    "bbox_xyxy": large_or_med_box,
                    "annotation_origin": "human_review",
                    "human_confirmed": True,
                    "readability": "readable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": True,
                    "plate_text": f"59A1234{idx}",
                    "layout": "2_row",
                },
                {
                    "object_id": "r2",
                    "class_id": 0,
                    "class_name": "plate",
                    "bbox_xyxy": [300.0, 120.0, 355.0, 134.0],
                    "annotation_origin": "human_review",
                    "human_confirmed": True,
                    "readability": "unreadable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": False,
                    "plate_text": "",
                    "layout": "1_row",
                },
            ]
            has_lookalike = False
            note = ""
        else:
            objs = []
            has_lookalike = True
            note = "Biển hiệu số điện thoại và hộp đèn chữ nhật ngoài phố"

        rec = {
            "schema": "street-test-record/1",
            "image_id": iid,
            "source_path": str(img_path),
            "image_sha256": img_sha,
            "width": 640,
            "height": 360,
            "source_dataset": "vn_street_independent_test_202612",
            "group_id": group_id,
            "split": "test",
            "time_of_day": tod,
            "has_lookalike_distractors": has_lookalike,
            "annotation_status": "complete",
            "labels_complete_for_classes": [0],
            "class_checks": {
                "0": {
                    "by": "sang",
                    "kind": "human",
                    "at": "2026-12-16T00:30:00+00:00",
                    "source": "human_review",
                }
            },
            "objects": objs,
            "revision": 2,
            "history": [
                {
                    "revision": 2,
                    "at": "2026-12-16T00:30:00+00:00",
                    "reviewer": "sang",
                    "reviewer_kind": "human",
                    "status": "complete",
                }
            ],
            "note": note,
        }
        (root / "records" / f"{iid}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (root / "frames-manifest.json").write_text(
        json.dumps({"videos": videos_manifest, "total_frames": total_frames}, indent=2),
        encoding="utf-8",
    )
    (root / "leak-check-report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "video_id_overlaps": [],
                "sha256_overlaps_count": 0,
                "dhash_le20_external_count": 0,
                "dhash_le20_internal_pairs": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


class FakeD6ConfirmatoryBackend:
    """Simulates the locked D6 + T4 confirmatory evaluation."""

    def __call__(self, records: list[dict], checkpoints: dict[str, dict]) -> dict:
        assert set(checkpoints.keys()) == {"D6", "T4"}
        ultra = {"ultralytics_1280": {}, "ultralytics_640": {}}
        app_det = {"standard640": {}, "standard960": {}, "standard1280": {}, "tiled640": {}}
        ocr_by_crop = {}
        gt_ocr_by_object = {}

        for idx, rec in enumerate(records):
            iid = rec["image_id"]
            objs = rec["objects"]
            for u_name, lat in (("ultralytics_1280", 120.0), ("ultralytics_640", 60.0)):
                dets = []
                if objs:
                    conf = 0.88 if idx != 1 else 0.36
                    dets.append({"box_clipped_xyxy": list(objs[0]["bbox_xyxy"]), "confidence": conf})
                    if u_name == "ultralytics_1280" and idx == 0:
                        # Mid-zone spurious FP without D5 overlap -> filtered out by Two-Zone(0.45)
                        dets.append({"box_clipped_xyxy": [10.0, 10.0, 75.0, 35.0], "confidence": 0.31})
                elif idx == len(records) - 1:
                    dets.append({"box_clipped_xyxy": [12.0, 12.0, 82.0, 36.0], "confidence": 0.34})
                ultra[u_name][iid] = {"latency_ms": lat, "detections": dets}

            for prof, lat in (
                ("standard640", 150.0),
                ("standard960", 230.0),
                ("standard1280", 420.0),
                ("tiled640", 1400.0),
            ):
                dets = []
                if objs:
                    if prof != "standard640" or idx % 2 == 0:
                        ckey = f"{prof}:{iid}:d0"
                        conf = 0.90 if idx != 1 else 0.38
                        dets.append(
                            {
                                "box_clipped_xyxy": list(objs[0]["bbox_xyxy"]),
                                "confidence": conf,
                                "crop_key": ckey,
                            }
                        )
                        ocr_by_crop[ckey] = {
                            "transcript": objs[0]["plate_text"],
                            "score": 0.97,
                            "per_crop_ms": 20.0,
                            "repack_status": "repacked",
                        }
                    if prof == "standard1280" and idx == 0:
                        fp_key = f"{prof}:{iid}:d1"
                        dets.append(
                            {
                                "box_clipped_xyxy": [10.0, 10.0, 75.0, 35.0],
                                "confidence": 0.30,
                                "crop_key": fp_key,
                            }
                        )
                        ocr_by_crop[fp_key] = {
                            "transcript": "09091111",
                            "score": 0.61,
                            "per_crop_ms": 20.0,
                            "repack_status": "fallback_original",
                        }
                elif idx == len(records) - 1 and prof in ("standard1280", "standard640", "tiled640"):
                    fp_key = f"{prof}:{iid}:fp0"
                    dets.append(
                        {
                            "box_clipped_xyxy": [15.0, 18.0, 88.0, 44.0],
                            "confidence": 0.33,
                            "crop_key": fp_key,
                        }
                    )
                    ocr_by_crop[fp_key] = {
                        "transcript": "12345678",
                        "score": 0.55,
                        "per_crop_ms": 20.0,
                        "repack_status": "fallback_original",
                    }
                app_det[prof][iid] = {"latency_ms": lat, "detections": dets}

            for obj in objs:
                if obj["ocr_eval_eligible"]:
                    gt_ocr_by_object[f"{iid}:{obj['object_id']}"] = {
                        "transcript": obj["plate_text"],
                        "score": 0.99,
                        "per_crop_ms": 18.0,
                        "repack_status": "repacked",
                    }

        return {
            "ultralytics_detections": ultra,
            "app_detections": app_det,
            "ocr_by_crop": ocr_by_crop,
            "gt_ocr_by_object": gt_ocr_by_object,
        }


class FakePosthocD5Backend:
    """Simulates D5 + T4 post-hoc control (higher street FP rate than D6)."""

    def __init__(self, should_fail: bool = False):
        self.calls = 0
        self.should_fail = should_fail

    def __call__(self, records: list[dict], checkpoints: dict[str, dict]) -> dict:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("SIMULATED_D5_BACKEND_CRASH")
        assert set(checkpoints.keys()) == {"D5", "T4"}

        ultra = {"ultralytics_1280": {}, "ultralytics_640": {}}
        app_det = {"standard1280": {}, "standard640": {}}
        ocr_by_crop = {}

        for idx, rec in enumerate(records):
            iid = rec["image_id"]
            objs = rec["objects"]
            for u_name, lat in (("ultralytics_1280", 118.0), ("ultralytics_640", 59.0)):
                dets = []
                if objs:
                    dets.append({"box_clipped_xyxy": list(objs[0]["bbox_xyxy"]), "confidence": 0.85})
                # D5 fires extra street FPs on every frame (different box from D6's mid-zone FP!)
                dets.append({"box_clipped_xyxy": [200.0, 20.0, 280.0, 52.0], "confidence": 0.58})
                dets.append({"box_clipped_xyxy": [410.0, 30.0, 495.0, 66.0], "confidence": 0.44})
                ultra[u_name][iid] = {"latency_ms": lat, "detections": dets}

            for prof, lat in (("standard1280", 415.0), ("standard640", 148.0)):
                dets = []
                if objs and (prof == "standard1280" or idx == 0):
                    ckey = f"d5:{prof}:{iid}:d0"
                    dets.append(
                        {
                            "box_clipped_xyxy": list(objs[0]["bbox_xyxy"]),
                            "confidence": 0.84,
                            "crop_key": ckey,
                        }
                    )
                    # Simulate 1 crop-shift OCR error on idx == 2 for D5
                    pred_txt = "59A00000" if idx == 2 else objs[0]["plate_text"]
                    ocr_by_crop[ckey] = {
                        "transcript": pred_txt,
                        "score": 0.91,
                        "per_crop_ms": 20.0,
                        "repack_status": "repacked",
                    }
                for fi, fp_box in enumerate(([200.0, 20.0, 280.0, 52.0], [410.0, 30.0, 495.0, 66.0])):
                    fkey = f"d5:{prof}:{iid}:fp{fi}"
                    dets.append(
                        {
                            "box_clipped_xyxy": fp_box,
                            "confidence": 0.52 - 0.08 * fi,
                            "crop_key": fkey,
                        }
                    )
                    ocr_by_crop[fkey] = {
                        "transcript": "09887766",
                        "score": 0.62,
                        "per_crop_ms": 20.0,
                        "repack_status": "fallback_original",
                    }
                app_det[prof][iid] = {"latency_ms": lat, "detections": dets}

        return {
            "ultralytics_detections": ultra,
            "app_detections": app_det,
            "ocr_by_crop": ocr_by_crop,
        }


def test_two_zone_and_consensus_filters_and_e2e_crop_reuse():
    records = [
        {
            "image_id": "im1",
            "group_id": "street_yt_v0000000001",
            "time_of_day": "day",
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "object_id": "g1",
                    "class_id": 0,
                    "bbox_xyxy": [10.0, 10.0, 110.0, 55.0],
                    "readability": "readable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": True,
                    "plate_text": "51F88888",
                    "layout": "1_row",
                },
                {
                    "object_id": "g2",
                    "class_id": 0,
                    "bbox_xyxy": [200.0, 100.0, 300.0, 145.0],
                    "readability": "readable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": True,
                    "plate_text": "43A11522",
                    "layout": "2_row",
                },
            ],
        }
    ]
    d6_det = {
        "im1": {
            "latency_ms": 400.0,
            "detections": [
                # High-conf >= 0.45 WITHOUT D5 support: kept by Two-Zone(0.45), dropped by Consensus
                {"box_clipped_xyxy": [10.0, 10.0, 110.0, 55.0], "confidence": 0.72, "crop_key": "k_hi"},
                # Mid-zone [0.25, 0.45) WITH D5 support (IoU = 1.0 >= 0.50): kept by both
                {"box_clipped_xyxy": [200.0, 100.0, 300.0, 145.0], "confidence": 0.34, "crop_key": "k_mid_ok"},
                # Mid-zone [0.25, 0.45) WITHOUT D5 support: dropped by both
                {"box_clipped_xyxy": [450.0, 20.0, 520.0, 60.0], "confidence": 0.31, "crop_key": "k_mid_fp"},
            ],
        }
    }
    d5_det = {
        "im1": {
            "latency_ms": 390.0,
            "detections": [
                {"box_clipped_xyxy": [202.0, 100.0, 300.0, 145.0], "confidence": 0.29, "crop_key": "d5_k0"},
                {"box_clipped_xyxy": [500.0, 200.0, 580.0, 240.0], "confidence": 0.60, "crop_key": "d5_fp"},
            ],
        }
    }
    d6_ocr = {
        "k_hi": {"transcript": "51F-888.88", "score": 0.99, "per_crop_ms": 25.0, "repack_status": "fallback"},
        "k_mid_ok": {"transcript": "43A-115.22", "score": 0.95, "per_crop_ms": 25.0, "repack_status": "repacked"},
        "k_mid_fp": {"transcript": "09051234", "score": 0.52, "per_crop_ms": 25.0, "repack_status": "fallback"},
    }

    tz = filter_two_zone_detections(d6_det, d5_det, hi_thr=0.45, lo_thr=0.25, d5_thr=0.25, iou_thr=0.50)
    assert [d["crop_key"] for d in tz["im1"]["detections"]] == ["k_hi", "k_mid_ok"]
    assert tz["im1"]["latency_ms"] == pytest.approx(790.0)

    sc_tz = score_profile_det_and_e2e(records, tz, ocr_by_crop=d6_ocr)
    assert sc_tz["totals"]["tp_all"] == 2
    assert sc_tz["totals"]["fp"] == 0
    assert sc_tz["totals"]["e2e_exact"] == 2
    assert sc_tz["totals"]["spurious_fp_to_ocr"] == 0
    assert sc_tz["latency_ms"]["ocr_ms"]["mean"] == pytest.approx(50.0)

    cons_many = filter_two_zone_detections(d6_det, d5_det, hi_thr=2.0, lo_thr=0.25, d5_thr=0.25, iou_thr=0.50)
    assert [d["crop_key"] for d in cons_many["im1"]["detections"]] == ["k_mid_ok"]

    cons_1to1 = filter_consensus_1to1_detections(d6_det, d5_det, d6_thr=0.25, d5_thr=0.25, iou_thr=0.50)
    assert [d["crop_key"] for d in cons_1to1["im1"]["detections"]] == ["k_mid_ok"]


def test_safety_gates_missing_flag_bad_hashes_d6_forbidden_and_d6_immutability(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_gates")
    create_street_test_seal(ds_root, expected_complete_images=7, min_complete_videos=7, min_lookalike_zero_plate_images=3)
    all_ckpts = _make_dummy_all_checkpoints(tmp_path)
    out_root = tmp_path / "holdout_out"
    access_log = out_root / "street_holdout_access.jsonl"

    d6_dir = run_confirmatory_suite(
        root=ds_root,
        out_root=out_root,
        access_log=access_log,
        confirm_final=True,
        backend=FakeD6ConfirmatoryBackend(),
        checkpoints={"D6": all_ckpts["D6"], "T4": all_ckpts["T4"]},
    )
    d6_raw_sha = _sha256(d6_dir / "raw_predictions.json")
    d5_ckpts = {"D5": all_ckpts["D5"], "T4": all_ckpts["T4"]}
    d5_backend = FakePosthocD5Backend()

    # 1. Missing --i-understand-posthoc-d5-is-one-shot
    with pytest.raises(PermissionError, match="i-understand-posthoc-d5-is-one-shot"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_raw_sha,
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=False,
            backend=d5_backend,
            checkpoints=d5_ckpts,
        )
    assert d5_backend.calls == 0

    # 2. D6 is strictly forbidden in post-hoc D5 checkpoints
    with pytest.raises(ValueError, match="ONLY_D5_AND_T4_ALLOWED"):
        validate_posthoc_d5_checkpoints(all_ckpts, check_disk=True)

    # 3. Bad D5 checkpoint SHA-256
    bad_d5 = {"D5": {**all_ckpts["D5"], "sha256": "f" * 64}, "T4": all_ckpts["T4"]}
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_raw_sha,
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=True,
            backend=d5_backend,
            checkpoints=bad_d5,
        )
    assert d5_backend.calls == 0

    # 4. Wrong expected D6 raw_predictions.json SHA-256
    with pytest.raises(ValueError, match="D6_RAW_SHA256_MISMATCH"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256="0" * 64,
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=True,
            backend=d5_backend,
            checkpoints=d5_ckpts,
        )
    assert d5_backend.calls == 0

    # 5. Missing confirmatory 'completed' entry in access_log -> must refuse to run post-hoc D5
    empty_access_log = tmp_path / "empty_street_holdout_access.jsonl"
    with pytest.raises(RuntimeError, match="CONFIRMATORY_NOT_COMPLETED"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_raw_sha,
            out_root=out_root,
            access_log=empty_access_log,
            confirm_one_shot=True,
            backend=d5_backend,
            checkpoints=d5_ckpts,
        )
    assert d5_backend.calls == 0


def test_posthoc_one_shot_suite_stats_audit_log_second_run_block_and_recompute_parity(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_full", n_traffic=4, n_lookalike=3)
    seal = create_street_test_seal(ds_root, expected_complete_images=7, min_complete_videos=7, min_lookalike_zero_plate_images=3)
    all_ckpts = _make_dummy_all_checkpoints(tmp_path)
    out_root = tmp_path / "holdout_out"
    access_log = out_root / "street_holdout_access.jsonl"

    d6_dir = run_confirmatory_suite(
        root=ds_root,
        out_root=out_root,
        access_log=access_log,
        confirm_final=True,
        backend=FakeD6ConfirmatoryBackend(),
        checkpoints={"D6": all_ckpts["D6"], "T4": all_ckpts["T4"]},
    )
    d6_before_hashes = {p.name: _sha256(p) for p in d6_dir.iterdir() if p.is_file()}
    initial_access_lines = access_log.read_text(encoding="utf-8").splitlines()
    assert len(initial_access_lines) == 2

    d5_ckpts = {"D5": all_ckpts["D5"], "T4": all_ckpts["T4"]}
    proto = build_posthoc_protocol_payload(
        seal=seal,
        checkpoints=d5_ckpts,
        d6_ref_meta={
            "run_id": d6_dir.name,
            "raw_predictions_path": str(d6_dir / "raw_predictions.json"),
            "raw_predictions_sha256": d6_before_hashes["raw_predictions.json"],
            "summary_sha256": d6_before_hashes["summary.json"],
        },
    )
    assert_no_nonfinite_numbers(proto)
    assert proto["methodological_status"]["role"] == "post_hoc_baseline_control"
    assert proto["methodological_status"]["d6_rerun"] is False
    assert proto["methodological_status"]["threshold_tuning"] is False

    d5_backend = FakePosthocD5Backend()
    posthoc_dir = run_posthoc_d5_suite(
        root=ds_root,
        d6_confirmatory_dir=d6_dir,
        expected_d6_raw_sha256=d6_before_hashes["raw_predictions.json"],
        out_root=out_root,
        access_log=access_log,
        confirm_one_shot=True,
        backend=d5_backend,
        checkpoints=d5_ckpts,
    )
    assert d5_backend.calls == 1
    assert posthoc_dir.name.startswith("street-posthoc-d5-control-")

    for fname in (
        "posthoc_protocol.json",
        "d5_raw_predictions.json",
        "d6_vs_d5_summary.json",
        "d6_vs_d5_report.md",
        "d6_vs_d5_per_video.csv",
        "d6_vs_d5_e2e_per_plate.csv",
    ):
        assert (posthoc_dir / fname).is_file(), f"Missing {fname}"

    # Locked D6 directory MUST remain 100% byte-identical
    d6_after_hashes = {p.name: _sha256(p) for p in d6_dir.iterdir() if p.is_file()}
    assert d6_after_hashes == d6_before_hashes

    # Access log MUST preserve the 2 confirmatory lines and append 2 transparent post-hoc lines
    all_log_lines = access_log.read_text(encoding="utf-8").splitlines()
    assert len(all_log_lines) == 4
    assert all_log_lines[:2] == initial_access_lines
    e_start = json.loads(all_log_lines[2])
    e_done = json.loads(all_log_lines[3])
    assert e_start["event"] == "posthoc_d5_control_started"
    assert e_done["event"] == "posthoc_d5_control_completed"
    for entry in (e_start, e_done):
        assert entry["d6_rerun"] is False
        assert entry["threshold_tuning"] is False
        assert "D5" in entry["authorization_reason"]

    summary = json.loads((posthoc_dir / "d6_vs_d5_summary.json").read_text(encoding="utf-8"))
    assert_no_nonfinite_numbers(summary)
    d6_orig_summary = json.loads((d6_dir / "summary.json").read_text(encoding="utf-8"))

    # Verify D6 single-model totals match locked confirmatory summary identically
    assert (
        summary["models"]["D6"]["standard1280"]["totals"]["fp"]
        == d6_orig_summary["tier_1_confirmatory"]["app_profiles"]["standard1280"]["totals"]["fp"]
    )
    assert (
        summary["models"]["D6"]["ultralytics_1280"]["totals"]["tp_all"]
        == d6_orig_summary["tier_1_confirmatory"]["ultralytics"]["ultralytics_1280"]["totals"]["tp_all"]
    )

    # Verify D6 vs D5 paired statistics on all 4 runs
    for run_key in ("ultralytics_1280", "ultralytics_640", "standard1280", "standard640"):
        comp = summary["paired_d6_minus_d5"]["detection_runs"][run_key]
        assert comp["d5_totals"]["fp"] > comp["d6_totals"]["fp"]
        assert comp["fp_reduction_pct"] > 0.0
        assert len(comp["fp_reduction_pct_ci95"]) == 2
        assert comp["cluster_bootstrap"]["diff_b_minus_a"]["delta_fp_per_image"] < 0.0
        assert "lookalike_zero_plate_mcnemar" in comp
        assert "holm_m4_across_4_runs" in comp
        assert "stratified_comparison" in comp
        assert "plate_height" in comp["stratified_comparison"]
        assert "time_of_day" in comp["stratified_comparison"]

    # Verify E2E (D6 + T4) - (D5 + T4) on standard1280 & standard640
    for prof in ("standard1280", "standard640"):
        e2e_c = summary["paired_d6_minus_d5"]["e2e_app_profiles"][prof]
        assert e2e_c["spurious_fp_to_ocr"]["delta_per_image"] < 0.0
        assert e2e_c["d5_error_decomposition"]["pure_ocr_recognition_failure"] == 0
        assert e2e_c["d6_error_decomposition"]["pure_ocr_recognition_failure"] == 0
        assert "latency_comparison_ms" in e2e_c
        assert "holm_m2_across_app_profiles" in e2e_c

    # Verify Two-Zone(0.45) - D6 on ultralytics_1280 and standard1280 (reusing saved D6 T4 crops)
    tz_std = summary["paired_two_zone_and_consensus_vs_d6"]["standard1280"]["TwoZone_045_minus_D6"]
    # Two-Zone dropped the spurious mid-zone FP on img_000 while keeping all 4 eligible TPs!
    assert tz_std["strategy_totals"]["fp"] < tz_std["d6_totals"]["fp"]
    assert tz_std["strategy_totals"]["e2e_exact"] == tz_std["d6_totals"]["e2e_exact"] == 4

    # Second live run MUST be blocked because posthoc_d5_control_completed is recorded
    with pytest.raises(RuntimeError, match="POSTHOC_D5_ALREADY_RUN"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_before_hashes["raw_predictions.json"],
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=True,
            backend=d5_backend,
            checkpoints=d5_ckpts,
        )
    assert d5_backend.calls == 1

    # Delete frames, checkpoints, AND D6 raw_predictions to prove --recompute-only is 100% self-contained
    for f in (ds_root / "frames").glob("*.jpg"):
        f.unlink()
    for info in all_ckpts.values():
        Path(info["path"]).unlink()
    (d6_dir / "raw_predictions.json").unlink()

    recomp_root = tmp_path / "recomp_out"
    rc = posthoc_main(
        [
            "--recompute-only",
            str(posthoc_dir),
            "--out-root",
            str(recomp_root),
            "--access-log",
            str(access_log),
        ]
    )
    assert rc == 0
    recomp_dirs = [p for p in recomp_root.iterdir() if p.is_dir()]
    assert len(recomp_dirs) == 1
    rdir = recomp_dirs[0]
    parity = json.loads((rdir / "recompute_parity.json").read_text(encoding="utf-8"))
    assert parity["max_abs_numeric_diff"] == 0.0
    assert parity["exact_match"] is True
    assert (rdir / "d6_vs_d5_summary.json").read_bytes() == (posthoc_dir / "d6_vs_d5_summary.json").read_bytes()
    assert (rdir / "d6_vs_d5_report.md").read_bytes() == (posthoc_dir / "d6_vs_d5_report.md").read_bytes()
    assert len(access_log.read_text(encoding="utf-8").splitlines()) == 4


def test_posthoc_started_blocks_retry_after_crash_and_real_backend_cleanup(tmp_path, monkeypatch):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_crash", n_traffic=1, n_lookalike=1)
    create_street_test_seal(ds_root, expected_complete_images=2, min_complete_videos=2, min_lookalike_zero_plate_images=1)
    all_ckpts = _make_dummy_all_checkpoints(tmp_path)
    out_root = tmp_path / "out_crash"
    access_log = out_root / "street_holdout_access.jsonl"

    d6_dir = run_confirmatory_suite(
        root=ds_root,
        out_root=out_root,
        access_log=access_log,
        confirm_final=True,
        backend=FakeD6ConfirmatoryBackend(),
        checkpoints={"D6": all_ckpts["D6"], "T4": all_ckpts["T4"]},
    )
    d6_raw_sha = _sha256(d6_dir / "raw_predictions.json")
    d5_ckpts = {"D5": all_ckpts["D5"], "T4": all_ckpts["T4"]}

    crash_backend = FakePosthocD5Backend(should_fail=True)
    with pytest.raises(RuntimeError, match="SIMULATED_D5_BACKEND_CRASH"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_raw_sha,
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=True,
            backend=crash_backend,
            checkpoints=d5_ckpts,
        )
    assert crash_backend.calls == 1

    ok_backend = FakePosthocD5Backend(should_fail=False)
    with pytest.raises(RuntimeError, match="POSTHOC_D5_ALREADY_RUN"):
        run_posthoc_d5_suite(
            root=ds_root,
            d6_confirmatory_dir=d6_dir,
            expected_d6_raw_sha256=d6_raw_sha,
            out_root=out_root,
            access_log=access_log,
            confirm_one_shot=True,
            backend=ok_backend,
            checkpoints=d5_ckpts,
        )
    assert ok_backend.calls == 0

    # Test RealPosthocD5CpuBackend only runs D5 on standard1280 & standard640 and cleans up on failure
    fake_app = tmp_path / "fake_app"
    (fake_app / ".venv-detection" / "Scripts").mkdir(parents=True)
    (fake_app / ".venv-ocr" / "Scripts").mkdir(parents=True)
    (fake_app / ".venv-detection" / "Scripts" / "python.exe").write_bytes(b"exe")
    (fake_app / ".venv-ocr" / "Scripts" / "python.exe").write_bytes(b"exe")

    created_tmp_dirs: list[Path] = []
    orig_mkdtemp = _tempfile.mkdtemp

    def spy_mkdtemp(*args, **kwargs):
        p = orig_mkdtemp(*args, **kwargs)
        created_tmp_dirs.append(Path(p))
        return p

    monkeypatch.setattr(_tempfile, "mkdtemp", spy_mkdtemp)

    class DummyBoxes:
        xyxy = np.array([[40.0, 100.0, 140.0, 148.0]])
        conf = np.array([0.85])

    class DummyRes:
        boxes = DummyBoxes()

    yolo_loaded_paths: list[str] = []

    class DummyYOLO:
        def __init__(self, model_path):
            yolo_loaded_paths.append(str(model_path))

        def predict(self, *args, **kwargs):
            return [DummyRes()]

    clients_created = []
    profiles_requested: list[str] = []

    class DummyWorkerClient:
        def __init__(self, script, name, py, args):
            self.name = name
            self.args = list(args)
            self.shutdown_called = False
            clients_created.append(self)

        def start(self, timeout=300):
            return {"event": "ready", "status": "ready"}

        def send_request(self, payload, timeout=300):
            if self.name == "detection":
                profiles_requested.append(payload["inference_profile"])
                return {
                    "status": "success",
                    "latency_ms": 55.0,
                    "detections": [
                        {
                            "box_xyxy": [40.0, 100.0, 140.0, 148.0],
                            "box_clipped_xyxy": [40.0, 100.0, 140.0, 148.0],
                            "crop_xyxy": [40, 100, 140, 148],
                            "confidence": 0.85,
                        }
                    ],
                }
            raise RuntimeError("SIMULATED_D5_OCR_CRASH")

        def shutdown(self):
            self.shutdown_called = True

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = DummyYOLO
    fake_core = types.ModuleType("core")
    fake_img_ops = types.ModuleType("core.image_ops")
    fake_img_ops.decode_image_file = lambda p: np.zeros((360, 640, 3), dtype=np.uint8)
    fake_img_ops.crop_image = lambda rgb, box: rgb[box[1] : box[3], box[0] : box[2]].copy()
    fake_pipe = types.ModuleType("pipeline")
    fake_client_mod = types.ModuleType("pipeline.client")
    fake_client_mod.WorkerClient = DummyWorkerClient

    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    monkeypatch.setitem(sys.modules, "core", fake_core)
    monkeypatch.setitem(sys.modules, "core.image_ops", fake_img_ops)
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipe)
    monkeypatch.setitem(sys.modules, "pipeline.client", fake_client_mod)

    rec = json.loads((ds_root / "records" / "img_000.json").read_text(encoding="utf-8"))
    backend = RealPosthocD5CpuBackend(app_root=fake_app)
    with pytest.raises(RuntimeError, match="SIMULATED_D5_OCR_CRASH"):
        backend([rec], d5_ckpts)

    assert yolo_loaded_paths == [d5_ckpts["D5"]["path"]]
    assert set(profiles_requested) == {"standard1280", "standard640"}
    assert len(clients_created) == 2
    assert d5_ckpts["D5"]["path"] in clients_created[0].args
    assert d5_ckpts["T4"]["path"] in clients_created[1].args
    assert all(c.shutdown_called for c in clients_created)
    assert len(created_tmp_dirs) == 1 and not created_tmp_dirs[0].exists()
