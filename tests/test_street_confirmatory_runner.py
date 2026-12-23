from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from scripts.seal_street_test import create_street_test_seal, verify_street_test_seal
from scripts.run_street_confirmatory_test import (
    RealAppCpuBackend,
    build_preregistration_payload,
    main as runner_main,
    run_confirmatory_suite,
)
from scripts.street_test.stats_core import assert_no_nonfinite_numbers


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dummy_checkpoints(tmp_path: Path) -> dict[str, dict[str, str]]:
    ckpt_dir = tmp_path / "dummy_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    d6_p = ckpt_dir / "d6_best.pt"
    t4_p = ckpt_dir / "t4_best.pt"
    d6_p.write_bytes(b"dummy-d6-weights-v1")
    t4_p.write_bytes(b"dummy-t4-weights-v1")
    return {
        "D6": {
            "code": "D6",
            "alias": "Det_M1",
            "role": "Final detector",
            "path": str(d6_p),
            "sha256": _sha256(d6_p),
        },
        "T4": {
            "code": "T4",
            "alias": "OCR_T4",
            "role": "Final OCR",
            "path": str(t4_p),
            "sha256": _sha256(t4_p),
        },
    }


def _make_synthetic_street_dataset(
    root: Path,
    n_traffic: int = 3,
    n_lookalike: int = 2,
    all_confirmed: bool = True,
    leak_passed: bool = True,
) -> Path:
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
        Image.new("RGB", (640, 360), (20 + idx * 15, 50, 80)).save(img_path, quality=95)
        img_sha = _sha256(img_path)

        videos_manifest.append(
            {
                "video": f"yt_{vid_id}_seg1_0-10.mp4",
                "video_sha256": "a" * 64,
                "group_id": group_id,
                "frames": [
                    {
                        "image_id": iid,
                        "file": f"frames/{iid}.jpg",
                        "frame_index": 1,
                        "time_s": 2.0,
                        "width": 640,
                        "height": 360,
                        "sharpness": 150.0,
                        "sha256": img_sha,
                    }
                ],
            }
        )

        is_traffic = idx < n_traffic
        status = "complete" if all_confirmed else "in_review"
        r_kind = "human" if all_confirmed else "ai"
        origin = "human_review" if all_confirmed else "AI_visual_review"
        hc = bool(all_confirmed)

        if is_traffic:
            objs = [
                {
                    "object_id": "r1",
                    "class_id": 0,
                    "class_name": "plate",
                    "bbox_xyxy": [40.0, 100.0, 140.0, 145.0],
                    "annotation_origin": origin,
                    "human_confirmed": hc,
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
                    "bbox_xyxy": [300.0, 120.0, 360.0, 136.0],
                    "annotation_origin": origin,
                    "human_confirmed": hc,
                    "readability": "unreadable",
                    "out_of_alphabet": False,
                    "ocr_eval_eligible": False,
                    "plate_text": "",
                    "layout": "unknown",
                },
            ]
            has_lookalike = False
            note = ""
        else:
            objs = []
            has_lookalike = True
            note = "Bảng hiệu cửa hàng số điện thoại và hộp đèn LED chữ nhật"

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
            "annotation_status": status,
            "labels_complete_for_classes": [0],
            "class_checks": {
                "0": {
                    "by": "sang" if all_confirmed else "ai_draft",
                    "kind": r_kind,
                    "at": "2026-12-16T02:00:00+00:00",
                    "source": origin,
                }
            },
            "objects": objs,
            "revision": 2 if all_confirmed else 1,
            "history": [
                {
                    "revision": 2 if all_confirmed else 1,
                    "at": "2026-12-16T02:00:00+00:00",
                    "reviewer": "sang" if all_confirmed else "ai_draft",
                    "reviewer_kind": r_kind,
                    "status": status,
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
                "passed": leak_passed,
                "video_id_overlaps": [] if leak_passed else ["dup12345678"],
                "sha256_overlaps_count": 0,
                "dhash_le20_external_count": 0,
                "dhash_le20_internal_pairs": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


class FakeInferenceBackend:
    def __init__(self, should_fail: bool = False):
        self.calls = 0
        self.should_fail = should_fail

    def __call__(self, records: list[dict], checkpoints: dict[str, dict]) -> dict:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("SIMULATED_BACKEND_CRASH")
        assert set(checkpoints.keys()) == {"D6", "T4"}

        ultra = {"ultralytics_1280": {}, "ultralytics_640": {}}
        app_det = {"standard640": {}, "standard960": {}, "standard1280": {}, "tiled640": {}}
        ocr_by_crop = {}
        gt_ocr_by_object = {}

        for rec in records:
            iid = rec["image_id"]
            objs = rec["objects"]
            for u_name, lat in (("ultralytics_1280", 190.0), ("ultralytics_640", 70.0)):
                dets = []
                if objs:
                    dets.append({"box_clipped_xyxy": list(objs[0]["bbox_xyxy"]), "confidence": 0.91})
                else:
                    dets.append({"box_clipped_xyxy": [10.0, 10.0, 80.0, 35.0], "confidence": 0.42})
                ultra[u_name][iid] = {"latency_ms": lat, "detections": dets}

            for prof, lat in (
                ("standard640", 75.0),
                ("standard960", 135.0),
                ("standard1280", 240.0),
                ("tiled640", 620.0),
            ):
                dets = []
                if objs:
                    if prof in ("standard1280", "tiled640", "standard960"):
                        ckey = f"{prof}:{iid}:d0"
                        dets.append(
                            {
                                "box_clipped_xyxy": list(objs[0]["bbox_xyxy"]),
                                "confidence": 0.93,
                                "crop_key": ckey,
                            }
                        )
                        pred_txt = objs[0]["plate_text"] if prof != "standard960" else "59A00000"
                        ocr_by_crop[ckey] = {
                            "transcript": pred_txt,
                            "score": 0.96,
                            "per_crop_ms": 22.0,
                            "repack_status": "repacked",
                        }
                else:
                    if prof == "tiled640":
                        ckey = f"{prof}:{iid}:fp0"
                        dets.append(
                            {
                                "box_clipped_xyxy": [15.0, 20.0, 95.0, 50.0],
                                "confidence": 0.35,
                                "crop_key": ckey,
                            }
                        )
                        ocr_by_crop[ckey] = {
                            "transcript": "09091234",
                            "score": 0.65,
                            "per_crop_ms": 22.0,
                            "repack_status": "fallback_original",
                        }
                app_det[prof][iid] = {"latency_ms": lat, "detections": dets}

            for obj in objs:
                if obj["ocr_eval_eligible"]:
                    gt_ocr_by_object[f"{iid}:{obj['object_id']}"] = {
                        "transcript": obj["plate_text"],
                        "score": 0.98,
                        "per_crop_ms": 20.0,
                        "repack_status": "repacked",
                    }

        return {
            "ultralytics_detections": ultra,
            "app_detections": app_det,
            "ocr_by_crop": ocr_by_crop,
            "gt_ocr_by_object": gt_ocr_by_object,
        }


def test_seal_requires_leak_and_label_audit_pass_and_detects_tampering(tmp_path):
    unconfirmed_root = _make_synthetic_street_dataset(tmp_path / "ds_unconf", all_confirmed=False)
    with pytest.raises(ValueError, match="LABEL_AUDIT_FAILED"):
        create_street_test_seal(unconfirmed_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)

    leaked_root = _make_synthetic_street_dataset(tmp_path / "ds_leak", all_confirmed=True, leak_passed=False)
    with pytest.raises(ValueError, match="LEAK_CHECK_NOT_PASSED"):
        create_street_test_seal(leaked_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)

    ok_root = _make_synthetic_street_dataset(tmp_path / "ds_ok", all_confirmed=True, leak_passed=True)
    seal = create_street_test_seal(ok_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)
    assert len(seal["seal_sha256"]) == 64
    assert (ok_root / "seal.json").is_file()

    with pytest.raises(FileExistsError):
        create_street_test_seal(ok_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)

    verified = verify_street_test_seal(ok_root)
    assert verified["seal_sha256"] == seal["seal_sha256"]

    # Tamper 1 byte in a frame -> verify_street_test_seal must reject
    img0 = ok_root / "frames" / "img_000.jpg"
    orig_bytes = img0.read_bytes()
    img0.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(ValueError, match="SEAL_DRIFT"):
        verify_street_test_seal(ok_root)
    img0.write_bytes(orig_bytes)
    assert verify_street_test_seal(ok_root)["seal_sha256"] == seal["seal_sha256"]

    # Defense-in-depth: even if seal.json & leak-check-report.json hashes were self-consistent,
    # verify_street_test_seal must reject passed != True in leak-check-report.json.
    from scripts.seal_street_test import _compute_canonical_seal_sha256

    leak_file = ok_root / "leak-check-report.json"
    orig_leak = leak_file.read_bytes()
    seal_file = ok_root / "seal.json"
    orig_seal = seal_file.read_bytes()
    leak_file.write_text(json.dumps({"passed": False}), encoding="utf-8")
    fake_leak_sha = _sha256(leak_file)
    forged_seal = json.loads(orig_seal.decode("utf-8"))
    forged_seal["leak_report_sha256"] = fake_leak_sha
    forged_seal["seal_sha256"] = _compute_canonical_seal_sha256(fake_leak_sha, forged_seal["entries"])
    seal_file.write_text(json.dumps(forged_seal, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SEAL_DRIFT"):
        verify_street_test_seal(ok_root)
    leak_file.write_bytes(orig_leak)
    seal_file.write_bytes(orig_seal)
    assert verify_street_test_seal(ok_root)["seal_sha256"] == seal["seal_sha256"]


def test_preregistration_payload_and_preview_touch_no_images_or_access_log(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_prereg")
    ckpts = _make_dummy_checkpoints(tmp_path)
    seal = create_street_test_seal(ds_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)

    payload = build_preregistration_payload(seal, ckpts)
    assert_no_nonfinite_numbers(payload)
    assert set(payload["frozen_models"]["checkpoints"].keys()) == {"D6", "T4"}
    mtc = payload["statistical_hierarchy"]["tier_2_confirmatory_paired_profile_comparisons"]["multiple_testing_control"]
    assert mtc["family_size_m"] == 3
    assert mtc["family_scope"] == "per_endpoint_family"
    ocr_contract = payload["inference_protocol"]["cropping_and_ocr_contract"]
    assert "batch_size = 16" in ocr_contract and "per_crop_ms" in ocr_contract
    pair_ids = [p["id"] for p in payload["statistical_hierarchy"]["tier_2_confirmatory_paired_profile_comparisons"]["pairs"]]
    assert pair_ids == [
        "standard1280_vs_standard640",
        "tiled640_vs_standard640",
        "tiled640_vs_standard1280",
    ]

    with pytest.raises(ValueError, match="ONLY_D6_AND_T4_ALLOWED"):
        build_preregistration_payload(seal, {**ckpts, "D5": ckpts["D6"]})

    # Delete source frames to prove --write-preregistration-preview reads ONLY seal.json (zero image access!)
    for f in (ds_root / "frames").glob("*.jpg"):
        f.unlink()
    access_log = tmp_path / "street_holdout_access.jsonl"
    preview_out = tmp_path / "preregistration-preview.json"
    rc = runner_main(
        [
            "--root",
            str(ds_root),
            "--write-preregistration-preview",
            "--preview-out",
            str(preview_out),
            "--access-log",
            str(access_log),
            "--d6-checkpoint",
            ckpts["D6"]["path"],
            "--d6-sha256",
            ckpts["D6"]["sha256"],
            "--t4-checkpoint",
            ckpts["T4"]["path"],
            "--t4-sha256",
            ckpts["T4"]["sha256"],
        ]
    )
    assert rc == 0
    assert preview_out.is_file()
    assert not access_log.exists()


def test_runner_safety_gates_missing_flag_bad_checkpoint_sha_and_forbidden_models(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_gate")
    create_street_test_seal(ds_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)
    ckpts = _make_dummy_checkpoints(tmp_path)
    out_root = tmp_path / "out"
    access_log = out_root / "street_holdout_access.jsonl"
    backend = FakeInferenceBackend()

    # 1. Missing confirm_final=True
    with pytest.raises(PermissionError, match="i-understand-street-test-is-final"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=False,
            backend=backend,
            checkpoints=ckpts,
        )
    assert backend.calls == 0 and not access_log.exists()

    # 2. Bad checkpoint SHA-256
    bad_ckpts = {
        "D6": {**ckpts["D6"], "sha256": "0" * 64},
        "T4": ckpts["T4"],
    }
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=True,
            backend=backend,
            checkpoints=bad_ckpts,
        )
    assert backend.calls == 0 and not access_log.exists()

    # 3. Forbidden historical model D5
    with pytest.raises(ValueError, match="ONLY_D6_AND_T4_ALLOWED"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=True,
            backend=backend,
            checkpoints={**ckpts, "D5": ckpts["D6"]},
        )
    assert backend.calls == 0 and not access_log.exists()


def test_one_shot_lock_refuses_second_run_and_recompute_only_needs_no_models(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_oneshot", n_traffic=4, n_lookalike=2)
    create_street_test_seal(ds_root, expected_complete_images=6, min_complete_videos=6, min_lookalike_zero_plate_images=2)
    ckpts = _make_dummy_checkpoints(tmp_path)
    out_root = tmp_path / "results"
    access_log = out_root / "street_holdout_access.jsonl"
    backend = FakeInferenceBackend()

    run_dir = run_confirmatory_suite(
        root=ds_root,
        out_root=out_root,
        access_log=access_log,
        confirm_final=True,
        backend=backend,
        checkpoints=ckpts,
    )
    assert backend.calls == 1
    for fname in (
        "preregistration.json",
        "raw_predictions.json",
        "det_per_image.csv",
        "det_per_video.csv",
        "e2e_per_plate.csv",
        "e2e_spurious_fp_ocr.csv",
        "gt_crop_ocr_diagnostic.csv",
        "summary.json",
        "stats_report.md",
    ):
        assert (run_dir / fname).is_file(), f"Missing {fname}"

    log_lines = [json.loads(line) for line in access_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [entry["event"] for entry in log_lines] == ["unlock_started", "completed"]

    summary_orig = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert_no_nonfinite_numbers(summary_orig)
    assert summary_orig["tier_1_confirmatory"]["app_profiles"]["standard1280"]["totals"]["e2e_exact"] == 4
    assert summary_orig["tier_1_confirmatory"]["app_profiles"]["tiled640"]["lookalike_zero_plate"]["fp"] == 2
    report_md = (run_dir / "stats_report.md").read_text(encoding="utf-8")
    assert "OCR TB/TV/p95 (ms)" in report_md
    assert "## 5. Tầng 3" in report_md
    for dim in ("time_of_day", "scene_type", "plate_height", "layout"):
        assert dim in report_md

    # Second run MUST abort with TEST_ALREADY_UNLOCKED before calling backend
    with pytest.raises(RuntimeError, match="TEST_ALREADY_UNLOCKED"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=True,
            backend=backend,
            checkpoints=ckpts,
        )
    assert backend.calls == 1

    # Delete source frames AND checkpoints to prove --recompute-only touches neither images nor models
    for f in (ds_root / "frames").glob("*.jpg"):
        f.unlink()
    Path(ckpts["D6"]["path"]).unlink()
    Path(ckpts["T4"]["path"]).unlink()

    recomp_dir = run_confirmatory_suite(
        root=ds_root,
        out_root=tmp_path / "recomp",
        access_log=access_log,
        confirm_final=False,
        recompute_dir=run_dir,
        backend=None,
        checkpoints=None,
    )
    assert (recomp_dir / "summary.json").read_bytes() == (run_dir / "summary.json").read_bytes()
    assert (recomp_dir / "stats_report.md").read_bytes() == (run_dir / "stats_report.md").read_bytes()
    parity = json.loads((recomp_dir / "recompute_parity.json").read_text(encoding="utf-8"))
    assert parity["max_abs_numeric_diff"] == 0.0 and parity["exact_match"] is True
    # Access log untouched by recompute-only
    log_lines_after = [line for line in access_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(log_lines_after) == 2


def test_unlock_started_blocks_retry_even_if_first_backend_crashes(tmp_path):
    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_crash")
    create_street_test_seal(ds_root, expected_complete_images=5, min_complete_videos=5, min_lookalike_zero_plate_images=2)
    ckpts = _make_dummy_checkpoints(tmp_path)
    out_root = tmp_path / "out_crash"
    access_log = out_root / "street_holdout_access.jsonl"

    crashing_backend = FakeInferenceBackend(should_fail=True)
    with pytest.raises(RuntimeError, match="SIMULATED_BACKEND_CRASH"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=True,
            backend=crashing_backend,
            checkpoints=ckpts,
        )
    assert crashing_backend.calls == 1

    ok_backend = FakeInferenceBackend(should_fail=False)
    with pytest.raises(RuntimeError, match="TEST_ALREADY_UNLOCKED"):
        run_confirmatory_suite(
            root=ds_root,
            out_root=out_root,
            access_log=access_log,
            confirm_final=True,
            backend=ok_backend,
            checkpoints=ckpts,
        )
    assert ok_backend.calls == 0


def test_real_backend_cleans_up_workers_and_temp_npy_dir_on_failure(tmp_path, monkeypatch):
    import sys
    import tempfile as _tempfile
    import types
    import numpy as np

    ds_root = _make_synthetic_street_dataset(tmp_path / "ds_cleanup", n_traffic=1, n_lookalike=0)
    ckpts = _make_dummy_checkpoints(tmp_path)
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
        xyxy = np.array([[40.0, 100.0, 140.0, 145.0]])
        conf = np.array([0.9])

    class DummyRes:
        boxes = DummyBoxes()

    class DummyYOLO:
        def __init__(self, model_path):
            self.model_path = model_path

        def predict(self, *args, **kwargs):
            return [DummyRes()]

    clients_created = []

    class DummyWorkerClient:
        def __init__(self, script, name, py, args):
            self.name = name
            self.shutdown_called = False
            clients_created.append(self)

        def start(self, timeout=300):
            return {"event": "ready", "status": "ready"}

        def send_request(self, payload, timeout=300):
            if self.name == "detection":
                return {
                    "status": "success",
                    "latency_ms": 50.0,
                    "detections": [
                        {
                            "box_xyxy": [40.0, 100.0, 140.0, 145.0],
                            "box_clipped_xyxy": [40.0, 100.0, 140.0, 145.0],
                            "crop_xyxy": [40, 100, 140, 145],
                            "confidence": 0.9,
                        }
                    ],
                }
            raise RuntimeError("SIMULATED_OCR_SUBPROCESS_CRASH")

        def shutdown(self):
            self.shutdown_called = True

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = DummyYOLO
    fake_core = types.ModuleType("core")
    fake_img_ops = types.ModuleType("core.image_ops")
    fake_img_ops.decode_image_file = lambda p: np.zeros((360, 640, 3), dtype=np.uint8)
    fake_img_ops.crop_image = lambda rgb, box: rgb[box[1] : box[3], box[0] : box[2]].copy()
    fake_img_ops.clip_and_validate_box = lambda b, w, h: tuple(float(v) for v in b)
    fake_img_ops.get_integer_crop_box = lambda b, w, h, margin_ratio=0.0: tuple(int(v) for v in b)
    fake_pipe = types.ModuleType("pipeline")
    fake_client_mod = types.ModuleType("pipeline.client")
    fake_client_mod.WorkerClient = DummyWorkerClient

    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    monkeypatch.setitem(sys.modules, "core", fake_core)
    monkeypatch.setitem(sys.modules, "core.image_ops", fake_img_ops)
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipe)
    monkeypatch.setitem(sys.modules, "pipeline.client", fake_client_mod)

    rec = json.loads((ds_root / "records" / "img_000.json").read_text(encoding="utf-8"))
    backend = RealAppCpuBackend(app_root=fake_app)
    with pytest.raises(RuntimeError, match="SIMULATED_OCR_SUBPROCESS_CRASH"):
        backend([rec], ckpts)

    assert len(clients_created) == 2
    assert all(c.shutdown_called for c in clients_created)
    assert len(created_tmp_dirs) == 1 and not created_tmp_dirs[0].exists()

