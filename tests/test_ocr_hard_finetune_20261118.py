# -*- coding: utf-8 -*-
"""Automated CPU tests for scripts/build_ocr_hard_finetune_notebook.py and
notebooks/colab_ocr_hard_finetune_20261118.ipynb.

Covers:
  (a) nbformat.validate on notebooks/colab_ocr_hard_finetune_20261118.ipynb
  (b) ast.parse clean 100% across all code cells + zero outputs / zero forbidden Windows paths
  (c) Safe default flags (RUN_SETUP=False, RUN_TRAIN=False, TEST_LOCKED=True, RUN_ARMS=('T1','T4'))
  (d) Extracting & loading real ocr_extra_train_clean_20261118.zip + ocr_eval_pack_20261118.zip
      matching SHA-256, subset filtering, graceful eval_pack skip, and passing runtime 0-leak gate
      against all 646 archive8 val_real records (without unlocking test!)
  (e) Deterministic AUG_CFG for T1..T4 + D:\\app validate_checkpoint compatibility

Run with pytest:
  python -B -m pytest tests/test_ocr_hard_finetune_20261118.py -v
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import warnings

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_ROOT = Path(r"D:\app")
ARCHIVE8_DIR = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
NOTEBOOK = ROOT / "notebooks" / "colab_ocr_hard_finetune_20261118.ipynb"
PACK_DIR = ROOT / "artifacts" / "ocr-finetune-pack-20261118"
EXTRA_ZIP = PACK_DIR / "ocr_extra_train_clean_20261118.zip"
EVAL_ZIP = PACK_DIR / "ocr_eval_pack_20261118.zip"

import cv2
import numpy as np
import torch
from PIL import Image

try:
    import nbformat
except ImportError:
    nbformat = None


def _ensure_app_path() -> None:
    assert APP_ROOT.is_dir(), f"Missing app directory: {APP_ROOT}"
    if str(APP_ROOT) not in sys.path:
        sys.path.append(str(APP_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_nb() -> dict:
    assert NOTEBOOK.is_file(), f"Notebook missing: {NOTEBOOK} (run scripts/build_ocr_hard_finetune_notebook.py)"
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _extract_cell_constants(cell_source: str) -> dict:
    constants = {}
    tree = ast.parse(cell_source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return constants


def _extract_notebook_function(nb: dict, fn_name: str) -> str:
    for src in _code_cells(nb):
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                seg = ast.get_source_segment(src, node)
                assert seg is not None
                return seg
    raise AssertionError(f"Function {fn_name!r} not found in {NOTEBOOK}")


def _load_stage_and_pack_helpers(nb: dict) -> dict:
    _ensure_app_path()
    from vendor import ocr_dbscan_repack_runtime as rt
    from notebooks.ocr_tilt3d import augment3d as aug

    scope = {
        "Path": Path,
        "csv": csv,
        "hashlib": hashlib,
        "json": json,
        "cv2": cv2,
        "np": np,
        "rt": rt,
        "jpeg_roundtrip": aug.jpeg_roundtrip,
    }
    # Find cell 11 (contains stage_zip_to_local_ssd & load_extra_train_records) and execute only its definitions/imports
    target_src = next(s for s in _code_cells(nb) if "def stage_zip_to_local_ssd" in s)
    marker = "# ---- Nạp extra_train"
    defs_only = target_src.split(marker)[0]
    exec(defs_only, scope)

    # Also load diagnostic scoring helpers from cell 17
    diag_src = next(s for s in _code_cells(nb) if "def score_diagnostic_predictions" in s)
    diag_defs = diag_src.split("DIAGNOSTIC_SUMMARY = None")[0]
    exec(diag_defs, scope)
    return scope


def test_notebook_nbformat_and_ast_valid():
    raw_text = NOTEBOOK.read_text(encoding="utf-8")
    if nbformat is not None:
        nb_node = nbformat.reads(raw_text, as_version=4)
        nbformat.validate(nb_node)

    nb = json.loads(raw_text)
    code_count = 0
    all_sources = []
    for idx, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        all_sources.append(src)
        if cell["cell_type"] == "code":
            code_count += 1
            ast.parse(src, filename=f"cell_{idx}")
            assert cell["outputs"] == [], f"Code cell {idx} must have empty outputs"
            assert cell["execution_count"] is None, f"Code cell {idx} must have execution_count=None"

    assert code_count >= 18
    joined = "\n".join(all_sources)
    for forbidden in (
        "D:\\",
        "C:\\",
        "RUN_UNLOCK_FINAL_TEST",
        "DRIVE_M2_CHECKPOINT",
        "RUN_AUDIT",
        "PENDING_DATASET_V3",
    ):
        assert forbidden not in joined, f"Forbidden token found in notebook: {forbidden!r}"

    # Verify PILOT and TRAIN cells use torch.amp wrappers (zero raw torch.cuda.amp calls outside fallback helpers)
    pilot_cell = next(s for s in _code_cells(nb) if "PILOT_STATS =" in s)
    train_cell = next(s for s in _code_cells(nb) if "def train_arm(" in s)
    assert "torch.cuda.amp" not in pilot_cell and "make_cuda_grad_scaler" in pilot_cell and "cuda_autocast" in pilot_cell
    assert "torch.cuda.amp" not in train_cell and "make_cuda_grad_scaler" in train_cell and "cuda_autocast" in train_cell


def test_safe_default_flags_and_contracts():
    nb = _read_nb()
    cells = _code_cells(nb)
    cfg = _extract_cell_constants(cells[0])

    assert cfg["RUN_SETUP"] is False
    assert cfg["RUN_TRAIN"] is False
    assert cfg["TEST_LOCKED"] is True
    assert cfg["RUN_ARMS"] == ("T1", "T4")
    assert cfg["EXTRA_SEEDS"] == ()
    assert cfg["EXTRA_SUBSET"] == "all"
    assert cfg["EXTRA_REPEAT"] == 1
    assert cfg["NUM_WORKERS"] == 0
    assert cfg["BATCH_SIZE"] == 32
    assert cfg["EPOCHS"] == 8
    assert cfg["LEARNING_RATE"] == 2e-5
    assert cfg["WEIGHT_DECAY"] == 0.01
    assert cfg["LOWRES_P"] == 0.35
    assert cfg["LOWRES_WIDTH"] == (16, 48)
    assert cfg["DBSCAN_EPS"] == 0.105
    assert cfg["DBSCAN_MIN_SAMPLES"] == 2
    assert cfg["MIN_ROW_SEPARATION"] == 0.20
    assert cfg["TARGET_STRIP_HEIGHT"] == 48
    assert cfg["DRIVE_DATASET_SOURCE"] == "/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip"
    assert cfg["ARCHIVE_SHA256"] == "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"
    assert cfg["F_CHECKPOINT"] == "/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/best.pt"
    assert cfg["F_SHA256"] == "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea"
    assert cfg["EXTRA_TRAIN_ARCHIVE"] == "/content/drive/MyDrive/TLCN/datasets/ocr_extra_train_clean_20261118.zip"
    assert cfg["EVAL_PACK_ARCHIVE"] == "/content/drive/MyDrive/TLCN/datasets/ocr_eval_pack_20261118.zip"
    assert len(cfg["EXTRA_TRAIN_SHA256"]) == 64
    assert len(cfg["EVAL_PACK_SHA256"]) == 64

    joined = "\n".join(cells)
    assert "unlock_test_split=False" in joined


def test_aug_cfg_t1_to_t4_deterministic_and_app_checkpoint_valid():
    _ensure_app_path()
    from dataclasses import asdict
    from core.checkpoint_loader import validate_checkpoint
    from vendor import ocr_dbscan_repack_runtime as rt

    nb = _read_nb()
    cells = _code_cells(nb)
    cfg_consts = _extract_cell_constants(cells[0])

    repack_cfg = rt.RepackConfig(
        dbscan_eps=cfg_consts["DBSCAN_EPS"],
        dbscan_min_samples=cfg_consts["DBSCAN_MIN_SAMPLES"],
        min_row_separation_norm=cfg_consts["MIN_ROW_SEPARATION"],
        target_strip_height=cfg_consts["TARGET_STRIP_HEIGHT"],
    )
    assert asdict(repack_cfg) == asdict(rt.RepackConfig())

    aug_cell = next(s for s in cells if "def aug_cfg_for(" in s)
    defs_part = aug_cell.split("_probe = cv2.imread")[0]
    scope = dict(cfg_consts)
    scope.update({"json": json, "rt": rt, "cfg": repack_cfg, "cv2": cv2, "np": np})
    exec(defs_part, scope)
    exec(_extract_notebook_function(nb, "parseq_transform"), {**scope, "torch": torch, "Image": Image, "Tuple": tuple, "List": list, "Dict": dict})

    aug_cfg_for = scope["aug_cfg_for"]
    augment_then_repack = scope["augment_then_repack"]
    repack_fn = scope["REPACK_FN"]

    assert aug_cfg_for("T1") == aug_cfg_for("T3")
    assert aug_cfg_for("T1").lowres_p == 0.0
    assert aug_cfg_for("T2") == aug_cfg_for("T4")
    assert aug_cfg_for("T4").lowres_p == 0.35
    assert aug_cfg_for("T4").lowres_width == (16, 48)

    train_imgs = sorted((ARCHIVE8_DIR / "images" / "train").glob("*.jpg"))[:3]
    assert len(train_imgs) == 3
    probe_bgr = cv2.imread(str(train_imgs[0]), cv2.IMREAD_COLOR)
    assert probe_bgr is not None

    for arm in ("T1", "T2", "T3", "T4"):
        c_arm = aug_cfg_for(arm)
        out1, info1 = augment_then_repack(probe_bgr, np.random.default_rng(20261118), c_arm, repack_fn)
        out2, info2 = augment_then_repack(probe_bgr, np.random.default_rng(20261118), c_arm, repack_fn)
        out3, info3 = augment_then_repack(probe_bgr, np.random.default_rng(20261119), c_arm, repack_fn)
        assert out1.tobytes() == out2.tobytes() and info1 == info2, f"Non-deterministic output on {arm}"
        assert out1.shape != out3.shape or out1.tobytes() != out3.tobytes() or info1 != info3

    # Verify T2/T4 actually downscale large plates when lowres_p is active across seeds
    lowres_hits = 0
    for s in range(40):
        _, inf = augment_then_repack(probe_bgr, np.random.default_rng(100 + s), aug_cfg_for("T4"), repack_fn)
        lowres_hits += int(inf["lowres"])
    if probe_bgr.shape[1] > 48:
        assert lowres_hits > 0

    # Verify checkpoint export state for all T0..T4 passes D:\app validate_checkpoint AND torch.load(weights_only=True)
    helpers = _load_stage_and_pack_helpers(nb)
    real_f = torch.load(APP_ROOT / "models" / "ocr" / "best.pt", map_location="cpu", weights_only=True)
    fake_names = list(real_f["state_dict"])

    class _DummyModel:
        def state_dict(self):
            return {k: torch.zeros(1, dtype=torch.float32) for k in fake_names}

    train_scope = {
        **scope,
        "torch": torch,
        "EXTRA_TRAIN_RECORDS": [{"label_status": "chua_kiem_thu_cong", "source": "auto_strict", "license": "CC BY 4.0", "human_confirmed": "false", "text": "29MĐ112345"}],
        "EXTRA_TRAIN_META": {
            "subset_filter": "all",
            "subset_counts": {"v3_deleak": 1},
            "archive_sha256": "a" * 64,
            "labels_tsv_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
        },
        "EXTRA_REPEAT": 1,
        "build_extra_train_checkpoint_meta": helpers["build_extra_train_checkpoint_meta"],
    }
    exec(_extract_notebook_function(nb, "make_export_state"), train_scope)
    exec(_extract_notebook_function(nb, "meets_gate"), {
        **train_scope,
        "BASE_METRICS": {"exact_matches": 523, "total_edit_distance": 333},
        "F_TILT_METRICS": {"total_edit_distance": 1921},
    })

    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("T0", "T1", "T2", "T3", "T4"):
            st = train_scope["make_export_state"](
                _DummyModel(),
                epoch=8,
                met_real={"exact_matches": 530, "total_edit_distance": 318, "cer": 0.0605},
                met_tilt={"exact_matches": 235, "total_edit_distance": 1640, "cer": 0.3121},
                arm=arm,
            )
            pt_file = Path(tmp) / f"{arm}.pt"
            torch.save(st, pt_file)
            reloaded = torch.load(pt_file, map_location="cpu", weights_only=True)
            meta, weights = validate_checkpoint(reloaded, "ocr")
            assert meta["epoch"] == 8 and len(weights) == len(fake_names)
            if arm in ("T3", "T4"):
                assert reloaded["augmentation"]["extra_train"]["n"] == 1
                assert reloaded["augmentation"]["extra_train"]["has_eth_count"] == 1
                assert reloaded["augmentation"]["extra_train"]["val_real_nfc_overlap"] == 0

    # Verify make_cuda_grad_scaler & cuda_autocast emit zero FutureWarning on modern PyTorch and support 2.2.1 fallback
    amp_scope = {"torch": torch}
    exec(_extract_notebook_function(nb, "make_cuda_grad_scaler"), amp_scope)
    exec(_extract_notebook_function(nb, "cuda_autocast"), amp_scope)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        scaler = amp_scope["make_cuda_grad_scaler"](enabled=False)
        sd = scaler.state_dict()
        scaler.load_state_dict(sd)
        with amp_scope["cuda_autocast"](enabled=False):
            _x = (torch.ones((2, 2), dtype=torch.float32) * 2.0).sum()
        assert float(_x.detach().item()) == 8.0


def test_best_pt_gate_strictly_isolated_from_eval_pack():
    nb = _read_nb()
    cells = _code_cells(nb)

    gate_scope = {
        "BASE_METRICS": {"exact_matches": 523, "total_edit_distance": 333},
        "F_TILT_METRICS": {"total_edit_distance": 1921},
    }
    exec(_extract_notebook_function(nb, "meets_gate"), gate_scope)
    meets_gate = gate_scope["meets_gate"]

    assert meets_gate({"exact_matches": 523, "total_edit_distance": 333}, {"total_edit_distance": 1920}) is True
    assert meets_gate({"exact_matches": 522, "total_edit_distance": 320}, {"total_edit_distance": 1600}) is False
    assert meets_gate({"exact_matches": 530, "total_edit_distance": 334}, {"total_edit_distance": 1600}) is False
    assert meets_gate({"exact_matches": 530, "total_edit_distance": 320}, {"total_edit_distance": 1921}) is False

    compare_cell = next(s for s in cells if 'DECISION = {"decision": "not_trained"' in s)
    assert "EVAL_PACK_DATA" not in compare_cell
    assert "DIAGNOSTIC_SUMMARY" not in compare_cell
    diag_cell = next(s for s in cells if "DIAGNOSTIC_SUMMARY = None" in s)
    assert "assert _best_pt_sha_after == _best_pt_sha_before" in diag_cell


def test_real_extra_train_and_eval_pack_archives_and_anti_leak_gate():
    _ensure_app_path()
    from vendor import ocr_dbscan_repack_runtime as rt

    assert EXTRA_ZIP.is_file(), f"Missing real archive: {EXTRA_ZIP}"
    assert EVAL_ZIP.is_file(), f"Missing real archive: {EVAL_ZIP}"

    nb = _read_nb()
    cfg = _extract_cell_constants(_code_cells(nb)[0])
    actual_extra_sha = _sha256_file(EXTRA_ZIP)
    actual_eval_sha = _sha256_file(EVAL_ZIP)
    assert cfg["EXTRA_TRAIN_SHA256"] == actual_extra_sha, (
        f"Notebook EXTRA_TRAIN_SHA256 ({cfg['EXTRA_TRAIN_SHA256']}) != disk ({actual_extra_sha})"
    )
    assert cfg["EVAL_PACK_SHA256"] == actual_eval_sha, (
        f"Notebook EVAL_PACK_SHA256 ({cfg['EVAL_PACK_SHA256']}) != disk ({actual_eval_sha})"
    )

    # Load 646 real archive8 validation records WITHOUT unlocking test split
    loaded_a8 = rt.verify_and_load_archive8_dataset(
        ARCHIVE8_DIR,
        allow_synthetic_train=False,
        unlock_test_split=False,
    )
    val_records = loaded_a8["splits"]["validation"]
    assert len(val_records) == 646

    helpers = _load_stage_and_pack_helpers(nb)
    repack_cfg = rt.RepackConfig()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        work_root = tmp_root / "work"

        # 1) Wrong SHA-256 must fail loudly
        try:
            helpers["stage_zip_to_local_ssd"](
                EXTRA_ZIP,
                work_root / "bad_extra",
                expected_sha256="0" * 64,
                local_work_root=work_root,
                required=True,
                label="extra_train",
            )
        except AssertionError:
            pass
        else:
            raise AssertionError("Mismatched SHA-256 must raise AssertionError")

        # 2) Stage & load real ocr_extra_train_clean_20261118.zip + run runtime 0-leak gate on all 646 val_real images
        recs_all, meta_all = helpers["stage_and_load_extra_train"](
            str(EXTRA_ZIP),
            actual_extra_sha,
            None,
            work_root / "extra_train",
            work_root,
            "all",
            val_records,
            strict_if_missing=True,
        )
        pack_manifest = json.loads((work_root / "extra_train" / "manifest.json").read_text(encoding="utf-8"))
        assert len(recs_all) == pack_manifest["n_kept"] > 0
        assert meta_all["archive_sha256"] == actual_extra_sha
        assert meta_all["val_real_leak_gate"] == {
            "val_real_count": 646,
            "extra_count": len(recs_all),
            "nfc_overlap": 0,
            "ascii_overlap": 0,
            "sha256_overlap": 0,
        }

        # Check EXTRA_SUBSET filtering ("v3_deleak" + "ai_collected_clean" == "all")
        recs_v3, _ = helpers["load_extra_train_records"](
            work_root / "extra_train", subset_filter="v3_deleak", val_records=val_records
        )
        recs_ai, _ = helpers["load_extra_train_records"](
            work_root / "extra_train", subset_filter="ai_collected_clean", val_records=val_records
        )
        assert len(recs_v3) > 0 and len(recs_ai) > 0
        assert len(recs_v3) + len(recs_ai) == len(recs_all)

        # 3) Negative anti-leak test: injecting a single val_real text must immediately trip the gate
        leaked = list(recs_all[:5]) + [
            {
                "image_id": "leaked_sample",
                "text": val_records[0]["text"],
                "image_path": recs_all[0]["image_path"],
                "image_sha256": "f" * 64,
            }
        ]
        try:
            helpers["verify_zero_leak_against_val_real"](leaked, val_records)
        except AssertionError as exc:
            assert "VI PHẠM CHỐNG RÒ RỈ" in str(exc)
        else:
            raise AssertionError("Leak gate failed to catch injected val_real plate string")

        # 4) Graceful skip when EVAL_PACK_ARCHIVE is absent
        skipped = helpers["stage_and_load_eval_pack"](
            str(work_root / "nonexistent_eval_pack.zip"),
            actual_eval_sha,
            None,
            work_root / "eval_missing",
            work_root,
            work_root / "cache_missing",
            lambda b: rt.repack_plate_cc_dbscan(b, cfg=repack_cfg),
            val_records=val_records,
        )
        assert skipped is None

        # 5) Stage & verify real ocr_eval_pack_20261118.zip
        staged_eval_dir, got_eval_sha = helpers["stage_zip_to_local_ssd"](
            str(EVAL_ZIP),
            work_root / "eval_pack",
            expected_sha256=actual_eval_sha,
            local_work_root=work_root,
            required=True,
            label="ocr_eval_pack_20261118.zip",
        )
        assert got_eval_sha == actual_eval_sha
        eval_data = helpers["load_eval_pack_datasets"](
            staged_eval_dir,
            cache_dir=None,
            repack_fn=None,
            val_records=val_records,
            archive_sha256=got_eval_sha,
            build_repack_cache=False,
        )
        eval_manifest = json.loads((staged_eval_dir / "manifest.json").read_text(encoding="utf-8"))
        assert eval_data["sets"]["synthetic_stress_600"]["count"] == 600
        assert eval_data["sets"]["confirmed55"]["count"] == 55
        assert sum(r["is_full_gt"] for r in eval_data["sets"]["confirmed55"]["records"]) == 32
        assert (
            eval_data["sets"]["v3_valid_deleak"]["count"]
            == eval_manifest["datasets"]["v3_valid_deleak"]["n_kept"]
        )

        # Verify repack + JPEG95 caching works cleanly on sample images from each eval_pack dataset
        for set_name in ("synthetic_stress_600", "confirmed55", "v3_valid_deleak"):
            sample_rec = eval_data["sets"][set_name]["records"][0]
            bgr = cv2.imread(sample_rec["image_path"], cv2.IMREAD_COLOR)
            assert bgr is not None
            repacked, res = rt.repack_plate_cc_dbscan(bgr, cfg=repack_cfg)
            final = helpers["jpeg_roundtrip"](repacked, 95)
            assert final.ndim == 3 and final.dtype == np.uint8
            assert res.status in ("repacked_two_row", "fallback_original")


if __name__ == "__main__":
    failed = 0
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            try:
                _fn()
                print("PASS", _name)
            except Exception as _exc:  # noqa: BLE001
                failed += 1
                print("FAIL", _name, "-", repr(_exc))
    sys.exit(1 if failed else 0)
