"""CPU tests for the OCR tilt3d augmentation and notebook (plan section 8). No training, no downloads.

Run: D:\\app\\.venv-ocr\\Scripts\\python.exe -m pytest tests/test_ocr_tilt3d_augment.py
(The OCR venv has no pytest/nbformat: there, `python tests/test_ocr_tilt3d_augment.py` runs the
same tests with a small runner; the nbformat test is skipped. Read-only use of D:\\app: no .pyc written.)
"""
import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True  # never write __pycache__ into D:\app when importing it
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
APP_ROOT = Path(r"D:\app")
TRAIN_DIR = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd\images\train")
NOTEBOOK = ROOT / "notebooks" / "colab_ocr_tilt3d_finetune.ipynb"

import cv2
import numpy as np

from notebooks.ocr_tilt3d import augment3d as aug

CFG = aug.Aug3DConfig()


def _app_on_path():
    assert APP_ROOT.is_dir(), "D:\\app not found"
    if str(APP_ROOT) not in sys.path:
        sys.path.append(str(APP_ROOT))  # append: repo packages (scripts, tests, notebooks) win


def _synthetic_plate(w=120, h=90, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 200, np.uint8)
    for i in range(6):
        x = 8 + i * (w - 16) // 6
        cv2.putText(img, str(int(rng.integers(0, 9))), (x, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img


def _corner_edges(corners):
    left = float(np.linalg.norm(corners[3] - corners[0]))
    right = float(np.linalg.norm(corners[2] - corners[1]))
    return left, right


def test_zero_angles_give_identity():
    h_total, size, info = aug.perspective_homography(120, 90, 0, 0, 0, 2.0, 0.0)
    assert size == (120, 90) and info["valid"]
    assert np.abs(h_total - np.eye(3)).max() < 1e-6
    img = _synthetic_plate()
    out = cv2.warpPerspective(img, h_total, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 0.5


def test_same_seed_identical_different_seed_differs():
    img = _synthetic_plate()
    a1, i1 = aug.warp_plate_3d(img, np.random.default_rng(7), CFG, force=True)
    a2, i2 = aug.warp_plate_3d(img, np.random.default_rng(7), CFG, force=True)
    b, ib = aug.warp_plate_3d(img, np.random.default_rng(8), CFG, force=True)
    assert a1.tobytes() == a2.tobytes() and a1.shape == a2.shape and i1 == i2
    assert ib != i1 and (a1.shape != b.shape or a1.tobytes() != b.tobytes())
    p1, pi1 = aug.photometric(img, np.random.default_rng(3), CFG)
    p2, pi2 = aug.photometric(img, np.random.default_rng(3), CFG)
    assert p1.tobytes() == p2.tobytes() and pi1 == pi2
    v1, vi1 = aug.degrade_val_tilt(img, aug.seed_for_image("abc", 20261110), CFG)
    v2, vi2 = aug.degrade_val_tilt(img, aug.seed_for_image("abc", 20261110), CFG)
    assert v1.tobytes() == v2.tobytes() and vi1 == vi2 and vi1["applied"] is True
    assert aug.seed_for_image("abc", 1) != aug.seed_for_image("abd", 1)


def test_random_poses_are_finite_and_positive():
    img = _synthetic_plate(120, 90)
    fallback = attempted = 0
    for seed in range(1000):
        out, info = aug.warp_plate_3d(img, np.random.default_rng(seed), CFG, force=True)
        attempted += info["attempted"]
        fallback += info["geo_fallback"]
        assert out.ndim == 3 and out.shape[0] > 0 and out.shape[1] > 0 and out.dtype == np.uint8
        assert info["out_w"] == out.shape[1] and info["out_h"] == out.shape[0]
        if info["applied"]:
            h_total, size, hi = aug.perspective_homography(
                120, 90, info["yaw"], info["pitch"], info["roll"], info["focal_scale"], info["margin"])
            assert np.isfinite(hi["corners"]).all() and np.isfinite(h_total).all()
            assert hi["zc_min"] > 0 and hi["zc_min"] > CFG.min_z_ratio * hi["f"]
            assert size[0] > 0 and size[1] > 0 and hi["bbox_w"] >= CFG.min_projected_width_ratio * 120
            assert hi["bbox_h"] >= CFG.min_projected_height_px
    print(f"geo_fallback: {fallback}/{attempted} = {fallback / attempted:.4%} (1000 lan, crop 120x90)")


def test_positive_yaw_makes_right_edge_nearer():
    for yaw, right_longer in ((40.0, True), (-40.0, False)):
        _, _, info = aug.perspective_homography(120, 90, yaw, 0.0, 0.0, 2.0, 0.0)
        left, right = _corner_edges(info["corners"])
        assert (right > left) is right_longer, (yaw, left, right)
    _, _, info = aug.perspective_homography(120, 90, 0.0, 30.0, 0.0, 2.0, 0.0)
    top = float(np.linalg.norm(info["corners"][1] - info["corners"][0]))
    bottom = float(np.linalg.norm(info["corners"][2] - info["corners"][3]))
    assert top > bottom


def test_tiny_image_does_not_crash():
    _app_on_path()
    from vendor import ocr_dbscan_repack_runtime as rt
    tiny = _synthetic_plate(24, 19)
    for seed in range(200):
        out, info = aug.warp_plate_3d(tiny, np.random.default_rng(seed), CFG, force=bool(seed % 2))
        assert out.shape[0] > 0 and out.shape[1] > 0
        photo, _ = aug.photometric(out, np.random.default_rng(seed), CFG)
        assert photo.shape == out.shape
    final, info = aug.augment_then_repack(tiny, np.random.default_rng(1), CFG,
                                          lambda b: rt.repack_plate_cc_dbscan(b, cfg=rt.RepackConfig()))
    assert final.ndim == 3 and info["repack_status"] in ("fallback_original", "repacked_two_row")


def _notebook_function(name):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} not found in notebook")


def test_full_chain_on_three_real_images():
    _app_on_path()
    import torch
    from PIL import Image
    from vendor import ocr_dbscan_repack_runtime as rt
    scope = {"np": np, "cv2": cv2, "torch": torch, "Image": Image, "IMG_HEIGHT": 64, "IMG_WIDTH": 192}
    exec(_notebook_function("parseq_transform"), scope)  # the exact function the notebook trains with
    files = sorted(p for p in TRAIN_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))[:3]
    assert len(files) == 3
    cfg = rt.RepackConfig()
    for index, path in enumerate(files):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert bgr is not None
        final, info = aug.augment_then_repack(bgr, np.random.default_rng(index), CFG,
                                              lambda b: rt.repack_plate_cc_dbscan(b, cfg=cfg))
        rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
        tensor = scope["parseq_transform"](Image.fromarray(rgb))
        assert tuple(tensor.shape) == (3, 64, 192) and tensor.dtype == torch.float32
        assert float(tensor.min()) >= -1.0 and float(tensor.max()) <= 1.0 and torch.isfinite(tensor).all()
        forced, _ = aug.warp_plate_3d(bgr, np.random.default_rng(index), CFG, force=True)
        assert forced.shape[0] > 0


def test_notebook_valid_and_clean():
    if not NOTEBOOK.is_file():
        raise AssertionError("Chay: python scripts/build_ocr_tilt3d_notebook.py")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = []
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        sources.append(source)
        if cell["cell_type"] == "code":
            ast.parse(source)
            assert cell["outputs"] == [] and cell["execution_count"] is None
    text = "\n".join(sources)
    assert "D:\\" not in text and "C:\\" not in text
    assert "RUN_UNLOCK_FINAL_TEST" not in text
    assert "RUN_TRAIN = False" in text and "RUN_SETUP = False" in text
    assert "unlock_test_split=False" in text and "def warp_plate_3d" in text
    try:
        import nbformat
    except ImportError:
        raise unittest.SkipTest("nbformat not installed in this interpreter (validated with system python)")
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))


def test_fake_checkpoint_passes_app_validation():
    _app_on_path()
    import torch
    from dataclasses import asdict
    from core.checkpoint_loader import validate_checkpoint
    from vendor import ocr_dbscan_repack_runtime as rt
    real = torch.load(APP_ROOT / "models" / "ocr" / "best.pt", map_location="cpu", weights_only=True)
    names = list(real["state_dict"])
    assert len(names) == 175
    state = {"schema": "parseq-repack-checkpoint/1",
             "state_dict": {k: torch.zeros(1) for k in names}, "epoch": 3,
             "repack_config": asdict(rt.RepackConfig()),
             "inference_config": {"decode_ar": True, "refine_iters": 1, "jpeg_cache_quality": 95, "img_size": [64, 192]},
             "val_metrics": {"exact_matches": 523}, "val_tilt_metrics": {"exact_matches": 1},
             "parent_sha256": "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea",
             "run_id": "OCR-TILT3D-20261110-001", "arm": "T1", "augmentation": CFG.as_dict(),
             "selection_rule": "val_real_not_worse_than_F_and_val_tilt_better"}
    metadata, weights = validate_checkpoint(state, "ocr")
    assert metadata["epoch"] == 3 and len(weights) == 175
    bad = dict(state, repack_config=dict(asdict(rt.RepackConfig()), max_tilt_deg=20.0))
    try:
        validate_checkpoint(bad, "ocr")
    except ValueError as exc:
        assert "OCR_REPACK_CONFIG_DRIFT" in str(exc)
    else:
        raise AssertionError("repack config drift must be rejected")


def test_lowres_only_downscales_and_is_off_by_default():
    from dataclasses import replace
    img = _synthetic_plate(120, 90)
    cfg = replace(CFG, lowres_p=1.0, lowres_width=(16, 48))
    for seed in range(300):
        out, info = aug.lowres_downscale(img, np.random.default_rng(seed), cfg)
        assert info["lowres"] is True
        assert 16 <= out.shape[1] <= 48 and out.shape[0] >= 8
        assert out.shape[1] < img.shape[1] and out.shape[0] <= img.shape[0]  # never upscales
        assert abs(out.shape[0] / out.shape[1] - 90 / 120) < 0.2             # aspect kept
    small = _synthetic_plate(30, 24)
    out, info = aug.lowres_downscale(small, np.random.default_rng(0), replace(cfg, lowres_width=(40, 48)))
    assert info["lowres"] is False and out is small                           # already smaller than target
    # default config: no rng consumed, so T0/T1 behaviour is unchanged
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    out, info = aug.lowres_downscale(img, r1, CFG)
    assert out is img and info["lowres"] is False and r1.random() == r2.random()
    a, _ = aug.lowres_downscale(img, np.random.default_rng(9), cfg)
    b, _ = aug.lowres_downscale(img, np.random.default_rng(9), cfg)
    assert a.tobytes() == b.tobytes()


def test_t2_chain_on_real_images():
    _app_on_path()
    import torch
    from dataclasses import replace
    from PIL import Image
    from vendor import ocr_dbscan_repack_runtime as rt
    scope = {"np": np, "cv2": cv2, "torch": torch, "Image": Image, "IMG_HEIGHT": 64, "IMG_WIDTH": 192}
    exec(_notebook_function("parseq_transform"), scope)
    cfg2 = replace(CFG, lowres_p=1.0)
    rcfg = rt.RepackConfig()
    files = sorted(p for p in TRAIN_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png"))[:5]
    for index, path in enumerate(files):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        final, info = aug.augment_then_repack(bgr, np.random.default_rng(index), cfg2,
                                              lambda b: rt.repack_plate_cc_dbscan(b, cfg=rcfg))
        tensor = scope["parseq_transform"](Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB)))
        assert tuple(tensor.shape) == (3, 64, 192) and torch.isfinite(tensor).all()
        assert "lowres" in info and "repack_status" in info


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except unittest.SkipTest as exc:
                print("SKIP", name, "-", exc)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "-", repr(exc))
    sys.exit(1 if failed else 0)
