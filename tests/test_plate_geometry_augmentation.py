"""Geometry ground truth, data safety and trainer wiring; no optimizer update."""
import hashlib
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'notebooks'))
import plate_geometry_augmentation as g
import colab_plate_aug_runtime as pr
from scripts import plate_input_pipeline as sealed_fixture


def test_known_scale_translation_and_90_degree_rotation():
    boxes = np.array([[10., 20., 30., 60.]])
    m = g.compose_matrix((100, 100), shape=(100, 100), scale=.5, dx=.1, dy=-.1)
    mapped, visibility, _, _ = g.transformed_targets(boxes, m, (100, 100))
    np.testing.assert_allclose(mapped, [[40., 25., 50., 45.]])
    np.testing.assert_allclose(visibility, [1.])
    rotation = g.compose_matrix((100, 100), shape=(100, 100), degrees=90.)
    mapped, _, corners, _ = g.transformed_targets(boxes, rotation, (100, 100))
    np.testing.assert_allclose(mapped, [[20., 70., 60., 90.]], atol=1e-10)
    np.testing.assert_allclose(g.map_points(corners, np.linalg.inv(rotation)), g.box_corners(boxes), atol=1e-10)
    # Enclosing AABB under non-right-angle rotation cannot be treated as invertible source GT.
    m = g.compose_matrix((100, 100), shape=(100, 100), degrees=5)
    mapped, _, corners, _ = g.transformed_targets(boxes, m, (100, 100))
    assert np.all(corners >= mapped[:, None, :2]-1e-9) and np.all(corners <= mapped[:, None, 2:]+1e-9)


def test_polygon_visibility_is_area_not_clipped_axis_box_heuristic():
    poly = np.array([[-10., 10.], [10., 10.], [10., 30.], [-10., 30.]])
    clipped = g.clip_polygon(poly, 100, 100)
    assert g.polygon_area(clipped)/g.polygon_area(poly) == .5
    rotated = np.array([[-10., 50.], [50., -10.], [110., 50.], [50., 110.]])
    clipped = g.clip_polygon(rotated, 100, 100)
    assert g.polygon_area(clipped) == 6800
    assert g.polygon_area(rotated) == 7200


def test_pixel_center_alignment_rgb_single_warp_and_target_overlap():
    rgb = np.zeros((100, 200, 3), np.uint8)
    rgb[30:60, 70:130, 0] = 255
    original = rgb.copy()
    m = g.compose_matrix(rgb.shape, shape=(100, 200), scale=.8, degrees=5., dx=.02)
    warped = g.warp_original(rgb, m, (100, 200))
    mapped, _, _, _ = g.transformed_targets([[70, 30, 130, 60]], m, (100, 200))
    ys, xs = np.where((warped[..., 0] > 200) & (warped[..., 1] == 0))
    assert len(xs) > 500 and xs.min()+.5 >= mapped[0, 0]-1 and xs.max()+.5 <= mapped[0, 2]+1
    assert ys.min()+.5 >= mapped[0, 1]-1 and ys.max()+.5 <= mapped[0, 3]+1
    np.testing.assert_array_equal(rgb, original)


def test_resampling_and_fallback_never_drop_edge_or_tiny_boxes():
    boxes = [[0., 0., 1., 1.], [0., 0., 100., 100.]]
    config = {**g.DEFAULT, 'probability': 1.}
    matrix, mapped, audit = g.choose_transform(boxes, (100, 100), seed=2, epoch=0, draw=0, image_id='edges', config=config, shape=(100, 100))
    assert matrix is None and mapped is None and audit['fallback']
    assert audit['attempts'] == 8 and len(audit['rejected']) == 8 and audit['dropped_bbox_count'] == 0


def test_determinism_epoch_variation_rng_isolation_and_probability():
    config = {**g.DEFAULT, 'probability': 1.}
    before = np.random.get_state()
    kwargs = dict(seed=42, epoch=3, draw=0, image_id='inside', config=config)
    a = g.choose_transform([[40., 40., 60., 60.]], (100, 100), **kwargs)
    b = g.choose_transform([[40., 40., 60., 60.]], (100, 100), **kwargs)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[2] == b[2]
    other = g.choose_transform([[40., 40., 60., 60.]], (100, 100), **{**kwargs, 'epoch': 4})
    assert not np.array_equal(a[0], other[0])
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    configs = g.DEFAULT.copy()
    requested = sum(g.choose_transform([[40., 40., 60., 60.]], (100, 100), seed=42, epoch=0, draw=0,
                                       image_id=str(i), config=configs)[2]['requested'] for i in range(1000))
    assert 430 <= requested <= 570  # A meaningful distribution check, not exactly 50% guaranteed.


@pytest.mark.parametrize('patch_value', [{'degrees': 90}, {'scale_min': 0}, {'probability': float('nan')}, {'max_attempts': 8.0}])
def test_bad_config_rejected(patch_value):
    with pytest.raises(ValueError):
        g.validate({**g.DEFAULT, **patch_value})


@pytest.fixture
def sample_context(tmp_path):
    rgb = np.zeros((120, 240, 3), np.uint8)
    rgb[40:80, 90:150] = [255, 0, 0]
    image = tmp_path/'benchmark_dataset/images/train/a.png'
    label = tmp_path/'benchmark_dataset/labels/train/a.txt'
    image.parent.mkdir(parents=True); label.parent.mkdir(parents=True)
    cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    label.write_text('0 0.5 0.5 0.25 0.3333333333333333\n')
    row = dict(partition='train', image_id='fixture', group_id='g', image=str(image.relative_to(tmp_path)).replace('\\', '/'),
               label=str(label.relative_to(tmp_path)).replace('\\', '/'), image_sha256=pr.sha256(image), label_sha256=pr.sha256(label),
               height='120', width='240')
    cfg = dict(seed=42, augmentation_profile='B', geometry_augmentation={**g.DEFAULT, 'probability': 1.})
    ctx = dict(root=tmp_path, rows={'train': [row]}, config=cfg)
    with patch.object(pr, 'attach_adapter', return_value=(sealed_fixture.load_sample, sealed_fixture.read_verified, sealed_fixture.inverse_boxes)), \
         patch.object(pr.base, 'attach_adapter', return_value=(sealed_fixture.load_sample, sealed_fixture.read_verified, sealed_fixture.inverse_boxes)):
        yield ctx, row


def test_real_hashed_sample_a_b_validation_parity_and_source_unchanged(sample_context):
    ctx, row = sample_context
    before = {k: pr.sha256(ctx['root']/row[k]) for k in ('image', 'label')}
    b = pr.sample_row(ctx, row)
    assert b['geometry_audit']['applied'] and b['affine']['scalar_letterbox_inverse_valid'] is False
    np.testing.assert_allclose(b['image'], b['rgb'].transpose(2, 0, 1).astype(np.float32)/255, atol=0, rtol=0)
    assert b['image'].dtype == np.float32 and b['image'].flags.c_contiguous
    assert len(b['target']['boxes_xyxy']) == 1
    reference = sealed_fixture.load_sample(ctx['root'], row, task='detection', augmentation='detector_s8', seed=42)
    a_ctx = {**ctx, 'config': {**ctx['config'], 'augmentation_profile': 'A'}}
    a = pr.sample_row(a_ctx, row)
    np.testing.assert_array_equal(a['image'], reference['image'])
    np.testing.assert_array_equal(a['target']['boxes_xywh_normalized'], reference['target']['boxes_xywh_normalized'])
    val_row = {**row, 'partition': 'validation'}
    # Route remains identity; fixture verified read does not infer a split from the folder name.
    with patch.object(pr.base, 'payload_path', return_value=ctx['root']/row['image']):
        val = pr.sample_row(ctx, val_row)
    val_ref = sealed_fixture.load_sample(ctx['root'], val_row, task='detection', augmentation='identity', seed=42)
    np.testing.assert_array_equal(val['image'], val_ref['image'])
    assert not val['geometry_audit']['requested']
    assert before == {k: pr.sha256(ctx['root']/row[k]) for k in ('image', 'label')}
    (ctx['root']/row['image']).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='HASH_DRIFT'):
        pr.sample_row(ctx, row)


def test_train_loader_collate_and_preprocess_do_not_normalize_again(sample_context):
    ctx, _ = sample_context
    loader = pr.make_loader(ctx, 'train', 1)
    loader.sampler.set_epoch(3)
    batch = next(iter(loader))
    assert len(batch['geometry_audit']) == 1 and batch['geometry_audit'][0]['epoch'] == 3
    Trainer = pr.make_trainer(ctx)
    trainer = object.__new__(Trainer)
    trainer.device = torch.device('cpu'); trainer.args = SimpleNamespace(amp=False, multi_scale=False)
    trainer.amp = False; trainer.reset_aug_stats()
    reference = batch['img'].clone()
    result = trainer.preprocess_batch(batch)
    assert torch.equal(reference, result['img'])
    assert trainer._aug_counts['seen_images'] == 1 and trainer._aug_counts['bbox_dropped'] == 0
    assert result['bboxes'].shape == (1, 4) and result['batch_idx'].tolist() == [0]


def test_test_gate_precedes_any_read():
    with patch.object(pr, 'attach_adapter', side_effect=AssertionError('read must not happen')):
        with pytest.raises(ValueError, match='test'):
            pr.sample_row({'root': Path('absent')}, {'partition': 'test'})
        with pytest.raises(ValueError, match='test'):
            pr.make_loader({}, 'test', 1)


def test_resume_fingerprint_includes_profile_and_full_helper_hashes(sample_context, tmp_path):
    ctx, _ = sample_context
    with patch.object(pr.base, 'fingerprint', return_value={'baseline': 'sealed'}):
        old = pr.fingerprint(ctx, tmp_path/'unused')
        pr.check_resume_fingerprint(old, deepcopy(old))
        changed = deepcopy(ctx); changed['config']['augmentation_profile'] = 'A'
        with pytest.raises(ValueError, match='resume'):
            pr.check_resume_fingerprint(old, pr.fingerprint(changed, tmp_path/'unused'))
        changed = deepcopy(ctx); changed['config']['geometry_augmentation']['degrees'] = 7.
        with pytest.raises(ValueError, match='resume'):
            pr.check_resume_fingerprint(old, pr.fingerprint(changed, tmp_path/'unused'))
        assert set(old['extension_sources']) == {'colab_plate_aug_runtime.py', 'plate_geometry_augmentation.py', 'colab_plate_runtime.py'}


def test_prepare_freezes_nested_geometry_config(tmp_path):
    cfg = dict(augmentation_profile='B', geometry_augmentation=g.DEFAULT.copy())
    def context(root, work, config, qa_root):
        return dict(work=tmp_path, config=config)
    with patch.object(pr.base, 'prepare_context', side_effect=context):
        ctx = pr.prepare_context('fixture-only', tmp_path, cfg)
    cfg['geometry_augmentation']['degrees'] = 7.
    assert ctx['config']['geometry_augmentation']['degrees'] == 5.
    assert ctx['config'] != cfg  # Train gate must observe changes after prepare.
