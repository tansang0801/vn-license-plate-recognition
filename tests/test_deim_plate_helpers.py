"""CPU tests for notebooks/deim_plate/deim_plate_helpers.py (no torch, no real data)."""
import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks' / 'deim_plate'))
import deim_plate_helpers as h  # noqa: E402

FIELDS = ['image_id', 'group_id', 'partition', 'image', 'label', 'image_sha256', 'label_sha256', 'source_image',
          'source_label', 'dataset', 'origin_image_id', 'origin_group_id', 'origin_root', 'origin_image',
          'origin_label', 'width', 'height', 'storage_root']


def make_dataset(root: Path):
    spec = [  # (id, partition, dataset, w, h, label lines)
        ('a', 'train', 'vnlp', 100, 50, ['0 0.5 0.5 0.2 0.2']),
        ('b', 'train', 'street_tile', 64, 64, ['0 0.5 0.5 0.25 0.25', '0 0.95 0.5 0.2 0.1']),
        ('c', 'train', 'street_tile_background', 64, 64, []),
        ('d', 'train', 'bdd_ai_background', 40, 30, []),
        ('e', 'validation', 'vnlp', 100, 50, ['0 0.25 0.5 0.1 0.2']),
        ('t', 'test', 'vnlp', 100, 50, ['0 0.5 0.5 0.1 0.1']),
        ('g', 'background_holdout', 'bdd_ai_background', 40, 30, []),
    ]
    rows = []
    for iid, part, ds, w, hgt, lines in spec:
        folder = 'validation' if part == 'validation' else part
        img = f'benchmark_dataset/images/{folder}/{iid}.jpg'
        lab = f'benchmark_dataset/labels/{folder}/{iid}.txt'
        if part == 'background_holdout':
            (root / 'background_holdout/images').mkdir(parents=True, exist_ok=True)
            (root / 'background_holdout/labels').mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (w, hgt)).save(root / f'background_holdout/images/{iid}.jpg')
            (root / f'background_holdout/labels/{iid}.txt').write_text('')
        elif part != 'test':  # test payload never shipped
            (root / img).parent.mkdir(parents=True, exist_ok=True)
            (root / lab).parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (w, hgt)).save(root / img)
            (root / lab).write_text('\n'.join(lines))
        rows.append(dict({k: '' for k in FIELDS}, image_id=iid, partition=part, dataset=ds, image=img, label=lab,
                         width=str(w), height=str(hgt)))
    with (root / 'master_split.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_coco_sets_counts_repeat_and_boxes(tmp_path):
    make_dataset(tmp_path)
    paths, s = h.write_coco_sets(tmp_path, tmp_path / 'coco', expected=None)
    assert s['train_unique'] == 4 and s['train_listed'] == 4 + 2 * 2  # two street rows x3
    assert s['validation'] == 1 and s['background_holdout'] == 1 and s['test_rows_read'] == 0
    assert s['bbox_train_validation'] == 1 + 2 + 1
    train = json.loads(paths['train'].read_text(encoding='utf-8'))
    assert len(train['annotations']) == 1 + 3 * 2  # street boxes repeated with their image
    assert len({im['id'] for im in train['images']}) == len(train['images'])
    assert train['categories'] == [h.CATEGORY]
    first = next(a for a in train['annotations'] if a['image_id'] == 1)
    assert first['bbox'] == pytest.approx([40.0, 20.0, 20.0, 10.0])
    # box crossing right edge is clipped: cx .95 w .2 on 64px -> x0 54.4, x1 64
    clipped = [a['bbox'] for a in train['annotations'] if a['bbox'][0] > 50][0]
    assert clipped == pytest.approx([54.4, 28.8, 9.6, 6.4])
    bg = json.loads(paths['background_holdout'].read_text(encoding='utf-8'))
    assert bg['images'][0]['file_name'] == 'background_holdout/images/g.jpg' and not bg['annotations']
    assert s['negatives']['train'] == 1 + 3  # bdd once + street background x3


def test_expected_counts_enforced(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(RuntimeError, match='COUNT_MISMATCH'):
        h.write_coco_sets(tmp_path, tmp_path / 'coco')


def test_test_partition_refused(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(RuntimeError, match='Test'):
        h.usable_rows(h.read_master(tmp_path), 'test')


def test_audit_image_sizes(tmp_path):
    make_dataset(tmp_path)
    paths, _ = h.write_coco_sets(tmp_path, tmp_path / 'coco', expected=None)
    assert h.audit_image_sizes(tmp_path, paths.values()) == dict(checked=6, mismatches=[])


def _checksummed(tmp_path, monkeypatch):
    root = tmp_path / 'input' / 'ds' / 'vnlp_street'
    root.mkdir(parents=True)
    make_dataset(root)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    listed = {p.relative_to(root).as_posix(): h.sha256(p) for p in files}
    (root / 'checksums.json').write_text(json.dumps(listed), encoding='utf-8')
    monkeypatch.setattr(h, 'CHECKSUMS_SHA', h.sha256(root / 'checksums.json'))
    monkeypatch.setattr(h, 'MASTER_SHA', h.sha256(root / 'master_split.csv'))
    monkeypatch.setattr(h, 'CHECKSUMS_FILES', len(listed))
    return root, listed


def test_kaggle_find_and_verify(tmp_path, monkeypatch):
    root, listed = _checksummed(tmp_path, monkeypatch)
    assert h.find_dataset_root(tmp_path / 'input') == root
    assert h.verify_extracted(root, full=True, workers=2)['files'] == len(listed)
    victim = root / next(k for k in listed if k.endswith('.txt') and 'labels/train' in k)
    victim.write_text('0 0.1 0.1 0.1 0.1')
    with pytest.raises(RuntimeError, match='Sai SHA'):
        h.verify_extracted(root, full=True, workers=2)
    assert h.verify_extracted(root, full=False)['full_hash'] is False  # sizes-only mode only checks presence
    victim.unlink()
    with pytest.raises(RuntimeError, match='Thiếu'):
        h.verify_extracted(root, full=False)


def test_kaggle_wrong_checksums_and_duplicates(tmp_path, monkeypatch):
    root, _ = _checksummed(tmp_path, monkeypatch)
    monkeypatch.setattr(h, 'CHECKSUMS_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='CHECKSUMS_JSON_HASH'):
        h.verify_extracted(root)
    copy = tmp_path / 'input' / 'other'
    copy.mkdir()
    for name in ('master_split.csv', 'checksums.json'):
        (copy / name).write_bytes((root / name).read_bytes())
    with pytest.raises(RuntimeError, match='đúng 1 thư mục'):
        h.find_dataset_root(tmp_path / 'input')


def test_find_by_sha(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'a' / 'x.pt').write_bytes(b'one')
    (tmp_path / 'y.pt').write_bytes(b'two')
    assert h.find_by_sha(tmp_path, h.sha256(tmp_path / 'y.pt')) == tmp_path / 'y.pt'
    assert h.find_by_sha(tmp_path, '0' * 64) is None


def test_bad_label_rejected():
    with pytest.raises(RuntimeError):
        h.yolo_line_to_xywh('1 0.5 0.5 0.1 0.1', 10, 10)
    with pytest.raises(RuntimeError):
        h.yolo_line_to_xywh('0 0.5 0.5', 10, 10)


def test_schedule_and_config():
    s = h.schedule(48, 24, 42)
    assert s == dict(epochs=48, policy=[2, 24, 42], mixup=[2, 24], stop_epoch=42, flat_epoch=24, no_aug_epoch=6)
    with pytest.raises(RuntimeError):
        h.schedule(10, 12, 8)
    cfg = json.loads(h.deim_config_text('/d', dict(train='/a/t.json', validation='/a/v.json'), '/o', s, 32, 2,
                                        2e-4, 1e-4, 0.5))
    assert cfg['__include__'] == ['../deim_dfine/deim_hgnetv2_n_coco.yml']
    assert cfg['num_classes'] == 1 and cfg['remap_mscoco_category'] is False
    assert cfg['train_dataloader']['collate_fn']['stop_epoch'] == 42
    assert cfg['train_dataloader']['dataset']['transforms']['policy']['epoch'] == [2, 24, 42]
    assert cfg['val_dataloader']['dataset']['ann_file'] == '/a/v.json'


def test_metrics_perfect_and_fp():
    gt = {'x': [[0, 0, 10, 10]], 'y': [[0, 0, 10, 10], [20, 20, 30, 30]], 'z': []}
    perfect = {'x': [(0.9, [0, 0, 10, 10])], 'y': [(0.9, [0, 0, 10, 10]), (0.8, [20, 20, 30, 30])]}
    m = h.detection_metrics(perfect, gt)
    assert m['AP50'] == pytest.approx(1.0) and m['AP50_95'] == pytest.approx(1.0)
    noisy = dict(perfect, z=[(0.95, [0, 0, 5, 5])])  # highest-score FP first
    m2 = h.detection_metrics(noisy, gt)
    assert m2['AP50'] < 1.0
    at = m2['at_conf'][0]
    assert (at['tp'], at['fp'], at['fn']) == (3, 1, 0)
    missed = {'x': [(0.9, [0, 0, 10, 10])]}
    r = h.pr_at(missed, gt, 0.25)
    assert r['recall'] == pytest.approx(1 / 3) and r['precision'] == 1.0


def test_duplicate_detection_counts_as_fp():
    gt = {'x': [[0, 0, 10, 10]]}
    r = h.pr_at({'x': [(0.9, [0, 0, 10, 10]), (0.8, [0, 0, 10, 10])]}, gt, 0.25)
    assert (r['tp'], r['fp']) == (1, 1)


def test_background_and_mcnemar_and_hits():
    bg = h.background_metrics({'a': [(0.3, [0, 0, 1, 1]), (0.6, [0, 0, 1, 1])]}, ['a', 'b'])
    assert bg['thresholds']['0.25'] == dict(fp_total=2, fp_per_image=1.0, images_with_fp=1)
    assert bg['thresholds']['0.5']['fp_total'] == 1
    assert h.mcnemar_exact(0, 0) == 1.0
    assert h.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    gt = {'x': [[0, 0, 10, 10]], 'y': [[0, 0, 10, 10]], 'z': []}
    hits = h.per_image_hit({'x': [(0.9, [0, 0, 10, 10])], 'y': [(0.1, [0, 0, 10, 10])]}, gt, 0.25)
    assert hits == {'x': True, 'y': False}


def test_patch_deim_transforms_aliases_once(tmp_path):
    f = tmp_path / 'engine/data/transforms/_transforms.py'
    f.parent.mkdir(parents=True)
    f.write_text("""class PadToSize(object):
    def _get_params(self, x): return 'p'
    def _transform(self, i, p): return 'pad'
class ConvertBoxes(object):
    def _transform(self, i, p): return 'box'
class ConvertPILImage(object):
    def _transform(self, i, p): return 'pil'
""", encoding='utf-8')
    first = h.patch_deim_transforms(tmp_path)
    assert h.patch_deim_transforms(tmp_path) == first
    assert f.read_text(encoding='utf-8').count(h.TV_PATCH_MARK) == 1
    ns = {}
    exec(f.read_text(encoding='utf-8'), ns)
    assert ns['ConvertPILImage']().transform(None, {}) == 'pil'
    assert ns['ConvertBoxes']().transform(None, {}) == 'box'
    assert ns['PadToSize']().make_params([]) == 'p'


def test_patch_deim_transforms_rejects_unknown_source(tmp_path):
    f = tmp_path / 'engine/data/transforms/_transforms.py'
    f.parent.mkdir(parents=True)
    f.write_text('x = 1', encoding='utf-8')
    with pytest.raises(RuntimeError):
        h.patch_deim_transforms(tmp_path)


def test_config_warmup_override():
    s = h.schedule(48, 24, 42)
    args = ('/d', dict(train='/a/t.json', validation='/a/v.json'), '/o', s, 64, 2, 4e-4, 2e-4, 0.5)
    assert 'warmup_iter' not in json.loads(h.deim_config_text(*args))
    assert json.loads(h.deim_config_text(*args, warmup_iter=1000))['warmup_iter'] == 1000
