"""CPU fixtures for the street-tile fine-tune: no model download, trainer.train or optimizer.step."""
import sys, json, hashlib, tempfile, unittest, zipfile, ast
from collections import Counter
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'notebooks/street_finetune'))
import colab_street_finetune as pr

ART = PROJECT / 'artifacts/street-finetune-20261107-v001'
ROOT = Path('D:/TLCN/derived/vnlp-bdd-street/20261107-v001')
M0 = Path('D:/app/models/detection/best.pt')
NOTEBOOK = PROJECT / 'notebooks/train_yolo11n_street_finetune.ipynb'


class StreetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=ART, prefix='cpu-')
        cls.cfg = dict(cohort='merged', model='yolo11n.pt', imgsz=640, epochs=20, batch=8, nbs=8, patience=5, seed=20261007,
                       workers=0, device='cpu', run_id='cpu-fixture-no-training', run_root=str(Path(cls.tmp.name) / 'runs'),
                       lr0=.001, lrf=.1, warmup_epochs=1., supplement_repeat=1, street_repeat=3, augmentation_profile='B',
                       geometry_augmentation=pr.geometry.DEFAULT.copy())
        cls.ctx = pr.prepare_context(ROOT, Path(cls.tmp.name) / 'work', cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_and_repeat_listing(self):
        c = self.ctx
        self.assertEqual((len(c['train_unique']), len(c['rows']['validation']), len(c['background_holdout_rows'])), (32038, 3723, 109))
        self.assertEqual((len(c['street_positive_rows']), len(c['street_background_rows'])), (817, 636))
        self.assertEqual(len(c['rows']['train']), 32038 + 2 * 1453)  # 34944 listed per epoch
        listed = Counter(r['image_id'] for r in c['rows']['train'])
        street = {r['image_id'] for r in c['street_positive_rows'] + c['street_background_rows']}
        self.assertTrue(all(listed[i] == 3 for i in street))
        self.assertTrue(all(v == 1 for i, v in listed.items() if i not in street))
        for iid in list(street)[:20]:
            self.assertEqual(sorted(r['_repeat'] for r in c['rows']['train'] if r['image_id'] == iid), [0, 1, 2])
        # train.txt carries the repeats (file repetition)
        lines = (c['work'] / 'train.txt').read_text().splitlines()
        self.assertEqual(len(lines), 34944)
        sampling = json.loads((c['work'] / 'sampling.json').read_text())
        self.assertEqual((sampling['street_repeat'], sampling['listed_train_per_epoch']), (3, 34944))

    def test_no_test_payload_and_zip_contract(self):
        c = self.ctx['contract']
        self.assertEqual((c['test_payload_reads'], c['test_images_or_labels_in_zip']), (0, 0))
        checks = json.loads((ROOT / 'checksums.json').read_text())
        self.assertFalse(any('/test/' in k or k.startswith('test/') or 'background_holdout' in k and '/train/' in k for k in checks))
        self.assertEqual(pr.sha256(ROOT / 'checksums.json'), pr.binding.CHECKSUMS_SHA)
        self.assertEqual(pr.sha256(ROOT / 'dataset-contract.json'), pr.binding.CONTRACT_SHA)
        archive = ART / 'vnlp_street_20261107_v001_colab.zip'
        self.assertEqual((ART / (archive.name + '.sha256')).read_text().split()[0], pr.binding.ZIP_SHA)
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(set(names), set(checks) | {'checksums.json'})
            self.assertFalse(any('/test/' in n for n in names))
            self.assertEqual(hashlib.sha256(z.read('checksums.json')).hexdigest(), pr.binding.CHECKSUMS_SHA)
            self.assertEqual(hashlib.sha256(z.read('dataset-contract.json')).hexdigest(), pr.binding.CONTRACT_SHA)

    def test_street_eval_not_in_train(self):
        eval_root = Path('D:/TLCN/street-eval-20261106-v001')
        eval_hashes = {pr.sha256(p) for p in (eval_root / 'frames').rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        self.assertGreater(len(eval_hashes), 100)
        train_hashes = {r['image_sha256'] for r in self.ctx['all_rows'] if r['partition'] == 'train'}
        self.assertFalse(eval_hashes & train_hashes)
        groups = {v['group_id'] for v in json.loads((eval_root / 'frames-manifest.json').read_text(encoding='utf-8'))['videos']}
        self.assertFalse(groups & {r['group_id'] for r in self.ctx['all_rows']})

    def test_validation_and_holdout_unchanged_and_disjoint(self):
        import csv
        parent = Path('D:/TLCN/derived/vnlp-bdd-background/20261023-v001/master_split.csv')
        with parent.open(encoding='utf-8-sig') as s:
            old = list(csv.DictReader(s))
        self.assertEqual([r for r in old if r['partition'] == 'validation'], self.ctx['rows']['validation'])
        self.assertEqual([r for r in old if r['partition'] == 'background_holdout'], self.ctx['background_holdout_rows'])
        self.assertEqual(pr.sha256(parent), self.ctx['contract']['parent_master_sha256'])
        self.assertFalse({r['group_id'] for r in self.ctx['train_unique']} & {r['group_id'] for r in self.ctx['background_holdout_rows']})
        self.assertFalse({r['group_id'] for r in self.ctx['train_unique']} & {r['group_id'] for r in self.ctx['rows']['validation']})

    def test_every_street_label_passes_runtime_check(self):
        total = 0
        for r in self.ctx['street_positive_rows']:
            total += len(pr.base.label_boxes(self.ctx, r))
        self.assertEqual(total, 1095)
        for r in self.ctx['street_background_rows']:
            self.assertEqual(pr.base.label_boxes(self.ctx, r).shape, (0, 4))

    def test_street_positive_sample_keeps_boxes(self):
        r = self.ctx['street_positive_rows'][0]
        a = pr.sample_row(self.ctx, r, epoch=1)
        self.assertEqual(len(a['target']['boxes_xyxy']), len(pr.base.label_boxes(self.ctx, r)))
        self.assertEqual(a['image'].shape, (3, 640, 640))
        self.assertTrue(np.isfinite(a['image']).all())

    def test_repeat_copies_get_different_draws(self):
        cfg = deepcopy(self.cfg)
        cfg['geometry_augmentation']['probability'] = 1.
        ctx = dict(self.ctx, config=cfg)
        for r in (self.ctx['street_positive_rows'][3], self.ctx['street_background_rows'][3]):
            copies = [pr.sample_row(ctx, dict(r, _repeat=k), epoch=2, draw=k) for k in range(3)]
            matrices = [json.dumps(c['affine']['source_to_canvas']) for c in copies]
            self.assertEqual(len(set(matrices)), 3)
        # dataset applies _repeat as draw
        ds = pr.aug.AugDataset(dict(self.ctx, config=cfg, rows=dict(self.ctx['rows'], train=[dict(self.ctx['street_positive_rows'][3], _repeat=k) for k in range(3)])), 'train')
        items = [ds[i] for i in range(3)]
        self.assertEqual([it['geometry_audit']['draw'] for it in items], [0, 1, 2])
        self.assertFalse(torch.equal(items[0]['img'], items[1]['img']))

    def test_loader_mixed_old_street_and_backgrounds(self):
        rows = self.ctx['train_unique'][:1] + self.ctx['street_positive_rows'][:2] + self.ctx['street_background_rows'][:2] + self.ctx['background_train_rows'][:1]
        small = dict(self.ctx, rows=dict(self.ctx['rows'], train=rows))
        b = next(iter(pr.make_loader(small, 'train', len(rows), 0)))
        expected = sum(len(pr.base.label_boxes(self.ctx, r)) for r in rows)
        self.assertEqual(len(b['bboxes']), expected)
        self.assertEqual(b['img'].shape, (len(rows), 3, 640, 640))
        self.assertEqual(len(torch.unique(b['batch_idx'])), 3)

    def test_all_street_background_loader_empty(self):
        rows = self.ctx['street_background_rows'][:2]
        small = dict(self.ctx, rows=dict(self.ctx['rows'], train=rows))
        b = next(iter(pr.make_loader(small, 'train', 2, 0)))
        self.assertEqual((b['bboxes'].shape, b['cls'].shape), ((0, 4), (0, 1)))

    def test_test_guard_and_allowlist(self):
        with self.assertRaises(ValueError):
            pr.sample_row(self.ctx, {'partition': 'test', 'dataset': 'street_tile_background'})
        with self.assertRaises(ValueError):
            pr.make_loader(self.ctx, 'test', 1, 0)
        r = dict(self.ctx['street_background_rows'][0], image_id='unknown')
        with self.assertRaisesRegex(ValueError, 'ALLOWLIST'):
            pr.sample_row(self.ctx, r)

    def test_street_repeat_locked_by_contract(self):
        bad = deepcopy(self.cfg)
        bad['street_repeat'] = 2
        with self.assertRaisesRegex(ValueError, 'STREET_REPEAT_CONTRACT'):
            pr.prepare_context(ROOT, Path(self.tmp.name) / 'work-bad', bad)

    def test_initial_weights_binding(self):
        self.assertEqual(pr.INITIAL_SHA, pr.sha256(M0))
        self.assertEqual(self.ctx['contract']['initial_sha256'], pr.INITIAL_SHA)

    def test_fingerprint_records_street_sampling(self):
        fp = pr.fingerprint(self.ctx, M0)
        self.assertEqual((fp['street_repeat'], fp['street_positive_tiles'], fp['street_background_tiles'], fp['unique_train']), (3, 817, 636, 32038))
        self.assertEqual(fp['selected_counts']['train'], 34944)

    def test_notebook_flags_default_false_and_no_test_cell(self):
        nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        for flag in ('RUN_TRAINING', 'RUN_TEST', 'RUN_EVALUATION', 'RUN_RESUME_PROBE'):
            self.assertRegex(src, rf'(?m)^{flag}=False')
        self.assertNotRegex(src, r'(?m)^RUN_TRAINING=True|^RUN_TEST=True')
        self.assertTrue(all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type'] == 'code'))
        self.assertEqual(nb['metadata']['dataset_zip_sha256'], pr.binding.ZIP_SHA)
        # Notebook embeds LF text (Colab writes LF); on Windows the files on disk are CRLF, so compare normalised text.
        helper_dir = PROJECT / 'notebooks/street_finetune'
        expected = {p.name: hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest() for p in sorted(helper_dir.glob('*.py'))}
        self.assertEqual(nb['metadata']['street_sources'], expected)
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                ast.parse(''.join(c['source']))

    def test_notebook_smoke_from_real_checkpoint_without_optimizer_updates(self):
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        source = next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'SMOKE_REPORT=[]' in ''.join(c['source']))
        loop = next(n for n in ast.parse(source).body if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple))
        scope = dict(YOLO=YOLO, get_cfg=get_cfg, torch=torch, pr=pr, CTX=self.ctx, PRETRAINED=M0, device=torch.device('cpu'), SMOKE_REPORT=[])
        before = pr.sha256(M0)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with patch.object(torch.optim.Optimizer, 'step', side_effect=AssertionError('optimizer update in smoke')):
                exec(compile(ast.Module(body=[loop], type_ignores=[]), '<notebook-smoke-loop>', 'exec'), scope)
        finally:
            torch.set_num_threads(threads)
        rep = scope['SMOKE_REPORT']
        self.assertEqual([r['batch'] for r in rep], ['mixed', 'all_background'])
        self.assertGreater(rep[0]['targets'], 0)
        self.assertEqual(rep[1]['targets'], 0)
        self.assertTrue(all(r['optimizer_updates'] == 0 and np.isfinite(r['loss']) for r in rep))
        self.assertEqual(pr.sha256(M0), before)

    def test_missing_archive_fails_actionably(self):
        with self.assertRaisesRegex(ValueError, 'ARCHIVE_NOT_FOUND'):
            pr.stage(Path(self.tmp.name) / 'none.zip', Path(self.tmp.name) / 'd', Path(self.tmp.name) / 'l.zip')


if __name__ == '__main__':
    unittest.main(verbosity=2)
