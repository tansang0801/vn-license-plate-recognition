import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import processing_review_app as app


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class ProcessingReviewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.delivery = self.root / 'delivery'
        self.delivery.mkdir()
        contract = {'datasets': {}}
        queue = []
        self.ocr_root = self.root / 'ocr'
        for task, key, filename in [('VNLP', 'detection', 'master_split.csv'), ('OCR', 'ocr', 'manifest.csv')]:
            root = self.root / key
            root.mkdir()
            if task == 'OCR':
                self.ocr_root = root
            Image.new('RGB', (20, 10), 'white').save(root / 'a.png')
            iid = task.lower()
            row = dict(image_id=iid, group_id=iid, image_sha256=app.file_hash(root / 'a.png'),
                       width='20', height='10')
            if task == 'VNLP':
                row.update(partition='train', image='a.png', approved_bbox_xyxy='1,1,19,9')
                write_csv(root / 'normalized_metadata.csv', [row])
                (root / 'checksums.json').write_text(json.dumps({'normalized_metadata.csv': app.file_hash(root / 'normalized_metadata.csv')}))
            else:
                row.update(split='validation', status='exported', source_kind='cropped',
                           text='28TD00067', export_relative_path='a.png')
            write_csv(root / filename, [row])
            contract['datasets'][key] = dict(root=str(root), files={filename: {'sha256': app.file_hash(root / filename)}})
            queue.append(dict(dataset=task, image_id=iid, group_id=iid, source_sha256=row['image_sha256'],
                              partition='train' if task == 'VNLP' else 'validation',
                              source_relative_path='a.png', current_label=row.get('text', row.get('approved_bbox_xyxy')),
                              raw_label='28TD00067', reason='source_whole_string_unresolved'))
        (self.delivery / 'execution-contract.json').write_text(json.dumps(contract))
        write_csv(self.delivery / 'semantic-review-queue.csv', queue)
        self.patch = patch.object(app, 'DELIVERY', self.delivery)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def store(self):
        return app.ProcessingReviewStore(self.root / 'ai-progress', enhancement_root=None)

    def make_preview(self):
        preview_root = self.root / 'preview'
        preview_root.mkdir()
        row = dict(image_id='ocr', source_sha256=app.file_hash(self.ocr_root / 'a.png'),
                   current_label='28TD00067', partition='validation', group_id='ocr',
                   source_width='20', source_height='10', output_width='80', output_height='40',
                   status='preview_only_unresolved', human_verified=False)
        for kind in ('resize', 'contrast', 'sharp'):
            Image.new('RGB', (80, 40), 'white').save(preview_root / (kind + '.png'))
            row[kind] = kind + '.png'
            row[kind + '_sha256'] = app.file_hash(preview_root / row[kind])
        write_csv(preview_root / 'manifest.csv', [row])
        validation = dict(schema='ocr-enhancement-review/1', input_count=1,
                          source_queue_sha256=app.file_hash(self.delivery / 'semantic-review-queue.csv'),
                          manifest_sha256=app.file_hash(preview_root / 'manifest.csv'))
        (preview_root / 'validation.json').write_text(json.dumps(validation))
        return preview_root

    def test_preview_tamper_and_unrelated_image_blocked(self):
        path = self.make_preview()
        store = app.ProcessingReviewStore(self.root / 'ai-progress', path)
        self.assertTrue(store.by_id['ocr']['enhancement_available'])
        self.assertEqual(store.decisions, {})
        self.assertTrue(store.media('ocr', 'sharp').startswith(b'\x89PNG'))
        with self.assertRaises(KeyError):
            store.media('vnlp', 'sharp')
        (path / 'sharp.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            store.media('ocr', 'sharp')

    def test_preview_wrong_label_blocked_even_with_valid_manifest_hash(self):
        path = self.make_preview()
        records = app.csv_rows(path / 'manifest.csv')
        records[0]['current_label'] = 'DIFFERENT'
        write_csv(path / 'manifest.csv', records)
        validation = json.loads((path / 'validation.json').read_text())
        validation['manifest_sha256'] = app.file_hash(path / 'manifest.csv')
        (path / 'validation.json').write_text(json.dumps(validation))
        with self.assertRaisesRegex(ValueError, 'source/label'):
            app.ProcessingReviewStore(self.root / 'ai-progress', path)

    def test_hash_identical_rename_and_changed_metadata(self):
        self.ocr_root.rename(self.ocr_root.with_name('ocr-renamed'))
        store = self.store()
        self.assertTrue(store.resolved_bindings['OCR']['current_root'].endswith('ocr-renamed'))
        (self.root / 'ocr-renamed' / 'manifest.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'no unique'):
            self.store()

    def test_test_partition_never_reachable(self):
        queue = app.csv_rows(self.delivery / 'semantic-review-queue.csv')
        queue[1]['partition'] = 'test'
        write_csv(self.delivery / 'semantic-review-queue.csv', queue)
        with self.assertRaisesRegex(ValueError, 'test disabled'):
            self.store()

    def test_export_is_ai_only_and_preserves_dataset(self):
        store = self.store()
        before = app.file_hash(self.ocr_root / 'manifest.csv')
        payload = dict(action='save', image_id='ocr', reviewer='Codex AI assisted', status='uncertain',
                       note='Không đọc chắc toàn chuỗi', proposed_plate='', proposed_bbox_xyxy='')
        store.submit(payload)
        store.export()
        exported = app.csv_rows(store.export_path)[0]
        self.assertEqual(exported['human_verified'], 'False')
        self.assertEqual(exported['evidence'], payload['note'])
        self.assertEqual(app.file_hash(self.ocr_root / 'manifest.csv'), before)
        self.assertFalse(self.store().decisions['ocr']['human_verified'])
        with self.assertRaisesRegex(ValueError, 'cannot claim human'):
            store.submit(dict(payload, reviewer='Human'))
        with self.assertRaisesRegex(ValueError, 'observation'):
            store.submit(dict(payload, note=''))

    def test_changed_image_blocks_saved_decision(self):
        store = self.store()
        (self.ocr_root / 'a.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            store.submit(dict(action='save', image_id='ocr', reviewer='Codex AI',
                              status='approved', note='Seen', proposed_plate='', proposed_bbox_xyxy=''))
        self.assertEqual(store.decisions, {})

    def test_applied_exclusion_hides_image_preview_and_saved_decision(self):
        store = self.store()
        store.submit(dict(action='save', image_id='ocr', reviewer='Codex AI',
                          status='uncertain', note='Unreadable', proposed_plate='', proposed_bbox_xyxy=''))
        preview = self.make_preview()
        manifest = self.ocr_root / 'manifest.csv'
        manifest.write_text(manifest.read_text().splitlines()[0] + '\n')
        receipt = self.ocr_root / 'review_exclusions.json'
        receipt.write_text(json.dumps({'excluded_image_ids': ['ocr']}))
        (self.ocr_root / 'checksums.json').write_text(json.dumps({'review_exclusions.json': app.file_hash(receipt)}))
        contract_path = self.delivery / 'execution-contract.json'
        contract = json.loads(contract_path.read_text())
        contract['datasets']['ocr']['files']['manifest.csv']['sha256'] = app.file_hash(manifest)
        contract_path.write_text(json.dumps(contract))
        filtered = app.ProcessingReviewStore(self.root / 'ai-progress', preview)
        self.assertNotIn('ocr', filtered.by_id)
        self.assertNotIn('ocr', filtered.decisions)
        self.assertEqual(filtered.export()['exported'], 0)
        with self.assertRaises(KeyError):
            filtered.media('ocr', 'sharp')
        receipt.write_text('changed')
        with self.assertRaises(Exception):
            app.ProcessingReviewStore(self.root / 'ai-progress', preview)


if __name__ == '__main__':
    unittest.main()
