from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from scripts import archive8_ocr_prepare as prepare
from scripts import archive8_ocr_validate as validator


def image_bytes(seed, fmt='JPEG'):
    rng = random.Random(seed)
    image = Image.frombytes('RGB', (64,32), rng.randbytes(64*32*3))
    output = io.BytesIO()
    image.save(output, format=fmt)
    return output.getvalue()


class OcrFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.source, self.output = self.base/'source', self.base/'prepared'
        for folder in ('cropped','generated','labels'):
            (self.source/folder).mkdir(parents=True)
        self.real_labels, self.generated_labels = [], []
        for n in range(30):
            real_name, generated_name = f'plate_{n}.jpg', f'plate_{n}_lp.jpg'
            text = f'30Đ {10000+n}' if n==0 else f'30A {10000+n}'
            (self.source/'cropped'/real_name).write_bytes(image_bytes(n))
            (self.source/'generated'/generated_name).write_bytes(image_bytes(n+100,'PNG'))
            self.real_labels.append(dict(Name=real_name,Label=text,Type='0'))
            self.generated_labels.append(dict(Name=generated_name,Label=text,Type='0'))
        self.save_labels()

    def save_labels(self):
        for filename, rows in [('crop_labels.csv',self.real_labels),('gen_labels.csv',self.generated_labels)]:
            with (self.source/'labels'/filename).open('w',encoding='utf-8',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=['Name','Label','Type'])
                writer.writeheader()
                writer.writerows(rows)

    def run_pipeline(self, **kwargs):
        return prepare.build(self.source,self.output,**kwargs)

    def alter_rows(self, filename, operation):
        path=self.output/filename
        with path.open(encoding='utf-8',newline='') as handle:
            reader=csv.DictReader(handle)
            fields=reader.fieldnames
            rows=list(reader)
        operation(rows)
        with path.open('w',encoding='utf-8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


class ContractTests(OcrFixture):
    def test_normalization_preserves_unicode_and_rejects_unknown_characters(self):
        self.assertEqual(prepare.normalize_text(' 30Đ-123.45\n'),'30Đ12345')
        self.assertEqual(prepare.normalize_text('57 082IL'),'57082IL')
        for text in ('','...','30a 12345','30A/12345','30Ａ12345'):
            with self.subTest(text=text), self.assertRaises(prepare.OcrError):
                prepare.normalize_text(text)

    def test_complete_fixture_exports_real_evaluation_and_png_training_only(self):
        result=self.run_pipeline()
        self.assertEqual(result['validation']['status'],'PASS')
        self.assertEqual(result['validation']['real_split_counts'],{'train':24,'validation':3,'test':3})
        rows=validator.read_csv(self.output/'manifest.csv')
        self.assertEqual(len(rows),54)
        self.assertTrue(all(r['split']=='train' and r['export_relative_path'].endswith('.png')
                            for r in rows if r['source_kind']=='generated'))
        self.assertIn('Đ',validator.read_json(self.output/'charset.json')['characters'])
        self.assertEqual(validator.validate(self.output)['status'],'PASS')
        with self.assertRaisesRegex(prepare.OcrError,'OUTPUT_EXISTS'):
            self.run_pipeline()

    def test_exact_conflicting_labels_quarantine_entire_component(self):
        (self.source/'cropped'/'plate_1.jpg').write_bytes((self.source/'cropped'/'plate_0.jpg').read_bytes())
        self.run_pipeline()
        rows=validator.read_csv(self.output/'source_records.csv')
        conflicted=[r for r in rows if r['source_relative_path'] in {'cropped/plate_0.jpg','cropped/plate_1.jpg','generated/plate_0_lp.jpg','generated/plate_1_lp.jpg'}]
        self.assertEqual(len(conflicted),4)
        self.assertTrue(all(r['status']=='quarantine' and not r['split'] for r in conflicted))
        self.assertEqual(len({r['group_id'] for r in conflicted}),1)

    def test_known_review_flag_is_hash_bound_and_propagates_to_generated(self):
        path=self.source/'cropped'/'plate_0.jpg'
        flag=dict(source_relative_path='cropped/plate_0.jpg',image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw_label=self.real_labels[0]['Label'],reason='VISUAL_TRANSCRIPT_AMBIGUITY')
        self.run_pipeline(review_flags=[flag])
        rows=validator.read_csv(self.output/'review_queue.csv')
        self.assertEqual({r['source_relative_path'] for r in rows},{'cropped/plate_0.jpg','generated/plate_0_lp.jpg'})
        self.assertTrue(all('VISUAL_TRANSCRIPT_AMBIGUITY' in r['reason_codes'] for r in rows))

    def test_no_generated_export_option_and_orphan_generated_train(self):
        (self.source/'generated'/'orphan_lp.jpg').write_bytes(image_bytes(1000,'PNG'))
        self.generated_labels.append(dict(Name='orphan_lp.jpg',Label='99Z 99999',Type='3'))
        self.save_labels()
        self.run_pipeline(include_generated=False)
        self.assertTrue(all(r['source_kind']=='cropped' for r in validator.read_csv(self.output/'manifest.csv')))

    def test_orphan_generated_is_training_only_and_real_duplicates_deduplicated(self):
        (self.source/'generated'/'orphan_lp.jpg').write_bytes(image_bytes(1000,'PNG'))
        self.generated_labels.append(dict(Name='orphan_lp.jpg',Label='99Z 99999',Type='3'))
        (self.source/'cropped'/'duplicate.jpg').write_bytes((self.source/'cropped'/'plate_0.jpg').read_bytes())
        self.real_labels.append(dict(Name='duplicate.jpg',Label=self.real_labels[0]['Label'],Type='0'))
        self.save_labels()
        self.run_pipeline()
        manifest=validator.read_csv(self.output/'manifest.csv')
        orphan=next(r for r in manifest if r['source_relative_path']=='generated/orphan_lp.jpg')
        self.assertEqual(orphan['split'],'train')
        self.assertEqual(orphan['lineage_candidate'],'')
        sources=validator.read_csv(self.output/'source_records.csv')
        self.assertEqual(sum(r['status']=='duplicate_excluded' for r in sources),1)

    def test_csv_escape_is_rejected_and_staging_failure_retained(self):
        self.real_labels[0]['Name']='../outside.jpg'
        self.save_labels()
        with self.assertRaises(Exception):
            self.run_pipeline()
        self.assertFalse(self.output.exists())
        self.assertTrue((self.base/'.prepared.staging'/'failure.json').is_file())

    def test_final_source_hash_detects_same_size_same_mtime_drift(self):
        original=prepare.hash_file
        target=self.source/'cropped'/'plate_29.jpg'
        seen=0
        def changed(path):
            nonlocal seen
            if path==target:
                seen+=1
                if seen==2:
                    stat=path.stat()
                    payload=bytearray(path.read_bytes())
                    payload[-1]^=1
                    path.write_bytes(payload)
                    import os
                    os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            return original(path)
        with mock.patch.object(prepare,'hash_file',side_effect=changed),self.assertRaisesRegex(prepare.OcrError,'SOURCE_FINAL_DRIFT'):
            self.run_pipeline()
        self.assertFalse(self.output.exists())

    def test_near_candidate_edges_keep_transitive_members_together(self):
        rows=[]
        features={}
        for n in range(3):
            iid=str(n)
            rows.append(dict(image_id=iid,source_relative_path=f'cropped/{n}.jpg',source_kind='cropped',image_sha256=iid,pixel_sha256=iid,text=f'30A{n}',width=64,height=32,reason_codes='[]'))
            features[iid]=(n,bytes([100+n]*2048))
        edges,_=prepare.build_graph(rows,features)
        self.assertEqual(len({r['group_id'] for r in rows}),1)
        self.assertTrue(any(e['edge_type']=='near_cropped_conservative' for e in edges))


class IndependentFaultTests(OcrFixture):
    def test_byte_corruption_is_detected(self):
        self.run_pipeline()
        row=validator.read_csv(self.output/'manifest.csv')[0]
        path=self.output/row['export_relative_path']
        path.write_bytes(path.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'EXPORT_BYTE_HASH'):
            validator.validate(self.output)

    def test_semantic_label_tamper_is_detected_before_checksums(self):
        self.run_pipeline()
        iid=validator.read_csv(self.output/'manifest.csv')[0]['image_id']
        def mutate(rows):
            for row in rows:
                if row['image_id']==iid: row['text']='00A00000'
        self.alter_rows('manifest.csv',mutate)
        self.alter_rows('source_records.csv',mutate)
        with self.assertRaisesRegex(ValueError,'NORMALIZED_LABEL'):
            validator.validate(self.output)

    def test_tsv_corruption_is_detected(self):
        self.run_pipeline()
        path=self.output/'labels'/'train.tsv'
        path.write_text(path.read_text(encoding='utf-8')+'images/train/fake.png\t30A00000\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'TSV_MANIFEST_BINDING'):
            validator.validate(self.output)

    def test_generated_in_evaluation_is_rejected(self):
        self.run_pipeline()
        generated=next(r for r in validator.read_csv(self.output/'manifest.csv') if r['source_kind']=='generated')
        iid=generated['image_id']
        def mutate(rows):
            for row in rows:
                if row['image_id']==iid: row['split']='test'
        self.alter_rows('source_records.csv',mutate)
        self.alter_rows('manifest.csv',mutate)
        with self.assertRaisesRegex(ValueError,'GROUP_SPLIT_LEAKAGE'):
            validator.validate(self.output)


if __name__=='__main__':
    unittest.main()
