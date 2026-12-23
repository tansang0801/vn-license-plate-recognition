import hashlib
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from scripts import data6_ocr_prepare as p


def make_source(root, labels=None):
    source = root/'source'
    rows = []
    labels = labels or ['5 0.25 0.5 0.1 0.4\n21 0.75 0.5 0.1 0.4\n']
    for index, text in enumerate(labels):
        image = source/f'images/train/{index}.jpg'
        label = source/f'labels/train/{index}.txt'
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (100, 40), (index * 30, 100, 200)).save(image)
        label.write_text(text, encoding='utf-8')
        for file in (image, label):
            info = file.stat()
            rows.append(dict(path=str(file), relative_path='data6/'+file.relative_to(source).as_posix(),
                             source='data6', size_bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest(), changed_during_read='False',
                             decode_status='valid_image' if file == image else 'non_image_or_unrecognized',
                             width='100' if file == image else '', height='40' if file == image else '', old_split='train'))
    audit = root/'audit'
    audit.mkdir()
    inventory = audit/'inventory.csv'
    with inventory.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return source, inventory


def signed_fixture(root, snapshot_dir):
    """Synthetic approvals are confined to temp test fixtures, never real data."""
    evidence = root/'fixture-review-evidence.txt'
    evidence.write_text('Synthetic fixture human review only',encoding='utf-8')
    signoff = {'reviewer':'fixture-reviewer','decision_id':'fixture-mapping',
               'timestamp_utc':'2026-10-03T00:00:00Z',
               'evidence_refs':[{'path':str(evidence),'sha256':p.sha_file(evidence)}]}
    schema = {**signoff,'schema_version':'data6-character-schema/1','status':'approved',
              'snapshot_id':p.read_json(snapshot_dir/'source_snapshot.json')['snapshot_id'],
              'class_map':[{'id':5,'character':'5','supported':True},{'id':21,'character':'A','supported':True}],
              'separator_policy':'characters_only','case_policy':'preserve'}
    schema_file = root/'fixture-schema.json'
    p.write_json(schema_file,schema)
    originals = p.csv_rows(snapshot_dir/'source_annotations.csv')
    decisions = []
    for crop in p.csv_rows(snapshot_dir/'crops_manifest.csv'):
        filename = crop['image_relative_path'].split('/')[-1]
        if filename=='4.jpg':
            continue  # Pending crop must not be exported.
        rows = sorted([a for a in originals if a['crop_id']==crop['crop_id']],key=lambda a:int(a['line_number']))
        annotations = [{'source_annotation_id':a['annotation_id'],'class_id':int(a['raw_class_id']),
                        'character':'5' if a['raw_class_id']=='5' else 'A','bbox_xyxy':json.loads(a['raw_bbox_xyxy']),
                        'row_index':0,'reading_index':index} for index,a in enumerate(rows)]
        decisions.append({**signoff,'decision_id':'fixture-crop-'+filename,'crop_id':crop['crop_id'],
                          'snapshot_id':crop['snapshot_id'],'schema_sha256':p.sha_file(schema_file),
                          'status':'rejected' if filename=='5.jpg' else 'approved','approved_annotations':annotations,
                          'visibility_checked':True,'unresolved_characters':[],'transcript':'5A','layout':'one_row',
                          'reading_order':[a['source_annotation_id'] for a in annotations],
                          'reviewed_source_annotation_ids':[a['annotation_id'] for a in rows],
                          'reason_codes':['FIXTURE_REJECTED'] if filename=='5.jpg' else [],'ambiguities':[],
                          'disagreement':False,'second_review_ref':None,'corrections':[]})
    decision_file = root/'fixture-decisions.csv'
    with decision_file.open('x',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,list(decisions[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list,bool)) or v is None else v for k,v in d.items()} for d in decisions)
    return schema_file,decision_file,signoff


class ReviewTests(unittest.TestCase):
    def test_mapping_evidence_coverage_and_signoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source,inventory = make_source(root)
            p.build_snapshot(source,inventory,root/'p1')
            summary = [{'source':'data6','class_counts':{'5':1,'21':1}}]
            p.write_csv(inventory.parent/'existing_label_source_summary.csv',['source','class_counts'],summary)
            result = p.build_mapping_package(root/'p1',inventory.parent,root/'p2')
            self.assertEqual(result['observed_ids'],[5,21])
            self.assertEqual(result['audit_discrepancies'],{})
            schema_file,decisions,signoff = signed_fixture(root,root/'p1')
            schema = p.read_json(schema_file)
            p.validate_mapping(schema,{5,21})
            for fault,reason in [('hash','EVIDENCE_HASH'),('duplicate','CLASS_MAPPING_INVALID'),
                                 ('supported','CLASS_MAPPING_INVALID'),('absent','CLASS_MAPPING_UNSUPPORTED'),
                                 ('missing','CLASS_MAPPING_UNKNOWN'),('unicode','CLASS_MAPPING_INVALID')]:
                data = copy.deepcopy(schema)
                if fault=='hash': data['evidence_refs'][0]['sha256']='f'*64
                elif fault=='duplicate': data['class_map'].append(data['class_map'][0])
                elif fault=='supported': data['class_map'][0]['supported']='True'
                elif fault=='absent': data['class_map'][0]['supported']=False
                elif fault=='missing': data['class_map'].pop()
                elif fault=='unicode': data['class_map'][0]['character']='e\u0301'
                with self.subTest(fault=fault),self.assertRaises(p.OcrError) as caught:
                    p.validate_mapping(data,{5,21})
                self.assertEqual(caught.exception.reason,reason)

    def test_review_package_and_apply_quarantines_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source,inventory = make_source(root,['5 .25 .5 .1 .4\n21 .75 .5 .1 .4\n']*6)
            p.build_snapshot(source,inventory,root/'p1')
            schema,decisions,signoff = signed_fixture(root,root/'p1')
            package = p.build_review_package(root/'p1',schema,root/'review')
            self.assertEqual(package['overlay_count'],6)
            result = p.apply_decisions(root/'p1',schema,decisions,root/'p3')
            self.assertEqual(result['counts'],{'accepted':4,'quarantined':1,'rejected':1})
            rows = p.csv_rows(decisions)
            accepted = next(r for r in rows if r['status']=='approved')
            accepted['ambiguities']='["0/O"]'
            decisions.unlink()
            p.write_csv(decisions,list(rows[0]),rows)
            result = p.apply_decisions(root/'p1',schema,decisions,root/'p3b')
            self.assertEqual(result['counts']['quarantined'],2)
            reasons = [json.loads(r['reason_codes']) for r in p.csv_rows(root/'p3b/quarantine_manifest.csv')]
            self.assertIn(['SECOND_REVIEW_REQUIRED'],reasons)

    def test_missing_correction_evidence_quarantines_entire_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source,inventory = make_source(root)
            p.build_snapshot(source,inventory,root/'p1')
            schema,decisions,signoff = signed_fixture(root,root/'p1')
            rows = p.csv_rows(decisions)
            annotations = json.loads(rows[0]['approved_annotations'])
            annotations[0]['bbox_xyxy']=['21','12','31','28']
            rows[0]['approved_annotations']=annotations
            decisions.unlink()
            p.write_csv(decisions,list(rows[0]),rows)
            result = p.apply_decisions(root/'p1',schema,decisions,root/'p3')
            self.assertEqual(result['counts'],{'quarantined':1})
            self.assertEqual(p.csv_rows(root/'p3/approved_annotations.csv'),[])

    def test_signed_add_modify_delete_and_second_review_consensus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,inventory=make_source(root)
            p.build_snapshot(source,inventory,root/'p1')
            schema,decisions,signoff=signed_fixture(root,root/'p1')
            rows=p.csv_rows(decisions)
            annotations=json.loads(rows[0]['approved_annotations'])
            deleted=annotations.pop()
            annotations[0]['bbox_xyxy']=['21','12','31','28']
            annotations.append({'annotation_key':'fixture-added-A','source_annotation_id':None,'class_id':21,
                                'character':'A','bbox_xyxy':['70','12','80','28'],'row_index':0,'reading_index':1})
            rows[0].update(status='corrected_in_derived',approved_annotations=annotations,
                           reading_order=[annotations[0]['source_annotation_id'],'fixture-added-A'],
                           corrections=[{'action':'modify','source_annotation_id':annotations[0]['source_annotation_id'],'evidence_refs':signoff['evidence_refs']},
                                        {'action':'delete','source_annotation_id':deleted['source_annotation_id'],'evidence_refs':signoff['evidence_refs']},
                                        {'action':'add','annotation_key':'fixture-added-A','evidence_refs':signoff['evidence_refs']}],
                           ambiguities=['0/O'],second_review_ref={**signoff,'reviewer':'fixture-second-reviewer',
                           'decision_id':'fixture-second','transcript':'5A','annotations_hash':p.digest(annotations)})
            decisions.unlink(); p.write_csv(decisions,list(rows[0]),rows)
            result=p.apply_decisions(root/'p1',schema,decisions,root/'p3')
            self.assertEqual(result['counts'],{'accepted':1})
            approved=p.csv_rows(root/'p3/approved_annotations.csv')
            added=next(a for a in approved if not a['source_annotation_id'])
            self.assertEqual(added['annotation_id'],p.digest(['data6-added-annotation/1',rows[0]['crop_id'],rows[0]['decision_id'],'fixture-added-A']))
            rows[0]['second_review_ref']['transcript']='5O'
            decisions.unlink(); p.write_csv(decisions,list(rows[0]),rows)
            result=p.apply_decisions(root/'p1',schema,decisions,root/'p3b')
            self.assertEqual(result['counts'],{'quarantined':1})
            self.assertEqual(json.loads(p.csv_rows(root/'p3b/quarantine_manifest.csv')[0]['reason_codes']),['REVIEW_DISAGREEMENT'])


class SnapshotTests(unittest.TestCase):
    def test_second_pass_catches_same_stat_image_and_label_drift(self):
        for role in ('image','label'):
            with self.subTest(role=role),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); source,inventory=make_source(root)
                original_hash=p.hash_file
                changed=False
                def hash_then_mutate(path):
                    nonlocal changed
                    result=original_hash(path)
                    if path.is_relative_to(source) and not changed and path.suffix=='.txt':
                        file=source/('images/train/0.jpg' if role=='image' else 'labels/train/0.txt')
                        info=file.stat(); payload=bytearray(file.read_bytes()); payload[-1]^=1
                        file.write_bytes(payload)
                        import os
                        os.utime(file,ns=(info.st_atime_ns,info.st_mtime_ns))
                        changed=True
                    return result
                with patch.object(p,'hash_file',side_effect=hash_then_mutate),self.assertRaises(p.OcrError) as caught:
                    p.build_snapshot(source,inventory,root/'p1')
                self.assertEqual(caught.exception.reason,'SOURCE_DRIFT')
                checks=p.read_json(next(root.glob('p1.staging-*/checks.json')))
                self.assertEqual(checks['gates']['O01'],'FAIL')
                self.assertFalse((root/'p1').exists())
    def test_snapshot_preserves_invalid_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, inventory = make_source(root, ['5 NaN 0.5 0.1 0.4\n21 0.5 0.5 0.1 0.4\n'])
            a = p.build_snapshot(source, inventory, root/'p1')
            rows = p.csv_rows(root/'p1/source_annotations.csv')
            self.assertEqual(a['gates'], {'O01': 'PASS', 'O02': 'PASS'})
            self.assertEqual(a['io']['hash_file_reads'], 4)
            self.assertEqual(a['io']['source_hash_passes'], 2)
            self.assertEqual(a['counts']['invalid_annotations'], 1)
            self.assertIn('5 NaN', next(r['raw_line'] for r in rows if r['parse_status'] == 'invalid'))
            data = p.csv_rows(inventory)
            inventory.write_text('', encoding='utf-8')
            p.write_csv(inventory.parent/'reversed.csv', list(data[0]), list(reversed(data)))
            b = p.build_snapshot(source, inventory.parent/'reversed.csv', root/'p1b')
            self.assertEqual(a['snapshot_id'], b['snapshot_id'])

    def test_drift_missing_orphan_and_duplicate(self):
        for fault, reason in [('image','SOURCE_DRIFT'), ('label','SOURCE_DRIFT'),
                              ('missing','SOURCE_DRIFT'), ('extra','SOURCE_DRIFT'), ('duplicate','PATH_COLLISION'),
                              ('orphan','PAIR_MISSING')]:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, inventory = make_source(root)
                if fault in ('image','label'):
                    file = next(source.rglob('*.jpg' if fault == 'image' else '*.txt'))
                    file.write_bytes(file.read_bytes()+b' ')
                elif fault == 'missing':
                    next(source.rglob('*.txt')).unlink()
                elif fault == 'extra':
                    (source/'extra.txt').write_text('extra')
                else:
                    rows = p.csv_rows(inventory)
                    rows = rows+[rows[0]] if fault == 'duplicate' else [rows[1]]
                    inventory.unlink()
                    p.write_csv(inventory, list(rows[0]), rows)
                with self.assertRaises(p.OcrError) as caught:
                    p.build_snapshot(source, inventory, root/'p1')
                self.assertEqual(caught.exception.reason, reason)

    def test_overlap_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, inventory = make_source(root)
            for target in (source/'output', inventory.parent/'output'):
                with self.assertRaises(p.OcrError) as caught:
                    p.build_snapshot(source, inventory, target)
                self.assertEqual(caught.exception.reason, 'OUTPUT_OVERLAP')
            p.build_snapshot(source, inventory, root/'p1')
            with self.assertRaises(p.OcrError) as caught:
                p.build_snapshot(source, inventory, root/'p1')
            self.assertEqual(caught.exception.reason, 'OUTPUT_EXISTS')

    def test_unicode_collision_and_reparse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'é.txt').write_text('a')
            (root/'e\u0301.txt').write_text('b')
            with self.assertRaises(p.OcrError) as caught:
                p.scan_paths(root)
            self.assertEqual(caught.exception.reason, 'PATH_COLLISION')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'real').mkdir()
            try:
                (root/'link').symlink_to(root/'real', target_is_directory=True)
            except OSError:
                self.skipTest('Windows account cannot create symlink; reparse mock covered separately')
            with self.assertRaises(p.OcrError):
                p.scan_paths(root)

    def test_windows_reparse_guard_and_midread_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, inventory = make_source(root)
            with patch.object(p.mechanical, 'assert_no_reparse_components', side_effect=p.mechanical.SnapshotError('PATH_REPARSE','fixture')):
                with self.assertRaises(p.OcrError) as caught:
                    p.safe_path(source, 'images/train/0.jpg')
                self.assertEqual(caught.exception.reason, 'PATH_REPARSE')
            with patch.object(p.mechanical, 'stat_identity', side_effect=[(1,), (1,), (1,), (2,)]):
                with self.assertRaises(p.OcrError) as caught:
                    p.hash_file(source/'images/train/0.jpg')
                self.assertEqual(caught.exception.reason, 'SOURCE_DRIFT')

    def test_boolean_strict(self):
        self.assertFalse(p.bool_value('False'))
        with self.assertRaises(p.OcrError):
            p.bool_value('maybe')


class ContractTests(unittest.TestCase):
    def test_unsigned_mapping(self):
        with self.assertRaises(p.OcrError) as caught:
            p.validate_mapping({'status':'pending'}, {5,21})
        self.assertEqual(caught.exception.reason, 'CLASS_MAPPING_UNAPPROVED')

    def test_two_rows_and_unsigned_decision(self):
        annotations = [{'character':'2','row_index':1,'reading_index':0},
                       {'character':'A','row_index':0,'reading_index':1},
                       {'character':'1','row_index':0,'reading_index':0}]
        self.assertEqual(p.ordered_text(annotations), '1A2')
        with self.assertRaises(p.OcrError) as caught:
            p.validate_decision({'status':'approved','reviewer':''}, {}, {})
        self.assertEqual(caught.exception.reason, 'DECISION_UNSIGNED')

    def test_id_keeps_paths_distinct(self):
        sha = 'a' * 64
        expected = hashlib.sha256(('DATA6-OCR\0images/train/a.jpg\0' + sha).encode()).hexdigest()
        self.assertEqual(p.crop_id('images/train/a.jpg', sha), expected)
        self.assertNotEqual(expected, p.crop_id('images/train/b.jpg', sha))

    def test_multiline(self):
        rows = p.parse_source_label('5 0.25 0.5 0.1 0.4\n21 0.75 0.5 0.1 0.4\n', 760, 560)
        self.assertEqual([r['class_id'] for r in rows], [5, 21])

    def test_nan_rejected(self):
        with self.assertRaises(p.OcrError) as caught:
            p.parse_source_label('5 NaN 0.5 0.1 0.4', 760, 560)
        self.assertEqual(caught.exception.reason, 'NON_FINITE_NUMBER')

    def test_path_escape(self):
        for path in ('../x', '/x', 'C:/x', 'a/../b', 'a\x00b'):
            with self.subTest(path=path), self.assertRaises(p.OcrError):
                p.relative_path_nfc_posix(path)
