import unittest
import csv
import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path
from scripts import data6_ocr_prepare as p
from scripts import data6_ocr_graph_split as g
from scripts import data6_ocr_export as e
from scripts import data6_ocr_validate as v
from test_data6_ocr_prepare import make_source,signed_fixture


def make_package(root, decision_edit=None, graph_edit=None):
    source,inventory = make_source(root,['5 .25 .5 .1 .4\n21 .75 .5 .1 .4\n']*6)
    # Exact duplicate accepted crops exercise group integrity and leakage faults.
    (source/'images/train/1.jpg').write_bytes((source/'images/train/0.jpg').read_bytes())
    rows = p.csv_rows(inventory)
    for row in rows:
        file = Path(row['path'])
        row.update(size_bytes=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns,sha256=p.sha_file(file))
    inventory.unlink()
    p.write_csv(inventory,list(rows[0]),rows)
    p.write_csv(inventory.parent/'phash_candidate_pairs.csv',
                ['path_a','path_b','hamming','final_status','source_a','source_b'],[])
    p.write_csv(inventory.parent/'exact_duplicate_groups.csv',['path','sha256'],[])
    p.write_csv(inventory.parent/'near_duplicate_edges.csv',['path_a','path_b','hamming'],[])
    p.build_snapshot(source,inventory,root/'p1')
    schema,decisions,signoff = signed_fixture(root,root/'p1')
    if decision_edit:
        decision_edit(root,decisions,signoff)
    p.apply_decisions(root/'p1',schema,decisions,root/'p3')
    graph_policy = {**signoff,'owner':'fixture-owner','decision_id':'fixture-graph','status':'approved',
                    'version':'fixture-graph/1','rationale':'Synthetic candidates require review',
                    'scope':'data6_connected_audit_graph','candidate_mode':'reviewed_only','same_verified_transcript':'separate',
                    'audit_hashes':{name:p.sha_file(inventory.parent/name) for name in ('inventory.csv','phash_candidate_pairs.csv','exact_duplicate_groups.csv','near_duplicate_edges.csv')},
                    'adjudicated_manifest_hash':p.sha_file(root/'p3/adjudicated_crops.csv')}
    if graph_edit:
        graph_edit(root,graph_policy)
        graph_policy['audit_hashes']={name:p.sha_file(inventory.parent/name) for name in graph_policy['audit_hashes']}
    p.write_json(root/'fixture-graph-policy.json',graph_policy)
    g.run_graph(root/'p1',root/'p3',inventory.parent,root/'fixture-graph-policy.json',root/'p4')
    e.run_export(root/'p1',root/'p3',root/'p4',root/'p5')
    split_policy = {**signoff,'owner':'fixture-owner','decision_id':'fixture-split','status':'approved',
                    'version':'fixture-split/1','seed':20260923,'ratios':{'train':'.5','val':'.25','test':'.25'},'tolerance':'.5',
                    'graph_policy_hash':p.sha_file(root/'p4/graph_policy.json'),'accepted_manifest_hash':p.sha_file(root/'p5/export_manifest.csv')}
    p.write_json(root/'fixture-split-policy.json',split_policy)
    g.run_split(root/'p5',root/'p4',root/'fixture-split-policy.json',root/'p6')
    return root/'p5',root/'p3',root/'p4',root/'p6',schema


def replace_json(path,payload):
    path.write_bytes(p.canonical_bytes(payload)+b'\n')


def replace_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def refresh_provenance(directory):
    """Test-only semantic tampering deliberately updates dependent checksums."""
    provenance = p.read_json(directory/'provenance.json')
    provenance['output_hashes'] = {rel:p.sha_file(directory/rel) for rel in provenance['output_hashes'] if (directory/rel).is_file()}
    for path in provenance['input_hashes']:
        provenance['input_hashes'][path]=p.sha_file(Path(path))
    replace_json(directory/'provenance.json',provenance)


def mutate_fixture(root,fault):
    manifest_file = root/'p5/export_manifest.csv'
    manifest = p.csv_rows(manifest_file)
    first = manifest[0]
    image,label = root/'p5'/first['image'],root/'p5'/first['label']
    if fault=='image_byte_change': image.write_bytes(image.read_bytes()+b'drift')
    elif fault=='label_byte_change': label.write_bytes(label.read_bytes()+b'drift')
    elif fault=='label_missing': label.unlink()
    elif fault=='extra_file': (root/'p5/images/extra.jpg').write_bytes(b'extra')
    elif fault=='hardlink': os.link(image,root/'fixture-hardlink.jpg')
    elif fault in ('unknown_character_class','non_finite_value','bbox_outside','bbox_roundtrip_shift'):
        parts = [line.split() for line in label.read_text().splitlines()]
        if fault=='unknown_character_class': parts[0][0]='99'
        elif fault=='non_finite_value': parts[0][1]='NaN'
        elif fault=='bbox_outside': parts[0][1]='0'
        elif fault=='bbox_roundtrip_shift': parts[0][1]=str(Decimal(parts[0][1])+Decimal('.05'))
        label.write_text('\n'.join(' '.join(row) for row in parts)+'\n',encoding='utf-8')
        first['label_sha256']=p.sha_file(label)
        replace_csv(manifest_file,manifest)
        split_rows = p.csv_rows(root/'p6/split_manifest.csv')
        for row in split_rows:
            if row['crop_id']==first['crop_id']: row['label_sha256']=first['label_sha256']
        replace_csv(root/'p6/split_manifest.csv',split_rows)
        for split in ('train','val','test'):
            rows = [r for r in split_rows if r['split']==split]
            # Preserve fixed header even for empty split.
            with (root/'p6'/f'{split}_manifest.csv').open('w',encoding='utf-8',newline='') as handle:
                writer = csv.DictWriter(handle,list(split_rows[0]),lineterminator='\n')
                writer.writeheader(); writer.writerows(rows)
        policy = p.read_json(root/'p6/split_policy.json')
        policy['accepted_manifest_hash']=p.sha_file(manifest_file)
        replace_json(root/'p6/split_policy.json',policy)
        seal = p.read_json(root/'p6/test_seal.json')
        seal.update(test_manifest_sha256=p.sha_file(root/'p6/test_manifest.csv'),membership_sha256=p.sha_file(root/'p6/split_manifest.csv'),policy_sha256=p.sha_file(root/'p6/split_policy.json'))
        replace_json(root/'p6/test_seal.json',seal)
        refresh_provenance(root/'p5'); refresh_provenance(root/'p6')
    elif fault=='wrong_snapshot':
        lineage = p.read_json(root/'p5/lineage.json'); lineage['snapshot_id']='f'*64
        replace_json(root/'p5/lineage.json',lineage); refresh_provenance(root/'p5'); refresh_provenance(root/'p6')
    elif fault=='wrong_policy':
        lineage = p.read_json(root/'p5/lineage.json'); lineage['graph_policy_sha256']='f'*64
        replace_json(root/'p5/lineage.json',lineage); refresh_provenance(root/'p5'); refresh_provenance(root/'p6')
    elif fault=='path_escape':
        first['image']='../escape.jpg'
        replace_csv(manifest_file,manifest); refresh_provenance(root/'p5'); refresh_provenance(root/'p6')
    elif fault in ('wrong_reading_order','unsigned_correction'):
        records = p.read_json(root/'p3/review_decisions.json')
        decision = next(d for d in records['decisions'] if d['decision_id']==first['decision_id'])
        if fault=='wrong_reading_order':
            for a in decision['approved_annotations']: a['reading_index']=1-a['reading_index']
            rows = p.csv_rows(root/'p3/approved_annotations.csv')
            for a in rows:
                if a['crop_id']==first['crop_id']: a['reading_index']=str(1-int(a['reading_index']))
            replace_csv(root/'p3/approved_annotations.csv',rows)
            transcripts=p.read_json(root/'p5/transcripts.json')
            for crop in transcripts['crops']:
                if crop['crop_id']==first['crop_id']:
                    for a in crop['annotations']: a['reading_index']=1-a['reading_index']
            replace_json(root/'p5/transcripts.json',transcripts)
        else: decision['reviewer']=''
        replace_json(root/'p3/review_decisions.json',records)
        lineage = p.read_json(root/'p5/lineage.json')
        lineage['decisions_sha256']=p.sha_file(root/'p3/review_decisions.json')
        lineage['annotations_sha256']=p.sha_file(root/'p3/approved_annotations.csv')
        replace_json(root/'p5/lineage.json',lineage)
        for directory in ('p3','p4','p5','p6'): refresh_provenance(root/directory)
    elif fault=='cross_split_group':
        rows = p.csv_rows(root/'p6/split_manifest.csv')
        groups = {}
        for row in rows: groups.setdefault(row['group_id'],[]).append(row)
        members = next(cs for cs in groups.values() if len(cs)>1)
        members[1]['split']='test' if members[0]['split']!='test' else 'train'
        replace_csv(root/'p6/split_manifest.csv',rows)
        for split in ('train','val','test'):
            with (root/'p6'/f'{split}_manifest.csv').open('w',encoding='utf-8',newline='') as handle:
                writer=csv.DictWriter(handle,list(rows[0]),lineterminator='\n'); writer.writeheader(); writer.writerows([r for r in rows if r['split']==split])
        seal=p.read_json(root/'p6/test_seal.json'); seal['membership_sha256']=p.sha_file(root/'p6/split_manifest.csv'); seal['test_manifest_sha256']=p.sha_file(root/'p6/test_manifest.csv')
        replace_json(root/'p6/test_seal.json',seal); refresh_provenance(root/'p6')
    else: raise AssertionError(fault)


class EndToEndTests(unittest.TestCase):
    def test_protocol_and_readiness_require_exact_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=make_package(root)
            v.run_validation(*args,root/'p7draft')
            draft=p.read_json(root/'p7draft/protocol_draft.json')
            schema=p.read_json(args[-1])
            signature={k:schema[k] for k in ('evidence_refs','timestamp_utc','reviewer')}
            policy={**signature,'owner':'fixture-owner','decision_id':'fixture-protocol','status':'approved','locks':draft['locks'],
                    'runtime':'fixture-runtime','weights':'fixture-only-no-model','budget':'fixture-only',
                    'quality_thresholds':{'fixture_only':True},'augmentation':'none'}
            p.write_json(root/'fixture-protocol.json',policy)
            result=v.run_validation(*args,root/'p7signed',root/'fixture-protocol.json')
            self.assertEqual(result['gates']['O14'],'PASS')
            self.assertEqual(result['gates']['O15'],'BLOCKED')
            approval={**signature,'owner':'fixture-owner','decision_id':'fixture-readiness','status':'approved',
                      'locks':draft['locks'],'protocol_sha256':p.sha_file(root/'p7signed/protocol_draft.json'),
                      'scope':'internal_pilot_conditional','usage_provenance':'fixture evidence only; no real data rights asserted',
                      'cross_VNLP_lineage':'unverified'}
            p.write_json(root/'fixture-approval.json',approval)
            result=v.run_validation(*args,root/'p7approved',root/'fixture-protocol.json',root/'fixture-approval.json')
            self.assertEqual(result['gates']['O15'],'PASS')
            approval['scope']='end_to_end'; replace_json(root/'fixture-approval.json',approval)
            with self.assertRaises(p.OcrError) as caught:
                v.run_validation(*args,root/'p7wrong',root/'fixture-protocol.json',root/'fixture-approval.json')
            self.assertEqual(caught.exception.reason,'APPROVAL_SCOPE')
            self.assertTrue(list(root.glob('p7wrong.staging-*/failure.json')))

    def test_validator_signed_corrections_consensus_and_external_bridges(self):
        def decisions_edit(root,decision_file,signoff):
            rows=p.csv_rows(decision_file)
            row=next(r for r in rows if r['status']=='approved')
            annotations=json.loads(row['approved_annotations'])
            deleted=annotations.pop()
            annotations[0]['bbox_xyxy']=['21','12','31','28']
            annotations.append({'annotation_key':'fixture-added','source_annotation_id':None,'class_id':21,
                                'character':'A','bbox_xyxy':['70','12','80','28'],'row_index':0,'reading_index':1})
            row.update(status='corrected_in_derived',approved_annotations=json.dumps(annotations),
                       reading_order=json.dumps([annotations[0]['source_annotation_id'],'fixture-added']),
                       corrections=json.dumps([{'action':'modify','source_annotation_id':annotations[0]['source_annotation_id'],'evidence_refs':signoff['evidence_refs']},
                                               {'action':'delete','source_annotation_id':deleted['source_annotation_id'],'evidence_refs':signoff['evidence_refs']},
                                               {'action':'add','annotation_key':'fixture-added','evidence_refs':signoff['evidence_refs']}]),
                       ambiguities='["fixture ambiguity"]',second_review_ref=json.dumps({**signoff,'reviewer':'fixture-second-reviewer',
                       'decision_id':'fixture-second','transcript':'5A','annotations_hash':p.digest(annotations)}))
            replace_csv(decision_file,rows)
        def graph_edit(root,policy):
            inventory=p.csv_rows(root/'audit/inventory.csv')
            a=next(r for r in inventory if r['relative_path']=='data6/images/train/2.jpg')
            b=next(r for r in inventory if r['relative_path']=='data6/images/train/3.jpg')
            external=root/'fixture-external.jpg'; external.write_bytes(Path(a['path']).read_bytes()+b'fixture')
            inventory.append({**a,'path':str(external),'relative_path':'data1/external.jpg','source':'data1',
                              'sha256':p.sha_file(external),'size_bytes':external.stat().st_size,'mtime_ns':external.stat().st_mtime_ns})
            replace_csv(root/'audit/inventory.csv',inventory)
            candidates=[{'path_a':a['path'],'path_b':str(external),'hamming':'3','final_status':'similarity_only_unconfirmed','source_a':'data6','source_b':'data1'},
                        {'path_a':str(external),'path_b':b['path'],'hamming':'4','final_status':'similarity_only_unconfirmed','source_a':'data1','source_b':'data6'}]
            replace_csv(root/'audit/phash_candidate_pairs.csv',candidates)
            policy['candidate_mode']='union_all_audit_candidates'
            refresh_provenance(root/'p1'); refresh_provenance(root/'p3')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=make_package(root,decisions_edit,graph_edit)
            result=v.validate_dataset(*args)
            self.assertEqual(result['errors'],[])
            self.assertEqual(result['counts']['exported_crops'],4)
            self.assertEqual(result['counts']['groups'],4)

    def test_minimal_pipeline_and_protocol_blocks_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=make_package(root)
            result=v.validate_dataset(*args)
            self.assertEqual(result['errors'],[])
            self.assertEqual(result['counts']['exported_crops'],4)
            self.assertEqual(result['counts']['quarantined'],1)
            self.assertEqual(result['counts']['rejected'],1)
            self.assertEqual(result['counts']['decoded_images'],4)
            self.assertEqual(result['gates']['O15'],'BLOCKED')
            v.run_validation(*args,root/'p7')
            self.assertEqual(p.read_json(root/'p7/checks.json')['status'],'BLOCKED')

    def test_independent_fault_injection(self):
        faults={'image_byte_change':'IMAGE_HASH_MISMATCH','label_byte_change':'LABEL_HASH_MISMATCH',
                'label_missing':'PAIR_MISSING','extra_file':'UNEXPECTED_FILE','unknown_character_class':'CLASS_MAPPING_UNKNOWN',
                'non_finite_value':'NON_FINITE_NUMBER','bbox_outside':'BBOX_OUT_OF_BOUNDS','bbox_roundtrip_shift':'ROUND_TRIP_ERROR',
                'wrong_reading_order':'TRANSCRIPT_MISMATCH','wrong_snapshot':'LINEAGE_HASH_MISMATCH','wrong_policy':'GROUP_POLICY_MISMATCH',
                'cross_split_group':'GROUP_LEAKAGE','unsigned_correction':'DECISION_UNSIGNED','path_escape':'PATH_ESCAPE',
                'hardlink':'HARDLINK_NOT_ALLOWED'}
        for fault,reason in faults.items():
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); args=make_package(root); mutate_fixture(root,fault)
                result=v.validate_dataset(*args)
                self.assertEqual(result['status'],'FAIL')
                self.assertIn(reason,[e['reason'] for e in result['errors']],result['errors'])


class IndependentParserTests(unittest.TestCase):
    def test_independent_decimal_geometry(self):
        rows = v.independent_label_geometry('5 0.5 0.5 1 1\n21 .1 .1 .02 .02\n',100,40)
        self.assertEqual(rows[0]['bbox_xyxy'],[Decimal(0),Decimal(0),Decimal(100),Decimal(40)])
        self.assertEqual(rows[1]['class_id'],21)

    def test_bad_labels(self):
        for text,reason in [('5 NaN .5 .1 .1','NON_FINITE_NUMBER'),('5 0 .5 .1 .1','BBOX_OUT_OF_BOUNDS'),
                            ('5 .5 .5 0 .1','BBOX_OUT_OF_BOUNDS'),('5.0 .5 .5 .1 .1','LABEL_FORMAT')]:
            with self.subTest(text=text),self.assertRaises(v.OcrError) as caught:
                v.independent_label_geometry(text,100,40)
            self.assertEqual(caught.exception.reason,reason)
