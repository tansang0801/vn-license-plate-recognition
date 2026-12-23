import unittest
import tempfile
from pathlib import Path
from scripts import data6_ocr_graph_split as g
from scripts import data6_ocr_prepare as p


class GraphTests(unittest.TestCase):
    def test_exact_transcript_conflict_and_reviewed_rejected_candidate(self):
        from test_data6_ocr_validate import make_package,replace_json,replace_csv,refresh_provenance
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); make_package(root)
            adjudicated=p.csv_rows(root/'p3/adjudicated_crops.csv')
            source_crops=p.csv_rows(root/'p1/crops_manifest.csv')
            cid=next(c['crop_id'] for c in source_crops if c['image_relative_path']=='images/train/1.jpg')
            next(c for c in adjudicated if c['crop_id']==cid)['transcript']='A5'
            replace_csv(root/'p3/adjudicated_crops.csv',adjudicated); refresh_provenance(root/'p3')
            policy=p.read_json(root/'fixture-graph-policy.json')
            policy['adjudicated_manifest_hash']=p.sha_file(root/'p3/adjudicated_crops.csv')
            replace_json(root/'fixture-graph-policy.json',policy)
            result=g.run_graph(root/'p1',root/'p3',root/'audit',root/'fixture-graph-policy.json',root/'conflict')
            self.assertEqual(result['gates']['O07'],'BLOCKED')
            self.assertEqual(len(p.read_json(root/'conflict/component_report.json')['exact_transcript_conflicts']),1)
            a=next(c for c in source_crops if c['image_relative_path']=='images/train/2.jpg')
            b=next(c for c in source_crops if c['image_relative_path']=='images/train/3.jpg')
            paths=[str(root/'source'/c['image_relative_path']) for c in (a,b)]
            p.write_csv(root/'audit/other.csv',['unused'],[])
            candidate=[{'path_a':paths[0],'path_b':paths[1],'hamming':'2','final_status':'similarity_only_unconfirmed','source_a':'data6','source_b':'data6'}]
            replace_csv(root/'audit/phash_candidate_pairs.csv',candidate)
            policy['audit_hashes']['phash_candidate_pairs.csv']=p.sha_file(root/'audit/phash_candidate_pairs.csv')
            review={k:policy[k] for k in ('reviewer','timestamp_utc','evidence_refs')}
            policy['edge_decisions']=[{**review,'decision_id':'fixture-reject-edge','crop_id_a':a['crop_id'],'crop_id_b':b['crop_id'],'status':'rejected','reason':'Fixture different content'}]
            replace_json(root/'fixture-graph-policy.json',policy)
            g.run_graph(root/'p1',root/'p3',root/'audit',root/'fixture-graph-policy.json',root/'rejected')
            edges=p.read_json(root/'rejected/graph_edges.json')['edges']
            rejected=next(e for e in edges if e['type']=='phash_candidate')
            self.assertFalse(rejected['union'])
            self.assertEqual(rejected['status'],'rejected')

    def test_audit_candidate_policy_external_bridge_and_wrong_sha(self):
        from test_data6_ocr_validate import make_package,replace_csv,replace_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); make_package(root)
            audit=root/'audit'
            inventory=p.csv_rows(audit/'inventory.csv')
            a=next(r for r in inventory if r['relative_path']=='data6/images/train/2.jpg')
            b=next(r for r in inventory if r['relative_path']=='data6/images/train/3.jpg')
            external=root/'external.jpg'; external.write_bytes(Path(a['path']).read_bytes()+b'fixture-external')
            inventory.append({**a,'path':str(external),'relative_path':'data1/external.jpg','source':'data1',
                              'sha256':p.sha_file(external),'size_bytes':external.stat().st_size,'mtime_ns':external.stat().st_mtime_ns})
            replace_csv(audit/'inventory.csv',inventory)
            candidates=[{'path_a':a['path'],'path_b':str(external),'hamming':'3','final_status':'similarity_only_unconfirmed','source_a':'data6','source_b':'data1'},
                        {'path_a':str(external),'path_b':b['path'],'hamming':'4','final_status':'similarity_only_unconfirmed','source_a':'data1','source_b':'data6'}]
            replace_csv(audit/'phash_candidate_pairs.csv',candidates)
            policy=p.read_json(root/'fixture-graph-policy.json')
            policy['audit_hashes']={f:p.sha_file(audit/f) for f in policy['audit_hashes']}
            replace_json(root/'fixture-graph-policy.json',policy)
            result=g.run_graph(root/'p1',root/'p3',audit,root/'fixture-graph-policy.json',root/'blocked')
            self.assertEqual(result['gates']['O07'],'BLOCKED')
            self.assertEqual(result['unresolved_candidates'],2)
            policy['candidate_mode']='union_all_audit_candidates'; policy['rationale']='Fixture owner explicitly retains all connected audit candidates conservatively'
            replace_json(root/'fixture-graph-policy.json',policy)
            result=g.run_graph(root/'p1',root/'p3',audit,root/'fixture-graph-policy.json',root/'retained')
            self.assertEqual(result['status'],'PASS')
            groups={r['crop_id']:r['group_id'] for r in p.csv_rows(root/'retained/image_group_map.csv')}
            crops=p.csv_rows(root/'p1/crops_manifest.csv')
            ca=next(c for c in crops if c['image_relative_path']=='images/train/2.jpg')
            cb=next(c for c in crops if c['image_relative_path']=='images/train/3.jpg')
            self.assertEqual(groups[ca['crop_id']],groups[cb['crop_id']])
            self.assertEqual(len(p.read_json(root/'retained/external_nodes.json')),1)
            self.assertEqual(len(p.read_json(root/'retained/component_report.json')['bridge_edges']),3)
            a['sha256']='f'*64; replace_csv(audit/'inventory.csv',inventory)
            with self.assertRaises(p.OcrError) as caught:
                g.join_audit_evidence(root/'p1',audit)
            self.assertEqual(caught.exception.reason,'EDGE_SHA_MISMATCH')

    def test_unsigned_graph_and_split_policy_rejected(self):
        from test_data6_ocr_validate import make_package,replace_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); make_package(root)
            policy=p.read_json(root/'fixture-graph-policy.json'); policy['owner']=''
            replace_json(root/'fixture-graph-policy.json',policy)
            with self.assertRaises(p.OcrError) as caught:
                g.run_graph(root/'p1',root/'p3',root/'audit',root/'fixture-graph-policy.json',root/'p4b')
            self.assertEqual(caught.exception.reason,'GRAPH_POLICY_UNAPPROVED')
            policy=p.read_json(root/'fixture-split-policy.json'); policy['status']='pending'
            replace_json(root/'fixture-split-policy.json',policy)
            with self.assertRaises(p.OcrError) as caught:
                g.run_split(root/'p5',root/'p4',root/'fixture-split-policy.json',root/'p6b')
            self.assertEqual(caught.exception.reason,'SPLIT_POLICY_UNAPPROVED')

    def test_exact_and_external_bridge(self):
        crops = [{'crop_id':c,'image_sha256':c*64,'include_status':'accepted'} for c in ('a','b')]
        edges = [{'crop_id_a':'a','crop_id_b':'external:x','union':True},
                 {'crop_id_a':'external:x','crop_id_b':'b','union':True}]
        groups = g.build_groups(crops, edges, {'version':'fixture/1'})
        self.assertEqual(groups['a'],groups['b'])
        self.assertNotIn('external:x',groups)
        self.assertEqual(groups,g.build_groups(list(reversed(crops)),list(reversed(edges)),{'version':'fixture/1'}))
        crops[1]['image_sha256'] = crops[0]['image_sha256']
        crops[1]['include_status'] = 'quarantined'
        self.assertEqual(len(set(g.build_groups(crops,[],{'version':'fixture/1'}).values())),1)

    def test_rejected_and_unretained_candidate(self):
        crops = [{'crop_id':c,'image_sha256':c*64} for c in ('a','b')]
        for status in ('rejected','candidate'):
            groups = g.build_groups(crops,[{'crop_id_a':'a','crop_id_b':'b','status':status,'union':False}],{'version':'fixture/1'})
            self.assertNotEqual(groups['a'],groups['b'])

    def test_split_replay_and_group_integrity(self):
        crops = [{'crop_id':str(i),'group_id':'g'+str(i//2),'include_status':'accepted', 'image_sha256':str(i)} for i in range(20)]
        policy = {'seed':20260923,'ratios':{'train':'0.7','val':'0.2','test':'0.1'}}
        result = g.assign_groups(crops,policy)
        self.assertEqual(result,g.assign_groups(list(reversed(crops)),policy))
        for i in range(0,20,2):
            self.assertEqual(result[str(i)],result[str(i+1)])
        crops[0]['include_status'] = 'quarantined'
        self.assertNotIn('0',g.assign_groups(crops,policy))

    def test_cross_split_content_and_edge(self):
        crops = [{'crop_id':c,'group_id':c,'image_sha256':'same','include_status':'accepted'} for c in ('a','b')]
        with self.assertRaises(g.OcrError) as caught:
            g.validate_partition(crops,{'a':'train','b':'test'},[])
        self.assertEqual(caught.exception.reason,'EXACT_CONTENT_LEAKAGE')
        crops[1]['image_sha256'] = 'different'
        with self.assertRaises(g.OcrError) as caught:
            g.validate_partition(crops,{'a':'train','b':'test'},[{'crop_id_a':'a','crop_id_b':'b','union':True}])
        self.assertEqual(caught.exception.reason,'EDGE_LEAKAGE')
