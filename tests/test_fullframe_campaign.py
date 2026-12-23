"""Fixed operating-point metrics and split/review guards, without model downloads."""
import io,json,tempfile,unittest,threading,zipfile
from pathlib import Path
from PIL import Image
from scripts.fullframe_campaign import match_predictions,score_cases,partition_groups,FullFrameStore,intake_decision,evaluate,fullframe_handler_for

class FullFrameTests(unittest.TestCase):
    def fixture(self,root,partitions=('validation','validation','train')):
        store=FullFrameStore(root);rows=[];members={}
        for i,part in enumerate(partitions):
            buf=io.BytesIO();Image.new('RGB',(30,20),['blue','red','green'][i]).save(buf,format='PNG')
            row=store.import_bytes(f'{i}.png',buf.getvalue());rows.append(row)
            members[row['image_id']]=dict(group_id=f'scene{i}',partition=part,screen_status='clear')
        (Path(root)/'review-policy.json').write_text(json.dumps(dict(members=members)),encoding='utf-8')
        store=FullFrameStore(root)
        return store,rows

    def approve(self,store,row,boxes):
        m=store.policy()['members'][row['image_id']]
        return store.submit(dict(image_id=row['image_id'],revision=0,status='approved' if boxes else 'negative',boxes=boxes,
            group_id=m['group_id'],partition=m['partition'],reviewer='fixture',real_confirmed=True,
            all_instances_confirmed=True,group_confirmed=True))

    def cache(self,rows):
        models={'initial':'a'*64,'finetuned_best':'b'*64};pred={}
        for i,row in enumerate(rows):
            pred[row['image_id']]={}
            for model,sha in models.items():
                boxes=[dict(box=[1,1,8,8],confidence=.36)] if i==0 else []
                if model=='initial':boxes+=[dict(box=[20,10,25,15],confidence=.8)]
                pred[row['image_id']][model]={'standard640':dict(image_sha256=row['image_sha256'],checkpoint_sha256=sha,boxes=boxes)}
        return dict(models=models,profiles=['standard640'],predictions=pred,confidence_floor=.01,nms_iou=.7)

    def test_duplicate_predictions_are_false_positives(self):
        r=match_predictions([[10,10,30,30]], [{'box':[10,10,30,30],'confidence':.9},{'box':[10,10,30,30],'confidence':.8}],.25,.5)
        self.assertEqual((r['tp'],r['fp'],r['fn']),(1,1,0))

    def test_missing_plate_and_background_false_positive(self):
        r=score_cases([{'image_id':'a','gt':[[1,1,8,8]],'predictions':[]},
                       {'image_id':'b','gt':[],'predictions':[{'box':[1,1,8,8],'confidence':.3}]}],.25,.5)
        self.assertEqual((r['tp'],r['fp'],r['fn']),(0,1,1))
        self.assertEqual(r['recall'],0);self.assertEqual(r['precision'],0)

    def test_confidence_fixed_not_best_f1(self):
        cases=[{'image_id':'a','gt':[[1,1,8,8]],'predictions':[{'box':[1,1,8,8],'confidence':.36}]}]
        self.assertEqual(score_cases(cases,.25,.5)['tp'],1)
        self.assertEqual(score_cases(cases,.4,.5)['fn'],1)
        self.assertEqual(score_cases(cases,.4,.5)['confidence'],.4)

    def test_two_gt_cannot_share_prediction(self):
        r=match_predictions([[0,0,10,10],[0,0,10,10]],[{'box':[0,0,10,10],'confidence':.9}],.25,.5)
        self.assertEqual((r['tp'],r['fn']),(1,1))

    def test_match_highest_iou_unmatched(self):
        r=match_predictions([[0,0,10,10],[6,0,16,10]],
             [{'box':[5,0,15,10],'confidence':.9},{'box':[0,0,10,10],'confidence':.8}],.25,.5)
        self.assertEqual((r['tp'],r['fn']),(2,0))

    def test_empty_precision_and_recall_are_undefined(self):
        r=score_cases([{'image_id':'n','gt':[],'predictions':[]}],.25,.5)
        self.assertIsNone(r['precision']);self.assertIsNone(r['recall'])

    def test_invalid_and_nonfinite_predictions_rejected(self):
        for box in [[1,1,1,4],[1,1,float('nan'),4]]:
            with self.assertRaises(ValueError):match_predictions([], [{'box':box,'confidence':.8}],.25,.5)
        with self.assertRaises(ValueError):match_predictions([], [{'box':[1,1,2,2],'confidence':float('nan')}],.25,.5)

    def test_repeated_case_id_rejected(self):
        with self.assertRaises(ValueError):score_cases([{'image_id':'a','gt':[],'predictions':[]}]*2,.25,.5)

    def test_groups_deterministic_and_seen_scenes_train_only(self):
        groups=['g'+str(i) for i in range(20)]
        a=partition_groups(groups,{'g0','g1'})
        self.assertEqual(a,partition_groups(list(reversed(groups)),{'g0','g1'}))
        self.assertEqual(a['g0'],'train');self.assertEqual(a['g1'],'train')
        self.assertGreater(sum(v=='validation' for v in a.values()),0)

    def test_seen_train_is_not_a_new_addition_and_held_splits_are_blocked(self):
        self.assertEqual(intake_decision([{'partition':'train'}],[])['status'],'already_train')
        self.assertEqual(intake_decision([{'partition':'test'}],[])['status'],'held_split_conflict')
        self.assertEqual(intake_decision([], [{'partition':'validation','distance':10}])['status'],'held_split_conflict')
        self.assertEqual(intake_decision([], [{'partition':'train','distance':4}])['status'],'train_related')
        self.assertEqual(intake_decision([], [])['status'],'clear')

    def test_no_ground_truth_means_no_reported_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Chưa có nhãn'):
                evaluate(FullFrameStore(d),{},Path(d)/'metrics')

    def test_evaluation_uses_only_held_scenes_and_fixed_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d)
            for i,row in enumerate(rows):self.approve(store,row,[[1,1,8,8]] if i!=1 else [])
            r=evaluate(store,self.cache(rows),Path(d)/'metrics')
            self.assertEqual(r['reviewed_images'],2);self.assertTrue(r['coverage_complete'])
            old=next(x for x in r['reports'] if x['model']=='initial' and x['confidence']==.25)
            new=next(x for x in r['reports'] if x['model']=='finetuned_best' and x['confidence']==.25)
            self.assertEqual((old['tp'],old['fp'],old['fn']),(1,2,0))
            self.assertEqual((new['tp'],new['fp'],new['fn']),(1,0,0))
            high=next(x for x in r['reports'] if x['model']=='finetuned_best' and x['confidence']==.4)
            self.assertEqual(high['fn'],1)

    def test_incomplete_validation_is_explicitly_partial(self):
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d);self.approve(store,rows[0],[[1,1,8,8]])
            r=evaluate(store,self.cache(rows),Path(d)/'metrics')
            self.assertFalse(r['coverage_complete']);self.assertEqual(len(r['pending_images']),1)

    def test_wrong_image_checkpoint_and_cache_operating_point_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d);self.approve(store,rows[0],[[1,1,8,8]])
            for key in ['image_sha256','checkpoint_sha256']:
                cache=self.cache(rows);cache['predictions'][rows[0]['image_id']]['initial']['standard640'][key]='0'*64
                with self.assertRaisesRegex(ValueError,'hash drift'):evaluate(store,cache,Path(d)/'metrics')
            cache=self.cache(rows);cache['confidence_floor']=.3
            with self.assertRaisesRegex(ValueError,'operating point'):evaluate(store,cache,Path(d)/'metrics')

    def test_export_only_complete_reviewed_train_scene_not_validation(self):
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d,('train','train','validation'))
            self.approve(store,rows[0],[[1,1,8,8]]);self.approve(store,rows[2],[[1,1,8,8]])
            result=store.export();self.assertEqual(result['image_count'],1);self.assertEqual(result['validation_images_exported'],0)
            with zipfile.ZipFile(result['zip']) as z:
                self.assertTrue(any(rows[0]['image_id'] in n for n in z.namelist()))
                self.assertFalse(any(rows[2]['image_id'] in n for n in z.namelist()))

    def test_new_crop_blocks_partial_scene_export(self):
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d,('train','validation','validation'));self.approve(store,rows[0],[[1,1,8,8]])
            child=store.crop(rows[0]['image_id'],[15,5,29,19])
            self.assertEqual(store.policy()['members'][child['image_id']]['partition'],'train')
            with self.assertRaisesRegex(ValueError,'Chưa có nhóm train'):store.export()

    def test_http_evaluation_without_labels_and_foreign_origin_are_blocked(self):
        from http.server import ThreadingHTTPServer
        from urllib.request import Request,urlopen
        from urllib.error import HTTPError
        with tempfile.TemporaryDirectory() as d:
            store,rows=self.fixture(d);(Path(d)/'predictions.json').write_text(json.dumps(self.cache(rows)))
            server=ThreadingHTTPServer(('127.0.0.1',0),fullframe_handler_for(store));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                base=f'http://127.0.0.1:{server.server_port}'
                for origin,expected in [(None,400),('https://attacker.example',403)]:
                    headers={'Content-Type':'application/json'}
                    if origin:headers['Origin']=origin
                    request=Request(base+'/api/evaluate',data=b'{}',headers=headers)
                    with self.assertRaises(HTTPError) as e:urlopen(request,timeout=5)
                    self.assertEqual(e.exception.code,expected)
            finally:server.shutdown();server.server_close();thread.join()

    def test_corpus_not_auto_approved_and_split_locked(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);store=FullFrameStore(root)
            buf=io.BytesIO();Image.new('RGB',(30,20),'blue').save(buf,format='PNG')
            row=store.import_bytes('fixture.png',buf.getvalue())
            self.assertEqual(store.decisions,{})
            policy={'schema':'fullframe-policy/1','members':{row['image_id']:{'group_id':'scene','partition':'validation','screen_status':'clear'}}}
            (root/'review-policy.json').write_text(json.dumps(policy),encoding='utf-8')
            store=FullFrameStore(root)
            payload=dict(image_id=row['image_id'],revision=0,status='approved',boxes=[[1,1,8,8]],reviewer='Fixture',
                         group_id='scene',partition='train',real_confirmed=True,all_instances_confirmed=True,group_confirmed=True)
            with self.assertRaisesRegex(ValueError,'tập|partition'):store.submit(payload)
            payload['partition']='validation';store.submit(payload)
            self.assertEqual(store.decisions[row['image_id']]['status'],'approved')

    def test_unindexed_upload_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as d:
            store=FullFrameStore(d);buf=io.BytesIO();Image.new('RGB',(30,20)).save(buf,format='PNG')
            row=store.import_bytes('new.png',buf.getvalue())
            with self.assertRaisesRegex(ValueError,'kiểm trùng'):
                store.submit(dict(image_id=row['image_id'],status='approved',revision=0))

    def test_source_or_group_changes_cannot_hide_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);store=FullFrameStore(root);buf=io.BytesIO();Image.new('RGB',(30,20)).save(buf,format='PNG')
            row=store.import_bytes('fixture.png',buf.getvalue())
            (root/'review-policy.json').write_text(json.dumps({'schema':'fullframe-policy/1','members':{
                row['image_id']:{'group_id':'scene','partition':'train','screen_status':'clear'}}}),encoding='utf-8')
            store=FullFrameStore(root)
            with self.assertRaisesRegex(ValueError,'cảnh|group'):
                store.submit(dict(image_id=row['image_id'],status='approved',revision=0,group_id='other',partition='train'))

if __name__=='__main__':unittest.main(verbosity=2)
