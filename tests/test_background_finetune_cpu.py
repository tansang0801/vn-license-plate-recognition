"""CPU fixtures: no model download, trainer.train or optimizer.step."""
import sys,json,hashlib,tempfile,unittest,zipfile,ast
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'notebooks/background_finetune'))
import colab_background_finetune as pr

class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=PROJECT/'artifacts/background-finetune-20261023-v001',prefix='cpu-')
        cls.root=Path('D:/TLCN/derived/vnlp-bdd-background/20261023-v001')
        cls.cfg=dict(cohort='merged',model='yolo11n.pt',imgsz=640,epochs=20,batch=8,nbs=8,patience=5,seed=20261007,
            workers=0,device='cpu',run_id='cpu-fixture-no-training',run_root=str(Path(cls.tmp.name)/'runs'),
            lr0=.001,lrf=.1,warmup_epochs=1.,supplement_repeat=1,augmentation_profile='B',geometry_augmentation=pr.geometry.DEFAULT.copy())
        cls.ctx=pr.prepare_context(cls.root,Path(cls.tmp.name)/'work',cls.cfg)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_membership_and_holdout_disjoint(self):
        c=self.ctx;self.assertEqual((len(c['rows']['train']),len(c['rows']['validation']),len(c['background_holdout_rows'])),(30585,3723,109))
        self.assertEqual(len(c['negative_ids']),544)
        self.assertFalse({r['group_id'] for r in c['rows']['train']}&{r['group_id'] for r in c['background_holdout_rows']})
        self.assertEqual(len(c['supplement_rows']),208)

    def test_negative_target_tensor_and_reproducibility(self):
        r=self.ctx['background_train_rows'][0];a=pr.sample_row(self.ctx,r,epoch=2);b=pr.sample_row(self.ctx,r,epoch=2)
        self.assertEqual(a['target']['boxes_xywh_normalized'].shape,(0,4))
        self.assertEqual(a['image'].shape,(3,640,640));self.assertEqual(a['image'].dtype,np.float32)
        self.assertTrue(np.array_equal(a['image'],b['image']))
        self.assertTrue(np.isfinite(a['image']).all());self.assertGreaterEqual(a['image'].min(),0);self.assertLessEqual(a['image'].max(),1)

    def test_all_negative_loader(self):
        rows=self.ctx['background_train_rows'][:2];small=dict(self.ctx,rows=dict(self.ctx['rows'],train=rows))
        b=next(iter(pr.make_loader(small,'train',2,0)))
        self.assertEqual(b['bboxes'].shape,(0,4));self.assertEqual(b['cls'].shape,(0,1));self.assertEqual(b['img'].shape,(2,3,640,640))

    def test_mixed_loader_keeps_positive_labels(self):
        rows=self.ctx['rows']['train'][:1]+self.ctx['background_train_rows'][:1]
        small=dict(self.ctx,rows=dict(self.ctx['rows'],train=rows));b=next(iter(pr.make_loader(small,'train',2,0)))
        self.assertGreater(len(b['bboxes']),0);self.assertEqual(len(b['bboxes']),len(pr.base.label_boxes(self.ctx,rows[0])))
        self.assertEqual(len(torch.unique(b['batch_idx'])),1)

    def test_holdout_is_identity_across_epochs(self):
        r=self.ctx['background_holdout_rows'][0]
        a=pr.sample_background(self.ctx,r,epoch=0);b=pr.sample_background(self.ctx,r,epoch=99)
        self.assertTrue(np.array_equal(a['image'],b['image']));self.assertFalse(a['geometry_audit']['applied']);self.assertFalse(a['augmentation']['applied'])

    def test_augmented_empty_targets_with_forced_geometry(self):
        config=deepcopy(self.cfg);config['geometry_augmentation']['probability']=1.
        a=pr.sample_row(dict(self.ctx,config=config),self.ctx['background_train_rows'][0],epoch=1)
        self.assertTrue(a['geometry_audit']['applied']);self.assertEqual(a['geometry_audit']['dropped_bbox_count'],0)
        self.assertEqual(a['target']['boxes_xyxy'].shape,(0,4))

    def test_test_guard_before_filesystem(self):
        with patch.object(Path,'resolve',side_effect=AssertionError('filesystem touched')):
            with self.assertRaises(ValueError):pr.sample_row(self.ctx,{'partition':'test','dataset':'bdd_ai_background'})
            with self.assertRaises(ValueError):pr.background_path(self.ctx,{'partition':'test'},'image')
        with self.assertRaises(ValueError):pr.make_loader(self.ctx,'test',1,0)

    def test_unlisted_background_rejected(self):
        r=dict(self.ctx['background_train_rows'][0],image_id='unknown')
        with self.assertRaisesRegex(ValueError,'ALLOWLIST'):pr.sample_row(self.ctx,r)

    def test_positive_empty_label_rejected(self):
        root=Path(self.tmp.name)/'bad-positive';path=root/'benchmark_dataset/labels/train/positive.txt'
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
        r=dict(self.ctx['rows']['train'][0],label='benchmark_dataset/labels/train/positive.txt',label_sha256=hashlib.sha256(b'').hexdigest())
        with patch.object(pr.base,'attach_adapter',return_value=(None,lambda root,rel,digest:(root/rel).read_bytes(),None)):
            with self.assertRaises(ValueError):pr.base.label_boxes(dict(self.ctx,root=root),r)

    def test_forged_nonempty_negative_label_rejected(self):
        root=Path(self.tmp.name)/'bad-negative';r=dict(self.ctx['background_train_rows'][0]);p=root/r['label'];p.parent.mkdir(parents=True,exist_ok=True);p.write_text('0 .5 .5 .2 .2')
        with self.assertRaisesRegex(ValueError,'LABEL_HASH'):pr.base.label_boxes(dict(self.ctx,root=root),r)

    def test_normalization_not_reapplied(self):
        b={'img':torch.ones(2,3,640,640,dtype=torch.float32)*.5};out=pr.normalized_batch(b,torch.device('cpu'))
        self.assertTrue(torch.equal(out['img'],b['img']))
        with self.assertRaises(ValueError):pr.normalized_batch({'img':torch.ones(1,3,640,640,dtype=torch.uint8)},torch.device('cpu'))

    def test_actual_ultralytics_loss_with_empty_targets(self):
        from ultralytics.utils.loss import v8DetectionLoss
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.p=torch.nn.Parameter(torch.zeros(1));self.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
                self.model=[SimpleNamespace(stride=torch.tensor([8.,16.,32.]),nc=1,reg_max=16)]
        criterion=v8DetectionLoss(Tiny());logits=[torch.zeros(2,65,s,s,requires_grad=True) for s in [4,2,1]]
        target={'batch_idx':torch.empty(0,dtype=torch.int64),'cls':torch.empty(0,1),'bboxes':torch.empty(0,4)}
        loss,items=criterion(logits,target)
        self.assertTrue(torch.isfinite(loss).all());self.assertGreater(items[1].item(),0)
        self.assertEqual(items[0].item(),0);self.assertEqual(items[2].item(),0)
        loss.sum().backward();self.assertTrue(all(torch.isfinite(x.grad).all() for x in logits));self.assertGreater(sum(x.grad.abs().sum().item() for x in logits),0)

    def test_notebook_smoke_from_real_checkpoint_without_optimizer_updates(self):
        # Execute the delivered smoke loop, including its argument setup, on CPU.
        # Keep the real 640px mixed/all-background batches; bypass only GPU/NMS gates.
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        notebook=json.loads((PROJECT/'notebooks/train_yolo11n_background_finetune.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'SMOKE_REPORT=[]' in ''.join(c['source']))
        tree=ast.parse(source)
        loop=next(n for n in tree.body if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple))
        scope=dict(YOLO=YOLO,get_cfg=get_cfg,torch=torch,pr=pr,CTX=self.ctx,
                   PRETRAINED=Path('D:/app/models/detection/best.pt'),device=torch.device('cpu'),SMOKE_REPORT=[])
        before=pr.sha256(scope['PRETRAINED']);threads=torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with patch.object(torch.optim.Optimizer,'step',side_effect=AssertionError('optimizer update in smoke')):
                exec(compile(ast.Module(body=[loop],type_ignores=[]),'<notebook-smoke-loop>','exec'),scope)
        finally:torch.set_num_threads(threads)
        self.assertEqual([r['batch'] for r in scope['SMOKE_REPORT']],['mixed','all_background'])
        self.assertGreater(scope['SMOKE_REPORT'][0]['targets'],0)
        self.assertEqual(scope['SMOKE_REPORT'][1]['targets'],0)
        self.assertTrue(all(r['optimizer_updates']==0 and np.isfinite(r['loss']) for r in scope['SMOKE_REPORT']))
        self.assertEqual(pr.sha256(scope['PRETRAINED']),before)

    def test_changed_fingerprint_fails_resume(self):
        with self.assertRaises(ValueError):pr.check_resume_fingerprint({'dataset':'old'},{'dataset':'new'})

    def test_notebook_background_evaluation_with_real_nms_and_holdout(self):
        notebook=json.loads((PROJECT/'notebooks/train_yolo11n_background_finetune.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'validation-comparison.json' in ''.join(c['source']))
        # Execute only the evaluation compatibility prefix, never the train/validation cell.
        from ultralytics.utils import ops
        sentinel=object();prior=getattr(ops,'non_max_suppression',sentinel)
        threads=torch.get_num_threads();checkpoint=Path('D:/app/models/detection/best.pt')
        before=pr.source_hashes();checkpoint_sha=pr.sha256(checkpoint)
        try:
            torch.set_num_threads(2)
            exec(source.split('RUN_EVALUATION=',1)[0],{})
            out=Path(self.tmp.name)/'background-real-nms'
            result=pr.evaluate_backgrounds(self.ctx,checkpoint,out,device='cpu')
            self.assertEqual(result['images'],109)
            predictions=json.loads((out/'background-predictions.json').read_text())
            self.assertEqual({r['image_id'] for r in predictions},{r['image_id'] for r in self.ctx['background_holdout_rows']})
            for threshold,metric in result['thresholds'].items():
                count=sum(sum(v>=float(threshold) for v in row['scores']) for row in predictions)
                self.assertEqual(count,metric['false_positive_boxes'])
                self.assertAlmostEqual(metric['fp_per_image'],count/109)
            self.assertEqual(pr.source_hashes(),before)
            self.assertEqual(pr.sha256(checkpoint),checkpoint_sha)
        finally:
            torch.set_num_threads(threads)
            if prior is sentinel:
                if hasattr(ops,'non_max_suppression'):del ops.non_max_suppression
            else:ops.non_max_suppression=prior

    def test_missing_archive_fails_actionably(self):
        with self.assertRaisesRegex(ValueError,'ARCHIVE_NOT_FOUND'):pr.stage(Path(self.tmp.name)/'none.zip',Path(self.tmp.name)/'d',Path(self.tmp.name)/'l.zip')

    def test_known_bad_positive_excluded_and_validation_unchanged(self):
        import csv
        self.assertFalse(any('ace47905dc39f4de45f9364849fd6d25' in r['image_id'] for r in self.ctx['all_rows']))
        parent=Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002-verified/master_split.csv')
        with parent.open(encoding='utf-8-sig') as stream:old=[r for r in csv.DictReader(stream) if r['partition']=='validation']
        self.assertEqual(old,self.ctx['rows']['validation'])

    def test_holdout_path_traversal_rejected(self):
        r=dict(self.ctx['background_holdout_rows'][0],image='background_holdout/images/../../escape.png')
        with self.assertRaises(ValueError):pr.background_path(self.ctx,r,'image')

    def test_resume_fixture_preserves_fp32_and_commits_readback(self):
        from ultralytics.utils.torch_utils import ModelEMA,EarlyStopping
        root=Path(self.tmp.name)/'resume-fixture';root.mkdir()
        Trainer=pr.make_trainer(self.ctx);t=object.__new__(Trainer)
        t.model=torch.nn.Linear(3,2);t.optimizer=torch.optim.SGD(t.model.parameters(),lr=.001,momentum=.937)
        for p in t.model.parameters():t.optimizer.state[p]['momentum_buffer']=torch.full_like(p,1.234567)
        t.scheduler=torch.optim.lr_scheduler.LambdaLR(t.optimizer,lambda epoch:1.)
        t.scaler=torch.amp.GradScaler('cuda',enabled=False);t.ema=ModelEMA(t.model);t.ema.updates=3
        t.stopper=EarlyStopping(patience=5);t.epoch=0;t.global_step=3;t.best_fitness=.75;t.fitness=.75;t.metrics={'fixture':0.}
        t.args=SimpleNamespace(close_mosaic=0,model='fixture.pt');t.wdir=root/'weights';t.save_dir=root;t.last=t.wdir/'last.pt';t.best=t.wdir/'best.pt'
        t.read_results_csv=lambda:{'epoch':[1]};t._aug_counts=dict(seen_images=6,optimizer_updates=3,background_seen=2);t._aug_examples=[]
        t._lr_min=[.001];t._lr_max=[.001]
        pr.json_write(root/'run-fingerprint.json',{'fixture_only':True});(root/'results.csv').write_text('epoch,loss\n1,0\n')
        t.save_model()
        ckpt=torch.load(t.wdir/'resume-last.pt',map_location='cpu',weights_only=False)
        self.assertTrue(all(v.dtype==torch.float32 for v in ckpt['training_model_state'].values()))
        self.assertTrue(all(s['momentum_buffer'].dtype==torch.float32 for s in ckpt['optimizer']['state'].values()))
        self.assertEqual(ckpt['global_step'],3);self.assertEqual(ckpt['sampler']['next_epoch'],1)
        self.assertTrue(pr.state_equal(ckpt['scheduler'],t.scheduler.state_dict()))
        drive=Path(self.tmp.name)/'fixture-drive';pr.sync_run(root,drive,preserve_resume=True)
        resume=pr.latest_resume(drive);self.assertEqual(pr.sha256(resume),pr.sha256(t.wdir/'resume-last.pt'))
        resume.write_bytes(b'corrupted-fixture-only')
        with self.assertRaises(ValueError):pr.latest_resume(drive)

    def test_completed_run_cannot_resume(self):
        root=Path(self.tmp.name)/'completed';root.mkdir();pr.json_write(root/'training-status.json',{'status':'completed'})
        with self.assertRaisesRegex(ValueError,'RUN_COMPLETED'):pr.latest_resume(root)

if __name__=='__main__':unittest.main(verbosity=2)
