"""CPU-only integration fixtures: no training, model downloads or optimizer step."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebooks.ocr_char import runtime
from notebooks.ocr_char.common import ALPHABET, sha256, write_json
from notebooks.ocr_char.evaluation import reading_order_diagnostic


def config(tmp_path):
    return dict(imgsz=320,batch=2,epochs=3,patience=15,seed=20261101,amp=False,workers=0,
                lr0=.001,lrf=.01,weight_decay=.0005,hsv_v=0.,allow_partial_alphabet=True,
                gpu_budget_hours=.1,local_run=str(tmp_path/'run'),drive_run=str(tmp_path/'drive'),
                confidence=.25,nms_iou=.5,eps=.06,min_samples=2)


def test_gpu_phases_blocked_on_authoring_machine():
    with pytest.raises(ValueError,match='COLAB_ONLY'):
        runtime.colab_only()
    # Test disabled before opening a nonexistent checkpoint, cache or image.
    with pytest.raises(ValueError,match='TEST_DISABLED'):
        runtime.cache_predictions({}, {}, 'absent.pt', 'absent', partition='test')
    with pytest.raises(ValueError,match='TEST_DISABLED'):
        runtime.evaluate_frozen({}, {}, 'absent', 'absent', partition='test')


def test_identity_and_resume_protocol(tmp_path):
    cfg=config(tmp_path); ctx={'manifest_sha256':'a'*64}
    identity=runtime.identity_for(ctx,cfg,'b'*64)
    assert identity==runtime.identity_for(ctx,dict(cfg,drive_run='moved-drive'),'b'*64)
    assert identity!=runtime.identity_for(ctx,dict(cfg,batch=4),'b'*64)
    assert identity!=runtime.identity_for({'manifest_sha256':'c'*64},cfg,'b'*64)
    state=dict(char_schema='ocr-char-resume/1',char_identity=identity,boundary='epoch',epoch=0,
               **{k:{} for k in ('model','ema','optimizer','scheduler','scaler','rng','stopper')})
    runtime.validate_resume(state,identity,3)
    for altered,message in [(dict(state,epoch=2),'RUN_FINISHED'),(dict(state,boundary='batch'),'EPOCH'),
                            (dict(state,char_identity='bad'),'IDENTITY'),(dict(state,optimizer=None),'MISSING')]:
        with pytest.raises(ValueError,match=message):runtime.validate_resume(altered,identity,3)


def test_committed_generation_and_readback_tamper(tmp_path):
    run,drive=tmp_path/'run',tmp_path/'drive'
    (run/'weights').mkdir(parents=True)
    for name,data in [('weights/resume-last.pt',b'full-state'),('weights/selection-best.pt',b'selection'),
                      ('results.csv',b'epoch,fitness\n0,0.2\n'),('run-identity.json',b'{}')]:
        (run/name).write_bytes(data)
    published=runtime.publish_generation(run,drive)
    assert published==runtime.resolve_resume(drive)
    assert sha256(published)==sha256(run/'weights/resume-last.pt')
    assert runtime.publish_generation(run,drive)==published
    (published.parent/'selection-best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='GENERATION_HASH'):runtime.resolve_resume(drive)


def test_state_serialization_and_rng_roundtrip(tmp_path):
    import random
    import numpy as np
    import torch
    runtime.seed_all(17); state=runtime.rng_state()
    first=(random.random(),float(np.random.rand()),torch.rand(2))
    runtime.restore_rng(state)
    second=(random.random(),float(np.random.rand()),torch.rand(2))
    assert first[:2]==second[:2] and torch.equal(first[2],second[2])
    # Build optimizer state without stepping. Preserve full FP32 model, not EMA as live model.
    model=torch.nn.Linear(2,1); ema=copy.deepcopy(model)
    with torch.no_grad():ema.weight.add_(1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.state[model.weight]={'step':torch.tensor(7.),'exp_avg':torch.ones_like(model.weight),
                                  'exp_avg_sq':torch.full_like(model.weight,.123456789)}
    path=tmp_path/'full.pt'
    runtime.save_torch(path,{'model':model,'ema':ema,'optimizer':runtime._cpu_state(optimizer.state_dict()),'rng':state})
    restored=torch.load(path,map_location='cpu',weights_only=False)
    assert torch.equal(restored['model'].weight,model.weight)
    assert not torch.equal(restored['model'].weight,restored['ema'].weight)
    assert restored['optimizer']['state'][0]['exp_avg_sq'].dtype==torch.float32
    assert torch.equal(restored['optimizer']['state'][0]['exp_avg_sq'],optimizer.state[model.weight]['exp_avg_sq'])


def test_native_geometry_rgb_and_tiny_label_retention(tmp_path):
    import torch
    import numpy as np
    from PIL import Image
    from ultralytics.cfg import get_cfg
    image_dir=tmp_path/'images'/'val';label_dir=tmp_path/'labels'/'val'
    image_dir.mkdir(parents=True);label_dir.mkdir(parents=True)
    image=image_dir/'red.png';Image.new('RGB',(128,41),(255,0,0)).save(image)
    # A 0.3px native glyph would be silently dropped by RandomPerspective.
    (label_dir/'red.txt').write_text('13 0.5 0.5 0.00234375 0.00731707317\n',encoding='utf-8')
    row=dict(image='images/val/red.png',image_id='red',image_sha256=sha256(image),width=128,height=41)
    tensor,a=runtime.image_tensor(tmp_path,row,320,'cpu')
    assert tensor.shape==(3,320,320) and tensor.dtype==torch.float32
    assert a==dict(sx=2.5,sy=103/41,left=0,top=108,width=128,height=41)
    assert tensor[:,150,150].tolist()==[1.,0.,0.]
    cfg=config(tmp_path);klass=runtime.make_trainer('identity',cfg,'init',synchronize=False)
    trainer=object.__new__(klass)
    trainer.args=get_cfg(overrides=runtime.train_args(cfg,tmp_path/'data.yaml','no-download.pt'))
    trainer.model=SimpleNamespace(stride=torch.tensor([8,16,32]))
    trainer.data={'nc':34,'names':dict(enumerate(ALPHABET)),'channels':3}
    for mode in ('val','train'):
        dataset=trainer.build_dataset(str(image_dir),mode=mode,batch=2)
        item=dataset[0]
        assert dataset.rect is False
        assert len(item['cls'])==1 and item['cls'][0].item()==13
        assert tuple(item['img'].shape)==(3,320,320)
        assert torch.allclose(item['img'].float()/255,tensor)
        expected=torch.tensor([[.5,(20.5*(103/41)+108)/320,.75/320,(.3*(103/41))/320]])
        assert torch.allclose(item['bboxes'],expected,atol=1e-6)


def test_no_run_auto_increment_and_recipe(tmp_path):
    args=runtime.train_args(config(tmp_path),'data.yaml','pretrained.pt')
    assert args['exist_ok'] is True and args['name']=='run'
    assert args['optimizer']=='AdamW' and args['nbs']==args['batch']
    assert args['agnostic_nms'] is False  # detector AP, distinct from shared OCR NMS
    assert all(args[k]==0 for k in ('mosaic','mixup','cutmix','fliplr','flipud','degrees','translate','scale'))


def test_custom_checkpoint_preserves_live_model_and_earliest_tie(tmp_path,monkeypatch):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    monkeypatch.setattr(DetectionTrainer,'save_model',lambda self:None)
    klass=runtime.make_trainer('identity',config(tmp_path),'initial',synchronize=False)
    trainer=object.__new__(klass)
    trainer.model=torch.nn.Linear(2,1);ema=copy.deepcopy(trainer.model)
    with torch.no_grad():ema.weight.add_(1)
    trainer.ema=SimpleNamespace(ema=ema,updates=5)
    trainer.optimizer=torch.optim.AdamW(trainer.model.parameters())
    trainer.scaler=torch.amp.GradScaler('cuda',enabled=False)
    trainer.scheduler=torch.optim.lr_scheduler.LambdaLR(trainer.optimizer,lambda epoch:1.)
    trainer.stopper=SimpleNamespace(best_epoch=0,best_fitness=.2,patience=15)
    trainer.train_loader=SimpleNamespace(generator=torch.Generator().manual_seed(17))
    trainer.args=SimpleNamespace(epochs=3)
    trainer.char_steps=5;trainer.selection_fitness=float('-inf')
    trainer.fitness=.2;trainer.best_fitness=.2;trainer.epoch=0
    trainer.wdir=tmp_path/'weights';trainer.wdir.mkdir()
    trainer.save_model()
    best_hash=sha256(trainer.wdir/'selection-best.pt')
    state=torch.load(trainer.wdir/'resume-last.pt',map_location='cpu',weights_only=False)
    runtime.validate_resume(state,'identity',3)
    assert torch.equal(state['model'].weight,trainer.model.weight)
    assert not torch.equal(state['model'].weight,state['ema'].weight)
    assert state['loader_generator'] is not None and state['char_steps']==5
    trainer.epoch=1;trainer.save_model()
    assert sha256(trainer.wdir/'selection-best.pt')==best_hash
    assert torch.load(trainer.wdir/'resume-last.pt',weights_only=False)['epoch']==1
    trainer.fitness=.3;trainer.save_model()
    assert sha256(trainer.wdir/'selection-best.pt')!=best_hash


def test_resume_restores_live_model_scheduler_stopper_and_rng(tmp_path,monkeypatch):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    # Stock setup is replaced with a fixture; no dataloader iteration or updates.
    monkeypatch.setattr(DetectionTrainer,'_setup_train',lambda self:None)
    live=torch.nn.Linear(2,1)
    state={'model':copy.deepcopy(live),'scheduler':{'last_epoch':1},
           'stopper':{'best_epoch':1,'best_fitness':.3},'char_steps':8,'selection_fitness':.3,
           'rng':runtime.rng_state(),'loader_generator':torch.Generator().manual_seed(99).get_state()}
    klass=runtime.make_trainer('identity',config(tmp_path),'initial',state,synchronize=False)
    trainer=object.__new__(klass)
    trainer.model=copy.deepcopy(live)
    with torch.no_grad():trainer.model.weight.zero_()
    restored_scheduler={};reset=[]
    trainer.scheduler=SimpleNamespace(load_state_dict=lambda s:restored_scheduler.update(s))
    trainer.stopper=SimpleNamespace(best_epoch=0,best_fitness=0.)
    trainer.train_loader=SimpleNamespace(generator=torch.Generator(),reset=lambda:reset.append(True))
    trainer._setup_train()
    assert torch.equal(trainer.model.weight,live.weight)
    assert restored_scheduler['last_epoch']==1 and trainer.stopper.best_epoch==1
    assert trainer.char_steps==8 and trainer.selection_fitness==.3
    assert torch.equal(trainer.train_loader.generator.get_state(),state['loader_generator'])
    assert reset==[True]


def test_reading_order_coverage_and_class_independence():
    chars=[dict(char_id=str(i),reading_index=i,bbox_xyxy_native=[i*10,0,i*10+4,8]) for i in range(3)]
    row=dict(annotation_status='accepted',characters=chars)
    detections=[dict(detection_id='p'+str(i),character='wrong',bbox_xyxy_native=c['bbox_xyxy_native']) for i,c in enumerate(chars)]
    order=['p0','p1','p2']
    result=reading_order_diagnostic(row,detections,order)
    assert result['strict_correct'] and result['conditional_pairwise_accuracy']==1.
    wrong=reading_order_diagnostic(row,detections,order[::-1])
    assert not wrong['strict_correct'] and wrong['conditional_pairwise_accuracy']==0.
    missing=reading_order_diagnostic(row,detections[:2],order[:2])
    assert not missing['strict_correct'] and missing['missed_gt']==1
    assert missing['conditional_pairwise_accuracy']==1.
    assert reading_order_diagnostic(dict(row,annotation_status='draft'),detections,order) is None


def test_frozen_cache_provenance_and_failed_images(tmp_path,monkeypatch):
    folder=tmp_path/'cache';folder.mkdir()
    write_json(folder/'frozen-boxes.json',{'x':[]})
    receipt={'manifest_sha256':'manifest','cache_sha256':sha256(folder/'frozen-boxes.json'),
             'checkpoint_sha256':'checkpoint','inference_errors':{'x':'failed'},'timing':{}}
    write_json(folder/'cache-receipt.json',receipt)
    ctx=dict(root=tmp_path,manifest_sha256='manifest',ocr_validation=[dict(image_id='x',text='12',height=100)])
    from notebooks.ocr_char import evaluation
    monkeypatch.setattr(evaluation,'_case_overlays',lambda *a,**k:[])
    summary=runtime.evaluate_frozen(ctx,config(tmp_path),folder,tmp_path/'evaluation')
    assert summary['arms']['C2']['total']==1
    assert summary['arms']['C2']['cer']==1.
    assert summary['arms']['C2']['inference_error_count']==1
    assert summary['arms']['C2']['reading_order']['support']==0
    (folder/'frozen-boxes.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='CACHE_HASH_CHANGED'):
        runtime.evaluate_frozen(ctx,config(tmp_path),folder,tmp_path/'evaluation2')


def test_parseq_import_requires_same_cohort_and_gt(tmp_path):
    csv=tmp_path/'parseq.csv';csv.write_text('image_id,ground_truth,prediction\nx,DĐ,DĐ\n',encoding='utf-8')
    ctx=dict(ocr_validation=[dict(image_id='x',text='DĐ')],manifest_sha256='manifest')
    result=runtime.compare_parseq_csv(ctx,csv,tmp_path/'evaluation')
    assert result['exact_accuracy']==1 and result['cer']==0
    assert result['latency']=='NOT_MEASURED_BY_IMPORT'
    csv.write_text('image_id,ground_truth,prediction\nx,DD,DĐ\n',encoding='utf-8')
    with pytest.raises(ValueError,match='GT_VERSION'):
        runtime.compare_parseq_csv(ctx,csv,tmp_path/'other')
