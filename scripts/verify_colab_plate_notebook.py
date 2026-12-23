"""Local evidence, not a Colab/GPU/full training claim."""
from __future__ import annotations
import ast
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'notebooks'))
sys.path.insert(0,str(PROJECT))
import nbformat
import numpy as np
import torch
from ultralytics.utils import SETTINGS
from ultralytics.utils.ops import scale_boxes
import colab_plate_runtime as pr

DATA=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
OUT=PROJECT/'artifacts/colab-detection-20261008'
QA=PROJECT/'artifacts/merged-label-check-20261008-v001'

def main(reuse_audit=False):
    torch.set_num_threads(2)
    for key in ('wandb','mlflow','comet','clearml','neptune','tensorboard','dvc','sync','hub'):
        if key in SETTINGS: SETTINGS.update({key:False})
    cfg={'cohort':'merged','model':'yolo11n.pt','imgsz':640,'epochs':50,'batch':2,
         'patience':10,'seed':20261007,'workers':0,'device':'cpu',
         'run_root':str(OUT/'local-runs'),'run_id':'setup-only'}
    OUT.mkdir(parents=True,exist_ok=True)
    nb=nbformat.read(PROJECT/'notebooks/train_vnlp_archive9_colab.ipynb',as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code': ast.parse(cell.source)
    embedded=next(c.source for c in nb.cells if c.cell_type=='code' and 'HELPER_SOURCE =' in c.source)
    tree=ast.parse(embedded)
    value=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HELPER_SOURCE' for t in n.targets))
    assert value==(PROJECT/'notebooks/colab_plate_runtime.py').read_text(encoding='utf-8')
    # Execute the exact config cell independently: training must remain off.
    globals_config={}
    exec(next(c.source for c in nb.cells if c.cell_type=='code' and 'RUN_TRAINING = False' in c.source),globals_config)
    assert globals_config['RUN_TRAINING'] is False
    ctx=pr.prepare_context(DATA,OUT/'input-check',cfg,qa_root=QA)
    if reuse_audit:
        audit=json.loads((ctx['work']/'input-audit.json').read_text())
        assert audit['full_image_hash'] and audit['image_hashes']==33665 and audit['bbox_count']==33800
    else:
        audit=pr.audit_inputs(ctx,full_hash=True)
    baseline=pr.prepare_context(DATA,OUT/'baseline-check',{**cfg,'cohort':'vnlp_only'},qa_root=QA)
    assert len(baseline['rows']['train'])==29784
    assert [r['image_id'] for r in ctx['rows']['validation']]==[r['image_id'] for r in baseline['rows']['validation']]
    contaminated=deepcopy(ctx['all_rows'])
    contaminated[0]['group_id']=next(r['group_id'] for r in contaminated if r['partition']=='validation')
    try: pr.validate_membership(contaminated)
    except ValueError as e: assert 'group_id' in str(e)
    else: raise AssertionError('Group leakage was accepted')
    load_sample,_,inverse_boxes=pr.attach_adapter(DATA)
    evidence=[]
    for partition in ('train','validation'):
        ds=pr.PlateDataset(ctx,partition)
        for epoch in (0,3):
            ds.set_epoch(epoch);actual=ds[0]
            reference=load_sample(DATA,ds.rows[0],task='detection',augmentation='detector_s8' if partition=='train' else 'identity',seed=cfg['seed'],epoch=epoch,draw=0)
            assert np.array_equal(actual['img'].numpy(),reference['image'])
            np.testing.assert_allclose(actual['bboxes'].numpy(),reference['target']['boxes_xywh_normalized'],rtol=1e-6,atol=1e-7)
            back=inverse_boxes(reference['target']['boxes_xyxy'],reference['affine'])
            np.testing.assert_allclose(back,reference['target']['source_boxes_xyxy'],atol=1e-6)
            native_back=scale_boxes((640,640),torch.tensor(reference['target']['boxes_xyxy']),tuple(reference['affine']['source_shape']),ratio_pad=actual['ratio_pad'])
            np.testing.assert_allclose(native_back.numpy(),reference['target']['source_boxes_xyxy'],atol=1e-6)
        evidence.append({'partition':partition,'adapter_tensor_exact':True,'inverse_geometry_max_px':float(np.abs(back-reference['target']['source_boxes_xyxy']).max())})
    fixture={**ctx,'rows':{p:rr[:2] for p,rr in ctx['rows'].items()}}
    worker_loader=pr.make_loader(fixture,'train',1,workers=1)
    for epoch in (3,4):
        worker_loader.sampler.set_epoch(epoch)
        for batch in worker_loader:
            row=next(r for r in fixture['rows']['train'] if str(pr.payload_path(DATA,r,'image'))==batch['im_file'][0])
            expected=load_sample(DATA,row,task='detection',augmentation='detector_s8',seed=cfg['seed'],epoch=epoch,draw=0)
            assert np.array_equal(batch['img'][0].numpy(),expected['image'])
    Trainer=pr.make_trainer(fixture)
    pretrained=OUT/'official_assets/yolo11n.pt'
    assert pr.sha256(pretrained)==json.loads((pretrained.with_name(pretrained.name+'.json')).read_text())['sha256']
    args=pr.training_args(fixture,pretrained)
    args['plots']=False
    trainer=Trainer(overrides=args)
    trainer._setup_train()
    assert not trainer.amp and trainer.data['names']=={0:'plate'} and 'test' not in trainer.data
    trainer.epoch=3;trainer.run_callbacks('on_train_epoch_start')
    assert trainer.train_loader.dataset.epoch==3
    batch=next(iter(trainer.train_loader))
    reference=batch['img'].clone()
    prepared=trainer.preprocess_batch(batch)
    assert torch.equal(reference,prepared['img'])
    weights_before={k:v.clone() for k,v in trainer.model.named_parameters()}
    trainer.model.train()
    with torch.no_grad():
        loss,loss_items=trainer.model(prepared)
    assert torch.isfinite(loss).all() and torch.isfinite(loss_items).all()
    trainer.loss_items=loss_items
    assert all(torch.equal(v,weights_before[k]) for k,v in trainer.model.named_parameters())
    trainer.validator.device=torch.device('cpu')
    val_batch=next(iter(trainer.test_loader))
    val_ref=val_batch['img'].clone()
    val_prepared=trainer.validator.preprocess(val_batch)
    assert torch.equal(val_ref,val_prepared['img'])
    # Actual validation loop on a 2-image fixture, never publish its mAP as benchmark.
    actual_metrics=trainer.validator(trainer=trainer)
    assert 'metrics/mAP50(B)' in actual_metrics
    # Explicit test fixture, not a trained checkpoint or benchmark.
    ckpt_path=OUT/'fixtures/resume-check-fixture.pt'
    ckpt_path.parent.mkdir(exist_ok=True)
    old_args=vars(trainer.args).copy()
    old_args.update(data='/content/previous_session/train-val.yaml',project='/content/previous_session/runs',
                    save_dir='/content/previous_session/runs/stale',name='stale')
    torch.save({'epoch':0,'best_fitness':0.0,'model':None,'ema':deepcopy(trainer.ema.ema).half(),
                'updates':0,'optimizer':trainer.optimizer.state_dict(),'train_args':old_args,
                'fixture_only':True,'optimizer_steps':0},ckpt_path)
    resume_args=pr.training_args(fixture,pretrained)
    resume_args.update(model=str(ckpt_path),resume=str(ckpt_path),plots=False)
    resumed=Trainer(overrides=resume_args)
    assert resumed.args.data==str(ctx['yaml'])
    assert resumed.save_dir==Path(cfg['run_root'])/cfg['run_id']
    resumed._setup_train()
    assert resumed.start_epoch==1 and not resumed.amp
    Validator=pr.make_validator(fixture)
    standalone=Validator(args={'data':str(ctx['yaml']),'split':'val','imgsz':640,'batch':2,
                               'device':'cpu','workers':0,'half':False,'augment':False,'plots':False},
                         save_dir=OUT/'fixture-standalone-validation')
    standalone_result=standalone(model=str(ckpt_path))
    assert 'metrics/mAP50(B)' in standalone_result
    # Run exact notebook code for model download/provenance and both forwards.
    import cv2,hashlib,os,shutil
    forward_cell=next(c.source for c in nb.cells if c.cell_type=='code' and 'from urllib.request import urlopen' in c.source)
    namespace={'Path':Path,'sys':sys,'json':json,'hashlib':hashlib,'shutil':shutil,'os':os,
               'torch':torch,'np':np,'cv2':cv2,'pr':pr,'CFG':cfg,'CTX':ctx,'DATA_ROOT':DATA,
               'WORK_ROOT':OUT,'MODEL':'yolo11n.pt','RUN_TRAINING':False}
    exec(compile(forward_cell,'notebook-forward-cell','exec'),namespace)
    assert len(namespace['FORWARD_EVIDENCE'])==2
    skip_cell=next(c.source for c in nb.cells if c.cell_type=='code' and 'TRAIN_RAN = False' in c.source)
    exec(compile(skip_cell,'notebook-training-skip','exec'),namespace)
    assert namespace['TRAIN_RAN'] is False
    fp=pr.fingerprint(ctx,pretrained,PROJECT/'notebooks/colab_plate_runtime.py')
    pr.check_resume_fingerprint(fp,deepcopy(fp))
    changed=deepcopy(fp);changed['pretrained_sha256']='wrong'
    try:pr.check_resume_fingerprint(fp,changed)
    except ValueError:pass
    else:raise AssertionError('Wrong initialization accepted for resume')
    summary={'status':'PASS_LOCAL_PREFLIGHT_AND_TRAINER_INTEGRATION','notebook_cells':len(nb.cells),
             'full_input_audit':audit,'baseline_train':29784,'same_validation':True,
             'full_audit_reused_after_harness_fix':reuse_audit,
             'adapter_parity':evidence,'epoch_worker_parity':True,'trainer_setup_real':True,
             'trainer_input_unchanged':True,'validator_input_unchanged':True,
             'single_class_head':True,'train_loss_forward_finite':True,
             'native_resume_optimizer_epoch_and_path_remap':True,
             'standalone_validation_fixture_images':2,'exact_notebook_forward_cell_executed':True,
             'exact_notebook_training_default_skipped':True,
             'validation_loop_fixture_images':2,'benchmark_metrics_not_reported':True,
             'optimizer_steps':0,'test_payload_reads':0,'colab_drive_tested':False,
             'colab_gpu_tested':False,'full_training_run':False,
             'python':sys.version,'torch':torch.__version__,'runtime_sha256':pr.sha256(PROJECT/'notebooks/colab_plate_runtime.py'),
             'dataset_metadata_unchanged':all(pr.sha256(DATA/n)==h for n,h in pr.SEALED.items()),
             'pretrained_sha256':pr.sha256(pretrained)}
    pr.json_write(OUT/'local-verification.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-audit',action='store_true')
    main(reuse_audit=ap.parse_args().reuse_audit)
