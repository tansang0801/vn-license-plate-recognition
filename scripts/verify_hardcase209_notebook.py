"""Actual local CPU checks only: no train call, optimizer step, download or install."""
from pathlib import Path
from copy import deepcopy
import ast
import hashlib
import json
import sys
import time
import nbformat
import numpy as np
import torch
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
import colab_hardcase_finetune as pr

ART=ROOT/'artifacts/hardcase-finetune-20261016-v002'
PARENT=Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
SUP=Path('D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/package')
MERGED=Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002-verified')
INITIAL=Path('D:/app/models/detection/best.pt')


def static_check():
    path=ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb'
    nb=nbformat.read(path,4);nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':
            ast.parse(c.source)
            assert c.execution_count is None and c.outputs==[]
    ns={}
    exec(next(c.source for c in nb.cells if c.cell_type=='code' and 'RUN_TRAINING = False' in c.source),ns)
    for key in ('RUN_TRAINING','RUN_TEST','RUN_PILOT','RUN_RESUME_PROBE','RUN_EVALUATION'): assert ns[key] is False
    assert ns['CFG']['nbs']==ns['CFG']['batch']==8
    helper_cell=next(c.source for c in nb.cells if c.cell_type=='code' and 'HELPER_SOURCES =' in c.source)
    assigns={n.targets[0].id:n.value for n in ast.parse(helper_cell).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    embedded=ast.literal_eval(assigns['HELPER_SOURCES']);hashes=ast.literal_eval(assigns['HELPER_HASHES'])
    for name,source in embedded.items():
        ast.parse(source)
        assert source==(ROOT/'notebooks'/name).read_text(encoding='utf-8')
        assert hashlib.sha256(source.encode()).hexdigest()==hashes[name]
    assert hashes==pr.source_hashes()==nb.metadata['hardcase_sources']
    assert (Path('D:/TLCN/notebook')/path.name).read_bytes()==path.read_bytes()
    assert 'urlopen' not in '\n'.join(c.source for c in nb.cells if c.cell_type=='code')
    return nb,ns


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    loaded_source_hashes=pr.source_hashes()
    nb,ns=static_check()
    assert ns['SUPPLEMENT_ZIP_PATH'].name=='detection_supplement_209_20261016_v002.zip'
    assert 'hardcases209' in ns['RUN_ID']
    cfg={**ns['CFG'],'device':'cpu','run_root':str(ART/'unexecuted-runs'),'run_id':'local-read-only-verification'}
    parent_before={rel:pr.sha256(PARENT/rel) for rel in pr.base.SEALED}
    parent_checks=pr.sha256(PARENT/'checksums.json')
    sup_before=pr.sha256(SUP/'checksums.json')
    model_before=pr.sha256(INITIAL)
    assert model_before==pr.INITIAL_SHA
    audit=json.loads((ART/'integration-audit.json').read_text(encoding='utf-8'))
    stage=ART/'supplement-extraction'
    if not stage.exists(): pr.extract_supplement(SUP.parent/'detection_supplement_209_20261016_v002.zip',stage)
    pr.validate_supplement(stage)
    print('v2 ZIP extract/allowlist/checksum PASS',flush=True)
    print('Prepare actual merged derivative',flush=True)
    ctx=pr.prepare_context(PARENT,SUP,MERGED,ART/'actual-input-check',cfg,audit,
                           qa_root=ROOT/'artifacts/merged-label-check-20261008-v001')
    assert ctx['rows']['validation']==[r for r in pr.base.read_rows(PARENT) if r['partition']=='validation']
    assert {r['origin_image_id'] for r in ctx['supplement_rows']}==set(audit['included_ids'])
    assert all(r['origin_image_id']!='img_4622830ec5f17f0d71dd07c6b2356961' for r in ctx['supplement_rows'])
    print('Full merged image/label audit',flush=True)
    inputs=pr.audit_inputs(ctx)
    load,_,_=pr.attach_adapter(MERGED)
    evidence=[]
    for row in ctx['rows']['train'][:4]+ctx['supplement_rows']+ctx['rows']['validation'][:4]:
        sample=pr.sample_row(ctx,row,epoch=3)
        assert sample['image'].dtype==np.float32 and sample['image'].shape==(3,640,640)
        np.testing.assert_array_equal(sample['image'],sample['rgb'].transpose(2,0,1).astype(np.float32)/np.float32(255))
        assert len(sample['target']['boxes_xyxy'])==len(pr.base.label_boxes(ctx,row))
        if row['partition']=='validation':
            reference=load(PARENT,row,task='detection',augmentation='identity',seed=cfg['seed'])
            np.testing.assert_array_equal(sample['image'],reference['image'])
            np.testing.assert_array_equal(sample['target']['boxes_xywh_normalized'],reference['target']['boxes_xywh_normalized'])
        a=sample['geometry_audit']
        if a['applied']:
            back=pr.geometry.map_points(np.array(a['transformed_corners']),np.array(a['canvas_to_source']))
            np.testing.assert_allclose(back,pr.geometry.box_corners(sample['target']['source_boxes_xyxy']),atol=1e-6)
        evidence.append(a)
    assert any(a['applied'] for a in evidence if a['image_id'].startswith('hc20261016v2_'))
    # Actual custom-loader wiring, workers/epoch determinism, no optimizer or training loop.
    fixture=dict(ctx,rows={'train':ctx['rows']['train'][:2]+[ctx['supplement_rows'][0],ctx['supplement_rows'][74]],
                           'validation':ctx['rows']['validation'][:2]})
    loader=pr.make_loader(fixture,'train',2,workers=2)
    worker_batches=0
    for epoch in (2,3):
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            for i,a in enumerate(batch['geometry_audit']):
                row=next(r for r in fixture['rows']['train'] if r['image_id']==a['image_id'])
                np.testing.assert_array_equal(batch['img'][i].numpy(),pr.sample_row(fixture,row,epoch=epoch)['image'])
            worker_batches+=1
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    original=YOLO(str(INITIAL)).model
    assert original.model[-1].nc==1 and original.yaml.get('scale')=='n'
    model=DetectionModel(original.yaml,nc=1,verbose=False)
    model.load(original,verbose=False)
    assert pr.state_equal(model.state_dict(),original.state_dict())
    model.args=get_cfg();model.names={0:'plate'};model.train()
    Trainer=pr.make_trainer(fixture);trainer=object.__new__(Trainer)
    trainer.device=torch.device('cpu');trainer.amp=False;trainer.global_step=0
    trainer.args=type('Args',(),{'multi_scale':False})()
    trainer.reset_aug_stats()
    batch=next(iter(pr.make_loader(fixture,'train',4,workers=0)))
    before=batch['img'].clone();prepared=trainer.preprocess_batch(batch)
    assert torch.equal(before,prepared['img'])
    assert trainer._aug_counts['old_seen']==2 and trainer._aug_counts['supplement_seen']==2
    parameters={k:p.detach().clone() for k,p in model.named_parameters()}
    loss,items=model(prepared);assert torch.isfinite(loss).all() and torch.isfinite(items).all()
    loss.sum().backward()
    gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients) and any(torch.count_nonzero(g).item() for g in gradients)
    assert all(torch.equal(parameters[k],p) for k,p in model.named_parameters())
    # Store source/augmentation overlays from reviewed supplemental data for delivery inspection.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    previews=[]
    for index,row in enumerate(ctx['supplement_rows'][:4]):
        sample=pr.sample_row(ctx,row,epoch=3)
        rgb=cv2.cvtColor(cv2.imread(str(MERGED/row['image'])),cv2.COLOR_BGR2RGB)
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for ax,img,boxes,title in [(axes[0],rgb,sample['target']['source_boxes_xyxy'],'Source: reviewed GT'),
                                  (axes[1],sample['rgb'],sample['target']['boxes_xyxy'],'B: transformed GT')]:
            ax.imshow(img)
            for x1,y1,x2,y2 in boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='lime'))
            ax.axis('off');ax.set_title(title)
        name=f'supplement-preview-{index:02d}.png'
        fig.savefig(ART/name,bbox_inches='tight');plt.close(fig);previews.append(name)
    assert parent_before=={rel:pr.sha256(PARENT/rel) for rel in pr.base.SEALED}
    assert parent_checks==pr.sha256(PARENT/'checksums.json') and sup_before==pr.sha256(SUP/'checksums.json')
    assert model_before==pr.sha256(INITIAL)
    pr.validate_supplement(SUP)
    assert loaded_source_hashes==pr.source_hashes(), 'Helper source changed during verification; rerun final checks.'
    result=dict(status='PASS',notebook_cells=len(nb.cells),nbformat=True,code_ast=True,embedded_hashes=True,
                helper_hashes=pr.source_hashes(),delivery_sha256=pr.sha256(ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb'),
                selected_counts={p:len(rr) for p,rr in ctx['rows'].items()},supplement_images=209,supplement_boxes=639,
                merged_root=str(MERGED),merged_manifest_sha256=pr.sha256(MERGED/'master_split.csv'),
                input_audit=inputs,sampled_train_old=4,sampled_supplement=209,sampled_validation=4,
                geometry_applied=sum(a['applied'] for a in evidence),single_normalization_exact=True,
                validation_parent_tensor_and_labels_exact=True,worker_batches=worker_batches,workers=2,epochs_checked=[2,3],
                actual_initial_yolo11n_head_nc=1,exact_initialization_state=True,
                native_yolo11n_cpu_loss_backward=dict(loss=float(loss.sum().detach()),gradient_finite=True,parameters_unchanged=True),
                source_hashes_unchanged=True,test_payload_reads=0,optimizer_steps=0,train_calls=0,
                gpu_used=False,package_installs=0,downloads=0,colab_setup_smoke_probe_train_validation='NOT_RUN',
                same_scene_independence_proved=False,preview_files=previews,elapsed_seconds=time.perf_counter()-started,
                environment=dict(python=sys.version,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__))
    pr.json_write(ART/'sample-audit.json',evidence)
    pr.json_write(ART/'verification.json',result)
    pr.json_write(MERGED/'integration-receipt.json',dict(version='20261016-v002',train=30151,validation=3723,
        supplement=209,supplement_boxes=639,master_sha256=result['merged_manifest_sha256'],
        validation_membership_unchanged=True,parent_unchanged=True,test_payloads_present=False,training_started=False,
        note='Read-only derivative; do not edit hardlinked image/label files. Notebook builds its own local derivative from two frozen ZIPs.'))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
