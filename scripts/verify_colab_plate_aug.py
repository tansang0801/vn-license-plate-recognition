"""CPU verification with sealed train/val samples; no download, train or optimizer step."""
from __future__ import annotations
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import nbformat
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'notebooks'))
import colab_plate_aug_runtime as pr
import plate_geometry_augmentation as ga

DATA = Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
OUT = PROJECT/'artifacts/augmentation-b-20261011-v001'


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    nb_path = PROJECT/'notebooks/train_vnlp_archive9_augmentation_b.ipynb'
    nb = nbformat.read(nb_path, as_version=4); nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == 'code']
    for source in code: ast.parse(source)
    tree = ast.parse(next(s for s in code if 'HELPER_SOURCES =' in s))
    embedded = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCES' for t in n.targets))
    assert all(text == (PROJECT/'notebooks'/name).read_text(encoding='utf-8') for name,text in embedded.items())
    assert nb.metadata['augmentation_sources'] == pr.source_hashes()
    assert nb_path.read_bytes() == Path('D:/TLCN/notebook'/Path(nb_path.name)).read_bytes()
    namespace = {}
    exec(next(s for s in code if 'RUN_TRAINING = False' in s), namespace)
    assert not any(namespace[k] for k in ('RUN_TRAINING', 'RUN_PILOT', 'RUN_TEST'))
    assert namespace['RESUME_PATH'] is None and namespace['CFG']['augmentation_profile'] == 'B'
    cfg = {**namespace['CFG'], 'device':'cpu', 'run_root':str(OUT/'fixture-runs'), 'run_id':'cpu-fixture-only'}
    metadata_before = {name:pr.sha256(DATA/name) for name in pr.base.SEALED}
    ctx = pr.prepare_context(DATA, OUT/'input-check', cfg,
                             qa_root=PROJECT/'artifacts/merged-label-check-20261008-v001')
    load_sample, read_verified, inverse = pr.attach_adapter(DATA)
    ranked = sorted(ctx['rows']['train'], key=lambda r:hashlib.sha256((str(cfg['seed'])+r['image_id']).encode()).hexdigest())
    rows = ranked[:16]+ctx['rows']['validation'][:2]
    payload_before = {row[k]:pr.sha256(DATA/row[k]) for row in rows for k in ('image','label')}
    evidence=[]; examples=[]
    for i,row in enumerate(rows):
        b = pr.sample_row(ctx,row,epoch=0)
        a = pr.sample_row({**ctx,'config':{**cfg,'augmentation_profile':'A'}},row,epoch=0)
        ref = load_sample(DATA,row,task='detection',augmentation='detector_s8' if row['partition']=='train' else 'identity',seed=cfg['seed'],epoch=0,draw=0)
        np.testing.assert_array_equal(a['image'],ref['image'])
        np.testing.assert_array_equal(a['target']['boxes_xywh_normalized'],ref['target']['boxes_xywh_normalized'])
        assert len(b['target']['boxes_xyxy']) == len(a['target']['boxes_xyxy'])
        np.testing.assert_array_equal(b['image'],b['rgb'].transpose(2,0,1).astype(np.float32)/np.float32(255))
        audit=b['geometry_audit']
        if row['partition']=='validation':
            np.testing.assert_array_equal(b['image'],ref['image'])
            np.testing.assert_array_equal(b['target']['boxes_xywh_normalized'],ref['target']['boxes_xywh_normalized'])
        if audit['applied']:
            back=ga.map_points(np.array(audit['transformed_corners']),np.array(audit['canvas_to_source']))
            np.testing.assert_allclose(back,ga.box_corners(b['target']['source_boxes_xyxy']),atol=1e-6)
            assert min(audit['visibility']) >= .9-1e-9
        evidence.append(audit)
        if (audit['applied'] and len(examples)<4) or row['partition']=='validation':
            bgr=cv2.imdecode(np.frombuffer(read_verified(DATA,row['image'],row['image_sha256']),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            original=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            fig,axes=plt.subplots(1,3,figsize=(15,5))
            for ax,img,boxes,title in [(axes[0],original,b['target']['source_boxes_xyxy'],'Source GT'),
                                      (axes[1],a['rgb'],a['target']['boxes_xyxy'],'A: sealed baseline'),
                                      (axes[2],b['rgb'],b['target']['boxes_xyxy'],'B: transformed GT' if audit['applied'] else 'Validation: identity')]:
                ax.imshow(img)
                for x1,y1,x2,y2 in boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='lime',linewidth=1.5))
                ax.set_title(title);ax.axis('off')
            fig.suptitle(row['image_id']);fig.tight_layout()
            filename=f'preview-{i:02d}.png';fig.savefig(OUT/filename,dpi=120);plt.close(fig)
            examples.append(filename)
    assert any(a['applied'] for a in evidence)
    fixture={**ctx,'rows':{'train':ranked[:2],'validation':ctx['rows']['validation'][:2]}}
    worker_batches=0
    loader=pr.make_loader(fixture,'train',1,workers=2)
    for epoch in (3,4):
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            row=next(r for r in fixture['rows']['train'] if str(pr.base.payload_path(DATA,r,'image'))==batch['im_file'][0])
            expected=pr.sample_row(fixture,row,epoch=epoch)
            np.testing.assert_array_equal(batch['img'][0].numpy(),expected['image'])
            assert batch['geometry_audit'][0] == expected['geometry_audit']
            worker_batches+=1
    Trainer=pr.make_trainer(fixture)
    trainer=object.__new__(Trainer)
    trainer.device=torch.device('cpu');trainer.amp=False
    trainer.args=SimpleNamespace(workers=0,multi_scale=False)
    trainer.reset_aug_stats()
    train_loader=trainer.get_dataloader(ctx['work']/'train.txt',batch_size=2,mode='train')
    assert isinstance(train_loader.dataset,pr.AugDataset)
    val_loader=trainer.get_dataloader(ctx['work']/'validation.txt',batch_size=2,mode='val')
    assert type(val_loader.dataset) is pr.base.PlateDataset
    batch=next(iter(train_loader));before=batch['img'].clone()
    prepared=trainer.preprocess_batch(batch)
    assert torch.equal(before,prepared['img']) and trainer._aug_counts['bbox_dropped']==0
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.cfg import get_cfg
    torch.manual_seed(1)
    tiny=dict(nc=1,backbone=[[-1,1,'Conv',[8,3,2]],[-1,1,'Conv',[16,3,2]],
                           [-1,1,'Conv',[16,3,2]],[-1,1,'Conv',[16,3,2]],[-1,1,'Conv',[16,3,2]]],
              head=[[[-1],1,'Detect',[1]]])
    model=DetectionModel(tiny,nc=1,verbose=False).train();model.args=get_cfg()
    parameters={k:p.detach().clone() for k,p in model.named_parameters()}
    loss,items=model(prepared);assert torch.isfinite(loss).all() and torch.isfinite(items).all()
    loss.sum().backward()
    grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(torch.count_nonzero(g) for g in grads)
    assert all(torch.equal(parameters[k],p) for k,p in model.named_parameters())
    # A separate zero-update fixture exercises fingerprint and resume gates, not trained weights.
    asset=PROJECT/'artifacts/colab-detection-20261008/official_assets/yolo11n.pt'
    fp=pr.fingerprint(fixture,asset)
    drive=OUT/'fixture-drive';drive.mkdir(exist_ok=True)
    ckpt=OUT/'zero-update-resume-fixture.pt'
    torch.save({'epoch':0,'optimizer':{'state':{},'param_groups':[]},'fixture_only':True,'optimizer_steps':0},ckpt)
    pr.json_write(drive/'run-fingerprint.json',fp)
    changed=deepcopy(fixture);changed['config']['geometry_augmentation']['degrees']=7.
    with patch.object(pr.torch,'load',side_effect=AssertionError('Must reject before checkpoint load')):
        try: pr.build_run_metadata(changed,asset,pr.__file__,drive,resume_path=ckpt)
        except ValueError as error: assert 'resume' in str(error)
        else: raise AssertionError('Fingerprint drift accepted')
    pr.build_run_metadata(fixture,asset,pr.__file__,drive,resume_path=ckpt)
    assert json.loads((drive/'run-fingerprint.json').read_text())==fp
    for row in rows:
        for key in ('image','label'): assert payload_before[row[key]]==pr.sha256(DATA/row[key])
    assert metadata_before=={name:pr.sha256(DATA/name) for name in pr.base.SEALED}
    result=dict(status='PASS',notebook_cells=len(nb.cells),syntax_and_nbformat=True,embedded_helpers_match=True,
                delivery_sha256=pr.sha256(nb_path),helper_hashes=pr.source_hashes(),
                selected_counts={p:len(v) for p,v in ctx['rows'].items()},
                sampled_train=16,sampled_validation=2,geometry_requested=sum(a['requested'] for a in evidence),
                geometry_applied=sum(a['applied'] for a in evidence),fallback_images=sum(a['fallback'] for a in evidence),
                boxes_dropped=0,worker_epoch_batches=worker_batches,workers=2,epochs_checked=[3,4],
                normalization_exact=True,validation_and_A_exact=True,inverse_corners=True,source_unchanged=True,
                tiny_random_cpu_forward_loss_backward=dict(loss=float(loss.detach().sum()),gradient_finite=True,parameters_unchanged=True),
                resume_gate_and_fixture_readback=True,native_resume_full_run_tested_here=False,
                optimizer_steps=0,train_calls=0,package_installs=0,downloads=0,test_payload_reads=0,gpu_used=False,
                A100_smoke_train_validation='NOT_RUN',semantic_status='QA_PENDING',environment=dict(python=sys.version,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__),
                preview_files=examples,elapsed_seconds=time.perf_counter()-started)
    pr.json_write(OUT/'sample-audit.json',evidence)
    pr.json_write(OUT/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
