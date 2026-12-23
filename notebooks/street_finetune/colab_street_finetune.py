"""Street-tile fine-tune from M0: old train + 1453 human-reviewed street tiles (x street_repeat); no test loader."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
import street_dataset_binding as binding
import street_plate_runtime as base
import street_plate_aug_runtime as aug
import plate_geometry_augmentation as geometry

VERSION = 'street-finetune/1'
NEGATIVE_DATASETS = base.NEGATIVE_DATASETS
STREET_DATASETS = ('street_tile', 'street_tile_background')
STREET_REPEAT = 3
PARENT_ZIP_SHA = 'd755dfce3aaa03745a8ae633fb268d7195356379083f5d412471f1fbdd7259fa'
SUPPLEMENT_ZIP_SHA = '3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2'
SUPPLEMENT_MANIFEST_SHA = '9737677539adadf1f150456787acb8332f72668582ade815111a4cbdd8a02d70'
SUPPLEMENT_CHECKSUMS_SHA = 'da259ee364662b8e55677bec7c16bcdf7f54b3981cc640d86bef97443c61e5d9'
INITIAL_SHA = '7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f'  # M0 = D:/app/models/detection/best.pt
SOURCE_COMMIT = 'bf4668affcacc61f390f0f3fcdb456ae0fcf6875'
require, sha256, json_write = base.require, base.sha256, base.json_write
atomic_copy, normalized_batch = base.atomic_copy, base.normalized_batch
attach_adapter, sample_row, make_validator = base.attach_adapter, aug.sample_row, base.make_validator
check_resume_fingerprint = base.check_resume_fingerprint




def stage(archive,dest,local_zip,kind='combined'):
    archive,dest,local_zip=map(Path,(archive,dest,local_zip))
    require(archive.is_file(),f'ARCHIVE_NOT_FOUND: {archive}; kiểm tài khoản Drive và Copy path.')
    local_zip.parent.mkdir(parents=True,exist_ok=True);dest.parent.mkdir(parents=True,exist_ok=True)
    if not local_zip.is_file() or sha256(local_zip)!=binding.ZIP_SHA:
        require(shutil.disk_usage(local_zip.parent).free>archive.stat().st_size*2.3,'DISK_SPACE')
        atomic_copy(archive,local_zip)
    require(sha256(local_zip)==binding.ZIP_SHA,'DATASET_ZIP_HASH')
    marker=dest/'stage-complete.json'
    if dest.exists():
        require(marker.is_file() and json.loads(marker.read_text())['archive_sha256']==binding.ZIP_SHA,'PARTIAL_STAGE: chọn DATA_ROOT mới, không giải nén đè.')
        return dest
    with zipfile.ZipFile(local_zip) as z:
        names=z.namelist();require(len(names)==len(set(names)),'DUPLICATE_ZIP_ENTRY')
        raw=z.read('checksums.json');require(hashlib.sha256(raw).hexdigest()==binding.CHECKSUMS_SHA,'CHECKSUMS_BINDING')
        checks=json.loads(raw);require(set(names)==set(checks)|{'checksums.json'},'ZIP_ALLOWLIST')
        require(hashlib.sha256(z.read('dataset-contract.json')).hexdigest()==binding.CONTRACT_SHA,'CONTRACT_BINDING')
        for info in z.infolist():
            base.safe_relative(info.filename)
            require('/test/' not in info.filename and not info.is_dir() and (info.external_attr>>16)&0o170000!=0o120000,'ZIP_TEST_LINK_OR_DIRECTORY')
        require(shutil.disk_usage(dest.parent).free>sum(i.file_size for i in z.infolist())*1.15,'DISK_SPACE')
        dest.mkdir()
        for i,info in enumerate(z.infolist(),1):
            path=dest/info.filename;path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1048576)
            if i%15000==0:print('Extracted files:',i,flush=True)
    json_write(marker,{'archive_sha256':binding.ZIP_SHA})
    return dest




def write_manifest(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)  # local read-only derivative; never modify either inode
    except OSError:
        shutil.copy2(source, target)


def prepare_context(root,work,config):
    root,work=Path(root).resolve(),Path(work).resolve()
    require(not root.is_relative_to(work) and not work.is_relative_to(root),'WORK_ROOT_MUST_BE_SEPARATE')
    require(sha256(root/'checksums.json')==binding.CHECKSUMS_SHA,'CHECKSUMS_BINDING')
    require(sha256(root/'dataset-contract.json')==binding.CONTRACT_SHA,'CONTRACT_BINDING')
    contract=json.loads((root/'dataset-contract.json').read_text())
    require(sha256(root/'master_split.csv')==contract['master_sha256'],'MASTER_BINDING')
    require(sha256(root/'source-provenance.json')==contract['source_provenance_sha256'],'PROVENANCE_BINDING')
    for rel in base.SEALED:
        if rel.startswith('runtime/'):
            require(sha256(root/rel)==base.SEALED[rel],'ADAPTER_BINDING')
    require(config['cohort']=='merged' and config['model']=='yolo11n.pt' and config['imgsz']==640,'MODEL_COHORT_SIZE')
    require(config['nbs']==config['batch'] and config['supplement_repeat']==1,'SAMPLING_CONTRACT')
    require(config.get('street_repeat')==STREET_REPEAT==contract['street_repeat'],'STREET_REPEAT_CONTRACT')
    aug.aug_config(config)
    rows=base.read_rows(root);parts={p:[r for r in rows if r['partition']==p] for p in contract['counts']}
    require({k:len(v) for k,v in parts.items()}==contract['counts'],'DATASET_COUNTS')
    ids=set();paths=set();groups={};image_splits={}
    for r in rows:
        require(r['image_id'] not in ids,'ID_DUPLICATE');ids.add(r['image_id'])
        require(r['image_id']!='hc20261016v2_img_ace47905dc39f4de45f9364849fd6d25','KNOWN_MISLABEL_REINTRODUCED')
        for key in ['image','label']:
            base.safe_relative(r[key]);require(r[key] not in paths,'PATH_DUPLICATE');paths.add(r[key])
        for field,index in [('group_id',groups),('image_sha256',image_splits)]:
            require(index.setdefault(r[field],r['partition'])==r['partition'],'CROSS_SPLIT_GROUP_OR_IMAGE')
    work.mkdir(parents=True,exist_ok=True)
    with (root/'qa/partial-plate-review-queue.csv').open(encoding='utf-8-sig') as stream:
        queue=list(csv.DictReader(stream))
    unique_train=parts['train']
    street_pos=[r for r in unique_train if r['dataset']=='street_tile']
    street_bg=[r for r in unique_train if r['dataset']=='street_tile_background']
    require(len(street_pos)==contract['street_positive_tiles'] and len(street_bg)==contract['street_background_tiles'],'STREET_COUNTS')
    repeated=[]
    for r in unique_train:
        if r['dataset'] in STREET_DATASETS:
            repeated.extend(dict(r,_repeat=k) for k in range(config['street_repeat']))
        else:repeated.append(r)
    require(len(repeated)==len(unique_train)+(config['street_repeat']-1)*len(street_pos+street_bg),'REPEAT_COUNT')
    ctx=dict(root=root,work=work,config=deepcopy(config),all_rows=rows,train_unique=unique_train,
        rows={'train':repeated,'validation':parts['validation']},counts=contract['counts'],contract=contract,
        supplement_rows=[r for r in parts['train'] if r['dataset']=='reviewed_hardcases'],
        background_train_rows=[r for r in parts['train'] if r['dataset']=='bdd_ai_background'],
        street_positive_rows=street_pos,street_background_rows=street_bg,
        background_holdout_rows=parts['background_holdout'],
        negative_ids={r['image_id'] for r in rows if r['dataset'] in NEGATIVE_DATASETS},
        qa_root=root/'qa',queue=queue,
        integration_audit={'dataset_contract':contract,'AI_background_labels':True,'test_payload_reads':0})
    require(len(ctx['supplement_rows'])==208 and len(ctx['background_train_rows'])==435 and len(ctx['queue'])==26,'COHORT_COUNTS')
    for p in ['train','validation']:
        (work/f'{p}.txt').write_text('\n'.join(str(base.payload_path(root,r,'image')) for r in ctx['rows'][p])+'\n',encoding='utf-8')
    ctx['yaml']=work/'train-val.yaml'
    ctx['yaml'].write_text(yaml.safe_dump(dict(path=str(root),train=str(work/'train.txt'),val=str(work/'validation.txt'),nc=1,names=['plate']),sort_keys=False),encoding='utf-8')
    attach_adapter(root)
    json_write(work/'dataset-contract.json',contract)
    atomic_copy(root/'source-provenance.json',work/'source-provenance.json')
    json_write(work/'sampling.json',dict(method='one deterministic shuffled pass per epoch over the listed train rows; street rows are listed street_repeat times (file repetition), old rows once',
        positive_train=30150,positive_supplement=208,background_train_bdd=435,background_holdout=109,
        street_positive_tiles=len(street_pos),street_background_tiles=len(street_bg),street_repeat=config['street_repeat'],
        unique_train=len(unique_train),listed_train_per_epoch=len(repeated),
        street_fraction_of_epoch=(len(street_pos)+len(street_bg))*config['street_repeat']/len(repeated),
        repeat_augmentation='each street copy has draw=_repeat (0..N-1) so geometry/brightness differ between copies of the same tile',
        note='Holdout and street-eval never sampled for training; old validation unchanged.'))
    json_write(work/'augmentation-config.json',dict(profile='B',geometry=aug.aug_config(config),
        brightness='sealed V gain0.8-1.2 on train only',negative_policy='same geometry/brightness; empty target remains empty'))
    return ctx


def validate_merged_membership(ctx):
    require(len(ctx['rows']['validation'])==3723,'VALIDATION_COUNTS')
    hold={r['image_id'] for r in ctx['background_holdout_rows']}
    require(not hold&{r['image_id'] for r in ctx['train_unique']},'NEGATIVE_HOLDOUT_LEAK')
    require(len({r['image_id'] for r in ctx['train_unique']})==len(ctx['train_unique'])==ctx['counts']['train'],'TRAIN_UNIQUE')


def audit_inputs(ctx,full_hash=True,sample_n=48):
    require(full_hash is True,'FULL_HASH_REQUIRED')
    checks=json.loads((ctx['root']/'checksums.json').read_text())
    for i,(rel,digest) in enumerate(checks.items(),1):
        base.safe_relative(rel);require('/test/' not in rel,'TEST_PAYLOAD_FORBIDDEN')
        require(sha256(ctx['root']/rel)==digest,'INPUT_HASH:'+rel)
        if i%15000==0:print('File hashes:',i,flush=True)
    rr=ctx['train_unique']+ctx['rows']['validation']+ctx['background_holdout_rows'];bbox=0;negative=0
    for i,r in enumerate(rr,1):
        path=background_path(ctx,r,'image') if r['dataset'] in NEGATIVE_DATASETS else base.payload_path(ctx['root'],r,'image')
        rgb=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        require(rgb is not None and rgb.shape[:2]==(int(r['height']),int(r['width'])),'DECODE_DIMENSIONS')
        bbox+=len(base.label_boxes(ctx,r));negative+=r['dataset'] in NEGATIVE_DATASETS
        if i%5000==0:print('Decoded pairs:',i,flush=True)
    require(len(rr)==35870 and bbox==35533 and negative==1180,'AUDIT_COUNTS')
    validate_merged_membership(ctx)
    result=dict(pairs=len(rr),bbox_count=bbox,negative_images=negative,background_train=435,background_holdout=109,
        street_positive_tiles=817,street_background_tiles=636,street_boxes=1095,street_repeat=ctx['config']['street_repeat'],
        validation=3723,positive_train=30150,test_payload_reads=0,full_hash=True,semantic_status='AI backgrounds; original QA flags retained')
    json_write(ctx['work']/'input-audit.json',result);return result


make_loader = aug.make_loader


def training_args(ctx, pretrained):
    c=ctx['config']
    require(c['nbs'] == c['batch'], 'NBS_EQUALS_BATCH')
    args=aug.training_args(ctx,pretrained)
    args.update(lr0=c['lr0'],lrf=c['lrf'],warmup_epochs=c['warmup_epochs'],
                warmup_bias_lr=c['lr0'],nbs=c['nbs'],save_period=-1,
                # Our loader owns all photometric/geometric transforms.
                hsv_v=0.,pretrained=False)
    if c.get('diagnostic_probe'): args['plots']=False
    return args


def source_hashes():
    return {**aug.source_hashes(),Path(__file__).name:sha256(__file__),Path(binding.__file__).name:sha256(binding.__file__)}


def fingerprint(ctx,pretrained,helper_path=None):
    fp=aug.fingerprint(ctx,pretrained)
    args=training_args(ctx,pretrained)
    fp.update(dataset_version=VERSION,master_sha256=ctx['contract']['master_sha256'],
        dataset_contract_sha256=binding.CONTRACT_SHA,dataset_zip_sha256=binding.ZIP_SHA,
        extension_sources=source_hashes(),helper_sha256=sha256(__file__),
        hyperparameters={k:v for k,v in args.items() if k not in ['data','model','project','name','device','exist_ok']},
        selected_counts={p:len(rr) for p,rr in ctx['rows'].items()},
        negative_holdout_ids_sha256=hashlib.sha256('\n'.join(r['image_id'] for r in ctx['background_holdout_rows']).encode()).hexdigest(),
        background_labels='AI_visual_review, not human confirmed',negative_train=435,negative_holdout=109,street_positive_tiles=817,street_background_tiles=636,
        street_repeat=ctx['config']['street_repeat'],unique_train=len(ctx['train_unique']),street_labels='human_review (user sang)',
        positive_supplement=208,excluded_known_positive_mislabels=1,
        purpose='new fine-tune from M0 (app best); old validation unchanged; street tiles x3 by listing; street-eval excluded',
        python_version=list(sys.version_info[:3]),ultralytics_commit=SOURCE_COMMIT)
    return fp


def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return deepcopy(value)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda']:
        require(torch.cuda.is_available(), 'RESUME_CUDA_REQUIRED')
        torch.cuda.set_rng_state_all(state['cuda'])


def validate_resume_checkpoint(ckpt, expected_fp, epochs):
    require(ckpt.get('optimizer') is not None and ckpt.get('resume_schema') == VERSION, 'NOT_FULL_FINETUNE_RESUME')
    require(0 <= ckpt.get('epoch',-1) < epochs-1, 'CHECKPOINT_COMPLETED_OR_STRIPPED')
    require(ckpt.get('run_fingerprint') == expected_fp, 'CHECKPOINT_FINGERPRINT')
    for key in ('training_model_state','scheduler','scaler','rng','sampler','stopper','global_step','ema'):
        require(key in ckpt and ckpt[key] is not None, f'RESUME_MISSING_{key}')
    require(ckpt['sampler']['next_epoch'] == ckpt['epoch']+1, 'RESUME_SAMPLER_EPOCH')


def make_trainer(ctx):
    from ultralytics.utils.torch_utils import unwrap_model
    Parent=aug.make_trainer(ctx)
    class FineTuneTrainer(Parent):
        def __init__(self,*args,**kwargs):
            self.global_step=0
            self._pending_resume=None
            super().__init__(*args,**kwargs)
            self.add_callback('on_train_start',lambda tr:tr.restore_extra())

        def reset_aug_stats(self):
            super().reset_aug_stats()
            self._aug_counts.update(old_seen=0,supplement_seen=0,background_seen=0,street_pos_seen=0,street_bg_seen=0)
            self._lr_min=None;self._lr_max=None

        def preprocess_batch(self,batch):
            for a in batch['geometry_audit']:
                key='street_pos_seen' if a['image_id'].startswith('street_pos_') else 'street_bg_seen' if a['image_id'].startswith('street_bg_') else 'background_seen' if a['image_id'].startswith('bdd_') else 'supplement_seen' if a['image_id'].startswith('hc20261016v2_') else 'old_seen'
                self._aug_counts[key]+=1
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            require(self.accumulate == 1 and not self.amp, 'NO_ACCUMULATED_GRADIENTS_OR_AMP')
            lrs=[float(g['lr']) for g in self.optimizer.param_groups]
            self._lr_min=lrs if self._lr_min is None else list(map(min,zip(self._lr_min,lrs)))
            self._lr_max=lrs if self._lr_max is None else list(map(max,zip(self._lr_max,lrs)))
            super().optimizer_step();self.global_step+=1

        def save_aug_stats(self):
            if hasattr(self,'_aug_counts'):
                self._aug_counts.update(global_step=self.global_step,lr_min=self._lr_min,lr_max=self._lr_max,
                                        lr_last=[float(g['lr']) for g in self.optimizer.param_groups])
            super().save_aug_stats()

        def _handle_nan_recovery(self,epoch):
            require(self.loss is not None and bool(torch.isfinite(self.loss).all())
                    and self.fitness is not None and np.isfinite(self.fitness),'NONFINITE_TRAINING: stop; no silent EMA recovery')
            return False

        def save_model(self):
            # Keep training model AND EMA at FP32; optimizer momentum is not quantized to FP16.
            self.save_aug_stats()
            checkpoint=dict(epoch=self.epoch,best_fitness=self.best_fitness,model=None,
                ema=deepcopy(self.ema.ema).cpu().float(),updates=self.ema.updates,
                optimizer=cpu_tree(self.optimizer.state_dict()),scaler=cpu_tree(self.scaler.state_dict()),
                train_args=vars(self.args),train_metrics={**self.metrics,'fitness':self.fitness},
                train_results=self.read_results_csv(),version='8.3.241',resume_schema=VERSION,
                date=datetime.now(timezone.utc).isoformat(),git={'commit':SOURCE_COMMIT},
                training_model_state=cpu_tree(unwrap_model(self.model).state_dict()),
                scheduler=cpu_tree(self.scheduler.state_dict()),rng=rng_state(),
                sampler=dict(next_epoch=self.epoch+1,seed=ctx['config']['seed'],shuffle=True),
                stopper=deepcopy(vars(self.stopper)),global_step=self.global_step,
                run_fingerprint=json.loads((self.save_dir/'run-fingerprint.json').read_text()))
            self.wdir.mkdir(parents=True,exist_ok=True)
            tmp=self.last.with_suffix('.partial');torch.save(checkpoint,tmp);os.replace(tmp,self.last)
            if self.best_fitness == self.fitness: atomic_copy(self.last,self.best)
            atomic_copy(self.last,self.wdir/'resume-last.pt')

        def resume_training(self,ckpt):
            if self.resume:
                fp=json.loads((self.save_dir/'run-fingerprint.json').read_text())
                validate_resume_checkpoint(ckpt,fp,ctx['config']['epochs'])
            super().resume_training(ckpt)
            if self.resume:
                unwrap_model(self.model).load_state_dict(ckpt['training_model_state'],strict=True)
                self._pending_resume=ckpt

        def restore_extra(self):
            if self._pending_resume:
                c=self._pending_resume
                self.scheduler.load_state_dict(c['scheduler'])
                vars(self.stopper).update(c['stopper'])
                self.global_step=c['global_step']
                self.train_loader.sampler.set_epoch(c['sampler']['next_epoch'])
                restore_rng(c['rng']);self._pending_resume=None

        def final_eval(self):
            # Export clean EMA inference weights while keeping full resume-last separate.
            for path in (self.best,self.last):
                if path.is_file():
                    c=torch.load(path,map_location='cpu',weights_only=False)
                    clean=dict(model=c['ema'].half(),ema=None,optimizer=None,epoch=-1,
                               train_args=c['train_args'],version='8.3.241',train_results=c.get('train_results'),
                               train_metrics=c.get('train_metrics'),initialization_sha256=INITIAL_SHA)
                    torch.save(clean,path)
            super().final_eval()

        def plot_training_samples(self,batch,ni):
            # Ultralytics plotting expects uint8/0..255 even though model consumes float32/0..1.
            visual=dict(batch,img=(batch['img'].detach().cpu()*255).round().to(torch.uint8))
            return super().plot_training_samples(visual,ni)
    return FineTuneTrainer


def build_run_metadata(ctx,pretrained,helper_path,drive_run,resume_path=None):
    run=Path(ctx['config']['run_root'])/ctx['config']['run_id'];drive_run=Path(drive_run)
    fp=fingerprint(ctx,pretrained)
    require(sha256(pretrained) == INITIAL_SHA, 'INITIALIZATION_HASH')
    if resume_path:
        status=drive_run/'training-status.json'
        require(not status.is_file() or json.loads(status.read_text())['status']!='completed', 'RUN_COMPLETED: evaluation only; new run to fine-tune further')
        require((drive_run/'run-fingerprint.json').is_file(), 'RESUME_DRIVE_FINGERPRINT_MISSING')
        check_resume_fingerprint(json.loads((drive_run/'run-fingerprint.json').read_text()),fp)
        c=torch.load(resume_path,map_location='cpu',weights_only=False)
        validate_resume_checkpoint(c,fp,ctx['config']['epochs']);epoch=c['epoch'];del c
        # Resume from an immutable verified generation, even if the last root sync was interrupted.
        generation=Path(resume_path).resolve().parent.parent
        require(generation.parent == (drive_run/'resume-generations').resolve(), 'RESUME_USE_VERIFIED_GENERATION')
        receipt=verified_generation(generation)
        require(receipt['files'].get('weights/resume-last.pt') == sha256(resume_path), 'RESUME_NOT_PUBLISHED')
        run.mkdir(parents=True,exist_ok=True)
        for rel in receipt['files']:
            base.safe_relative(rel)
            if rel in ('results.csv','augmentation-epochs.json','weights/best.pt','weights/last.pt','weights/resume-last.pt'):
                require(sha256(generation/rel) == receipt['files'][rel], f'RESUME_DRIVE_FILE_HASH:{rel}')
                if (generation/rel).resolve() != (run/rel).resolve(): atomic_copy(generation/rel,run/rel)
        history=run/'augmentation-epochs.json'
        if history.is_file():
            require(max(map(int,json.loads(history.read_text()))) == epoch+1, 'RESUME_HISTORY_EPOCH')
    else:
        require(not run.exists() and not drive_run.exists(), 'RUN_ID_EXISTS: select a new RUN_ID, or resume this fine-tune')
        run.mkdir(parents=True)
    json_write(run/'run-fingerprint.json',fp)
    json_write(run/'execution.json',dict(config=ctx['config'],selected_counts={p:len(rr) for p,rr in ctx['rows'].items()},
                initialization_sha256=INITIAL_SHA,resume_path=str(resume_path) if resume_path else None,
                test_payload_reads=0,optimizer_steps_during_authoring=0))
    inputs=run/'inputs';inputs.mkdir(exist_ok=True)
    for p in ctx['work'].glob('*'):
        if p.is_file() and p.suffix in ('.json','.yaml','.txt','.png'): atomic_copy(p,inputs/p.name)
    for name in source_hashes(): atomic_copy(Path(__file__).parent/name,inputs/name)
    for p in (ctx['root']/'runtime/scripts').glob('*.py'): atomic_copy(p,inputs/p.name)
    write_manifest(inputs/'used-membership.csv',ctx.get('train_unique',ctx['rows']['train'])+ctx['rows']['validation'])
    sync_run(run,drive_run)
    return run


GENERATION_FILES=('run-fingerprint.json','results.csv','augmentation-epochs.json',
                  'weights/best.pt','weights/last.pt','weights/resume-last.pt')


def verified_generation(path):
    path=Path(path).resolve()
    receipt=json.loads((path/'generation-receipt.json').read_text())
    require(set(receipt['files']) == set(GENERATION_FILES), 'GENERATION_INCOMPLETE')
    for rel,digest in receipt['files'].items():
        require(sha256(path/rel) == digest, f'GENERATION_HASH:{rel}')
    return receipt


def latest_resume(drive_run):
    drive_run=Path(drive_run).resolve()
    status=drive_run/'training-status.json'
    require(not status.is_file() or json.loads(status.read_text())['status']!='completed', 'RUN_COMPLETED')
    pointer=json.loads((drive_run/'latest-resume.json').read_text())
    rel=base.safe_relative(pointer['generation'])
    generation=(drive_run/rel).resolve()
    require(generation.parent == drive_run/'resume-generations','GENERATION_PATH')
    receipt=verified_generation(generation)
    require(receipt['files']['weights/resume-last.pt'] == pointer['checkpoint_sha256'],'GENERATION_POINTER_HASH')
    return generation/'weights/resume-last.pt'


def publish_generation(run_dir,drive_dir):
    run_dir,drive_dir=Path(run_dir).resolve(),Path(drive_dir).resolve()
    if not all((run_dir/rel).is_file() for rel in GENERATION_FILES): return
    checkpoint_sha=sha256(run_dir/'weights/resume-last.pt')
    generation=drive_dir/'resume-generations'/checkpoint_sha[:20]
    marker=generation/'generation-receipt.json'
    if marker.is_file():
        receipt=verified_generation(generation)
    else:
        # A partial generation can be completed by retrying copies; no committed generation is mutated.
        receipt={'schema':VERSION,'files':{}}
        for rel in GENERATION_FILES:
            atomic_copy(run_dir/rel,generation/rel)
            digest=sha256(run_dir/rel)
            require(sha256(generation/rel)==digest, f'GENERATION_READBACK:{rel}')
            receipt['files'][rel]=digest
        json_write(marker,receipt);verified_generation(generation)
    require(receipt['files']['weights/resume-last.pt'] == checkpoint_sha,'GENERATION_CHECKPOINT')
    json_write(drive_dir/'latest-resume.json',dict(generation=generation.relative_to(drive_dir).as_posix(),
                                                checkpoint_sha256=checkpoint_sha))


def sync_run(run_dir,drive_dir,preserve_resume=False):
    """Publish only after copied checkpoint/log hashes are read back successfully."""
    run_dir,drive_dir=Path(run_dir),Path(drive_dir)
    if preserve_resume: publish_generation(run_dir,drive_dir)
    # Full-state save_model already creates resume-last; never replace it with stripped last.
    aug.sync_run(run_dir,drive_dir,preserve_resume=False)
    for dirname in ('validation_initial','validation_finetuned_best'):
        for p in (run_dir/dirname).glob('*'):
            if p.is_file() and p.suffix in ('.png','.json','.csv'):
                atomic_copy(p,drive_dir/dirname/p.name)
    copied={}
    for path in sorted(drive_dir.rglob('*')):
        if 'resume-generations' in path.relative_to(drive_dir).parts: continue
        if not path.is_file() or path.name in ('sync-receipt.json',) or path.suffix == '.tmp': continue
        rel=path.relative_to(drive_dir).as_posix();source=run_dir/rel
        if source.is_file():
            expected=sha256(source)
            require(sha256(path) == expected, f'DRIVE_READBACK_HASH:{rel}')
            copied[rel]=expected
    json_write(drive_dir/'sync-receipt.json',dict(schema=VERSION,files=copied))
    require(json.loads((drive_dir/'sync-receipt.json').read_text())['files'] == copied,'SYNC_RECEIPT_READBACK')


def state_equal(a,b):
    """Exact fixture/probe state comparison; never update weights."""
    if torch.is_tensor(a): return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(state_equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)): return isinstance(b,type(a)) and len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b


def run_resume_probe(ctx,pretrained,output,drive_output):
    """COLAB ONLY, explicit opt-in: native two-epoch subset train, interrupt, resume.

    Six real train images (2 parent +2 positives +2 backgrounds), 2 validation images. No main
    run or initialization file is mutated; this probe is never a quality score.
    """
    from uuid import uuid4
    from ultralytics.utils.torch_utils import unwrap_model
    require(torch.cuda.is_available(),'RESUME_PROBE_REQUIRES_CUDA')
    probe_id='resume-probe-'+uuid4().hex[:10]
    work=Path(output)/probe_id/'inputs';work.mkdir(parents=True)
    cfg=deepcopy(ctx['config'])
    cfg.update(run_id=probe_id,run_root=str(Path(output)/'runs'),epochs=2,batch=2,nbs=2,
               workers=0,patience=0,warmup_epochs=0.,diagnostic_probe=True)
    rows=dict(train=ctx['rows']['train'][:2]+[ctx['supplement_rows'][0],ctx['supplement_rows'][74]]+ctx['background_train_rows'][:2],validation=ctx['rows']['validation'][:2])
    probe=dict(ctx,config=cfg,work=work,rows=rows,train_unique=rows['train'],yaml=work/'train-val.yaml')
    for part,rr in rows.items():
        (work/f'{part}.txt').write_text('\n'.join(str(base.payload_path(ctx['root'],r,'image')) for r in rr)+'\n',encoding='utf-8')
    probe['yaml'].write_text(yaml.safe_dump(dict(path=str(ctx['root']),train=str(work/'train.txt'),
        val=str(work/'validation.txt'),nc=1,names=['plate'])),encoding='utf-8')
    json_write(work/'probe-scope.json',dict(diagnostic_only=True,train_images=6,validation_images=2,
        quality_metric=False,main_initialization_reused_after_probe=False))
    drive_run=Path(drive_output)/probe_id
    run=build_run_metadata(probe,pretrained,__file__,drive_run)
    Trainer=make_trainer(probe)
    args=training_args(probe,pretrained);args.update(plots=False)
    class ProbeInterrupted(RuntimeError): pass
    first=Trainer(overrides=args)
    def interrupt_after_epoch(tr):
        sync_run(tr.save_dir,drive_run,preserve_resume=True)
        if tr.epoch==0: raise ProbeInterrupted('Intentional epoch-boundary probe interruption')
    first.add_callback('on_fit_epoch_end',interrupt_after_epoch)
    try: first.train()
    except ProbeInterrupted: pass
    else: raise ValueError('PROBE_DID_NOT_INTERRUPT')
    resume=latest_resume(drive_run)
    checkpoint=torch.load(resume,map_location='cpu',weights_only=False)
    require(checkpoint['epoch']==0 and checkpoint['global_step']==3,'PROBE_FIRST_EPOCH_STEPS')
    del first
    torch.cuda.empty_cache()
    build_run_metadata(probe,pretrained,__file__,drive_run,resume_path=resume)
    args.update(model=str(resume),resume=str(resume))
    resumed=Trainer(overrides=args)
    restored={}
    def inspect_restored(tr):
        checks=dict(training_model=state_equal(cpu_tree(unwrap_model(tr.model).state_dict()),checkpoint['training_model_state']),
                    ema=state_equal(cpu_tree(tr.ema.ema.state_dict()),checkpoint['ema'].state_dict()),
                    optimizer=state_equal(cpu_tree(tr.optimizer.state_dict()),checkpoint['optimizer']),
                    scheduler=state_equal(tr.scheduler.state_dict(),checkpoint['scheduler']),
                    scaler=state_equal(tr.scaler.state_dict(),checkpoint['scaler']),
                    stopper=state_equal(vars(tr.stopper),checkpoint['stopper']),
                    rng=state_equal(rng_state(),checkpoint['rng']),
                    sampler=tr.train_loader.sampler.epoch==1,global_step=tr.global_step==3)
        require(all(checks.values()),f'PROBE_RESTORE_MISMATCH:{checks}')
        restored.update(checks)
    resumed.add_callback('on_train_start',inspect_restored)
    resumed.add_callback('on_model_save',lambda tr:sync_run(tr.save_dir,drive_run,preserve_resume=True))
    resumed.train()
    require(resumed.global_step==6 and resumed.epoch==1,'PROBE_RESUMED_STEPS')
    sync_run(run,drive_run)
    report=dict(status='PASS',scope='native YOLO11n CUDA subset diagnostic; not baseline or quality metrics',
                restored=restored,optimizer_updates=6,train_images_per_epoch=6,validation_images=2,
                epochs_completed=2,run_id=probe_id,drive=str(drive_run),main_config=ctx['config'],
                initialization_sha256=sha256(pretrained))
    json_write(drive_run/'resume-probe-report.json',report)
    del resumed,checkpoint;torch.cuda.empty_cache()
    return report


def background_path(ctx,row,key):
    # Deny test before any stat/resolve/read, even for forged dataset metadata.
    require(row['partition'] in ['train','background_holdout'],'BACKGROUND_SPLIT')
    require(row['dataset'] in NEGATIVE_DATASETS and row['image_id'] in ctx['negative_ids'],'BACKGROUND_ALLOWLIST')
    if row['partition']=='train':return base.payload_path(ctx['root'],row,key)
    rel=base.safe_relative(row[key]);role='images' if key=='image' else 'labels'
    require(rel.startswith(f'background_holdout/{role}/'),'HOLDOUT_PATH')
    path=ctx['root']/rel;require(path.resolve().is_relative_to(ctx['root'].resolve()),'HOLDOUT_ESCAPE');return path

def sample_background(ctx,row,epoch=0,draw=0):
    path=background_path(ctx,row,'image');base.label_boxes(ctx,row)
    require(sha256(path)==row['image_sha256'],'BACKGROUND_IMAGE_HASH')
    bgr=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    require(bgr is not None and bgr.shape[:2]==(int(row['height']),int(row['width'])),'BACKGROUND_DECODE')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];empty=np.empty((0,4),dtype=np.float64)
    matrix=None;audit=dict(version=geometry.VERSION,image_id=row['image_id'],epoch=epoch,draw=draw,
        requested=False,applied=False,fallback=False,attempts=0,bbox_count=0,dropped_bbox_count=0)
    if row['partition']=='train' and ctx['config']['augmentation_profile']=='B':
        matrix,_,audit=geometry.choose_transform(empty,(h,w),seed=ctx['config']['seed'],epoch=epoch,draw=draw,
            image_id=row['image_id'],config=aug.aug_config(ctx['config']))
    if matrix is None:matrix=geometry.letterbox_matrix((h,w))
    canvas=geometry.warp_original(rgb,matrix)
    load_sample,_,_=attach_adapter(ctx['root']);pipeline=sys.modules[load_sample.__module__]
    canvas,brightness=pipeline.brightness(canvas,partition='train' if row['partition']=='train' else 'validation',
        profile='detector_s8' if row['partition']=='train' else 'identity',image_id=row['image_id'],
        seed=ctx['config']['seed'],epoch=epoch,draw=draw)
    image=np.ascontiguousarray(canvas.transpose(2,0,1),dtype=np.float32)/np.float32(255.)
    require(np.isfinite(image).all() and image.min()>=0 and image.max()<=1,'BACKGROUND_TENSOR')
    return dict(image=image,rgb=canvas,image_id=row['image_id'],group_id=row['group_id'],partition=row['partition'],
        target=dict(classes=np.empty(0,dtype=np.int64),source_boxes_xyxy=empty,boxes_xyxy=empty,
                    boxes_xywh_normalized=np.empty((0,4),dtype=np.float32)),
        affine=dict(source_shape=[h,w],input_shape=[640,640],method='source_to_canvas_affine',
                    source_to_canvas=matrix.tolist(),scalar_letterbox_inverse_valid=False),
        augmentation=brightness,geometry_audit=audit)

def sample_row(ctx,row,*,epoch=0,draw=0):
    require(row['partition']!='test','TEST_PAYLOAD_FORBIDDEN')
    if row['dataset'] in NEGATIVE_DATASETS:return sample_background(ctx,row,epoch,draw)
    return aug.sample_row(ctx,row,epoch=epoch,draw=draw)

def evaluate_backgrounds(ctx,checkpoint,output,device='0',thresholds=(.25,.4,.5)):
    from ultralytics import YOLO
    from ultralytics.utils.ops import non_max_suppression
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=ctx['background_holdout_rows'];require(len(rows)==109,'BACKGROUND_HOLDOUT_COUNTS')
    require(not {r['group_id'] for r in rows}&{r['group_id'] for r in ctx['rows']['train']},'BACKGROUND_GROUP_LEAK')
    require(Path(checkpoint).is_file(),'CHECKPOINT_MISSING')
    official=YOLO(str(checkpoint));require(official.task=='detect' and official.model.model[-1].nc==1,'PLATE_MODEL_REQUIRED')
    target=torch.device('cpu' if str(device)=='cpu' else 'cuda:'+str(device));model=official.model.to(target).float().eval()
    detailed=[]
    for row in rows:
        sample=sample_background(ctx,row);tensor=torch.from_numpy(sample['image']).unsqueeze(0).to(target)
        with torch.inference_mode():raw=model(tensor);det=non_max_suppression(raw,conf_thres=.001,iou_thres=.7,nc=1,max_det=300)[0]
        scores=det[:,4].detach().cpu().tolist() if len(det) else []
        detailed.append(dict(image_id=row['image_id'],group_id=row['group_id'],scores=scores,
            **{'fp_at_'+str(t):sum(v>=t for v in scores) for t in thresholds}))
    metrics={}
    for t in thresholds:
        values=[r['fp_at_'+str(t)] for r in detailed]
        metrics[str(t)]=dict(false_positive_boxes=sum(values),fp_per_image=sum(values)/len(rows),
            images_with_any_fp=sum(v>0 for v in values),image_fp_rate=sum(v>0 for v in values)/len(rows))
    result=dict(checkpoint_sha256=sha256(checkpoint),images=len(rows),thresholds=metrics,
        input=640,nms_iou=.7,amp=False,labels='AI negative crops',
        scope='development holdout after mining; not sealed final test; no precision/mAP claimed on all-negative set',
        test_evaluated=False)
    json_write(output/'background-metrics.json',result);json_write(output/'background-predictions.json',detailed)
    del official,model
    if target.type=='cuda':torch.cuda.empty_cache()
    return result
