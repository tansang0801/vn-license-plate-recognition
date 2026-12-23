"""Frozen 209-image combined addition + replay of the sealed parent; no test loader."""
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
import colab_plate_runtime as base
import colab_plate_aug_runtime as aug
import plate_geometry_augmentation as geometry

VERSION = 'hardcase-finetune/2'
PARENT_ZIP_SHA = 'd755dfce3aaa03745a8ae633fb268d7195356379083f5d412471f1fbdd7259fa'
SUPPLEMENT_ZIP_SHA = '3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2'
SUPPLEMENT_MANIFEST_SHA = '9737677539adadf1f150456787acb8332f72668582ade815111a4cbdd8a02d70'
SUPPLEMENT_CHECKSUMS_SHA = 'da259ee364662b8e55677bec7c16bcdf7f54b3981cc640d86bef97443c61e5d9'
INITIAL_SHA = '0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3'
SOURCE_COMMIT = 'bf4668affcacc61f390f0f3fcdb456ae0fcf6875'
require, sha256, json_write = base.require, base.sha256, base.json_write
atomic_copy, normalized_batch = base.atomic_copy, base.normalized_batch
attach_adapter, sample_row, make_validator = base.attach_adapter, aug.sample_row, base.make_validator
check_resume_fingerprint = base.check_resume_fingerprint


def extract_supplement(archive, dest):
    archive, dest = Path(archive), Path(dest)
    require(sha256(archive) == SUPPLEMENT_ZIP_SHA, 'SUPPLEMENT_ZIP_HASH')
    require(not dest.exists(), 'SUPPLEMENT_DEST_EXISTS: choose a new stage directory')
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), 'DUPLICATE_ZIP_ENTRY')
        manifest = z.read('manifest.json')
        require(hashlib.sha256(manifest).hexdigest() == SUPPLEMENT_MANIFEST_SHA, 'SUPPLEMENT_MANIFEST_HASH')
        rows = json.loads(manifest)['rows']
        raw_checks=z.read('checksums.json')
        require(hashlib.sha256(raw_checks).hexdigest()==SUPPLEMENT_CHECKSUMS_SHA,'SUPPLEMENT_CHECKSUMS_HASH')
        expected=set(json.loads(raw_checks))|{'checksums.json'}
        require(set(names) == expected, 'SUPPLEMENT_UNEXPECTED_ENTRY')
        for info in z.infolist():
            base.safe_relative(info.filename)
            require(not info.is_dir() and (info.external_attr >> 16) & 0o170000 != 0o120000, 'ZIP_LINK_OR_DIRECTORY')
        require(shutil.disk_usage(dest.parent).free > sum(i.file_size for i in z.infolist())*1.15, 'DISK_SPACE')
        dest.mkdir()
        for name in names:
            out = dest/name
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, out.open('xb') as target:
                shutil.copyfileobj(source, target, 1048576)
    validate_supplement(dest)
    json_write(dest/'stage-complete.json', {'archive_sha256': SUPPLEMENT_ZIP_SHA})


def stage(archive, dest, local_zip, kind):
    """Require the exact uploaded file; copy+hash locally before allowlisted extraction."""
    archive, dest, local_zip = Path(archive), Path(dest), Path(local_zip)
    require(archive.is_file(), f'ARCHIVE_NOT_FOUND: {archive}. Upload the named ZIP to this Google account.')
    require(kind in ('parent', 'supplement'), 'STAGE_KIND')
    expected = PARENT_ZIP_SHA if kind == 'parent' else SUPPLEMENT_ZIP_SHA
    if not local_zip.is_file() or sha256(local_zip) != expected:
        require(shutil.disk_usage(local_zip.parent).free > archive.stat().st_size*2.3, 'DISK_SPACE')
        atomic_copy(archive, local_zip)
    require(sha256(local_zip) == expected, f'ARCHIVE_HASH_MISMATCH: {archive}')
    marker = dest/'stage-complete.json'
    if dest.exists():
        require(marker.is_file() and json.loads(marker.read_text())['archive_sha256'] == expected,
                f'PARTIAL_OR_DIFFERENT_STAGE: {dest}; choose a new destination; no automatic deletion')
    else:
        if kind == 'parent':
            base.extract_bundle(local_zip, dest)
            json_write(marker, {'archive_sha256': expected})
        else:
            extract_supplement(local_zip, dest)
    return dest


def validate_supplement(root):
    root=Path(root)
    require(sha256(root/'manifest.json')==SUPPLEMENT_MANIFEST_SHA,'SUPPLEMENT_MANIFEST_HASH')
    require(sha256(root/'checksums.json')==SUPPLEMENT_CHECKSUMS_SHA,'SUPPLEMENT_CHECKSUMS_HASH')
    checks=json.loads((root/'checksums.json').read_text(encoding='utf-8'))
    for rel,digest in checks.items():
        base.safe_relative(rel)
        require(sha256(root/rel)==digest,f'SUPPLEMENT_HASH:{rel}')
    obj=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    rows=obj['rows']
    require(obj['schema']=='combined-plate-train-supplement/2' and len(rows)==209,'SUPPLEMENT_VERSION_COUNT')
    require(len({r['image_id'] for r in rows})==209,'SUPPLEMENT_DUPLICATE_IDS')
    require(len({r['decoded_pixel_sha256'] for r in rows})==209,'SUPPLEMENT_DUPLICATE_PIXELS')
    human=0;ai=0;draft=0;overlap=0
    for r in rows:
        d=r['decision']
        require(r['included'] is True and d['partition']=='train' and d['group_id'].strip(),'SUPPLEMENT_INCLUSION_SPLIT')
        if r['annotation_origin']=='user_reviewed':
            require(r['human_approved'] is True and d['status']=='approved' and d['reviewer'].strip()
                    and all(d[k] is True for k in ('real_confirmed','all_instances_confirmed','group_confirmed'))
                    and d['image_sha256']==r['image_sha256'],'SUPPLEMENT_HUMAN_DECISION')
            human+=1
        else:
            require(r['annotation_origin']=='ai_visual_localization' and r['human_approved'] is False
                    and r['user_requested_inclusion'] is True and d['status']=='included_by_user_request'
                    and d['detector_boxes_used'] is False,'SUPPLEMENT_AI_PROVENANCE')
            ai+=1;draft+=r['prior_annotation_status']=='needs_review'
            overlap+=r['overlap_screen']['integration_status']!='candidate_new_train'
        for key,prefix,exts in [('export_image','images/train/',{'.png','.jpg','.jpeg','.webp'}),('export_label','labels/train/',{'.txt'})]:
            rel=base.safe_relative(r[key]);path=Path(rel)
            require(rel.startswith(prefix) and path.stem==r['image_id'] and path.suffix.lower() in exts,'SUPPLEMENT_SPLIT_PATH')
        require(checks[r['export_image']]==r['image_sha256'] and checks[r['export_label']]==r['label_sha256'],'SUPPLEMENT_ROW_HASH')
        text=(root/r['export_label']).read_text(encoding='ascii')
        values=np.asarray([v.split()[1:] for v in text.splitlines() if v.strip()],dtype=float)
        require(values.shape==(len(d['boxes']),4) and len(values)>0,'SUPPLEMENT_LABEL_COUNT')
        require(all(v.split()[0]=='0' for v in text.splitlines() if v.strip()),'SUPPLEMENT_CLASS')
        wh=np.array([r['width'],r['height']]);lo=(values[:,:2]-values[:,2:]/2)*wh;hi=(values[:,:2]+values[:,2:]/2)*wh
        xyxy=np.column_stack((lo,hi))
        require(np.isfinite(xyxy).all() and (values[:,2:]>0).all() and (lo>=-1e-5).all() and (hi<=wh+1e-5).all()
                and np.max(np.abs(xyxy-np.asarray(d['boxes'])))<1e-4,'SUPPLEMENT_LABEL_ROUNDTRIP')
    require((human,ai,draft,overlap)==(74,135,50,14),'SUPPLEMENT_PROVENANCE_COUNTS')
    require(sum(len(r['decision']['boxes']) for r in rows)==639,'SUPPLEMENT_BOX_COUNT')
    return rows,checks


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


def prepare_context(parent, supplement, merged, work, config, integration_audit, qa_root=None):
    require(config['cohort'] == 'merged' and config['model'] == 'yolo11n.pt', 'FINETUNE_MODEL_COHORT')
    require(config['supplement_repeat'] == 1, 'This version uses one occurrence of each image per epoch')
    require(config['batch'] == config['nbs'] and config['batch'] > 0, 'NBS_EQUALS_BATCH: epoch resume has no pending accumulated gradients')
    require(integration_audit['parent_master_sha256'] == base.SEALED['master_split.csv']
            and integration_audit['supplement_manifest_sha256'] == SUPPLEMENT_MANIFEST_SHA
            and integration_audit['supplement_old_pixel_matches'] == []
            and integration_audit['full_old_train_validation_hash_decode_pixel_images'] == 33665
            and integration_audit['test_payload_reads'] == 0, 'INTEGRATION_AUDIT_BINDING')
    parent, supplement, merged, work = map(lambda p:Path(p).resolve(), (parent,supplement,merged,work))
    for a,b in ((parent,merged),(supplement,merged),(work,merged)):
        require(not a.is_relative_to(b) and not b.is_relative_to(a), 'MERGED_ROOT_MUST_BE_SEPARATE')
    parent_ctx = aug.prepare_context(parent, work/'parent-audit', config, qa_root=qa_root)
    added, checks = validate_supplement(supplement)
    require(sorted(r['image_id'] for r in added) == integration_audit['included_ids'], 'SUPPLEMENT_INCLUDED_IDS')
    old_ids = {r['image_id'] for r in parent_ctx['all_rows']}
    old_hashes = {r['image_sha256'] for r in parent_ctx['all_rows']}
    old_groups = {r['group_id'] for r in parent_ctx['all_rows']}
    new_rows = []
    for r in added:
        require(r['image_id'] not in old_ids and r['image_sha256'] not in old_hashes, 'SUPPLEMENT_OLD_DUPLICATE')
        group = 'hc20261016v2:'+r['decision']['group_id']
        require(group not in old_groups, 'SUPPLEMENT_GROUP_COLLISION')
        row = dict.fromkeys(parent_ctx['all_rows'][0], '')
        row.update(image_id='hc20261016v2_'+r['image_id'], group_id=group, partition='train',
                   image='benchmark_dataset/images/train/hc20261016v2_'+r['image_id']+Path(r['export_image']).suffix.lower(),
                   label='benchmark_dataset/labels/train/hc20261016v2_'+r['image_id']+'.txt',
                   image_sha256=r['image_sha256'], label_sha256=checks[r['export_label']],
                   source_image=r['name'], source_label=r['export_label'], dataset='reviewed_hardcases',
                   origin_image_id=r['image_id'], origin_group_id=r['decision']['group_id'],
                   origin_root='combined-supplement-20261016-v002-all135', origin_image=r['export_image'],
                   origin_label=r['export_label'], width=str(r['width']), height=str(r['height']), storage_root='local')
        new_rows.append(row)
    all_rows = parent_ctx['all_rows']+new_rows
    binding = dict(parent=base.SEALED['master_split.csv'], supplement=SUPPLEMENT_MANIFEST_SHA,
                   runtime=VERSION, images=209, boxes=639)
    marker = merged/'integration-complete.json'
    if merged.exists():
        require(marker.is_file() and json.loads(marker.read_text()) == binding,
                'PARTIAL_OR_DIFFERENT_MERGE: choose a new MERGED_ROOT')
    else:
        merged.mkdir(parents=True)
        # Resolve paths against a stable tree: Windows non-strict resolve can race
        # with another thread creating a missing ancestor directory.
        for role in ('images','labels'):
            for part in ('train','validation'):
                (merged/'benchmark_dataset'/role/part).mkdir(parents=True,exist_ok=True)
        def link_parent(item):
            r,key=item
            _link_or_copy(base.payload_path(parent,r,key),base.payload_path(merged,r,key))
        items=((r,key) for r in parent_ctx['rows']['train']+parent_ctx['rows']['validation'] for key in ('image','label'))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(link_parent,items): pass
        for r,s in zip(new_rows, added):
            for key, skey in [('image','export_image'), ('label','export_label')]:
                _link_or_copy(supplement/s[skey], base.payload_path(merged,r,key))
        for rel in base.SEALED:
            if rel.startswith('runtime/'):
                target=merged/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(parent/rel,target)
        write_manifest(merged/'master_split.csv', all_rows)
        json_write(marker, binding)
    require(base.read_rows(merged) == all_rows, 'MERGED_MANIFEST_DRIFT')
    ctx = dict(parent_ctx, root=merged, work=work, all_rows=all_rows,
               rows={'train':parent_ctx['rows']['train']+new_rows, 'validation':parent_ctx['rows']['validation']},
               counts={'train':30151,'validation':3723,'test_metadata_only':3722},
               parent_root=parent, supplement_root=supplement, supplement_rows=new_rows,
               integration_audit=integration_audit)
    for partition, rr in ctx['rows'].items():
        (work/f'{partition}.txt').write_text('\n'.join(str(base.payload_path(merged,r,'image')) for r in rr)+'\n',encoding='utf-8')
    ctx['yaml']=work/'train-val.yaml'
    ctx['yaml'].write_text(yaml.safe_dump(dict(path=str(merged),train=str(work/'train.txt'),
                                            val=str(work/'validation.txt'),nc=1,names=['plate']),sort_keys=False),encoding='utf-8')
    require(len(ctx['rows']['train']) == 30151 and len(ctx['rows']['validation']) == 3723, 'MERGED_COUNTS')
    validate_merged_membership(ctx)
    require(not any('test' in k for k in yaml.safe_load(ctx['yaml'].read_text())), 'TEST_YAML_DISABLED')
    json_write(work/'integration-audit.json', integration_audit)
    json_write(work/'sampling.json',dict(method='one deterministic shuffled pass per epoch; no replacement',
                supplement_repeat=1,old_train=29942,supplement_train=209,
                supplement_fraction=209/30151,unique_train=30151,images_per_full_epoch=30151,
                note='All 209 included once:74 human-reviewed +135 AI-localized,50draft/14overlap flags retained. Not independent evaluation; no negative backgrounds.'))
    atomic_copy(parent_ctx['work']/'augmentation-config.json',work/'augmentation-config.json')
    return ctx


def validate_merged_membership(ctx):
    """No test payload lookup: metadata-only collision and membership checks."""
    ids,paths,groups,hashes=set(),set(),{},{}
    for r in ctx['all_rows']:
        require(r['partition'] in ('train','validation','test'), 'SPLIT_NAME')
        require(r['image_id'] not in ids, 'MERGED_ID_COLLISION');ids.add(r['image_id'])
        for key in ('image','label'):
            require(r[key] not in paths, 'MERGED_PATH_COLLISION');paths.add(r[key])
        for key, mapping in [('group_id',groups),('image_sha256',hashes)]:
            require(mapping.setdefault(r[key],r['partition']) == r['partition'], 'MERGED_CROSS_SPLIT')
    require(ctx['rows']['validation'] == [r for r in ctx['all_rows'] if r['partition']=='validation'], 'VALIDATION_MEMBERSHIP')
    require(len(ctx['supplement_rows']) == 209 and all(r['partition']=='train' for r in ctx['supplement_rows']), 'SUPPLEMENT_SPLIT')


def audit_inputs(ctx, full_hash=True, sample_n=48):
    require(full_hash is True, 'FULL_HASH_CHECK_REQUIRED_FOR_THIS_INTEGRATION')
    def check_row(r):
        count=len(base.label_boxes(ctx,r))
        payload = attach_adapter(ctx['root'])[1](ctx['root'],r['image'],r['image_sha256'])
        rgb = cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        require(rgb is not None and rgb.shape[:2] == (int(r['height']),int(r['width'])), 'IMAGE_DECODE_DIMENSIONS')
        return count
    bbox_count=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,count in enumerate(pool.map(check_row,ctx['rows']['train']+ctx['rows']['validation']),1):
            bbox_count+=count
            if i%5000==0: print(f'Audit {i}/33874',flush=True)
    require(bbox_count == 34439, 'MERGED_BBOX_COUNT')
    result=dict(pairs=33874,image_hashes=33874,label_hashes=33874,decoded_images=33874,bbox_count=bbox_count,
                old_train=29942,supplement_train=209,validation=3723,test_payload_reads=0,
                full_image_hash=True,old_semantic_status='QA_PENDING',supplement_status='74 human-reviewed +135 AI-localized; flags retained',
                same_scene_independence_proved=False)
    json_write(ctx['work']/'input-audit.json',result)
    return result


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
    return {**aug.source_hashes(),Path(__file__).name:sha256(__file__)}


def fingerprint(ctx, pretrained, helper_path=None):
    fp=aug.fingerprint(ctx,pretrained)
    args=training_args(ctx,pretrained)
    fp.update(dataset_version='20261016-hardcases-v002',master_sha256=sha256(ctx['root']/'master_split.csv'),
              parent_master_sha256=base.SEALED['master_split.csv'],supplement_manifest_sha256=SUPPLEMENT_MANIFEST_SHA,
              integration_audit_sha256=hashlib.sha256(json.dumps(ctx['integration_audit'],sort_keys=True).encode()).hexdigest(),
              extension_sources=source_hashes(),helper_sha256=sha256(__file__),
              hyperparameters={k:v for k,v in args.items() if k not in ('data','model','project','name','device','exist_ok')},
              purpose='new fine-tune from current augmentation-B best; epoch-boundary full-state resume',
              supplement_repeat=1,supplement_images=209,supplement_boxes=639,
              selected_counts={p:len(rr) for p,rr in ctx['rows'].items()},
              diagnostic_probe=bool(ctx['config'].get('diagnostic_probe')),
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
            self._aug_counts.update(old_seen=0,supplement_seen=0)
            self._lr_min=None;self._lr_max=None

        def preprocess_batch(self,batch):
            for a in batch['geometry_audit']:
                key='supplement_seen' if a['image_id'].startswith('hc20261016v2_') else 'old_seen'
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
    write_manifest(inputs/'used-membership.csv',ctx['rows']['train']+ctx['rows']['validation'])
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

    Four real train images (2 parent +2 additions), 2 validation images. No main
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
    rows=dict(train=ctx['rows']['train'][:2]+[ctx['supplement_rows'][0],ctx['supplement_rows'][74]],validation=ctx['rows']['validation'][:2])
    probe=dict(ctx,config=cfg,work=work,rows=rows,yaml=work/'train-val.yaml')
    for part,rr in rows.items():
        (work/f'{part}.txt').write_text('\n'.join(str(base.payload_path(ctx['root'],r,'image')) for r in rr)+'\n',encoding='utf-8')
    probe['yaml'].write_text(yaml.safe_dump(dict(path=str(ctx['root']),train=str(work/'train.txt'),
        val=str(work/'validation.txt'),nc=1,names=['plate'])),encoding='utf-8')
    json_write(work/'probe-scope.json',dict(diagnostic_only=True,train_images=4,validation_images=2,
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
    require(checkpoint['epoch']==0 and checkpoint['global_step']==2,'PROBE_FIRST_EPOCH_STEPS')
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
                    sampler=tr.train_loader.sampler.epoch==1,global_step=tr.global_step==2)
        require(all(checks.values()),f'PROBE_RESTORE_MISMATCH:{checks}')
        restored.update(checks)
    resumed.add_callback('on_train_start',inspect_restored)
    resumed.add_callback('on_model_save',lambda tr:sync_run(tr.save_dir,drive_run,preserve_resume=True))
    resumed.train()
    require(resumed.global_step==4 and resumed.epoch==1,'PROBE_RESUMED_STEPS')
    sync_run(run,drive_run)
    report=dict(status='PASS',scope='native YOLO11n CUDA subset diagnostic; not baseline or quality metrics',
                restored=restored,optimizer_updates=4,train_images_per_epoch=4,validation_images=2,
                epochs_completed=2,run_id=probe_id,drive=str(drive_run),main_config=ctx['config'],
                initialization_sha256=sha256(pretrained))
    json_write(drive_run/'resume-probe-report.json',report)
    del resumed,checkpoint;torch.cuda.empty_cache()
    return report
