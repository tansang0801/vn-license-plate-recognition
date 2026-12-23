"""Separate A/B runtime on the sealed candidate; legacy adapter stays untouched."""
from __future__ import annotations
import json
from copy import deepcopy
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import street_plate_runtime as base
import plate_geometry_augmentation as geometry

VERSION = 'street-aug-runtime/1'
require, sha256, json_write = base.require, base.sha256, base.json_write
extract_bundle, attach_adapter, audit_inputs = base.extract_bundle, base.attach_adapter, base.audit_inputs
normalized_batch, make_validator = base.normalized_batch, base.make_validator
atomic_copy, check_resume_fingerprint = base.atomic_copy, base.check_resume_fingerprint


def sync_run(run_dir, drive_dir, preserve_resume=False):
    base.sync_run(run_dir, drive_dir, preserve_resume)
    for pattern in ('*.log', 'inputs/*.png'):
        for p in Path(run_dir).glob(pattern):
            target = Path(drive_dir)/p.relative_to(run_dir)
            if p.is_file() and p.resolve() != target.resolve():
                atomic_copy(p, target)


def aug_config(config):
    require(config.get('augmentation_profile') in ('A', 'B'), 'Chọn augmentation_profile A hoặc B.')
    return geometry.validate(config['geometry_augmentation'])


def prepare_context(root, work, config, qa_root=None):
    aug_config(config)
    ctx = base.prepare_context(root, work, deepcopy(config), qa_root)
    json_write(ctx['work']/'augmentation-config.json',
               {'runtime_version': VERSION, 'geometry_version': geometry.VERSION,
                'profile': config['augmentation_profile'], 'geometry': aug_config(config),
                'brightness': 'sealed detector_s8 V gain0.8–1.2; same RNG as A',
                'target_policy': 'retain all boxes; resample visibility<0.9/side<2px; fallback sealed geometry'})
    return ctx


def sample_row(ctx, row, *, epoch=0, draw=0):
    if row.get('dataset') in base.NEGATIVE_DATASETS:
        from colab_street_finetune import sample_background
        return sample_background(ctx,row,epoch,draw)
    # Guard BEFORE stat/resolve/read on test payload, including diagnostic calls.
    base.payload_path(ctx['root'], row, 'image')
    load_sample, read_verified, _ = attach_adapter(ctx['root'])
    partition = row['partition']
    config = aug_config(ctx['config'])
    identity = partition != 'train' or ctx['config']['augmentation_profile'] == 'A'
    if identity:
        sample = load_sample(ctx['root'], row, task='detection', shape=(640, 640),
                             augmentation='detector_s8' if partition == 'train' else 'identity',
                             seed=ctx['config']['seed'], epoch=epoch, draw=draw)
        sample['geometry_audit'] = dict(version=geometry.VERSION, image_id=row['image_id'], epoch=epoch,
                                       draw=draw, requested=False, applied=False, fallback=False, attempts=0,
                                       bbox_count=len(sample['target']['source_boxes_xyxy']), dropped_bbox_count=0)
        return sample
    labels = base.label_boxes(ctx, row)
    w, h = int(row['width']), int(row['height'])
    source_boxes = np.column_stack(((labels[:, 0]-labels[:, 2]/2)*w, (labels[:, 1]-labels[:, 3]/2)*h,
                                   (labels[:, 0]+labels[:, 2]/2)*w, (labels[:, 1]+labels[:, 3]/2)*h))
    matrix, mapped, audit = geometry.choose_transform(source_boxes, (h, w), seed=ctx['config']['seed'],
                                                     epoch=epoch, draw=draw, image_id=row['image_id'], config=config)
    if matrix is None:
        sample = load_sample(ctx['root'], row, task='detection', shape=(640, 640),
                             augmentation='detector_s8', seed=ctx['config']['seed'], epoch=epoch, draw=draw)
        sample['geometry_audit'] = audit
        return sample
    payload = read_verified(ctx['root'], row['image'], row['image_sha256'])
    bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(bgr is not None and bgr.shape[:2] == (h, w), 'Decode/kích thước ảnh sai.')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas = geometry.warp_original(rgb, matrix)
    pipeline = sys.modules[load_sample.__module__]
    canvas, brightness_audit = pipeline.brightness(canvas, partition='train', profile='detector_s8',
                                                  image_id=row['image_id'], seed=ctx['config']['seed'], epoch=epoch, draw=draw)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)/np.float32(255)
    require(len(mapped) == len(source_boxes) and np.isfinite(tensor).all(), 'Augmentation làm mất nhãn/tensor sai.')
    return dict(image=tensor, rgb=canvas, image_id=row['image_id'], group_id=row['group_id'], partition=partition,
                target={'classes': np.zeros(len(mapped), dtype=np.int64), 'source_boxes_xyxy': source_boxes,
                        'boxes_xyxy': mapped, 'boxes_xywh_normalized': geometry.xyxy_normalized(mapped)},
                affine={'source_shape': [h, w], 'input_shape': [640, 640], 'method': 'source_to_canvas_affine',
                        'source_to_canvas': matrix.tolist(), 'scalar_letterbox_inverse_valid': False},
                augmentation=brightness_audit, geometry_audit=audit)


class AugDataset(base.PlateDataset):
    def __getitem__(self, index):
        row = self.rows[index]
        # Repeated street rows (street_repeat) carry _repeat=0..N-1 so each copy draws its own augmentation.
        sample = sample_row(self.ctx, row, epoch=self.epoch, draw=int(row.get('_repeat', 0)))
        a = sample['affine']
        ratio_pad = ((a['sx'], a['sy']), (a['pad_left'], a['pad_top'])) if 'sx' in a else None
        boxes = sample['target']['boxes_xywh_normalized']
        return dict(img=torch.from_numpy(sample['image']), bboxes=torch.tensor(boxes, dtype=torch.float32),
                    cls=torch.zeros((len(boxes), 1)), batch_idx=torch.zeros(len(boxes), dtype=torch.int64),
                    im_file=self.im_files[index], ori_shape=tuple(a['source_shape']), resized_shape=(640, 640),
                    ratio_pad=ratio_pad, geometry_audit=sample['geometry_audit'])

    @staticmethod
    def collate_fn(samples):
        out = base.PlateDataset.collate_fn(samples)
        out['geometry_audit'] = [s['geometry_audit'] for s in samples]
        return out


def make_loader(ctx, partition, batch, workers=0):
    require(partition in ('train', 'validation'), 'Không tạo loader test.')
    require(type(batch) is int and batch > 0, 'Batch phải là số nguyên dương.')
    if partition == 'validation':
        return base.make_loader(ctx, partition, batch, workers)
    dataset = AugDataset(ctx, partition)
    sampler = base.EpochSampler(dataset, ctx['config']['seed'], True)
    return base.EpochLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                            persistent_workers=False, pin_memory=torch.cuda.is_available(), collate_fn=dataset.collate_fn)


def make_trainer(ctx):
    Parent = base.make_trainer(ctx)

    class AugTrainer(Parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback('on_train_epoch_start', lambda tr: tr.reset_aug_stats())
            self.add_callback('on_fit_epoch_end', lambda tr: tr.save_aug_stats())

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode='train'):
            require(rank in (-1, 0) and mode in ('train', 'val'), 'Chỉ một GPU train/val.')
            part = 'train' if mode == 'train' else 'validation'
            require(str(dataset_path) == str(ctx['work']/f'{part}.txt'), 'Trainer path lệch filelist.')
            return make_loader(ctx, part, batch_size, self.args.workers)

        def reset_aug_stats(self):
            self._aug_counts = dict(seen_images=0, geometry_requested=0, geometry_applied=0,
                                    fallback_images=0, rejected_attempts=0, bbox_seen=0, bbox_dropped=0,
                                    bbox_clipped=0, optimizer_updates=0)
            self._aug_examples = []

        def optimizer_step(self):
            super().optimizer_step()
            if hasattr(self, '_aug_counts'):
                self._aug_counts['optimizer_updates'] += 1

        def preprocess_batch(self, batch):
            require(not self.args.multi_scale and not self.amp, 'Không xử lý lần hai/multi_scale/AMP.')
            if hasattr(self, '_aug_counts'):
                for a in batch['geometry_audit']:
                    for k, v in dict(seen_images=1, geometry_requested=int(a['requested']),
                                     geometry_applied=int(a['applied']), fallback_images=int(a['fallback']),
                                     rejected_attempts=len(a.get('rejected', [])), bbox_seen=a['bbox_count'],
                                     bbox_dropped=a.get('dropped_bbox_count', 0), bbox_clipped=a.get('clipped_bbox_count', 0)).items():
                        self._aug_counts[k] += v
                    if len(self._aug_examples) < 8:
                        self._aug_examples.append(a)
            return normalized_batch(batch, self.device)

        def save_aug_stats(self):
            if not hasattr(self, '_aug_counts'):
                return
            path = self.save_dir/'augmentation-epochs.json'
            history = json.loads(path.read_text()) if path.is_file() else {}
            history[str(self.epoch+1)] = dict(self._aug_counts, epoch=self.epoch+1,
                                            profile=ctx['config']['augmentation_profile'], seed=ctx['config']['seed'])
            json_write(path, history)
            json_write(self.save_dir/f'augmentation-samples-epoch{self.epoch+1:03d}.json', self._aug_examples)
    return AugTrainer


def training_args(ctx, pretrained):
    aug_config(ctx['config'])
    return base.training_args(ctx, pretrained)  # Stock augmentation stays zero: our loader owns geometry.


def source_hashes():
    return {Path(p).name: sha256(p) for p in (__file__, geometry.__file__, base.__file__)}


def fingerprint(ctx, pretrained, helper_path=None):
    fp = dict(base.fingerprint(ctx, pretrained, base.__file__))
    fp.update(augmentation_version=VERSION, geometry_version=geometry.VERSION, extension_sources=source_hashes(),
              augmentation_profile=ctx['config']['augmentation_profile'], geometry_augmentation=aug_config(ctx['config']))
    return fp


def build_run_metadata(ctx, pretrained, helper_path, drive_run, resume_path=None):
    run = Path(ctx['config']['run_root'])/ctx['config']['run_id']
    require(not run.resolve().is_relative_to(ctx['root']) and not ctx['root'].is_relative_to(run.resolve()),
            'Run phải tách khỏi dataset.')
    current = fingerprint(ctx, pretrained)
    if resume_path:
        old_path = Path(drive_run)/'run-fingerprint.json'
        require(old_path.is_file(), 'Thiếu fingerprint trên Drive.')
        check_resume_fingerprint(json.loads(old_path.read_text()), current)
        ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)
        require(ckpt.get('optimizer') is not None and 0 <= ckpt.get('epoch', -1) < ctx['config']['epochs']-1,
                'Checkpoint strip/hoàn tất; không resume.')
        del ckpt
        for p in (Path(drive_run)).glob('augmentation-*.json'):
            atomic_copy(p, run/p.name)
    else:
        require(not (run/'weights').exists() and not (Path(drive_run)/'weights').exists(), 'Run đã có checkpoint. Chọn RUN_ID mới hoặc resume.')
    run.mkdir(parents=True, exist_ok=True)
    json_write(run/'run-fingerprint.json', current)
    json_write(run/'execution.json', dict(config=ctx['config'], data_yaml=str(ctx['yaml']),
                                        selected_counts={p: len(rr) for p, rr in ctx['rows'].items()},
                                        pretrained_path=str(pretrained), resume_path=str(resume_path) if resume_path else None,
                                        test_payload_reads=0, optimizer_steps_during_authoring=0))
    inputs = run/'inputs'
    inputs.mkdir(exist_ok=True)
    for p in ctx['work'].glob('*'):
        if p.is_file() and p.suffix in ('.json', '.txt', '.yaml', '.png'):
            atomic_copy(p, inputs/p.name)
    for p in (__file__, geometry.__file__, base.__file__):
        atomic_copy(p, inputs/Path(p).name)
    for p in (ctx['root']/'runtime/scripts').glob('*.py'):
        atomic_copy(p, inputs/p.name)
    import csv
    with (inputs/'used-membership.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(ctx['all_rows'][0]))
        writer.writeheader()
        writer.writerows(ctx['rows']['train']+ctx['rows']['validation'])
    sync_run(run, drive_run)
    return run
