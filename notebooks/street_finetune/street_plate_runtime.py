"""Portable manifest-only YOLO trainer for the sealed 20261007-v001 candidate.

Embedded verbatim in the notebook. Dataset/source/test payloads are never written.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sys
import zipfile
from copy import copy
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

NEGATIVE_DATASETS = ('bdd_ai_background', 'street_tile_background')
SEALED = {
    'master_split.csv': '074344c79d78759bf85d029550229fccc2a5ff7e736cd176d4ceff0afea4c599',
    'data.yaml': 'bf45d57a814a69e33ad0e13f3f3aa8f493873513679ce2aaa1dda721b8519bab',
    'execution-contract.json': '93bcec3efc32c5f61cb960cfd112d45b53f8087f3319116f4fc03009e83940f0',
    'validation.json': '5431ae96e1c77aed45e4a1fdecd138fec96bdfb851909ee5ad2f37573adf22e1',
    'runtime/scripts/plate_input_pipeline.py': 'e98846ed48c187f9a1f6c90e798ce17876a7bf09364b3468dc6251a35b8093d1',
    'runtime/scripts/vnlp_snapshot.py': '4ca07d9edb5e04fd54a94d33bd17ad2fe188ba8ca3c96bbd5ac9349ff6b00d2c',
    'runtime/requirements-input.txt': '03175acbeb480dc351bd4114b29c745f771887117756faec1c5a1bf94fbafc93',
}
META_EXTRA = {
    'qa/summary.json', 'qa/visual-review.json', 'qa/partial-plate-review-queue.csv',
    'docs/kiem-tra-khop-anh-nhan-ban-gop-2026-10-08.md',
    'docs/gop-vnlp-archive9-2026-10-07.md', 'bundle-index.json',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def safe_relative(value):
    require(isinstance(value, str) and value and '\\' not in value and ':' not in value,
            f'Đường dẫn tương đối không hợp lệ: {value!r}')
    p = PurePosixPath(value)
    require(not p.is_absolute() and all(x not in ('', '.', '..') for x in value.split('/')),
            f'Đường dẫn không hợp lệ: {value!r}')
    return value


def payload_path(root, row, key):
    # This guard precedes even a filesystem stat of the row payload.
    require(row['partition'] in ('train', 'validation'), 'Không cho phép đọc payload test.')
    rel = safe_relative(row[key])
    part = row['partition']
    role = 'images' if key == 'image' else 'labels'
    require(rel.startswith(f'benchmark_dataset/{role}/{part}/'), 'Payload nằm ngoài split được phép.')
    path = Path(root) / rel
    require(path.resolve().is_relative_to(Path(root).resolve()), 'Payload thoát khỏi DATA_ROOT.')
    return path


def read_rows(root):
    with (Path(root) / 'master_split.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate_membership(rows):
    ids, images, labels = set(), set(), set()
    groups, hashes = {}, {}
    for r in rows:
        require(r['partition'] in ('train', 'validation', 'test'), 'Partition lạ.')
        require(r['image_id'] not in ids, 'image_id trùng hoặc chéo split.')
        ids.add(r['image_id'])
        for key, seen in [('image', images), ('label', labels)]:
            require(r[key] not in seen, f'{key} trùng trong manifest.')
            seen.add(r[key])
        for key, mapping in [('group_id', groups), ('image_sha256', hashes)]:
            old = mapping.setdefault(r[key], r['partition'])
            require(old == r['partition'], f'{key} chéo partition: {r[key]}')
    counts = {p: sum(r['partition'] == p for r in rows) for p in ('train', 'validation', 'test')}
    require(counts == {'train': 29942, 'validation': 3723, 'test': 3722}, f'Sai số lượng: {counts}')
    require(sum(r['dataset'] == 'archive9' and r['partition'] == 'train' for r in rows) == 158,
            'Sai membership archive9.')
    return counts


def extract_bundle(archive, dest):
    """Only extract manifest-allowlisted train/validation and named metadata."""
    archive, dest = Path(archive), Path(dest)
    require(not dest.exists(), f'Đích giải nén đã tồn tại: {dest}; chọn thư mục mới hoặc dùng dữ liệu đã có.')
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [i.filename for i in entries]
        require(len(names) == len(set(names)), 'ZIP có entry trùng.')
        require('master_split.csv' in names, 'ZIP phải có master_split.csv ngay ở gốc.')
        require(hashlib.sha256(z.read('master_split.csv')).hexdigest() == SEALED['master_split.csv'], 'Hash manifest ZIP sai.')
        rows = list(csv.DictReader(z.read('master_split.csv').decode('utf-8-sig').splitlines()))
        validate_membership(rows)
        allowed = set(SEALED) | META_EXTRA
        for r in rows:
            if r['partition'] in ('train', 'validation'):
                for k in ('image', 'label'):
                    # Pure path validation, before extracting any payload.
                    allowed.add(safe_relative(r[k]))
        require(set(names) == allowed, f'ZIP thiếu/thừa tệp: missing={sorted(allowed-set(names))[:8]}, extra={sorted(set(names)-allowed)[:8]}')
        total = sum(i.file_size for i in entries)
        dest.parent.mkdir(parents=True, exist_ok=True)
        require(shutil.disk_usage(dest.parent).free > total * 1.15, 'Không đủ dung lượng giải nén (cần thêm 15% dự phòng).')
        for info in entries:
            safe_relative(info.filename)
            require(not info.is_dir() and (info.external_attr >> 16) & 0o170000 != 0o120000, 'ZIP chứa directory/symlink.')
        # Leave partial extraction explicit if interrupted: never mark it complete.
        dest.mkdir()
        for index, info in enumerate(entries, 1):
            target = dest / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open('xb') as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if index % 10000 == 0:
                print(f'Đã giải nén {index}/{len(entries)} tệp')
    return dest


@lru_cache(maxsize=4)
def attach_adapter(root):
    require(__import__('importlib.metadata', fromlist=['version']).version('ultralytics') == '8.3.241',
            'Adapter yêu cầu ultralytics==8.3.241; không tự nâng phiên bản.')
    runtime = str(Path(root) / 'runtime')
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        from scripts import plate_input_pipeline as pipeline, vnlp_snapshot as snapshot
    finally:
        sys.dont_write_bytecode = old_bytecode
    require(sha256(Path(pipeline.__file__)) == SEALED['runtime/scripts/plate_input_pipeline.py'] and
            sha256(Path(snapshot.__file__)) == SEALED['runtime/scripts/vnlp_snapshot.py'],
            'Module scripts trong bộ nhớ khác adapter đã chốt; restart session để nạp đúng runtime.')
    return pipeline.load_sample, pipeline.read_verified, pipeline.inverse_boxes


def prepare_context(root, work, config, qa_root=None):
    root, work = Path(root).resolve(), Path(work).resolve()
    require(not work.is_relative_to(root) and not root.is_relative_to(work), 'WORK_ROOT phải tách khỏi DATA_ROOT.')
    for name, expected in SEALED.items():
        require((root / name).is_file(), f'Thiếu tệp: {root / name}')
        require(sha256(root / name) == expected, f'Hash metadata/runtime thay đổi: {name}')
    rows = read_rows(root)
    counts = validate_membership(rows)
    cohort = config['cohort']
    require(cohort in ('merged', 'vnlp_only'), 'COHORT phải là merged hoặc vnlp_only.')
    selected = {p: [r for r in rows if r['partition'] == p and
                   (p != 'train' or cohort == 'merged' or r['dataset'] == 'vnlp')]
                for p in ('train', 'validation')}
    require(len(selected['train']) == (29942 if cohort == 'merged' else 29784), 'Sai số lượng cohort train.')
    work.mkdir(parents=True, exist_ok=True)
    for p, rr in selected.items():
        for r in rr:
            im, lb = payload_path(root, r, 'image'), payload_path(root, r, 'label')
            require(im.stem == lb.stem, f'Tên cặp không khớp: {im.name}, {lb.name}')
            require(im.is_file() and lb.is_file(), f'Thiếu ảnh/nhãn: {im}, {lb}')
        (work / f'{p}.txt').write_text('\n'.join(str(payload_path(root, r, 'image')) for r in rr) + '\n', encoding='utf-8')
    dataset_yaml = work / 'train-val.yaml'
    dataset_yaml.write_text(yaml.safe_dump({'path': str(root), 'train': str(work/'train.txt'),
                                         'val': str(work/'validation.txt'), 'nc': 1, 'names': ['plate']}, sort_keys=False), encoding='utf-8')
    qa_root = Path(qa_root) if qa_root else root/'qa'
    for name in ('summary.json', 'visual-review.json', 'partial-plate-review-queue.csv'):
        require((qa_root/name).is_file(), f'Thiếu hồ sơ QA: {qa_root/name}')
    with (qa_root/'partial-plate-review-queue.csv').open(encoding='utf-8-sig', newline='') as f:
        queue = list(csv.DictReader(f))
    require(len(queue) == 26, 'Queue QA không có đúng 26 ứng viên.')
    indexed = {r['image']: r for r in rows if r['partition'] in ('train','validation')}
    for q in queue:
        require(q['image'] in indexed and all(q[k] == indexed[q['image']][k] for k in ('label','image_sha256','label_sha256')),
                f'Queue QA lệch manifest: {q["sample_id"]}')
    if (root/'bundle-index.json').exists():
        bundle = json.loads((root/'bundle-index.json').read_text(encoding='utf-8'))
        for rel, expected in bundle['metadata_sha256'].items():
            require(rel in set(SEALED) | (META_EXTRA-{'bundle-index.json'}), 'Bundle index chứa đường dẫn ngoài metadata.')
            require(sha256(root / rel) == expected, f'Hash metadata bundle sai: {rel}')
    attach_adapter(root)
    return {'root': root, 'work': work, 'config': dict(config), 'rows': selected, 'all_rows': rows,
            'counts': counts, 'yaml': dataset_yaml, 'queue': queue, 'qa_root': qa_root}


def label_boxes(ctx, row):
    if row.get('dataset') in NEGATIVE_DATASETS:
        from colab_street_finetune import background_path
        path=background_path(ctx,row,'label')
        require(sha256(path)==row['label_sha256']==hashlib.sha256(b'').hexdigest(),'BACKGROUND_LABEL_HASH')
        require(path.read_bytes()==b'','BACKGROUND_LABEL_NOT_EMPTY')
        return np.empty((0,4),dtype=np.float64)
    payload_path(ctx['root'], row, 'label')
    _, read_verified, _ = attach_adapter(ctx['root'])
    values = [line.split() for line in read_verified(ctx['root'], row['label'], row['label_sha256']).decode('utf-8').splitlines() if line.strip()]
    require(values and all(len(v) == 5 and v[0] == '0' for v in values), f'Nhãn sai định dạng/lớp: {row["label"]}')
    a = np.array([v[1:] for v in values], dtype=np.float64)
    require(np.isfinite(a).all() and (a[:, 2:] > 0).all(), f'Bbox không hợp lệ: {row["label"]}')
    lo, hi = a[:, :2]-a[:, 2:]/2, a[:, :2]+a[:, 2:]/2
    # Pixel tolerance matches the sealed adapter, rather than loose normalized clipping.
    wh = np.array([int(row['width']), int(row['height'])])
    require((lo*wh >= -1e-6).all() and ((hi-1)*wh <= 1e-6).all(), f'Bbox ngoài khung: {row["label"]}')
    return a


def audit_inputs(ctx, full_hash=False, sample_n=48):
    """All labels/paths checked; all or seeded sample image hashes+decode."""
    rr = ctx['rows']['train'] + ctx['rows']['validation']
    ranked = sorted(rr, key=lambda r: hashlib.sha256((str(ctx['config']['seed'])+r['image_id']).encode()).hexdigest())
    sampled = {r['image_id'] for r in (rr if full_hash else ranked[:sample_n])}
    sampled |= {r['image_id'] for r in rr if any(r['image'] == q['image'] for q in ctx['queue'] if q['sample_id'] in ('N039','N062','N072'))}
    bbox_count, decoded, image_hashes = 0, 0, 0
    for i, r in enumerate(rr, 1):
        bbox_count += len(label_boxes(ctx, r))
        if r['image_id'] in sampled:
            im = payload_path(ctx['root'], r, 'image')
            require(sha256(im) == r['image_sha256'], f'Hash ảnh sai: {im}')
            image_hashes += 1
            bgr = cv2.imdecode(np.frombuffer(im.read_bytes(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            require(bgr is not None and bgr.shape[:2] == (int(r['height']), int(r['width'])), f'Decode/kích thước sai: {im}')
            decoded += 1
        if i % 5000 == 0:
            print(f'Kiểm tra {i}/{len(rr)} cặp')
    result = {'pairs': len(rr), 'label_hashes': len(rr), 'bbox_count': bbox_count,
              'image_hashes': image_hashes, 'decoded_images': decoded, 'full_image_hash': full_hash,
              'test_payload_reads': 0, 'semantic_status': 'QA_PENDING', 'human_verified': False}
    if ctx['config']['cohort'] == 'merged':
        require(bbox_count == 33800, 'Tổng bbox lệch bản đã chốt.')
    json_write(ctx['work']/'input-audit.json', result)
    return result


class PlateDataset(Dataset):
    rect = False
    mosaic = False

    def __init__(self, ctx, partition):
        require(partition in ('train','validation'), 'Không tạo dataloader test.')
        self.ctx, self.partition, self.epoch = ctx, partition, 0
        self.rows = ctx['rows'][partition]
        self.im_files = [str(payload_path(ctx['root'], r, 'image')) for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        require(epoch >= 0, 'Epoch âm.')
        self.epoch = int(epoch)

    @property
    def labels(self):
        result = []
        for row in self.rows:
            boxes = label_boxes(self.ctx,row)
            result.append({'bboxes': boxes, 'cls': np.zeros((len(boxes),1))})
        return result

    def __getitem__(self, index):
        row = self.rows[index]
        load_sample, _, _ = attach_adapter(self.ctx['root'])
        sample = load_sample(self.ctx['root'], row, task='detection', shape=(640,640),
                             augmentation='detector_s8' if self.partition == 'train' else 'identity',
                             seed=self.ctx['config']['seed'], epoch=self.epoch, draw=0)
        a = sample['affine']
        boxes = sample['target']['boxes_xywh_normalized']
        return {'img': torch.from_numpy(sample['image']), 'bboxes': torch.tensor(boxes, dtype=torch.float32),
                'cls': torch.zeros((len(boxes),1),dtype=torch.float32), 'batch_idx': torch.zeros(len(boxes),dtype=torch.int64),
                'im_file': self.im_files[index], 'ori_shape': tuple(a['source_shape']), 'resized_shape': (640,640),
                'ratio_pad': ((a['sx'],a['sy']),(a['pad_left'],a['pad_top']))}

    @staticmethod
    def collate_fn(samples):
        result = {'img': torch.stack([s['img'] for s in samples]),
                  'bboxes': torch.cat([s['bboxes'] for s in samples]), 'cls': torch.cat([s['cls'] for s in samples]),
                  'batch_idx': torch.cat([s['batch_idx']+i for i,s in enumerate(samples)])}
        for k in ('im_file','ori_shape','resized_shape','ratio_pad'):
            result[k] = tuple(s[k] for s in samples)
        return result


class EpochSampler(Sampler):
    def __init__(self, dataset, seed, shuffle):
        self.dataset, self.seed, self.shuffle = dataset, seed, shuffle
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.dataset.set_epoch(epoch)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        if not self.shuffle:
            return iter(range(len(self.dataset)))
        g = torch.Generator().manual_seed(self.seed+self.epoch)
        return iter(torch.randperm(len(self.dataset), generator=g).tolist())


class EpochLoader(DataLoader):
    def reset(self):
        # DataLoader uses fresh nonpersistent workers for each epoch; no prefetched next epoch.
        pass


def make_loader(ctx, partition, batch, workers=0):
    require(isinstance(batch,int) and batch > 0, 'Batch phải là số nguyên dương, không auto-batch.')
    dataset = PlateDataset(ctx,partition)
    sampler = EpochSampler(dataset,ctx['config']['seed'],partition == 'train')
    return EpochLoader(dataset,batch_size=batch,sampler=sampler,num_workers=workers,
                       persistent_workers=False,pin_memory=torch.cuda.is_available(),collate_fn=dataset.collate_fn)


def normalized_batch(batch, device):
    x = batch['img']
    require(x.dtype == torch.float32 and x.ndim == 4 and tuple(x.shape[1:]) == (3,640,640), 'Tensor phải là N×3×640×640 float32.')
    require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0 and float(x.max()) <= 1, 'Tensor ngoài [0,1].')
    return {k:v.to(device,non_blocking=device.type == 'cuda') if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def make_validator(ctx):
    class ManifestValidator(DetectionValidator):
        def __call__(self, trainer=None, model=None):
            require(self.args.split == 'val' and not self.args.augment and not self.args.half,
                    'Validator chỉ được val không augment/FP16.')
            return super().__call__(trainer=trainer,model=model)

        def preprocess(self, batch):
            require(not self.args.half, 'Hợp đồng hiện tại yêu cầu float32.')
            return normalized_batch(batch,self.device)

        def get_dataloader(self, dataset_path, batch_size):
            require(self.args.split == 'val', 'Không cho phép split test.')
            require(str(dataset_path) == str(ctx['work']/'validation.txt'), 'Validation path lệch filelist.')
            return make_loader(ctx,'validation',batch_size,self.args.workers)
    return ManifestValidator


def make_trainer(ctx):
    Validator = make_validator(ctx)
    class ManifestTrainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback('on_train_epoch_start', lambda tr: tr.train_loader.sampler.set_epoch(tr.epoch))

        def check_resume(self, overrides):
            super().check_resume(overrides)
            # Native resume may retain a stale /content path from the checkpoint.
            if self.resume:
                self.args.data = str(ctx['yaml'])
                self.args.project = str(Path(ctx['config']['run_root']))
                self.args.name = ctx['config']['run_id']
                self.args.exist_ok = True
                self.args.save_dir = str(Path(ctx['config']['run_root'])/ctx['config']['run_id'])

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode='train'):
            require(rank in (-1,0), 'Notebook chỉ hỗ trợ một GPU.')
            require(mode in ('train','val'), 'Không cho phép dataloader test.')
            partition = 'train' if mode == 'train' else 'validation'
            require(str(dataset_path) == str(ctx['work']/f'{partition}.txt'), 'Trainer path lệch filelist.')
            return make_loader(ctx,partition,batch_size,self.args.workers)

        def preprocess_batch(self, batch):
            require(not self.args.multi_scale and not self.amp, 'Không multi_scale/AMP trong hợp đồng float32.')
            return normalized_batch(batch,self.device)

        def get_validator(self):
            self.loss_names = ('box_loss','cls_loss','dfl_loss')
            args = copy(self.args)
            args.split, args.half, args.augment = 'val',False,False
            return Validator(self.test_loader,save_dir=self.save_dir,args=args,_callbacks=self.callbacks)
    return ManifestTrainer


def training_args(ctx, pretrained):
    c = ctx['config']
    require(c['imgsz'] == 640, 'Bản này chỉ được kiểm với imgsz=640.')
    return {'data': str(ctx['yaml']), 'model': str(pretrained), 'task': 'detect', 'mode': 'train',
            'project': c['run_root'], 'name': c['run_id'], 'exist_ok': True,
            'epochs': c['epochs'], 'batch': c['batch'], 'patience': c['patience'], 'seed': c['seed'],
            'imgsz': 640, 'workers': c['workers'], 'device': c['device'], 'optimizer': 'SGD',
            'lr0': 0.01, 'momentum': 0.937, 'weight_decay': 0.0005, 'nbs': 64,
            'warmup_epochs': 3.0, 'cos_lr': False, 'deterministic': True,
            'amp': False, 'half': False, 'multi_scale': False, 'rect': False, 'cache': False,
            'mosaic': 0.0, 'mixup': 0.0, 'cutmix': 0.0, 'copy_paste': 0.0, 'close_mosaic': 0,
            'degrees': 0.0, 'translate': 0.0, 'scale': 0.0, 'shear': 0.0, 'perspective': 0.0,
            'flipud': 0.0, 'fliplr': 0.0, 'hsv_h': 0.0, 'hsv_s': 0.0, 'hsv_v': 0.2,
            'augment': False, 'fraction': 1.0,
            'val': True, 'save': True, 'save_period': -1, 'plots': True,
            'compile': False, 'split': 'val'}


def fingerprint(ctx, pretrained, helper_path):
    c = ctx['config']
    # Physical paths/device can change when a Colab runtime is restarted.
    critical = {k:c[k] for k in ('cohort','model','imgsz','epochs','batch','patience','seed','workers')}
    args = training_args(ctx,pretrained)
    hyper = {k:v for k,v in args.items() if k not in ('data','model','project','name','device','exist_ok')}
    import importlib.metadata as metadata
    env = {k:metadata.version(k) for k in ('torch','torchvision','ultralytics','numpy','opencv-python-headless','Pillow')}
    selected = {p: hashlib.sha256('\n'.join(r['image_id'] for r in ctx['rows'][p]).encode()).hexdigest() for p in ('train','validation')}
    return {'dataset_version': '20261007-v001','master_sha256': SEALED['master_split.csv'],
            'adapter_sha256': SEALED['runtime/scripts/plate_input_pipeline.py'],
            'helper_sha256': sha256(helper_path), 'pretrained_sha256': sha256(pretrained),
            'critical_config': critical, 'hyperparameters': hyper, 'membership_sha256': selected,
            'environment': env, 'semantic_status': 'QA_PENDING', 'human_verified': False,
            'qa_sha256': {n:sha256(ctx['qa_root']/n) for n in ('summary.json','visual-review.json','partial-plate-review-queue.csv')}}


def check_resume_fingerprint(previous, current):
    require(previous == current, 'Dataset/config/runtime/pretrained/môi trường khác lần trước; không resume âm thầm. Chạy run mới nếu cần đổi batch/cấu hình.')


def atomic_copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp = target.with_name(target.name+'.tmp')
    shutil.copy2(source,tmp)
    os.replace(tmp,target)


def sync_run(run_dir, drive_dir, preserve_resume=False):
    run_dir, drive_dir = Path(run_dir),Path(drive_dir)
    if preserve_resume and (run_dir/'weights/last.pt').is_file():
        atomic_copy(run_dir/'weights/last.pt',drive_dir/'weights/resume-last.pt')
        atomic_copy(run_dir/'weights/last.pt',run_dir/'weights/resume-last.pt')
    # Explicit allowlist: never sync dataset, tensor dumps, or a holdout.
    for pattern in ('*.json','*.yaml','*.csv','*.png','weights/best.pt','weights/last.pt','weights/resume-last.pt','inputs/*.json','inputs/*.csv','inputs/*.txt','inputs/*.yaml','inputs/*.py','validation_best/*.png','validation_best/*.json','validation_best/*.csv'):
        for p in run_dir.glob(pattern):
            if p.is_file():
                target = drive_dir/p.relative_to(run_dir)
                if p.resolve() != target.resolve():
                    atomic_copy(p,target)


def build_run_metadata(ctx, pretrained, helper_path, drive_run, resume_path=None):
    run = Path(ctx['config']['run_root'])/ctx['config']['run_id']
    require(not run.resolve().is_relative_to(ctx['root']), 'Run output không được nằm trong dataset.')
    current = fingerprint(ctx,pretrained,helper_path)
    if resume_path:
        old_path = Path(drive_run)/'run-fingerprint.json'
        require(old_path.is_file(), f'Thiếu fingerprint để resume: {old_path}')
        check_resume_fingerprint(json.loads(old_path.read_text(encoding='utf-8')),current)
        ckpt = torch.load(resume_path,map_location='cpu',weights_only=False)
        require(ckpt.get('optimizer') is not None and 0 <= ckpt.get('epoch',-1) < ctx['config']['epochs']-1,
                'Checkpoint đã strip optimizer hoặc run đã hoàn tất; không dùng để resume.')
        del ckpt
    else:
        require(not (run/'weights').exists() and not (Path(drive_run)/'weights').exists(), 'Run đã có checkpoint. Chọn RUN_ID mới hoặc resume.')
    run.mkdir(parents=True,exist_ok=True)
    json_write(run/'run-fingerprint.json',current)
    json_write(run/'execution.json',{'config':ctx['config'],'data_yaml':str(ctx['yaml']),
                                   'selected_counts': {p:len(rr) for p,rr in ctx['rows'].items()},
                                   'pretrained_path':str(pretrained),'resume_path':str(resume_path) if resume_path else None,
                                   'test_payload_reads':0,'optimizer_steps_during_authoring':0})
    inputs = run/'inputs'
    inputs.mkdir(exist_ok=True)
    for p in ctx['work'].glob('*'):
        if p.is_file() and p.suffix in ('.json','.txt','.yaml'):
            atomic_copy(p,inputs/p.name)
    atomic_copy(helper_path,inputs/'street_plate_runtime.py')
    for p in (ctx['root']/'runtime/scripts').glob('*.py'):
        atomic_copy(p,inputs/p.name)
    with (inputs/'used-membership.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(ctx['all_rows'][0]))
        writer.writeheader()
        writer.writerows(ctx['rows']['train']+ctx['rows']['validation'])
    sync_run(run,drive_run)
    return run
