"""DEIM-D-FINE-N plate detector on the sealed D6 dataset (vnlp-bdd-street 20261107-v001).

Pure-Python parts (stage, COCO conversion, config, metrics) are CPU-testable without torch.
No test split is read: the ZIP has no test payload and every reader refuses partition 'test'.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'deim-plate/1'
ZIP_SHA = '89a1dadda7d10a4bd1aaebf1782f92b3dbf3012253787776bf6e676c571486ca'
MASTER_SHA = 'ee9c3bbd17683c956e95671fbd73b43462588a973a4a93b83246f180e0e8d355'
CHECKSUMS_SHA = '8bf668d7ac8104e157e0567a7d92dbbfb9a4849899107a2b9babe1f781eae852'  # checksums.json in the ZIP
CHECKSUMS_FILES = 71750  # every member except checksums.json itself
D6_SHA = 'cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e'
DEIM_REPO = 'https://github.com/Intellindust-AI-Lab/DEIM.git'
DEIM_COMMIT = '09d35d53d39ee3145a1e61e3a989b28b9468d1dd'
DEIM_BASE_CONFIG = 'configs/deim_dfine/deim_hgnetv2_n_coco.yml'
COCO_CKPT_GDRIVE_ID = '1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e'  # DEIM README, row N, COCO
STREET_DATASETS = ('street_tile', 'street_tile_background')
STREET_REPEAT = 3
EXPECTED = dict(train_unique=32038, train_listed=34944, validation=3723,
                background_holdout=109, bbox_train_validation=35533)
CATEGORY = dict(id=0, name='plate', supercategory='plate')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ---------------------------------------------------------------- stage
def stage(archive, local_zip, dest, expected_sha=ZIP_SHA):
    """Copy ZIP from Drive to local disk, verify SHA, extract once (marker guards re-runs)."""
    archive, local_zip, dest = map(Path, (archive, local_zip, dest))
    marker = dest / 'stage-complete.json'
    if marker.is_file():
        info = json.loads(marker.read_text(encoding='utf-8'))
        require(info.get('zip_sha256') == expected_sha, 'DEST_FROM_OTHER_ZIP: đổi DATA_ROOT sang thư mục mới.')
        return info
    require(not dest.exists() or not any(dest.iterdir()), f'DEST_NOT_EMPTY_WITHOUT_MARKER: {dest}')
    require(archive.is_file(), f'ARCHIVE_NOT_FOUND: {archive}; kiểm tài khoản Drive và Copy path.')
    local_zip.parent.mkdir(parents=True, exist_ok=True)
    if not local_zip.is_file() or local_zip.stat().st_size != archive.stat().st_size:
        require(shutil.disk_usage(local_zip.parent).free > archive.stat().st_size * 2.3, 'DISK_SPACE')
        tmp = local_zip.with_suffix('.part')
        shutil.copyfile(archive, tmp)
        tmp.replace(local_zip)
    digest = sha256(local_zip)
    require(digest == expected_sha, f'DATASET_ZIP_HASH: {digest}')
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(local_zip) as z:
        names = z.namelist()
        require('master_split.csv' in names, 'ZIP thiếu master_split.csv')
        require(not any('/test/' in n for n in names), 'ZIP có payload test: dừng.')
        for n in names:
            p = Path(n)
            require(not p.is_absolute() and '..' not in p.parts, f'UNSAFE_MEMBER: {n}')
        z.extractall(dest)
    require(sha256(dest / 'master_split.csv') == MASTER_SHA, 'MASTER_SPLIT_HASH')
    info = dict(zip_sha256=digest, members=len(names), staged_at=now(), version=VERSION)
    json_write(marker, info)
    return info


def find_dataset_root(search_root):
    """Kaggle auto-extracts uploaded ZIPs: locate the single folder holding master_split.csv."""
    hits = [p.parent for p in Path(search_root).rglob('master_split.csv')
            if (p.parent / 'checksums.json').is_file()]
    require(len(hits) == 1, f'Cần đúng 1 thư mục có master_split.csv + checksums.json dưới {search_root}, thấy {hits}')
    return hits[0]


def verify_extracted(root, full=True, workers=8):
    """Integrity without the ZIP: checksums.json hash, then every listed file (full) or sizes only."""
    from concurrent.futures import ThreadPoolExecutor
    root = Path(root)
    require(sha256(root / 'checksums.json') == CHECKSUMS_SHA, 'CHECKSUMS_JSON_HASH: dữ liệu không phải bản D6.')
    require(sha256(root / 'master_split.csv') == MASTER_SHA, 'MASTER_SPLIT_HASH')
    listed = json.loads((root / 'checksums.json').read_text(encoding='utf-8'))
    require(len(listed) == CHECKSUMS_FILES, f'checksums.json có {len(listed)} mục')
    missing = [k for k in listed if not (root / k).is_file()]
    require(not missing, f'Thiếu {len(missing)} file, ví dụ {missing[:5]}')
    bad = []
    if full:
        def check(item):
            return None if sha256(root / item[0]) == item[1] else item[0]
        with ThreadPoolExecutor(workers) as pool:
            bad = [x for x in pool.map(check, listed.items(), chunksize=256) if x]
    require(not bad, f'Sai SHA {len(bad)} file, ví dụ {bad[:5]}')
    require(not any('/test/' in k for k in listed), 'Có payload test: dừng.')
    return dict(root=str(root), files=len(listed), full_hash=full, checked_at=now())


def find_by_sha(search_root, sha, pattern='*.pt'):
    for p in sorted(Path(search_root).rglob(pattern)):
        if p.is_file() and sha256(p) == sha:
            return p
    return None


# ---------------------------------------------------------------- dataset
def read_master(root):
    with (Path(root) / 'master_split.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def usable_rows(rows, partition):
    require(partition != 'test', 'Test bị khóa.')
    return [r for r in rows if r['partition'] == partition]


def background_holdout_rows(root):
    """109 BDD background holdout images live outside master paths: background_holdout/images."""
    rows = usable_rows(read_master(root), 'background_holdout')
    out = []
    for r in rows:
        name = Path(r['image']).name
        img = f'background_holdout/images/{name}'
        lab = f'background_holdout/labels/{Path(name).stem}.txt'
        out.append(dict(r, image=img, label=lab))
    return out


def yolo_line_to_xywh(line, width, height):
    parts = line.split()
    require(len(parts) == 5, f'Nhãn YOLO không đủ 5 cột: {line!r}')
    cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
    require(cls == 0, f'Lớp lạ {cls}')
    x0 = max(0.0, (cx - bw / 2) * width)
    y0 = max(0.0, (cy - bh / 2) * height)
    x1 = min(float(width), (cx + bw / 2) * width)
    y1 = min(float(height), (cy + bh / 2) * height)
    require(x1 > x0 and y1 > y0, f'Box rỗng sau khi kẹp: {line!r}')
    return [x0, y0, x1 - x0, y1 - y0]


def read_boxes(root, row):
    path = Path(root) / row['label']
    require(path.is_file(), f'Thiếu nhãn: {row["label"]}')
    w, h = int(row['width']), int(row['height'])
    return [yolo_line_to_xywh(l, w, h) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def build_coco(root, rows, street_repeat=1):
    """COCO dict; street tiles listed street_repeat times (distinct image ids, same file)."""
    images, annotations = [], []
    image_id = ann_id = 0
    listed = []
    for r in rows:
        times = street_repeat if r['dataset'] in STREET_DATASETS else 1
        listed.extend([r] * times)
    for r in listed:
        image_id += 1
        require((Path(root) / r['image']).is_file(), f'Thiếu ảnh: {r["image"]}')
        images.append(dict(id=image_id, file_name=r['image'], width=int(r['width']), height=int(r['height']),
                           source_image_id=r['image_id'], dataset=r['dataset']))
        for box in read_boxes(root, r):
            ann_id += 1
            annotations.append(dict(id=ann_id, image_id=image_id, category_id=CATEGORY['id'], bbox=box,
                                    area=box[2] * box[3], iscrowd=0))
    return dict(info=dict(version=VERSION, created=now()), images=images, annotations=annotations,
                categories=[CATEGORY])


def write_coco_sets(root, out_dir, expected=EXPECTED):
    root, out_dir = Path(root), Path(out_dir)
    rows = read_master(root)
    train, val = usable_rows(rows, 'train'), usable_rows(rows, 'validation')
    bg = background_holdout_rows(root)
    sets = dict(train=build_coco(root, train, STREET_REPEAT), validation=build_coco(root, val),
                background_holdout=build_coco(root, bg))
    summary = dict(train_unique=len(train), train_listed=len(sets['train']['images']),
                   validation=len(val), background_holdout=len(bg),
                   bbox_train_validation=sum(len(read_boxes(root, r)) for r in train + val),
                   annotations={k: len(v['annotations']) for k, v in sets.items()},
                   negatives={k: len({i['id'] for i in v['images']} - {a['image_id'] for a in v['annotations']})
                              for k, v in sets.items()},
                   street_repeat=STREET_REPEAT, test_rows_read=0)
    if expected:
        for k, v in expected.items():
            require(summary[k] == v, f'COUNT_MISMATCH {k}: {summary[k]} != {v}')
    paths = {}
    for name, coco in sets.items():
        paths[name] = out_dir / f'instances_{name}.json'
        json_write(paths[name], coco)
    summary['files'] = {k: dict(path=str(p), sha256=sha256(p)) for k, p in paths.items()}
    json_write(out_dir / 'coco-summary.json', summary)
    return paths, summary


def audit_image_sizes(root, coco_paths):
    """PIL header size must match master width/height (catches EXIF/size drift). Returns mismatches."""
    from PIL import Image
    seen, bad = set(), []
    for p in coco_paths:
        for im in json.loads(Path(p).read_text(encoding='utf-8'))['images']:
            if im['file_name'] in seen:
                continue
            seen.add(im['file_name'])
            with Image.open(Path(root) / im['file_name']) as img:
                if img.size != (im['width'], im['height']):
                    bad.append(dict(file=im['file_name'], pil=list(img.size), master=[im['width'], im['height']]))
    return dict(checked=len(seen), mismatches=bad)


# ---------------------------------------------------------------- DEIM config
def schedule(epochs, mosaic_end, aug_stop):
    """DEIM policy: aug off < epoch 2, mosaic/mixup [2, mosaic_end), aug until aug_stop, then clean epochs."""
    require(2 < mosaic_end < aug_stop < epochs, 'Cần 2 < mosaic_end < aug_stop < epochs')
    return dict(epochs=epochs, policy=[2, mosaic_end, aug_stop], mixup=[2, mosaic_end], stop_epoch=aug_stop,
                flat_epoch=mosaic_end, no_aug_epoch=epochs - aug_stop)


def deim_config_text(img_root, ann, output_dir, sched, batch, workers, lr, backbone_lr, lr_gamma, warmup_iter=None):
    """YAML overriding the official N config (include path relative to configs/plate/)."""
    cfg = {
        '__include__': ['../deim_dfine/deim_hgnetv2_n_coco.yml'],
        'output_dir': str(output_dir),
        'num_classes': 1,
        'remap_mscoco_category': False,
        'epoches': sched['epochs'],
        'flat_epoch': sched['flat_epoch'],
        'no_aug_epoch': sched['no_aug_epoch'],
        'lr_gamma': lr_gamma,
        'checkpoint_freq': 1000,
        'optimizer': {'type': 'AdamW', 'params': [
            {'params': '^(?=.*backbone)(?!.*norm|bn).*$', 'lr': backbone_lr},
            {'params': '^(?=.*backbone)(?=.*norm|bn).*$', 'lr': backbone_lr, 'weight_decay': 0.0},
            {'params': '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$', 'weight_decay': 0.0}],
            'lr': lr, 'betas': [0.9, 0.999], 'weight_decay': 0.0001},
        'train_dataloader': {
            'total_batch_size': batch, 'num_workers': workers,
            'dataset': {'img_folder': str(img_root), 'ann_file': str(ann['train']),
                        'transforms': {'policy': {'epoch': sched['policy']}}},
            'collate_fn': {'mixup_epochs': sched['mixup'], 'stop_epoch': sched['stop_epoch']}},
        'val_dataloader': {
            'total_batch_size': batch * 2, 'num_workers': workers,
            'dataset': {'img_folder': str(img_root), 'ann_file': str(ann['validation'])}},
    }
    if warmup_iter is not None:  # base N config: 2000 iterations
        cfg['warmup_iter'] = warmup_iter
    return json.dumps(cfg, indent=2)  # JSON is valid YAML; avoids a yaml dependency here


TV_PATCH_MARK = '# plate-notebook patch: new torchvision transform API'
TV_PATCH = f"""
{TV_PATCH_MARK}
# Newer torchvision calls transform()/make_params(); DEIM only defines _transform()/_get_params().
for _cls in (PadToSize, ConvertBoxes, ConvertPILImage):
    _cls.transform = _cls._transform
PadToSize.make_params = PadToSize._get_params
"""


def patch_deim_transforms(deim_dir):
    """Append the alias patch to DEIM's custom transforms once. Returns the patched file's SHA-256."""
    path = Path(deim_dir) / 'engine/data/transforms/_transforms.py'
    text = path.read_text(encoding='utf-8')
    if TV_PATCH_MARK not in text:
        for name in ('PadToSize', 'ConvertBoxes', 'ConvertPILImage'):
            require(f'class {name}(' in text, f'Không thấy class {name} trong {path}: mã DEIM khác commit đã ghim.')
        path.write_text(text.rstrip() + chr(10) * 2 + TV_PATCH, encoding='utf-8')
    return sha256(path)


# ---------------------------------------------------------------- metrics
def iou_matrix(a, b):
    """a: [N,4] xyxy, b: [M,4] xyxy -> list of lists."""
    out = []
    for x in a:
        row = []
        for y in b:
            iw = max(0.0, min(x[2], y[2]) - max(x[0], y[0]))
            ih = max(0.0, min(x[3], y[3]) - max(x[1], y[1]))
            inter = iw * ih
            union = (x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - inter
            row.append(inter / union if union > 0 else 0.0)
        out.append(row)
    return out


def gt_from_coco(coco):
    """Unique images only (street repeats do not appear in validation/background)."""
    gt = {im['file_name']: [] for im in coco['images']}
    names = {im['id']: im['file_name'] for im in coco['images']}
    for a in coco['annotations']:
        x, y, w, h = a['bbox']
        gt[names[a['image_id']]].append([x, y, x + w, y + h])
    return gt


def _match(preds, gts, iou_thr, conf=0.0):
    """Greedy by score (COCO style). preds: [(score, box)], returns list of (score, is_tp)."""
    preds = sorted((p for p in preds if p[0] >= conf), key=lambda p: -p[0])
    used, out = set(), []
    ious = iou_matrix([p[1] for p in preds], gts) if preds and gts else []
    for i, (score, _) in enumerate(preds):
        best, best_j = iou_thr, -1
        for j in range(len(gts)):
            if j not in used and ious[i][j] >= best:
                best, best_j = ious[i][j], j
        if best_j >= 0:
            used.add(best_j)
        out.append((score, best_j >= 0))
    return out


def average_precision(pred, gt, iou_thr):
    """COCO 101-point interpolated AP for one class."""
    scored, n_gt = [], sum(len(v) for v in gt.values())
    for name, boxes in gt.items():
        scored.extend(_match(pred.get(name, []), boxes, iou_thr))
    if n_gt == 0:
        return float('nan')
    scored.sort(key=lambda s: -s[0])
    tp = fp = 0
    prec, rec = [], []
    for _, ok in scored:
        tp += ok
        fp += not ok
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    total, k = 0.0, 0
    for t in [i / 100 for i in range(101)]:
        while k < len(rec) and rec[k] < t:
            k += 1
        total += prec[k] if k < len(rec) else 0.0
    return total / 101


def pr_at(pred, gt, conf, iou_thr=0.5):
    tp = fp = 0
    n_gt = sum(len(v) for v in gt.values())
    for name, boxes in gt.items():
        for _, ok in _match(pred.get(name, []), boxes, iou_thr, conf):
            tp += ok
            fp += not ok
    p = tp / (tp + fp) if tp + fp else float('nan')
    r = tp / n_gt if n_gt else float('nan')
    f1 = 2 * p * r / (p + r) if p == p and r == r and p + r else float('nan')
    return dict(conf=conf, tp=tp, fp=fp, fn=n_gt - tp, precision=p, recall=r, f1=f1)


def detection_metrics(pred, gt, confs=(0.25, 0.4, 0.5)):
    ap = [average_precision(pred, gt, t / 100) for t in range(50, 100, 5)]
    return dict(images=len(gt), gt_boxes=sum(len(v) for v in gt.values()), AP50=ap[0], AP75=ap[5],
                AP50_95=sum(ap) / len(ap), at_conf=[pr_at(pred, gt, c) for c in confs])


def background_metrics(pred, names, confs=(0.25, 0.4, 0.5)):
    out = {}
    for c in confs:
        counts = [sum(1 for s, _ in pred.get(n, []) if s >= c) for n in names]
        out[str(c)] = dict(fp_total=sum(counts), fp_per_image=sum(counts) / len(names),
                           images_with_fp=sum(1 for x in counts if x))
    return dict(images=len(names), thresholds=out)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def per_image_hit(pred, gt, conf, iou_thr=0.5):
    """Image is a hit when every GT plate is matched at conf (used for paired McNemar)."""
    return {n: sum(ok for _, ok in _match(pred.get(n, []), b, iou_thr, conf)) == len(b)
            for n, b in gt.items() if b}


def load_predictions(path):
    """{file_name: [[score, [x0,y0,x1,y1]], ...]} -> {file_name: [(score, box)]}"""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return {k: [(float(s), [float(v) for v in b]) for s, b in v] for k, v in raw['predictions'].items()}
