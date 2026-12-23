"""Model-independent, RGB input adapter; frozen originals remain read-only.

This implements input geometry/brightness, not a trainer or semantic label QA.
Uses the project's pinned LetterBox rather than a second resize implementation.
"""
from __future__ import annotations

import csv
import hashlib
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from scripts.vnlp_snapshot import assert_no_reparse_components, relative_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(rgb, boxes_xyxy=None, *, shape=(640, 640), method='letterbox'):
    require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'RGB_UINT8_REQUIRED')
    require(method in {'letterbox', 'direct'}, 'GEOMETRY_METHOD')
    h, w = rgb.shape[:2]
    ht, wt = shape
    require(ht > 0 and wt > 0 and h > 0 and w > 0, 'INPUT_SHAPE')
    boxes = np.array(boxes_xyxy if boxes_xyxy is not None else [], dtype=np.float64).reshape(-1, 4).copy()
    require(np.isfinite(boxes).all(), 'NONFINITE_BOX')
    if method == 'direct':
        result = cv2.resize(rgb, (wt, ht), interpolation=cv2.INTER_LINEAR)
        sx, sy, px, py = wt / w, ht / h, 0, 0
    else:
        require(version('ultralytics') == '8.3.241', 'PINNED_ULTRALYTICS_REQUIRED')
        from ultralytics.data.augment import LetterBox
        result = LetterBox(new_shape=shape, auto=False, scale_fill=False, scaleup=True,
                           center=True, stride=32, padding_value=114,
                           interpolation=cv2.INTER_LINEAR)(image=rgb.copy())
        sx = sy = min(ht / h, wt / w)
        px = round((wt - round(w * sx)) / 2 - 0.1)
        py = round((ht - round(h * sy)) / 2 - 0.1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * sx + px
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * sy + py
    require(result.shape == (ht, wt, 3), 'TENSOR_CANVAS_SHAPE')
    return result, boxes, dict(sx=sx, sy=sy, pad_left=px, pad_top=py,
                               source_shape=[h, w], input_shape=[ht, wt], method=method)


def inverse_boxes(boxes, affine):
    result = np.asarray(boxes, dtype=np.float64).copy().reshape(-1, 4)
    result[:, [0, 2]] = (result[:, [0, 2]] - affine['pad_left']) / affine['sx']
    result[:, [1, 3]] = (result[:, [1, 3]] - affine['pad_top']) / affine['sy']
    return result


def brightness(rgb, *, partition, profile, image_id, seed=20261005, epoch=0, draw=0):
    """Local RNG; no mutation of input or global NumPy state. Eval is identity.

    Detector uses the V LUT of RandomHSV with h=s=0, v=.2. OCR is an
    optional mild RGB exposure trial, not enabled in its minimal baseline.
    """
    require(partition in {'train', 'validation', 'test'}, 'PARTITION_REQUIRED')
    require(profile in {'identity', 'detector_s8', 'ocr_brightness'}, 'AUGMENTATION_PROFILE')
    require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'RGB_UINT8_REQUIRED')
    require(epoch >= 0 and draw >= 0, 'NEGATIVE_RNG_KEY')
    result = rgb.copy()
    record = dict(profile=profile, applied=False, gain=1.0, geometry_changed=False)
    if partition != 'train' or profile == 'identity':
        return result, record
    key = f'{seed}\0{epoch}\0{draw}\0{image_id}\0{profile}'.encode()
    rng = np.random.RandomState(int.from_bytes(hashlib.sha256(key).digest()[:4], 'big'))
    if profile == 'detector_s8':
        # Same uniform draw position/LUT truncation as pinned RandomHSV.
        gain = float(rng.uniform(-1, 1, 3)[2] * 0.2 + 1)
        hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
        lut = np.clip(np.arange(256, dtype=np.float64) * gain, 0, 255).astype(np.uint8)
        hsv[:, :, 2] = cv2.LUT(hsv[:, :, 2], lut)
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    else:
        if rng.uniform() >= 0.5:
            return result, record
        gain = float(rng.uniform(0.9, 1.1))
        result = np.clip(np.rint(result.astype(np.float32) * gain), 0, 255).astype(np.uint8)
    record.update(applied=True, gain=gain)
    return result, record


def read_verified(root, rel, expected):
    path = Path(root).resolve(strict=True) / relative_path(rel)
    assert_no_reparse_components(path)
    require(path.resolve(strict=True).is_relative_to(Path(root).resolve(strict=True)), 'PATH_OUTSIDE_DATASET')
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, 'PAYLOAD_HASH_DRIFT')
    return payload


def load_sample(root, row, *, task, shape=None, method='letterbox',
                augmentation='identity', seed=20261005, epoch=0, draw=0):
    """Load train/validation only. No test pixel access via this adapter.

    Return CHW float32/255 once plus source-space target provenance. For each
    epoch/draw, pass keys explicitly; do not hide epoch state in worker globals.
    """
    require(task in {'detection', 'ocr'}, 'TASK')
    partition = row['partition'] if task == 'detection' else row['split']
    require(partition in {'train', 'validation'}, 'HOLDOUT_PIXEL_ACCESS_DISABLED')
    require(not (task == 'ocr' and augmentation == 'detector_s8'), 'WRONG_AUGMENTATION_TASK')
    require(not (task == 'detection' and augmentation == 'ocr_brightness'), 'WRONG_AUGMENTATION_TASK')
    if task == 'ocr':
        require(row['status'] == 'exported', 'OCR_EXCLUSION_NOT_LOADABLE')
        require(row['source_kind'] != 'generated' or partition == 'train', 'GENERATED_EVALUATION_DISABLED')
    image_rel = row['image'] if task == 'detection' else row['export_relative_path']
    payload = read_verified(root, image_rel, row['image_sha256'])
    bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(bgr is not None, 'DECODE_FAILURE')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if task == 'detection':
        label = read_verified(root, row['label'], row['label_sha256']).decode('utf-8')
        values = [line.split() for line in label.splitlines() if line.strip()]
        require(values and all(len(v) == 5 and v[0] == '0' for v in values), 'DETECTOR_LABEL_FORMAT')
        xywh = np.asarray([v[1:] for v in values], np.float64)
        boxes = np.column_stack(((xywh[:, 0] - xywh[:, 2] / 2) * w,
                                 (xywh[:, 1] - xywh[:, 3] / 2) * h,
                                 (xywh[:, 0] + xywh[:, 2] / 2) * w,
                                 (xywh[:, 1] + xywh[:, 3] / 2) * h))
        require(np.isfinite(boxes).all() and (boxes[:, 2:] > boxes[:, :2]).all(), 'INVALID_TARGET_BOX')
        require((boxes >= -1e-6).all() and (boxes[:, [0, 2]] <= w + 1e-6).all() and
                (boxes[:, [1, 3]] <= h + 1e-6).all(), 'TARGET_BOX_OUTSIDE_FRAME')
        target = dict(classes=np.zeros(len(boxes), dtype=np.int64), source_boxes_xyxy=boxes.copy())
    else:
        text = row['text']
        import json
        alphabet = json.loads((Path(root) / 'charset.json').read_text(encoding='utf-8'))['characters']
        require(text and set(text) <= set(alphabet), 'OCR_CHARSET_MISMATCH')
        require((w, h) == (int(row['width']), int(row['height'])), 'OCR_DIMENSION_DRIFT')
        boxes = None
        target = dict(text=text, raw_label=row['raw_label'], label_status=row['label_status'])
    canvas, mapped, affine = geometry(rgb, boxes, shape=shape or ((640, 640) if task == 'detection' else (64, 192)), method=method)
    canvas, aug = brightness(canvas, partition=partition, profile=augmentation,
                             image_id=row['image_id'], seed=seed, epoch=epoch, draw=draw)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / np.float32(255)
    if task == 'detection':
        target['boxes_xyxy'] = mapped
        ht, wt = canvas.shape[:2]
        target['boxes_xywh_normalized'] = np.column_stack(((mapped[:, 0] + mapped[:, 2]) / (2 * wt),
            (mapped[:, 1] + mapped[:, 3]) / (2 * ht), (mapped[:, 2] - mapped[:, 0]) / wt,
            (mapped[:, 3] - mapped[:, 1]) / ht))
    return dict(image=tensor, rgb=canvas, target=target, affine=affine, augmentation=aug,
                image_id=row['image_id'], group_id=row['group_id'], partition=partition)


def manifest_rows(root, task, partition):
    require(task in {'detection', 'ocr'}, 'TASK')
    require(partition in {'train', 'validation'}, 'HOLDOUT_PIXEL_ACCESS_DISABLED')
    name = 'master_split.csv' if task == 'detection' else 'manifest.csv'
    with (Path(root) / name).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    key = 'partition' if task == 'detection' else 'split'
    return [r for r in rows if r[key] == partition and (task == 'detection' or r['status'] == 'exported')]
