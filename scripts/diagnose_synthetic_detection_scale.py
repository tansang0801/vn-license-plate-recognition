"""Read-only size/crop inference diagnostic on one AI-generated challenge image."""
from pathlib import Path
import sys
import json
import hashlib
import time
from datetime import datetime
from zoneinfo import ZoneInfo

APP = Path('D:/app')
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/synthetic-detection-challenge-20261013-side-v001'
OUTPUT = ROOT / 'artifacts/synthetic-detection-scale-20261013-v001'
sys.path.insert(0, str(APP))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from workers.detection_worker import DetectionWorker, single_class_nms
from core.image_ops import decode_image_file, prepare_detection_tensor, inverse_boxes, letterbox, clip_and_validate_box


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotate(rgb, predictions, title, limit_width=1100):
    image = Image.fromarray(rgb)
    scale = min(1.0, limit_width / image.width)
    image = image.resize((round(image.width * scale), round(image.height * scale)))
    canvas = Image.new('RGB', (image.width, image.height + 44), '#f3f5f8')
    canvas.paste(image, (0, 44))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    draw.text((8, 10), title, fill='black', font=font)
    for p in predictions:
        box = np.asarray(p['crop_box_xyxy'], dtype=float) * scale
        box[[1, 3]] += 44
        draw.rectangle(box.tolist(), outline='#00ff70', width=3)
        draw.text((box[0], max(44, box[1] - 22)), f"{p['confidence']:.3f}", fill='#00ff70', font=font, stroke_width=1, stroke_fill='black')
    return canvas


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    previous = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
    original = SOURCE / 'hard-street.png'
    before = {str(p): sha(p) for p in [original, APP / 'models/detection/best.pt', APP / 'app_config.json']}
    assert before[str(original)] == previous['image_sha256']
    assert before[str(APP / 'models/detection/best.pt')] == previous['model']['sha256']
    rgb = decode_image_file(original)
    assert list(rgb.shape) == [1024, 1536, 3]
    worker = DetectionWorker(checkpoint=APP / 'models/detection/best.pt', device='cpu')
    status = worker.initialize()
    assert status.get('checkpoint_loaded')

    fixture = np.zeros((73, 119, 3), dtype=np.uint8)
    fixture[..., 0] = 255
    bbox = np.asarray([[0., 0., 119., 73.], [1., 7., 58., 72.]])
    for size in (640, 960):
        _, mapped, affine = letterbox(fixture, (size, size), bbox)
        assert np.allclose(inverse_boxes(mapped, affine), bbox)
        tensor, _ = prepare_detection_tensor(fixture, (size, size))
        assert tensor.shape == (3, size, size) and tensor.dtype == np.float32
        assert 0 <= tensor.min() <= tensor.max() <= 1
        assert tensor[0, size // 2, size // 2] == 1 and tensor[2, size // 2, size // 2] == 0

    h, w = rgb.shape[:2]
    # Visual region selections made before inference. These are vehicle-context crops, not GT plate boxes.
    specs = [('full640', (0, 0, w, h), 640), ('full960', (0, 0, w, h), 960),
             ('motorbike_crop640', (200, 150, 580, 700), 640),
             ('truck_crop640', (520, 80, 820, 430), 640),
             ('sedan_crop640', (680, 240, 1500, 850), 640)]
    results = []
    crop_panels = []
    for name, window, size in specs:
        x1, y1, x2, y2 = window
        cropped = rgb[y1:y2, x1:x2].copy()
        Image.fromarray(cropped).save(OUTPUT / f'{name}-input.png')
        started = time.perf_counter()
        tensor, affine = prepare_detection_tensor(cropped, (size, size))
        assert tensor.dtype == np.float32 and tensor.shape == (3, size, size)
        assert np.isfinite(tensor).all() and 0 <= tensor.min() <= tensor.max() <= 1
        with torch.inference_mode():
            raw = worker.model(torch.from_numpy(tensor).unsqueeze(0))
            out = single_class_nms(raw, {'prediction_confidence_floor': .001, 'nms_iou': .7, 'max_det': 300})[0].cpu().numpy()
        out = out[out[:, 4] >= .25]
        boxes = inverse_boxes(out[:, :4], affine)
        predictions = []
        for row, box in zip(out, boxes):
            valid = clip_and_validate_box(box, cropped.shape[1], cropped.shape[0])
            if valid is not None:
                global_box = [valid[0] + x1, valid[1] + y1, valid[2] + x1, valid[3] + y1]
                predictions.append({'crop_box_xyxy': list(valid), 'original_box_xyxy': global_box, 'confidence': float(row[4])})
        predictions.sort(key=lambda p: (p['original_box_xyxy'][1], p['original_box_xyxy'][0]))
        elapsed = (time.perf_counter() - started) * 1000
        record = {'name': name, 'window_xyxy': list(window), 'input_size': size, 'crop_shape': list(cropped.shape),
                  'letterbox_affine': affine, 'predictions': predictions, 'count': len(predictions),
                  'one_observation_preprocess_forward_nms_ms': elapsed}
        results.append(record)
        panel = annotate(cropped, predictions, f'{name} | conf0.25 | {len(predictions)} boxes')
        panel.save(OUTPUT / f'{name}-prediction.png')
        if name.endswith('crop640'):
            crop_panels.append(panel)
        print(name, [(round(p['confidence'], 3), p['original_box_xyxy']) for p in predictions], flush=True)
        (OUTPUT / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    expected = np.asarray([[*p['box_clipped_xyxy'], p['confidence']] for p in previous['result']['detections']]).reshape(-1, 5)
    actual = np.asarray([[*p['original_box_xyxy'], p['confidence']] for p in results[0]['predictions']]).reshape(-1, 5)
    parity = actual.shape == expected.shape and np.allclose(actual, expected, atol=1e-3, rtol=0)
    assert parity, 'Current full640 must reproduce existing result'
    # Check offset restoration on asymmetric crop/border fixture, including nonzero origin.
    _, mapped, affine = letterbox(fixture, (640, 640), bbox)
    restored = inverse_boxes(mapped, affine) + np.asarray([200., 150., 200., 150.])
    assert np.allclose(restored, bbox + [200., 150., 200., 150.])
    widths = [p.width for p in crop_panels]
    montage = Image.new('RGB', (sum(widths) + 20, max(p.height for p in crop_panels)), '#f3f5f8')
    offset = 0
    for p in crop_panels:
        montage.paste(p, (offset, 0))
        offset += p.width + 10
    montage.save(OUTPUT / 'three-crops-comparison.png')
    after = {p: sha(p) for p in before}
    assert before == after
    verification = {'created_at': datetime.now(ZoneInfo('Asia/Saigon')).isoformat(), 'model': status,
                    'image_origin': 'AI-generated diagnostic, not independent test', 'source_image': str(original),
                    'source_and_config_hashes_before': before, 'source_and_config_hashes_after': after,
                    'baseline640_parity': bool(parity), 'geometry_rgb_normalization_and_offset_fixtures': 'PASS',
                    'forwards': 5, 'confidence': .25, 'nms_iou': .7,
                    'timing_note': 'Single CPU observation; no warmup, not benchmark',
                    'crop_note': 'Regions manually selected using visible vehicle locations before inference. Not an automatic tiling system or detector recall estimate; cropping changes scale and context.',
                    'train': False, 'ocr': False, 'package_install': False, 'model_download': False,
                    'test_dataset_reads': 0, 'app_config_changed': False, 'results': results, 'script_sha256': sha(__file__)}
    (OUTPUT / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Baseline parity and source/config hashes PASS; output:', OUTPUT)


if __name__ == '__main__':
    main()
