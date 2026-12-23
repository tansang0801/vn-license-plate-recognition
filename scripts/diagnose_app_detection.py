"""Read-only CPU inference experiments on saved app photos, never dataset test/train.

Run using the app's existing detection Python. No installations or downloads.
Tiling here is a small explicit experiment inspired by SAHI, not the SAHI package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origins(length, window):
    step = max(1, round(window * .8))
    return sorted(set([*range(0, max(1, length-window+1), step), max(0, length-window)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='append', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.app.resolve()))
    import numpy as np
    import torch
    from torchvision.ops import nms
    from PIL import Image, ImageDraw, ImageFont
    from core.image_ops import prepare_detection_tensor, inverse_boxes, letterbox, clip_and_validate_box
    from workers.detection_worker import DetectionWorker, single_class_nms

    worker = DetectionWorker(device='cpu')
    status = worker.initialize()
    if status['status'] != 'ready':
        raise RuntimeError(status)
    # Verify the actual shared transform on asymmetric/border fixtures at both sizes.
    fixture = np.zeros((73, 119, 3), dtype=np.uint8)
    fixture[..., 0] = 255
    boxes = np.array([[0., 0., 119., 73.], [1., 7., 58., 72.]])
    for size in (640, 960):
        _, mapped, affine = letterbox(fixture, (size, size), boxes)
        assert np.allclose(inverse_boxes(mapped, affine), boxes)
        tensor, _ = prepare_detection_tensor(fixture, (size, size))
        assert tensor.shape == (3, size, size) and tensor.dtype == np.float32
        assert 0 <= tensor.min() <= tensor.max() <= 1
        assert tensor[0, size//2, size//2] == 1 and tensor[2, size//2, size//2] == 0

    def infer(rgb, size):
        tensor, affine = prepare_detection_tensor(rgb, (size, size))
        with torch.inference_mode():
            raw = worker.model(torch.from_numpy(tensor).unsqueeze(0))
            detected = single_class_nms(raw, {'prediction_confidence_floor': .001,
                                             'nms_iou': .7, 'max_det': 300})[0].cpu().numpy()
        mapped = inverse_boxes(detected[:, :4], affine)
        valid = []
        for box, row in zip(mapped, detected):
            clipped = clip_and_validate_box(box, rgb.shape[1], rgb.shape[0])
            if clipped is not None:
                valid.append([*clipped, float(row[4])])
        return np.array(valid, dtype=np.float64).reshape(-1, 5)

    # Warm each shape once, separately from reported per-photo inference times.
    infer(fixture, 640)
    infer(fixture, 960)
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 16) if font_path.is_file() else ImageFont.load_default()
    records = []
    for run in args.run:
        folder = args.app / 'outputs' / run
        saved = json.loads((folder/'results.json').read_text(encoding='utf-8'))
        for index, original in enumerate(sorted(folder.glob('image-*/original.png'))):
            rgb = np.load(original.parent/'source-rgb.npy', allow_pickle=False)
            assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
            started = time.perf_counter()
            full = infer(rgb, 640)
            ms640 = (time.perf_counter()-started)*1000
            started = time.perf_counter()
            larger = infer(rgb, 960)
            ms960 = (time.perf_counter()-started)*1000
            h, w = rgb.shape[:2]
            tile_h, tile_w = round(h/1.8), round(w/1.8)
            tile_results, tile_windows = [full.copy()], []
            started = time.perf_counter()
            for y in origins(h, tile_h):
                for x in origins(w, tile_w):
                    tile_windows.append([x, y, x+tile_w, y+tile_h])
                    found = infer(rgb[y:y+tile_h, x:x+tile_w].copy(), 640)
                    found[:, [0, 2]] += x
                    found[:, [1, 3]] += y
                    tile_results.append(found)
            all_boxes = np.concatenate(tile_results)
            # Global NMS in original coordinates; FP32 to match torchvision CPU kernel.
            all_boxes = all_boxes[all_boxes[:, 4] >= .25]
            keep = nms(torch.tensor(all_boxes[:, :4], dtype=torch.float32),
                       torch.tensor(all_boxes[:, 4], dtype=torch.float32), .5).numpy()[:300]
            tiled = all_boxes[keep]
            ms_tiles = ms640+(time.perf_counter()-started)*1000
            variants = [('640_conf025', full[full[:, 4] >= .25], ms640),
                        ('640_conf010', full[full[:, 4] >= .10], ms640),
                        ('960_conf025', larger[larger[:, 4] >= .25], ms960),
                        ('whole_plus_tiles_conf025', tiled, ms_tiles)]
            old = saved['results'][index]['plates']
            expected = np.array([[*p['box_clipped_xyxy'], p['detection_conf']] for p in old]).reshape(-1, 5)
            actual = variants[0][1]
            key = lambda a: a[np.lexsort((a[:, 0], a[:, 1]))] if len(a) else a
            parity = expected.shape == actual.shape and np.allclose(key(expected), key(actual), atol=1e-3, rtol=0)
            record = {'source_run': run, 'image_name': saved['results'][index]['image_name'],
                      'source_png_sha256': sha(original), 'source_rgb_sha256': sha(original.parent/'source-rgb.npy'),
                      'shape': list(rgb.shape), 'saved_app_baseline_parity': bool(parity),
                      'tile_windows': tile_windows, 'variants': {}}
            panels = []
            for name, found, elapsed in variants:
                record['variants'][name] = {'predictions': found.tolist(), 'count': len(found),
                                           'inference_ms_single_observation': elapsed}
                pic = Image.fromarray(rgb)
                scale = min(1, 640/w)
                pic = pic.resize((round(w*scale), round(h*scale)))
                panel = Image.new('RGB', (640, 450), 'white')
                thumb_scale = min(scale, 420/h)
                pic = Image.fromarray(rgb).resize((round(w*thumb_scale), round(h*thumb_scale)))
                panel.paste(pic, (0, 30))
                draw = ImageDraw.Draw(panel)
                draw.text((5, 5), f'{name}: {len(found)} boxes, {elapsed:.0f} ms', fill='black', font=font)
                for row in found:
                    box = row[:4]*thumb_scale
                    box[[1, 3]] += 30
                    draw.rectangle(tuple(box), outline='#00ff70', width=2)
                    draw.text((box[0], max(30, box[1]-18)), f'{row[4]:.2f}', fill='#008844', font=font)
                panels.append(panel)
            montage = Image.new('RGB', (1280, 900), 'white')
            for j, panel in enumerate(panels):
                montage.paste(panel, ((j % 2)*640, (j//2)*450))
            montage.save(args.output/f'{run}-{index+1:03d}.png')
            records.append(record)
            print(run, [(n, len(f), round(t)) for n, f, t in variants], 'parity', parity, flush=True)
            # Keep partial results if a later image fails.
            (args.output/'results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    evidence = {'kind': 'CPU inference diagnostics; no training, no ground truth metrics',
                'checkpoint': status, 'script_sha256': sha(__file__),
                'shared_sources': {str(p.relative_to(args.app)): sha(p) for p in
                                   [args.app/'core/image_ops.py', args.app/'workers/detection_worker.py',
                                    args.app/'core/checkpoint_loader.py']},
                'geometry_rgb_fixtures': 'PASS', 'saved_app_parity_all': all(r['saved_app_baseline_parity'] for r in records),
                'warmup_for_each_shape': 1, 'seed': None, 'image_count': len(records),
                'test_payload_reads': 0, 'packages_installed': False, 'model_downloads': False,
                'timing_note': 'One warm CPU observation per image; excludes load, OCR and saving. Not a throughput benchmark.',
                'tiling_note': 'Whole640 plus original-RGB 2x2 tiles, about20% overlap, each640, global NMS IoU0.5; not SAHI library.'}
    (args.output/'verification.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
