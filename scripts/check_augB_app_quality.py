"""Compare two trusted local checkpoints on previously supplied app images, not test data."""
from pathlib import Path
import sys
import json
import hashlib
import statistics
from copy import deepcopy
from PIL import Image, ImageDraw, ImageFont

APP = Path('D:/app')
sys.path.insert(0, str(APP))
from config import load_settings
from pipeline.service import ModelService
from core.checkpoint_loader import compute_sha256

DEST = Path(__file__).resolve().parents[1] / 'artifacts/app-detection-quality-20261012-v001'
DEST.mkdir(exist_ok=False)
sources = [
    ('20261011-164042-533112e3', 'Toyota'),
    ('20261011-164058-88eb53d1', 'two-cars'),
    ('20261011-164137-f3bf70d5', 'motorbikes-truck'),
    ('20261011-164153-450f125f', 'VF9-advertising'),
    ('20261011-164211-183b5273', 'Range-Rover'),
    ('20261011-164235-bba4f337', 'street-1080p'),
    ('20261012-203515-540fe5ff', 'used-car'),
    ('20261012-203529-546bdc83', 'home-banner'),
    ('20261012-203546-971c321a', 'Dieu0096'),
    ('20261012-203622-bccd730a', 'DSC9543'),
]
checkpoints = {'old': Path('C:/Users/PC/Downloads/best (2).pt'),
               'new': APP / 'models/detection/best.pt'}
expected = {'old': 'dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235',
            'new': '0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3'}
cases = []
for run, name in sources:
    result = json.loads((APP / 'outputs' / run / 'results.json').read_text(encoding='utf-8'))['results'][0]
    path = APP / 'outputs' / run / result['original_file']
    cases.append({'id': name, 'name': result['image_name'], 'source': str(path),
                  'source_sha256': compute_sha256(path), 'predictions': {}})
loads = {}
for label, ckpt in checkpoints.items():
    assert compute_sha256(ckpt) == expected[label]
    settings = deepcopy(load_settings())
    settings['detection'].update(checkpoint=str(ckpt), device='cpu')
    service = ModelService(settings)
    try:
        loads[label] = service.load('detection')
        assert loads[label]['checkpoint_loaded'], loads[label]
        for case in cases:
            response = service.predict('detection', {'image_path': case['source'], 'conf': .25, 'iou': .7, 'max_det': 300})
            assert response['status'] == 'success'
            case['predictions'][label] = response
    finally:
        service.close()

font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
for case in cases:
    original = Image.open(case['source']).convert('RGB')
    scale = min(900 / original.width, 650 / original.height)
    w, h = int(original.width * scale), int(original.height * scale)
    canvas = Image.new('RGB', (1820, h + 300), '#f0f3f6')
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(('old', 'new')):
        x = i * 920
        panel = original.resize((w, h), Image.Resampling.LANCZOS)
        pd = ImageDraw.Draw(panel)
        preds = case['predictions'][label]['detections']
        for d in preds:
            box = [v * scale for v in d['box_clipped_xyxy']]
            pd.rectangle(box, outline='#00ff00', width=3)
            pd.text((box[0], max(0, box[1] - 20)), f"{d['detection_id']}:{d['confidence']:.3f}", font=small, fill='#00ff00', stroke_width=1, stroke_fill='black')
        draw.text((x + 8, 5), f"{label.upper()} | {case['name']} | {len(preds)} predictions", font=font, fill='black')
        canvas.paste(panel, (x + 8, 35))
        for j, d in enumerate(preds[:6]):
            crop = original.crop(d['crop_xyxy'])
            crop.thumbnail((140, 140), Image.Resampling.LANCZOS)
            xx = x + 8 + j * 150
            yy = h + 65
            canvas.paste(crop, (xx, yy))
            draw.text((xx, yy + 145), f"#{d['detection_id']} {d['confidence']:.3f}", font=small, fill='black')
    out = DEST / f"{case['id']}.png"
    canvas.save(out)
    case['comparison_figure'] = str(out)
    assert compute_sha256(case['source']) == case['source_sha256']

report = {'schema': 'app-detector-quality-diagnostic/1', 'conditions': {'imgsz': 640, 'confidence': .25, 'nms_iou': .7, 'device': 'cpu', 'task': 'detection'},
          'models': loads, 'cases': cases, 'model_hashes': expected, 'model_forwards': 20,
          'ground_truth': 'No user-verified boxes; visual diagnostic, not independent test',
          'test_dataset_read': False, 'train_run': False, 'app_configuration_changed': False,
          'total_predictions': {l: sum(c['predictions'][l]['plate_count'] for c in cases) for l in checkpoints},
          'median_forward_nms_ms': {l: statistics.median(c['predictions'][l]['forward_nms_ms'] for c in cases) for l in checkpoints}}
(DEST / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k not in ('models','cases')}, ensure_ascii=False, indent=2))
