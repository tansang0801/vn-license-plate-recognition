"""Mine a bounded, unapproved review queue using the existing app detector.

Reads BDD train only. Predictions and BDD object boxes are never plate labels.
No training, installation, network, checkpoint writes, or shutdown commands.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import time

from PIL import Image, ImageDraw, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
VEHICLES = {'car', 'truck', 'bus', 'motor', 'bike', 'motorcycle', 'bicycle', 'train'}
SEED = 'bdd-background-20261021-v001'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def iter_json_array(path, chunk_size=262144):
    """Stream top-level JSON objects without loading the 1.45 GB legacy file."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding='utf-8-sig') as stream:
        buffer = ''
        eof = False

        def more():
            nonlocal buffer, eof
            chunk = stream.read(chunk_size)
            buffer += chunk
            eof = not chunk

        more()
        buffer = buffer.lstrip()
        if not buffer.startswith('['):
            raise ValueError('Expected a top-level BDD JSON array')
        buffer = buffer[1:]
        first = True
        while True:
            buffer = buffer.lstrip()
            while not buffer and not eof:
                more()
                buffer = buffer.lstrip()
            if buffer.startswith(']'):
                if not first:
                    raise ValueError('Trailing comma in BDD array')
                buffer = buffer[1:] + stream.read()
                if buffer.strip():
                    raise ValueError('Trailing content after BDD array')
                return
            if not first:
                if not buffer.startswith(','):
                    raise ValueError('Missing array delimiter')
                buffer = buffer[1:].lstrip()
                while not buffer and not eof:
                    more()
                    buffer = buffer.lstrip()
                if buffer.startswith(']'):
                    raise ValueError('Trailing comma in BDD array')
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    more()
            if not isinstance(row, dict):
                raise ValueError('BDD record is not an object')
            yield row
            buffer = buffer[end:].lstrip()
            # A closing bracket after an object is valid; after a comma is not.
            while not buffer and not eof:
                more()
                buffer = buffer.lstrip()
            if buffer.startswith(']'):
                buffer = buffer[1:] + stream.read()
                if buffer.strip():
                    raise ValueError('Trailing content after BDD array')
                return
            first = False


def stable_rank(name):
    return hashlib.sha256((SEED + ':' + name).encode()).hexdigest()


def scene_group(name):
    # Conservative grouping heuristic, not a verified video identifier.
    return 'bdd_' + Path(name).stem.split('-')[0]


def stratum(row):
    a = row['attributes']
    return (a.get('timeofday', 'undefined'), a.get('scene', 'undefined'), row['has_traffic_objects'])


def balanced_take(rows, limit, key=None):
    buckets = defaultdict(list)
    for row in rows:
        buckets[stratum(row)].append(row)
    for bucket in buckets.values():
        bucket.sort(key=key or (lambda r: stable_rank(r['name'])))
    queues = {k: deque(v) for k, v in buckets.items()}
    selected, groups = [], set()
    while queues and len(selected) < limit:
        for k in sorted(list(queues), key=str):
            q = queues[k]
            while q and scene_group(q[0]['name']) in groups:
                q.popleft()
            if not q:
                del queues[k]
                continue
            row = q.popleft()
            selected.append(row)
            groups.add(scene_group(row['name']))
            if len(selected) == limit:
                break
    return selected


def overlap_fraction(box, region):
    x1, y1, x2, y2 = box
    a, b, c, d = region
    intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    return intersection / max((x2 - x1) * (y2 - y1), 1e-9)


def annotate_predictions(row, detections):
    result = []
    for detection in detections:
        box = detection['box_clipped_xyxy']
        vehicle_overlap = max((overlap_fraction(box, v['box']) for v in row['objects'] if v['category'] in VEHICLES), default=0)
        traffic_overlap = max((overlap_fraction(box, v['box']) for v in row['objects'] if v['category'] in {'traffic sign', 'traffic light'}), default=0)
        result.append({'box': box, 'confidence': detection['confidence'],
                       'vehicle_overlap_fraction': vehicle_overlap, 'traffic_overlap_fraction': traffic_overlap,
                       'outside_annotated_vehicle_candidate': vehicle_overlap < .1,
                       'confirmed_false_positive': False})
    return result


def review_queue(rows, total=500):
    suspicious = [r for r in rows if any(p['outside_annotated_vehicle_candidate'] for p in r['predictions'])]
    def score(r):
        return (-max((p['confidence'] for p in r['predictions'] if p['outside_annotated_vehicle_candidate']), default=0), stable_rank(r['name']))
    primary = balanced_take(suspicious, min(400, total), score)
    used = {scene_group(r['name']) for r in primary}
    other = [r for r in rows if scene_group(r['name']) not in used]
    diversity = balanced_take(other, total - len(primary), lambda r: (bool(r['predictions']), stable_rank(r['name'])))
    for r in primary:
        r['selection_reason'] = 'prediction_outside_BDD_vehicle_annotation_UNVERIFIED'
    for r in diversity:
        r['selection_reason'] = 'scene_diversity_control_UNVERIFIED'
    return primary + diversity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--scan', type=int, default=5000)
    parser.add_argument('--queue', type=int, default=500)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    artifact = args.artifact.resolve()
    output.mkdir(parents=True, exist_ok=False)
    artifact.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protected = [Path('D:/app/models/detection/best.pt'), Path('D:/app/app_config.json'),
                 Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002-verified/master_split.csv'),
                 Path('D:/TLCN/hard-cases/20261014-v001/manifest.json'),
                 Path('D:/TLCN/hard-cases/20261014-v001/review-progress.json')]
    fingerprints = {str(p): sha(p) for p in protected if p.is_file()}
    metadata = source / 'labels/bdd100k_labels_images_train.json'
    metadata_sha = sha(metadata)
    # Enumerate filenames only in official val/test: never decode or mine their images.
    counts = {s: len(list((source / 'images/100k' / s).glob('*.jpg'))) for s in ('train', 'val', 'test')}
    train_dir = source / 'images/100k/train'
    names = {p.name for p in train_dir.glob('*.jpg')}
    known_hashes = set()
    master = protected[2]
    with master.open(encoding='utf-8-sig', newline='') as stream:
        known_hashes.update(r['image_sha256'] for r in csv.DictReader(stream))
    compact, seen, missing = [], set(), []
    categories, attributes = Counter(), Counter()
    for index, r in enumerate(iter_json_array(metadata), 1):
        name = r['name']
        if Path(name).name != name or name in seen:
            raise ValueError('Unsafe or duplicate BDD name: ' + name)
        seen.add(name)
        if name not in names:
            missing.append(name)
            continue
        objects = []
        for label in r.get('labels', []):
            category = label.get('category', '')
            categories[category] += 1
            box = label.get('box2d')
            if box and category in VEHICLES | {'traffic sign', 'traffic light'}:
                objects.append({'category': category, 'box': [box[k] for k in ('x1', 'y1', 'x2', 'y2')]})
        a = r.get('attributes', {})
        attributes[(a.get('timeofday'), a.get('scene'))] += 1
        compact.append({'name': name, 'attributes': a, 'objects': objects,
                        'has_traffic_objects': any(o['category'] in {'traffic sign', 'traffic light'} for o in objects)})
        if index % 10000 == 0:
            print('Metadata records:', index, flush=True)
    inventory = {'source': str(source), 'image_counts': counts, 'train_metadata_records': len(seen),
                 'train_missing_metadata_count': len(names - seen), 'metadata_missing_images': missing,
                 'metadata_sha256': metadata_sha, 'categories': dict(categories),
                 'attributes': {str(k): v for k, v in attributes.items()},
                 'format': 'legacy BDD image labels; NOT plate ground truth',
                 'val_test_decoded': False, 'selected_split': 'train'}
    write_json(artifact / 'inventory.json', inventory)
    pool = balanced_take(compact, args.scan)
    if len(pool) != args.scan:
        raise ValueError('Insufficient distinct source groups')
    write_json(artifact / 'sample-plan.json', pool)
    del compact
    print('Selected train sample:', len(pool), flush=True)
    sys.path.insert(0, 'D:/app')
    from workers.detection_worker import DetectionWorker
    worker = DetectionWorker(device='cpu')
    info = worker.initialize()
    if info['status'] != 'ready':
        raise RuntimeError(info)
    worker.model.eval()
    write_json(artifact / 'environment.json', info)
    inferred, rejected, errors, timings = [], [], [], []
    seen_bytes, seen_pixels = set(), set()
    from core.image_ops import decode_image_bytes
    with (artifact / 'inference.jsonl').open('x', encoding='utf-8') as log:
        for index, row in enumerate(pool, 1):
            path = train_dir / row['name']
            try:
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if digest in known_hashes or digest in seen_bytes:
                    rejected.append({'name': row['name'], 'reason': 'exact_bytes_duplicate_old_or_pool'})
                    continue
                rgb = decode_image_bytes(data)
                h, w = rgb.shape[:2]
                pixels = hashlib.sha256(f'{w}x{h}:'.encode() + rgb.tobytes()).hexdigest()
                if pixels in seen_pixels:
                    rejected.append({'name': row['name'], 'reason': 'exact_RGB_duplicate_pool'})
                    continue
                seen_bytes.add(digest)
                seen_pixels.add(pixels)
                worker.ensure_unchanged()
                result = worker.handle_predict({'image_path': str(path), 'conf': .25, 'iou': .7,
                                                'max_det': 300, 'inference_profile': 'standard640'})
                if result['status'] != 'success':
                    raise RuntimeError(result)
                row.update(source_path=str(path), source_sha256=digest, pixel_sha256=pixels,
                           width=w, height=h, predictions=annotate_predictions(row, result['detections']),
                           inference_ms=result['latency_ms'])
                inferred.append(row)
                timings.append(result['latency_ms'])
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            except Exception as error:
                errors.append({'name': row['name'], 'error': repr(error)})
            if index % 100 == 0 or index == len(pool):
                log.flush()
                status = {'processed': index, 'successful': len(inferred), 'errors': errors,
                          'rejected': rejected, 'elapsed_seconds': time.perf_counter() - started,
                          'images_with_predictions': sum(bool(r['predictions']) for r in inferred)}
                write_json(artifact / 'progress.json', status)
                print(json.dumps({k: v for k, v in status.items() if k not in {'errors', 'rejected'}}), flush=True)
    if errors:
        write_json(artifact / 'errors.json', errors)
        raise RuntimeError('Inference failures: ' + str(len(errors)))
    chosen = review_queue(inferred, args.queue)
    if len(chosen) != args.queue:
        raise ValueError('Insufficient review queue')
    write_json(artifact / 'selected.json', chosen)
    sys.path.insert(0, str(PROJECT))
    from scripts.hard_case_review import HardCaseStore
    corpus = output / 'review'
    store = HardCaseStore(corpus)
    for index, row in enumerate(chosen, 1):
        path = Path(row['source_path'])
        if sha(path) != row['source_sha256']:
            raise ValueError('Source changed before import')
        imported = store.import_bytes(row['name'], path.read_bytes(), {
            'origin': 'BDD100K_Zenodo_7332349_candidate', 'source_path': str(path),
            'original_split': 'train', 'bdd_attributes': row['attributes'],
            'source_sha256': row['source_sha256'], 'selection_reason': row['selection_reason'],
            'label_warning': 'BDD object annotations do not include plates. All foreign plates count as plates.',
            'grouping': 'filename prefix conservative heuristic; user must verify scene group'})
        entry = store.row(imported['image_id'])
        entry['group_id'] = scene_group(row['name'])
        entry['suggested_partition'] = ''
        entry['suggestions'] = [{'run_id': SEED, 'profile': 'standard640', 'boxes': row['predictions']}]
        row['review_image_id'] = imported['image_id']
        store.save_manifest()
        if index % 50 == 0:
            print('Review snapshots:', index, flush=True)
    if store.decisions or len(store.rows) != len(chosen):
        raise ValueError('Review import unexpectedly approved or merged images')
    write_json(artifact / 'selected.json', chosen)
    thumbs = output / 'contact-sheets'
    thumbs.mkdir()
    for start in range(0, len(chosen), 20):
        page = Image.new('RGB', (1600, 5 * 240), '#f3f6f4')
        draw = ImageDraw.Draw(page)
        for slot, row in enumerate(chosen[start:start + 20]):
            with Image.open(row['source_path']) as raw:
                im = raw.convert('RGB')
            overlay = ImageDraw.Draw(im)
            for prediction in row['predictions']:
                overlay.rectangle(prediction['box'], outline='#ff8c00', width=3)
            im.thumbnail((392, 205))
            x, y = (slot % 4) * 400, (slot // 4) * 240
            page.paste(im, (x, y))
            draw.text((x + 3, y + 207), f"{start + slot + 1:03d} {row['name']}", fill='black')
            draw.text((x + 3, y + 222), f"{row['attributes'].get('timeofday')} | detections {len(row['predictions'])} | UNREVIEWED", fill='black')
        page.save(thumbs / f'page-{start // 20 + 1:02d}.jpg', quality=88)
    source_ok = all(sha(Path(r['source_path'])) == r['source_sha256'] for r in inferred)
    protected_ok = all(sha(p) == expected for p, expected in fingerprints.items())
    metadata_ok = sha(metadata) == metadata_sha
    state = HardCaseStore(corpus).state()
    snapshots_ok = all(sha(corpus / r['relative_path']) == r['image_sha256'] for r in state['rows'])
    if not (source_ok and protected_ok and metadata_ok and snapshots_ok):
        raise ValueError('Final hash verification failed')
    suspicious = sum(any(p['outside_annotated_vehicle_candidate'] for p in r['predictions']) for r in inferred)
    receipt = {'schema': 'bdd-background-mining/1', 'created_at': datetime.now().astimezone().isoformat(),
               'status': 'PREPARED_FOR_HUMAN_REVIEW_NOT_TRAINING_READY', 'inventory': inventory,
               'sample_requested': args.scan, 'inference_successful': len(inferred),
               'images_with_predictions': sum(bool(r['predictions']) for r in inferred),
               'detections_total': sum(len(r['predictions']) for r in inferred),
               'images_with_predictions_outside_annotated_vehicles_UNVERIFIED': suspicious,
               'review_images': len(chosen), 'review_counts': state['counts'],
               'selection_reasons': dict(Counter(r['selection_reason'] for r in chosen)),
               'selected_timeofday': dict(Counter(r['attributes'].get('timeofday') for r in chosen)),
               'selected_scene': dict(Counter(r['attributes'].get('scene') for r in chosen)),
               'mean_inference_ms': statistics.mean(timings), 'elapsed_seconds': time.perf_counter() - started,
               'model_sha256': fingerprints[str(protected[0])], 'settings': {'profile': 'standard640', 'confidence': .25, 'iou': .7, 'device': 'cpu'},
               'errors': errors, 'duplicate_rejections': rejected,
               'checks': {'source_sample_hashes_unchanged': source_ok, 'metadata_hash_unchanged': metadata_ok,
                          'old_model_config_manifest_review_unchanged': protected_ok,
                          'review_snapshot_hashes_pass': snapshots_ok,
                          'exact_bytes_overlap_old_dataset_checked': True,
                          'old_dataset_pixel_near_duplicate_audit_complete': False,
                          'no_train_labels_or_exports': not any((corpus / 'labels').rglob('*.txt')) and not any((corpus / 'exports').iterdir())},
               'protected_before_after_sha256': fingerprints, 'human_reviewed': 0, 'confirmed_false_positives': 0,
               'confirmed_backgrounds': 0, 'training': False, 'model_modified': False,
               'warning': 'No FP rate or model quality metric can be computed without independent plate labels. BDD vehicle overlap is a ranking heuristic only. Foreign plates are plates. Holdout/test images not mined.'}
    write_json(artifact / 'receipt.json', receipt)
    write_json(output / 'receipt.json', receipt)
    write_json(output / 'selected.json', chosen)
    print(json.dumps({k: receipt[k] for k in ('status', 'inference_successful', 'review_images', 'images_with_predictions', 'elapsed_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
