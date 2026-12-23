"""Assess a candidate without altering data or reading test image/label contents."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image

ROOT = Path(r'C:\Users\PC\Downloads\archive (9)\vn_license_plate')
PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'artifacts' / 'dataset-candidate-archive9-20261007'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def family(stem):
    return re.sub(r'[_-]?\d+$', '', stem).rstrip('_-') or '(numeric names)'


def main():
    contract = json.loads((PROJECT / 'artifacts/dataset-processing-20261005-v001/execution-contract.json').read_text(encoding='utf-8-sig'))
    old_root = Path(contract['datasets']['detection']['root'])
    existing = defaultdict(set)
    if (old_root / 'master_split.csv').is_file():
        with (old_root / 'master_split.csv').open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                existing[row['image_sha256']].add(row['partition'])
    stats = {}
    records = []
    hashes = defaultdict(list)
    groups = defaultdict(Counter)
    for split in ('train', 'valid'):
        images = sorted(p for p in (ROOT / split / 'images').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
        labels = {p.stem: p for p in (ROOT / split / 'labels').glob('*.txt')}
        issues = []
        box_counts = Counter()
        dimensions = Counter()
        blank = 0
        total_boxes = 0
        short_640 = []
        area_ratios = []
        for index, path in enumerate(images):
            key = sha(path)
            hashes[key].append((split, path.name))
            group = family(path.stem)
            groups[group][split] += 1
            record = {'split': split, 'filename': path.name, 'sha256': key, 'family_hint': group,
                      'existing_hash_partitions': sorted(existing.get(key, set()))}
            try:
                with Image.open(path) as im:
                    width, height = im.size
                    im.verify()
                dimensions[f'{width}x{height}'] += 1
                record['shape_wh'] = [width, height]
            except Exception as exc:
                issues.append({'image': path.name, 'issue': 'image_read', 'error': str(exc)})
                records.append(record)
                continue
            label = labels.get(path.stem)
            if label is None:
                issues.append({'image': path.name, 'issue': 'missing_label'})
                records.append(record)
                continue
            lines = label.read_text(encoding='utf-8-sig').splitlines()
            lines = [line for line in lines if line.strip()]
            if not lines:
                blank += 1
            valid_boxes = []
            for number, line in enumerate(lines, 1):
                try:
                    values = line.split()
                    if len(values) != 5:
                        raise ValueError('expected class cx cy w h')
                    cls, cx, cy, bw, bh = map(float, values)
                    if not all(math.isfinite(v) for v in (cls, cx, cy, bw, bh)):
                        raise ValueError('nonfinite')
                    if cls != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                        raise ValueError('class/range invalid')
                    if cx-bw/2 < -1e-5 or cy-bh/2 < -1e-5 or cx+bw/2 > 1+1e-5 or cy+bh/2 > 1+1e-5:
                        raise ValueError('box outside image')
                    valid_boxes.append([cls, cx, cy, bw, bh])
                    total_boxes += 1
                    area_ratios.append(bw * bh)
                    short_640.append(min(bw*width, bh*height)*640/max(width, height))
                except ValueError as exc:
                    issues.append({'image': path.name, 'line': number, 'issue': str(exc)})
            box_counts[len(valid_boxes)] += 1
            record['boxes'] = valid_boxes
            records.append(record)
            if (index+1) % 1000 == 0:
                print(f'{split}: inspected {index+1}/{len(images)}', flush=True)
        image_stems = {p.stem for p in images}
        stats[split] = {'images': len(images), 'label_files': len(labels), 'empty_labels': blank,
                        'orphan_label_files': len(set(labels)-image_stems),
                        'boxes_valid_geometry': total_boxes, 'images_by_box_count': dict(box_counts),
                        'top_shapes_wh': dimensions.most_common(8), 'label_or_image_issue_count': len(issues),
                        'issues': issues, 'short_bbox_side_at640_lt16': sum(v < 16 for v in short_640),
                        'note_size_flag': 'Exploratory pixel-size flag, not an externally standardized difficulty classifier.'}
    test_images = list((ROOT / 'test/images').iterdir())
    test_labels = list((ROOT / 'test/labels').glob('*.txt'))
    stats['test'] = {'images': len(test_images), 'label_files': len(test_labels), 'contents_read': False}
    duplicate_sets = [v for v in hashes.values() if len(v) > 1]
    cross_split = [v for v in duplicate_sets if len({s for s, _ in v}) > 1]
    shared_groups = {g: dict(count) for g, count in groups.items() if len(count) > 1}
    match_counts = Counter()
    for record in records:
        for partition in record['existing_hash_partitions']:
            match_counts[partition] += 1
    report = {'schema': 'candidate-detection-audit/1', 'recorded_at': datetime.now().astimezone().isoformat(),
              'candidate_root': str(ROOT), 'split_stats': stats,
              'exact_duplicate_groups_train_valid': len(duplicate_sets),
              'exact_duplicate_excess_images_train_valid': sum(len(v)-1 for v in duplicate_sets),
              'exact_duplicate_groups_cross_train_valid': len(cross_split),
              'cross_split_duplicate_examples': cross_split[:10],
              'existing_dataset_exact_file_hash_matches': dict(match_counts),
              'hash_comparison_limit': 'No pixel/perceptual comparison; recompressed/resized duplicates can escape file hashes. Existing test images and labels were not opened.',
              'family_name_hints_across_train_valid': shared_groups,
              'family_hint_limit': 'Filename prefix overlap suggests repeated sources; it alone does not prove same vehicle/video or leakage.',
              'all_family_counts': {g: dict(v) for g, v in groups.items()},
              'ocr_transcript_annotations_found': False,
              'source_url_license_verified': False,
              'candidate_test_contents_read': False, 'dataset_modified': False, 'model_loaded_or_trained': False}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'train-valid-inventory.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    compact = {k: v for k, v in report.items() if k not in {'all_family_counts', 'family_name_hints_across_train_valid'}}
    compact['shared_family_hints_count'] = len(shared_groups)
    compact['top_families'] = sorted(((g, dict(v)) for g, v in groups.items()), key=lambda item: sum(item[1].values()), reverse=True)[:12]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
