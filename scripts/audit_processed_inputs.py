"""Execute train/validation inputs, compare frozen memberships, publish QA evidence.

Does not alter datasets or train a model. Test pixels are never passed to input
transforms. The training adapter returns tensors and is not a trainer integration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.plate_input_pipeline import load_sample, inverse_boxes, read_verified


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, values):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(detector, ocr, output):
    start = time.monotonic()
    cv2.setNumThreads(1)
    contract = json.loads(Path('artifacts/dataset-process-audit-20261004-v001/current_dataset_contract.json').read_text(encoding='utf-8'))
    for ref in (contract['detector']['master'], contract['ocr']['manifest']):
        require(sha(ref['path']) == ref['sha256'], 'PARENT_CONTRACT_DRIFT')
    det = rows(detector / 'master_split.csv')
    rec = rows(ocr / 'manifest.csv')
    require(det == rows(contract['detector']['master']['path']), 'DETECTOR_FROZEN_ROWS_CHANGED')
    require(rec == rows(contract['ocr']['manifest']['path']), 'OCR_FROZEN_ROWS_CHANGED')
    payload_reports = {}
    for task, root in [('detection', detector), ('ocr', ocr)]:
        checksums = json.loads((root / 'checksums.json').read_text(encoding='utf-8'))
        print(json.dumps(dict(phase='verify_published_checksums', task=task, files=len(checksums))), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for good in pool.map(lambda kv: sha(root / kv[0]) == kv[1], checksums.items()):
                require(good, 'PUBLISHED_PAYLOAD_DRIFT')
        payload_reports[task] = dict(status='PASS', files=len(checksums), checksums_sha256=sha(root / 'checksums.json'))
    # Warm pinned dependency once before using parallel workers.
    from ultralytics.data.augment import LetterBox
    input_rows = {}
    for task, root, selected, profile in [
        ('detection', detector, [r for r in det if r['partition'] in {'train', 'validation'}], 'detector_s8'),
        ('ocr', ocr, [r for r in rec if r['status'] == 'exported' and r['split'] in {'train', 'validation'}], 'identity')]:
        print(json.dumps(dict(phase='full_input_pass', task=task, images=len(selected))), flush=True)
        def inspect(row):
            sample = load_sample(root, row, task=task, augmentation=profile, seed=20261005, epoch=0, draw=0)
            tensor = sample['image']
            require(tensor.dtype == np.float32 and tensor.flags.c_contiguous and np.isfinite(tensor).all(), 'TENSOR_DTYPE_OR_FINITE')
            require(0 <= tensor.min() <= tensor.max() <= 1, 'TENSOR_RANGE')
            error = 0.0
            trial_applied, trial_gain = False, 1.0
            if task == 'detection':
                target = sample['target']
                error = float(np.abs(inverse_boxes(target['boxes_xyxy'], sample['affine']) - target['source_boxes_xyxy']).max())
                require(error < 1e-6, 'INPUT_BBOX_INVERSE')
                b = target['boxes_xywh_normalized']
                require(np.isfinite(b).all() and (b >= 0).all() and (b <= 1).all(), 'INPUT_BBOX_NORMALIZED')
            else:
                alphabet = json.loads((root / 'charset.json').read_text(encoding='utf-8'))
                text = sample['target']['text']
                encoded = [alphabet['character_to_index'][c] for c in text]
                require(''.join(alphabet['characters'][i] for i in encoded) == text, 'CHARACTER_ROUNDTRIP')
                trial = load_sample(root, row, task=task, augmentation='ocr_brightness', seed=20261005, epoch=0, draw=0)
                require(trial['target'] == sample['target'] and trial['affine'] == sample['affine'] and trial['image'].shape == tensor.shape, 'OCR_TRIAL_CHANGED_TARGET_OR_GEOMETRY')
                if sample['partition'] == 'validation':
                    require(np.array_equal(trial['rgb'], sample['rgb']), 'OCR_TRIAL_AUGMENTED_VALIDATION')
                trial_applied, trial_gain = trial['augmentation']['applied'], trial['augmentation']['gain']
            a = sample['affine']
            return dict(image_id=row['image_id'], group_id=row['group_id'], partition=sample['partition'],
                        tensor_shape='x'.join(map(str, tensor.shape)), tensor_min=float(tensor.min()), tensor_max=float(tensor.max()),
                        bbox_inverse_error_px=error, sx=a['sx'], sy=a['sy'], pad_left=a['pad_left'], pad_top=a['pad_top'],
                        augmentation=profile, applied=sample['augmentation']['applied'], gain=sample['augmentation']['gain'],
                        optional_trial_applied=trial_applied, optional_trial_gain=trial_gain,
                        seed=20261005, epoch=0, draw=0, label_status=row.get('label_status', row.get('review_status', '')))
        results = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, value in enumerate(pool.map(inspect, selected), 1):
                results.append(value)
                if n % 5000 == 0:
                    print(json.dumps(dict(phase='inputs_verified', task=task, images=n)), flush=True)
        write_csv(output / f'{task}-input-validation.csv', results)
        input_rows[task] = results
    samples = rows('docs/chat-luong-du-lieu-nguon-2026-10-04/danh-sach-mau.csv')
    observed = {(s['dataset'], s['relative_path']): s for s in samples}
    det_metadata = rows(detector / 'normalized_metadata.csv')
    det_by_id = {r['image_id']: r for r in det_metadata}
    det_by_path = {r['relative_path']: r for r in det_metadata}
    # Export manifest intentionally excludes quarantine/duplicates. Source QA
    # includes those records, so evidence must join the full source inventory.
    ocr_source = rows(ocr / 'source_records.csv')
    ocr_by_path = {r['source_relative_path']: r for r in ocr_source}
    # Evidence sidecar describes AI observations; never upgrades them to human truth.
    evidence = []
    for s in samples:
        current = det_by_path[s['relative_path']] if s['dataset'] == 'VNLP' else ocr_by_path[s['relative_path']]
        require(current.get('source_sha256', current.get('image_sha256')) == s['source_sha256'], 'QA_SOURCE_BINDING')
        evidence.append(dict(sample_id=s['sample_id'], dataset=s['dataset'], image_id=current['image_id'],
            source_sha256=s['source_sha256'], layout=s['layout'], label_assessment=s['label_assessment'],
            observations=s['observations_vi'], review_basis=s['review_basis'], reviewer=s['reviewer'], human_verified=False,
            dataset_root=str(detector if s['dataset'] == 'VNLP' else ocr), disposition='inherited_observation_only'))
    write_csv(output / 'inherited-qa-evidence.csv', evidence)
    queue = []
    for row in det:
        if row['partition'] == 'test':
            continue
        source = det_by_id[row['image_id']]
        obs = observed.get(('VNLP', source['relative_path']), {})
        reasons = []
        if obs.get('label_assessment') == 'can_review_bien_bbox':
            reasons.append('bbox_edge_uncertain')
        if source['raw_bbox_xyxy'] != source['approved_bbox_xyxy']:
            reasons.append('verify_inherited_bbox_correction_overlay')
        if reasons:
            queue.append(dict(dataset='VNLP', image_id=row['image_id'], group_id=row['group_id'], partition=row['partition'], source_relative_path=source['relative_path'], source_sha256=row['image_sha256'], raw_label=source['raw_plate'], current_label=source['approved_bbox_xyxy'], reason=';'.join(reasons), status='pending_human_review', proposed_label='', adjudicated_label='', reviewer='', evidence=''))
    for row in rec:
        if row['status'] != 'exported' or row['split'] not in {'train', 'validation'}:
            continue
        obs = observed.get(('OCR', row['source_relative_path']), {})
        reasons = []
        if obs.get('label_assessment') == 'chua_xac_minh':
            reasons.append('source_whole_string_unresolved')
        if row['split'] == 'validation':
            reasons.append('validation_census_before_official_scoring')
        if 'J' in row['text']:
            reasons.append('rare_J_train_group_review')
        if 'Đ' in row['text']:
            reasons.append('D_stroke_transcript_review')
        if obs.get('layout') == 'hai_hang':
            reasons.append('two_row_reading_order')
        if reasons:
            queue.append(dict(dataset='OCR', image_id=row['image_id'], group_id=row['group_id'], partition=row['split'], source_relative_path=row['source_relative_path'], source_sha256=row['image_sha256'], raw_label=row['raw_label'], current_label=row['text'], reason=';'.join(reasons), status='pending_human_review', proposed_label='', adjudicated_label='', reviewer='', evidence=''))
    write_csv(output / 'semantic-review-queue.csv', queue)
    preview = []
    for task, root, records in [('detection', detector, det), ('ocr', ocr, rec)]:
        candidates = []
        for row in records:
            part = row['partition'] if task == 'detection' else row['split']
            if part not in {'train', 'validation'} or (task == 'ocr' and row['status'] != 'exported'):
                continue
            path = det_by_id[row['image_id']]['relative_path'] if task == 'detection' else row['source_relative_path']
            obs = observed.get(('VNLP' if task == 'detection' else 'OCR', path))
            if obs and (task == 'detection' or obs['label_assessment'] in {'doi_chieu_khop_csv_theo_hop_dong', 'render_khop_csv_theo_hop_dong'}):
                candidates.append((row, obs))
        chosen = []
        desired = ['Đ', 'hai_hang', 'generated', 'validation', 'bbox_nguon_sai_ro', 'mot_hang']
        for tag in desired:
            for row, obs in candidates:
                hit = tag in row.get('text', '') or obs['layout'] == tag or row.get('source_kind') == tag or row.get('partition', row.get('split')) == tag or obs['label_assessment'] == tag
                if hit and row['image_id'] not in {r['image_id'] for r, _ in chosen}:
                    chosen.append((row, obs))
                    break
        for item in candidates:
            if len(chosen) >= 6:
                break
            if item[0]['image_id'] not in {r['image_id'] for r, _ in chosen}:
                chosen.append(item)
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
        sheet = Image.new('RGB', (1440, len(chosen) * 360), '#f3f4f6')
        draw = ImageDraw.Draw(sheet)
        for index, (row, obs) in enumerate(chosen):
            baseline = load_sample(root, row, task=task)
            profile = 'detector_s8' if task == 'detection' else 'ocr_brightness'
            draw_key = 0
            trial = load_sample(root, row, task=task, augmentation=profile, draw=draw_key)
            if baseline['partition'] == 'train':
                while not trial['augmentation']['applied'] and draw_key < 20:
                    draw_key += 1
                    trial = load_sample(root, row, task=task, augmentation=profile, draw=draw_key)
            rel = row['image'] if task == 'detection' else row['export_relative_path']
            raw = cv2.cvtColor(cv2.imdecode(np.frombuffer(read_verified(root, rel, row['image_sha256']), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)
            arrays = [raw.copy(), baseline['rgb'].copy(), trial['rgb'].copy()]
            if task == 'detection':
                for arr, boxes in zip(arrays, [baseline['target']['source_boxes_xyxy'], baseline['target']['boxes_xyxy'], trial['target']['boxes_xyxy']]):
                    for b in boxes:
                        x1, y1, x2, y2 = np.rint(b).astype(int)
                        cv2.rectangle(arr, (x1, y1), (x2, y2), (255, 25, 25), 2)
            for col, (arr, title) in enumerate(zip(arrays, ['Source + current bbox' if task == 'detection' else 'Whole source crop', 'Fit + pad baseline', f'{profile}; gain={trial["augmentation"]["gain"]:.3f}'])):
                panel = Image.fromarray(arr)
                if task == 'ocr':
                    scale = min(460 / panel.width, 288 / panel.height)
                    panel = panel.resize((max(1, round(panel.width * scale)), max(1, round(panel.height * scale))), Image.Resampling.NEAREST)
                else:
                    panel.thumbnail((460, 288), Image.Resampling.BILINEAR)
                sheet.paste(panel, (col * 480 + (480 - panel.width) // 2, index * 360 + 42 + (288 - panel.height) // 2))
                draw.text((col * 480 + 12, index * 360 + 12), title, font=font, fill='#111827')
            label = row.get('text', det_by_id.get(row['image_id'], {}).get('raw_plate', ''))
            draw.text((12, index * 360 + 332), f'{obs["sample_id"]} | {baseline["partition"]} | {obs["layout"]} | target={label} | AI observation; human pending', font=font, fill='#111827')
            preview.append(dict(task=task, sample_id=obs['sample_id'], image_id=row['image_id'], partition=baseline['partition'], source_sha256=row['image_sha256'], augmentation=trial['augmentation'], seed=20261005, epoch=0, draw=draw_key))
        sheet.save(output / f'{task}-before-after.png')
    write_json(output / 'preview-manifest.json', preview)
    report = dict(status='PASS_INPUT_STRUCTURE', memberships_unchanged=True, checksum_validation=payload_reports,
        input_counts={task: dict(Counter(r['partition'] for r in rr)) for task, rr in input_rows.items()},
        input_shapes={task: dict(Counter(r['tensor_shape'] for r in rr)) for task, rr in input_rows.items()},
        train_brightness_applied={task: sum(r['applied'] for r in rr) for task, rr in input_rows.items()},
        ocr_optional_brightness_trial_applied=sum(r['optional_trial_applied'] for r in input_rows['ocr']),
        max_bbox_inverse_error_px=max(r['bbox_inverse_error_px'] for r in input_rows['detection']),
        test_transformed_or_augmented=0, test_visual_review=0, pending_semantic_queue=dict(Counter(r['dataset'] for r in queue)),
        queued_ocr_unresolved=sum('source_whole_string_unresolved' in r['reason'] for r in queue),
        semantic_review_complete=False, independent_human_signoff=False, training_runs=0,
        elapsed_seconds=round(time.monotonic() - start, 2))
    write_json(output / 'input-report.json', report)
    bindings = {}
    for task, root, names in [('detection', detector, ['master_split.csv', 'validation.json', 'checksums.json', 'evaluation_slices.csv', 'recommended_config.json']),
                              ('ocr', ocr, ['manifest.csv', 'charset.json', 'validation.json', 'checksums.json'])]:
        bindings[task] = dict(root=str(root), files={name: dict(path=str(root / name), sha256=sha(root / name)) for name in names})
    write_json(output / 'execution-contract.json', dict(schema='dataset-processing-execution/1', date='2026-10-05', datasets=bindings,
        code={str(p): sha(p) for p in [Path('scripts/plate_input_pipeline.py'), Path('scripts/reprocess_vnlp_locked_split.py'), Path('scripts/validate_reprocessed_vnlp.py'), Path(__file__)]},
        detection=dict(shape=[640, 640], method='letterbox', interpolation='bilinear', padding=114, RGB=True, normalize='float32/255 exactly once', augmentation='S8 h=0,s=0,v=.2; train only'),
        ocr=dict(shape=[64, 192], method='letterbox', baseline_augmentation='identity', optional_trial='ocr_brightness p=.5 gain=.9..1.1; train only', charset='Đ preserved', special_tokens='not chosen; recognizer integration still required'),
        validation_augmentation=False, test_access='blocked by input loader', loader_use='reference tensor/target adapter; must integrate with chosen trainer without second normalization, resize or augmentation', status='prepared_candidate_semantic_QA_pending', model_training_runs=0))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector', type=Path, required=True)
    parser.add_argument('--ocr', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.detector, args.ocr, args.output)
