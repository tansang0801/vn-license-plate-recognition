"""Build reproducible, separate review previews for unresolved real OCR crops."""
import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.plate_input_pipeline import read_verified
from scripts.vnlp_s3_review_app import csv_rows, file_hash

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/dataset-review-app-20261005-v001'
OUTPUT = ROOT / 'artifacts/ocr-enhancement-review-20261006-v001'
RECIPE = dict(scale=4, resize='INTER_CUBIC', color_space='LAB',
              clahe_clip_limit=1.5, clahe_tile_grid=[2, 2],
              unsharp_sigma=0.8, unsharp_amount=0.35)


def variants(rgb):
    """Fixed image-only recipe. No transcript input or generative restoration."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Need RGB uint8 crop')
    resized = cv2.resize(rgb, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(2, 2)).apply(lab[:, :, 0])
    contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    # Sharpen luminance only; limit the change to avoid clipping halos/colors.
    luminance = lab[:, :, 0].astype(np.float32)
    delta = luminance - cv2.GaussianBlur(luminance, (0, 0), 0.8)
    lab[:, :, 0] = np.clip(luminance + 0.35 * delta, 0, 255).round().astype(np.uint8)
    sharp = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return dict(resize=resized, contrast=contrast, sharp=sharp)


def generate(work=WORK, output=OUTPUT):
    work, output = Path(work), Path(output)
    if output.exists():
        raise ValueError('Output already exists; use a new version directory')
    bindings = json.loads((work / 'resolved_bindings.json').read_text(encoding='utf-8'))
    source_root = Path(bindings['OCR']['current_root'])
    contract = json.loads((ROOT / 'artifacts/dataset-processing-20261005-v001/execution-contract.json').read_text(encoding='utf-8'))
    for name, ref in contract['datasets']['ocr']['files'].items():
        if file_hash(source_root / name) != ref['sha256']:
            raise ValueError('Source metadata changed')
    manifest = {r['image_id']: r for r in csv_rows(source_root / 'manifest.csv')}
    decisions_path = work / 'review_decisions.csv'
    decisions_sha = file_hash(decisions_path)
    progress_sha = file_hash(work / 'review_progress.json')
    queue_path = ROOT / 'artifacts/dataset-processing-20261005-v001/semantic-review-queue.csv'
    queue = {r['image_id']: r for r in csv_rows(queue_path)}
    selected = [r for r in csv_rows(decisions_path) if r['dataset'] == 'OCR'
                and r['review_status'] == 'uncertain'
                and 'source_whole_string_unresolved' in r['reason']]
    if len(selected) != 39 or len({r['image_id'] for r in selected}) != 39:
        raise ValueError('Expected exactly 39 reviewed unresolved real OCR crops')
    # Verify every input before writing the output package.
    inputs = []
    for decision in selected:
        row, q = manifest[decision['image_id']], queue[decision['image_id']]
        if (row['status'] != 'exported' or row['source_kind'] != 'cropped'
                or row['split'] not in {'train', 'validation'} or row['split'] != decision['partition']
                or row['text'] != decision['current_label'] or row['text'] != q['current_label']
                or row['group_id'] != q['group_id']
                or row['image_sha256'] != decision['source_sha256']
                or row['image_sha256'] != q['source_sha256']):
            raise ValueError('Image/label/split binding mismatch; no test or synthetic inputs')
        raw = read_verified(source_root, row['export_relative_path'], row['image_sha256'])
        with Image.open(io.BytesIO(raw)) as im:
            if im.size != (int(row['width']), int(row['height'])):
                raise ValueError('Source dimensions changed')
            rgb = np.asarray(im.convert('RGB'))
            original_ext = '.png' if im.format == 'PNG' else '.jpg'
        inputs.append((row, decision, raw, rgb, original_ext))
    output.mkdir(parents=True)
    (output / 'originals').mkdir()
    (output / 'images').mkdir()
    rows = []
    for row, decision, raw, rgb, original_ext in inputs:
        iid = row['image_id']
        original = f'originals/{iid}{original_ext}'
        (output / original).write_bytes(raw)
        record = dict(image_id=iid, source_relative_path=decision['source_relative_path'],
                      source_export_relative_path=row['export_relative_path'], source_sha256=row['image_sha256'],
                      source_width=row['width'], source_height=row['height'], group_id=row['group_id'],
                      partition=row['split'], current_label=row['text'], original=original,
                      output_width=rgb.shape[1] * 4, output_height=rgb.shape[0] * 4,
                      status='preview_only_unresolved', human_verified=False)
        for name, array in variants(rgb).items():
            rel = f'images/{iid}_{name}.png'
            Image.fromarray(array).save(output / rel, format='PNG')
            record[name] = rel
            record[name + '_sha256'] = file_hash(output / rel)
        rows.append(record)
    with (output / 'manifest.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    validation = dict(schema='ocr-enhancement-review/1', date='2026-10-06',
                      input_count=len(rows), output_variants=3 * len(rows),
                      splits={p: sum(r['partition'] == p for r in rows) for p in ('train', 'validation')},
                      source_root=str(source_root), source_queue_sha256=file_hash(queue_path),
                      source_decisions_sha256=decisions_sha,
                      manifest_sha256=file_hash(output / 'manifest.csv'), recipe=RECIPE,
                      python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                      script_sha256=file_hash(Path(__file__)), labels_changed=0,
                      source_files_unchanged=all(read_verified(source_root, r['export_relative_path'], r['image_sha256']) == raw
                                                 for r, _, raw, _, _ in inputs),
                      dataset_metadata_unchanged=all(file_hash(source_root / n) == ref['sha256']
                                                     for n, ref in contract['datasets']['ocr']['files'].items()),
                      review_progress_changed=file_hash(work / 'review_progress.json') != progress_sha,
                      canonical_dataset_promoted=False,
                      text_readability_improved='not established; visual review required')
    if file_hash(decisions_path) != decisions_sha:
        raise ValueError('Review decisions changed during generation')
    (output / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding='utf-8')
    return validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(generate(args.work, args.output), ensure_ascii=False, indent=2))
