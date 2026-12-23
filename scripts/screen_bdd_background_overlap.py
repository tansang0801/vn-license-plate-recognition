"""Screen new pending BDD images using hash-bound existing metadata caches.

No old test image/label reads. pHash hits are review flags, not proven duplicates.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scripts.mine_bdd100k_backgrounds import sha, write_json
from scripts.screen_archive9_vnlp import phash


PROJECT = Path(__file__).resolve().parents[1]
ART = PROJECT / 'artifacts/bdd100k-mining-20261021-v001'
OUT = Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001')
OLD = Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
MERGED = Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002-verified')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    receipt = json.loads((OUT / 'receipt.json').read_text(encoding='utf-8'))
    selected = json.loads((OUT / 'selected.json').read_text(encoding='utf-8'))
    assert all(sha(p) == h for p, h in receipt['protected_before_after_sha256'].items())
    cache = PROJECT / 'artifacts/hardcase-finetune-20261016-v001/old-train-validation-pixels.json'
    assert sha(cache) == '16848ca427d959f8dcf1d35a9c0732eed0866034afb46db5af3b26c0efab6ac9'
    pixel_rows = json.loads(cache.read_text(encoding='utf-8'))
    assert len(pixel_rows) == 33665
    assert sha(OLD / 'master_split.csv') == '074344c79d78759bf85d029550229fccc2a5ff7e736cd176d4ceff0afea4c599'
    assert sha(MERGED / 'master_split.csv') == 'aac129331ac9ff3601f69482382d4802a4fdd52b2d08da96f734bbe4b4a344ed'
    contract = json.loads((OLD / 'execution-contract.json').read_text(encoding='utf-8'))
    quality_path = Path(contract['cached_quality_metrics'])
    assert sha(quality_path) == contract['cached_quality_sha256']
    vnlp = Path(contract['vnlp_root'])
    checks = json.loads((vnlp / 'checksums.json').read_text(encoding='utf-8'))
    assert sha(vnlp / 'normalized_metadata.csv') == checks['normalized_metadata.csv']
    metadata = {r['image_id']: r for r in rows(vnlp / 'normalized_metadata.csv')}
    quality = {r['relative_path']: r for r in rows(quality_path)}
    features_path = PROJECT / 'artifacts/vnlp-archive9-merge-20261007-v001/archive9-phash-index.json'
    assert sha(features_path) == contract['archive9_screen_index_sha256']
    features = {r['image_id']: r for r in json.loads(features_path.read_text(encoding='utf-8'))}
    index = []
    for r in rows(OLD / 'master_split.csv'):
        if r['dataset'] == 'vnlp':
            m = metadata[r['origin_image_id']]
            q = quality[m['relative_path']]
            assert q['sha256'] == m['source_sha256'] == r['image_sha256']
            value = int(q['phash_hex'], 16)
        else:
            f = features[r['origin_image_id']]
            assert f['image_sha256'] == r['image_sha256']
            value = int(f['phash_hex'], 16)
        index.append({**r, 'phash': value})
    fixtures = [r for r in index if r['partition'] == 'train'][:3]
    for r in fixtures:
        data = (OLD / r['image']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == r['image_sha256']
        gray = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2GRAY)
        assert phash(gray) == r['phash']
    addons = [r for r in rows(MERGED / 'master_split.csv') if r['dataset'] not in {'vnlp', 'archive9'}]
    # Bind the actual 209 supplied additions, no reads of old test pixels.
    assert len(addons) == 209
    for r in addons:
        assert r['partition'] == 'train'
        path = MERGED / r['image']
        assert sha(path) == r['image_sha256']
        with Image.open(path) as im:
            rgb = im.convert('RGB')
            pixel = hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest()
        pixel_rows.append({**r, 'pixel_sha256': pixel})
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        index.append({**r, 'phash': phash(gray)})
    lookup = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)
    hashes = np.asarray([r['phash'] for r in index], dtype=np.uint64)
    partitions = {p: np.flatnonzero([r['partition'] == p for r in index]) for p in ('train', 'validation', 'test')}
    by_pixel, by_bytes = defaultdict(list), defaultdict(list)
    for r in pixel_rows:
        by_pixel[r['pixel_sha256']].append({'old_id': r['image_id'], 'partition': r['partition']})
    for r in index:
        by_bytes[r['image_sha256']].append({'old_id': r['image_id'], 'partition': r['partition']})
    reports = []
    for n, new in enumerate(selected, 1):
        with Image.open(new['source_path']) as im:
            rgb = im.convert('RGB')
            pixel = hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest()
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        distance = np.full(len(index), 65, dtype=np.uint8)
        for k in range(4):
            xor = hashes ^ np.uint64(phash(np.ascontiguousarray(np.rot90(gray, k))))
            d = lookup[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.uint8)
            distance = np.minimum(distance, d)
        nearest = {}
        for part, ids in partitions.items():
            best = int(ids[np.argmin(distance[ids])])
            old = index[best]
            nearest[part] = {'distance': int(distance[best]), 'old_id': old['image_id'], 'old_group': old['group_id']}
        hits = []
        for j in np.flatnonzero(distance <= 12):
            old = index[int(j)]
            if old['partition'] != 'train' or distance[j] <= 6:
                hits.append({'old_id': old['image_id'], 'old_group': old['group_id'], 'partition': old['partition'], 'distance': int(distance[j])})
        reports.append({'image_id': new['review_image_id'], 'name': new['name'],
                        'exact_source_byte_matches': by_bytes.get(new['source_sha256'], []),
                        'exact_RGB_matches_train_validation': by_pixel.get(pixel, []),
                        'nearest': nearest, 'phash_review_candidates': hits})
        if n % 100 == 0:
            print('Overlap screen:', n, flush=True)
    summary = {'selected': len(reports), 'old_train_validation_pixel_records': len(pixel_rows),
               'old_phash_records_including_cached_test_metadata': len(index),
               'exact_source_match_images': sum(bool(r['exact_source_byte_matches']) for r in reports),
               'exact_RGB_match_images': sum(bool(r['exact_RGB_matches_train_validation']) for r in reports),
               'images_with_phash_review_candidates': sum(bool(r['phash_review_candidates']) for r in reports),
               'phash_method': 'inherited cv2 AREA32 DCT8 median excluding DC; new identity/90/180/270',
               'thresholds': {'train_le': 6, 'validation_test_le': 12},
               'thresholds_are_screens_not_confirmed_duplicates': True,
               'old_test_image_label_reads': 0, 'old_train_fixture_reads': len(fixtures),
               'old_supplement_train_reads': len(addons), 'cached_pixel_index_sha256': sha(cache),
               'cached_quality_sha256': sha(quality_path), 'cached_archive9_index_sha256': sha(features_path),
               'same_scene_independence_proved': False, 'decisions_or_labels_written': False,
               'training_ready': False, 'reason': 'All candidates still need plate/background and scene review; pHash is a screening heuristic.'}
    for target in (ART, OUT):
        write_json(target / 'overlap-screen.json', reports)
        write_json(target / 'overlap-summary.json', summary)
    assert all(sha(p) == h for p, h in receipt['protected_before_after_sha256'].items())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
