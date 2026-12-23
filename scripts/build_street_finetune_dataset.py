"""Build the immutable merged dataset: old background-finetune train/validation + street tiles.

- Old dataset (vnlp-bdd-background/20261023-v001) is only read/hardlinked; never modified.
- Street tiles (street-train-tiles-20261107-v001) are train only; street-eval is never touched
  (only its source-file hashes are compared to prove disjointness).
- Test payload is NOT packaged (the old dataset has none either; test rows stay as manifest-only lines).
- Street oversampling (x3) is NOT materialised in the ZIP: it is done by listing street rows 3 times in
  train.txt / the loader at run time (contract field street_repeat). The ZIP holds each tile once.
"""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, os, shutil, sys, zipfile
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
ART = PROJECT / 'artifacts/street-finetune-20261107-v001'
OLD = Path('D:/TLCN/derived/vnlp-bdd-background/20261023-v001')
TILES = Path('D:/TLCN/derived/street-train-tiles-20261107-v001')
TRAIN_SRC = Path('D:/TLCN/street-train-google-20261106-v001')
EVAL = Path('D:/TLCN/street-eval-20261106-v001')
DEST = Path('D:/TLCN/derived/vnlp-bdd-street/20261107-v001')
M0 = Path('D:/app/models/detection/best.pt')
BINDING = PROJECT / 'notebooks/street_finetune/street_dataset_binding.py'
REPEAT = 3
EMPTY = hashlib.sha256(b'').hexdigest()
OLD_MASTER_SHA = 'bfb767b457222b90dddfbc1c0a13a15ff5382b37c8060fba96e588c972bb60f6'
OLD_CONTRACT_SHA = 'c7a983ff804699313172c6c7da83822585bf8385597be087482fc836b0070ef8'
OLD_CHECKSUMS_SHA = 'd2b111a38078cbfd3817820bf8806d3bdded055fdac52e362c066f9a3245b740'
M0_SHA = '7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def link(a, b):
    b.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def tree_hashes(root):
    return {sha(p) for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')}


def main():
    assert not DEST.exists(), 'DEST đã tồn tại: không ghi đè.'
    assert sha(M0) == M0_SHA, 'M0 đổi: kiểm D:/app/models/detection/best.pt'
    assert sha(OLD / 'master_split.csv') == OLD_MASTER_SHA and sha(OLD / 'dataset-contract.json') == OLD_CONTRACT_SHA
    assert sha(OLD / 'checksums.json') == OLD_CHECKSUMS_SHA
    old_checks = json.loads((OLD / 'checksums.json').read_text(encoding='utf-8'))
    manifest = json.loads((TILES / 'manifest.json').read_text(encoding='utf-8'))
    tiles = manifest['tiles']
    assert len(tiles) == 1453 and {t['split'] for t in tiles} == {'train'} and manifest['stats']['boxes'] == 1095
    with (OLD / 'master_split.csv').open(encoding='utf-8-sig', newline='') as f:
        master = list(csv.DictReader(f))
    fields = list(master[0])
    old_hash_part = {r['image_sha256']: r['partition'] for r in master}
    old_groups = {r['group_id'] for r in master}

    # ---- street rows
    rows = []
    boxes_total = 0
    fixed_labels = []
    fixed_text = {}
    label_override = {}
    for t in tiles:
        tid = t['tile_id']
        img, lab = TILES / 'images' / (tid + '.jpg'), TILES / 'labels' / (tid + '.txt')
        assert img.is_file() and lab.is_file(), tid
        with Image.open(img) as im:
            assert im.size == (640, 640), (tid, im.size)
        raw = lab.read_bytes()
        lines = [l.split() for l in raw.decode('utf-8').splitlines() if l.strip()]
        assert len(lines) == t['boxes'], (tid, len(lines), t['boxes'])
        if t['boxes'] == 0:
            assert raw == b'', tid  # background tile: byte-empty label, same contract as bdd backgrounds
        fixed, out_lines = False, []
        for v in lines:
            assert len(v) == 5 and v[0] == '0'
            x, y, w, h = map(float, v[1:])
            assert w > 0 and h > 0
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            # runtime tolerance: 1e-6 px (label_boxes). Source labels are rounded to 6 decimals, so a few
            # boxes overshoot the frame by ~3e-4 px; fix in the derived copy only (never in TILES).
            if min(x1, y1) * 640 < -1e-6 or (max(x2, y2) - 1) * 640 > 1e-6:
                nx1, ny1 = max(x1, 0.0), max(y1, 0.0)
                nx2, ny2 = min(x2, 1.0), min(y2, 1.0)
                assert max(abs(nx1 - x1), abs(ny1 - y1), abs(nx2 - x2), abs(ny2 - y2)) < 2e-6, (tid, v)
                import math
                nx1, ny1 = math.ceil(nx1 * 1e6) / 1e6, math.ceil(ny1 * 1e6) / 1e6
                nx2, ny2 = math.floor(nx2 * 1e6) / 1e6, math.floor(ny2 * 1e6) / 1e6
                x, y, w, h = (nx1 + nx2) / 2, (ny1 + ny2) / 2, nx2 - nx1, ny2 - ny1
                fixed = True
                out_lines.append(f'0 {x:.7f} {y:.7f} {w:.7f} {h:.7f}')
                x1, y1, x2, y2 = nx1, ny1, nx2, ny2
                assert min(x1, y1) * 640 >= -1e-6 and (max(x2, y2) - 1) * 640 <= 1e-6
            else:
                out_lines.append(' '.join(v))
        if fixed:
            fixed_labels.append(tid)
            label_override[tid] = '\n'.join(out_lines) + '\n'
        boxes_total += len(lines)
        positive = t['boxes'] > 0
        iid = ('street_pos_' if positive else 'street_bg_') + tid
        ih = sha(img)
        assert ih not in old_hash_part, ('trùng ảnh với dataset cũ', tid)
        assert t['group_id'] not in old_groups, t['group_id']
        r = dict.fromkeys(fields, '')
        r.update(image_id=iid, group_id=t['group_id'], partition='train',
                 image=f'benchmark_dataset/images/train/{iid}.jpg', label=f'benchmark_dataset/labels/train/{iid}.txt',
                 image_sha256=ih, label_sha256=(hashlib.sha256(label_override[tid].encode()).hexdigest() if tid in label_override else sha(lab)),
                 dataset='street_tile' if positive else 'street_tile_background',
                 source_image=t['source_image_id'], source_label='human_review' if positive else 'human_review_no_plate_in_tile',
                 origin_image_id=tid, origin_group_id=t['group_id'], origin_root=str(TILES),
                 origin_image='images/' + tid + '.jpg', origin_label='labels/' + tid + '.txt',
                 width='640', height='640', storage_root='local')
        rows.append(r)
    assert boxes_total == 1095
    assert len({r['image_id'] for r in rows}) == 1453 == len({r['image_sha256'] for r in rows})
    pos = sum(r['dataset'] == 'street_tile' for r in rows)
    assert (pos, len(rows) - pos) == (817, 636)

    # ---- street-eval disjointness (file-level; tiles are crops so group/source names are compared too)
    eval_hashes = tree_hashes(EVAL / 'frames')
    train_src_hashes = tree_hashes(TRAIN_SRC / 'images')
    assert eval_hashes and train_src_hashes and not (eval_hashes & train_src_hashes), 'street-eval trùng nguồn train!'
    assert not (eval_hashes & {r['image_sha256'] for r in rows})
    eval_groups = {v['group_id'] for v in json.loads((EVAL / 'frames-manifest.json').read_text(encoding='utf-8'))['videos']}
    assert not (eval_groups & {r['group_id'] for r in rows})

    # ---- link old payload, add street payload
    skip = {'master_split.csv', 'source-provenance.json', 'dataset-contract.json', 'checksums.json', 'data.yaml'}
    n = 0
    for rel in old_checks:
        if rel in skip:
            continue
        link(OLD / rel, DEST / rel)
        n += 1
    shutil.copy2(OLD / 'data.yaml', DEST / 'data.yaml')
    for r, t in zip(rows, tiles):
        link(TILES / r['origin_image'], DEST / r['image'])
        if t['tile_id'] in label_override:
            (DEST / r['label']).parent.mkdir(parents=True, exist_ok=True)
            (DEST / r['label']).write_bytes(label_override[t['tile_id']].encode('utf-8'))
        else:
            link(TILES / r['origin_label'], DEST / r['label'])
    all_rows = master + rows
    with (DEST / 'master_split.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    counts = dict(Counter(r['partition'] for r in all_rows))
    assert counts == {'train': 32038, 'validation': 3723, 'test': 3722, 'background_holdout': 109}, counts
    assert [r for r in all_rows if r['partition'] == 'validation'] == [r for r in master if r['partition'] == 'validation']
    old_prov = json.loads((OLD / 'source-provenance.json').read_text(encoding='utf-8'))
    prov = dict(old_prov, parent_provenance_sha256=sha(OLD / 'source-provenance.json'),
                street_tiles=dict(source=str(TILES), manifest_sha256=sha(TILES / 'manifest.json'),
                                  source_images=str(TRAIN_SRC), label_origin=manifest['label_origin'],
                                  tile=manifest['tile'], overlap=manifest['overlap'], scales_long_side=manifest['scales_long_side'],
                                  min_visible_fraction=manifest['min_visible_fraction'], stats=manifest['stats'],
                                  tile_ids=[t['tile_id'] for t in tiles]),
                street_label_boundary_fix=dict(n_labels=len(fixed_labels), tile_ids=fixed_labels,
                                               reason='6-decimal rounding put box edges up to ~3e-4 px outside the tile; clipped inward in the derived copy only',
                                               original_tiles_modified=False),
                street_eval_excluded=dict(eval_root=str(EVAL), eval_frame_files=len(eval_hashes),
                                          file_hash_overlap_with_train_sources=0, group_overlap=0))
    save(DEST / 'source-provenance.json', prov)
    contract = dict(schema='street-finetune-dataset/1', version='20261107-v001', counts=counts,
                    positive_train=30150, positive_supplement=208, background_train=435, background_holdout=109,
                    street_positive_tiles=817, street_background_tiles=636, street_boxes=1095,
                    street_repeat=REPEAT, street_repeat_method='listed REPEAT times in train list at run time; ZIP stores each tile once',
                    bbox_train_validation=34438 + 1095, parent_dataset='vnlp-bdd-background/20261023-v001',
                    parent_master_sha256=OLD_MASTER_SHA, parent_contract_sha256=OLD_CONTRACT_SHA,
                    initial_sha256=M0_SHA, master_sha256=sha(DEST / 'master_split.csv'),
                    source_provenance_sha256=sha(DEST / 'source-provenance.json'),
                    street_label_origin='human_review', background_annotation_origin='AI_visual_review (bdd) + human_review (street)',
                    street_eval_in_train=False, street_labels_boundary_fixed=len(fixed_labels), validation_unchanged=True, test_payload_reads=0, test_images_or_labels_in_zip=0,
                    optimizer_updates=0, experiment_ready=True, same_scene_independence_proved=False)
    save(DEST / 'dataset-contract.json', contract)
    checks = {}
    for p in sorted(DEST.rglob('*')):
        if p.is_file():
            rel = p.relative_to(DEST).as_posix()
            checks[rel] = old_checks[rel] if rel in old_checks and rel not in skip else sha(p)
    assert not any('/test/' in k or k.startswith('test/') for k in checks)
    save(DEST / 'checksums.json', checks)
    ART.mkdir(parents=True, exist_ok=True)
    archive = ART / 'vnlp_street_20261107_v001_colab.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, p in enumerate(sorted(DEST.rglob('*')), 1):
            if p.is_file():
                z.write(p, p.relative_to(DEST).as_posix())
            if i % 15000 == 0:
                print('Packaged entries', i, flush=True)
    digest = sha(archive)
    archive.with_suffix('.zip.sha256').write_text(digest + '  ' + archive.name + '\n', encoding='ascii')
    BINDING.write_text(
        '"""Frozen snapshot binding; generated by scripts/build_street_finetune_dataset.py."""\n'
        f"ZIP_SHA = '{digest}'\nCHECKSUMS_SHA = '{sha(DEST / 'checksums.json')}'\n"
        f"CONTRACT_SHA = '{sha(DEST / 'dataset-contract.json')}'\nCONTRACT = {contract!r}\n", encoding='utf-8')
    result = dict(dataset_root=str(DEST), zip=str(archive), zip_sha256=digest, zip_bytes=archive.stat().st_size,
                  zip_members=len(checks) + 1, contract=contract, checksums_sha256=sha(DEST / 'checksums.json'),
                  contract_sha256=sha(DEST / 'dataset-contract.json'), master_sha256=contract['master_sha256'],
                  linked_old_files=n, street_files=2 * len(rows), test_images_or_labels_in_zip=0,
                  eval_frame_files_checked=len(eval_hashes))
    save(ART / 'dataset-build.json', result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
