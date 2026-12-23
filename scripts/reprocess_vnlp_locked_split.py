"""Rebuild from source bytes and hash-bound decisions; preserve frozen split.

No transformed test image/gallery, no processed image/label used as producer
input, no new label signoff. A new immutable candidate is published atomically.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from scripts import vnlp_convert_labels as labels
from scripts.vnlp_build_manifest import image_id, parse_name
from scripts.vnlp_snapshot import scan_paths, hash_file, assert_no_reparse_components, canonical_bytes
from scripts.vnlp_split_dataset import assign_groups, validate_partition


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    with path.open('xb') as handle:
        handle.write(canonical_bytes(value) + b'\n')


def write_rows(path, values):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def build(output):
    start = time.monotonic()
    source = labels.SOURCE.resolve(strict=True)
    output = Path(output).resolve()
    assert_no_reparse_components(output)
    require(not output.exists() and output.parent == labels.BASE.resolve(), 'IMMUTABLE_OUTPUT_PATH')
    stage = output.with_name('.' + output.name + '.staging')
    require(not stage.exists(), 'STAGING_EXISTS')
    # Reuse audited chain binding decisions to original hashes/raw labels.
    metadata, group_map, _, _, checks = labels.inputs()
    by_id = {r['image_id']: r for r in metadata}
    old_split = labels.BASE / f'{labels.SNAPSHOT}-split-v1'
    contract = json.loads(Path('artifacts/dataset-process-audit-20261004-v001/current_dataset_contract.json').read_text(encoding='utf-8'))
    references = [contract['detector'][k] for k in ('master', 'effective_evaluation_protocol', 'effective_train_validation_slices', 'layout_provenance', 'test_seal')]
    references.append(contract['detector']['inherited_relative_references_resolved_against_s8']['researched_configuration'])
    for ref in references:
        require(labels.sha(Path(ref['path'])) == ref['sha256'], 'CURRENT_CONTRACT_HASH_DRIFT')
    master = rows(old_split / 'master_split.csv')
    edges = rows(labels.S5 / 'leakage_edges.csv')
    assignment = assign_groups(master)
    validate_partition(master, group_map, assignment, edges)
    require(all(r['partition'] == assignment[r['group_id']] for r in master), 'FROZEN_SPLIT_REPLAY')
    require(set(r['image_id'] for r in master) == {r['image_id'] for r in metadata if r['include_status'] == labels.ACCEPT}, 'ACCEPTED_ACCOUNTING')
    snapshot_rows = rows(labels.S1 / 'source_files.csv')
    listing = scan_paths(source)
    require(set(listing) == {r['relative_path'] for r in snapshot_rows}, 'SOURCE_LISTING_DRIFT')
    expected_size = sum(int(r['size_bytes']) for r in snapshot_rows)
    require(shutil.disk_usage(output.parent).free > expected_size + 2 * 1024**3, 'DISK_PREFLIGHT')
    stage.mkdir()
    try:
        by_path = {r['relative_path']: r for r in metadata}
        print(json.dumps(dict(phase='source_hash_and_decode', files=len(listing))), flush=True)
        def inspect(record):
            path = listing[record['relative_path']]
            size, mtime, checksum, _ = hash_file(path)
            require((size, checksum) == (int(record['size_bytes']), record['sha256']), 'SOURCE_SNAPSHOT_DRIFT')
            if record['role'] == 'image':
                row = by_path[record['relative_path']]
                require(image_id(row['relative_path'], checksum) == row['image_id'], 'SOURCE_ID_DRIFT')
                parsed = parse_name(row['relative_path'])
                require(parsed[3] == row['raw_plate'] and ','.join(map(str, parsed[4:])) == row['raw_bbox_xyxy'], 'RAW_LABEL_BINDING')
                with Image.open(path) as im:
                    im.load()
                    require(im.size == (int(row['width']), int(row['height'])) and im.format == 'JPEG', 'SOURCE_DECODE_FRAME')
                if row['include_status'] == labels.ACCEPT:
                    labels.valid_box(labels.parse_box(row['approved_bbox_xyxy']), row['width'], row['height'])
            return dict(relative_path=record['relative_path'], sha256=checksum, size_bytes=size, mtime_ns=mtime, role=record['role'])
        with ThreadPoolExecutor(max_workers=4) as pool:
            inventory = []
            for n, item in enumerate(pool.map(inspect, snapshot_rows), 1):
                inventory.append(item)
                if n % 5000 == 0:
                    print(json.dumps(dict(phase='source_verified', files=n)), flush=True)
        print(json.dumps(dict(phase='fresh_export_from_source', images=len(master))), flush=True)
        for part in ('train', 'validation', 'test'):
            prefix = 'holdout' if part == 'test' else 'benchmark_dataset'
            for kind in ('images', 'labels'):
                (stage / prefix / kind / part).mkdir(parents=True, exist_ok=True)
        def export(prior):
            row = by_id[prior['image_id']]
            payload = (source / row['relative_path']).read_bytes()
            require(hashlib.sha256(payload).hexdigest() == row['source_sha256'], 'SOURCE_COPY_DRIFT')
            text = labels.make_label(labels.parse_box(row['approved_bbox_xyxy']), row['width'], row['height'], 10)
            labels.inspect_label(text, labels.parse_box(row['approved_bbox_xyxy']), int(row['width']), int(row['height']))
            label_payload = text.encode('utf-8')
            require(hashlib.sha256(label_payload).hexdigest() == prior['label_sha256'], 'FRESH_LABEL_DIFFERS_FROZEN')
            image_path, label_path = stage / prior['image'], stage / prior['label']
            with image_path.open('xb') as f:
                f.write(payload)
            with label_path.open('xb') as f:
                f.write(label_payload)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n, _ in enumerate(pool.map(export, master), 1):
                if n % 5000 == 0:
                    print(json.dumps(dict(phase='exported', images=n)), flush=True)
        write_rows(stage / 'master_split.csv', master)
        write_rows(stage / 'normalized_metadata.csv', metadata)
        write_rows(stage / 'image_group_map.csv', list(group_map.values()))
        write_rows(stage / 'leakage_edges.csv', edges)
        write_rows(stage / 'review_queue.csv', [r for r in metadata if r['include_status'] != labels.ACCEPT])
        write_json(stage / 'source_snapshot.json', dict(records=inventory, source_root=str(source), original_snapshot_id=labels.SNAPSHOT))
        # Latest semantic metadata/protocol, rather than stale ZIP copies.
        amendment = labels.BASE / f'{labels.SNAPSHOT}-evaluation-metadata-v1'
        for name in ('evaluation_slices.csv', 'layout_provenance.csv', 'evaluation_protocol.json'):
            shutil.copyfile(amendment / name, stage / name)
        s8 = labels.BASE / f'{labels.SNAPSHOT}-s8-v7/benchmark/recommended_config.json'
        shutil.copyfile(s8, stage / 'recommended_config.json')
        shutil.copyfile(old_split / 'holdout/seal.json', stage / 'holdout/parent_seal.json')
        write_json(stage / 'holdout/seal.json', dict(status='frozen_membership_and_payload_preserved',
                   parent_seal_sha256=labels.sha(old_split / 'holdout/seal.json'),
                   records=[dict(image_id=r['image_id'], group_id=r['group_id'], image_sha256=r['image_sha256'], label_sha256=r['label_sha256']) for r in master if r['partition'] == 'test']))
        (stage / 'benchmark_dataset/data.yaml').write_text('train: images/train\nval: images/validation\nnames:\n  0: plate\n', encoding='utf-8')
        write_json(stage / 'policy.json', dict(seed=20260923, partition_policy='unchanged frozen S5 full graph and original split',
                   historical_decisions_reapplied=True, new_label_corrections=0, new_human_signoff=False,
                   image_transforms_on_disk=False, runtime_adapter='scripts/plate_input_pipeline.py',
                   test_pixels='decode only for structural integrity; no visual QA/augmentation/model evaluation',
                   original_source_writes=0, status='candidate_pending_semantic_QA_and_model_experiments'))
        write_json(stage / 'provenance.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(), source_root=str(source),
                   published_output=str(output), original_snapshot_id=labels.SNAPSHOT,
                   decision_packages=checks,
                   frozen_master_sha256=labels.sha(old_split / 'master_split.csv'),
                   builder_sha256=labels.sha(Path(__file__)), input_adapter_sha256=labels.sha(Path(__file__).with_name('plate_input_pipeline.py'))))
        print(json.dumps(dict(phase='independent_validation')), flush=True)
        from scripts.validate_reprocessed_vnlp import validate
        validation = validate(stage)
        write_json(stage / 'validation.json', validation)
        print(json.dumps(dict(phase='final_source_hash_pass')), flush=True)
        require(set(scan_paths(source)) == set(listing), 'SOURCE_FINAL_LISTING_DRIFT')
        with ThreadPoolExecutor(max_workers=4) as pool:
            for ok in pool.map(lambda r: hash_file(listing[r['relative_path']])[2] == r['sha256'], inventory):
                require(ok, 'SOURCE_FINAL_HASH_DRIFT')
        report = dict(source_images=len(metadata), exported_images=len(master), source_files=len(inventory),
                      partitions=dict(Counter(r['partition'] for r in master)),
                      exclusions=dict(Counter(r['include_status'] for r in metadata if r['include_status'] != labels.ACCEPT)),
                      corrected_bbox_decisions=sum(r['raw_bbox_xyxy'] != r['approved_bbox_xyxy'] for r in metadata),
                      source_hash_passes=2, full_source_decode=len(metadata), frozen_membership_preserved=True,
                      validation=validation, training_runs=0, elapsed_seconds=round(time.monotonic() - start, 2))
        write_json(stage / 'report.json', report)
        (stage / 'README.md').write_text('# VNLP processing 20261005-v001\n\nFresh export from original images; historical decisions and full graph split preserved. Use benchmark_dataset/data.yaml. No offline resize or augmentation of holdout; input transforms are in scripts/plate_input_pipeline.py. evaluation_slices.csv is the effective amendment. Structural PASS is not full semantic or human signoff. No model trained.\n', encoding='utf-8')
        write_json(stage / 'checksums.json', {p.relative_to(stage).as_posix(): labels.sha(p) for p in stage.rglob('*') if p.is_file()})
        require(not output.exists(), 'OUTPUT_APPEARED')
        stage.rename(output)
        print(json.dumps(dict(output=str(output), **report)), flush=True)
        return report
    except Exception as exc:
        write_json(stage / 'failure.json', dict(error=str(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
