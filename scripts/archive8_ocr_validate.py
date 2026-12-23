"""Independent checks for a prepared archive OCR dataset, without producer imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from PIL import Image

from scripts.vnlp_snapshot import assert_no_reparse_components, relative_path


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def normalized(raw):
    return re.sub(r'[\s.\-]', '', unicodedata.normalize('NFC', raw))


def validate(root: Path):
    assert_no_reparse_components(root)
    root = root.resolve(strict=True)
    policy, snapshot, splits = (read_json(root / name) for name in ('policy.json', 'source_snapshot.json', 'split.json'))
    source_rows = read_csv(root / 'source_records.csv')
    manifest = read_csv(root / 'manifest.csv')
    rows = {r['image_id']: r for r in source_rows}
    check(len(rows) == len(source_rows), 'DUPLICATE_SOURCE_ID')
    amendment_path = root / 'review_exclusions.json'
    amendment = read_json(amendment_path) if amendment_path.exists() else None
    excluded = set()
    if amendment:
        check(amendment['schema'] == 'ocr-review-exclusions/1', 'REVIEW_AMENDMENT_SCHEMA')
        excluded = set(amendment['excluded_image_ids'])
        accepted = set(amendment['accepted_image_ids'])
        scope = set(amendment['reviewed_image_ids'])
        check(excluded and not excluded & accepted and excluded | accepted == scope,
              'REVIEW_AMENDMENT_SCOPE')
        base_path = Path(amendment['backup_root']) / 'dataset_metadata/source_records.csv'
        check(sha(base_path.read_bytes()) == amendment['base_source_records_sha256'], 'REVIEW_BASE_DIGEST')
        base_rows = {r['image_id']: r for r in read_csv(base_path)}
        check(set(base_rows) == set(rows) and scope <= set(rows), 'REVIEW_SOURCE_ACCOUNTING')
        for iid, row in rows.items():
            before = base_rows[iid]
            if iid in excluded:
                check(before['status'] == 'exported' and before['source_kind'] == 'cropped'
                      and before['split'] in {'train', 'validation'}, 'REVIEW_EXCLUSION_SOURCE')
                expected = dict(before, status='review_excluded',
                    reason_codes=json.dumps(json.loads(before['reason_codes']) + ['user_review_not_accepted'], ensure_ascii=False))
                check(row == expected, 'REVIEW_EXCLUSION_BINDING')
            else:
                check(row == before, 'UNRELATED_REVIEW_MUTATION')
    inventory = {r['relative_path']: r for r in snapshot['records']}
    check(len(inventory) == len(snapshot['records']), 'DUPLICATE_SNAPSHOT_PATH')
    check(snapshot['snapshot_id'] == sha(canonical(['archive8-ocr-snapshot/1', snapshot['records']])), 'SNAPSHOT_DIGEST')
    source = Path(snapshot['source_root'])
    check(source.is_absolute(), 'SOURCE_ROOT_ABSOLUTE')
    assert_no_reparse_components(source)
    originals, source_csv_bytes = {}, 0
    for kind, name in [('cropped', 'labels/crop_labels.csv'), ('generated', 'labels/gen_labels.csv')]:
        rel = relative_path(name)
        path = source / rel
        assert_no_reparse_components(path)
        payload = path.read_bytes()
        source_csv_bytes += len(payload)
        check(sha(payload) == inventory[rel]['sha256'], 'SOURCE_CSV_HASH')
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))
        check(reader.fieldnames == ['Name', 'Label', 'Type'], 'SOURCE_CSV_SCHEMA')
        for entry in reader:
            filename = relative_path(entry['Name'])
            check('/' not in filename, 'SOURCE_CSV_NAME')
            image_rel = kind + '/' + filename
            check(image_rel not in originals, 'DUPLICATE_CSV_PATH')
            originals[image_rel] = dict(entry, csv_line=reader.line_num, source_csv=name)
    check({r['source_relative_path'] for r in source_rows} == set(originals), 'SOURCE_ROW_ACCOUNTING')
    check(set(originals) == set(inventory) - {'labels/crop_labels.csv', 'labels/gen_labels.csv'}, 'SNAPSHOT_PAIRING')
    for row in source_rows:
        rel = relative_path(row['source_relative_path'])
        original = originals[rel]
        expected_id = sha(canonical(['archive8-ocr-image/1', snapshot['snapshot_id'], rel, inventory[rel]['sha256']]))
        check(row['image_id'] == expected_id and row['image_sha256'] == inventory[rel]['sha256'], 'SOURCE_IMAGE_BINDING')
        check(row['raw_label'] == original['Label'] and row['source_type'] == original['Type'], 'RAW_LABEL_BINDING')
        check(int(row['csv_line']) == original['csv_line'] and row['source_csv'] == original['source_csv'], 'CSV_LINE_BINDING')
        check(row['csv_sha256'] == inventory[row['source_csv']]['sha256'], 'CSV_DIGEST_BINDING')
        check(row['source_kind'] == rel.split('/')[0], 'SOURCE_KIND_BINDING')
        check(row['text'] == normalized(original['Label']) or row['status'] == 'quarantine', 'NORMALIZED_LABEL')
        check(row['label_status'] == 'source_unreviewed', 'LABEL_REVIEW_STATUS')
        check(row['status'] in {'exported','quarantine','duplicate_excluded','synthetic_eval_excluded','generated_disabled'}
              or row['status'] == 'review_excluded' and row['image_id'] in excluded, 'SOURCE_STATUS_INVALID')
    edges = read_csv(root / 'leakage_edges.csv')
    adjacency = defaultdict(set)
    for edge in edges:
        a, b = edge['image_id_a'], edge['image_id_b']
        check(a in rows and b in rows and a != b, 'GRAPH_ENDPOINT')
        check(edge['edge_type'] in {'same_bytes','same_decoded_pixels','same_transcript_conservative','filename_lineage_candidate','near_cropped_conservative'}, 'GRAPH_EDGE_TYPE')
        adjacency[a].add(b)
        adjacency[b].add(a)
    pending = set(rows)
    components = []
    while pending:
        start = min(pending)
        visited = {start}
        queue = deque([start])
        while queue:
            for other in adjacency[queue.popleft()]:
                if other not in visited:
                    visited.add(other)
                    queue.append(other)
        gid = sha(canonical(['archive8-ocr-group/1', sorted(visited)]))
        check(all(rows[i]['group_id'] == gid for i in visited), 'GROUP_MEMBERSHIP_DIGEST')
        active_splits = {rows[i]['split'] for i in visited if rows[i]['split']}
        check(len(active_splits) <= 1, 'GROUP_SPLIT_LEAKAGE')
        if any(rows[i]['status'] == 'quarantine' for i in visited):
            check(all(rows[i]['status'] == 'quarantine' and not rows[i]['split'] for i in visited), 'QUARANTINE_GROUP_NOT_CLOSED')
        components.append(visited)
        pending -= visited
    for key in ('image_sha256', 'pixel_sha256', 'text'):
        buckets = defaultdict(list)
        for row in source_rows:
            if row[key]:
                buckets[row[key]].append(row)
        for bucket in buckets.values():
            check(len({r['group_id'] for r in bucket}) == 1, 'MANDATORY_BUCKET_SPLIT: ' + key)
            if key != 'text' and len({normalized(r['raw_label']) for r in bucket}) > 1:
                check(all(r['status'] == 'quarantine' for r in bucket), 'EXACT_TRANSCRIPT_CONFLICT_NOT_QUARANTINED')
    by_path = {r['source_relative_path']: r for r in source_rows}
    for row in source_rows:
        if row['source_kind'] != 'generated':
            continue
        stem = Path(row['source_relative_path']).stem
        counterpart = 'cropped/' + stem.removesuffix('_lp') + '.jpg' if stem.endswith('_lp') else ''
        if counterpart in by_path:
            other = by_path[counterpart]
            check(row['lineage_candidate'] == other['image_id'] and row['group_id'] == other['group_id'], 'LINEAGE_GROUP_LEAKAGE')
    group_map = read_csv(root / 'group_map.csv')
    check(len(group_map) == len(rows) and {r['image_id'] for r in group_map} == set(rows), 'GROUP_MAP_ACCOUNTING')
    check(all(all(entry[k] == rows[entry['image_id']][k] for k in ('group_id','status','split')) for entry in group_map), 'GROUP_MAP_BINDING')
    quarantine = read_csv(root / 'review_queue.csv')
    check({r['image_id'] for r in quarantine} == {r['image_id'] for r in source_rows if r['status']=='quarantine'}, 'REVIEW_QUEUE_ACCOUNTING')
    for flag in policy['review_flags']:
        row = by_path[flag['source_relative_path']]
        check(row['image_sha256'] == flag['image_sha256'] and row['raw_label'] == flag['raw_label'], 'FLAG_EVIDENCE_BINDING')
        check(row['status'] == 'quarantine' and flag['reason'] in json.loads(row['reason_codes']), 'KNOWN_FLAG_NOT_QUARANTINED')
    check(len({r['image_id'] for r in manifest}) == len(manifest), 'MANIFEST_DUPLICATE_ID')
    check({r['image_id'] for r in manifest} == {r['image_id'] for r in source_rows if r['status']=='exported'}, 'EXPORT_ACCOUNTING')
    image_paths, split_counts, byte_splits, pixel_splits, transcript_splits = set(), Counter(), {}, {}, {}
    pixel_by_kind = set()
    for row in manifest:
        check(row == rows[row['image_id']], 'MANIFEST_SOURCE_RECORD_BINDING')
        partition = row['split']
        check(partition in {'train','validation','test'}, 'PARTITION_INVALID')
        check(row['source_kind'] != 'generated' or partition == 'train', 'GENERATED_IN_EVALUATION')
        check(policy['include_generated'] or row['source_kind'] == 'cropped', 'GENERATED_DISABLED')
        check(row['text'] and re.fullmatch('[0-9A-ZĐ]+', row['text']), 'EXPORT_TEXT_INVALID')
        rel = relative_path(row['export_relative_path'])
        expected_ext = {'JPEG':'.jpg','PNG':'.png'}[row['image_format']]
        check(rel == f"images/{partition}/{row['image_id']}{expected_ext}", 'EXPORT_FILENAME_FORMAT')
        path = root / rel
        assert_no_reparse_components(path)
        check(path.stat().st_nlink == 1, 'EXPORT_HARDLINK')
        payload = path.read_bytes()
        check(sha(payload) == row['image_sha256'], 'EXPORT_BYTE_HASH')
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            check(image.format == row['image_format'] and image.size == (int(row['width']),int(row['height'])), 'IMAGE_DECODE_METADATA')
            pixel_hash = sha(canonical([image.width,image.height,'RGB']) + image.convert('RGB').tobytes())
            check(pixel_hash == row['pixel_sha256'], 'PIXEL_HASH')
        for key, table in ((row['image_sha256'],byte_splits), (pixel_hash,pixel_splits), (row['text'],transcript_splits)):
            check(table.setdefault(key,partition) == partition, 'CONTENT_OR_TRANSCRIPT_LEAKAGE')
        check((row['source_kind'],pixel_hash) not in pixel_by_kind, 'PIXEL_DUPLICATE_EXPORTED')
        pixel_by_kind.add((row['source_kind'],pixel_hash))
        image_paths.add(rel)
        if row['source_kind']=='cropped':
            split_counts[partition] += 1
    actual_paths = {p.relative_to(root).as_posix() for p in (root/'images').rglob('*') if p.is_file()}
    check(image_paths == actual_paths, 'OUTPUT_IMAGE_EXTRA_OR_MISSING')
    for partition in ('train','validation','test'):
        expected = {r['export_relative_path']:r['text'] for r in manifest if r['split']==partition}
        parsed = {}
        for line in (root/'labels'/f'{partition}.tsv').read_text(encoding='utf-8').splitlines():
            fields = line.split('\t')
            check(len(fields)==2 and fields[0] not in parsed, 'TSV_ROW_OR_DUPLICATE')
            parsed[fields[0]]=fields[1]
        check(parsed==expected, 'TSV_MANIFEST_BINDING')
    check({p.name for p in (root/'labels').iterdir()} == {'train.tsv','validation.tsv','test.tsv'}, 'EXTRA_LABEL_FILES')
    charset = read_json(root/'charset.json')
    alphabet = sorted(set(''.join(r['text'] for r in manifest)))
    check(charset['characters']==alphabet and charset['character_to_index']=={c:i for i,c in enumerate(alphabet)}, 'CHARSET_BINDING')
    population = sum(split_counts.values())
    for partition, ratio in [('train',Fraction(8,10)),('validation',Fraction(1,10)),('test',Fraction(1,10))]:
        check(split_counts[partition]>0 and abs(Fraction(split_counts[partition],population)-ratio)<=Fraction(2,100), 'REAL_SPLIT_RATIO')
    check(population==splits['real_deduplicated_population'] and dict(split_counts)==splits['real_split_counts'], 'SPLIT_COUNTS_BINDING')
    # Review exclusions preserve the original split: replay the population before
    # exclusion, rather than reallocating unaffected validation/test images.
    replay_rows = manifest + [base_rows[i] for i in excluded] if amendment else manifest
    replay_population = population + len(excluded)
    real_groups = Counter(r['group_id'] for r in replay_rows if r['source_kind']=='cropped')
    expected_assignment, counts = {}, [0,0,0]
    targets = [Fraction(replay_population*n,10) for n in (8,1,1)]
    for group in sorted(real_groups, key=lambda g:(-real_groups[g],sha(f"{splits['seed']}\0{g}".encode()),g)):
        index = max(range(3),key=lambda i:(targets[i]-counts[i],-i))
        counts[index] += real_groups[group]
        expected_assignment[group] = ('train','validation','test')[index]
    check(expected_assignment==splits['group_assignments'], 'DETERMINISTIC_SPLIT_REPLAY')
    check(all(row['split']==expected_assignment.get(row['group_id'],'train') for row in source_rows if row['split']), 'GROUP_ASSIGNMENT_BINDING')
    if (root/'checksums.json').exists():
        checksums = read_json(root/'checksums.json')
        check(set(checksums)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'checksums.json'}, 'ARTIFACT_SET_CHANGED')
        for rel, expected_sha in checksums.items():
            check(sha((root/relative_path(rel)).read_bytes())==expected_sha, 'ARTIFACT_CHECKSUM')
    return dict(status='PASS', exported_images=len(manifest), all_source_images=len(rows), groups_replayed=len(components),
                review_excluded_images=len(excluded),
                real_split_counts=dict(split_counts), generated_evaluation_images=0,
                cross_split_groups=0, cross_split_bytes=0, cross_split_decoded_pixels=0, cross_split_transcripts=0,
                source_csv_reads=2, source_csv_bytes=source_csv_bytes,
                label_quality='source_unreviewed; known issues quarantined; complete human transcript audit not performed',
                near_scene_leakage='Known similarity edges grouped; exhaustive scene/session identity unavailable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.dataset), ensure_ascii=False))


if __name__ == '__main__':
    main()
