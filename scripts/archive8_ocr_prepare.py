"""Prepare a standalone whole-plate OCR dataset; preserve source bytes and labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from PIL import Image

from scripts.vnlp_snapshot import (
    assert_no_reparse_components, canonical_bytes, digest, hash_file,
    relative_path, scan_paths, stat_identity,
)

PARTITIONS = ('train', 'validation', 'test')
SOURCE_CSVS = {'cropped': 'labels/crop_labels.csv', 'generated': 'labels/gen_labels.csv'}
LOADED_CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class OcrError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise OcrError(message)


def sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    with path.open('xb') as handle:
        handle.write(canonical_bytes(value) + b'\n')


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)


def normalize_text(raw):
    text = ''.join(c for c in unicodedata.normalize('NFC', raw)
                   if not c.isspace() and c not in '.-')
    require(bool(text), 'EMPTY_TRANSCRIPT')
    require(all('0' <= c <= '9' or 'A' <= c <= 'Z' or c == 'Đ' for c in text),
            f'UNSUPPORTED_CHARACTER: {raw!r}')
    return text


def verified_read(path, record, stats):
    assert_no_reparse_components(path)
    before = path.stat()
    require((before.st_size, before.st_mtime_ns) == (record['size_bytes'], record['mtime_ns']),
            f'SOURCE_DRIFT: {path}')
    with path.open('rb') as handle:
        require(stat_identity(os.fstat(handle.fileno())) == stat_identity(before), f'SOURCE_DRIFT: {path}')
        payload = handle.read()
        after_handle = os.fstat(handle.fileno())
    after = path.stat()
    require(stat_identity(before) == stat_identity(after) == stat_identity(after_handle), f'SOURCE_DRIFT: {path}')
    require(sha_bytes(payload) == record['sha256'], f'SOURCE_HASH_DRIFT: {path}')
    stats['verified_reads'] += 1
    stats['verified_bytes'] += len(payload)
    return payload


class UnionFind:
    def __init__(self, ids):
        self.parent = {iid: iid for iid in ids}

    def find(self, iid):
        while self.parent[iid] != iid:
            self.parent[iid] = self.parent[self.parent[iid]]
            iid = self.parent[iid]
        return iid

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def fingerprint(payload):
    with Image.open(io.BytesIO(payload)) as original:
        require(original.format in {'JPEG', 'PNG'}, f'IMAGE_FORMAT: {original.format}')
        require(getattr(original, 'n_frames', 1) == 1, 'MULTIFRAME_IMAGE')
        original.load()
        fmt, width, height = original.format, original.width, original.height
        rgb = original.convert('RGB')
        pixel_sha = sha_bytes(canonical_bytes([width, height, 'RGB']) + rgb.tobytes())
        gray = rgb.convert('L')
        small = list(gray.resize((9, 8), Image.Resampling.LANCZOS).getdata())
        d_hash = 0
        for y in range(8):
            for x in range(8):
                d_hash = (d_hash << 1) | (small[y * 9 + x] > small[y * 9 + x + 1])
        thumb = gray.resize((64, 32), Image.Resampling.LANCZOS).tobytes()
        return fmt, width, height, pixel_sha, d_hash, thumb


def build_graph(rows, features):
    uf = UnionFind(r['image_id'] for r in rows)
    edges, reasons = [], defaultdict(set)
    by_path = {r['source_relative_path']: r for r in rows}

    def connect(a, b, kind):
        if a == b:
            return
        a, b = sorted((a, b))
        uf.union(a, b)
        edges.append(dict(image_id_a=a, image_id_b=b, edge_type=kind))

    for key, kind in [('image_sha256', 'same_bytes'), ('pixel_sha256', 'same_decoded_pixels'),
                      ('text', 'same_transcript_conservative')]:
        buckets = defaultdict(list)
        for row in rows:
            if row[key]:
                buckets[row[key]].append(row)
        for bucket in buckets.values():
            for other in bucket[1:]:
                connect(bucket[0]['image_id'], other['image_id'], kind)
            if key != 'text' and len({r['text'] for r in bucket}) > 1:
                for row in bucket:
                    reasons[row['image_id']].add('EXACT_IMAGE_TRANSCRIPT_CONFLICT')
    for row in rows:
        row['lineage_candidate'] = ''
        if row['source_kind'] == 'generated':
            name = Path(row['source_relative_path']).name
            stem = Path(name).stem
            candidate = f"cropped/{stem.removesuffix('_lp')}.jpg" if stem.endswith('_lp') else ''
            if candidate in by_path:
                row['lineage_candidate'] = by_path[candidate]['image_id']
                connect(row['image_id'], row['lineage_candidate'], 'filename_lineage_candidate')
                if row['text'] != by_path[candidate]['text']:
                    reasons[row['image_id']].add('LINEAGE_TRANSCRIPT_CONFLICT')
                    reasons[row['lineage_candidate']].add('LINEAGE_TRANSCRIPT_CONFLICT')
    # Three disjoint bands find every <=2-bit candidate. Full comparisons filter candidates.
    bands = defaultdict(list)
    near_stats = Counter()
    cropped = sorted((r for r in rows if r['source_kind'] == 'cropped' and r['image_id'] in features),
                     key=lambda r: r['image_id'])
    by_id = {r['image_id']: r for r in cropped}
    for row in cropped:
        dh, thumb = features[row['image_id']]
        keys = [(0, dh & ((1 << 22) - 1)), (1, (dh >> 22) & ((1 << 21) - 1)), (2, dh >> 43)]
        candidates = {iid for key in keys for iid in bands[key]}
        for iid in sorted(candidates):
            previous = by_id[iid]
            previous_dh, previous_thumb = features[iid]
            if (dh ^ previous_dh).bit_count() > 2:
                continue
            ratio = Fraction(int(row['width']), int(row['height']))
            previous_ratio = Fraction(int(previous['width']), int(previous['height']))
            if abs(ratio - previous_ratio) / max(ratio, previous_ratio) > Fraction(15, 100):
                continue
            near_stats['hash_and_aspect_candidates'] += 1
            if sum(abs(a - b) for a, b in zip(thumb, previous_thumb)) <= 8 * len(thumb):
                connect(row['image_id'], iid, 'near_cropped_conservative')
                near_stats['retained_edges'] += 1
        for key in keys:
            bands[key].append(row['image_id'])
    members = defaultdict(list)
    for row in rows:
        members[uf.find(row['image_id'])].append(row['image_id'])
    group_ids = {root: digest(['archive8-ocr-group/1', sorted(ids)]) for root, ids in members.items()}
    for row in rows:
        row['group_id'] = group_ids[uf.find(row['image_id'])]
        reasons[row['image_id']].update(json.loads(row['reason_codes']))
    blocked_groups = {r['group_id'] for r in rows if reasons[r['image_id']]}
    group_reasons = defaultdict(set)
    for row in rows:
        group_reasons[row['group_id']].update(reasons[row['image_id']])
    for row in rows:
        row['reason_codes'] = json.dumps(sorted(group_reasons[row['group_id']]), ensure_ascii=False)
        row['status'] = 'quarantine' if row['group_id'] in blocked_groups else 'eligible'
        row['split'] = ''
    return sorted(edges, key=lambda e: (e['image_id_a'], e['image_id_b'], e['edge_type'])), dict(near_stats)


def assign_groups(rows, seed):
    eligible = [r for r in rows if r['status'] == 'eligible']
    # Select one representative for each pixel-identical real/generated bucket.
    representatives = {}
    for row in sorted(eligible, key=lambda r: r['source_relative_path']):
        key = row['source_kind'], row['pixel_sha256']
        if key in representatives:
            row['status'] = 'duplicate_excluded'
        else:
            representatives[key] = row
    real = [r for r in representatives.values() if r['source_kind'] == 'cropped']
    counts = Counter(r['group_id'] for r in real)
    require(len(counts) >= 3, 'TOO_FEW_REAL_GROUPS')
    targets = [Fraction(len(real) * n, 10) for n in (8, 1, 1)]
    totals, assignment = [0, 0, 0], {}
    for gid in sorted(counts, key=lambda g: (-counts[g], sha_bytes(f'{seed}\0{g}'.encode()), g)):
        index = max(range(3), key=lambda i: (targets[i] - totals[i], -i))
        totals[index] += counts[gid]
        assignment[gid] = PARTITIONS[index]
    for partition, count, expected in zip(PARTITIONS, totals, (Fraction(8, 10), Fraction(1, 10), Fraction(1, 10))):
        require(count > 0 and abs(Fraction(count, len(real)) - expected) <= Fraction(2, 100),
                f'SPLIT_RATIO_INFEASIBLE: {partition}={count}/{len(real)}')
    for row in eligible:
        row['split'] = assignment.get(row['group_id'], 'train')
        if row['source_kind'] == 'generated' and row['split'] != 'train':
            row['status'] = 'synthetic_eval_excluded'
    return {'real_deduplicated_population': len(real), 'real_split_counts': dict(zip(PARTITIONS, totals)),
            'targets': dict(zip(PARTITIONS, (0.8, 0.1, 0.1))), 'seed': seed,
            'tolerance_percentage_points': 2, 'group_assignments': assignment}


def build(source: Path, output: Path, *, include_generated=True, seed=20261003, review_flags=None):
    require(source.is_absolute() and output.is_absolute(), 'ABSOLUTE_ROOTS_REQUIRED')
    assert_no_reparse_components(source)
    assert_no_reparse_components(output)
    source, output = source.resolve(strict=True), output.resolve(strict=False)
    require(not output.is_relative_to(source) and not source.is_relative_to(output), 'OUTPUT_OVERLAP')
    require(not output.exists(), 'OUTPUT_EXISTS')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f'.{output.name}.staging'
    require(not stage.exists(), 'STAGING_EXISTS')
    stage.mkdir()
    stats = Counter()
    code_inputs = {str(Path(__file__).resolve()): LOADED_CODE_SHA,
                   str(Path(__file__).with_name('vnlp_snapshot.py').resolve()): sha_bytes(Path(__file__).with_name('vnlp_snapshot.py').read_bytes()),
                   str(Path(__file__).with_name('archive8_ocr_validate.py').resolve()): sha_bytes(Path(__file__).with_name('archive8_ocr_validate.py').read_bytes())}
    try:
        paths = scan_paths(source)
        inventory = {}
        for rel, path in sorted(paths.items()):
            require(rel in SOURCE_CSVS.values() or rel.split('/')[0] in SOURCE_CSVS and Path(rel).suffix.lower() in {'.jpg', '.jpeg', '.png'},
                    f'UNEXPECTED_SOURCE_FILE: {rel}')
            size, mtime, checksum, count = hash_file(path)
            stats['snapshot_hash_reads'] += 1
            stats['snapshot_hash_bytes'] += count
            inventory[rel] = dict(relative_path=rel, size_bytes=size, mtime_ns=mtime, sha256=checksum)
        require(shutil.disk_usage(output.parent).free >= 4 * sum(r['size_bytes'] for r in inventory.values()) + 10_000_000,
                'DISK_PREFLIGHT')
        snapshot_id = digest(['archive8-ocr-snapshot/1', list(inventory.values())])
        rows, features = [], {}
        flag_map = {r['source_relative_path']: r for r in (review_flags or [])}
        seen_flags = set()
        for kind, csv_rel in SOURCE_CSVS.items():
            require(csv_rel in inventory, f'MISSING_CSV: {csv_rel}')
            csv_payload = verified_read(source / csv_rel, inventory[csv_rel], stats)
            reader = csv.DictReader(io.StringIO(csv_payload.decode('utf-8-sig')))
            require(reader.fieldnames == ['Name', 'Label', 'Type'], f'CSV_SCHEMA: {csv_rel}')
            seen = set()
            for label in reader:
                require(set(label) == {'Name', 'Label', 'Type'} and all(v is not None for v in label.values()), 'CSV_ROW_INVALID')
                name = relative_path(label['Name'])
                require('/' not in name, 'CSV_NAME_MUST_BE_BASENAME')
                rel = f'{kind}/{name}'
                require(name.casefold() not in seen, f'CSV_DUPLICATE: {rel}')
                seen.add(name.casefold())
                require(rel in inventory, f'CSV_IMAGE_MISSING: {rel}')
                flags = set()
                text = ''
                try:
                    text = normalize_text(label['Label'])
                except OcrError:
                    flags.add('TRANSCRIPT_INVALID')
                record = inventory[rel]
                iid = digest(['archive8-ocr-image/1', snapshot_id, rel, record['sha256']])
                payload = verified_read(source / rel, record, stats)
                fmt = pixel_sha = ''
                width = height = 0
                try:
                    fmt, width, height, pixel_sha, dh, thumb = fingerprint(payload)
                    features[iid] = dh, thumb
                except (OSError, ValueError, OcrError):
                    flags.add('IMAGE_DECODE_FAILED')
                if rel in flag_map:
                    flag = flag_map[rel]
                    require(flag['image_sha256'] == record['sha256'], f'REVIEW_FLAG_IMAGE_DRIFT: {rel}')
                    require(flag['raw_label'] == label['Label'], f'REVIEW_FLAG_LABEL_DRIFT: {rel}')
                    flags.add(flag['reason'])
                    seen_flags.add(rel)
                rows.append(dict(image_id=iid, source_relative_path=rel, source_kind=kind,
                    source_csv=csv_rel, csv_sha256=inventory[csv_rel]['sha256'], csv_line=reader.line_num,
                    image_sha256=record['sha256'], pixel_sha256=pixel_sha, image_format=fmt,
                    width=width, height=height, raw_label=label['Label'], text=text, source_type=label['Type'],
                    label_status='source_unreviewed', reason_codes=json.dumps(sorted(flags)),
                    group_id='', lineage_candidate='', status='', split='', export_relative_path=''))
            expected = {rel.split('/', 1)[1].casefold() for rel in inventory if rel.startswith(kind + '/')}
            require(seen == expected, f'IMAGE_CSV_PAIRING: {kind}')
        require(seen_flags == set(flag_map), 'REVIEW_FLAG_NOT_FOUND')
        edges, near_stats = build_graph(rows, features)
        split = assign_groups(rows, seed)
        exported = []
        for row in sorted(rows, key=lambda r: r['image_id']):
            if row['status'] != 'eligible':
                continue
            if row['source_kind'] == 'generated' and not include_generated:
                row['status'] = 'generated_disabled'
                continue
            extension = {'JPEG': '.jpg', 'PNG': '.png'}[row['image_format']]
            rel_out = f"images/{row['split']}/{row['image_id']}{extension}"
            target = stage / rel_out
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = verified_read(source / row['source_relative_path'], inventory[row['source_relative_path']], stats)
            with target.open('xb') as handle:
                handle.write(payload)
            require(hash_file(target)[2] == row['image_sha256'], 'COPY_HASH_MISMATCH')
            row['status'], row['export_relative_path'] = 'exported', rel_out
            exported.append(dict(row))
        for partition in PARTITIONS:
            label_path = stage / 'labels' / f'{partition}.tsv'
            label_path.parent.mkdir(exist_ok=True)
            with label_path.open('x', encoding='utf-8', newline='\n') as handle:
                for row in exported:
                    if row['split'] == partition:
                        handle.write(row['export_relative_path'] + '\t' + row['text'] + '\n')
        # Final complete source hash pass, including images excluded from export.
        require(set(scan_paths(source)) == set(paths), 'SOURCE_LISTING_DRIFT')
        for rel, record in inventory.items():
            size, mtime, checksum, count = hash_file(source / rel)
            stats['snapshot_hash_reads'] += 1
            stats['snapshot_hash_bytes'] += count
            require((size, mtime, checksum) == (record['size_bytes'], record['mtime_ns'], record['sha256']), f'SOURCE_FINAL_DRIFT: {rel}')
        require(set(scan_paths(source)) == set(paths), 'SOURCE_FINAL_LISTING_DRIFT')
        fields = list(rows[0])
        write_csv(stage / 'source_records.csv', rows, fields)
        write_csv(stage / 'manifest.csv', exported, fields)
        write_csv(stage / 'review_queue.csv', [r for r in rows if r['status'] == 'quarantine'], fields)
        write_csv(stage / 'leakage_edges.csv', edges, ['image_id_a', 'image_id_b', 'edge_type'])
        write_csv(stage / 'group_map.csv', rows, ['image_id', 'group_id', 'status', 'split'])
        write_json(stage / 'source_snapshot.json', dict(snapshot_id=snapshot_id, source_root=str(source), records=list(inventory.values())))
        alphabet = sorted(set(''.join(r['text'] for r in exported)))
        write_json(stage / 'charset.json', dict(characters=alphabet,
            character_to_index={c: i for i, c in enumerate(alphabet)},
            special_tokens='Character indices only. Model configuration must add its blank/BOS/EOS tokens.',
            preserve_unicode=['Đ']))
        policy = dict(schema_version='archive8-ocr-policy/1', include_generated=include_generated,
            normalization='NFC; remove Unicode whitespace and dot/hyphen separators; preserve A-Z, digits, Đ; no character aliases',
            text_case='preserve', generated_policy='training_only; exclude generated members of real evaluation groups',
            group_edge_types=sorted({e['edge_type'] for e in edges}),
            near_policy=dict(dhash_bits=64, max_hamming_distance=2, max_aspect_difference_fraction=0.15, max_thumbnail_mean_absolute_difference=8, thumbnail_size=[64,32]),
            label_status='source_unreviewed', readiness='prepared_candidate_dataset; transcript adjudication incomplete',
            license_status='source_license_not_supplied', source_type_semantics='undocumented',
            review_flags=review_flags or [])
        write_json(stage / 'policy.json', policy)
        write_json(stage / 'split.json', split)
        report = dict(source_images=len(rows), exported_images=len(exported),
            source_status_counts=dict(Counter(r['status'] for r in rows)),
            by_partition={p:dict(Counter(r['source_kind'] for r in exported if r['split']==p)) for p in PARTITIONS},
            groups=len({r['group_id'] for r in rows}), max_group_images=max(Counter(r['group_id'] for r in rows).values()),
            edge_counts=dict(Counter(e['edge_type'] for e in edges)), near_search=near_stats,
            charset=''.join(alphabet), charset_coverage={p:dict(Counter(''.join(r['text'] for r in exported if r['split']==p))) for p in PARTITIONS},
            io=dict(stats), snapshot_hash_passes=2, corrections_applied=0,
            all_export_labels_human_reviewed=False, structural_validation='see validation.json')
        write_json(stage / 'report.json', report)
        write_json(stage / 'provenance.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
            source_root=str(source), published_output=str(output), snapshot_id=snapshot_id,
            loaded_code_sha256=code_inputs, python=os.sys.version, pillow=Image.__version__,
            user_decision='Standalone archive OCR; cropped 80/10/10; generated training supplement only',
            original_images_transformed=False, source_writes=0))
        readme = f'''# Archive (8) OCR — {output.name}

Ảnh biển số → chuỗi ký tự; có cả ảnh nhiều dòng. Dataset độc lập từ archive (8).

Nhãn: `labels/train.tsv`, `labels/validation.tsv`, `labels/test.tsv`. UTF-8, không có header, mỗi dòng `đường_dẫn_ảnh_tương_đối<TAB>chuỗi`. Đường dẫn ảnh tính từ thư mục version này. `manifest.csv` chứa raw label, Type gốc, source CSV/hash/line, group ID và SHA ảnh.

Ảnh cropped chia theo group 80/10/10 (seed {seed}); ảnh generated chỉ train. Giữ nguyên byte/kích thước ảnh; đuôi output phản ánh JPEG/PNG thực tế. Không resize, không augmentation, chưa huấn luyện. Chuỗi OCR bỏ khoảng trắng/dấu chấm/gạch nối; giữ chữ Đ. Model chọn cách resize/pad phù hợp cả ảnh một và nhiều dòng ở bước huấn luyện sau.

Xuất {len(exported)} ảnh. Chi tiết số lượng trong report.json; mọi nguồn, kể cả ảnh bị loại, trong source_records.csv. review_queue.csv giữ những group có nhãn mâu thuẫn, ảnh lỗi hoặc cờ review. Không tự sửa nhãn và không coi các nhãn còn lại là đã được con người kiểm tra. Type 0/1/2/3 giữ nguyên; chưa có tài liệu giải thích.

Nhóm gồm ảnh trùng byte/pixel, cùng transcript, cặp tên cropped/generated và near-image cropped theo policy.json. Giữ group nguyên vẹn khi split. Đây là kiểm leakage theo bằng chứng hiện có; quan hệ cùng scene/session khác tên/khác nội dung có thể chưa phát hiện. Generated dựng từ nhãn chỉ dùng cho train; đánh giá dùng cropped.

Đây là dataset đã chuẩn bị để thử nghiệm OCR; chưa có đánh giá chất lượng nhãn đầy đủ hoặc xác minh license nguồn. validation.json kiểm cấu trúc, checksum, nhãn, split và leakage; không chứng minh độ chính xác của mọi transcript. Chưa có CER/exact-plate accuracy hay kết quả model.
'''
        with (stage / 'README.md').open('x', encoding='utf-8', newline='\n') as handle:
            handle.write(readme)
        from scripts.archive8_ocr_validate import validate
        checks = validate(stage)
        require(checks['status'] == 'PASS', 'INDEPENDENT_VALIDATION_FAILED')
        write_json(stage / 'validation.json', checks)
        write_json(stage / 'checksums.json', {p.relative_to(stage).as_posix(): hash_file(p)[2]
            for p in sorted(stage.rglob('*')) if p.is_file()})
        require(not output.exists(), 'OUTPUT_EXISTS_BEFORE_PUBLISH')
        stage.rename(output)
        return {'output':str(output), 'snapshot_id':snapshot_id, **report, 'validation':checks}
    except Exception as exc:
        if stage.exists() and not (stage/'failure.json').exists():
            write_json(stage/'failure.json', dict(error=str(exc), exception=type(exc).__name__, io=dict(stats)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-generated', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seed', type=int, default=20261003)
    parser.add_argument('--review-flags', type=Path)
    args = parser.parse_args()
    flags = json.loads(args.review_flags.read_text(encoding='utf-8')) if args.review_flags else []
    result = build(args.source, args.output, include_generated=args.include_generated, seed=args.seed, review_flags=flags)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
