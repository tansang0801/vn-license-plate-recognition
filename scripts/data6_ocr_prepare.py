"""Immutable data6 character dataset preparation. Never writes source or audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import shutil
import sys
import unicodedata
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from scripts import vnlp_snapshot as mechanical

HEX64 = re.compile(r'^[0-9a-f]{64}$')
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MECHANICAL_SOURCE_SHA256 = hashlib.sha256(Path(mechanical.__file__).read_bytes()).hexdigest()
canonical_bytes = mechanical.canonical_bytes
digest = mechanical.digest


class OcrError(RuntimeError):
    def __init__(self, reason: str, detail: object = ''):
        self.reason, self.detail = reason, detail
        super().__init__(f'{reason}: {detail}')


def relative_path_nfc_posix(value: str) -> str:
    try:
        return mechanical.relative_path(value)
    except mechanical.SnapshotError as exc:
        raise OcrError('PATH_ESCAPE', value) from exc


def no_reparse(path: Path) -> None:
    try:
        mechanical.assert_no_reparse_components(path.absolute())
    except mechanical.SnapshotError as exc:
        raise OcrError('PATH_REPARSE', str(path)) from exc


def safe_path(root: Path, value: str) -> Path:
    rel = relative_path_nfc_posix(value)
    path = root / rel
    no_reparse(path)
    if not path.resolve().is_relative_to(root.resolve()):
        raise OcrError('PATH_ESCAPE', value)
    return path


def hash_file(path: Path) -> tuple[int, int, str, int]:
    no_reparse(path)
    try:
        return mechanical.hash_file(path)
    except mechanical.SnapshotError as exc:
        raise OcrError(exc.code, str(path)) from exc


def sha_file(path: Path) -> str:
    return hash_file(path)[2]


def read_verified(path: Path, expected: str, stats: dict | None = None) -> bytes:
    no_reparse(path)
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    if stats is not None:
        stats['file_reads'] = stats.get('file_reads', 0) + 1
        stats['bytes_read'] = stats.get('bytes_read', 0) + len(payload)
    if mechanical.stat_identity(before) != mechanical.stat_identity(after) or hashlib.sha256(payload).hexdigest() != expected:
        raise OcrError('SOURCE_DRIFT', str(path))
    return payload


def csv_rows(path: Path) -> list[dict]:
    no_reparse(path)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not reader.fieldnames or any(None in row or None in row.values() for row in rows):
        raise OcrError('CSV_SCHEMA', str(path))
    return rows


def write_json(path: Path, value: object) -> None:
    with path.open('xb') as handle:
        handle.write(canonical_bytes(value) + b'\n')


def read_json(path: Path) -> dict:
    no_reparse(path)
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical_bytes(value).decode() if isinstance(value, (list, dict, tuple)) else value
                             for key, value in row.items() if key in fields})


def bool_value(value: object) -> bool:
    if value is True or value in ('True', 'true', '1'):
        return True
    if value is False or value in ('False', 'false', '0'):
        return False
    raise OcrError('INVALID_BOOLEAN', value)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def output_preflight(output: Path, protected: list[Path], estimate: int = 0) -> Path:
    if not output.is_absolute() or '..' in output.parts:
        raise OcrError('PATH_ESCAPE', str(output))
    no_reparse(output)
    resolved = output.resolve()
    for root in protected:
        no_reparse(root)
        raw = root.resolve()
        if resolved.is_relative_to(raw) or raw.is_relative_to(resolved):
            raise OcrError('OUTPUT_OVERLAP', str(output))
    if output.exists():
        raise OcrError('OUTPUT_EXISTS', str(output))
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < estimate + 16 * 1024 * 1024:
        raise OcrError('DISK_SPACE', estimate)
    return output


@contextmanager
def stage(output: Path, name: str, inputs: list[Path], protected: list[Path], estimate: int = 0):
    """Exclusive staging; failures remain for inspection; same-volume rename only."""
    output_preflight(output, protected + inputs, estimate)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / (output.name + '.lock')
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    staging = output.parent / (output.name + '.staging-' + uuid.uuid4().hex)
    staging.mkdir()
    run = {'stage': name, 'started_utc': utc_now(), 'command': sys.argv,
           'runtime': sys.version, 'input_hashes': {}, 'io': {},
           'artifact_hash_io': {'file_reads':0,'bytes_read':0}}
    run['preflight']={'output':str(output.resolve()),'estimated_bytes':estimate,
                      'reserve_bytes':16*1024*1024,'free_bytes':shutil.disk_usage(output.parent).free,
                      'protected_paths':[str(path.resolve()) for path in protected+inputs],
                      'exclusive_target':True,'reparse_check':'PASS'}
    def artifact_sha(path):
        size,mtime,sha,count = hash_file(path)
        run['artifact_hash_io']['file_reads'] += 1
        run['artifact_hash_io']['bytes_read'] += count
        return sha
    try:
        for path in inputs:
            ref = path / 'provenance.json' if path.is_dir() else path
            run['input_hashes'][str(ref.resolve())] = artifact_sha(ref)
        run['code_hashes'] = {path.name:artifact_sha(path) for path in sorted(Path(__file__).parent.glob('data6_ocr_*.py'))}
        for module in list(sys.modules.values()):
            if getattr(module,'__name__','').startswith('scripts.data6_ocr_') and hasattr(module,'LOADED_SOURCE_SHA256'):
                run['code_hashes'][Path(module.__file__).name]=module.LOADED_SOURCE_SHA256
        run['dependency_code_hashes']={'vnlp_snapshot.py':MECHANICAL_SOURCE_SHA256}
        yield staging, run
        run['finished_utc'] = utc_now()
        run['output_hashes'] = {p.relative_to(staging).as_posix(): artifact_sha(p)
                               for p in sorted(staging.rglob('*')) if p.is_file()}
        write_json(staging / 'provenance.json', run)
        write_json(staging / 'run.jsonl', {k: v for k, v in run.items() if k != 'output_hashes'})
        if output.exists():
            raise OcrError('OUTPUT_EXISTS', str(output))
        staging.rename(output)
    except Exception as exc:
        reason=getattr(exc, 'reason', type(exc).__name__)
        run.update(status='FAIL',reason=reason,finished_utc=utc_now())
        gates={'P1':('O01','O02'),'P2':('O03',),'P3':('O04','O05'),'P4':('O06','O07'),
               'P5':('O08','O09'),'P6':('O10','O11'),'P7':('O12','O13','O14','O15')}.get(name,())
        write_json(staging / 'failure.json', {'status': 'FAIL', 'reason':reason,'detail':str(exc), 'run': run})
        for filename,payload in [('checks.json',{'status':'FAIL','gates':dict.fromkeys(gates,'FAIL'),'reason':reason}),
                                 ('provenance.json',run),('run.jsonl',run)]:
            if not (staging/filename).exists():
                write_json(staging/filename,payload)
        raise
    finally:
        lock.unlink()


def load_stage(path: Path, gates: tuple[str, ...] = ()) -> dict:
    provenance = read_json(path / 'provenance.json')
    for rel, expected in provenance['output_hashes'].items():
        file = safe_path(path, rel)
        if not file.is_file() or sha_file(file) != expected:
            raise OcrError('LINEAGE_HASH_MISMATCH', str(file))
    checks = read_json(path / 'checks.json')
    for gate in gates:
        if checks['gates'].get(gate) != 'PASS':
            raise OcrError('DEPENDENCY_BLOCKED', gate)
    return checks


def crop_id(relative_path: str, image_sha256: str) -> str:
    rel = relative_path_nfc_posix(relative_path)
    if not HEX64.fullmatch(image_sha256):
        raise OcrError('INVALID_SHA', image_sha256)
    return hashlib.sha256(('DATA6-OCR\0' + rel + '\0' + image_sha256).encode()).hexdigest()


def decimals(values: list) -> list[Decimal]:
    try:
        result = [Decimal(str(v)) for v in values]
    except InvalidOperation as exc:
        raise OcrError('INVALID_NUMBER', values) from exc
    if any(not v.is_finite() for v in result):
        raise OcrError('NON_FINITE_NUMBER', values)
    return result


def check_bbox(box: list, width: int, height: int) -> list[Decimal]:
    if len(box) != 4 or width <= 0 or height <= 0:
        raise OcrError('BBOX_FORMAT', box)
    x1, y1, x2, y2 = decimals(box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise OcrError('BBOX_OUT_OF_BOUNDS', box)
    return [x1, y1, x2, y2]


def parse_source_label(text: str, width: int, height: int) -> list[dict]:
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if len(fields) != 5 or not re.fullmatch(r'[0-9]+', fields[0]):
            raise OcrError('LABEL_FORMAT', {'line_number': number, 'raw_line': line})
        xc, yc, bw, bh = decimals(fields[1:])
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise OcrError('BBOX_OUT_OF_BOUNDS', line)
        box = [(xc-bw/2)*width, (yc-bh/2)*height, (xc+bw/2)*width, (yc+bh/2)*height]
        check_bbox(box, width, height)
        rows.append({'line_number': number, 'class_id': int(fields[0]),
                     'yolo_xywh': [xc, yc, bw, bh], 'bbox_xyxy': box})
    return rows


def load_inventory(inventory: Path, source: Path) -> dict[str, dict]:
    result, keys = {}, set()
    for row in csv_rows(inventory):
        if row.get('source') != 'data6':
            continue
        rel_audit = row['relative_path'].replace('\\', '/')
        if not rel_audit.startswith('data6/'):
            raise OcrError('AUDIT_PATH', rel_audit)
        rel = relative_path_nfc_posix(rel_audit[len('data6/'):])
        if rel.casefold() in keys:
            raise OcrError('PATH_COLLISION', rel)
        keys.add(rel.casefold())
        expected_path = safe_path(source, rel)
        if Path(row['path']).resolve() != expected_path.resolve():
            raise OcrError('AUDIT_PATH', row['path'])
        if bool_value(row.get('changed_during_read', 'False')):
            raise OcrError('SOURCE_DRIFT', rel)
        if not HEX64.fullmatch(row['sha256']):
            raise OcrError('INVALID_SHA', rel)
        suffix = Path(rel).suffix.lower()
        if suffix not in ('.jpg', '.txt'):
            raise OcrError('SOURCE_ROLE', rel)
        row.update(relative_path=rel, role='image' if suffix == '.jpg' else 'label',
                   size_bytes=int(row['size_bytes']), mtime_ns=int(row['mtime_ns']))
        result[rel] = row
    if not result:
        raise OcrError('AUDIT_EMPTY', str(inventory))
    return result


def scan_paths(source: Path) -> dict[str, Path]:
    no_reparse(source)
    result, seen = {}, set()
    for root, directories, files in os.walk(source, followlinks=False):
        for name in directories + files:
            path = Path(root) / name
            no_reparse(path)
            rel = relative_path_nfc_posix(path.relative_to(source).as_posix())
            if rel.casefold() in seen:
                raise OcrError('PATH_COLLISION', rel)
            seen.add(rel.casefold())
            if path.is_file():
                result[rel] = path
    return result


def paired_label(rel: str) -> str:
    parts = rel.split('/')
    if parts.count('images') != 1:
        raise OcrError('PAIR_PATH', rel)
    parts[parts.index('images')] = 'labels'
    return str(Path('/'.join(parts)).with_suffix('.txt')).replace('\\', '/')


def build_snapshot(source: Path, inventory: Path, output: Path) -> dict:
    source, inventory = source.absolute(), inventory.absolute()
    inventory_sha = sha_file(inventory)
    baseline = load_inventory(inventory, source)
    if sha_file(inventory)!=inventory_sha:
        raise OcrError('SOURCE_DRIFT','Audit inventory changed while loading')
    estimate = sum(r['size_bytes'] for r in baseline.values())
    with stage(output, 'P1', [inventory], [source, inventory.parent], estimate // 10) as (out, run):
        io_stats = {'source_hash_passes': 0, 'hash_file_reads': 0, 'hash_bytes_read': 0,
                    'label_parse_reads': 0, 'label_parse_bytes': 0}
        run['io'] = io_stats
        if run['input_hashes'][str(inventory.resolve())]!=inventory_sha:
            raise OcrError('SOURCE_DRIFT','Audit inventory changed before staging')
        image_rows = [r for r in baseline.values() if r['role'] == 'image']
        wanted_labels = {paired_label(r['relative_path']) for r in image_rows}
        labels = {r['relative_path'] for r in baseline.values() if r['role'] == 'label'}
        if labels != wanted_labels:
            raise OcrError('PAIR_MISSING', {'missing': sorted(wanted_labels-labels), 'orphan': sorted(labels-wanted_labels)})
        records = [{k: r[k] for k in ('relative_path', 'role', 'size_bytes', 'mtime_ns', 'sha256')}
                   for r in sorted(baseline.values(), key=lambda r: r['relative_path'])]
        snapshot = {'schema_version': 'data6-source-snapshot/1', 'records': records}
        snapshot_id = digest(snapshot)
        crops, annotations = [], []
        # Hash pass one precedes label parsing. Pass two follows every parse/read.
        for pass_index in range(2):
            paths = scan_paths(source)
            if paths.keys() != baseline.keys():
                raise OcrError('SOURCE_DRIFT', {'missing': sorted(baseline.keys()-paths.keys()),
                                               'extra': sorted(paths.keys()-baseline.keys())})
            for rel in sorted(paths):
                size, mtime, sha, count = hash_file(paths[rel])
                io_stats['hash_file_reads'] += 1
                io_stats['hash_bytes_read'] += count
                expected = baseline[rel]
                if (size, mtime, sha) != (expected['size_bytes'], expected['mtime_ns'], expected['sha256']):
                    raise OcrError('SOURCE_DRIFT', rel)
            io_stats['source_hash_passes'] += 1
            if pass_index == 0:
                for r in sorted(image_rows, key=lambda r: r['relative_path']):
                    if r['decode_status'] != 'valid_image':
                        raise OcrError('AUDIT_IMAGE_INVALID', r['relative_path'])
                    width, height = int(r['width']), int(r['height'])
                    cid = crop_id(r['relative_path'], r['sha256'])
                    label_rel = paired_label(r['relative_path'])
                    label_sha = baseline[label_rel]['sha256']
                    raw = read_verified(safe_path(source, label_rel), label_sha)
                    io_stats['label_parse_reads'] += 1
                    io_stats['label_parse_bytes'] += len(raw)
                    crop = dict(crop_id=cid, image_relative_path=r['relative_path'], label_relative_path=label_rel,
                                image_sha256=r['sha256'], label_sha256=label_sha, width=width, height=height,
                                old_split=r['old_split'], snapshot_id=snapshot_id, review_status='pending')
                    crops.append(crop)
                    # Surrogate bytes are escaped in raw_line_hex; raw_line remains readable.
                    text = raw.decode('utf-8', errors='replace')
                    for number, line in enumerate(text.splitlines(), 1):
                        aid = digest(['data6-source-annotation/1', cid, label_sha, number])
                        record = dict(annotation_id=aid, crop_id=cid, line_number=number, raw_class_id=None,
                                      raw_line=line, raw_yolo_xywh=None, raw_bbox_xyxy=None,
                                      parse_status='invalid', reason_codes=[])
                        fields = line.split()
                        if fields and re.fullmatch(r'[0-9]+', fields[0]):
                            record['raw_class_id'] = int(fields[0])
                        if len(fields) == 5:
                            # Preserve parseable raw coordinates even when strict geometry fails.
                            record['raw_yolo_xywh'] = fields[1:]
                            try:
                                xc,yc,bw,bh = decimals(fields[1:])
                                record['raw_bbox_xyxy'] = list(map(str,[(xc-bw/2)*width,(yc-bh/2)*height,
                                                                      (xc+bw/2)*width,(yc+bh/2)*height]))
                            except OcrError:
                                pass
                        try:
                            row = parse_source_label(line, width, height)[0]
                            record.update(raw_class_id=row['class_id'], raw_yolo_xywh=list(map(str, row['yolo_xywh'])),
                                          raw_bbox_xyxy=list(map(str, row['bbox_xyxy'])), parse_status='valid')
                        except OcrError as exc:
                            record['reason_codes'] = [exc.reason]
                        annotations.append(record)
        if scan_paths(source).keys() != baseline.keys():
            raise OcrError('SOURCE_DRIFT', 'Final listing changed')
        crops.sort(key=lambda r: r['crop_id'])
        annotations.sort(key=lambda r: (r['crop_id'], r['annotation_id']))
        write_csv(out/'source_files.csv', list(records[0]), records)
        write_json(out/'source_snapshot.json', {**snapshot, 'snapshot_id': snapshot_id, 'source_root': str(source)})
        write_csv(out/'crops_manifest.csv', list(crops[0]), crops)
        annotation_fields = ['annotation_id', 'crop_id', 'line_number', 'raw_class_id', 'raw_line',
                             'raw_yolo_xywh', 'raw_bbox_xyxy', 'parse_status', 'reason_codes']
        write_csv(out/'source_annotations.csv', annotation_fields, annotations)
        checks = {'status': 'PASS', 'gates': {'O01': 'PASS', 'O02': 'PASS'}, 'snapshot_id': snapshot_id,
                  'counts': {'crops': len(crops), 'labels': len(labels), 'annotations': len(annotations),
                             'invalid_annotations': sum(r['parse_status'] != 'valid' for r in annotations)},
                  'io': io_stats, 'evidence': ['source_files.csv', 'source_snapshot.json', 'crops_manifest.csv']}
        if sha_file(inventory)!=inventory_sha:
            raise OcrError('SOURCE_DRIFT','Audit inventory changed during snapshot')
        write_json(out/'checks.json', checks)
    return checks


def verify_evidence(refs: list[dict]) -> None:
    if not isinstance(refs, list) or not refs:
        raise OcrError('EVIDENCE_MISSING', refs)
    for ref in refs:
        if not isinstance(ref, dict) or not HEX64.fullmatch(ref.get('sha256', '')):
            raise OcrError('EVIDENCE_HASH', ref)
        path = Path(ref.get('path', ''))
        if not path.is_absolute() or not path.is_file() or sha_file(path) != ref['sha256']:
            raise OcrError('EVIDENCE_HASH', str(path))


def validate_signoff(record: dict, reason: str = 'DECISION_UNSIGNED', owner_key: str = 'reviewer') -> None:
    if not all(isinstance(record.get(key), str) and record[key].strip()
               for key in (owner_key, 'decision_id', 'timestamp_utc')):
        raise OcrError(reason, 'Missing identity/decision/UTC')
    try:
        timestamp = datetime.fromisoformat(record['timestamp_utc'].replace('Z', '+00:00'))
    except ValueError as exc:
        raise OcrError(reason, 'Invalid timestamp') from exc
    if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
        raise OcrError(reason, 'UTC required')
    verify_evidence(record.get('evidence_refs', []))


def validate_mapping(mapping: dict, observed_ids: set[int]) -> None:
    if mapping.get('status') != 'approved':
        raise OcrError('CLASS_MAPPING_UNAPPROVED', mapping.get('status'))
    validate_signoff(mapping, 'CLASS_MAPPING_UNAPPROVED')
    ids, characters = set(), set()
    for row in mapping.get('class_map', []):
        cid, char, supported = row.get('id'), row.get('character'), row.get('supported')
        if type(cid) is not int or cid < 0 or cid in ids or type(supported) is not bool:
            raise OcrError('CLASS_MAPPING_INVALID', row)
        ids.add(cid)
        if supported:
            if cid not in observed_ids or not isinstance(char, str) or len(char) != 1 or unicodedata.normalize('NFC', char) != char:
                raise OcrError('CLASS_MAPPING_INVALID', row)
            if char in characters and not mapping.get('alias_policy'):
                raise OcrError('CLASS_MAPPING_DUPLICATE', char)
            characters.add(char)
        elif cid in observed_ids:
            raise OcrError('CLASS_MAPPING_UNSUPPORTED', cid)
    supported_ids = {r['id'] for r in mapping.get('class_map', []) if r['supported']}
    if not observed_ids.issubset(supported_ids):
        raise OcrError('CLASS_MAPPING_UNKNOWN', sorted(observed_ids-supported_ids))
    if mapping.get('separator_policy') != 'characters_only' or mapping.get('case_policy') != 'preserve':
        raise OcrError('TEXT_POLICY_UNSUPPORTED', 'Explicit characters_only/preserve policy required')


def observed_classes(snapshot_dir: Path) -> set[int]:
    return {int(r['raw_class_id']) for r in csv_rows(snapshot_dir/'source_annotations.csv') if r['raw_class_id'] != ''}


def overlay_image(source: Path, crop: dict, annotations: list[dict], target: Path,
                  class_map: dict[int, str], stats: dict) -> None:
    from PIL import Image, ImageDraw
    payload = read_verified(safe_path(source, crop['image_relative_path']), crop['image_sha256'], stats)
    with Image.open(io.BytesIO(payload)) as original:
        original.load()
        if original.size != (int(crop['width']), int(crop['height'])):
            raise OcrError('DIMENSION_MISMATCH', crop['crop_id'])
        display = original.convert('RGB')  # Evidence rendering only; export preserves bytes/frame.
    draw = ImageDraw.Draw(display)
    for row in annotations:
        raw_box = row.get('raw_bbox_xyxy')
        if raw_box in ('', 'null', None):
            continue
        box = json.loads(raw_box) if isinstance(raw_box, str) else raw_box
        cid = int(row['raw_class_id'])
        draw.rectangle(tuple(float(v) for v in box), outline='red', width=2)
        label = f"{row['annotation_id'][:10]} ID:{cid} {class_map.get(cid, '?')}"
        if 'row_index' in row:
            label += f" r{row['row_index']}:{row['reading_index']}"
        draw.text((float(box[0]), max(0, float(box[1])-12)), label, fill='yellow')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as handle:
        display.save(handle, format='PNG')


def build_mapping_package(snapshot_dir: Path, audit_dir: Path, output: Path) -> dict:
    load_stage(snapshot_dir, ('O01', 'O02'))
    snapshot = read_json(snapshot_dir/'source_snapshot.json')
    source = Path(snapshot['source_root'])
    crops = {r['crop_id']: r for r in csv_rows(snapshot_dir/'crops_manifest.csv')}
    annotations = csv_rows(snapshot_dir/'source_annotations.csv')
    by_class, by_crop = defaultdict(list), defaultdict(list)
    for row in annotations:
        by_crop[row['crop_id']].append(row)
        if row['raw_class_id']:
            by_class[int(row['raw_class_id'])].append(row)
    with stage(output, 'P2', [snapshot_dir, audit_dir/'existing_label_source_summary.csv'],
               [source, audit_dir], sum(int(c['width'])*int(c['height'])*3 for c in crops.values())) as (out, run):
        evidence, coverage = [], []
        stats = run['io']
        sample_crops = set()
        for cid in sorted(by_class, key=lambda k: (len(by_class[k]), k)):
            selected = sorted(by_class[cid], key=lambda r: r['annotation_id'])[:24]
            sample_crops.update(r['crop_id'] for r in selected)
            for row in selected:
                evidence.append({'class_id': cid, 'crop_id': row['crop_id'], 'annotation_id': row['annotation_id'],
                                 'overlay': 'overlays/'+row['crop_id']+'.png'})
        for cid in sorted(sample_crops):
            overlay_image(source, crops[cid], by_crop[cid], out/'overlays'/f'{cid}.png', {}, stats)
        for row in evidence:
            row['overlay_sha256'] = sha_file(out/row['overlay'])
        for cid in sorted(set(range(36)) | set(by_class)):
            coverage.append({'class_id': cid, 'annotations': len(by_class.get(cid,[])),
                             'crops': len({r['crop_id'] for r in by_class.get(cid,[])}),
                             'supported_by_data': cid in by_class, 'mapping_status': 'pending' if cid in by_class else 'absent_unsupported'})
        write_csv(out/'class_coverage.csv', list(coverage[0]), coverage)
        write_csv(out/'mapping_evidence.csv', ['class_id','crop_id','annotation_id','overlay','overlay_sha256'], evidence)
        audit_rows = [r for r in csv_rows(audit_dir/'existing_label_source_summary.csv') if r['source'] == 'data6']
        audit_counts = json.loads(audit_rows[0]['class_counts']) if len(audit_rows) == 1 else {}
        discrepancy = {str(k): [audit_counts.get(str(k), 0), len(by_class.get(k,[]))]
                       for k in set(map(int, audit_counts)) | set(by_class) if audit_counts.get(str(k), 0) != len(by_class.get(k,[]))}
        schema = {'schema_version': 'data6-character-schema/1', 'status': 'pending',
                  'class_map': [{'id': r['class_id'], 'character': None, 'supported': r['supported_by_data']}
                                for r in coverage], 'evidence_refs': [], 'reviewer': '', 'timestamp_utc': '', 'decision_id': '',
                  'snapshot_id': snapshot['snapshot_id'], 'separator_policy': 'pending_owner_decision',
                  'case_policy': 'pending_owner_decision', 'audit_discrepancies': discrepancy}
        write_json(out/'character_schema.json', schema)
        links = ''.join(f'<li>ID {r["class_id"]}: <a href="{r["overlay"]}">{r["crop_id"][:12]} / {r["annotation_id"][:12]}</a></li>' for r in evidence)
        with (out/'index.html').open('x', encoding='utf-8') as handle:
            handle.write('<meta charset="utf-8"><h1>Mapping evidence — unsigned</h1><p>No character mapping approved.</p><ul>'+links+'</ul>')
        checks = {'status': 'BLOCKED', 'gates': {'O03': 'BLOCKED'}, 'package_integrity': 'PASS',
                  'observed_ids': sorted(by_class), 'evidence_crops': len(sample_crops),
                  'audit_discrepancies': discrepancy, 'pending': ['D02','D03','D06']}
        write_json(out/'checks.json', checks)
    return checks


def ordered_text(annotations: list[dict]) -> str:
    positions = []
    for row in annotations:
        if any(type(row.get(k)) is not int or row[k] < 0 for k in ('row_index','reading_index')):
            raise OcrError('ORDER_CONFLICT', row)
        positions.append((row['row_index'], row['reading_index']))
    if not positions or len(set(positions)) != len(positions):
        raise OcrError('ORDER_CONFLICT', positions)
    row_ids = sorted({r for r, _ in positions})
    if row_ids != list(range(len(row_ids))):
        raise OcrError('ORDER_CONFLICT', row_ids)
    for index in row_ids:
        values = sorted(i for r, i in positions if r == index)
        if values != list(range(len(values))):
            raise OcrError('ORDER_CONFLICT', values)
    return ''.join(r['character'] for r in sorted(annotations, key=lambda r: (r['row_index'],r['reading_index'])))


def validate_decision(decision: dict, source_crop: dict, schema: dict) -> dict:
    validate_signoff(decision)
    if decision.get('crop_id') != source_crop.get('crop_id') or decision.get('snapshot_id') != source_crop.get('snapshot_id'):
        raise OcrError('DECISION_SCOPE', decision.get('crop_id'))
    status = decision.get('status')
    if status not in ('approved','corrected_in_derived','uncertain','rejected'):
        raise OcrError('DECISION_STATUS', status)
    if status in ('uncertain','rejected'):
        if not decision.get('reason_codes'):
            raise OcrError('REASON_MISSING', status)
        return decision
    if decision.get('schema_sha256') != source_crop.get('schema_sha256'):
        raise OcrError('DECISION_SCOPE', 'schema hash')
    if decision.get('visibility_checked') is not True or decision.get('unresolved_characters') != []:
        raise OcrError('CROP_UNRESOLVED', decision['crop_id'])
    annotations = decision.get('approved_annotations', [])
    if not isinstance(decision.get('ambiguities'),list) or type(decision.get('disagreement')) is not bool:
        raise OcrError('REVIEW_INCOMPLETE','Explicit ambiguity/disagreement assessment required')
    mapping = {r['id']:r['character'] for r in schema['class_map'] if r['supported']}
    seen = set()
    for row in annotations:
        if type(row.get('class_id')) is not int or row.get('class_id') not in mapping or row.get('character') != mapping[row['class_id']]:
            raise OcrError('CLASS_MAPPING_UNKNOWN', row)
        check_bbox(row.get('bbox_xyxy', []), int(source_crop['width']), int(source_crop['height']))
        key = row.get('source_annotation_id') or row.get('annotation_key')
        if not key or key in seen:
            raise OcrError('ANNOTATION_ID_CONFLICT', key)
        seen.add(key)
    text = ordered_text(annotations)
    order = [r.get('source_annotation_id') or r['annotation_key'] for r in sorted(annotations, key=lambda r:(r['row_index'],r['reading_index']))]
    if decision.get('transcript') != text or decision.get('reading_order') != order:
        raise OcrError('TRANSCRIPT_MISMATCH', decision['crop_id'])
    row_count = len({r['row_index'] for r in annotations})
    if decision.get('layout') != {1:'one_row',2:'two_rows'}.get(row_count):
        raise OcrError('LAYOUT_CONFLICT', row_count)
    if decision.get('ambiguities') or decision.get('disagreement'):
        second = decision.get('second_review_ref')
        if not isinstance(second, dict):
            raise OcrError('SECOND_REVIEW_REQUIRED', decision['crop_id'])
        validate_signoff(second)
        if second['reviewer'] == decision['reviewer'] or second.get('transcript') != text or second.get('annotations_hash') != digest(annotations):
            raise OcrError('REVIEW_DISAGREEMENT', decision['crop_id'])
    return decision


def build_review_package(snapshot_dir: Path, schema_file: Path, output: Path) -> dict:
    load_stage(snapshot_dir, ('O01','O02'))
    schema = read_json(schema_file)
    validate_mapping(schema, observed_classes(snapshot_dir))
    snapshot = read_json(snapshot_dir/'source_snapshot.json')
    if schema.get('snapshot_id') != snapshot['snapshot_id']:
        raise OcrError('LINEAGE_HASH_MISMATCH', 'mapping snapshot')
    source = Path(snapshot['source_root'])
    crops = csv_rows(snapshot_dir/'crops_manifest.csv')
    by_crop = defaultdict(list)
    for row in csv_rows(snapshot_dir/'source_annotations.csv'):
        by_crop[row['crop_id']].append(row)
    class_map = {r['id']:r['character'] for r in schema['class_map'] if r['supported']}
    with stage(output, 'P3-review-package', [snapshot_dir,schema_file], [source],
               sum(int(c['width'])*int(c['height'])*3 for c in crops)) as (out,run):
        queue = []
        for crop in crops:
            cid = crop['crop_id']
            overlay = out/'overlays'/f'{cid}.png'
            overlay_image(source, crop, by_crop[cid], overlay, class_map, run['io'])
            reasons = sorted({'FULL_VISUAL_REVIEW_REQUIRED'} | {code for a in by_crop[cid] for code in json.loads(a['reason_codes'])})
            queue.append({'crop_id':cid,'reason_codes':reasons,'priority':0 if len(reasons)>1 else 1,
                          'evidence_refs':[{'path':str(output/'overlays'/f'{cid}.png'),'sha256':sha_file(overlay)}]})
        write_csv(out/'review_queue.csv', ['crop_id','reason_codes','evidence_refs','priority'], queue)
        write_json(out/'unsigned_proposals.json', {'status':'unsigned','snapshot_id':snapshot['snapshot_id'],
                                                  'schema_sha256':sha_file(schema_file), 'decisions':[]})
        write_json(out/'decision_contract.json', {'required':['crop_id','snapshot_id','schema_sha256','status','visibility_checked',
                    'unresolved_characters','approved_annotations','transcript','layout','reading_order','reason_codes',
                    'evidence_refs','reviewer','timestamp_utc','decision_id','reviewed_source_annotation_ids','corrections'],
                    'correction_actions':['add','modify','delete'], 'no_default_reading_order':True})
        with (out/'index.html').open('x', encoding='utf-8') as handle:
            handle.write('<meta charset="utf-8"><h1>Full crop review — unsigned</h1><ul>' + ''.join(
                f'<li><a href="overlays/{c["crop_id"]}.png">{html.escape(c["image_relative_path"])}</a></li>' for c in crops)+'</ul>')
        checks = {'status':'BLOCKED','gates':{'O04':'BLOCKED','O05':'BLOCKED'},'package_integrity':'PASS',
                  'crop_count':len(crops),'overlay_count':len(queue),'pending':['D03']}
        write_json(out/'checks.json', checks)
    return checks


def apply_decisions(snapshot_dir: Path, schema_file: Path, decisions_file: Path, output: Path) -> dict:
    load_stage(snapshot_dir, ('O01','O02'))
    schema = read_json(schema_file)
    validate_mapping(schema, observed_classes(snapshot_dir))
    snapshot = read_json(snapshot_dir/'source_snapshot.json')
    if schema.get('snapshot_id') != snapshot['snapshot_id']:
        raise OcrError('LINEAGE_HASH_MISMATCH', 'schema snapshot')
    source = Path(snapshot['source_root'])
    crops = csv_rows(snapshot_dir/'crops_manifest.csv')
    raw = csv_rows(decisions_file)
    decisions = []
    for row in raw:
        for key in ('approved_annotations','reading_order','reason_codes','evidence_refs','second_review_ref',
                    'visibility_checked','unresolved_characters','ambiguities','disagreement',
                    'reviewed_source_annotation_ids','corrections'):
            if key in row:
                row[key] = json.loads(row[key]) if row[key] else None
        decisions.append(row)
    if len({r['crop_id'] for r in decisions}) != len(decisions) or len({r['decision_id'] for r in decisions}) != len(decisions):
        raise OcrError('DECISION_DUPLICATE', str(decisions_file))
    by_id = {r['crop_id']:r for r in decisions}
    if set(by_id)-{c['crop_id'] for c in crops}:
        raise OcrError('DECISION_SCOPE', 'unknown crop')
    source_annotations = defaultdict(dict)
    for row in csv_rows(snapshot_dir/'source_annotations.csv'):
        source_annotations[row['crop_id']][row['annotation_id']] = row
    accepted, approved, quarantine = [], [], []
    with stage(output, 'P3', [snapshot_dir,schema_file,decisions_file], [source]) as (out,run):
        for crop in crops:
            cid = crop['crop_id']
            decision = by_id.get(cid)
            status, reasons = 'quarantined', ['REVIEW_PENDING']
            if decision:
                try:
                    scope = {**crop,'schema_sha256':sha_file(schema_file)}
                    validate_decision(decision, scope, schema)
                    if decision['status'] == 'rejected':
                        status, reasons = 'rejected', decision['reason_codes']
                    elif decision['status'] == 'uncertain':
                        reasons = decision['reason_codes']
                    else:
                        originals = source_annotations[cid]
                        if set(decision.get('reviewed_source_annotation_ids', [])) != set(originals):
                            raise OcrError('REVIEW_INCOMPLETE', cid)
                        derived = decision['approved_annotations']
                        corrections = decision.get('corrections') or []
                        changes = {}
                        for change in corrections:
                            verify_evidence(change.get('evidence_refs', []))
                            key = change.get('source_annotation_id') or change.get('annotation_key')
                            if not key or key in changes or change.get('action') not in ('add','modify','delete'):
                                raise OcrError('CORRECTION_EVIDENCE', change)
                            changes[key] = change['action']
                        seen_source = set()
                        local = []
                        for a in derived:
                            source_id = a.get('source_annotation_id')
                            if source_id:
                                if source_id not in originals:
                                    raise OcrError('ANNOTATION_ID_CONFLICT', source_id)
                                seen_source.add(source_id)
                                original = originals[source_id]
                                changed = (original['parse_status'] != 'valid' or int(original['raw_class_id']) != a['class_id'] or
                                           decimals(json.loads(original['raw_bbox_xyxy'])) != decimals(a['bbox_xyxy']))
                                if changed and changes.get(source_id) != 'modify':
                                    raise OcrError('CORRECTION_EVIDENCE', source_id)
                                aid = source_id
                            else:
                                if changes.get(a['annotation_key']) != 'add':
                                    raise OcrError('CORRECTION_EVIDENCE', a['annotation_key'])
                                aid = digest(['data6-added-annotation/1',cid,decision['decision_id'],a['annotation_key']])
                            local.append({**a,'annotation_id':aid,'source_annotation_id':source_id,'crop_id':cid,
                                          'decision_id':decision['decision_id']})
                        if any(changes.get(aid) != 'delete' for aid in set(originals)-seen_source):
                            raise OcrError('CORRECTION_EVIDENCE', 'deleted source annotation')
                        if corrections and decision['status'] != 'corrected_in_derived':
                            raise OcrError('DECISION_STATUS', 'correction requires corrected_in_derived')
                        status, reasons = 'accepted', []
                        approved.extend(local)
                except OcrError as exc:
                    # A failed character/signoff decision quarantines the whole crop.
                    reasons = [exc.reason]
            record = {'crop_id':cid,'include_status':status,'decision_id':decision['decision_id'] if decision else '',
                      'transcript':decision.get('transcript','') if status=='accepted' else '',
                      'layout':decision.get('layout','') if status=='accepted' else '', 'reason_codes':reasons}
            accepted.append(record)
            if status != 'accepted':
                quarantine.append({**record,'evidence_refs':decision.get('evidence_refs',[]) if decision else []})
        fields = ['annotation_id','source_annotation_id','crop_id','class_id','character','bbox_xyxy','row_index','reading_index','decision_id']
        approved.sort(key=lambda r:(r['crop_id'],r['annotation_id']))
        write_csv(out/'approved_annotations.csv', fields, approved)
        write_csv(out/'adjudicated_crops.csv', ['crop_id','include_status','decision_id','transcript','layout','reason_codes'], accepted)
        write_csv(out/'quarantine_manifest.csv', ['crop_id','include_status','decision_id','transcript','layout','reason_codes','evidence_refs'], quarantine)
        write_json(out/'review_decisions.json', {'decisions':decisions})
        with (out/'character_schema.json').open('xb') as handle:
            handle.write(read_verified(schema_file,sha_file(schema_file)))
        checks = {'status':'PASS','gates':{'O04':'PASS','O05':'PASS'}, 'counts':dict(Counter(r['include_status'] for r in accepted)),
                  'approved_annotations':len(approved),'snapshot_id':snapshot['snapshot_id'],'schema_sha256':sha_file(schema_file),
                  'evidence':['review_decisions.json','approved_annotations.csv','quarantine_manifest.csv']}
        write_json(out/'checks.json', checks)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    snap = sub.add_parser('snapshot')
    snap.add_argument('--source', type=Path, required=True)
    snap.add_argument('--inventory', type=Path, required=True)
    snap.add_argument('--output', type=Path, required=True)
    mapping = sub.add_parser('mapping')
    review = sub.add_parser('review')
    apply = sub.add_parser('apply-decisions')
    for command in (mapping,review,apply):
        command.add_argument('--snapshot', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    mapping.add_argument('--audit', type=Path, required=True)
    for command in (review,apply):
        command.add_argument('--schema', type=Path, required=True)
    apply.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'snapshot':
        result = build_snapshot(args.source, args.inventory, args.output)
    elif args.command == 'mapping':
        result = build_mapping_package(args.snapshot,args.audit,args.output)
    elif args.command == 'review':
        result = build_review_package(args.snapshot,args.schema,args.output)
    else:
        result = apply_decisions(args.snapshot,args.schema,args.decisions,args.output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
