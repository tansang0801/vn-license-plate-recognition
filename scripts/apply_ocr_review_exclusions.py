"""Remove only unaccepted enhancement-review crops from the active OCR export.

Copies metadata and moves rejected export images to an external recovery folder.
Original archive files and generated images are untouched. Splits are preserved.
"""
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.archive8_ocr_validate import validate

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd')
BACKUP = DATA.parent / 'recovery-review-exclusions-20261006-v002'
WORK = ROOT / 'artifacts/dataset-review-app-20261005-v001'
DELIVERY = ROOT / 'artifacts/dataset-processing-20261005-v001'
PREVIEW = ROOT / 'artifacts/ocr-enhancement-review-20261006-v001'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, values, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in values)


def apply():
    data = DATA.resolve(strict=True)
    assert data == Path('D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd').resolve()
    assert not BACKUP.exists() and not (data / 'review_exclusions.json').exists(), 'Already applied'
    preview = rows(PREVIEW / 'manifest.csv')
    state = json.loads((WORK / 'review_progress.json').read_text(encoding='utf-8'))
    reviewed = {r['image_id'] for r in preview}
    assert len(preview) == len(reviewed) == 39
    assert reviewed <= set(state['decisions'])
    assert {state['decisions'][i]['status'] for i in reviewed} <= {'approved', 'uncertain', 'rejected'}
    accepted = {i for i in reviewed if state['decisions'][i]['status'] == 'approved'}
    excluded = reviewed - accepted
    assert len(accepted) == 5 and len(excluded) == 34, 'Review changed; re-audit scope'
    before = rows(data / 'source_records.csv')
    manifest = rows(data / 'manifest.csv')
    indexed = {r['image_id']: r for r in manifest}
    for p in preview:
        r = indexed[p['image_id']]
        assert r['source_kind'] == 'cropped' and r['status'] == 'exported'
        assert r['image_sha256'] == p['source_sha256'] and r['text'] == p['current_label']
        assert r['split'] == p['partition'] and r['group_id'] == p['group_id']
    checksums = json.loads((data / 'checksums.json').read_text(encoding='utf-8'))
    for relative, expected in checksums.items():
        path = data / relative
        assert path.resolve(strict=True).is_relative_to(data)
        assert sha(path) == expected, f'Parent checksum drift: {relative}'
    metadata = [p for p in data.rglob('*') if p.is_file() and not p.is_relative_to(data / 'images')]
    targets = [(data / indexed[i]['export_relative_path'], BACKUP / 'removed_images' / indexed[i]['export_relative_path'])
               for i in sorted(excluded)]
    backup_resolved = BACKUP.resolve()
    assert backup_resolved.is_relative_to(data.parent.resolve()) and not backup_resolved.is_relative_to(data)
    for source, destination in targets:
        assert source.resolve(strict=True).is_relative_to(data / 'images')
        assert destination.resolve().is_relative_to(backup_resolved / 'removed_images')
    BACKUP.mkdir()
    for path in metadata:
        dest = BACKUP / 'dataset_metadata' / path.relative_to(data)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        assert sha(path) == sha(dest)
    for path in [WORK / 'review_progress.json', WORK / 'review_decisions.csv', DELIVERY / 'execution-contract.json',
                 DELIVERY / 'delivery-checksums.json', PREVIEW / 'manifest.csv']:
        if path.exists():
            dest = BACKUP / 'review_evidence' / ('enhancement-manifest.csv' if path.parent == PREVIEW else path.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    receipt = dict(schema='ocr-review-exclusions/1', applied_at_utc=datetime.now(timezone.utc).isoformat(),
        active_root=str(data), backup_root=str(BACKUP), scope='39 OCR enhancement-preview real crops only',
        user_instruction='tôi đã duyệt xong, trừ những ảnh được chấp nhận ra thì xóa hết mấy ảnh còn lại đi',
        authority='User confirmation in chat; app account remains Codex AI and is not human identity evidence',
        reviewed_image_ids=sorted(reviewed), accepted_image_ids=sorted(accepted), excluded_image_ids=sorted(excluded),
        base_source_records_sha256=sha(data / 'source_records.csv'),
        base_checksums_sha256=sha(data / 'checksums.json'),
        review_progress_sha256=sha(WORK / 'review_progress.json'),
        enhancement_manifest_sha256=sha(PREVIEW / 'manifest.csv'),
        original_archive_files_changed=False, generated_images_changed=False, split_assignments_changed=False,
        related_generated_images_retained=[r['image_id'] for r in manifest if r['lineage_candidate'] in excluded],
        decisions=[dict(image_id=i, source_relative_path=indexed[i]['source_relative_path'],
            source_sha256=indexed[i]['image_sha256'], label=indexed[i]['text'], split=indexed[i]['split'],
            action='retain' if i in accepted else 'remove_from_active_export',
            saved_status=state['decisions'][i]['status']) for i in sorted(reviewed)])
    moved = []
    new_files = [data / 'review_exclusions.json']
    try:
        for source, destination in targets:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            moved.append((source, destination))
            assert sha(destination) == checksums[source.relative_to(data).as_posix()]
        exported = [r for r in manifest if r['image_id'] not in excluded]
        for r in before:
            if r['image_id'] in excluded:
                r['status'] = 'review_excluded'
                r['reason_codes'] = json.dumps(json.loads(r['reason_codes']) + ['user_review_not_accepted'], ensure_ascii=False)
        write_csv(data / 'source_records.csv', before, list(before[0]))
        write_csv(data / 'manifest.csv', exported, list(manifest[0]))
        write_csv(data / 'group_map.csv', before, ['image_id', 'group_id', 'status', 'split'])
        for part in ['train', 'validation']:
            with (data / 'labels' / f'{part}.tsv').open('w', encoding='utf-8', newline='\n') as stream:
                stream.writelines(r['export_relative_path'] + '\t' + r['text'] + '\n' for r in exported if r['split'] == part)
        splits = json.loads((data / 'split.json').read_text(encoding='utf-8'))
        real_counts = dict(Counter(r['split'] for r in exported if r['source_kind'] == 'cropped'))
        splits.update(real_deduplicated_population=sum(real_counts.values()), real_split_counts=real_counts)
        write_json(data / 'split.json', splits)
        report = json.loads((data / 'report.json').read_text(encoding='utf-8'))
        report.update(exported_images=len(exported), source_status_counts=dict(Counter(r['status'] for r in before)),
            by_partition={p: dict(Counter(r['source_kind'] for r in exported if r['split'] == p)) for p in ['train','validation','test']},
            charset_coverage={p: dict(Counter(''.join(r['text'] for r in exported if r['split'] == p))) for p in ['train','validation','test']},
            review_amendment='review_exclusions.json', review_excluded_images=len(excluded), user_accepted_review_images=len(accepted))
        write_json(data / 'report.json', report)
        write_json(data / 'review_exclusions.json', receipt)
        with (data / 'README.md').open('a', encoding='utf-8') as stream:
            stream.write('\n## Cập nhật sau duyệt ảnh 2026-10-06\n\nTrong nhóm 39 crop OCR xử lý thử: giữ 5 ảnh được người dùng chấp nhận, loại 34 ảnh còn lại khỏi images, manifest và nhãn TSV. '
                         'Còn 10.763 ảnh: train 9.463, validation 646, test 654. Giữ nguyên phân hoạch và byte ảnh còn lại. '
                         'Bản sao khôi phục nằm ngoài dataset: ' + str(BACKUP) + '. '
                         'review_exclusions.json lưu phạm vi và bằng chứng. 25 ảnh generated liên quan vẫn giữ nguyên; yêu cầu chỉ áp dụng cho 39 crop đang duyệt.\n')
        # Refresh checksums before independently validating the complete package.
        write_json(data / 'checksums.json', {p.relative_to(data).as_posix(): sha(p) for p in data.rglob('*') if p.is_file() and p.name != 'checksums.json'})
        print('Validating amended OCR export...', flush=True)
        result = validate(data)
        write_json(data / 'validation.json', result)
        write_json(data / 'checksums.json', {p.relative_to(data).as_posix(): sha(p) for p in data.rglob('*') if p.is_file() and p.name != 'checksums.json'})
        contract_path = DELIVERY / 'execution-contract.json'
        contract = json.loads(contract_path.read_text(encoding='utf-8'))
        contract['datasets']['ocr']['root'] = str(data)
        for name, ref in contract['datasets']['ocr']['files'].items():
            ref.update(path=str(data / name), sha256=sha(data / name))
        contract['ocr_review_amendment'] = dict(path=str(data / 'review_exclusions.json'), sha256=sha(data / 'review_exclusions.json'),
            accepted=5, excluded=34, prior_contract=str(BACKUP / 'review_evidence/execution-contract.json'))
        write_json(contract_path, contract)
        delivery_hashes = DELIVERY / 'delivery-checksums.json'
        if delivery_hashes.exists():
            current = json.loads(delivery_hashes.read_text(encoding='utf-8'))
            current['execution-contract.json'] = sha(contract_path)
            write_json(delivery_hashes, current)
        print(json.dumps(dict(status='PASS', active_root=str(data), backup_root=str(BACKUP),
            accepted=5, excluded=34, images_remaining=len(exported), by_partition=report['by_partition'], validation=result), ensure_ascii=False), flush=True)
    except BaseException:
        for source, destination in reversed(moved):
            if destination.exists():
                shutil.move(str(destination), str(source))
        for path in metadata:
            shutil.copy2(BACKUP / 'dataset_metadata' / path.relative_to(data), path)
        for path in new_files:
            if path.exists():
                path.unlink()
        for name in ['execution-contract.json', 'delivery-checksums.json']:
            if (BACKUP / 'review_evidence' / name).exists():
                shutil.copy2(BACKUP / 'review_evidence' / name, DELIVERY / name)
        raise


if __name__ == '__main__':
    apply()
