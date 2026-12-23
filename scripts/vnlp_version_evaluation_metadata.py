"""Publish a metadata-only layout amendment; never read dataset image/label bytes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SNAPSHOT = 'ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43'
BASE = Path('D:/TLCN/derived/vnlp-yolo')
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = BASE / (SNAPSHOT + '-evaluation-metadata-v1')
ACCEPTED = 'accepted_for_next_stage'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    require(bool(rows), 'Empty output table')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def unique(rows: list[dict], column: str) -> dict[str, dict]:
    result = {r[column]: r for r in rows}
    require(len(result) == len(rows), 'Duplicate key: ' + column)
    return result


def normalized_path(path: str) -> str:
    return path.replace('\\', '/')


def apply_layout_review(baseline: list[dict], review: list[dict],
                        metadata: dict[str, dict], assignments: dict[str, dict],
                        snapshot: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Return independent copies, applied changes and excluded review records."""
    current = unique(baseline, 'image_id')
    unique(review, 'image_id')
    require(all(r['partition'] in ('train', 'validation') for r in baseline),
            'Test rows cannot enter the train/validation metadata amendment')
    result = {k: dict(v) for k, v in current.items()}
    changes, excluded = [], []
    for row in review:
        image_id = row['image_id']
        require(row['snapshot_id'] == snapshot, 'Review snapshot mismatch')
        require(image_id in metadata, 'Review image ID missing from S4')
        m = metadata[image_id]
        require(m['source_sha256'] == row['source_sha256'], 'Review source SHA mismatch')
        require(m['include_status'] == row['include_status'], 'Review inclusion state mismatch')
        require(row['human_signoff'] == 'not_obtained', 'Unexpected human signoff claim')
        require(row['observed_layout'] in ('mot_hang', 'hai_hang'), 'Invalid observed layout')
        if m['include_status'] != ACCEPTED:
            require(image_id not in assignments and image_id not in current,
                    'Excluded image is present in the split')
            excluded.append({'sample_id': row['sample_id'], 'image_id': image_id,
                             'reason': 'excluded_source_record_not_reintroduced'})
            continue
        require(image_id in assignments, 'Accepted review image missing from split')
        assignment = assignments[image_id]
        require(assignment['partition'] in ('train', 'validation'),
                'Test correction is forbidden in this amendment')
        require(image_id in current, 'Accepted review image missing from train/validation slices')
        old = current[image_id]
        require(old['partition'] == assignment['partition'] == row['partition'],
                'Review partition mismatch')
        require(old['group_id'] == assignment['group_id'], 'Review group mismatch')
        require(old['layout'] == row['historical_layout'], 'Baseline layout differs from review')
        require(old['layout'] != row['observed_layout'], 'Review does not change layout')
        result[image_id]['layout'] = row['observed_layout']
        changes.append({'sample_id': row['sample_id'], 'image_id': image_id,
                        'source_sha256': row['source_sha256'], 'group_id': old['group_id'],
                        'partition': old['partition'], 'old_layout': old['layout'],
                        'new_layout': row['observed_layout'], 'reviewer': row['reviewer'],
                        'review_date_local': row['review_date_local'],
                        'assessment_basis': row['assessment_basis'],
                        'human_signoff': False})
    return [result[r['image_id']] for r in baseline], changes, excluded


def summarize(rows: list[dict], fields: tuple[str, ...], minimum_groups: int) -> list[dict]:
    cells = defaultdict(list)
    for row in rows:
        for field in fields:
            cells[row['partition'], field, row[field]].append(row['group_id'])
    return [{'partition': p, 'slice': field, 'value': value, 'images': len(groups),
             'groups': len(set(groups)),
             'count_support': 'sufficient_by_inherited_group_count_policy' if len(set(groups)) >= minimum_groups else 'descriptive_only',
             'claim_scope': 'descriptive_only_no_independent_human_layout_signoff' if field.startswith('layout') else 'parent_protocol_rules_unchanged'}
            for (p, field, value), groups in sorted(cells.items())]


def publish(output: Path) -> dict:
    output = output.resolve()
    require(output.parent == BASE.resolve(), 'Output must be a new sibling VNLP artifact')
    require(not output.exists(), 'Refusing to overwrite an existing artifact')
    require(output.name.startswith(SNAPSHOT + '-evaluation-metadata-'), 'Invalid output version name')
    split = BASE / (SNAPSHOT + '-split-v1')
    s4 = BASE / (SNAPSHOT + '-s4-v4')
    s8 = BASE / (SNAPSHOT + '-s8-v7')
    s1 = BASE / SNAPSHOT
    audit = Path('D:/TLCN/detection/audit/_raw_report')
    paths = {
        'parent_slices': split / 'benchmark_dataset/slices.csv',
        'master_split': split / 'master_split.csv',
        'parent_protocol': split / 'execution_protocol.json',
        'split_checks': split / 'checks.json',
        'split_validation': split / 'validation.json',
        's4_metadata': s4 / 'normalized_metadata.csv',
        's4_checks': s4 / 'checks.json',
        's8_checks': s8 / 'checks.json',
        's8_protocol': s8 / 'benchmark/protocol.json',
        'source_snapshot': s1 / 'source_snapshot.json',
        'source_files': s1 / 'source_files.csv',
        'inventory': audit / 'inventory.csv',
        'historical_review': audit / 'manual_review_results.csv',
        'historical_review_code': audit / 'audit_vnlp.py',
        'review_addendum': PROJECT / 'docs/vnlp_layout_review_addendum_2026-10-03.csv',
        'review_verification': PROJECT / 'docs/_vnlp_targeted_review_2026-10-03/verification.json',
        'review_observations': PROJECT / 'docs/vnlp_targeted_quality_review_2026-10-03.json',
        'script': Path(__file__).resolve(),
    }
    inputs = {name: {'path': path.as_posix(), 'sha256': sha(path)} for name, path in paths.items()}
    checks = load_json(paths['split_checks'])
    require(checks['status'] == 'PASS' and checks['test_sealed'] is True,
            'Frozen split checks did not pass')
    for name, relative in [('parent_slices', 'benchmark_dataset/slices.csv'),
                           ('master_split','master_split.csv'), ('parent_protocol','execution_protocol.json'),
                           ('split_validation','validation.json')]:
        require(inputs[name]['sha256'] == checks['output_sha256'][relative], 'Split artifact hash mismatch: '+name)
    sc = load_json(paths['s4_checks'])
    require(sc['status'] == 'PASS' and sc['snapshot_id'] == SNAPSHOT, 'S4 check mismatch')
    require(inputs['s4_metadata']['sha256'] == sc['output_sha256']['normalized_metadata.csv'], 'S4 metadata hash mismatch')
    s8c = load_json(paths['s8_checks'])
    require(inputs['s8_protocol']['sha256'] == s8c['output_sha256']['benchmark/protocol.json'], 'S8 protocol hash mismatch')
    snap = load_json(paths['source_snapshot'])
    require(snap['snapshot_id'] == SNAPSHOT, 'S1 snapshot ID mismatch')
    require(inputs['source_files']['sha256'] == snap['source_files_csv_sha256'], 'S1 manifest hash mismatch')
    require(inputs['inventory']['sha256'] == snap['audit_csv_sha256'], 'Frozen inventory hash mismatch')
    prior = load_json(paths['review_verification'])
    require(inputs['review_addendum']['sha256'] == prior['output_hashes'][paths['review_addendum'].name],
            'Review addendum differs from verified review')
    require(inputs['review_observations']['sha256'] == prior['output_hashes'][paths['review_observations'].name],
            'Review observations differ from verified review')

    baseline = read_csv(paths['parent_slices'])
    assignments = unique(read_csv(paths['master_split']), 'image_id')
    metadata = unique(read_csv(paths['s4_metadata']), 'image_id')
    source = unique(read_csv(paths['source_files']), 'relative_path')
    inventory = unique(read_csv(paths['inventory']), 'relative_path')
    historical = unique(read_csv(paths['historical_review']), 'relative_path')
    source = {normalized_path(k):v for k,v in source.items()}
    inventory = {normalized_path(k):v for k,v in inventory.items()}
    historical = {normalized_path(k):v for k,v in historical.items()}
    accepted = {k for k,m in metadata.items() if m['include_status'] == ACCEPTED}
    require(set(assignments) == accepted and len(accepted) == 37229, 'Accepted population changed')
    expected_trainval = {k for k,m in assignments.items() if m['partition'] in ('train','validation')}
    require(set(unique(baseline,'image_id')) == expected_trainval and len(baseline) == 33507,
            'Train/validation population changed')
    require(Counter(r['partition'] for r in assignments.values()) == Counter(train=29784,validation=3723,test=3722),
            'Frozen partition sizes changed')
    for row in baseline:
        image_id = row['image_id']
        m, assignment = metadata[image_id], assignments[image_id]
        path = normalized_path(m['relative_path'])
        require(row['group_id'] == assignment['group_id'] and row['partition'] == assignment['partition'],
                'Slice membership differs from master split')
        require(m['snapshot_id'] == SNAPSHOT and m['source_sha256'] == source[path]['sha256'] == inventory[path]['sha256'],
                'S4/S1/inventory source SHA mismatch')
        old_review = historical.get(path, {})
        historical_layout = old_review.get('plate_layout','unknown') if (
            old_review.get('review_status') == 'da_quan_sat_contact_sheet' and
            'quan_sat_anh_toan_canh_va_crop_bbox' in old_review.get('assessment_basis','')) else 'unknown'
        if historical_layout not in ('mot_hang','hai_hang'):
            historical_layout = 'unknown'
        require(row['layout'] == historical_layout, 'Baseline layout no longer matches frozen audit')
    review = read_csv(paths['review_addendum'])
    observation_records = unique(load_json(paths['review_observations'])['records'], 'image_id')
    for row in review:
        observed = observation_records[row['image_id']]
        for field in ('sample_id','image_id','source_sha256','observed_layout','human_signoff','assessment_basis'):
            require(row[field] == observed[field], 'Review CSV/JSON disagreement: ' + field)
    revised, changes, excluded = apply_layout_review(baseline, review, metadata, assignments, SNAPSHOT)
    require(len(changes) == 5 and len(excluded) == 2, 'Expected five accepted corrections and two excluded observations')
    require(Counter(r['partition'] for r in changes) == Counter(train=4,validation=1), 'Correction partition counts changed')
    require(all(c['old_layout'] == 'hai_hang' and c['new_layout'] == 'mot_hang' for c in changes), 'Unexpected layout amendment')
    changed = {r['image_id']:r for r in changes}
    provenance_rows = []
    for old, new in zip(baseline,revised):
        require({k:v for k,v in old.items() if k != 'layout'} == {k:v for k,v in new.items() if k != 'layout'},
                'Non-layout slice field changed')
        amendment = changed.get(new['image_id'])
        known = new['layout'] != 'unknown'
        provenance_rows.append({'image_id':new['image_id'], 'group_id':new['group_id'],
            'partition':new['partition'], 'snapshot_id':SNAPSHOT,
            'source_sha256':metadata[new['image_id']]['source_sha256'],
            'baseline_layout':old['layout'], 'effective_layout':new['layout'],
            'layout_evidence': 'ai_native_frame_and_bbox_crop' if amendment else ('historical_audit_heuristic' if known else 'unverified'),
            'sample_id':amendment['sample_id'] if amendment else '',
            'reviewer':amendment['reviewer'] if amendment else '',
            'review_date_local':amendment['review_date_local'] if amendment else '',
            'human_signoff':'not_obtained',
            'claim_scope':'descriptive_only_no_independent_human_layout_signoff'})
    parent = load_json(paths['parent_protocol'])
    minimum = int(parent['slices']['minimum_support'])
    require(minimum == 20, 'Inherited support policy changed; review explicitly')
    support = summarize(revised, ('folder','prefix','plate_validation_status','layout','brightness','small_q25'),minimum)
    provenance_support = summarize(provenance_rows, ('layout_evidence',),minimum)
    summary = {'schema_version':'vnlp-evaluation-metadata/1','snapshot_id':SNAPSHOT,
        'status':'PASS_METADATA_ONLY','rows':len(revised), 'layout_changes':len(changes),
        'excluded_review_records_not_reintroduced':len(excluded),
        'partition_counts':dict(Counter(r['partition'] for r in revised)),
        'layout_before':{p:dict(Counter(r['layout'] for r in baseline if r['partition']==p)) for p in ('train','validation')},
        'layout_after':{p:dict(Counter(r['layout'] for r in revised if r['partition']==p)) for p in ('train','validation')},
        'layout_evidence_counts':dict(Counter(r['layout_evidence'] for r in provenance_rows)),
        'test_corrections':0,'image_label_bytes_read':0,'source_image_decode_count':0,
        'non_layout_fields_unchanged':True,'master_split_unchanged':True,
        'human_signoff_claimed':False,'training_executed':False,
        'runtime_readiness':'not_checked_by_this_metadata_task'}
    stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'-',dir=output.parent))
    try:
        write_csv(stage/'evaluation_slices.csv',revised)
        write_csv(stage/'layout_provenance.csv',provenance_rows)
        write_csv(stage/'slice_support.csv',support+provenance_support)
        write_json(stage/'changes.json',{'applied_to_this_version_only':changes,'excluded_review_records':excluded})
        write_json(stage/'validation.json',summary)
        shutil.copyfile(paths['review_addendum'],stage/'review_addendum.csv')
        shutil.copyfile(paths['script'],stage/'builder_source.py')
        protocol = {'schema_version':'vnlp-evaluation-protocol-amendment/1',
            'version':output.name,'created_date_local':'2026-10-04', 'timezone':'Asia/Saigon',
            'snapshot_id':SNAPSHOT,'status':'metadata_ready_benchmark_not_started',
            'parent_execution_protocol':inputs['parent_protocol'],
            'master_split':inputs['master_split'],
            'effective_train_validation_slices':{'path':(output/'evaluation_slices.csv').as_posix(), 'sha256':sha(stage/'evaluation_slices.csv')},
            'layout_provenance':{'path':(output/'layout_provenance.csv').as_posix(),'sha256':sha(stage/'layout_provenance.csv')},
            'scope':'Override five train/validation layout values only; preserve all other slice fields, image/label payloads, accepted membership, groups and partitions.',
            'test_policy':'No holdout file or pixel read in this task; keep parent test slices, seal and payload unchanged. This amendment applies only to train/validation.',
            'layout_claim_policy':'Historical known labels remain explicitly heuristic; five corrected labels are AI visual observations. All layout performance comparisons are descriptive only without independent human layout signoff; group count alone does not establish semantic validity.',
            'minimum_group_count':minimum,'support_policy_source':'parent_execution_protocol.slices.minimum_support',
            'non_layout_evaluation_rules':'Use the hash-bound parent protocol unchanged for non-layout rules.',
            'execution_authorization':'This artifact authorizes no training, preprocessing, test access or model promotion. Existing execution approvals bind their original artifacts; they are not copied or renewed here.',
            'results':None,'runtime_configuration_verified':False}
        write_json(stage/'evaluation_protocol.json',protocol)
        write_json(stage/'provenance.json',{'inputs':inputs,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'client_date_local':'2026-10-04','timezone':'Asia/Saigon',
            'user_request':'làm giúp tôi đi', 'request_scope':'Apply the previously proposed step 1: publish a metadata-only layout correction version.',
            'read_scope':'CSV/JSON/source-code metadata only. No image, YOLO label, holdout slices or archive payload read.',
            'limitation':'Full current source/dataset integrity has not been revalidated. Previous S7 and split validations are inherited historical evidence.'})
        (stage/'README.md').write_text(
            '# VNLP — phiên bản metadata đánh giá v1\n\n'
            'Ngày tạo: 04/10/2026 (Asia/Saigon). Chỉ sửa metadata layout; không xuất lại dataset.\n\n'
            '`evaluation_slices.csv` giữ schema của bảng train/validation cũ: 33.507 hàng; đổi 5 layout hai hàng → một hàng. '
            '`layout_provenance.csv` chỉ rõ nguồn heuristic/AI/chưa xác minh. Không có human signoff mới.\n\n'
            '`evaluation_protocol.json` ràng buộc protocol cha bằng SHA-256 và chỉ định bảng mới. '
            'Khi tích hợp evaluator, join theo image_id/group_id và kiểm SHA; đọc cả provenance. '
            'Các so sánh theo layout chỉ mô tả, chưa dùng làm guardrail suy luận đã xác minh. '
            'Bản này chưa được tự động nạp vào loader/evaluator hiện hữu.\n\n'
            'Giữ nguyên S4, S6, S7, S8, split-v1, ảnh, bbox, nhãn YOLO và test. '
            'Hai record reviewer-rejected trong phụ lục chỉ lưu để truy xuất, không thêm vào bảng. '
            'Không chạy preprocessing, train, decode hoặc rehash ảnh/nhãn.\n\n'
            'Rollback: chọn lại bảng slices.csv cùng protocol cha của split-v1; không cần sửa ảnh hoặc chia lại split.\n',encoding='utf-8')
        require(read_csv(stage/'evaluation_slices.csv') == revised, 'Slice read-back mismatch')
        for name,path in paths.items():
            require(sha(path) == inputs[name]['sha256'],'Input changed during build: '+name)
        output_hashes = {p.name:sha(p) for p in stage.iterdir() if p.is_file()}
        write_json(stage/'checks.json',{'status':'PASS_METADATA_ONLY','snapshot_id':SNAPSHOT,
             'output_sha256':output_hashes,'inputs_unchanged':True, **summary})
        require(not output.exists(),'Output appeared during build')
        stage.rename(output)
    except Exception:
        # Keep failed staging and diagnostic inputs reviewable; never mutate published artifacts.
        raise
    return {'output':output.as_posix(),**summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(publish(args.output),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
