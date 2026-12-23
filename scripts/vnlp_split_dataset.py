"""Materialize the authorized deterministic S5 group split; never train."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from scripts.vnlp_build_manifest import require, sha_file
from scripts.vnlp_preregister_benchmark import BASE, SNAPSHOT, check_file, load
from scripts.vnlp_snapshot import assert_no_reparse_components, write_json, relative_path

PARTITIONS = ('train', 'validation', 'test')
RATIOS = (Fraction(8, 10), Fraction(1, 10), Fraction(1, 10))
SEED = 20260923
APPROVED = BASE / f'{SNAPSHOT}-s8-v7'
OUTPUT = BASE / f'{SNAPSHOT}-split-v1'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def assign_groups(rows, seed=SEED):
    groups = defaultdict(list)
    ids = set()
    for r in rows:
        require(r['image_id'] not in ids, 'DUPLICATE_ID', r['image_id'])
        ids.add(r['image_id'])
        groups[r['group_id']].append(r['image_id'])
    targets = [len(rows) * ratio for ratio in RATIOS]
    counts = [0, 0, 0]
    assignment = {}
    ordered = sorted(groups, key=lambda g: (hashlib.sha256(f'{seed}\0{g}'.encode()).digest(), g))
    for group in ordered:
        # Integer/rational arithmetic avoids float-dependent tie changes.
        index = max(range(3), key=lambda i: targets[i] - counts[i])
        counts[index] += len(groups[group])
        assignment[group] = PARTITIONS[index]
    return assignment


def validate_partition(rows, full_map, assignment, edges, tolerance=Fraction(1, 100)):
    seen = set()
    counts = Counter()
    content_split = {}
    for r in rows:
        iid, gid = r['image_id'], r['group_id']
        require(iid not in seen, 'DUPLICATE_ID', iid)
        seen.add(iid)
        require(full_map[iid]['group_id'] == gid, 'GROUP_CHANGED', iid)
        partition = assignment[gid]
        require(partition in PARTITIONS, 'PARTITION_INVALID', partition)
        counts[partition] += 1
        digest = r.get('image_sha256')
        if digest:
            require(content_split.setdefault(digest, partition) == partition, 'EXACT_CONTENT_LEAKAGE', iid)
    retained = Counter()
    for edge in edges:
        if edge['union'] != 'yes':
            continue
        ga = full_map[edge['image_id_a']]['group_id']
        gb = full_map[edge['image_id_b']]['group_id']
        # Check excluded-node bridges in the full graph too, not a rebuilt accepted-only graph.
        require(ga == gb, 'RETAINED_EDGE_CROSSES_GROUPS', edge['edge_type'])
        retained[edge['edge_type']] += 1
    require(set(assignment) == {r['group_id'] for r in rows}, 'GROUP_UNION', 'Assignment population')
    for partition, ratio in zip(PARTITIONS, RATIOS):
        require(counts[partition] > 0, 'EMPTY_PARTITION', partition)
        require(abs(Fraction(counts[partition], len(rows)) - ratio) <= tolerance, 'RATIO_IMBALANCE', partition)
    return {'images': dict(counts), 'groups': dict(Counter(assignment.values())),
            'ratios': {p: counts[p]/len(rows) for p in PARTITIONS},
            'retained_full_graph_edges_checked': dict(retained),
            'cross_partition_image_ids': 0, 'cross_partition_groups': 0, 'cross_partition_exact_content': 0}


def copy_verified(source, destination, digest):
    assert_no_reparse_components(source)
    before = source.stat()
    h = hashlib.sha256()
    with source.open('rb') as src, destination.open('xb') as dst:
        for chunk in iter(lambda: src.read(1024*1024), b''):
            dst.write(chunk)
            h.update(chunk)
    after = source.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino), 'SOURCE_CHANGED', str(source))
    require(h.hexdigest() == digest, 'BYTE_HASH_MISMATCH', str(source))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-staging',type=Path)
    args=parser.parse_args()
    assert_no_reparse_components(OUTPUT)
    require(not OUTPUT.exists(), 'OUTPUT_EXISTS', str(OUTPUT))
    inputs = [check_file(APPROVED/'checks.json'), check_file(Path(__file__).resolve())]
    prior = load(APPROVED/'checks.json')
    require(prior['gates']['G20'] == 'PASS' and prior['g19_plan'] == 'PASS', 'APPROVAL_GATE', 'G19/G20')
    for name, digest in prior['output_sha256'].items():
        relative_path(name)
        inputs.append(check_file(APPROVED/name, digest))
    protocol = load(APPROVED/'benchmark/protocol.json')
    approval = load(APPROVED/'approval_record.json')
    binding = protocol['dataset']
    require(approval['protocol_sha256'] == sha_file(APPROVED/'benchmark/protocol.json'), 'APPROVAL_BINDING', 'protocol')
    require('future_group_based_split_using_frozen_S5_groups' in approval['authorized_actions'], 'AUTHORIZATION', 'group split')
    for field, digest in [('export_manifest', 'dataset_sha256'), ('group_map', 'group_map_sha256'), ('graph_policy', 'group_policy_sha256')]:
        require(approval[digest] == binding[digest], 'APPROVAL_BINDING', digest)
        inputs.append(check_file(Path(binding[field]), binding[digest]))
    s5 = Path(binding['group_map']).parent
    s5checks = load(s5/'checks.json')
    evidence = load(APPROVED/'evidence_s1_s7.json')
    pinned = {entry['path']: entry['sha256'] for entry in evidence['verified_inputs']}
    inputs.append(check_file(s5/'checks.json', next(x['sha256'] for x in evidence['gate_sources'] if x['role']=='s5/checks.json')))
    edge_path = s5/'leakage_edges.csv'
    inputs.append(check_file(edge_path, s5checks['output_sha256']['leakage_edges.csv']))
    metadata_path = BASE/f'{SNAPSHOT}-s4-v4/normalized_metadata.csv'
    audit_root = Path('D:/TLCN/detection/audit/_raw_report')
    for path in (metadata_path, audit_root/'inventory.csv', audit_root/'manual_review_results.csv'):
        inputs.append(check_file(path, pinned[path.as_posix()]))
    exported = read_rows(Path(binding['export_manifest']))
    accepted = read_rows(APPROVED/'benchmark/accepted_ids.csv')
    require({(r['image_id'],r['group_id']) for r in exported} == {(r['image_id'],r['group_id']) for r in accepted}, 'ACCEPTED_POPULATION', 'S6 vs S8')
    require(len(exported) == binding['accepted_count'] == 37229, 'COUNT', 'Accepted')
    full_map = {r['image_id']:r for r in read_rows(Path(binding['group_map']))}
    assignment = assign_groups(exported)
    report = validate_partition(exported, full_map, assignment, read_rows(edge_path))
    # Independent ordering check prevents dependence on manifest row order.
    require(assignment == assign_groups(list(reversed(exported))), 'DETERMINISM', 'Reversed input')
    estimated_bytes = sum(int(r['image_bytes']) + 200 for r in exported)
    require(shutil.disk_usage(BASE).free > estimated_bytes * 2 + 1024**3, 'DISK_SPACE', 'Copies plus trainval archive')
    if args.resume_staging:
        stage=args.resume_staging.resolve(strict=True)
        require(stage.parent==BASE.resolve() and stage.name.startswith(f'.{OUTPUT.name}-'),'RESUME_PATH',str(stage))
        assert_no_reparse_components(stage)
        require((stage/'master_split.csv').is_file() and not (stage/'checks.json').exists() and not (stage/'holdout/seal.json').exists(),'RESUME_STATE','Only copied, unsealed staging may resume')
        inputs.append({'path':(stage/'master_split.csv').as_posix(),'sha256':sha_file(stage/'master_split.csv'),'role':'interrupted_staging_master'})
    else:
        stage = Path(tempfile.mkdtemp(prefix=f'.{OUTPUT.name}-', dir=BASE))
    now = datetime.now(timezone.utc).isoformat()
    for partition in PARTITIONS:
        root = stage/('holdout' if partition=='test' else 'benchmark_dataset')
        for kind in ('images','labels'):
            (root/kind/partition).mkdir(parents=True,exist_ok=True)
    master = []
    source_root = Path(binding['dataset_root'])
    for row in sorted(exported,key=lambda r:r['image_id']):
        iid = row['image_id']
        require(len(iid)==64 and all(c in '0123456789abcdef' for c in iid), 'IMAGE_ID', iid)
        partition = assignment[row['group_id']]
        root = 'holdout' if partition=='test' else 'benchmark_dataset'
        image_rel = relative_path(row['image'])
        label_rel = relative_path(row['label'])
        require(Path(image_rel).stem==Path(label_rel).stem==iid, 'FILENAME_ID', iid)
        master.append(dict(image_id=iid,group_id=row['group_id'],partition=partition,
            image=f'{root}/images/{partition}/{Path(image_rel).name}',label=f'{root}/labels/{partition}/{iid}.txt',
            image_sha256=row['image_sha256'],label_sha256=row['label_sha256'],
            source_image=image_rel,source_label=label_rel))
    print(json.dumps({'phase':'assignment_validated','counts':report,'staging':stage.as_posix()}),flush=True)

    def copy_pair(row):
        copy_verified(source_root/row['source_image'],stage/row['image'],row['image_sha256'])
        copy_verified(source_root/row['source_label'],stage/row['label'],row['label_sha256'])
    if args.resume_staging:
        require(read_rows(stage/'master_split.csv')==master,'RESUME_ASSIGNMENT','Must match the exact authorized deterministic split')
        for r in master:
            for key in ('image','label'):
                assert_no_reparse_components(stage/r[key])
                require((stage/r[key]).is_file(),'RESUME_MISSING_PAYLOAD',r[key])
        print(json.dumps({'phase':'resume_existing_copies','images':len(master),'verification':'All output bytes will be reverified'}),flush=True)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for done,_ in enumerate(pool.map(copy_pair,master),1):
                if done % 3000 == 0 or done==len(master):
                    print(json.dumps({'phase':'copy_hash_verified','images':done,'total':len(master)}),flush=True)
    write_rows(stage/'master_split.csv',master)
    for partition in PARTITIONS:
        root = stage/('holdout' if partition=='test' else 'benchmark_dataset')
        records = [{k:v for k,v in r.items() if not k.startswith('source_')} for r in master if r['partition']==partition]
        for record in records:
            record['image']=record['image'].split('/',1)[1]
            record['label']=record['label'].split('/',1)[1]
        write_rows(root/f'{partition}_manifest.csv',records)
    (stage/'benchmark_dataset/data.yaml').write_text('train: images/train\nval: images/validation\nnames:\n  0: plate\n',encoding='utf-8')
    # Freeze metadata-only slice membership, including visually verified layouts.
    md={r['image_id']:r for r in read_rows(metadata_path)}
    inventory={r['relative_path']:r for r in read_rows(audit_root/'inventory.csv')}
    review={r['relative_path']:r for r in read_rows(audit_root/'manual_review_results.csv')}
    slice_rows=[]
    for r in read_rows(APPROVED/'benchmark/slice_manifest.csv'):
        m=md[r['image_id']]
        require(inventory[m['relative_path']]['sha256']==m['source_sha256'],'INVENTORY_JOIN',r['image_id'])
        v=review.get(m['relative_path'],{})
        layout=v.get('plate_layout','unknown') if v.get('review_status')=='da_quan_sat_contact_sheet' and 'quan_sat_anh_toan_canh_va_crop_bbox' in v.get('assessment_basis','') else 'unknown'
        if layout not in ('mot_hang','hai_hang'): layout='unknown'
        plate=m['normalized_plate']
        valid=m['plate_validation_status'] in ('structure_valid_unverified','verified') and plate[:2].isdigit()
        r.update(partition=assignment[r['group_id']],folder=m['relative_path'].split('/')[0],
            prefix=('36' if plate.startswith('36') else 'other_36') if valid else 'unknown',
            plate_validation_status=m['plate_validation_status'],layout=layout)
        slice_rows.append(r)
    write_rows(stage/'benchmark_dataset/slices.csv',[r for r in slice_rows if r['partition']!='test'])
    write_rows(stage/'holdout/slices.csv',[r for r in slice_rows if r['partition']=='test'])
    support=defaultdict(list)
    for r in slice_rows:
        for field in ('folder','prefix','plate_validation_status','layout','brightness','small_q25'):
            support[(r['partition'],field,r[field])].append(r['group_id'])
    support_rows=[dict(partition=p,slice=field,value=value,images=len(groups),groups=len(set(groups)),
        inferential_support='sufficient_by_20_group_policy' if len(set(groups))>=20 else 'descriptive_only')
        for (p,field,value),groups in sorted(support.items())]
    write_rows(stage/'slice_support.csv',support_rows)
    report['sparse_slice_cells']=[r for r in support_rows if r['groups']<20]
    # Re-read every copied payload; hashes in this manifest represent actual output bytes.
    payload=[]
    def verify_pair(r):
        records=[]
        for field in ('image','label'):
            path=stage/r[field]
            digest=sha_file(path)
            require(digest==r[f'{field}_sha256'],'OUTPUT_PAYLOAD_HASH',r[field])
            records.append(dict(path=r[field],sha256=digest,bytes=path.stat().st_size,partition=r['partition']))
        return records
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index,records in enumerate(pool.map(verify_pair,master),1):
            payload.extend(records)
            if index%5000==0 or index==len(master):
                print(json.dumps({'phase':'independent_output_verification','images':index}),flush=True)
    write_rows(stage/'payload_checksums.csv',payload)
    verified_hashes={r['path']:r['sha256'] for r in payload}
    def verified_hash(path):
        key=path.relative_to(stage).as_posix()
        return verified_hashes[key] if key in verified_hashes else sha_file(path)
    write_json(stage/'benchmark_dataset/package_policy.json',{
        'allowed_partitions':['train','validation'],'test_included':False,
        'manifest_sha256':{f'{p}_manifest.csv':sha_file(stage/f'benchmark_dataset/{p}_manifest.csv') for p in ('train','validation')},
        'usage':'Only use this directory/archive as benchmark data root. Verify package checksums before use; do not mount the full S6 or holdout directory in the benchmark runtime.'})
    package_root=stage/'benchmark_dataset'
    package_files=sorted(x for x in package_root.rglob('*') if x.is_file())
    package_hashes={x.relative_to(package_root).as_posix():verified_hash(x) for x in package_files}
    write_json(package_root/'package_checksums.json',package_hashes)
    package_files.append(package_root/'package_checksums.json')
    archive=stage/'benchmark_trainval.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for path in package_files:
            z.write(path,path.relative_to(package_root).as_posix())
    # Check actual ZIP members and bytes; testing the planned file list alone is insufficient.
    expected_archive={**package_hashes,'package_checksums.json':sha_file(package_root/'package_checksums.json')}
    test_ids={r['image_id'] for r in master if r['partition']=='test'}
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(expected_archive),'ARCHIVE_MEMBERS','Exact allowlist')
        for name in names:
            relative_path(name)
            require(Path(name).stem not in test_ids and 'test' not in Path(name).parts,'TEST_IN_PACKAGE',name)
            h=hashlib.sha256()
            with z.open(name) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            require(h.hexdigest()==expected_archive[name],'ARCHIVE_HASH',name)
    print(json.dumps({'phase':'trainval_zip_verified','files':len(names),'test_ids_in_archive':0}),flush=True)
    # Holdout seal: separate local artifact, read-only files, frozen hashes, no test in ZIP.
    holdout_files=sorted(x for x in (stage/'holdout').rglob('*') if x.is_file())
    holdout_hashes={x.relative_to(stage/'holdout').as_posix():verified_hash(x) for x in holdout_files}
    write_json(stage/'holdout/seal.json',{'status':'SEALED_FOR_BENCHMARK_WORKFLOW','sealed_at_utc':datetime.now(timezone.utc).isoformat(),
        'custodian':'dataset_owner_user_in_current_chat','files':holdout_hashes,
        'enforcement':['Separate local holdout directory','Read-only attributes on sealed files','Actual trainval ZIP scanned: zero test IDs; exact allowlist and byte hashes verified'],
        'limitation':'Workflow isolation and tamper detection; owner retains source access. Not cryptographic or adversarial OS isolation. Future accesses must be logged; test evaluation requires separate authorization.'})
    for path in [*holdout_files,stage/'holdout/seal.json']:
        path.chmod(stat.S_IREAD)
        require(path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY,'HOLDOUT_READONLY',str(path))
    (stage/'holdout_access.jsonl').write_text(json.dumps({'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'action':'materialize_hash_verify_and_seal','purpose':'authorized_split_integrity','model_evaluation':False})+'\n',encoding='utf-8')
    protocol['split_policy'].update(status='created_and_validated',assignment_status='executed_under_G20',
        master_split_manifest=(OUTPUT/'master_split.csv').as_posix(),master_split_sha256=sha_file(stage/'master_split.csv'),
        internal_validation_manifest=(OUTPUT/'benchmark_dataset/validation_manifest.csv').as_posix(),
        train_manifest_sha256=sha_file(stage/'benchmark_dataset/train_manifest.csv'),
        validation_manifest_sha256=sha_file(stage/'benchmark_dataset/validation_manifest.csv'),
        test_manifest=(OUTPUT/'holdout/test_manifest.csv').as_posix(),test_manifest_sha256=sha_file(stage/'holdout/test_manifest.csv'),
        test_sealed=True,test_seal_record=(OUTPUT/'holdout/seal.json').as_posix(),test_seal_sha256=sha_file(stage/'holdout/seal.json'))
    protocol.update(status='split_completed_benchmark_not_started',protocol_version=OUTPUT.name,
        approved_parent_protocol_sha256=approval['protocol_sha256'])
    protocol['pre_execution_requirements'].update(status='split_and_seal_complete_runtime_pending',
        completed=['G20 authorization','Whole-group split and disjointness validation','Frozen split manifests and local holdout seal'],
        items=['Implement loader/evaluator adapters and pass golden fixtures',
               'Verify actual A100, memory, full dependency lock and common AMP/batch settings',
               'Measure feasibility within the selected budget before scored runs'])
    protocol['preregistration']['activation']='Authorized group split is complete and test is sealed by workflow isolation. Runtime and adapter checks are still pending; no benchmark or training has run.'
    write_json(stage/'execution_protocol.json',protocol)
    report.update(status='PASS',accepted_images=len(master),accepted_groups=len(assignment),
        image_payloads_verified=len(master),label_payloads_verified=len(master),zip_members_verified=len(names),
        test_ids_in_zip=0,test_sealed=True,training_runs=0,source_image_bytes_modified=False,
        guarantee='Dataset and label payload hashes match frozen S6; full S5 groups kept intact including excluded-node bridges')
    write_json(stage/'validation.json',report)
    write_json(stage/'provenance.json',{'created_at_utc':now,'inputs':inputs,'seed':SEED,
        'approved_protocol_sha256':approval['protocol_sha256'],'approval_record_sha256':sha_file(APPROVED/'approval_record.json'),
        'code_sha256':sha_file(Path(__file__)),'graph_recomputed':False,'split_seed_retries':0})
    shutil.copyfile(Path(__file__),stage/'split_source.py')
    shutil.copyfile(APPROVED/'approval_record.json',stage/'g20_approval.json')
    (stage/'README.md').write_text(f'''# VNLP — split đã tạo và kiểm tra

| Tập | Ảnh | Nhóm S5 |
|---|---:|---:|
| Train | {report['images']['train']} | {report['groups']['train']} |
| Validation | {report['images']['validation']} | {report['groups']['validation']} |
| Test | {report['images']['test']} | {report['groups']['test']} |

Seed 20260923, tỷ lệ mục tiêu 80/10/10, chia nguyên group S5. Không có ID, group hay nội dung ảnh trùng giữa các tập. Đã xác minh mã hash toàn bộ {len(master):,} ảnh và nhãn sau sao chép so với S6.

- `benchmark_dataset/`: chỉ train và validation; `data.yaml` không có khóa test.
- `benchmark_trainval.zip`: gói để đưa lên Colab, đã kiểm nội dung và mã hash, không chứa ảnh/nhãn/ID test.
- `holdout/`: tập test giữ tại máy, file read-only, có `seal.json` ghi hash. Đây là khóa theo quy trình, không phải mã hóa hoặc ngăn chủ sở hữu truy cập dữ liệu gốc.
- `master_split.csv`, `payload_checksums.csv`, `slice_support.csv`: phân bổ, hash và thống kê nhóm đánh giá.
- `execution_protocol.json`: gắn các manifest và bản ghi khóa test vào kế hoạch đã duyệt.

Chưa train hoặc đánh giá model. Chỉ mang gói train/validation lên runtime thử nghiệm, không mang thư mục gốc hay holdout. Trước benchmark còn cần adapter xử lý ảnh và kiểm tra runtime A100. Nhóm ít hơn 20 group chỉ có thống kê mô tả; không đổi split để tăng điểm hay sửa tỷ lệ nhóm.
''',encoding='utf-8')
    # Payload hashes are stored separately to keep the top-level integrity record compact.
    non_payload=[x for x in stage.rglob('*') if x.is_file() and 'images' not in x.relative_to(stage).parts and 'labels' not in x.relative_to(stage).parts]
    write_json(stage/'checks.json',{'status':'PASS','split_created':True,'test_sealed':True,'training_runs':0,
        'payload_manifest':'payload_checksums.csv','output_sha256':{x.relative_to(stage).as_posix():sha_file(x) for x in sorted(non_payload)}})
    require(sha_file(stage/'master_split.csv')==protocol['split_policy']['master_split_sha256'],'MASTER_BINDING','hash')
    require(not OUTPUT.exists(),'OUTPUT_EXISTS',str(OUTPUT))
    stage.rename(OUTPUT)
    print(json.dumps({'phase':'completed','output':OUTPUT.as_posix(),'counts':report['images'],'groups':report['groups'],'test_sealed':True,'training_runs':0}),flush=True)


if __name__=='__main__':
    main()
