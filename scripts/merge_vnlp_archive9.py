"""Create versioned VNLP + eligible archive9 training cohort; external frozen test."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv,hashlib,json,shutil

SNAP='ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43'
VNLP=Path(r'D:\TLCN\derived\vnlp-yolo')/(SNAP+'-processing-20261005-v001')
A9=Path(r'D:\TLCN\derived\archive9-yolo\20261007-v001')
OUT=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
ART=Path('artifacts/vnlp-archive9-merge-20261007-v001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvout(p,rs):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def classify(addons,nearest,pending,basehashes):
    # Risk at an excluded or validation node still blocks its whole inherited group.
    risk={r['group_id'] for r in nearest if min(r['min_validation'],r['min_test'])<=12}
    decisions=[]
    for r in addons:
        if r['partition']!='train':continue
        reasons=[]
        if r['group_id'] in risk:reasons.append('whole_group_pending_cross_source_eval_phash_le12_review')
        if r['image_id'] in pending:reasons.append('pending_archive9_semantic_review')
        if r['image_sha256'] in basehashes:reasons.append('byte_duplicate_of_vnlp')
        decisions.append(dict(image_id=r['image_id'],origin_group_id=r['group_id'],family=r['family'],source_image=r['source_image'],
                              image_sha256=r['image_sha256'],status='withheld' if reasons else 'added_train',reason=';'.join(reasons)))
    return decisions,risk
def main():
    assert not OUT.exists(),'IMMUTABLE_OUTPUT_EXISTS'
    stage=OUT.with_name('.'+OUT.name+'.staging');assert not stage.exists()
    oldcontract=json.loads(Path('artifacts/dataset-processing-20261005-v001/execution-contract.json').read_text(encoding='utf-8'))
    for d in oldcontract['datasets'].values():
        for f in d['files'].values():assert sha(Path(f['path']))==f['sha256'],'OLD_DATASET_METADATA_DRIFT'
    a9delivery=json.loads(Path('artifacts/archive9-processing-20261007-v001/delivery-validation.json').read_text())
    assert sha(A9/'checksums.json')==a9delivery['checksums_sha256'] and sha(A9/'master_split.csv')==a9delivery['master_sha256']
    a9checks=json.loads((A9/'checksums.json').read_text())
    for rel,digest in a9checks.items():assert sha(A9/rel)==digest,'ARCHIVE9_PACKAGE_DRIFT'
    base=rows(VNLP/'master_split.csv');addons=rows(A9/'master_split.csv')
    allsource=rows(A9/'source_records.csv');near=json.loads((ART/'nearest-phash.json').read_text())
    features=json.loads((ART/'archive9-phash-index.json').read_text())
    assert len(near)==len(allsource)==5017 and {r['image_id'] for r in near}=={r['image_id'] for r in allsource}
    bysource={r['image_id']:r for r in allsource}
    assert all(f['image_sha256']==bysource[f['image_id']]['image_sha256'] and f['group_id']==bysource[f['image_id']]['group_id'] for f in features)
    pending={r['image_id'] for name in ('semantic-review-queue.csv','duplicate-representative-review.csv') for r in rows(A9/name)}
    decisions,risk=classify(addons,near,pending,{r['image_sha256'] for r in base})
    accept={r['image_id'] for r in decisions if r['status']=='added_train'}
    assert accept and len(accept)==len(set(accept))
    assert not accept & {r['image_id'] for r in addons if r['partition']!='train'}
    contract=dict(schema='vnlp-archive9-merge/1',version='20261007-v001',output=str(OUT),
        vnlp_root=str(VNLP),vnlp_master_sha256=sha(VNLP/'master_split.csv'),
        archive9_root=str(A9),archive9_master_sha256=sha(A9/'master_split.csv'),archive9_checksums_sha256=sha(A9/'checksums.json'),
        cached_quality_metrics=str(Path(r'D:\TLCN\detection\audit\_raw_report\image_quality_metrics.csv')),
        cached_quality_sha256='2de3f94abfd3d043abf3b7438a253c6ccc40a1920f0758263845f60aaf67146e',
        archive9_screen_index_sha256=sha(ART/'archive9-phash-index.json'),nearest_sha256=sha(ART/'nearest-phash.json'),
        rule='only archive9 train, not in pending queues, no byte match with any VNLP; whole inherited group withheld if any allowed node pHash<=12 to frozen VNLP validation/test',
        phash_limit='conservative pending-review screen, not confirmed duplicates; no automatic human/semantic signoff',
        full_archive9_source_nodes=5017,preserve_vnlp_membership=True,preserve_vnlp_groups=True,
        test_policy='external unchanged original VNLP holdout referenced by YAML; never read test image or label in merge/validation',
        candidate_archive9_test_not_used=True,distinct_frames='keep within inherited groups',
        input='existing pinned RGB/letterbox640/CHWfloat32/255 once/detector_s8 train brightness',
        semantic_status='prepared_candidate_semantic_QA_pending',training_runs=0)
    dump(ART/'execution-contract.json',contract)
    meta={r['image_id']:r for r in rows(VNLP/'normalized_metadata.csv')}
    merged=[];tasks=[]
    for r0 in base:
        r={k:r0[k] for k in ('image_id','group_id','partition','image','label','image_sha256','label_sha256','source_image','source_label')}
        m=meta[r['image_id']]
        r.update(dataset='vnlp',origin_image_id=r['image_id'],origin_group_id=r['group_id'],origin_root=str(VNLP),
                 origin_image=r['image'],origin_label=r['label'],width=m['width'],height=m['height'],
                 storage_root=str(VNLP if r['partition']=='test' else OUT))
        merged.append(r)
        if r['partition']!='test':tasks.append((VNLP,r))
    ids={r['image_id'] for r in merged}
    for a in addons:
        if a['image_id'] not in accept:continue
        assert a['image_id'] not in ids
        name='archive9_'+a['image_id']+Path(a['image']).suffix
        merged.append(dict(image_id=a['image_id'],group_id=hashlib.sha256(('archive9:'+a['group_id']).encode()).hexdigest(),partition='train',
            image='benchmark_dataset/images/train/'+name,label='benchmark_dataset/labels/train/'+Path(name).stem+'.txt',
            image_sha256=a['image_sha256'],label_sha256=a['label_sha256'],source_image=a['source_image'],source_label=a['source_label'],
            dataset='archive9',origin_image_id=a['image_id'],origin_group_id=a['group_id'],origin_root=str(A9),
            origin_image=a['image'],origin_label=a['label'],width=a['width'],height=a['height'],storage_root=str(OUT)))
        tasks.append((A9,merged[-1]))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    assert OUT.parent.resolve()==Path(r'D:\TLCN\derived\vnlp-archive9-yolo').resolve()
    assert shutil.disk_usage(OUT.parent).free>8*1024**3,'DISK_PREFLIGHT'
    stage.mkdir()
    for p in ('train','validation'):
        for kind in ('images','labels'):(stage/'benchmark_dataset'/kind/p).mkdir(parents=True)
    def copy(task):
        source,r=task;assert r['partition']!='test','HOLDOUT_FILE_READ_FORBIDDEN'
        for key,hashkey in (('image','image_sha256'),('label','label_sha256')):
            src=source/r['origin_'+key];payload=src.read_bytes();assert hashlib.sha256(payload).hexdigest()==r[hashkey],'SOURCE_HASH_DRIFT'
            dest=stage/r[key]
            with dest.open('xb') as f:f.write(payload)
        return r['image_id']
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(copy,tasks),1):
            if i%5000==0:print('Merged train/validation copied',i,flush=True)
    csvout(stage/'master_split.csv',merged);csvout(stage/'archive9-import-decisions.csv',decisions)
    shutil.copyfile(VNLP/'master_split.csv',stage/'vnlp-reference-master.csv')
    shutil.copyfile(A9/'source_records.csv',stage/'archive9-source-records.csv')
    shutil.copyfile(A9/'master_split.csv',stage/'archive9-reference-master.csv')
    shutil.copyfile(A9/'semantic-review-queue.csv',stage/'archive9-semantic-review-queue.csv')
    shutil.copyfile(A9/'duplicate-representative-review.csv',stage/'archive9-duplicate-review.csv')
    shutil.copyfile(VNLP/'review_queue.csv',stage/'inherited-vnlp-review-queue.csv')
    for name in ('evaluation_protocol.json','evaluation_slices.csv','layout_provenance.csv'):
        shutil.copyfile(VNLP/name,stage/('reference-vnlp-'+name))
    dump(stage/'execution-contract.json',contract)
    (stage/'data.yaml').write_text(f'path: {OUT.as_posix()}\ntrain: benchmark_dataset/images/train\nval: benchmark_dataset/images/validation\ntest: {VNLP.as_posix()}/holdout/images/test\nnc: 1\nnames: [plate]\n',encoding='utf-8')
    (stage/'archive9-validation.yaml').write_text(f'path: {A9.as_posix()}\ntrain: {OUT.as_posix()}/benchmark_dataset/images/train\nval: validation/images\nnc: 1\nnames: [plate]\n',encoding='utf-8')
    summary=dict(status='STAGED_PENDING_INDEPENDENT_VALIDATION',vnlp_original=len(base),archive9_train_candidates=len(decisions),
                 archive9_added=len(accept),archive9_withheld=len(decisions)-len(accept),
                 decision_counts=dict(Counter(r['status'] for r in decisions)),
                 primary_reason_counts=dict(Counter((r['reason'].split(';')[0] or 'added_train') for r in decisions)),
                 merged_split_counts=dict(Counter(r['partition'] for r in merged)),
                 archive9_added_group_count=len({r['origin_group_id'] for r in merged if r['dataset']=='archive9'}),
                 archive9_added_families=dict(Counter(r['family'] for r in decisions if r['status']=='added_train')),
                 vnlp_holdout_external_reference=True,test_files_read=0,archive9_validation_imported=0,archive9_test_imported=0,
                 brightness_profile='detector_s8',training_runs=0,human_signoff=False)
    dump(stage/'merge-summary.json',summary);dump(ART/'merge-summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
