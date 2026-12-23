"""Independent inclusion replay + full train/validation input census, test metadata only."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from unittest.mock import patch
from importlib.metadata import version
import csv,hashlib,json,sys
import numpy as np,cv2
from PIL import Image
from scripts.plate_input_pipeline import load_sample,inverse_boxes,geometry

ROOT=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\.20261007-v001.staging')
ART=Path('artifacts/vnlp-archive9-merge-20261007-v001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    c=json.loads((ROOT/'execution-contract.json').read_text());base=Path(c['vnlp_root']);a9=Path(c['archive9_root'])
    assert sha(base/'master_split.csv')==c['vnlp_master_sha256']==sha(ROOT/'vnlp-reference-master.csv')
    assert sha(a9/'master_split.csv')==c['archive9_master_sha256']==sha(ROOT/'archive9-reference-master.csv')
    assert sha(a9/'source_records.csv')==sha(ROOT/'archive9-source-records.csv')
    assert sha(ART/'nearest-phash.json')==c['nearest_sha256']
    assert sha(ART/'archive9-phash-index.json')==c['archive9_screen_index_sha256']
    assert sha(Path(c['cached_quality_metrics']))==c['cached_quality_sha256']
    old=rows(ROOT/'vnlp-reference-master.csv');addons=rows(ROOT/'archive9-reference-master.csv');allnodes=rows(ROOT/'archive9-source-records.csv')
    imported=rows(ROOT/'master_split.csv');decisions=rows(ROOT/'archive9-import-decisions.csv');near=json.loads((ART/'nearest-phash.json').read_text())
    features=json.loads((ART/'archive9-phash-index.json').read_text())
    assert len(allnodes)==5017 and {r['image_id'] for r in allnodes}=={r['image_id'] for r in features}=={r['image_id'] for r in near}
    rawby={r['image_id']:r for r in allnodes}
    assert all(f['image_sha256']==rawby[f['image_id']]['image_sha256'] and f['group_id']==rawby[f['image_id']]['group_id'] for f in features)
    fullgroups=defaultdict(list)
    for n in allnodes:fullgroups[n['group_id']].append(n['image_id'])
    for g,ids in fullgroups.items():assert hashlib.sha256(('\n'.join(sorted(ids))).encode()).hexdigest()==g
    assert len(imported)==len({r['image_id'] for r in imported})
    byid={r['image_id']:r for r in imported}
    # No reads of test images/labels. Frozen reference row strings and hashes prove membership.
    for r in old:
        m=byid[r['image_id']]
        assert m['dataset']=='vnlp'
        assert all(m[k]==value for k,value in r.items()),'FROZEN_VNLP_ROW_CHANGED'
        if r['partition']=='test':assert m['storage_root']==str(base)
    pending={r['image_id'] for name in ('archive9-semantic-review-queue.csv','archive9-duplicate-review.csv') for r in rows(ROOT/name)}
    risk={n['group_id'] for n in near if n['min_validation']<=12 or n['min_test']<=12}
    oldbytes={r['image_sha256'] for r in old}
    eligible={r['image_id'] for r in addons if r['partition']=='train' and r['image_id'] not in pending and r['group_id'] not in risk and r['image_sha256'] not in oldbytes}
    new=[r for r in imported if r['dataset']=='archive9']
    assert {r['image_id'] for r in new}==eligible
    assert {r['image_id'] for r in decisions if r['status']=='added_train'}==eligible
    a9map={r['image_id']:r for r in addons}
    for m in new:
        a=a9map[m['image_id']];assert m['partition']=='train' and a['partition']=='train'
        assert m['image_sha256']==a['image_sha256'] and m['label_sha256']==a['label_sha256']
        assert m['origin_group_id']==a['group_id']
        assert m['group_id']==hashlib.sha256(('archive9:'+a['group_id']).encode()).hexdigest()
    buckets=defaultdict(set)
    for r in imported:
        for key in ('group_id','image_sha256'):buckets[(key,r[key])].add(r['partition'])
    assert all(len(p)==1 for p in buckets.values()),'GROUP_BYTE_CROSS_PARTITION'
    physical=[r for r in imported if r['partition']!='test'];assert len(physical)==33665
    expected={r[k] for r in physical for k in ('image','label')}
    actual={p.relative_to(ROOT).as_posix() for p in (ROOT/'benchmark_dataset').rglob('*') if p.is_file()}
    assert actual==expected and not (ROOT/'holdout').exists(),'PHYSICAL_FILE_SET_OR_TEST_COPY'
    cv2.setNumThreads(1);geometry(np.zeros((21,43,3),np.uint8))
    def inspect(r):
        assert r['partition']!='test','HOLDOUT_FILE_ACCESS_FORBIDDEN'
        source=Path(r['origin_root'])
        for key,hashkey in (('image','image_sha256'),('label','label_sha256')):
            assert sha(ROOT/r[key])==sha(source/r['origin_'+key])==r[hashkey],'PAYLOAD_OR_SOURCE_DRIFT'
        with Image.open(ROOT/r['image']) as im:im.load();assert im.size==(int(r['width']),int(r['height']))
        width,height=Decimal(r['width']),Decimal(r['height']);count=0
        for line in (ROOT/r['label']).read_text().splitlines():
            vals=line.split();assert len(vals)==5 and vals[0]=='0';x,y,w,h=map(Decimal,vals[1:])
            assert all(v.is_finite() for v in (x,y,w,h)) and w>0 and h>0
            assert 0<=x-w/2<x+w/2<=1 and 0<=y-h/2<y+h/2<=1
            count+=1
        assert count>0
        s=load_sample(ROOT,r,task='detection',augmentation='detector_s8',seed=20261007)
        tensor=s['image'];assert tensor.shape==(3,640,640) and tensor.dtype==np.float32 and tensor.flags.c_contiguous
        assert np.isfinite(tensor).all() and tensor.min()>=0 and tensor.max()<=1
        np.testing.assert_array_equal(tensor,np.ascontiguousarray(s['rgb'].transpose(2,0,1),dtype=np.float32)/np.float32(255))
        error=float(np.abs(inverse_boxes(s['target']['boxes_xyxy'],s['affine'])-s['target']['source_boxes_xyxy']).max());assert error<1e-8
        assert s['augmentation']['applied']==(r['partition']=='train')
        return dict(image_id=r['image_id'],dataset=r['dataset'],partition=r['partition'],bbox_count=count,
                    affine_inverse_max_px=error,brightness_applied=s['augmentation']['applied'],status='PASS')
    checks=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(inspect,physical),1):
            checks.append(item)
            if i%5000==0:print('Merged input independently checked',i,flush=True)
    # The external test root/path must be rejected before any pixel loader can see it.
    with patch('scripts.plate_input_pipeline.read_verified',side_effect=AssertionError('TEST_READ_FORBIDDEN')):
        for testrow in [r for r in imported if r['partition']=='test'][:1]:
            try:load_sample(ROOT,testrow,task='detection')
            except ValueError as e:assert str(e)=='HOLDOUT_PIXEL_ACCESS_DISABLED'
            else:raise AssertionError('TEST_ACCESS_NOT_BLOCKED')
    with (ART/'merged-input-census.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(checks[0]));wr.writeheader();wr.writerows(checks)
    result=dict(status='PASS_STRUCTURAL_AND_INPUT_CENSUS',vnlp_membership_and_groups_unchanged=len(old),archive9_added=len(new),
        split_counts=dict(Counter(r['partition'] for r in imported)),input_images_checked=len(checks),bbox_train_valid=sum(r['bbox_count'] for r in checks),
        brightness_applied=sum(r['brightness_applied'] for r in checks),validation_augmented=0,
        affine_inverse_max_px=max(r['affine_inverse_max_px'] for r in checks),test_metadata_rows=sum(r['partition']=='test' for r in imported),
        test_image_label_files_read=0,test_guard_fixture='PASS',archive9_eval_phash_le12_added=0,
        phash_candidates_not_confirmed_duplicates=True,byte_group_cross_split=0,full_archive9_source_group_replay_includes_excluded=True,
        old_train_validation_payload_hashes_unchanged=True,source_test_not_written=True,
        python=sys.version.split()[0],cv2=cv2.__version__,numpy=np.__version__,ultralytics=version('ultralytics'),
        training_runs=0,human_signoff=False,semantic_status='QA_PENDING')
    dump(ROOT/'validation.json',result);dump(ART/'validation.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
