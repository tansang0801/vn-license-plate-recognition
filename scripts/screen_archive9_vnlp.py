"""Hash-bound cross-dataset near-image candidate screen; no test file reads."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,json
import cv2,numpy as np

SNAP='ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43'
VNLP=Path(r'D:\TLCN\derived\vnlp-yolo')/(SNAP+'-processing-20261005-v001')
A9=Path(r'D:\TLCN\derived\archive9-yolo\20261007-v001')
SOURCE9=Path(r'C:\Users\PC\Downloads\archive (9)\vn_license_plate')
AUDIT=Path(r'D:\TLCN\detection\audit\_raw_report')
ART=Path('artifacts/vnlp-archive9-merge-20261007-v001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def phash(gray):
    v=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].flatten()
    threshold=float(np.median(v[1:]));value=0
    for x in v:value=(value<<1)|int(x>threshold)
    return value
def read_gray(root,r):
    assert r['partition'] in ('train','validation'),'HOLDOUT_READ_FORBIDDEN'
    payload=(root/r['image']).read_bytes();assert hashlib.sha256(payload).hexdigest()==r['image_sha256']
    bgr=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);assert bgr is not None
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
def main():
    ART.mkdir(parents=True,exist_ok=True)
    assert sha(VNLP/'master_split.csv')=='9427b66ea8c3f40c0bad4332f95029671c2a1c5c6cc30712353d3a9c7896258b'
    delivery=json.loads(Path('artifacts/archive9-processing-20261007-v001/delivery-validation.json').read_text())
    assert sha(A9/'checksums.json')==delivery['checksums_sha256'] and sha(A9/'master_split.csv')==delivery['master_sha256']
    metrics=AUDIT/'image_quality_metrics.csv'
    assert sha(metrics)=='2de3f94abfd3d043abf3b7438a253c6ccc40a1920f0758263845f60aaf67146e','CACHED_PHASH_BINDING'
    quality={r['relative_path']:r for r in rows(metrics)}
    metadata={r['image_id']:r for r in rows(VNLP/'normalized_metadata.csv')}
    base=rows(VNLP/'master_split.csv');addons=rows(A9/'source_records.csv')
    for r in base:
        m=metadata[r['image_id']];q=quality[m['relative_path']]
        assert q['sha256']==m['source_sha256']==r['image_sha256']
        r['phash']=int(q['phash_hex'],16)
    # Verify inherited hash algorithm on train-only fixtures before comparing cached test metadata.
    train=[r for r in base if r['partition']=='train']
    for r in train[::max(1,len(train)//24)][:24]:assert phash(read_gray(VNLP,r))==r['phash'],'PHASH_REFERENCE_FIXTURE'
    cv2.setNumThreads(1)
    def feature(r):
        assert '/clip4_' not in r['source_image'].lower() and not r['source_image'].startswith('test/')
        # Retain excluded-node bridges: inspect all allowed original frames,
        # including source nodes with no exported image path.
        gray=read_gray(SOURCE9,{**r,'image':r['source_image']})
        return dict(image_id=r['image_id'],group_id=r['group_id'],partition=r['partition'],source_image=r['source_image'],
                    image_sha256=r['image_sha256'],family=r['family'],status=r['status'],phash_hex=f'{phash(gray):016x}')
    with ThreadPoolExecutor(max_workers=4) as pool:features=list(pool.map(feature,addons))
    dump(ART/'archive9-phash-index.json',features)
    hashes=np.asarray([r['phash'] for r in base],dtype=np.uint64)
    lookup=np.asarray([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    nearest=[];pairs=[]
    trainidx=np.flatnonzero([r['partition']=='train' for r in base]);valididx=np.flatnonzero([r['partition']=='validation' for r in base]);testidx=np.flatnonzero([r['partition']=='test' for r in base])
    # Broad distance <=12 follows inherited audit as a review screen ONLY.
    # Without transcripts, hash distance is not a confirmed same-vehicle edge.
    for i,a in enumerate(features):
        xor=hashes^np.uint64(int(a['phash_hex'],16));dist=lookup[xor.view(np.uint8).reshape(-1,8)].sum(axis=1)
        nearest.append(dict(image_id=a['image_id'],family=a['family'],partition=a['partition'],group_id=a['group_id'],
                            min_train=int(dist[trainidx].min()),min_validation=int(dist[valididx].min()),min_test=int(dist[testidx].min())))
        for j in np.flatnonzero(dist<=12):
            b=base[int(j)]
            pairs.append(dict(archive9_image_id=a['image_id'],archive9_partition=a['partition'],archive9_family=a['family'],archive9_group_id=a['group_id'],
                              vnlp_image_id=b['image_id'],vnlp_partition=b['partition'],vnlp_group_id=b['group_id'],distance=int(dist[j]),
                              archive9_phash=a['phash_hex'],vnlp_phash=f'{b["phash"]:016x}'))
        if (i+1)%1000==0:print('Cross-source pHash screened',i+1,flush=True)
    dump(ART/'nearest-phash.json',nearest)
    with (ART/'cross-source-phash-candidates.csv').open('w',encoding='utf-8',newline='') as f:
        fields=list(pairs[0]) if pairs else ['archive9_image_id','vnlp_image_id','distance']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(pairs)
    counts={str(t):dict(Counter(a['family'] for a in nearest if a['partition']=='train' and min(a['min_validation'],a['min_test'])<=t)) for t in (0,2,4,6,8,10,12)}
    summary=dict(cached_vnlp_rows=len(base),archive9_rows=len(features),pairs_le12=len(pairs),train_eval_candidate_images_by_family_by_distance=counts,
                 test_pixels_read=0,cached_phash_fixture_count=24)
    dump(ART/'screen-summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
