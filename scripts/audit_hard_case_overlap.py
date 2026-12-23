"""Screen reviewed additions against hash-bound old split metadata; never read test payloads."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, io, json
import numpy as np
import cv2
from PIL import Image
from scripts.screen_archive9_vnlp import phash

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/hard-case-finalize-20261014-v001'
OLD=Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    exported=json.loads((ART/'supplement-export.json').read_text(encoding='utf-8'))
    package=Path(exported['directory']); additions=json.loads((package/'manifest.json').read_text(encoding='utf-8'))['rows']
    seal=json.loads((ROOT/'artifacts/vnlp-archive9-merge-20261007-v001/delivery-validation.json').read_text())
    assert sha(OLD/'master_split.csv')==seal['master_sha256'] and sha(OLD/'checksums.json')==seal['checksums_sha256']
    contract=json.loads((OLD/'execution-contract.json').read_text(encoding='utf-8'))
    quality_path=Path(contract['cached_quality_metrics']); assert sha(quality_path)==contract['cached_quality_sha256']
    vnlp=Path(contract['vnlp_root']);metadata_path=vnlp/'normalized_metadata.csv'
    checks=json.loads((vnlp/'checksums.json').read_text(encoding='utf-8'))
    assert sha(metadata_path)==checks['normalized_metadata.csv']
    metadata={r['image_id']:r for r in rows(metadata_path)}
    quality={r['relative_path']:r for r in rows(quality_path)}
    features_path=ROOT/'artifacts/vnlp-archive9-merge-20261007-v001/archive9-phash-index.json'
    assert sha(features_path)==contract['archive9_screen_index_sha256']
    features={r['image_id']:r for r in json.loads(features_path.read_text(encoding='utf-8'))}
    master=rows(OLD/'master_split.csv'); index=[]
    for row in master:
        if row['dataset']=='vnlp':
            m=metadata[row['origin_image_id']];q=quality[m['relative_path']]
            assert q['sha256']==m['source_sha256']==row['image_sha256']
            value=int(q['phash_hex'],16)
        else:
            f=features[row['origin_image_id']];assert f['image_sha256']==row['image_sha256']
            value=int(f['phash_hex'],16)
        index.append({**row,'phash':value})
    # Replay the inherited pHash implementation on three train-only files.
    fixtures=[r for r in index if r['partition']=='train'][:3]
    for r in fixtures:
        data=(OLD/r['image']).read_bytes();assert hashlib.sha256(data).hexdigest()==r['image_sha256']
        gray=cv2.cvtColor(cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),cv2.COLOR_BGR2GRAY)
        assert phash(gray)==r['phash']
    hashes=np.asarray([r['phash'] for r in index],dtype=np.uint64)
    lookup=np.asarray([i.bit_count() for i in range(256)],dtype=np.uint8)
    partitions={p:np.flatnonzero([r['partition']==p for r in index]) for p in ('train','validation','test')}
    by_sha=defaultdict(list)
    for row in index:by_sha[row['image_sha256']].append(row)
    report=[]
    for row in additions:
        image_path=package/row['export_image']; assert sha(image_path)==row['image_sha256']
        rgb=np.asarray(Image.open(image_path).convert('RGB'));gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        variants=[gray,np.rot90(gray),np.rot90(gray,2),np.rot90(gray,3)]
        distance=np.full(len(index),65,dtype=np.uint8)
        for view in variants:
            xor=hashes^np.uint64(phash(np.ascontiguousarray(view)))
            d=lookup[xor.view(np.uint8).reshape(-1,8)].sum(axis=1).astype(np.uint8)
            distance=np.minimum(distance,d)
        original_hashes={row['image_sha256']}
        for origin in row['provenance']:
            original_hashes.update(origin.get(k) for k in ('input_sha256','original_upload_sha256') if origin.get(k))
        exact={r['image_id']:r for value in original_hashes for r in by_sha.get(value,[])}
        nearest={}
        for part,ids in partitions.items():
            best=int(ids[np.argmin(distance[ids])]);r=index[best]
            nearest[part]={'distance':int(distance[best]),'old_id':r['image_id'],'old_group':r['group_id'],'dataset':r['dataset']}
        pairs=[]
        for j in np.flatnonzero((distance<=12)&np.array([r['partition']!='train' for r in index])):
            old=index[int(j)];pairs.append({'old_id':old['image_id'],'old_group':old['group_id'],'partition':old['partition'],'distance':int(distance[int(j)])})
        report.append({'new_id':row['image_id'],'name':row['name'],'review_group':row['decision']['group_id'],
                       'exact_source_byte_matches':[{'old_id':r['image_id'],'old_group':r['group_id'],'partition':r['partition']} for r in exact.values()],
                       'nearest':nearest,'eval_phash_candidates_le12':pairs})
    risky_groups={r['review_group'] for r in report if r['eval_phash_candidates_le12'] or any(m['partition']!='train' for m in r['exact_source_byte_matches'])}
    for r in report:
        if r['review_group'] in risky_groups:r['integration_status']='withheld_eval_overlap_candidate'
        elif r['exact_source_byte_matches']:r['integration_status']='existing_train_image_label_reconciliation_needed'
        elif r['nearest']['train']['distance']<=6:r['integration_status']='withheld_near_train_duplicate_review'
        else:r['integration_status']='candidate_new_train'
    save(ART/'overlap-screen.json',report)
    summary={'reviewed_images':len(report),'status_counts':dict(Counter(r['integration_status'] for r in report)),
             'old_metadata_rows':len(index),'phash_method':'Inherited cv2 AREA32/DCT8/median excluding DC; new identity/90/180/270',
             'eval_candidate_threshold':12,'near_train_review_threshold':6,'thresholds_are_screens_not_confirmed_duplicates':True,
             'test_image_label_reads':0,'old_train_fixture_images_read':len(fixtures),'cached_eval_metadata_only':True,
             'complete_pixel_duplicate_audit':False,'same_scene_independence_proved':False,'train':False,'training_ready':False,
             'old_master_sha256':sha(OLD/'master_split.csv'),'old_checksums_sha256':sha(OLD/'checksums.json'),
             'quality_cache_sha256':sha(quality_path),'metadata_sha256':sha(metadata_path),
             'reason':'Source byte and pHash screen done; candidates/label differences and scene grouping must be reconciled before a merged derivative.'}
    save(ART/'overlap-summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
