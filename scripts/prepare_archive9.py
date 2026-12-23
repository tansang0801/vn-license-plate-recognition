"""Prepare a separate, immutable detection candidate from archive9 source.

No checkpoint, OCR inference or test pixel access. Preserve distinct frames.
"""
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import csv, hashlib, io, json, re, shutil
from PIL import Image, ImageDraw

SOURCE = Path(r'C:\Users\PC\Downloads\archive (9)\vn_license_plate')
OUTPUT = Path(r'D:\TLCN\derived\archive9-yolo\20261007-v001')
ART = Path('artifacts/archive9-processing-20261007-v001')
QA = Path('docs/chat-luong-du-lieu-nguon-archive9-2026-10-07')
ADDITIONS = {'train/images/Hung_0384.png': [640, 276, 671, 295],
             'train/images/Hung_0283.png': [400, 163, 429, 183]}
UNCERTAIN = {'train/images/clip16_119.jpg', 'train/images/clip13_38.jpg',
             'valid/images/clip13_new_0.jpg', 'train/images/Clip32_new_4.jpg',
             'train/images/Clip36_new_11.jpg'}
SEED = 20261007

def sha(data): return hashlib.sha256(data).hexdigest()
def dump(path, data): path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def write_csv(path, data):
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def family(name):
    stem=Path(name).stem.lower()
    m=re.match(r'^(clip\d+(?:\.\d+)?)_',stem)
    if m:return m[1]  # collapse _new and bare frames of the same clip
    if re.fullmatch(r'[\d._ -]+',stem):return 'numeric-names'
    return re.sub(r'[_ -]?\d+$','',stem).rstrip('_- .') or 'numeric-names'

def serialize(boxes,w,h):
    lines=[];q=Decimal('0.0000000001')
    for x1,y1,x2,y2 in boxes:
        assert 0<=x1<x2<=w and 0<=y1<y2<=h
        vals=[Decimal(f'{v:.10f}') for v in ((x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h)]
        for c,s in ((0,2),(1,3)):
            while vals[c]-vals[s]/2<0 or vals[c]+vals[s]/2>1:vals[s]-=q
            assert vals[s]>0
        lines.append('0 '+' '.join(f'{v:.10f}' for v in vals))
    return ('\n'.join(lines)+'\n').encode()

def main():
    ART.mkdir(exist_ok=True,parents=True)
    assert not OUTPUT.exists(), 'OUTPUT_ALREADY_EXISTS'
    stage=OUTPUT.with_name('.'+OUTPUT.name+'.staging');assert not stage.exists()
    # Reserve by filename alone. Do not open any candidate test or clip4 image/label.
    inv=json.loads(Path('artifacts/dataset-candidate-archive9-20261007/train-valid-inventory.json').read_text(encoding='utf-8'))
    before={r['image']:r for r in json.loads((QA/'nguon-stat-truoc-review.json').read_text(encoding='utf-8'))}
    reviewed={r['relative_path']:r for r in json.loads((QA/'ket-qua-review.json').read_text(encoding='utf-8'))}
    allowed=[r for r in inv if not r['filename'].lower().startswith('clip4_')]
    assert len(allowed)==5017 and len(inv)-len(allowed)==51
    contract=dict(source=str(SOURCE),output=str(OUTPUT),seed=SEED,
        source_train_valid_count=5068,allowed_source_count=5017,reserved_clip4_train_valid=51,
        candidate_test_reserved=8,test_pixel_access=False,source_read_only=True,
        distinct_frames='keep_in_same_group',byte_duplicates='one_source_representative',
        duplicate_label_policy='quarantine count disagreement or sorted coordinate spread >5px; review trigger, not error-rate claim; remaining byte duplicates keep lexical source representative without averaging',
        group_policy='whole normalized filename source family plus byte/decoded-pixel equality bridges, including quarantined and duplicate nodes',
        split_policy='deterministic group train/validation approximately 80/20; no new test from inspected data',
        semantic_status='AI-assisted candidate; no human signoff; unsampled semantics pending',
        image_export='original bytes and resolution',input='existing plate_input_pipeline pinned Ultralytics 8.3.241, RGB letterbox 640, CHW float32 /255 once',
        augmentation='detector_s8 brightness train only, hsv_h=0 hsv_s=0 hsv_v=.2',
        no_ocr_transcripts=True,no_training=True)
    dump(ART/'execution-contract.json',contract)
    corrections=[]
    def inspect(r):
        rel=r['split']+'/images/'+r['filename'];label=r['split']+'/labels/'+Path(r['filename']).stem+'.txt'
        assert rel in before and not r['filename'].lower().startswith('clip4_')
        st=(SOURCE/rel).stat();ls=(SOURCE/label).stat();old=before[rel]
        assert (st.st_size,st.st_mtime_ns,ls.st_size,ls.st_mtime_ns)==(old['size'],old['mtime_ns'],old['label_size'],old['label_mtime_ns']), 'SOURCE_STAT_DRIFT'
        payload=(SOURCE/rel).read_bytes();assert sha(payload)==r['sha256'],'SOURCE_IMAGE_HASH_DRIFT'
        raw=(SOURCE/label).read_bytes();vals=[list(map(float,s.split())) for s in raw.decode('utf-8-sig').splitlines() if s.strip()]
        assert all(len(v)==5 and v[0]==0 for v in vals)
        # Initial inventory kept only geometry-valid boxes; bind the three
        # already-reviewed outside boxes to the QA raw label instead.
        if rel in {'train/images/greenpack_1555.png','train/images/greenpack_1663.png','valid/images/greenpack_1464.png'}:
            assert raw.decode('utf-8-sig').strip()==reviewed[rel]['raw_label'].strip(),'REVIEWED_RAW_LABEL_DRIFT'
        else:
            assert len(vals)==len(r['boxes']),rel
            assert max(abs(a-b) for v,v0 in zip(vals,r['boxes']) for a,b in zip(v,v0))<1e-10,'SOURCE_LABEL_DRIFT'
        with Image.open(io.BytesIO(payload)) as im:
            im.load();w,h=im.size;fmt=im.format;rgb=im.convert('RGB')
            assert [w,h]==r['shape_wh']
            pixels=sha(f'{w},{h}:'.encode()+rgb.tobytes())
        rawboxes=[[(v[1]-v[3]/2)*w,(v[2]-v[4]/2)*h,(v[1]+v[3]/2)*w,(v[2]+v[4]/2)*h] for v in vals]
        approved=[];changes=[]
        for i,b in enumerate(rawboxes):
            b2=[max(0,min(w,b[0])),max(0,min(h,b[1])),max(0,min(w,b[2])),max(0,min(h,b[3]))]
            # Ignore numerical floating point noise, record material boundary clipping.
            if max(abs(a-b) for a,b in zip(b,b2))>1e-6:changes.append(dict(type='clip_to_frame',box_index=i,old=b,new=b2))
            assert b2[2]>b2[0] and b2[3]>b2[1]
            approved.append(b2)
        if rel in ADDITIONS:
            b=ADDITIONS[rel];approved.append(b);changes.append(dict(type='add_visible_motorcycle_plate',box_index=len(approved)-1,old=None,new=b))
        row=dict(image_id=sha((rel+'\0'+r['sha256']).encode()),source_image=rel,source_label=label,
                 source_split=r['split'],family=family(r['filename']),width=w,height=h,format=fmt,
                 image_sha256=r['sha256'],decoded_pixel_sha256=pixels,source_label_sha256=sha(raw),
                 raw_label=raw.decode('utf-8-sig'),raw_boxes=json.dumps(rawboxes),approved_boxes=json.dumps(approved),
                 group_id='',status='accepted',reason='',duplicate_of='',partition='',
                 image='',label='',label_sha256='',human_verified=False)
        if rel in UNCERTAIN:row.update(status='quarantined',reason='possible_missing_partial_or_distant_plate_requires_review')
        return row,changes
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(r,changes) in enumerate(pool.map(inspect,allowed),1):
            records.append(r)
            for c in changes:corrections.append(dict(source_image=r['source_image'],image_sha256=r['image_sha256'],source_label_sha256=r['source_label_sha256'],reviewer='AI-assisted',human_verified=False,**c))
            if i%1000==0:print('Source verified',i,flush=True)
    records.sort(key=lambda r:r['source_image'])
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    edges=[]
    for key in ('family','image_sha256','decoded_pixel_sha256'):
        first={}
        for i,r in enumerate(records):
            v=r[key]
            if v in first:
                union(i,first[v]);edges.append(dict(left=r['image_id'],right=records[first[v]]['image_id'],kind=key))
            else:first[v]=i
    members=defaultdict(list)
    for i,r in enumerate(records):members[find(i)].append(r['image_id'])
    for i,r in enumerate(records):r['group_id']=sha(('\n'.join(sorted(members[find(i)]))).encode())
    byhash=defaultdict(list)
    for r in records:byhash[r['image_sha256']].append(r)
    duplicate_decisions=[]
    for digest,rs in byhash.items():
        if len(rs)<2:continue
        boxes=[sorted(json.loads(r['raw_boxes'])) for r in rs]
        spread=max(abs(a-b) for bs in boxes for x,y in zip(boxes[0],bs) for a,b in zip(x,y)) if len({len(bs) for bs in boxes})==1 else None
        if spread is None or spread>5:
            for r in rs:r.update(status='quarantined',reason='byte_duplicate_annotation_disagreement')
            action='quarantine_all_pending_annotation_review';rep=''
        elif any(r['status']=='quarantined' for r in rs):
            for r in rs:r.update(status='quarantined',reason='byte_duplicate_of_semantically_quarantined_frame')
            action='quarantine_all_with_unresolved_frame';rep=''
        else:
            rep=rs[0]['image_id'];action='keep_lexical_source_representative_own_label'
            for r in rs[1:]:r.update(status='excluded_byte_duplicate',reason='byte_identical',duplicate_of=rep)
        duplicate_decisions.append(dict(image_sha256=digest,members=[r['source_image'] for r in rs],spread_px_sorted=spread,action=action,representative_image_id=rep))
    sizes=Counter(r['group_id'] for r in records if r['status']=='accepted');total=sum(sizes.values());target=round(total*.2)
    # Group subset sum, deterministic seed order, constrain dominant source families to train.
    # Preserve at least two independent groups in validation; count weighting is approximate.
    order=sorted(sizes,key=lambda g:sha(f'{SEED}:{g}'.encode()))
    dp={0:()}
    for g in order:
        n=sizes[g]
        if n>target:continue
        for old,gs in list(dp.items()):
            v=old+n
            if v<=target+100 and v not in dp:dp[v]=gs+(g,)
    valid_options=[v for v in dp if len(dp[v])>=2]
    chosen=min(valid_options,key=lambda v:(abs(v-target),v));vg=set(dp[chosen])
    for r in records:r['partition']='validation' if r['group_id'] in vg else 'train'
    OUTPUT.parent.mkdir(parents=True,exist_ok=True);assert stage.parent.resolve()==OUTPUT.parent.resolve();stage.mkdir()
    for part in ('train','validation'):
        (stage/part/'images').mkdir(parents=True);(stage/part/'labels').mkdir()
    exported=[]
    for r in records:
        if r['status']!='accepted':continue
        name=Path(r['source_image']).name
        # Prefix id prevents stem collisions across source splits/formats.
        destname=r['image_id'][:16]+'_'+name
        r['image']=r['partition']+'/images/'+destname
        r['label']=r['partition']+'/labels/'+Path(destname).stem+'.txt'
        payload=(SOURCE/r['source_image']).read_bytes();assert sha(payload)==r['image_sha256']
        (stage/r['image']).write_bytes(payload)
        label=serialize(json.loads(r['approved_boxes']),r['width'],r['height'])
        r['label_sha256']=sha(label);(stage/r['label']).write_bytes(label);exported.append(r.copy())
    dump(stage/'execution-contract.json',contract)
    write_csv(stage/'master_split.csv',exported);write_csv(stage/'source_records.csv',records)
    write_csv(stage/'group_edges.csv',edges);dump(stage/'duplicate-decisions.json',duplicate_decisions)
    dump(stage/'label-amendments.json',corrections)
    queue=[]
    for r in records:
        if r['status']=='quarantined' or r['source_image'] in {c['source_image'] for c in corrections}:
            queue.append(dict(image_id=r['image_id'],source_image=r['source_image'],source_label=r['source_label'],image_sha256=r['image_sha256'],source_label_sha256=r['source_label_sha256'],group_id=r['group_id'],partition=r['partition'],status=r['status'],reason=r['reason'] or 'AI_amendment_needs_human_signoff',current_boxes=r['approved_boxes'],reviewer='',human_verified=False,decision='',evidence=''))
    write_csv(stage/'semantic-review-queue.csv',queue)
    reserved=[dict(source_image='test/images/'+p.name,reason='candidate_test_reserved_filename_only') for p in sorted((SOURCE/'test'/'images').iterdir())]
    reserved += [dict(source_image=r['split']+'/images/'+r['filename'],reason='same_clip4_family_hint_as_candidate_test') for r in inv if r['filename'].lower().startswith('clip4_')]
    assert len(reserved)==59;write_csv(stage/'reserved-holdout.csv',reserved)
    (stage/'data.yaml').write_text(f'path: {OUTPUT.as_posix()}\ntrain: train/images\nval: validation/images\nnc: 1\nnames: [License_Plate]\n',encoding='utf-8')
    summary=dict(status='PREPARED_CANDIDATE_SEMANTIC_QA_PENDING',allowed_source=len(records),exported=len(exported),
        states=dict(Counter(r['status'] for r in records)),split_counts=dict(Counter(r['partition'] for r in exported)),
        source_family_count=len({r['family'] for r in records}),group_count=len(sizes),
        split_group_counts=dict(Counter('validation' if g in vg else 'train' for g in sizes)),
        exported_boxes=sum(len(json.loads(r['approved_boxes'])) for r in exported),
        amendment_images=len({c['source_image'] for c in corrections}),amendments=len(corrections),
        queue_images=len(queue),reserved_metadata_only=len(reserved),test_exported=0,
        split_membership_sha256=sha(('\n'.join(r['image_id']+':'+r['group_id']+':'+r['partition'] for r in exported)).encode()))
    dump(stage/'processing-summary.json',summary)
    dump(ART/'source-first-pass.json',[{k:r[k] for k in ('source_image','source_label','image_sha256','source_label_sha256')} for r in records])
    # Make reviewed amendment previews before publishing; crops are inspection only.
    for rel in ADDITIONS:
        r=next(r for r in records if r['source_image']==rel);im=Image.open(SOURCE/rel).convert('RGB');d=ImageDraw.Draw(im)
        for b in json.loads(r['raw_boxes']):d.rectangle(b,outline='cyan',width=2)
        b=ADDITIONS[rel];d.rectangle(b,outline='red',width=2)
        x1,y1,x2,y2=b;crop=im.crop((max(0,x1-30),max(0,y1-30),min(im.width,x2+30),min(im.height,y2+30)))
        crop.resize((crop.width*5,crop.height*5),Image.Resampling.NEAREST).save(ART/(Path(rel).stem+'-amendment.png'))
    stage.rename(OUTPUT)
    dump(ART/'processing-summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
