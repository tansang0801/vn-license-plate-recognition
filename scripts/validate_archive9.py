"""Independent file/label/group audit, source second pass and input census."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from importlib.metadata import version
from unittest.mock import patch
import csv,hashlib,json,sys,platform
import numpy as np
import cv2
from PIL import Image,ImageDraw
from scripts.plate_input_pipeline import load_sample,inverse_boxes,geometry

ROOT=Path(r'D:\TLCN\derived\archive9-yolo\20261007-v001')
ART=Path('artifacts/archive9-processing-20261007-v001')
SOURCE=Path(r'C:\Users\PC\Downloads\archive (9)\vn_license_plate')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    # Detect any unintended modification of current VNLP/OCR metadata; no test pixels.
    old=json.loads(Path('artifacts/dataset-processing-20261005-v001/execution-contract.json').read_text(encoding='utf-8'))
    for ds in old['datasets'].values():
        for info in ds['files'].values():assert digest(Path(info['path']))==info['sha256'],'EXISTING_DATASET_METADATA_DRIFT'
    assert version('ultralytics')=='8.3.241' and cv2.__version__=='4.12.0'
    environment=dict(python=platform.python_version(),executable=sys.executable,numpy=np.__version__,cv2=cv2.__version__,pillow=version('pillow'),ultralytics=version('ultralytics'))
    dump(ART/'environment.json',environment)
    master=rows(ROOT/'master_split.csv');allrows=rows(ROOT/'source_records.csv');edges=rows(ROOT/'group_edges.csv')
    assert len(allrows)==5017 and len(master)==4958 and len({r['image_id'] for r in allrows})==5017
    assert {r['image_id'] for r in master}=={r['image_id'] for r in allrows if r['status']=='accepted'}
    byid={r['image_id']:r for r in allrows};groups=defaultdict(set)
    for r in allrows:
        assert '/clip4_' not in r['source_image'].lower() and not r['source_image'].startswith('test/')
        groups[r['group_id']].add(r['partition'])
    assert all(len(s)==1 for s in groups.values()),'GROUP_CROSS_SPLIT'
    # Replay connectivity using all source nodes, including excluded bridges.
    parent={r['image_id']:r['image_id'] for r in allrows}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for e in edges:
        a,b=find(e['left']),find(e['right']);parent[a]=b
        assert byid[e['left']]['group_id']==byid[e['right']]['group_id']
    membership=defaultdict(list)
    for i in parent:membership[find(i)].append(i)
    for members in membership.values():
        expected=hashlib.sha256(('\n'.join(sorted(members))).encode()).hexdigest()
        assert all(byid[i]['group_id']==expected for i in members),'GROUP_REPLAY_FAILED'
    for key in ('family','image_sha256','decoded_pixel_sha256'):
        seen=defaultdict(set)
        for r in allrows:seen[r[key]].add(r['group_id'])
        assert all(len(gs)==1 for gs in seen.values()),'BRIDGE_MISSING_'+key
    assert len({r['image_sha256'] for r in master})==len(master),'EXPORTED_BYTE_DUPLICATE'
    assert len(rows(ROOT/'reserved-holdout.csv'))==59
    first=json.loads((ART/'source-first-pass.json').read_text(encoding='utf-8'))
    def source_check(r):
        assert digest(SOURCE/r['source_image'])==r['image_sha256']
        assert digest(SOURCE/r['source_label'])==r['source_label_sha256']
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(source_check,first))
    print('Source second hash pass: 5017 image-label pairs',flush=True)
    expectedfiles={r[k] for r in master for k in ('image','label')}
    actualfiles={p.relative_to(ROOT).as_posix() for part in ('train','validation') for p in (ROOT/part).rglob('*') if p.is_file()}
    assert actualfiles==expectedfiles,'EXPORT_FILE_SET'
    # Initialize pinned library before threaded census, never loading a model.
    geometry(np.zeros((31,47,3),np.uint8))
    cv2.setNumThreads(1)
    def inspect(r):
        assert digest(ROOT/r['image'])==r['image_sha256']==digest(SOURCE/r['source_image'])
        assert digest(ROOT/r['label'])==r['label_sha256']
        with Image.open(ROOT/r['image']) as im:
            im.load();assert im.size==(int(r['width']),int(r['height']))
        w,h=Decimal(r['width']),Decimal(r['height']);inverse=[]
        for line in (ROOT/r['label']).read_text().splitlines():
            tokens=line.split();assert len(tokens)==5 and tokens[0]=='0'
            xc,yc,bw,bh=map(Decimal,tokens[1:]);assert bw>0 and bh>0
            assert 0<=xc-bw/2<xc+bw/2<=1 and 0<=yc-bh/2<yc+bh/2<=1
            inverse.append([(xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h])
        approved=json.loads(r['approved_boxes']);assert len(inverse)==len(approved)
        err=max(abs(float(v)-b) for box,raw in zip(inverse,approved) for v,b in zip(box,raw));assert err<=.5
        sample=load_sample(ROOT,r,task='detection',augmentation='detector_s8',seed=20261007)
        tensor=sample['image'];assert tensor.shape==(3,640,640) and tensor.dtype==np.float32 and tensor.flags.c_contiguous
        assert np.isfinite(tensor).all() and tensor.min()>=0 and tensor.max()<=1
        np.testing.assert_array_equal(tensor,np.ascontiguousarray(sample['rgb'].transpose(2,0,1),dtype=np.float32)/np.float32(255))
        restored=inverse_boxes(sample['target']['boxes_xyxy'],sample['affine'])
        affine_error=float(np.max(np.abs(restored-sample['target']['source_boxes_xyxy'])))
        assert affine_error<1e-8
        assert sample['augmentation']['applied']==(r['partition']=='train')
        return dict(image_id=r['image_id'],partition=r['partition'],box_count=len(approved),label_inverse_max_px=err,
                    affine_inverse_max_px=affine_error,augmentation_applied=sample['augmentation']['applied'],
                    gain=sample['augmentation']['gain'],status='PASS')
    checks=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(inspect,master),1):
            checks.append(r)
            if i%1000==0:print('Export and input checked',i,flush=True)
    with patch('scripts.plate_input_pipeline.read_verified',side_effect=AssertionError('TEST_READ_FORBIDDEN')):
        try:load_sample(ROOT,{'partition':'test'},task='detection')
        except ValueError as e:assert str(e)=='HOLDOUT_PIXEL_ACCESS_DISABLED'
        else:raise AssertionError('TEST_NOT_BLOCKED')
    with (ART/'input-validation.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(checks[0]));wr.writeheader();wr.writerows(checks)
    # Qualitative preprocessing example uses two amended, train-only images.
    tiles=[];preview=[]
    for r in master:
        if r['source_image'] not in {'train/images/Hung_0283.png','train/images/Hung_0384.png'}:continue
        s=load_sample(ROOT,r,task='detection',augmentation='detector_s8',seed=20261007)
        im=Image.fromarray(s['rgb']);d=ImageDraw.Draw(im)
        for box in s['target']['boxes_xyxy']:d.rectangle(tuple(box),outline='red',width=2)
        title=Image.new('RGB',(640,675),'white');title.paste(im,(0,35));ImageDraw.Draw(title).text((10,10),Path(r['source_image']).name+' | train / letterbox640 / brightness',fill='black');tiles.append(title)
        preview.append(dict(image_id=r['image_id'],source_image=r['source_image'],partition=r['partition'],gain=s['augmentation']['gain']))
    canvas=Image.new('RGB',(640*len(tiles),675),'white')
    for i,tile in enumerate(tiles):canvas.paste(tile,(640*i,0))
    canvas.save(ART/'detection-input-preview.png');dump(ART/'preview-manifest.json',preview)
    summary=dict(status='PASS_STRUCTURAL_AND_INPUT_CENSUS',images_checked=len(master),label_files_checked=len(master),
        box_count=sum(r['box_count'] for r in checks),source_pairs_second_hash_pass=len(first),
        source_unchanged=True,source_reserved_contents_read=0,test_pixels_read=0,
        existing_detection_ocr_metadata_unchanged=True,group_byte_pixel_family_cross_split=0,
        group_replay_includes_excluded=True,label_inverse_max_px=max(r['label_inverse_max_px'] for r in checks),
        affine_inverse_max_px=max(r['affine_inverse_max_px'] for r in checks),
        brightness_applied=sum(r['augmentation_applied'] for r in checks),validation_augmented=0,
        test_guard_fixture='PASS',semantic_human_signoff=False,model_training_runs=0)
    dump(ART/'validation.json',summary);dump(ROOT/'validation.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
