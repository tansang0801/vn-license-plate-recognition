"""Create a new immutable experiment snapshot, preserving all original inputs."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,json,os,shutil,zipfile,sys
import numpy as np
from PIL import Image,ImageOps

PROJECT=Path(__file__).resolve().parents[1]
ART=PROJECT/'artifacts/background-finetune-20261023-v001'
OLD=Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001')
NEW=Path('D:/TLCN/hard-cases/bdd100k-background-20261022-v002')
PARENT=Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002-verified')
SEALED=Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
DEST=Path('D:/TLCN/derived/vnlp-bdd-background/20261023-v001')
BAD='hc20261016v2_img_ace47905dc39f4de45f9364849fd6d25'
EMPTY=hashlib.sha256(b'').hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pixel(im):return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
def link(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    if b.exists():
        assert os.path.samefile(a,b) or sha(a)==sha(b)
        return
    try:os.link(a,b)
    except OSError:shutil.copy2(a,b)
def main():
    resume='--resume-metadata' in sys.argv
    if resume:assert (DEST/'master_split.csv').is_file() and not (DEST/'dataset-contract.json').exists()
    else:assert not DEST.exists();DEST.mkdir(parents=True)
    sources={r['name']:r for r in json.loads((OLD/'selected.json').read_text(encoding='utf-8'))}
    proposals=json.loads((OLD/'ai-review-20261021-v001/ai-negative-candidates/manifest.json').read_text(encoding='utf-8'))['rows']
    screen={r['image_id']:r for r in json.loads((ART/'old302-audit/overlap-screen.json').read_text(encoding='utf-8'))}
    candidates=[];withheld=[]
    for r in proposals:
        flags=[kind for kind in ['source','crop'] if screen[r['candidate_id']+'_'+kind]['phash_review_candidates']]
        assert not any(screen[r['candidate_id']+'_'+kind]['exact_RGB_matches_train_validation'] or screen[r['candidate_id']+'_'+kind]['exact_source_byte_matches'] for kind in ['source','crop'])
        if flags:withheld.append(dict(r,reason='old_dataset_phash_screen',flag_scope=flags));continue
        root=OLD/'ai-review-20261021-v001/ai-negative-candidates';s=sources[r['source_name']]
        candidates.append(dict(r,batch='20261021',input_image=str(root/r['image']),input_label=str(root/r['label']),
            source_path=s['source_path'],source_sha256=s['source_sha256'],source_group=r['group_id']))
    assert len(candidates)==244 and len(withheld)==58
    for r in json.loads((NEW/'ai-background-300/manifest.json').read_text(encoding='utf-8'))['rows']:
        candidates.append(dict(r,batch='20261022',input_image=str(NEW/'ai-background-300'/r['image']),
            input_label=str(NEW/'ai-background-300'/r['label'])))
    assert len(candidates)==544 and len({r['pixel_sha256'] for r in candidates})==544
    assert len({r['source_group'] for r in candidates})==544
    for batch,n in [('20261021',49),('20261022',60)]:
        rr=sorted([r for r in candidates if r['batch']==batch],key=lambda r:hashlib.sha256(('bdd-holdout-20261023:'+r['source_group']).encode()).hexdigest())
        for i,r in enumerate(rr):r['experiment_partition']='background_holdout' if i<n else 'train'
    master=list(csv.DictReader((PARENT/'master_split.csv').open(encoding='utf-8-sig',newline='')))
    assert sha(PARENT/'master_split.csv')=='aac129331ac9ff3601f69482382d4802a4fdd52b2d08da96f734bbe4b4a344ed'
    removed=[r for r in master if r['image_id']==BAD];assert len(removed)==1
    master=[r for r in master if r['image_id']!=BAD];base_counts=Counter(r['partition'] for r in master)
    assert base_counts=={'train':30150,'validation':3723,'test':3722}
    bg=[];pixel_keys=set()
    for r in candidates:
        assert sha(r['input_image'])==r['image_sha256'] and Path(r['input_label']).read_bytes()==b'' and sha(r['input_label'])==EMPTY
        with Image.open(r['input_image']) as im:rgb=im.convert('RGB');assert rgb.size==(r['width'],r['height']) and pixel(rgb)==r['pixel_sha256']
        assert sha(r['source_path'])==r['source_sha256']
        with Image.open(r['source_path']) as im:expected=ImageOps.exif_transpose(im).convert('RGB').crop(r['crop_xyxy'])
        assert rgb.size==expected.size and rgb.tobytes()==expected.tobytes()
        iid='bdd_'+r['batch']+'_'+r['candidate_id'];part=r['experiment_partition']
        image=f'benchmark_dataset/images/train/{iid}.png' if part=='train' else f'background_holdout/images/{iid}.png'
        label=f'benchmark_dataset/labels/train/{iid}.txt' if part=='train' else f'background_holdout/labels/{iid}.txt'
        row=dict.fromkeys(master[0],'');row.update(image_id=iid,group_id=r['source_group'],partition=part,
            image=image,label=label,image_sha256=r['image_sha256'],label_sha256=EMPTY,
            dataset='bdd_ai_background',source_image=r['source_name'],source_label='AI_reviewed_empty',
            origin_image_id=r['candidate_id'],origin_group_id=r['source_group'],origin_root=r['batch'],
            origin_image=r['image'],origin_label=r['label'],width=str(r['width']),height=str(r['height']),storage_root='local')
        bg.append(row);link(r['input_image'],DEST/image);link(r['input_label'],DEST/label)
        r['experiment_image_id']=iid;r['annotation_origin']='AI_visual_review';r['human_confirmed']=False
    physical=[r for r in master if r['partition'] in ['train','validation']]
    def copy_check(r):
        for key in ['image','label']:
            src=PARENT/r[key];assert sha(src)==r[key+'_sha256'];link(src,DEST/r[key])
        with Image.open(PARENT/r['image']) as im:assert im.size==(int(r['width']),int(r['height']))
        vals=[line.split() for line in (PARENT/r['label']).read_text(encoding='utf-8').splitlines() if line.strip()]
        assert vals and all(len(v)==5 and v[0]=='0' for v in vals)
        a=np.asarray([v[1:] for v in vals],float);assert np.isfinite(a).all() and (a[:,2:]>0).all()
        assert ((a[:,:2]-a[:,2:]/2)>=-1e-7).all() and ((a[:,:2]+a[:,2:]/2)<=1+1e-7).all()
        return len(vals)
    if not resume:
        boxes=0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,n in enumerate(pool.map(copy_check,physical),1):
                boxes+=n
                if i%5000==0:print('Hash/decode/link positive pairs',i,flush=True)
        assert boxes==34438
    rows=master+bg
    if resume:
        assert list(csv.DictReader((DEST/'master_split.csv').open(encoding='utf-8-sig')))==rows
    else:
        with (DEST/'master_split.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for rel in ['runtime/scripts/plate_input_pipeline.py','runtime/scripts/vnlp_snapshot.py','runtime/requirements-input.txt',
                'qa/summary.json','qa/visual-review.json','qa/partial-plate-review-queue.csv']:
        (DEST/rel).parent.mkdir(parents=True,exist_ok=True)
        if (SEALED/rel).is_file():shutil.copy2(SEALED/rel,DEST/rel)
        else:
            # QA artifacts were supplied inside the original Colab archive.
            with zipfile.ZipFile(PROJECT/'artifacts/colab-detection-20261008/vnlp_archive9_20261007-v001_colab.zip') as z:
                (DEST/rel).write_bytes(z.read(rel))
    old_audit=json.loads((PROJECT/'artifacts/hardcase-finetune-20261016-v002/integration-audit.json').read_text(encoding='utf-8'))
    provenance={'ai_backgrounds':candidates,'withheld_backgrounds':withheld,'excluded_positive':removed,
        'excluded_positive_reason':'Known GT bbox covers COOLRAY model-name panel, not registration plate; entire image excluded in this derivative only.',
        'retained_positive_source_flags':old_audit['source_review_flags'],'human_confirmed_backgrounds':False,
        'same_scene_independence_proved':False,'holdout_note':'Development holdout chosen after mining; AI labels; not sealed independent test.',
        'all_source_datasets_unchanged':True,'test_payload_reads':0}
    save(DEST/'source-provenance.json',provenance)
    (DEST/'data.yaml').write_text('path: .\ntrain: benchmark_dataset/images/train\nval: benchmark_dataset/images/validation\nnc: 1\nnames: [plate]\n',encoding='utf-8')
    counts=dict(Counter(r['partition'] for r in rows));assert counts=={'train':30585,'validation':3723,'test':3722,'background_holdout':109}
    assert [r for r in rows if r['partition']=='validation']==[r for r in csv.DictReader((PARENT/'master_split.csv').open(encoding='utf-8-sig')) if r['partition']=='validation']
    contract={'schema':'background-finetune-dataset/1','version':'20261023-v001','counts':counts,'positive_train':30150,
        'positive_supplement':208,'background_train':435,'background_holdout':109,'background_included':544,
        'background_requested_pool':602,'background_withheld_phash':58,'bbox_train_validation':34438,
        'initial_sha256':sha(Path('D:/app/models/detection/best.pt')),'master_sha256':sha(DEST/'master_split.csv'),
        'parent_master_sha256':sha(PARENT/'master_split.csv'),'source_provenance_sha256':sha(DEST/'source-provenance.json'),
        'holdout_split_seed':'bdd-holdout-20261023','source_group_split':'entire source prefix group; 20% per review batch',
        'background_annotation_origin':'AI_visual_review','human_confirmed_backgrounds':False,'experiment_ready':True,
        'validation_unchanged':True,'test_payload_reads':0,'optimizer_updates':0,'same_scene_independence_proved':False,
        'references':['https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results','https://docs.ultralytics.com/modes/train']}
    save(DEST/'dataset-contract.json',contract)
    files=[p for p in DEST.rglob('*') if p.is_file()]
    checks={p.relative_to(DEST).as_posix():sha(p) for p in files};save(DEST/'checksums.json',checks)
    archive=ART/'vnlp_bdd_background_20261023_v001_colab.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for i,p in enumerate(sorted(DEST.rglob('*')),1):
            if p.is_file():z.write(p,p.relative_to(DEST).as_posix())
            if i%15000==0:print('Packaged entries',i,flush=True)
    digest=sha(archive);archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    result={'dataset_root':str(DEST),'zip':str(archive),'zip_sha256':digest,'contract':contract,
        'checksums_sha256':sha(DEST/'checksums.json'),'contract_sha256':sha(DEST/'dataset-contract.json'),
        'zip_members':len(checks)+1,'zip_bytes':archive.stat().st_size,'test_images_or_labels_in_zip':0}
    save(ART/'dataset-build.json',result);print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
