"""Read train/validation only; bind frozen 74-image supplement to a pixel audit."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
import hashlib
import json
import io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'artifacts/hardcase-finetune-20261016-v001'
OLD = Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
SUP = Path('D:/TLCN/hard-cases/20261014-v001/exports/supplement-20261014-224825-e23a4c2b')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def pixel_digest(rgb):
    return hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()

def scan(row):
    assert row['partition'] in ('train','validation'), 'TEST_PAYLOAD_FORBIDDEN'
    payload=(OLD/row['image']).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==row['image_sha256']
    with Image.open(io.BytesIO(payload)) as im: rgb=im.convert('RGB')
    assert rgb.size==(int(row['width']),int(row['height']))
    return dict(image_id=row['image_id'],group_id=row['group_id'],partition=row['partition'],
                image_sha256=row['image_sha256'],pixel_sha256=pixel_digest(rgb))

def main():
    ART.mkdir(exist_ok=True,parents=True)
    assert sha(OLD/'master_split.csv')=='074344c79d78759bf85d029550229fccc2a5ff7e736cd176d4ceff0afea4c599'
    assert sha(SUP.with_suffix('.zip'))=='7c4f21e6460d217c00a7d76142d639c2b5afc9de0674d3aa49f82060e4f6b183'
    with (OLD/'master_split.csv').open(encoding='utf-8-sig',newline='') as f: old=list(csv.DictReader(f))
    add=json.loads((SUP/'manifest.json').read_text(encoding='utf-8'))['rows']
    screen=json.loads((ROOT/'artifacts/hard-case-finalize-20261014-v001/overlap-screen.json').read_text(encoding='utf-8'))
    by_id={r['new_id']:r for r in screen}
    assert len(add)==74 and sum(len(r['decision']['boxes']) for r in add)==304
    assert all(by_id[r['image_id']]['integration_status']=='candidate_new_train' for r in add)
    checked=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(scan,[r for r in old if r['partition'] in ('train','validation')]),1):
            checked.append(r)
            if i%5000==0: print('Pixel/hash audit:',i,flush=True)
    index_path=ART/'old-train-validation-pixels.json'
    index_path.write_text(json.dumps(checked,separators=(',',':')),encoding='utf-8')
    pixels={}
    for r in checked: pixels.setdefault(r['pixel_sha256'],[]).append(r)
    collisions=[]
    for r in add:
        with Image.open(SUP/r['export_image']) as im: digest=pixel_digest(im.convert('RGB'))
        assert digest==r['pixel_sha256']
        if digest in pixels: collisions.append(dict(new_id=r['image_id'],matches=pixels[digest]))
    assert not collisions, collisions
    assert len({r['pixel_sha256'] for r in add})==74
    result=dict(schema='hardcase-integration-audit/1',parent_master_sha256=sha(OLD/'master_split.csv'),
                supplement_zip_sha256=sha(SUP.with_suffix('.zip')),supplement_manifest_sha256=sha(SUP/'manifest.json'),
                supplement_checksums_sha256=sha(SUP/'checksums.json'),old_pixel_index_sha256=sha(index_path),
                full_old_train_validation_hash_decode_pixel_images=len(checked),
                old_counts=dict(Counter(r['partition'] for r in old)),supplement_images=74,supplement_boxes=304,
                supplement_old_pixel_matches=collisions,supplement_internal_exact_pixel_duplicates=0,
                cached_phash_screen_sha256=sha(ROOT/'artifacts/hard-case-finalize-20261014-v001/overlap-screen.json'),
                cached_screen_pass_ids=sorted(r['image_id'] for r in add),
                eval_cached_phash_threshold=12,near_train_threshold=6,test_payload_reads=0,
                same_scene_independence_proved=False,
                grouping_policy='Preserve parent groups and human-confirmed supplemental groups; all additions train. pHash/source-byte screens are candidate screens, not proof of scene independence.',
                excluded=dict(missing_bbox=16,user_excluded=17,known_test_duplicate=1),
                test_exposure_note='Known old test duplicate was visually used in app diagnostics before discovery; excluded from supplement. No sealed test pixels read by this audit.',
                initialization_sha256=sha(Path('D:/app/models/detection/best.pt')),
                old_checksums_sha256=sha(OLD/'checksums.json'),new_counts=dict(train=30016,validation=3723),
                optimizer_steps=0,train_started=False)
    (ART/'integration-audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
