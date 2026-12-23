"""Build a source-bound, unapproved queue from existing local real-photo candidates."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib,io
import cv2,numpy as np
from PIL import Image,ImageOps,ImageDraw
from scripts.hard_case_review import HardCaseStore,atomic,digest
from scripts.fullframe_campaign import partition_groups,intake_decision,DEFAULT_ROOT
from scripts.screen_archive9_vnlp import phash

ROOT=Path(__file__).resolve().parents[1];DATA=Path('D:/TLCN/derived/vnlp-bdd-background/20261023-v001')
ART=ROOT/'artifacts/fullframe-improvement-20261025-v001'
INITIAL=Path('D:/TLCN/notebook/background-finetune-20261023-v001/best.pt')
CURRENT=Path('D:/app/models/detection/best.pt')

def sha(path):return digest(Path(path).read_bytes())
def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rgb_info(path):
    with Image.open(path) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB');w,h=rgb.size
    return rgb,digest(f'{w}x{h}:'.encode()+rgb.tobytes())

def references():
    master=read_csv(DATA/'master_split.csv');byid={r['image_id']:r for r in master}
    assert sha(DATA/'master_split.csv')=='bfb767b457222b90dddfbc1c0a13a15ff5382b37c8060fba96e588c972bb60f6'
    pixel_path=ROOT/'artifacts/hardcase-finetune-20261016-v001/old-train-validation-pixels.json'
    assert sha(pixel_path)=='16848ca427d959f8dcf1d35a9c0732eed0866034afb46db5af3b26c0efab6ac9'
    pixels=json.loads(pixel_path.read_text(encoding='utf-8'));bypixel=defaultdict(list);bybytes=defaultdict(list)
    for r in master:bybytes[r['image_sha256']].append(dict(image_id=r['image_id'],partition=r['partition']))
    for r in pixels:
        if r['image_id'] in byid:
            m=byid[r['image_id']];assert m['image_sha256']==r['image_sha256']
            bypixel[r['pixel_sha256']].append(dict(image_id=m['image_id'],partition=m['partition']))
    old=Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')
    contract=json.loads((old/'execution-contract.json').read_text(encoding='utf-8'))
    quality_path=Path(contract['cached_quality_metrics']);assert sha(quality_path)==contract['cached_quality_sha256']
    vnlp=Path(contract['vnlp_root']);checks=json.loads((vnlp/'checksums.json').read_text(encoding='utf-8'))
    assert sha(vnlp/'normalized_metadata.csv')==checks['normalized_metadata.csv']
    meta={r['image_id']:r for r in read_csv(vnlp/'normalized_metadata.csv')}
    quality={r['relative_path']:r for r in read_csv(quality_path)}
    archive=ROOT/'artifacts/vnlp-archive9-merge-20261007-v001/archive9-phash-index.json'
    assert sha(archive)==contract['archive9_screen_index_sha256']
    features={r['image_id']:r for r in json.loads(archive.read_text(encoding='utf-8'))};index=[]
    for m in master:
        if m['dataset']=='vnlp':
            q=quality[meta[m['origin_image_id']]['relative_path']]
            assert q['sha256']==m['image_sha256'];value=int(q['phash_hex'],16)
        elif m['dataset']=='archive9':
            q=features[m['origin_image_id']];assert q['image_sha256']==m['image_sha256'];value=int(q['phash_hex'],16)
        else:
            assert m['partition']!='test','Test pixels forbidden'
            rgb,pixel=rgb_info(DATA/m['image'])
            bypixel[pixel].append(dict(image_id=m['image_id'],partition=m['partition']))
            value=phash(cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2GRAY))
        index.append(dict(image_id=m['image_id'],partition=m['partition'],phash=value))
    return master,bybytes,bypixel,index

def collect():
    candidates=[]
    for p in sorted(Path('D:/app/outputs').glob('*/results.json')):
        data=json.loads(p.read_text(encoding='utf-8'))
        if data.get('parameters',{}).get('mode') not in ['detection','pipeline']:continue
        for row in data.get('results',[]):
            name=row.get('image_name','');rel=row.get('original_file');source=(p.parent/rel).resolve() if rel else None
            if not source or not source.is_file() or not source.is_relative_to(p.parent.resolve()):continue
            if any(s in name.lower() for s in ['chatgpt','synthetic','hard-street']):continue
            candidates.append(dict(source=str(source),name=name,origin='app_debug_fullframe',group_key='app:'+row.get('image_sha256',source.name),
                source_run=p.parent.name,debug_seen=True,license_status='source not verified',suggestions=dict(
                    profile=data['parameters'].get('detection_profile','standard640'),run_id=p.parent.name,
                    boxes=[dict(box=b['box_clipped_xyxy'],confidence=b['detection_conf']) for b in row.get('plates',[]) if 'box_clipped_xyxy' in b])))
    web=Path('D:/TLCN/hard-cases/web-candidates-20261016-v001')
    for row in json.loads((web/'download-manifest.json').read_text(encoding='utf-8')):
        if row.get('status')!='downloaded_unreviewed':continue
        source=web/row['file']
        if source.is_file():
            assert sha(source)==row['sha256']
            candidates.append(dict(source=str(source),name=source.name,origin='existing_local_web_fullframe_candidate',
                group_key='page:'+row['page_url'],page_url=row['page_url'],image_url=row['image_url'],debug_seen=False,
                license_status=row.get('license_status','unverified')))
    return candidates

def main():
    if (DEFAULT_ROOT/'manifest.json').exists():raise ValueError('Campaign exists; preserve annotation progress.')
    ART.mkdir(exist_ok=True);master,bybytes,bypixel,index=references()
    protected={str(p):sha(p) for p in [INITIAL,CURRENT,Path('D:/app/app_config.json'),
        Path('D:/TLCN/hard-cases/20261014-v001/manifest.json'),Path('D:/TLCN/hard-cases/20261014-v001/review-progress.json'),DATA/'master_split.csv']}
    assert protected[str(INITIAL)]=='0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3'
    assert protected[str(CURRENT)]=='7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f'
    hashes=np.asarray([r['phash'] for r in index],np.uint64);lookup=np.asarray([v.bit_count() for v in range(256)],np.uint8)
    candidates=collect();unique={};excluded=[];sources={};known_ai=[]
    ai=ROOT/'artifacts/synthetic-detection-challenge-20261013-side-v001/hard-street.png'
    if ai.exists():known_ai.append(rgb_info(ai)[1])
    for c in candidates:
        source=Path(c['source']);sources[str(source)]=sha(source);rgb,pixel=rgb_info(source);w,h=rgb.size
        if pixel in known_ai:excluded.append(dict(candidate=c,reason='known_AI'));continue
        if pixel in unique:
            unique[pixel]['provenance'].append(c)
            if c.get('suggestions'):unique[pixel]['suggestions'][c['suggestions']['profile']]=c['suggestions']
            continue
        if w<640 or h<360:
            excluded.append(dict(candidate=c,reason='below_fullframe_intake_size'));continue
        # Screens use cached test hashes only; no old test image or label payload reads.
        dist=np.full(len(index),65,np.uint8)
        gray=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2GRAY)
        for k in range(4):
            xor=hashes^np.uint64(phash(np.ascontiguousarray(np.rot90(gray,k))))
            dist=np.minimum(dist,lookup[xor.view(np.uint8).reshape(-1,8)].sum(axis=1).astype(np.uint8))
        exact=bybytes.get(sources[str(source)],[])+bypixel.get(pixel,[])
        hits=[dict(image_id=index[int(j)]['image_id'],partition=index[int(j)]['partition'],distance=int(dist[j]))
              for j in np.flatnonzero(dist<=12) if index[int(j)]['partition']!='train' or dist[j]<=6]
        decision=intake_decision(exact,hits)
        item=dict(source=str(source),pixel_sha256=pixel,width=w,height=h,provenance=[c],
                  exact_matches=exact,phash_hits=hits,screen_status=decision['status'],
                  train_only=decision['train_only'] or c['debug_seen'],
                  suggestions={c['suggestions']['profile']:c['suggestions']} if c.get('suggestions') else {})
        if not decision['include']:
            excluded.append(dict(candidate=c,reason=decision['status'],exact_matches=exact,phash_hits=hits));continue
        unique[pixel]=item
    # Merge all page-related and near-similar candidates before assigning a partition.
    items=list(unique.values());parent=list(range(len(items)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):parent[find(j)]=find(i)
    signatures=[]
    for item in items:
        rgb,_=rgb_info(item['source']);signatures.append(phash(cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2GRAY)))
    for i,a in enumerate(items):
        keys={p['group_key'] for p in a['provenance']}
        for j in range(i):
            if keys&{p['group_key'] for p in items[j]['provenance']} or (signatures[i]^signatures[j]).bit_count()<=6:union(i,j)
    clusters=defaultdict(list)
    for i,item in enumerate(items):clusters[find(i)].append(item)
    group_ids={};train_only=set()
    for members in clusters.values():
        group='ff_scene_'+digest('\n'.join(sorted(m['pixel_sha256'] for m in members)).encode())[:16]
        for m in members:group_ids[m['pixel_sha256']]=group
        if any(m['train_only'] for m in members):train_only.add(group)
    partitions=partition_groups(group_ids.values(),train_only)
    # Put observed failures first, then scenes with many vehicles / general candidates.
    items.sort(key=lambda m:(not any(c['debug_seen'] for c in m['provenance']),m['source']))
    store=HardCaseStore(DEFAULT_ROOT);policy=dict(schema='fullframe-policy/1',members={})
    for item in items:
        first=item['provenance'][0];row=store.import_bytes(first['name'],Path(item['source']).read_bytes(),
            dict(origin=first['origin'],source_path=item['source'],page_url=first.get('page_url'),license_status=first['license_status'],
                 fullframe_candidate=True,annotation_status='pending; predictions are not labels'))
        actual=store.row(row['image_id']);group=group_ids[item['pixel_sha256']];part=partitions[group]
        actual.update(group_id=group,suggested_partition=part,suggestions=list(item['suggestions'].values()))
        actual['provenance']+=item['provenance'][1:]
        policy['members'][row['image_id']]=dict(group_id=group,partition=part,screen_status=item['screen_status'],
            exact_matches=item['exact_matches'],phash_hits=item['phash_hits'],train_only_scene=item['train_only'],
            source_path=item['source'],source_sha256=sources[item['source']],pixel_sha256=item['pixel_sha256'])
    store.save_manifest();atomic(DEFAULT_ROOT/'review-policy.json',policy)
    manifest_sha=sha(DEFAULT_ROOT/'manifest.json')
    receipt=dict(schema='fullframe-intake/1',root=str(DEFAULT_ROOT),input_observations=len(candidates),unique_images=len(items),
        scene_groups=len(partitions),partitions=dict(Counter(partitions[g] for g in group_ids.values())),
        excluded_reasons=dict(Counter(r['reason'] for r in excluded)),excluded=excluded,
        original_sources_unchanged=sources,protected_before_after_sha256=protected,
        old_test_image_label_reads=0,old_reference_phash_records=len(index),source_rights='retained source declarations; not verified',
        fully_annotated=0,approved=0,training_ready=False,same_scene_independence_proved=False,
        scope='full-frame candidates for review; debug scenes train only; evaluation is development, not sealed final test',
        manifest_sha256=manifest_sha)
    atomic(DEFAULT_ROOT/'intake-receipt.json',receipt);atomic(ART/'intake-receipt.json',receipt)
    (DEFAULT_ROOT/'incoming').mkdir(exist_ok=True)
    # Analysis contact sheets only; training source pixels are never resized or altered.
    for offset in range(0,len(store.rows),24):
        sheet=Image.new('RGB',(1200,6*175),'white');draw=ImageDraw.Draw(sheet)
        for n,row in enumerate(store.rows[offset:offset+24]):
            with Image.open(DEFAULT_ROOT/row['relative_path']) as im:im=im.convert('RGB');im.thumbnail((294,145))
            x=(n%4)*300;y=(n//4)*175;sheet.paste(im,(x,y));draw.text((x+2,y+147),f'{offset+n+1} {row["image_id"][-8:]} {row["width"]}x{row["height"]}',fill='black')
        sheet.save(ART/f'contact-{offset//24+1}.jpg')
    for p,h in {**protected,**sources}.items():assert sha(p)==h,p
    print(json.dumps({k:receipt[k] for k in ['unique_images','scene_groups','partitions','excluded_reasons','approved','training_ready']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
