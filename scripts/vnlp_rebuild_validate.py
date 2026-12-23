"""Independent structural validator for a raw VNLP rebuild; no producer imports."""
from __future__ import annotations
import argparse,csv,hashlib,io,json
from collections import Counter,defaultdict,deque
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from PIL import Image

def require(ok,message):
    if not ok:raise ValueError(message)

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(data):return hashlib.sha256(data).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def validate(root):
    root=Path(root);source=rows(root/'source_records.csv');out=rows(root/'manifest.csv');snap=json.loads((root/'source_snapshot.json').read_text(encoding='utf-8'));policy=json.loads((root/'policy.json').read_text(encoding='utf-8'))
    require(snap['snapshot_id']==digest(canonical([policy['schema'],snap['records']])),'SNAPSHOT_DIGEST')
    inventory={r['relative_path']:r for r in snap['records']};all_ids={r['image_id']:r for r in source}
    require(len(all_ids)==len(source),'DUPLICATE_SOURCE_ID')
    for r in source:
        rel=r['source_relative_path'];expected=digest(('VNLP\0'+rel+'\0'+r['source_sha256']).encode())
        require(expected==r['image_id'] and inventory[rel]['sha256']==r['source_sha256'],'SOURCE_ID_HASH_BINDING')
        require(r['status'] in {'exported','quarantine','rejected','duplicate_excluded'},'STATUS')
    require(len({r['image_id'] for r in out})==len(out) and {r['image_id'] for r in out}=={r['image_id'] for r in source if r['status']=='exported'},'EXPORT_ACCOUNTING')
    graph=defaultdict(set)
    for e in rows(root/'leakage_edges.csv'):
        a,b=e['image_id_a'],e['image_id_b'];require(a in all_ids and b in all_ids and a!=b,'EDGE_ENDPOINT');graph[a].add(b);graph[b].add(a)
    pending=set(all_ids);groups=0
    while pending:
        first=min(pending);seen={first};queue=deque([first])
        while queue:
            for i in graph[queue.popleft()]:
                if i not in seen:seen.add(i);queue.append(i)
        gid=digest(canonical([policy['schema'],sorted(seen)]))
        require(all(all_ids[i]['group_id']==gid for i in seen),'FULL_GRAPH_GROUP_DIGEST')
        require(len({all_ids[i]['partition'] for i in seen if all_ids[i]['partition']})<=1,'FULL_GROUP_SPLIT')
        pending-=seen;groups+=1
    tables={k:defaultdict(set) for k in ['group_id','source_sha256','pixel_sha256','normalized_plate']};actual_paths=set();pixel_boxes=set();counts=Counter();max_error=Decimal(0)
    for r in out:
        require(r==all_ids[r['image_id']],'MANIFEST_SOURCE_BINDING');part=r['partition'];require(part in {'train','validation','test'},'PARTITION')
        require(r['normalized_plate']==r['normalized_plate'].upper(),'UPPERCASE_LABEL')
        for key,table in tables.items():table[r[key]].add(part)
        prefix='holdout' if part=='test' else 'benchmark_dataset';ext={'JPEG':'.jpg','PNG':'.png'}[r['image_format']]
        require(r['image']==f"{prefix}/images/{part}/{r['image_id']}{ext}" and r['label']==f"{prefix}/labels/{part}/{r['image_id']}.txt",'EXPORT_PATH')
        payload=(root/r['image']).read_bytes();require(digest(payload)==r['source_sha256'],'IMAGE_BYTE_HASH')
        with Image.open(io.BytesIO(payload)) as im:
            im.load();w,h=im.size
            require((w,h)==(int(r['width']),int(r['height'])) and im.format==r['image_format'],'DECODE_METADATA')
            require(digest(canonical([w,h,'RGB'])+im.convert('RGB').tobytes())==r['pixel_sha256'],'PIXEL_HASH')
        label=(root/r['label']).read_bytes();require(digest(label)==r['label_sha256'],'LABEL_HASH');tokens=label.decode().split()
        require(len(tokens)==5 and tokens[0]=='0','CLASS_OR_BBOX_COUNT');xc,yc,bw,bh=map(Decimal,tokens[1:])
        require(all(x.is_finite() for x in (xc,yc,bw,bh)) and bw>0 and bh>0,'NONFINITE_OR_ZERO_BBOX')
        corners=(xc-bw/2,yc-bh/2,xc+bw/2,yc+bh/2);require(all(0<=x<=1 for x in corners),'NORMALIZED_BBOX_RANGE')
        error=max(abs(x*dim-Decimal(target)) for x,dim,target in zip(corners,(w,h,w,h),r['bbox_xyxy'].split(',')));require(error<=Decimal('.5'),'BBOX_INVERSE');max_error=max(max_error,error)
        key=(r['pixel_sha256'],r['bbox_xyxy']);require(key not in pixel_boxes,'DUPLICATE_PIXEL_BBOX');pixel_boxes.add(key)
        actual_paths.update((r['image'],r['label']));counts[part]+=1
    require(all(len(parts)==1 for table in tables.values() for parts in table.values()),'CROSS_SPLIT_LEAKAGE')
    files={p.relative_to(root).as_posix() for base in ['benchmark_dataset','holdout'] for kind in ['images','labels'] for p in (root/base/kind).rglob('*') if p.is_file()}
    require(files==actual_paths,'EXTRA_OR_MISSING_PAYLOAD')
    for part,n in zip(('train','validation','test'),(8,1,1)):require(abs(Fraction(counts[part],len(out))-Fraction(n,10))<=Fraction(1,100),'RATIO_IMBALANCE')
    sizes=Counter(r['group_id'] for r in out);totals=[0,0,0];targets=[Fraction(len(out)*n,10) for n in (8,1,1)];mapping={}
    for gid in sorted(sizes,key=lambda g:(digest(f"{policy['seed']}\0{g}".encode()),g)):
        i=max(range(3),key=lambda k:targets[k]-totals[k]);totals[i]+=sizes[gid];mapping[gid]=('train','validation','test')[i]
    require(all(r['partition']==mapping[r['group_id']] for r in out),'ASSIGNMENT_REPLAY')
    if (root/'checksums.json').exists():
        checks=json.loads((root/'checksums.json').read_text(encoding='utf-8'))
        require(set(checks)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'checksums.json'},'CHECKSUM_FILE_SET')
        for rel,h in checks.items():
            with (root/rel).open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==h,'OUTPUT_CHECKSUM')
    return dict(status='PASS_STRUCTURAL',source_images=len(source),exported_images=len(out),partitions=dict(counts),full_graph_groups_replayed=groups,
        cross_split_group_bytes_pixels_transcripts=0,max_bbox_inverse_error_px=str(max_error),payload_files_verified=len(actual_paths),layout_review='pending',new_human_signoff=False,training_runs=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(validate(a.root)))
