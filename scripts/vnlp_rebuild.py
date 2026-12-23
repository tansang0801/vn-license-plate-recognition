"""Rebuild VNLP from original bytes plus explicit hash-bound historical decisions.

No processed images/labels are inputs. Publication is immutable and atomic.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.vnlp_snapshot import assert_no_reparse_components, scan_paths, canonical_bytes
from scripts.vnlp_build_manifest import image_id, parse_name
from scripts.vnlp_normalize_metadata import normalize, PLATE
from scripts.vnlp_convert_labels import make_label

PARTS = ('train', 'validation', 'test')
SCHEMA = 'vnlp-raw-rebuild/1'

def check(ok, message):
    if not ok: raise ValueError(message)

def sha(data): return hashlib.sha256(data).hexdigest()

def file_sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def write_json(path, data):
    with path.open('xb') as f: f.write(canonical_bytes(data)+b'\n')

def write_csv(path, records, fields):
    with path.open('x', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:r[k] for k in fields} for r in records)

def group_digest(ids): return sha(canonical_bytes([SCHEMA, sorted(ids)]))

class Groups:
    def __init__(self, ids): self.parent={i:i for i in ids}
    def find(self, i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]];i=self.parent[i]
        return i
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        self.parent[max(a,b)]=min(a,b)

def assignments(rows, seed):
    sizes=Counter(r['group_id'] for r in rows)
    targets=[Fraction(len(rows)*n,10) for n in (8,1,1)];counts=[0,0,0];mapping={}
    for gid in sorted(sizes,key=lambda g:(sha(f'{seed}\0{g}'.encode()),g)):
        n=max(range(3),key=lambda i:targets[i]-counts[i]);counts[n]+=sizes[gid];mapping[gid]=PARTS[n]
    for n in range(3):
        check(counts[n]>0 and abs(Fraction(counts[n],len(rows))-Fraction((8,1,1)[n],10))<=Fraction(1,100),'SPLIT_RATIO_INFEASIBLE')
    return mapping

def feature(gray):
    a=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS))
    h=0
    for bit in (a[:,:8]>a[:,1:]).flat: h=(h<<1)|int(bit)
    thumb=np.asarray(gray.resize((64,32),Image.Resampling.LANCZOS),dtype=np.uint8).copy()
    return h,thumb

def similar(a,b):
    if (a[0]^b[0]).bit_count()>2 or (a[2]^b[2]).bit_count()>2:return False
    if abs(a[4]-b[4])/max(a[4],b[4])>Fraction(15,100):return False
    if abs(a[5]-b[5])/max(a[5],b[5])>Fraction(15,100):return False
    return all(np.abs(x.astype(np.int16)-y.astype(np.int16)).mean()<=8 for x,y in ((a[1],b[1]),(a[3],b[3])))

def inspect(path, rel, decisions):
    before=path.stat();payload=path.read_bytes();after=path.stat()
    check((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'SOURCE_CHANGED_WHILE_READING')
    h=sha(payload);snapshot=dict(relative_path=rel,sha256=h,size_bytes=len(payload),mtime_ns=before.st_mtime_ns)
    if path.suffix.lower() not in {'.jpg','.jpeg','.png'}:return snapshot,None,None
    iid=image_id(rel,h); raw=parse_name(rel);plate=raw[3];box=tuple(raw[4:]);text=normalize(plate)[0]
    decision=decisions.get(rel);status='eligible';reason=[];label_status='source_unreviewed'
    if decision:
        check(decision['source_sha256']==h and decision['raw_plate']==plate and decision['raw_bbox_xyxy']==','.join(map(str,box)),'HISTORICAL_DECISION_BINDING_FAILED')
        text=decision['normalized_plate'];box=tuple(map(int,decision['approved_bbox_xyxy'].split(',')))
        status=decision['status'];reason=list(decision['reason_codes'])
        label_status='historical_decision_applied_not_fresh_human_review'
    with Image.open(io.BytesIO(payload)) as im:
        im.load();check(im.format in {'JPEG','PNG'} and getattr(im,'n_frames',1)==1,'IMAGE_FORMAT')
        w,hgt=im.size;rgb=im.convert('RGB');exif=int(im.getexif().get(274,1))
        pixel=sha(canonical_bytes([w,hgt,'RGB'])+rgb.tobytes())
        gray=rgb.convert('L');bright=float(np.asarray(gray,dtype=np.uint8).mean())
        feat=None
        if not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=hgt):reason.append('BBOX_INVALID');status='quarantine'
        else:
            fg=feature(gray);cg=feature(gray.crop(box));feat=(*fg,*cg,Fraction(w,hgt),Fraction(box[2]-box[0],box[3]-box[1]))
        if exif!=1:reason.append('NONIDENTITY_EXIF_REQUIRES_REVIEW');status='quarantine' if status!='rejected' else status
        if not PLATE.fullmatch(text):reason.append('TRANSCRIPT_STRUCTURE_REVIEW');status='quarantine' if status!='rejected' else status
        r=dict(image_id=iid,source_relative_path=rel,source_sha256=snapshot['sha256'],pixel_sha256=pixel,
          width=w,height=hgt,image_format=im.format,raw_plate=plate,normalized_plate=text,
          raw_bbox_xyxy=','.join(map(str,raw[4:])),bbox_xyxy=','.join(map(str,box)),
          source_folder=rel.split('/')[0],mean_luminance=bright,area_fraction=(box[2]-box[0])*(box[3]-box[1])/(w*hgt),
          exif_orientation=exif,label_status=label_status,layout='unknown',layout_evidence='not_reviewed',
          status=status,reason_codes=json.dumps(sorted(set(reason))),group_id='',partition='',image='',label='',label_sha256='',
          decision_id=decision['decision_id'] if decision else '')
    return snapshot,r,feat

def build(source,output,decisions_path,*,seed=20260923,expected_images=37297):
    start=time.monotonic();source=Path(source).resolve(strict=True);output=Path(output).resolve()
    for p in (source,output):assert_no_reparse_components(p)
    check(not output.exists() and not source.is_relative_to(output) and not output.is_relative_to(source),'OUTPUT_EXISTS_OR_OVERLAPS_SOURCE')
    output.parent.mkdir(parents=True,exist_ok=True);stage=output.with_name('.'+output.name+'.staging')
    check(not stage.exists(),'STAGING_EXISTS');stage.mkdir()
    try:
        check(shutil.disk_usage(output.parent).free>10*1024**3,'DISK_PREFLIGHT')
        registry=json.loads(Path(decisions_path).read_text(encoding='utf-8'));decision_hash=file_sha(Path(decisions_path))
        decisions={r['source_relative_path']:r for r in registry['records']}
        check(len(decisions)==len(registry['records']),'DUPLICATE_DECISION')
        listing=scan_paths(source);inventory=[];records=[];features={}
        print(json.dumps({'phase':'decode_originals','files':len(listing)}),flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=pool.map(lambda item:inspect(item[1],item[0],decisions),sorted(listing.items()))
            for index,(s,r,f) in enumerate(results,1):
                inventory.append(s)
                if r:
                    records.append(r)
                    if f:features[r['image_id']]=f
                if index%5000==0:print(json.dumps({'phase':'decoded','files':index}),flush=True)
        check(len(records)==expected_images,'SOURCE_IMAGE_COUNT')
        check(set(decisions)<={r['source_relative_path'] for r in records},'DECISION_SOURCE_MISSING')
        snapshot=sha(canonical_bytes([SCHEMA,inventory]));by_id={r['image_id']:r for r in records}
        uf=Groups(by_id);edges=[]
        def connect(a,b,kind):
            a,b=sorted((a,b));uf.union(a,b);edges.append(dict(image_id_a=a,image_id_b=b,edge_type=kind))
        for key,kind in [('source_sha256','same_bytes'),('pixel_sha256','same_decoded_pixels'),('normalized_plate','same_transcript_conservative')]:
            buckets=defaultdict(list)
            for r in records:
                if key!='normalized_plate' or PLATE.fullmatch(r[key]):buckets[r[key]].append(r['image_id'])
            for members in buckets.values():
                for other in sorted(members)[1:]:connect(min(members),other,kind)
        print(json.dumps({'phase':'near_frame_and_crop_search'}),flush=True)
        bands=defaultdict(list);near_candidates=near_edges=0
        for iid,f in sorted(features.items()):
            h=f[0];keys=[(0,h&((1<<22)-1)),(1,(h>>22)&((1<<21)-1)),(2,h>>43)]
            candidates={old for key in keys for old in bands[key]}
            for old in sorted(candidates):
                other=features[old]
                if (h^other[0]).bit_count()>2:continue
                near_candidates+=1
                if similar(f,other):connect(iid,old,'near_frame_and_bbox_crop_conservative');near_edges+=1
            for key in keys:bands[key].append(iid)
        components=defaultdict(list)
        for iid in by_id:components[uf.find(iid)].append(iid)
        for members in components.values():
            gid=group_digest(members)
            for iid in members:by_id[iid]['group_id']=gid
        # Remove only repeated decoded pixels with the same bbox; differing boxes stay distinct and flagged.
        dedup=defaultdict(list)
        for r in records:
            if r['status']=='eligible':dedup[(r['pixel_sha256'],r['bbox_xyxy'])].append(r)
        for bucket in dedup.values():
            for r in sorted(bucket,key=lambda x:x['image_id'])[1:]:r['status']='duplicate_excluded'
        eligible=[r for r in records if r['status']=='eligible'];mapping=assignments(eligible,seed)
        for r in eligible:r['partition']=mapping[r['group_id']]
        train=[r for r in eligible if r['partition']=='train'];aq=float(np.quantile([r['area_fraction'] for r in train],.25))
        bq=list(map(float,np.quantile([r['mean_luminance'] for r in train],[.25,.75])))
        print(json.dumps({'phase':'copy_originals','images':len(eligible),'partitions':dict(Counter(r['partition'] for r in eligible))}),flush=True)
        for p in PARTS:
            for kind in ('images','labels'):(stage/('holdout' if p=='test' else 'benchmark_dataset')/kind/p).mkdir(parents=True,exist_ok=True)
        def export(r):
            ext={'JPEG':'.jpg','PNG':'.png'}[r['image_format']];part=r['partition'];prefix='holdout' if part=='test' else 'benchmark_dataset'
            r['image']=f"{prefix}/images/{part}/{r['image_id']}{ext}";r['label']=f"{prefix}/labels/{part}/{r['image_id']}.txt"
            payload=(source/r['source_relative_path']).read_bytes();check(sha(payload)==r['source_sha256'],'SOURCE_CHANGED_BEFORE_COPY')
            (stage/r['image']).write_bytes(payload)
            label=make_label(tuple(map(int,r['bbox_xyxy'].split(','))),r['width'],r['height'],10).encode()
            (stage/r['label']).write_bytes(label);r['label_sha256']=sha(label);r['status']='exported'
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(export,eligible):pass
        fields=list(records[0]);write_csv(stage/'source_records.csv',records,fields);write_csv(stage/'manifest.csv',eligible,fields)
        write_csv(stage/'review_queue.csv',[r for r in records if r['status'] in {'quarantine','rejected'}],fields)
        write_csv(stage/'leakage_edges.csv',edges,['image_id_a','image_id_b','edge_type'])
        write_json(stage/'source_snapshot.json',dict(schema=SCHEMA,snapshot_id=snapshot,source_root=source.as_posix(),records=inventory))
        write_json(stage/'historical_decisions.json',registry)
        slice_rows=[dict(image_id=r['image_id'],group_id=r['group_id'],partition=r['partition'],folder=r['source_folder'],layout=r['layout'],layout_evidence=r['layout_evidence'],
            small_q25=r['area_fraction']<=aq,brightness='dark_relative' if r['mean_luminance']<=bq[0] else 'bright_relative' if r['mean_luminance']>=bq[1] else 'middle') for r in eligible]
        for root,parts in [('benchmark_dataset',{'train','validation'}),('holdout',{'test'})]:
            selected=[r for r in slice_rows if r['partition'] in parts]
            write_csv(stage/root/'evaluation_slices.csv',selected,list(slice_rows[0]))
        (stage/'benchmark_dataset/data.yaml').write_text('train: images/train\nval: images/validation\nnames:\n  0: plate\n',encoding='utf-8')
        policy=dict(schema=SCHEMA,seed=seed,source=source.as_posix(),original_images_transformed=False,source_writes=0,
            normalization='NFC, uppercase, remove listed whitespace/dot/hyphen; explicit corrections only from hash-bound registry',
            registry_sha256=decision_hash,ratios={'train':.8,'validation':.1,'test':.1},ratio_tolerance=.01,
            deduplication='same decoded RGB pixels and identical bbox; other annotations are retained for review',
            near_policy='Frame AND bbox crop dHash<=2, aspect delta<=15%, grayscale thumbnail MAE<=8; conservative candidate edges, not confirmed vehicle identity',
            label_quality='source_unreviewed or explicitly historical; no new human signoff',layout_policy='unknown until visual review; never infer layout from folder',
            slices=dict(area_q25=aq,brightness_q25_q75=bq,threshold_population='train only',claim='relative analytical slices, not COCO small or night/day ground truth'),
            test_policy='new reproducible split under explicit rebuild request; no model run; separate holdout omitted from training YAML; no adversarial OS isolation',
            runtime_readiness='not_checked',train_execution=False,license_status='source provenance retained, usage rights not established by this script')
        write_json(stage/'policy.json',policy)
        write_json(stage/'execution_contract.json',dict(dataset_root=output.as_posix(),data_yaml=(output/'benchmark_dataset/data.yaml').as_posix(),
            train_validation_slices=(output/'benchmark_dataset/evaluation_slices.csv').as_posix(),source_snapshot_sha256=file_sha(stage/'source_snapshot.json'),
            manifest_sha256=file_sha(stage/'manifest.csv'),policy_sha256=file_sha(stage/'policy.json'),status='candidate_exported_pending_label_QA_and_runtime',
            inherited_G19='Previous experiment choices remain historical references; do not treat their old dataset hashes as binding this rebuilt version.'))
        report=dict(source_images=len(records),exported_images=len(eligible),status_counts=dict(Counter(r['status'] for r in records)),
            partitions=dict(Counter(r['partition'] for r in eligible)),partition_groups=dict(Counter(mapping.values())),
            full_graph_groups=len(components),max_full_group_images=max(map(len,components.values())),edge_counts=dict(Counter(e['edge_type'] for e in edges)),
            near_candidates=near_candidates,near_retained=near_edges,historical_decision_records=len(decisions),new_human_reviews=0,training_runs=0)
        write_json(stage/'report.json',report)
        print(json.dumps({'phase':'independent_output_validation'}),flush=True)
        from scripts.vnlp_rebuild_validate import validate
        validation=validate(stage);write_json(stage/'validation.json',validation)
        print(json.dumps({'phase':'final_source_hash_pass'}),flush=True)
        check(set(scan_paths(source))==set(listing),'SOURCE_LISTING_CHANGED')
        def final(r):check(file_sha(source/r['relative_path'])==r['sha256'],'SOURCE_FINAL_HASH_DRIFT')
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(final,inventory):pass
        check(set(scan_paths(source))==set(listing),'SOURCE_FINAL_LISTING_CHANGED')
        check(file_sha(Path(decisions_path))==decision_hash,'REGISTRY_CHANGED')
        shutil.copyfile(Path(__file__),stage/'builder_source.py');shutil.copyfile(Path(__file__).with_name('vnlp_rebuild_validate.py'),stage/'validator_source.py')
        write_json(stage/'provenance.json',dict(client_date_local='2026-10-04',source_snapshot=snapshot,source_hash_passes=2,
            builder_sha256=file_sha(Path(__file__)),validator_sha256=file_sha(Path(__file__).with_name('vnlp_rebuild_validate.py')),
            loaded_helpers={name:file_sha(Path(__file__).with_name(name)) for name in ['vnlp_snapshot.py','vnlp_build_manifest.py','vnlp_normalize_metadata.py','vnlp_convert_labels.py']},
            python=__import__('sys').version,pillow=Image.__version__,numpy=np.__version__,elapsed_seconds=round(time.monotonic()-start,3)))
        (stage/'README.md').write_text('# VNLP rebuilt from raw source\n\nUse benchmark_dataset/data.yaml for detection. Original bytes are preserved; normalize/resize in the model loader. Labels are class 0 plus normalized xywh. Full manifest/provenance and historical decision registry are included. Test is separate in holdout. No new model run or human label signoff. All layout is unknown until visual review; slice definitions are train-derived and analytical. See policy.json, validation.json and QA deliverables in the workspace.\n',encoding='utf-8')
        checksums={p.relative_to(stage).as_posix():file_sha(p) for p in stage.rglob('*') if p.is_file()}
        write_json(stage/'checksums.json',checksums)
        check(not output.exists(),'OUTPUT_APPEARED');stage.rename(output)
        result=dict(output=output.as_posix(),snapshot_id=snapshot,**report,validation=validation)
        print(json.dumps(result),flush=True);return result
    except Exception as exc:
        if not (stage/'failure.json').exists():write_json(stage/'failure.json',dict(error=str(exc)))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--decisions',type=Path,required=True);p.add_argument('--seed',type=int,default=20260923)
    a=p.parse_args();build(a.source,a.output,a.decisions,seed=a.seed)
