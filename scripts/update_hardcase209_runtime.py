"""One-time bounded adaptation of the existing fine-tune runtime to the supplied v2 ZIP."""
from pathlib import Path

p=Path(__file__).resolve().parents[1]/'notebooks/colab_hardcase_finetune.py'
s=p.read_text(encoding='utf-8')
s=s.replace('Frozen 74-image addition','Frozen 209-image combined addition')
s=s.replace("VERSION = 'hardcase-finetune/1'","VERSION = 'hardcase-finetune/2'")
s=s.replace('7c4f21e6460d217c00a7d76142d639c2b5afc9de0674d3aa49f82060e4f6b183','3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2')
s=s.replace('91ecebaa7ce4c76992a5f70280366a3ec8cb6086ed50af1f4dec2099a1819848','9737677539adadf1f150456787acb8332f72668582ade815111a4cbdd8a02d70')
s=s.replace('d4d01770ea90ab89ff09688c7b8fbc6d632dd30e3bf95ef2dbecd188800deba9','da259ee364662b8e55677bec7c16bcdf7f54b3981cc640d86bef97443c61e5d9')
start=s.index('def validate_supplement(');end=s.index('\n\ndef write_manifest',start)
s=s[:start]+'''def validate_supplement(root):
    root=Path(root)
    require(sha256(root/'manifest.json')==SUPPLEMENT_MANIFEST_SHA,'SUPPLEMENT_MANIFEST_HASH')
    require(sha256(root/'checksums.json')==SUPPLEMENT_CHECKSUMS_SHA,'SUPPLEMENT_CHECKSUMS_HASH')
    checks=json.loads((root/'checksums.json').read_text(encoding='utf-8'))
    for rel,digest in checks.items():
        base.safe_relative(rel)
        require(sha256(root/rel)==digest,f'SUPPLEMENT_HASH:{rel}')
    obj=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    rows=obj['rows']
    require(obj['schema']=='combined-plate-train-supplement/2' and len(rows)==209,'SUPPLEMENT_VERSION_COUNT')
    require(len({r['image_id'] for r in rows})==209,'SUPPLEMENT_DUPLICATE_IDS')
    require(len({r['decoded_pixel_sha256'] for r in rows})==209,'SUPPLEMENT_DUPLICATE_PIXELS')
    human=0;ai=0;draft=0;overlap=0
    for r in rows:
        d=r['decision']
        require(r['included'] is True and d['partition']=='train' and d['group_id'].strip(),'SUPPLEMENT_INCLUSION_SPLIT')
        if r['annotation_origin']=='user_reviewed':
            require(r['human_approved'] is True and d['status']=='approved' and d['reviewer'].strip()
                    and all(d[k] is True for k in ('real_confirmed','all_instances_confirmed','group_confirmed'))
                    and d['image_sha256']==r['image_sha256'],'SUPPLEMENT_HUMAN_DECISION')
            human+=1
        else:
            require(r['annotation_origin']=='ai_visual_localization' and r['human_approved'] is False
                    and r['user_requested_inclusion'] is True and d['status']=='included_by_user_request'
                    and d['detector_boxes_used'] is False,'SUPPLEMENT_AI_PROVENANCE')
            ai+=1;draft+=r['prior_annotation_status']=='needs_review'
            overlap+=r['overlap_screen']['integration_status']!='candidate_new_train'
        for key,prefix,exts in [('export_image','images/train/',{'.png','.jpg','.jpeg','.webp'}),('export_label','labels/train/',{'.txt'})]:
            rel=base.safe_relative(r[key]);path=Path(rel)
            require(rel.startswith(prefix) and path.stem==r['image_id'] and path.suffix.lower() in exts,'SUPPLEMENT_SPLIT_PATH')
        require(checks[r['export_image']]==r['image_sha256'] and checks[r['export_label']]==r['label_sha256'],'SUPPLEMENT_ROW_HASH')
        text=(root/r['export_label']).read_text(encoding='ascii')
        values=np.asarray([v.split()[1:] for v in text.splitlines() if v.strip()],dtype=float)
        require(values.shape==(len(d['boxes']),4) and len(values)>0,'SUPPLEMENT_LABEL_COUNT')
        require(all(v.split()[0]=='0' for v in text.splitlines() if v.strip()),'SUPPLEMENT_CLASS')
        wh=np.array([r['width'],r['height']]);lo=(values[:,:2]-values[:,2:]/2)*wh;hi=(values[:,:2]+values[:,2:]/2)*wh
        xyxy=np.column_stack((lo,hi))
        require(np.isfinite(xyxy).all() and (values[:,2:]>0).all() and (lo>=-1e-5).all() and (hi<=wh+1e-5).all()
                and np.max(np.abs(xyxy-np.asarray(d['boxes'])))<1e-4,'SUPPLEMENT_LABEL_ROUNDTRIP')
    require((human,ai,draft,overlap)==(74,135,50,14),'SUPPLEMENT_PROVENANCE_COUNTS')
    require(sum(len(r['decision']['boxes']) for r in rows)==639,'SUPPLEMENT_BOX_COUNT')
    return rows,checks
'''+s[end:]
old="""        expected = {'manifest.json', 'receipt.json', 'checksums.json', 'data.yaml'}
        expected |= {r[k] for r in rows for k in ('export_image', 'export_label')}"""
new="""        raw_checks=z.read('checksums.json')
        require(hashlib.sha256(raw_checks).hexdigest()==SUPPLEMENT_CHECKSUMS_SHA,'SUPPLEMENT_CHECKSUMS_HASH')
        expected=set(json.loads(raw_checks))|{'checksums.json'}"""
assert old in s;s=s.replace(old,new)
s=s.replace('hc20261014_','hc20261016v2_').replace('hc20261014:','hc20261016v2:')
s=s.replace("+'.png'","+Path(r['export_image']).suffix.lower()")
s=s.replace('supplement-20261014-224825-e23a4c2b','combined-supplement-20261016-v002-all135')
for old,new in [('30016','30151'),('33739','33874'),('34104','34439'),('images=74, boxes=304','images=209, boxes=639'),('supplement_train=74','supplement_train=209'),('74/30151','209/30151'),("== 74 and all","== 209 and all"),('supplement_images=74,supplement_boxes=304','supplement_images=209,supplement_boxes=639'),("dataset_version='20261016-hardcases-v001'","dataset_version='20261016-hardcases-v002'")]: s=s.replace(old,new)
s=s.replace("supplement_status='human-approved'","supplement_status='74 human-reviewed +135 AI-localized; flags retained'")
s=s.replace("note='Training-set diagnostic only on additions; no independent hard-case evaluation set or background negatives yet.'","note='All 209 included once:74 human-reviewed +135 AI-localized,50draft/14overlap flags retained. Not independent evaluation; no negative backgrounds.'")
s=s.replace("        runtime=VERSION, images=209, boxes=639)","        runtime=VERSION, images=209, boxes=639)")
p.write_text(s,encoding='utf-8')
print(p)
