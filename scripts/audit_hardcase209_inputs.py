"""Bind user-corrected v2 package to existing parent pixel audit, preserving flags."""
from pathlib import Path
import sys,json,hashlib,zipfile
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
import colab_hardcase_finetune as p
ART=ROOT/'artifacts/hardcase-finetune-20261016-v002'
PACKAGE=Path('D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/package')
PARENT=Path('D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001')

def main():
    rows,checks=p.validate_supplement(PACKAGE)
    archive=PACKAGE.parent/'detection_supplement_209_20261016_v002.zip'
    assert p.sha256(archive)==p.SUPPLEMENT_ZIP_SHA
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(checks)|{'checksums.json'}
    index_path=ROOT/'artifacts/hardcase-finetune-20261016-v001/old-train-validation-pixels.json'
    assert p.sha256(index_path)=='16848ca427d959f8dcf1d35a9c0732eed0866034afb46db5af3b26c0efab6ac9'
    old=json.loads(index_path.read_text());lookup={r['pixel_sha256']:r for r in old}
    matches=[];pixels=set()
    for r in rows:
        with Image.open(PACKAGE/r['export_image']) as im:
            rgb=im.convert('RGB');assert rgb.size==(r['width'],r['height'])
            digest=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
        assert digest not in pixels;pixels.add(digest)
        if digest in lookup: matches.append({'new':r['image_id'],'old':lookup[digest]['image_id']})
    assert matches==[]
    assert p.sha256(PARENT/'master_split.csv')==p.base.SEALED['master_split.csv']
    assert p.sha256(PARENT/'checksums.json')=='34f87c269c9267ebc06273ccf911bbae7ec40297d9990869097a64145878a9f1'
    flags=[dict(image_id=r['image_id'],prior_status=r.get('prior_annotation_status','user_reviewed'),
                overlap=r.get('overlap_screen',{}).get('integration_status','previously_screened'))
           for r in rows if r.get('prior_annotation_status') not in (None,'labeled') or
           r.get('overlap_screen',{}).get('integration_status','candidate_new_train')!='candidate_new_train']
    audit=dict(schema='hardcase-integration-audit/2',parent_master_sha256=p.base.SEALED['master_split.csv'],
        supplement_manifest_sha256=p.SUPPLEMENT_MANIFEST_SHA,supplement_zip_sha256=p.SUPPLEMENT_ZIP_SHA,
        supplement_checksums_sha256=p.SUPPLEMENT_CHECKSUMS_SHA,
        supplement_old_pixel_matches=matches,full_old_train_validation_hash_decode_pixel_images=33665,
        old_pixel_audit_cached=True,old_pixel_index_sha256=p.sha256(index_path),
        included_ids=sorted(r['image_id'] for r in rows),supplement_images=209,supplement_boxes=639,
        old_human_reviewed=74,new_AI_localized=135,draft_labels=50,previously_excluded_reincluded=5,
        eval_or_related_phash_flags_retained=14,no_auto_filter=True,test_payload_reads=0,
        same_scene_independence_proved=False,validation_independence_not_guaranteed=True,
        source_review_flags=flags,new_counts=dict(train=30151,validation=3723),
        note='All supplied209 included once, not209+74. Flags retained; source-byte/pHash are screens, not confirmed duplicates. Do not claim clean independent validation or all labels human-reviewed.')
    p.json_write(ART/'integration-audit.json',audit)
    p.json_write(ART/'source-review-flags.json',flags)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('included_ids','source_review_flags')},indent=2))

if __name__=='__main__':main()
