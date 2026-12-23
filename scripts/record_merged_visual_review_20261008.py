"""Record observations from completed AI visual inspection; never edit dataset."""
from pathlib import Path
import csv
import hashlib
import json

WORK = Path(r'D:\ChatGPT\TLCN-KLTN')
OUT = WORK / 'artifacts/merged-label-check-20261008-v001'
DATA = Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
rows = json.loads((OUT / 'visual-manifest.json').read_text(encoding='utf-8'))
partial_ids = set('N004 N006 N007 N009 N010 N021 N039 N040 N062 N064 N069 N072 N074 N079 N080 N115 N137 N140 N141 N142 N143 N149 N150 N153 N154 N155'.split())
details = {
    'N039': 'Unannotated visible motorbike plate at right frame edge; right portion cropped by frame.',
    'N062': 'Unannotated visible motorbike plate at upper right; upper portion cropped by frame.',
    'N072': 'Unannotated visible motorbike plate at right frame edge; right portion cropped by frame.',
}
cleared = {
    'N085': 'Suspected SUV plate region is occluded by foreground red car. Existing box 6 targets a motorbike plate in doorway, confirmed in zoom.',
    'N094': 'Suspected SUV plate region is occluded by foreground vehicle; no confirmed omission there.',
    'N097': 'Suspected Mercedes front plate region is occluded by foreground van; no confirmed omission there.',
    'V024': 'Tight existing box covers visible characters; slight physical border excluded. No confirmed character truncation after zoom.',
}
review = []
for r in rows:
    sid = r['sample_id']
    observation = 'Existing boxes visually appear to target plates in reviewed overlay; this is not ground-truth certification.'
    status = 'AI_INSPECTED_NO_OBVIOUS_TARGET_MISMATCH'
    if sid in partial_ids:
        observation = details.get(sid, 'Visible partial plate at frame edge appears unannotated; inclusion policy requires review.')
        status = 'PARTIAL_PLATE_COVERAGE_POLICY_PENDING'
    if sid in cleared:
        observation += ' ' + cleared[sid]
    review.append({**r, 'observation': observation, 'review_status': status,
                   'reviewer': 'AI', 'human_verified': False,
                   'detail_evidence': str(OUT / f'{sid}-detail.png') if (OUT / f'{sid}-detail.png').exists() else None})
assert len(rows) == 182 and sum(r['dataset'] == 'archive9' for r in rows) == 158
assert partial_ids <= {r['sample_id'] for r in rows}
assert len(partial_ids) == 26
(OUT / 'visual-review.json').write_text(json.dumps({
    'review_date': '2026-10-08', 'scope': '158 archive9 additions and 24 seeded VNLP train/validation examples; all 16 contact sheets and 8 detail crops viewed.',
    'reviewer': 'AI', 'human_verified': False, 'test_contents_read': 0,
    'limitations': 'Visual sample inspection does not certify all 33800 boxes. Partial/background plate annotation policy is unresolved; 26 flags are review candidates, not a confirmed error rate. Source labels may themselves contain errors.',
    'observations': review,
}, ensure_ascii=False, indent=2), encoding='utf-8')
with (OUT / 'partial-plate-review-queue.csv').open('w', encoding='utf-8-sig', newline='') as f:
    fields = ['sample_id','image','label','source_image','image_sha256','label_sha256','review_status','observation','detail_evidence']
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(r for r in review if r['sample_id'] in partial_ids)
delivery = json.loads((WORK / 'artifacts/vnlp-archive9-merge-20261007-v001/delivery-validation.json').read_text(encoding='utf-8'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
seal = {name: sha(DATA / name) for name in ['master_split.csv', 'checksums.json', 'data.yaml']}
expected = {'master_split.csv': '074344c79d78759bf85d029550229fccc2a5ff7e736cd176d4ceff0afea4c599',
            'checksums.json': '34f87c269c9267ebc06273ccf911bbae7ec40297d9990869097a64145878a9f1',
            'data.yaml': 'bf45d57a814a69e33ad0e13f3f3aa8f493873513679ce2aaa1dda721b8519bab'}
assert seal == expected, seal
summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
summary.update(status='PASS_PAIRING_AND_GEOMETRY_SEMANTIC_REVIEW_PENDING',
               overlays_visually_inspected=182, archive9_visually_inspected=158,
               vnlp_visually_inspected=24, partial_plate_policy_review_candidates=26,
               obvious_wrong_target_boxes_found_in_visual_sample=0,
               semantic_human_signoff=False, sealed_metadata_unchanged=True,
               sealed_metadata_sha256=seal,
               semantic_limit='No full-dataset semantic certification. Partial-plate flags require a consistent annotation policy.')
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: summary[k] for k in ['status','checked_pairs','bbox_count','overlays_visually_inspected','partial_plate_policy_review_candidates','sealed_metadata_unchanged']}, indent=2))
