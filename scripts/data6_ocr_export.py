"""Copy accepted crop bytes and export signed multi-class character geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from scripts import data6_ocr_prepare as p

OcrError = p.OcrError
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def serialize_annotations(annotations: list[dict], width: int, height: int, precision: int = 10) -> str:
    lines = []
    for row in sorted(annotations,key=lambda r:r['annotation_id']):
        if type(row['class_id']) is not int or row['class_id'] < 0:
            raise OcrError('CLASS_MAPPING_UNKNOWN',row['class_id'])
        x1,y1,x2,y2 = p.check_bbox(row['bbox_xyxy'],width,height)
        values = [(x1+x2)/(2*width),(y1+y2)/(2*height),(x2-x1)/width,(y2-y1)/height]
        lines.append(str(row['class_id'])+' '+' '.join(format(v,f'.{precision}f') for v in values))
    return '\n'.join(lines)+'\n' if lines else ''


def copy_verified(source: Path, target: Path, expected_sha256: str, stats: dict | None = None) -> int:
    p.no_reparse(source)
    p.no_reparse(target)
    before = source.stat()
    hasher, count = hashlib.sha256(),0
    with source.open('rb') as src, target.open('xb') as dst:
        if p.mechanical.stat_identity(os.fstat(src.fileno())) != p.mechanical.stat_identity(before):
            raise OcrError('SOURCE_DRIFT',str(source))
        for chunk in iter(lambda:src.read(1024*1024),b''):
            hasher.update(chunk)
            count += len(chunk)
            dst.write(chunk)
        after_handle = os.fstat(src.fileno())
    if stats is not None:
        stats['copy_source_reads'] = stats.get('copy_source_reads',0)+1
        stats['copy_source_bytes'] = stats.get('copy_source_bytes',0)+count
    if hasher.hexdigest()!=expected_sha256 or p.mechanical.stat_identity(before)!=p.mechanical.stat_identity(after_handle) or p.mechanical.stat_identity(before)!=p.mechanical.stat_identity(source.stat()):
        raise OcrError('SOURCE_DRIFT',str(source))
    copied = p.hash_file(target)
    if stats is not None:
        stats['copy_verification_reads'] = stats.get('copy_verification_reads',0)+1
        stats['copy_verification_bytes'] = stats.get('copy_verification_bytes',0)+copied[3]
    if copied[2]!=expected_sha256 or copied[0]!=count:
        raise OcrError('IMAGE_HASH_MISMATCH',str(target))
    return count


def run_export(snapshot_dir: Path, adjudicated_dir: Path, graph_dir: Path, output: Path) -> dict:
    p.load_stage(snapshot_dir,('O01','O02'))
    p.load_stage(adjudicated_dir,('O04','O05'))
    p.load_stage(graph_dir,('O06','O07'))
    snapshot = p.read_json(snapshot_dir/'source_snapshot.json')
    source = Path(snapshot['source_root'])
    schema = p.read_json(adjudicated_dir/'character_schema.json')
    if p.read_json(graph_dir/'graph_policy.json').get('adjudicated_manifest_hash')!=p.sha_file(adjudicated_dir/'adjudicated_crops.csv'):
        raise OcrError('GROUP_POLICY_MISMATCH','adjudicated scope')
    p.validate_mapping(schema,p.observed_classes(snapshot_dir))
    if schema['snapshot_id']!=snapshot['snapshot_id']:
        raise OcrError('LINEAGE_HASH_MISMATCH','schema snapshot')
    crops = {c['crop_id']:c for c in p.csv_rows(snapshot_dir/'crops_manifest.csv')}
    statuses = p.csv_rows(adjudicated_dir/'adjudicated_crops.csv')
    groups = p.csv_rows(graph_dir/'image_group_map.csv')
    if len(statuses)!=len(crops) or len(groups)!=len(crops) or {r['crop_id'] for r in statuses}!=set(crops) or {r['crop_id'] for r in groups}!=set(crops):
        raise OcrError('ACCOUNTING_MISMATCH')
    by_group = {r['crop_id']:r for r in groups}
    by_annotation = defaultdict(list)
    for row in p.csv_rows(adjudicated_dir/'approved_annotations.csv'):
        row.update(class_id=int(row['class_id']),row_index=int(row['row_index']),reading_index=int(row['reading_index']),bbox_xyxy=json.loads(row['bbox_xyxy']))
        by_annotation[row['crop_id']].append(row)
    by_decision = {d['decision_id']:d for d in p.read_json(adjudicated_dir/'review_decisions.json')['decisions']}
    estimate = sum(r['size_bytes'] for r in snapshot['records'] if r['role']=='image')
    estimate += sum(int(crops[r['crop_id']]['width'])*int(crops[r['crop_id']]['height'])*3
                    for r in statuses if r['include_status']=='accepted')
    with p.stage(output,'P5',[snapshot_dir,adjudicated_dir,graph_dir],[source],estimate) as (out,run):
        (out/'images').mkdir()
        (out/'labels').mkdir()
        manifest, transcript_records, excluded, overlays = [], [], [], []
        max_error, precisions = Decimal(0),Counter()
        for row in statuses:
            cid = row['crop_id']
            crop = crops[cid]
            if row['include_status'] not in ('accepted','quarantined','rejected') or by_group[cid]['include_status']!=row['include_status']:
                raise OcrError('ACCOUNTING_MISMATCH',cid)
            if row['include_status']!='accepted':
                if by_annotation[cid]:
                    raise OcrError('PARTIAL_CROP_EXPORT',cid)
                excluded.append({**row,'evidence_refs':by_decision.get(row['decision_id'],{}).get('evidence_refs',[])})
                continue
            if not by_group[cid]['group_id'] or row['decision_id'] not in by_decision or not by_annotation[cid]:
                raise OcrError('ACCEPTANCE_INCOMPLETE',cid)
            decision = by_decision[row['decision_id']]
            p.validate_decision(decision,{**crop,'schema_sha256':p.read_json(adjudicated_dir/'checks.json')['schema_sha256']},schema)
            annotations = by_annotation[cid]
            signed = {}
            for a in decision['approved_annotations']:
                aid = a.get('source_annotation_id') or p.digest(['data6-added-annotation/1',cid,decision['decision_id'],a['annotation_key']])
                signed[aid] = a
            if len(signed)!=len(annotations) or set(signed)!={a['annotation_id'] for a in annotations}:
                raise OcrError('DECISION_ANNOTATION_MISMATCH',cid)
            for a in annotations:
                approved = signed[a['annotation_id']]
                if any(a[key]!=approved[key] for key in ('class_id','character','row_index','reading_index')) or p.decimals(a['bbox_xyxy'])!=p.decimals(approved['bbox_xyxy']) or a['decision_id']!=decision['decision_id']:
                    raise OcrError('DECISION_ANNOTATION_MISMATCH',cid)
            if p.ordered_text(annotations)!=row['transcript']:
                raise OcrError('TRANSCRIPT_MISMATCH',cid)
            width,height = int(crop['width']),int(crop['height'])
            # Validator arithmetic is independent; precision selection calls that parser.
            from scripts.data6_ocr_validate import independent_label_geometry
            for precision in range(10,29):
                label_text = serialize_annotations(annotations,width,height,precision)
                try:
                    reconstructed = independent_label_geometry(label_text,width,height)
                except OcrError as exc:
                    if exc.reason=='BBOX_OUT_OF_BOUNDS':
                        continue
                    raise
                expected = sorted(annotations,key=lambda a:a['annotation_id'])
                error = max(abs(actual-reference) for actual_row,expected_row in zip(reconstructed,expected)
                            for actual,reference in zip(actual_row['bbox_xyxy'],p.decimals(expected_row['bbox_xyxy'])))
                if error<=Decimal('.5'):
                    break
            else:
                raise OcrError('PRECISION_BOUNDARY',cid)
            max_error = max(max_error,error)
            precisions[precision]+=1
            image_rel,label_rel = f'images/{cid}.jpg',f'labels/{cid}.txt'
            copy_verified(p.safe_path(source,crop['image_relative_path']),out/image_rel,crop['image_sha256'],run['io'])
            with (out/label_rel).open('xb') as handle:
                handle.write(label_text.encode('utf-8'))
            overlay_rel=f'overlays/{cid}.png'
            overlay_rows=[{**a,'raw_bbox_xyxy':a['bbox_xyxy'],'raw_class_id':a['class_id']} for a in annotations]
            class_map={r['id']:r['character'] for r in schema['class_map'] if r['supported']}
            p.overlay_image(out,{**crop,'image_relative_path':image_rel},overlay_rows,out/overlay_rel,class_map,run['io'])
            overlays.append({'crop_id':cid,'overlay':overlay_rel,'sha256':p.sha_file(out/overlay_rel),'decision_id':row['decision_id']})
            manifest.append({'crop_id':cid,'group_id':by_group[cid]['group_id'],'image':image_rel,'label':label_rel,
                             'image_sha256':crop['image_sha256'],'label_sha256':p.sha_file(out/label_rel),
                             'width':width,'height':height,'decision_id':row['decision_id'],'transcript_ref':cid})
            transcript_records.append({'crop_id':cid,'transcript':row['transcript'],'layout':row['layout'],
                                       'decision_id':row['decision_id'],'annotations':annotations})
        if not manifest:
            raise OcrError('NO_ACCEPTED_CROPS','No OCR dataset exported')
        fields = ['crop_id','group_id','image','label','image_sha256','label_sha256','width','height','decision_id','transcript_ref']
        p.write_csv(out/'export_manifest.csv',fields,manifest)
        p.write_csv(out/'export_overlay_manifest.csv',['crop_id','overlay','sha256','decision_id'],overlays)
        p.write_csv(out/'quarantine_manifest.csv',['crop_id','include_status','decision_id','transcript','layout','reason_codes','evidence_refs'],excluded)
        p.write_json(out/'transcripts.json',{'crops':transcript_records})
        p.write_json(out/'lineage.json',{'snapshot_id':snapshot['snapshot_id'],'source_snapshot_sha256':p.sha_file(snapshot_dir/'source_snapshot.json'),
                                       'schema_sha256':p.sha_file(adjudicated_dir/'character_schema.json'),
                                       'adjudicated_sha256':p.sha_file(adjudicated_dir/'adjudicated_crops.csv'),
                                       'annotations_sha256':p.sha_file(adjudicated_dir/'approved_annotations.csv'),
                                       'decisions_sha256':p.sha_file(adjudicated_dir/'review_decisions.json'),
                                       'graph_policy_sha256':p.sha_file(graph_dir/'graph_policy.json'),
                                       'group_map_sha256':p.sha_file(graph_dir/'image_group_map.csv'),
                                       'graph_edges_sha256':p.sha_file(graph_dir/'graph_edges.json')})
        checks = {'status':'PASS','gates':{'O08':'PASS','O09':'PASS'},'counts':dict(Counter(r['include_status'] for r in statuses)),
                  'exported_crops':len(manifest),'exported_annotations':sum(len(c['annotations']) for c in transcript_records),
                  'max_round_trip_error':str(max_error),'precision_counts':dict(precisions),'io':run['io'],
                  'evidence':['export_manifest.csv','quarantine_manifest.csv','transcripts.json','lineage.json']}
        p.write_json(out/'checks.json',checks)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','adjudicated','graph','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(run_export(args.snapshot,args.adjudicated,args.graph,args.output),ensure_ascii=False))


if __name__=='__main__':
    main()
