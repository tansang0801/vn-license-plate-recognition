"""Independent output validator. No producer label/order/group conversion calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict, deque
from datetime import datetime
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from PIL import Image

# Shared helpers are restricted to mechanical serialization, hashing and path safety.
from scripts.data6_ocr_prepare import OcrError, canonical_bytes, hash_file, safe_path, no_reparse
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    no_reparse(path)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path: Path) -> list[dict]:
    no_reparse(path)
    with path.open(encoding='utf-8-sig',newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not reader.fieldnames or any(None in r or None in r.values() for r in rows):
        raise OcrError('CSV_SCHEMA',str(path))
    return rows


def number(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise OcrError('INVALID_NUMBER',value) from exc
    if not result.is_finite():
        raise OcrError('NON_FINITE_NUMBER',value)
    return result


def independent_label_geometry(text: str, width: int, height: int) -> list[dict]:
    if width<=0 or height<=0:
        raise OcrError('DIMENSION_MISMATCH')
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts)!=5 or not re.fullmatch('[0-9]+',parts[0]):
            raise OcrError('LABEL_FORMAT',line)
        cx,cy,w,h = map(number,parts[1:])
        left,right,top,bottom = cx-w/2,cx+w/2,cy-h/2,cy+h/2
        if not (0<=cx<=1 and 0<=cy<=1 and 0<w<=1 and 0<h<=1 and 0<=left<right<=1 and 0<=top<bottom<=1):
            raise OcrError('BBOX_OUT_OF_BOUNDS',line)
        rows.append({'class_id':int(parts[0]),'bbox_xyxy':[left*width,top*height,right*width,bottom*height]})
    if not rows:
        raise OcrError('EMPTY_LABEL')
    return rows


def validate_dataset(export_dir: Path, adjudicated_dir: Path, graph_dir: Path, split_dir: Path,
                     schema_file: Path) -> dict:
    errors, checksums = [], {}
    counts = {'exported_crops':0,'annotations':0,'decoded_images':0}
    io_stats = {'hash_file_reads':0,'hash_bytes_read':0,'decode_reads':0,'decode_bytes_read':0,'label_parse_reads':0,'label_parse_bytes':0}
    max_error = Decimal(0)

    def fail(reason,path=''):
        errors.append({'reason':reason,'path':str(path)})

    def hashed(path):
        size,mtime,sha,count = hash_file(path)
        io_stats['hash_file_reads']+=1
        io_stats['hash_bytes_read']+=count
        checksums[str(path)] = sha
        return sha

    def equal_hash(path,expected,reason):
        if not path.is_file():
            raise OcrError('PAIR_MISSING',str(path))
        if hashed(path)!=expected:
            raise OcrError(reason,str(path))

    def evidence(record,owner_key='reviewer',reason='DECISION_UNSIGNED'):
        if not all(isinstance(record.get(k),str) and record[k].strip() for k in (owner_key,'decision_id','timestamp_utc')):
            raise OcrError(reason)
        try:
            time = datetime.fromisoformat(record['timestamp_utc'].replace('Z','+00:00'))
        except ValueError as exc:
            raise OcrError(reason,'UTC') from exc
        if time.utcoffset() is None or time.utcoffset().total_seconds()!=0:
            raise OcrError(reason,'UTC')
        refs = record.get('evidence_refs')
        if not refs:
            raise OcrError('EVIDENCE_MISSING')
        for ref in refs:
            path = Path(ref['path'])
            if not path.is_absolute():
                raise OcrError('PATH_ESCAPE',str(path))
            equal_hash(path,ref['sha256'],'EVIDENCE_HASH')

    def artifact_integrity(directory):
        provenance = read_json(directory/'provenance.json')
        listed = set(provenance['output_hashes']) | {'provenance.json','run.jsonl'}
        actual = set()
        for file in directory.rglob('*'):
            no_reparse(file)
            if file.is_file():
                actual.add(file.relative_to(directory).as_posix())
        if actual-listed:
            raise OcrError('UNEXPECTED_FILE',str(directory))
        for rel,sha in provenance['output_hashes'].items():
            # Images/labels are checked per crop below, with specific reason codes.
            if directory==export_dir and rel.startswith(('images/','labels/')):
                continue
            equal_hash(safe_path(directory,rel),sha,'LINEAGE_HASH_MISMATCH')
        for path,sha in provenance['input_hashes'].items():
            equal_hash(Path(path),sha,'LINEAGE_HASH_MISMATCH')
        return provenance

    try:
        for directory in (export_dir,adjudicated_dir,graph_dir,split_dir):
            artifact_integrity(directory)
        lineage = read_json(export_dir/'lineage.json')
        refs = {'schema_sha256':schema_file, 'adjudicated_sha256':adjudicated_dir/'adjudicated_crops.csv',
                'annotations_sha256':adjudicated_dir/'approved_annotations.csv', 'decisions_sha256':adjudicated_dir/'review_decisions.json',
                'graph_policy_sha256':graph_dir/'graph_policy.json', 'group_map_sha256':graph_dir/'image_group_map.csv',
                'graph_edges_sha256':graph_dir/'graph_edges.json'}
        for key,path in refs.items():
            equal_hash(path,lineage[key],'GROUP_POLICY_MISMATCH' if key=='graph_policy_sha256' else 'LINEAGE_HASH_MISMATCH')
        provenance = read_json(adjudicated_dir/'provenance.json')
        snapshots = [Path(path).parent for path in provenance['input_hashes'] if Path(path).name=='provenance.json'
                     and read_json(Path(path)).get('stage')=='P1']
        if len(snapshots)!=1:
            raise OcrError('LINEAGE_HASH_MISMATCH','Snapshot ref')
        snapshot_dir = snapshots[0]
        artifact_integrity(snapshot_dir)
        equal_hash(snapshot_dir/'source_snapshot.json',lineage['source_snapshot_sha256'],'LINEAGE_HASH_MISMATCH')
        snapshot = read_json(snapshot_dir/'source_snapshot.json')
        sid = hashlib.sha256(canonical_bytes({'schema_version':snapshot['schema_version'],'records':snapshot['records']})).hexdigest()
        if sid!=snapshot['snapshot_id'] or sid!=lineage['snapshot_id']:
            raise OcrError('LINEAGE_HASH_MISMATCH','snapshot id')
        source_crops = {c['crop_id']:c for c in read_csv(snapshot_dir/'crops_manifest.csv')}
        for cid,crop in source_crops.items():
            expected_id = hashlib.sha256(('DATA6-OCR\0'+crop['image_relative_path']+'\0'+crop['image_sha256']).encode('utf-8')).hexdigest()
            if cid!=expected_id or crop['snapshot_id']!=sid:
                raise OcrError('LINEAGE_HASH_MISMATCH','crop identity')
            safe_path(snapshot_dir,crop['image_relative_path'])  # Validate relative path only; no source scan.
        original_annotations = defaultdict(dict)
        for row in read_csv(snapshot_dir/'source_annotations.csv'):
            expected_id = hashlib.sha256(canonical_bytes(['data6-source-annotation/1',row['crop_id'],
                                           source_crops[row['crop_id']]['label_sha256'],int(row['line_number'])])).hexdigest()
            if row['annotation_id']!=expected_id:
                raise OcrError('LINEAGE_HASH_MISMATCH','source annotation identity')
            original_annotations[row['crop_id']][row['annotation_id']] = row
        observed = {int(a['raw_class_id']) for rows in original_annotations.values() for a in rows.values() if a['raw_class_id']}
        schema = read_json(schema_file)
        if schema.get('status')!='approved':
            raise OcrError('CLASS_MAPPING_UNAPPROVED')
        evidence(schema,reason='CLASS_MAPPING_UNAPPROVED')
        if schema.get('snapshot_id')!=sid or schema.get('separator_policy')!='characters_only' or schema.get('case_policy')!='preserve':
            raise OcrError('LINEAGE_HASH_MISMATCH','schema scope/text policy')
        mapping = {}
        for row in schema['class_map']:
            if type(row['id']) is not int or type(row['supported']) is not bool or row['id'] in mapping:
                raise OcrError('CLASS_MAPPING_INVALID')
            if row['supported']:
                char = row['character']
                if row['id'] not in observed or not isinstance(char,str) or len(char)!=1 or char!=unicodedata.normalize('NFC',char):
                    raise OcrError('CLASS_MAPPING_INVALID')
                mapping[row['id']]=char
        if set(mapping)!=observed or (len(set(mapping.values()))!=len(mapping) and not schema.get('alias_policy')):
            raise OcrError('CLASS_MAPPING_UNKNOWN')
        statuses = read_csv(adjudicated_dir/'adjudicated_crops.csv')
        if len(statuses)!=len(source_crops) or {c['crop_id'] for c in statuses}!=set(source_crops):
            raise OcrError('ACCOUNTING_MISMATCH')
        counts.update(Counter(r['include_status'] for r in statuses))
        accepted = {r['crop_id']:r for r in statuses if r['include_status']=='accepted'}
        if any(r['include_status'] not in ('accepted','quarantined','rejected') for r in statuses):
            raise OcrError('ACCOUNTING_MISMATCH')
        exported = read_csv(export_dir/'export_manifest.csv')
        if len(exported)!=len(accepted) or {r['crop_id'] for r in exported}!=set(accepted):
            raise OcrError('ACCOUNTING_MISMATCH')
        quarantine = read_csv(export_dir/'quarantine_manifest.csv')
        overlay_rows=read_csv(export_dir/'export_overlay_manifest.csv')
        if len(overlay_rows)!=len(accepted) or {r['crop_id'] for r in overlay_rows}!=set(accepted):
            raise OcrError('EVIDENCE_MISSING','Export overlays')
        for row in overlay_rows:
            if row['overlay']!=f"overlays/{row['crop_id']}.png" or row['decision_id']!=accepted[row['crop_id']]['decision_id']:
                raise OcrError('EVIDENCE_MISSING','Overlay scope')
            equal_hash(safe_path(export_dir,row['overlay']),row['sha256'],'EVIDENCE_HASH')
        expected_excluded = {c['crop_id']:c for c in statuses if c['include_status']!='accepted'}
        if len(quarantine)!=len(expected_excluded) or {r['crop_id'] for r in quarantine}!=set(expected_excluded):
            raise OcrError('ACCOUNTING_MISMATCH')
        for row in quarantine:
            if row['include_status']!=expected_excluded[row['crop_id']]['include_status'] or not json.loads(row['reason_codes']):
                raise OcrError('ACCOUNTING_MISMATCH')
        approved = defaultdict(list)
        for a in read_csv(adjudicated_dir/'approved_annotations.csv'):
            approved[a['crop_id']].append(a)
        if set(approved)!=set(accepted):
            raise OcrError('PARTIAL_CROP_EXPORT')
        decisions = read_json(adjudicated_dir/'review_decisions.json')['decisions']
        by_decision = {d['decision_id']:d for d in decisions}
        if len(by_decision)!=len(decisions) or len({d['crop_id'] for d in decisions})!=len(decisions):
            raise OcrError('DECISION_DUPLICATE')
        transcripts = read_json(export_dir/'transcripts.json')['crops']
        by_transcript = {r['crop_id']:r for r in transcripts}
        if len(by_transcript)!=len(transcripts) or set(by_transcript)!=set(accepted):
            raise OcrError('TRANSCRIPT_MISMATCH')
        expected_files = {'images':set(),'labels':set()}
        for row in exported:
            cid = row['crop_id']
            try:
                image_file,label_file = safe_path(export_dir,row['image']),safe_path(export_dir,row['label'])
                if row['image']!=f'images/{cid}.jpg' or row['label']!=f'labels/{cid}.txt':
                    raise OcrError('PAIR_MISSING',cid)
                if any(file.exists() and file.stat().st_nlink!=1 for file in (image_file,label_file)):
                    raise OcrError('HARDLINK_NOT_ALLOWED',cid)
                expected_files['images'].add(row['image'])
                expected_files['labels'].add(row['label'])
                equal_hash(image_file,row['image_sha256'],'IMAGE_HASH_MISMATCH')
                equal_hash(label_file,row['label_sha256'],'LABEL_HASH_MISMATCH')
                source_crop = source_crops[cid]
                width,height = int(row['width']),int(row['height'])
                if row['image_sha256']!=source_crop['image_sha256'] or (width,height)!=(int(source_crop['width']),int(source_crop['height'])):
                    raise OcrError('LINEAGE_HASH_MISMATCH',cid)
                payload = image_file.read_bytes()
                io_stats['decode_reads']+=1
                io_stats['decode_bytes_read']+=len(payload)
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    if image.size!=(width,height) or image.format!='JPEG':
                        raise OcrError('DIMENSION_MISMATCH',cid)
                counts['decoded_images']+=1
                label_bytes = label_file.read_bytes()
                io_stats['label_parse_reads']+=1
                io_stats['label_parse_bytes']+=len(label_bytes)
                label_rows = independent_label_geometry(label_bytes.decode('utf-8'),width,height)
                annotations = sorted(approved[cid],key=lambda a:a['annotation_id'])
                exported_annotations = sorted(by_transcript[cid]['annotations'],key=lambda a:a['annotation_id'])
                if len(annotations)!=len(exported_annotations) or row['transcript_ref']!=cid:
                    raise OcrError('TRANSCRIPT_MISMATCH',cid)
                for a,ea in zip(annotations,exported_annotations):
                    if any(str(ea[key])!=a[key] for key in ('annotation_id','class_id','character','row_index','reading_index','decision_id','crop_id')) or list(map(number,ea['bbox_xyxy']))!=list(map(number,json.loads(a['bbox_xyxy']))):
                        raise OcrError('TRANSCRIPT_MISMATCH',cid)
                if len(label_rows)!=len(annotations):
                    raise OcrError('ANNOTATION_COUNT_MISMATCH',cid)
                seen_annotation_ids = set()
                for label,a in zip(label_rows,annotations):
                    aid = a['annotation_id']
                    if aid in seen_annotation_ids:
                        raise OcrError('ANNOTATION_ID_CONFLICT',aid)
                    seen_annotation_ids.add(aid)
                    class_id = int(a['class_id'])
                    if label['class_id'] not in mapping or class_id not in mapping or a['character']!=mapping[class_id]:
                        raise OcrError('CLASS_MAPPING_UNKNOWN',cid)
                    if label['class_id']!=class_id:
                        raise OcrError('CLASS_MISMATCH',cid)
                    box = list(map(number,json.loads(a['bbox_xyxy'])))
                    if not (len(box)==4 and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
                        raise OcrError('BBOX_OUT_OF_BOUNDS',cid)
                    error = max(abs(actual-expected) for actual,expected in zip(label['bbox_xyxy'],box))
                    max_error = max(max_error,error)
                    if error>Decimal('.5'):
                        raise OcrError('ROUND_TRIP_ERROR',cid)
                decision = by_decision.get(row['decision_id'],{})
                evidence(decision)
                if decision.get('status') not in ('approved','corrected_in_derived') or decision.get('crop_id')!=cid or decision.get('snapshot_id')!=sid or decision.get('schema_sha256')!=lineage['schema_sha256']:
                    raise OcrError('DECISION_SCOPE',cid)
                if decision.get('visibility_checked') is not True or decision.get('unresolved_characters')!=[]:
                    raise OcrError('CROP_UNRESOLVED',cid)
                if not isinstance(decision.get('ambiguities'),list) or type(decision.get('disagreement')) is not bool:
                    raise OcrError('REVIEW_INCOMPLETE',cid)
                originals = original_annotations[cid]
                if set(decision.get('reviewed_source_annotation_ids',[]))!=set(originals):
                    raise OcrError('REVIEW_INCOMPLETE',cid)
                corrections = {}
                for change in decision.get('corrections') or []:
                    evidence({**decision,'evidence_refs':change.get('evidence_refs',[])})
                    key = change.get('source_annotation_id') or change.get('annotation_key')
                    if key in corrections:
                        raise OcrError('CORRECTION_EVIDENCE',cid)
                    corrections[key]=change['action']
                if corrections and decision['status']!='corrected_in_derived':
                    raise OcrError('DECISION_STATUS',cid)
                derived_decision = {}
                for a in decision['approved_annotations']:
                    source_id = a.get('source_annotation_id')
                    if source_id:
                        key = source_id
                    else:
                        key = hashlib.sha256(canonical_bytes(['data6-added-annotation/1',cid,decision['decision_id'],a['annotation_key']])).hexdigest()
                        if corrections.get(a['annotation_key'])!='add':
                            raise OcrError('CORRECTION_EVIDENCE',cid)
                    if key in derived_decision:
                        raise OcrError('ANNOTATION_ID_CONFLICT',key)
                    derived_decision[key]=a
                if set(derived_decision)!=seen_annotation_ids:
                    raise OcrError('DECISION_ANNOTATION_MISMATCH',cid)
                used = set()
                for a in annotations:
                    da = derived_decision[a['annotation_id']]
                    if any(a[k]!=str(da[k]) for k in ('class_id','row_index','reading_index','character')) or list(map(number,json.loads(a['bbox_xyxy'])))!=list(map(number,da['bbox_xyxy'])) or a['decision_id']!=row['decision_id']:
                        raise OcrError('DECISION_ANNOTATION_MISMATCH',cid)
                    source_id = a['source_annotation_id']
                    if source_id:
                        if source_id not in originals:
                            raise OcrError('ANNOTATION_ID_CONFLICT',source_id)
                        used.add(source_id)
                        original = originals[source_id]
                        changed = original['parse_status']!='valid' or int(original['raw_class_id'])!=int(a['class_id']) or list(map(number,json.loads(original['raw_bbox_xyxy'])))!=list(map(number,json.loads(a['bbox_xyxy'])))
                        if changed and corrections.get(source_id)!='modify':
                            raise OcrError('CORRECTION_EVIDENCE',cid)
                if any(corrections.get(key)!='delete' for key in set(originals)-used):
                    raise OcrError('CORRECTION_EVIDENCE',cid)
                positions = [(int(a['row_index']),int(a['reading_index'])) for a in annotations]
                row_ids = sorted({r for r,i in positions})
                if len(set(positions))!=len(positions) or row_ids!=list(range(len(row_ids))):
                    raise OcrError('ORDER_CONFLICT',cid)
                for r in row_ids:
                    indices = sorted(i for row_index,i in positions if row_index==r)
                    if indices!=list(range(len(indices))):
                        raise OcrError('ORDER_CONFLICT',cid)
                ordered = sorted(annotations,key=lambda a:(int(a['row_index']),int(a['reading_index'])))
                text = ''.join(a['character'] for a in ordered)
                order = [a['source_annotation_id'] or derived_decision[a['annotation_id']]['annotation_key'] for a in ordered]
                if text!=decision['transcript'] or text!=accepted[cid]['transcript'] or text!=by_transcript[cid]['transcript'] or order!=decision['reading_order']:
                    raise OcrError('TRANSCRIPT_MISMATCH',cid)
                if decision['layout']!={1:'one_row',2:'two_rows'}.get(len(row_ids)) or by_transcript[cid]['layout']!=decision['layout']:
                    raise OcrError('LAYOUT_CONFLICT',cid)
                if decision.get('ambiguities') or decision.get('disagreement'):
                    second = decision.get('second_review_ref') or {}
                    evidence(second)
                    if second.get('reviewer')==decision['reviewer'] or second.get('transcript')!=text or second.get('annotations_hash')!=hashlib.sha256(canonical_bytes(decision['approved_annotations'])).hexdigest():
                        raise OcrError('REVIEW_DISAGREEMENT',cid)
                counts['exported_crops']+=1
                counts['annotations']+=len(annotations)
            except (OcrError,OSError,KeyError,ValueError) as exc:
                fail(getattr(exc,'reason',type(exc).__name__),getattr(exc,'detail',cid))
        for folder in ('images','labels'):
            actual = {f.relative_to(export_dir).as_posix() for f in (export_dir/folder).rglob('*') if f.is_file()}
            if actual!=expected_files[folder]:
                fail('UNEXPECTED_FILE',folder)
        policy = read_json(graph_dir/'graph_policy.json')
        if policy.get('status')!='approved':
            raise OcrError('GRAPH_POLICY_UNAPPROVED')
        evidence(policy,'owner','GRAPH_POLICY_UNAPPROVED')
        if policy.get('adjudicated_manifest_hash')!=lineage['adjudicated_sha256']:
            raise OcrError('GROUP_POLICY_MISMATCH')
        group_rows = read_csv(graph_dir/'image_group_map.csv')
        groups = {c['crop_id']:c['group_id'] for c in group_rows}
        if len(group_rows)!=len(source_crops) or set(groups)!=set(source_crops):
            raise OcrError('ACCOUNTING_MISMATCH')
        edges = read_json(graph_dir/'graph_edges.json')['edges']
        external = read_json(graph_dir/'external_nodes.json')
        graph_provenance=read_json(graph_dir/'provenance.json')
        audit_paths={Path(path).name:Path(path) for path in graph_provenance['input_hashes'] if Path(path).suffix=='.csv'}
        for name in ('inventory.csv','phash_candidate_pairs.csv','exact_duplicate_groups.csv','near_duplicate_edges.csv'):
            equal_hash(audit_paths[name],policy['audit_hashes'][name],'EDGE_SHA_MISMATCH')
        audit_inventory={str(Path(row['path']).resolve()).casefold():row for row in read_csv(audit_paths['inventory.csv'])}
        local_paths={str((Path(snapshot['source_root'])/crop['image_relative_path']).resolve()).casefold():crop for crop in source_crops.values()}
        audit_nodes={}
        def audit_node(value):
            key=str(Path(value).resolve()).casefold()
            if key not in audit_inventory:
                raise OcrError('EDGE_EVIDENCE_MISSING',value)
            row=audit_inventory[key]
            if key in local_paths:
                crop=local_paths[key]
                if row['sha256']!=crop['image_sha256']:
                    raise OcrError('EDGE_SHA_MISMATCH',value)
                node=crop['crop_id']
            else:
                ref={'path':str(Path(row['path']).resolve()),'sha256':row['sha256'],'source':row['source']}
                node='external:'+hashlib.sha256(canonical_bytes(ref)).hexdigest()
            audit_nodes[node]={'path':row['path'],'sha256':row['sha256'],'source':row['source']}
            return node
        expected_candidates=[]
        audit_adjacent=defaultdict(set)
        for filename,kind in (('phash_candidate_pairs.csv','phash_candidate'),('near_duplicate_edges.csv','audit_near_candidate')):
            for row in read_csv(audit_paths[filename]):
                a,b=sorted([audit_node(row['path_a']),audit_node(row['path_b'])])
                expected_candidates.append((a,b,kind,int(row['hamming'])))
                audit_adjacent[a].add(b); audit_adjacent[b].add(a)
        exact_nodes=defaultdict(list)
        for row in read_csv(audit_paths['exact_duplicate_groups.csv']):
            node=audit_node(row['path'])
            if audit_nodes[node]['sha256']!=row['sha256']:
                raise OcrError('EDGE_SHA_MISMATCH',row['path'])
            exact_nodes[row['sha256']].append(node)
        exact_pairs=[]
        for ids in exact_nodes.values():
            ids=sorted(set(ids))
            for node in ids[1:]:
                exact_pairs.append((ids[0],node))
                audit_adjacent[ids[0]].add(node); audit_adjacent[node].add(ids[0])
        reached=set(groups); queue=deque(sorted(reached))
        while queue:
            node=queue.popleft()
            for other in audit_adjacent[node]-reached:
                reached.add(other); queue.append(other)
        required_candidates=Counter(pair for pair in expected_candidates if pair[0] in reached and pair[1] in reached)
        actual_candidates=Counter((e['crop_id_a'],e['crop_id_b'],e['type'],e['hamming']) for e in edges if e['type'] in ('phash_candidate','audit_near_candidate'))
        if required_candidates!=actual_candidates:
            raise OcrError('EDGE_EVIDENCE_MISSING','Audit candidate completeness')
        expected_external={n for n in reached if n.startswith('external:')}
        if set(external)!=expected_external:
            raise OcrError('EDGE_EVIDENCE_MISSING','External node completeness')
        for node,ref in external.items():
            if any(ref[key]!=audit_nodes[node][key] for key in ('path','sha256','source')):
                raise OcrError('EDGE_SHA_MISMATCH',node)
        actual_exact={(e['crop_id_a'],e['crop_id_b']) for e in edges if e['type']=='same_bytes' and e['union']}
        if any(pair not in actual_exact for pair in exact_pairs if pair[0] in reached and pair[1] in reached):
            raise OcrError('EDGE_EVIDENCE_MISSING','Exact evidence completeness')
        adjacent = defaultdict(set)
        by_sha = defaultdict(list)
        for c in source_crops.values():
            by_sha[c['image_sha256']].append(c['crop_id'])
        for ids in by_sha.values():
            if len({accepted[c]['transcript'] for c in ids if c in accepted})>1:
                raise OcrError('EXACT_TRANSCRIPT_CONFLICT')
            for cid in ids[1:]:
                adjacent[ids[0]].add(cid)
                adjacent[cid].add(ids[0])
        if policy.get('same_verified_transcript')=='union':
            by_text=defaultdict(list)
            for cid,crop in accepted.items():
                by_text[crop['transcript']].append(cid)
            for ids in by_text.values():
                for cid in ids[1:]:
                    adjacent[ids[0]].add(cid)
                    adjacent[cid].add(ids[0])
        for e in edges:
            a,b = e['crop_id_a'],e['crop_id_b']
            if any(n not in groups and n not in external for n in (a,b)) or type(e['union']) is not bool:
                raise OcrError('EDGE_EVIDENCE_MISSING')
            if e['graph_policy_version']!=policy['version'] or (e['status']=='rejected' and e['union']):
                raise OcrError('GROUP_POLICY_MISMATCH')
            if e['type']=='same_bytes' and not e['union']:
                raise OcrError('GROUP_POLICY_MISMATCH')
            if e['type'] in ('phash_candidate','audit_near_candidate'):
                if e['status']=='candidate' and (not e['union'] or policy.get('candidate_mode')!='union_all_audit_candidates'):
                    raise OcrError('UNRESOLVED_CANDIDATE')
                if e['status'] in ('confirmed','rejected'):
                    evidence(e.get('review_decision',{}))
            if e['union']:
                adjacent[a].add(b)
                adjacent[b].add(a)
        visited = set()
        for cid in sorted(groups):
            if cid in visited:
                continue
            component,queue = set(),deque([cid])
            while queue:
                node = queue.popleft()
                if node in component:
                    continue
                component.add(node)
                queue.extend(adjacent[node]-component)
            visited.update(component)
            local = sorted(component & set(groups))
            expected_group = hashlib.sha256(canonical_bytes(['data6-group/1',policy['version'],local])).hexdigest()
            if any(groups[c]!=expected_group for c in local):
                raise OcrError('GROUP_POLICY_MISMATCH')
        split_policy = read_json(split_dir/'split_policy.json')
        if split_policy.get('status')!='approved':
            raise OcrError('SPLIT_POLICY_UNAPPROVED')
        evidence(split_policy,'owner','SPLIT_POLICY_UNAPPROVED')
        if split_policy['graph_policy_hash']!=lineage['graph_policy_sha256'] or split_policy['accepted_manifest_hash']!=hashed(export_dir/'export_manifest.csv'):
            raise OcrError('SPLIT_POLICY_SCOPE')
        split_rows = read_csv(split_dir/'split_manifest.csv')
        if len(split_rows)!=len(accepted) or {r['crop_id'] for r in split_rows}!=set(accepted):
            raise OcrError('SPLIT_MEMBERSHIP')
        image_splits,group_splits = {},{}
        export_by_id = {r['crop_id']:r for r in exported}
        for row in split_rows:
            cid = row['crop_id']
            if row['split'] not in ('train','val','test') or row['split_policy_version']!=split_policy['version']:
                raise OcrError('SPLIT_UNKNOWN')
            if row['group_id']!=groups[cid] or export_by_id[cid]['group_id']!=groups[cid]:
                raise OcrError('GROUP_POLICY_MISMATCH')
            for field in ('image_sha256','label_sha256'):
                if row[field]!=export_by_id[cid][field]:
                    raise OcrError('LINEAGE_HASH_MISMATCH')
            for key,seen,reason in [(row['group_id'],group_splits,'GROUP_LEAKAGE'),(row['image_sha256'],image_splits,'EXACT_CONTENT_LEAKAGE')]:
                if key in seen and seen[key]!=row['split']:
                    raise OcrError(reason,key)
                seen[key]=row['split']
        split_counts = Counter(r['split'] for r in split_rows)
        ratios = {s:Fraction(r) for s,r in split_policy['ratios'].items()}
        if set(ratios)!={'train','val','test'} or sum(ratios.values())!=1 or any(v<=0 for v in ratios.values()):
            raise OcrError('SPLIT_POLICY_INVALID')
        if not split_rows or any(abs(Fraction(split_counts[s],len(split_rows))-ratios[s])>Fraction(split_policy['tolerance']) for s in ratios):
            raise OcrError('SPLIT_TOLERANCE')
        for split in ('train','val','test'):
            rows = read_csv(split_dir/f'{split}_manifest.csv')
            if rows!=[r for r in split_rows if r['split']==split]:
                raise OcrError('SPLIT_MEMBERSHIP')
        seal = read_json(split_dir/'test_seal.json')
        equal_hash(split_dir/'test_manifest.csv',seal['test_manifest_sha256'],'TEST_SEAL_MISMATCH')
        equal_hash(split_dir/'split_manifest.csv',seal['membership_sha256'],'TEST_SEAL_MISMATCH')
        equal_hash(split_dir/'split_policy.json',seal['policy_sha256'],'TEST_SEAL_MISMATCH')
        counts['groups'] = len(set(groups.values()))
        counts['splits'] = dict(split_counts)
    except (OcrError,OSError,KeyError,ValueError) as exc:
        fail(getattr(exc,'reason',type(exc).__name__),getattr(exc,'detail',str(exc)))
    status = 'FAIL' if errors else 'PASS'
    return {'status':status,'errors':errors,'counts':counts,'max_round_trip_error':str(max_error),
            'io':io_stats,'checksums':checksums,'gates':{'O12':status,'O13':status,'O14':'BLOCKED','O15':'BLOCKED'}}


def run_validation(export_dir: Path, adjudicated_dir: Path, graph_dir: Path, split_dir: Path,
                   schema_file: Path, output: Path, protocol_policy: Path | None = None,
                   approval_file: Path | None = None) -> dict:
    # The stage publisher is mechanical I/O only; no producer validation is reused.
    from scripts.data6_ocr_prepare import stage,write_json,sha_file,validate_signoff
    result = validate_dataset(export_dir,adjudicated_dir,graph_dir,split_dir,schema_file)
    inputs=[export_dir,adjudicated_dir,graph_dir,split_dir,schema_file]
    inputs.extend(path for path in (protocol_policy,approval_file) if path is not None)
    with stage(output,'P7',inputs,[]) as (out,run):
        run['io']=result['io']
        locks = {name:sha_file(path) for name,path in {'dataset':export_dir/'export_manifest.csv','schema':schema_file,
                 'groups':graph_dir/'image_group_map.csv','graph_policy':graph_dir/'graph_policy.json',
                 'split':split_dir/'split_manifest.csv','test_seal':split_dir/'test_seal.json'}.items() if path.is_file()}
        protocol = {'schema_version':'data6-evaluation-protocol/1','status':'draft','locks':locks,
                    'metrics':['character_detection_mAP','plate_exact_match','CER_micro'],
                    'CER':'sum(Levenshtein(prediction,ground_truth))/sum(ground_truth_character_count)',
                    'text_policy':'signed schema characters_only and preserve',
                    'slices':['layout','blur_reviewed','class_rare','class_absent_unsupported'],
                    'slice_definitions':{'layout':'signed review layout','blur_reviewed':'pending_owner_decision',
                                         'class_rare':'report class frequency; threshold pending_owner_decision',
                                         'class_absent_unsupported':'zero source support; no evaluation claim'},
                    'uncertainty':'bootstrap_by_leakage_group',
                    'runtime':'pending_owner_decision','weights':'pending_owner_decision','budget':'pending_owner_decision',
                    'quality_thresholds':'pending_owner_decision','augmentation':'pending_owner_decision',
                    'usage_provenance':'pending_source_evidence','cross_VNLP_lineage':'pending_lineage_verification',
                    'model_results':None}
        if protocol_policy and result['status']=='PASS':
            policy = read_json(protocol_policy)
            validate_signoff(policy,owner_key='owner')
            if policy.get('status')!='approved' or policy.get('locks')!=locks or any(k not in policy for k in ('runtime','weights','budget','quality_thresholds','augmentation')):
                raise OcrError('PROTOCOL_SCOPE')
            protocol.update(policy)
            result['gates']['O14']='PASS'
        write_json(out/'protocol_draft.json',protocol)
        approval = {'status':'pending_owner_decision','locks':locks,'protocol_sha256':sha_file(out/'protocol_draft.json')}
        if approval_file and result['gates']['O14']=='PASS':
            approval = read_json(approval_file)
            validate_signoff(approval,owner_key='owner')
            if approval.get('status')!='approved' or approval.get('locks')!=locks or approval.get('protocol_sha256')!=sha_file(out/'protocol_draft.json') or approval.get('scope') not in ('internal_pilot_conditional','end_to_end') or not approval.get('usage_provenance'):
                raise OcrError('APPROVAL_SCOPE')
            if approval['scope']=='end_to_end' and approval.get('cross_VNLP_lineage')!='verified':
                raise OcrError('APPROVAL_SCOPE','VNLP lineage')
            result['gates']['O15']='PASS'
        write_json(out/'approval_record.json',approval)
        write_json(out/'validation.json',result)
        write_json(out/'checksums.json',result['checksums'])
        write_json(out/'checks.json',{'status':'FAIL' if result['errors'] else ('PASS' if all(v=='PASS' for v in result['gates'].values()) else 'BLOCKED'),
                                     'gates':result['gates'],'evidence':['validation.json','protocol_draft.json','approval_record.json']})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export','adjudicated','graph','split','schema','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protocol-policy',type=Path)
    parser.add_argument('--approval',type=Path)
    args = parser.parse_args()
    result = run_validation(args.export,args.adjudicated,args.graph,args.split,args.schema,args.output,args.protocol_policy,args.approval)
    print(json.dumps({k:v for k,v in result.items() if k!='checksums'},ensure_ascii=False))
    if result['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
