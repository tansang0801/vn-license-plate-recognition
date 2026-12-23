"""Leakage evidence graph and owner-approved deterministic group splitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from scripts import data6_ocr_prepare as p

OcrError = p.OcrError
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def group_id(crop_ids: list[str], policy_version: str) -> str:
    return p.digest(['data6-group/1',policy_version,sorted(crop_ids)])


def build_groups(crops: list[dict], edges: list[dict], policy: dict) -> dict[str,str]:
    if len({c['crop_id'] for c in crops}) != len(crops):
        raise OcrError('CROP_DUPLICATE')
    parents = {c['crop_id']:c['crop_id'] for c in crops}

    def find(node):
        parents.setdefault(node,node)
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def union(a,b):
        ra, rb = find(a),find(b)
        parents[max(ra,rb)] = min(ra,rb)

    by_sha = {}
    for crop in crops:
        sha = crop['image_sha256']
        if sha in by_sha:
            union(crop['crop_id'],by_sha[sha])
        by_sha[sha] = crop['crop_id']
    for edge in edges:
        if type(edge['union']) is not bool:
            raise OcrError('INVALID_BOOLEAN',edge['union'])
        if edge.get('status') == 'rejected' and edge['union']:
            raise OcrError('REJECTED_EDGE_UNION',edge)
        if edge['union']:
            union(edge['crop_id_a'],edge['crop_id_b'])
    components = defaultdict(list)
    for crop in crops:
        components[find(crop['crop_id'])].append(crop['crop_id'])
    return {cid:group_id(members,policy['version']) for members in components.values() for cid in members}


def bridge_edges(edges: list[dict]) -> list[list[str]]:
    """Iterative Tarjan traversal avoids recursion limits on large components."""
    adjacent = defaultdict(set)
    for e in edges:
        if e['union']:
            a,b = e['crop_id_a'],e['crop_id_b']
            adjacent[a].add(b)
            adjacent[b].add(a)
    visited, low, parents, bridges = {}, {}, {}, []
    for start in sorted(adjacent):
        if start in visited:
            continue
        visited[start] = low[start] = len(visited)
        parents[start] = None
        stack = [(start, iter(sorted(adjacent[start])))]
        while stack:
            node, iterator = stack[-1]
            other = next(iterator, None)
            if other is None:
                stack.pop()
                parent = parents[node]
                if parent is not None:
                    low[parent] = min(low[parent],low[node])
                    if low[node] > visited[parent]:
                        bridges.append(sorted([parent,node]))
            elif other not in visited:
                parents[other] = node
                visited[other] = low[other] = len(visited)
                stack.append((other,iter(sorted(adjacent[other]))))
            elif other != parents[node]:
                low[node] = min(low[node],visited[other])
    return sorted(bridges)


def join_audit_evidence(snapshot_dir: Path, audit_dir: Path) -> tuple[list[dict],dict]:
    """Join paths to immutable SHA evidence; preserve data6-connected external nodes."""
    snap = p.read_json(snapshot_dir/'source_snapshot.json')
    source = Path(snap['source_root'])
    crops = p.csv_rows(snapshot_dir/'crops_manifest.csv')
    local = {str((source/c['image_relative_path']).resolve()).casefold():c for c in crops}
    inventory = p.csv_rows(audit_dir/'inventory.csv')
    audit_by_path = {}
    for row in inventory:
        key = str(Path(row['path']).resolve()).casefold()
        if key in audit_by_path:
            raise OcrError('AUDIT_DUPLICATE_PATH',row['path'])
        audit_by_path[key] = row
    nodes = {}

    def endpoint(value):
        key = str(Path(value).resolve()).casefold()
        if key not in audit_by_path:
            raise OcrError('EDGE_EVIDENCE_MISSING',value)
        row = audit_by_path[key]
        if row['source'] not in ('data1','data2','data3','data4','data5','data6') or row.get('decode_status') != 'valid_image':
            raise OcrError('EDGE_EVIDENCE_INVALID',value)
        if row['source']=='data6' and key not in local:
            raise OcrError('EDGE_EVIDENCE_MISSING','data6 path outside snapshot: '+value)
        sha = row['sha256']
        if not p.HEX64.fullmatch(sha):
            raise OcrError('EDGE_SHA_MISMATCH',value)
        if key in local:
            if local[key]['image_sha256'] != sha:
                raise OcrError('EDGE_SHA_MISMATCH',value)
            node = local[key]['crop_id']
        else:
            ref = {'path':str(Path(row['path']).resolve()),'sha256':sha,'source':row['source']}
            node = 'external:'+p.digest(ref)
        nodes[node] = {'node_id':node,'path':row['path'],'sha256':sha,'source':row['source']}
        return node

    all_edges = []
    for row in p.csv_rows(audit_dir/'phash_candidate_pairs.csv'):
        a,b = sorted([endpoint(row['path_a']),endpoint(row['path_b'])])
        all_edges.append({'crop_id_a':a,'crop_id_b':b,'type':'phash_candidate','audit_status':row['final_status'],
                          'hamming':int(row['hamming']),'status':'candidate','union':False,
                          'evidence_refs':[nodes[a],nodes[b]],
                          'phash_evidence':{k:row[k] for k in ('phash_a','phash_b') if k in row}})
    for row in p.csv_rows(audit_dir/'near_duplicate_edges.csv'):
        a,b=sorted([endpoint(row['path_a']),endpoint(row['path_b'])])
        all_edges.append({'crop_id_a':a,'crop_id_b':b,'type':'audit_near_candidate','status':'candidate','union':False,
                          'hamming':int(row['hamming']),'evidence_refs':[nodes[a],nodes[b]],
                          'audit_status':'retained_in_prior_audit_requires_policy_or_review'})
    exact = defaultdict(list)
    for row in p.csv_rows(audit_dir/'exact_duplicate_groups.csv'):
        node = endpoint(row['path'])
        if nodes[node]['sha256'] != row['sha256']:
            raise OcrError('EDGE_SHA_MISMATCH',row['path'])
        exact[row['sha256']].append(node)
    for sha, members in sorted(exact.items()):
        members = sorted(set(members))
        for node in members[1:]:
            all_edges.append({'crop_id_a':members[0],'crop_id_b':node,'type':'same_bytes','status':'confirmed',
                              'union':True,'evidence_refs':[nodes[members[0]],nodes[node]]})
    adjacency = defaultdict(set)
    for edge in all_edges:
        a,b = edge['crop_id_a'],edge['crop_id_b']
        adjacency[a].add(b)
        adjacency[b].add(a)
    reached = {c['crop_id'] for c in crops}
    queue = deque(sorted(reached))
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]-reached:
            reached.add(neighbor)
            queue.append(neighbor)
    edges = [e for e in all_edges if e['crop_id_a'] in reached and e['crop_id_b'] in reached]
    return edges, {k:v for k,v in nodes.items() if k in reached and k.startswith('external:')}


def run_graph(snapshot_dir: Path, adjudicated_dir: Path, audit_dir: Path, policy_file: Path, output: Path) -> dict:
    p.load_stage(snapshot_dir,('O01','O02'))
    p.load_stage(adjudicated_dir,('O04','O05'))
    policy = p.read_json(policy_file)
    if policy.get('status') != 'approved':
        raise OcrError('GRAPH_POLICY_UNAPPROVED')
    p.validate_signoff(policy, 'GRAPH_POLICY_UNAPPROVED', 'owner')
    if not policy.get('version') or not policy.get('rationale') or policy.get('scope') != 'data6_connected_audit_graph':
        raise OcrError('GRAPH_POLICY_INVALID')
    if policy.get('candidate_mode') not in ('reviewed_only','union_all_audit_candidates'):
        raise OcrError('GRAPH_POLICY_INVALID','candidate_mode')
    audit_files = ['inventory.csv','phash_candidate_pairs.csv','exact_duplicate_groups.csv','near_duplicate_edges.csv']
    for name in audit_files:
        if policy.get('audit_hashes',{}).get(name) != p.sha_file(audit_dir/name):
            raise OcrError('EDGE_SHA_MISMATCH',name)
    if policy.get('adjudicated_manifest_hash') != p.sha_file(adjudicated_dir/'adjudicated_crops.csv'):
        raise OcrError('GRAPH_POLICY_SCOPE')
    source = Path(p.read_json(snapshot_dir/'source_snapshot.json')['source_root'])
    crops = p.csv_rows(snapshot_dir/'crops_manifest.csv')
    adjudicated = {r['crop_id']:r for r in p.csv_rows(adjudicated_dir/'adjudicated_crops.csv')}
    if set(adjudicated) != {c['crop_id'] for c in crops}:
        raise OcrError('ACCOUNTING_MISMATCH')
    for crop in crops:
        crop.update(adjudicated[crop['crop_id']])
    edges, external = join_audit_evidence(snapshot_dir,audit_dir)
    exact_crops = defaultdict(list)
    for crop in crops:
        exact_crops[crop['image_sha256']].append(crop)
    exact_conflicts = []
    for sha,members in sorted(exact_crops.items()):
        members.sort(key=lambda c:c['crop_id'])
        for crop in members[1:]:
            edges.append({'crop_id_a':members[0]['crop_id'],'crop_id_b':crop['crop_id'],'type':'same_bytes',
                          'status':'confirmed','union':True,'evidence_refs':[{'sha256':sha,'snapshot_id':crop['snapshot_id']}]})
        texts = {c['transcript'] for c in members if c['include_status']=='accepted'}
        if len(texts)>1:
            exact_conflicts.append({'sha256':sha,'crop_ids':[c['crop_id'] for c in members],'transcripts':sorted(texts)})
    reviews = {}
    for decision in policy.get('edge_decisions',[]):
        p.validate_signoff(decision)
        key = tuple(sorted([decision['crop_id_a'],decision['crop_id_b']]))
        if key in reviews or decision.get('status') not in ('confirmed','rejected'):
            raise OcrError('EDGE_DECISION_INVALID',decision)
        reviews[key] = decision
    unresolved = 0
    consumed = set()
    for edge in edges:
        key = (edge['crop_id_a'],edge['crop_id_b'])
        if edge['type'] == 'same_bytes':
            edge['reason'] = 'Exact SHA-256 equality; mandatory union'
        elif key in reviews:
            review = reviews[key]
            edge['status'] = review['status']
            edge['union'] = review['status'] == 'confirmed'
            edge['reason'] = review.get('reason','reviewed')
            edge['review_decision'] = review
            consumed.add(key)
        elif policy.get('candidate_mode') == 'union_all_audit_candidates':
            edge['union'] = True
            edge['reason'] = policy['rationale']
        else:
            unresolved += 1
            edge['reason'] = 'Candidate unresolved; pHash alone is not confirmation'
        edge['graph_policy_version'] = policy['version']
        edge['confidence'] = 'exact' if edge['type']=='same_bytes' else 'policy_or_review'
    if set(reviews)-consumed:
        raise OcrError('EDGE_DECISION_SCOPE',sorted(set(reviews)-consumed))
    if policy.get('same_verified_transcript') not in ('union','separate'):
        raise OcrError('GRAPH_POLICY_INVALID','same_verified_transcript')
    if policy['same_verified_transcript'] == 'union':
        transcripts = defaultdict(list)
        for c in crops:
            if c['include_status']=='accepted':
                transcripts[c['transcript']].append(c['crop_id'])
        for text, members in sorted(transcripts.items()):
            for cid in sorted(members)[1:]:
                edges.append({'crop_id_a':min(members),'crop_id_b':cid,'type':'same_verified_transcript',
                              'status':'policy_retained','union':True,'confidence':'conservative_grouping',
                              'reason':'Verified equal transcript; identity not established',
                              'evidence_refs':[{'transcript':text,'manifest_sha256':p.sha_file(adjudicated_dir/'adjudicated_crops.csv')}],
                              'graph_policy_version':policy['version']})
    groups = build_groups(crops,edges,policy)
    edges.sort(key=lambda e:(e['type'],e['crop_id_a'],e['crop_id_b'],p.digest(e['evidence_refs'])))
    with p.stage(output,'P4',[snapshot_dir,adjudicated_dir,policy_file]+[audit_dir/f for f in audit_files], [source,audit_dir]) as (out,run):
        records = [{'crop_id':c['crop_id'],'group_id':groups[c['crop_id']],'include_status':c['include_status']} for c in crops]
        p.write_csv(out/'image_group_map.csv',['crop_id','group_id','include_status'],records)
        p.write_csv(out/'leakage_edges.csv',['crop_id_a','crop_id_b','type','status','union','confidence','reason','evidence_refs','graph_policy_version'],edges)
        p.write_json(out/'graph_policy.json',policy)
        p.write_json(out/'external_nodes.json',external)
        p.write_json(out/'graph_edges.json',{'edges':edges})
        components = defaultdict(list)
        for c in crops:
            components[groups[c['crop_id']]].append(c)
        report = {'components':[{'group_id':gid,'crop_count':len(cs),'accepted_count':sum(c['include_status']=='accepted' for c in cs)}
                               for gid,cs in sorted(components.items(),key=lambda x:(-len(x[1]),x[0]))],
                  'bridge_edges':bridge_edges(edges),'edge_counts':dict(Counter(e['type'] for e in edges)),
                  'unresolved_candidates':unresolved,'external_node_count':len(external),
                  'exact_transcript_conflicts':exact_conflicts,
                  'cross_VNLP_lineage':'pending_lineage_verification',
                  'classes':dict(Counter(a['class_id'] for a in p.csv_rows(adjudicated_dir/'approved_annotations.csv'))),
                  'layouts':dict(Counter(c['layout'] for c in crops if c['include_status']=='accepted'))}
        p.write_json(out/'component_report.json',report)
        checks = {'status':'BLOCKED' if unresolved or exact_conflicts else 'PASS','gates':{'O06':'PASS','O07':'BLOCKED' if unresolved or exact_conflicts else 'PASS'},
                  'crop_count':len(crops),'group_count':len(components),'retained_edges':sum(e['union'] for e in edges),
                  'unresolved_candidates':unresolved,'policy_hash':p.sha_file(policy_file),
                  'evidence':['graph_edges.json','image_group_map.csv','component_report.json']}
        p.write_json(out/'checks.json',checks)
    return checks


def assign_groups(crops: list[dict], policy: dict) -> dict[str,str]:
    ratios = {key:Fraction(value) for key,value in policy['ratios'].items()}
    if set(ratios) != {'train','val','test'} or sum(ratios.values()) != 1 or any(v<=0 for v in ratios.values()):
        raise OcrError('SPLIT_POLICY_INVALID','ratios')
    groups = defaultdict(list)
    for crop in crops:
        if crop['include_status']=='accepted':
            groups[crop['group_id']].append(crop['crop_id'])
    ordered = sorted(groups)
    random.Random(policy['seed']).shuffle(ordered)
    total = sum(map(len,groups.values()))
    counts = dict.fromkeys(('train','val','test'),0)
    assignment = {}
    for group in ordered:
        size = len(groups[group])
        chosen = min(counts,key=lambda split: sum(abs(Fraction(counts[s]+(size if s==split else 0))-total*ratios[s]) for s in counts))
        counts[chosen] += size
        assignment.update({cid:chosen for cid in groups[group]})
    return assignment


def validate_partition(crops: list[dict], assignment: dict[str,str], retained_edges: list[dict]) -> dict:
    accepted = {c['crop_id']:c for c in crops if c['include_status']=='accepted'}
    if len(accepted) != sum(c['include_status']=='accepted' for c in crops) or set(assignment) != set(accepted):
        raise OcrError('SPLIT_MEMBERSHIP',sorted(set(assignment)^set(accepted)))
    by_group, by_sha = {}, {}
    for cid,split in assignment.items():
        if split not in ('train','val','test'):
            raise OcrError('SPLIT_UNKNOWN',split)
        crop = accepted[cid]
        for field,seen,reason in [('group_id',by_group,'GROUP_LEAKAGE'),('image_sha256',by_sha,'EXACT_CONTENT_LEAKAGE')]:
            if not crop.get(field):
                raise OcrError('GROUP_UNKNOWN',cid)
            key = crop[field]
            if key in seen and seen[key] != split:
                raise OcrError(reason,key)
            seen[key] = split
    for edge in retained_edges:
        if p.bool_value(edge['union']):
            a,b = edge['crop_id_a'],edge['crop_id_b']
            if a in assignment and b in assignment and assignment[a]!=assignment[b]:
                raise OcrError('EDGE_LEAKAGE',edge)
    # Includes quarantine and external bridge paths, not just direct accepted edges.
    components = build_groups(crops,[{**e,'union':p.bool_value(e['union'])} for e in retained_edges],{'version':'partition-check/1'})
    component_splits = {}
    for cid,split in assignment.items():
        gid = components[cid]
        if gid in component_splits and component_splits[gid] != split:
            raise OcrError('EDGE_LEAKAGE',gid)
        component_splits[gid] = split
    return {'status':'PASS','counts':dict(Counter(assignment.values())),'zero_cross_split_ids_groups_exact_content':True}


def run_split(export_dir: Path, graph_dir: Path, policy_file: Path, output: Path) -> dict:
    p.load_stage(export_dir,('O08','O09'))
    p.load_stage(graph_dir,('O06','O07'))
    policy = p.read_json(policy_file)
    if policy.get('status') != 'approved':
        raise OcrError('SPLIT_POLICY_UNAPPROVED')
    p.validate_signoff(policy,'SPLIT_POLICY_UNAPPROVED','owner')
    if policy.get('graph_policy_hash') != p.sha_file(graph_dir/'graph_policy.json') or policy.get('accepted_manifest_hash') != p.sha_file(export_dir/'export_manifest.csv'):
        raise OcrError('SPLIT_POLICY_SCOPE')
    if type(policy.get('seed')) is not int or not policy.get('version'):
        raise OcrError('SPLIT_POLICY_INVALID','seed/version')
    tolerance = Fraction(policy['tolerance'])
    if not 0 <= tolerance <= 1:
        raise OcrError('SPLIT_POLICY_INVALID','tolerance')
    exported = p.csv_rows(export_dir/'export_manifest.csv')
    group_rows = p.csv_rows(graph_dir/'image_group_map.csv')
    all_crops = []
    by_id = {r['crop_id']:r for r in exported}
    for row in group_rows:
        all_crops.append({**row,**by_id.get(row['crop_id'],{}), 'image_sha256':by_id.get(row['crop_id'],{}).get('image_sha256','excluded:'+row['crop_id'])})
    if {r['crop_id'] for r in group_rows if r['include_status']=='accepted'} != set(by_id):
        raise OcrError('ACCOUNTING_MISMATCH')
    assignment = assign_groups(all_crops,policy)
    partition = validate_partition(all_crops,assignment,p.read_json(graph_dir/'graph_edges.json')['edges'])
    n = len(exported)
    ratios = {k:Fraction(v) for k,v in policy['ratios'].items()}
    deviation = {s:str(abs(Fraction(partition['counts'].get(s,0),n)-ratios[s])) for s in ratios} if n else {}
    tolerance_pass = bool(n) and all(Fraction(v)<=tolerance for v in deviation.values())
    with p.stage(output,'P6',[export_dir,graph_dir,policy_file],[]) as (out,run):
        rows = [{'crop_id':r['crop_id'],'group_id':r['group_id'],'split':assignment[r['crop_id']],
                 'image_sha256':r['image_sha256'],'label_sha256':r['label_sha256'],'split_policy_version':policy['version']} for r in exported]
        fields = ['crop_id','group_id','split','image_sha256','label_sha256','split_policy_version']
        p.write_csv(out/'split_manifest.csv',fields,rows)
        p.write_json(out/'split_policy.json',policy)
        for split in ('train','val','test'):
            p.write_csv(out/f'{split}_manifest.csv',fields,[r for r in rows if r['split']==split])
        if tolerance_pass:
            p.write_json(out/'test_seal.json',{'timestamp_utc':p.utc_now(),'test_manifest_sha256':p.sha_file(out/'test_manifest.csv'),
                                               'membership_sha256':p.sha_file(out/'split_manifest.csv'), 'policy_sha256':p.sha_file(out/'split_policy.json')})
        transcripts = p.read_json(export_dir/'transcripts.json')['crops']
        coverage = {s:dict(Counter(str(a['class_id']) for c in transcripts if assignment[c['crop_id']]==s for a in c['annotations'])) for s in ratios}
        classes = sorted({str(a['class_id']) for c in transcripts for a in c['annotations']})
        p.write_json(out/'split_report.json',{'counts':partition['counts'],'ratio_deviation':deviation,'class_counts':coverage,
                                             'missing_classes':{s:[c for c in classes if c not in coverage[s]] for s in ratios},
                                             'layout_counts':{s:dict(Counter(c['layout'] for c in transcripts if assignment[c['crop_id']]==s)) for s in ratios}})
        checks = {'status':'PASS' if tolerance_pass else 'BLOCKED','gates':{'O10':'PASS','O11':'PASS' if tolerance_pass else 'BLOCKED'},
                  'counts':partition['counts'],'ratio_deviation':deviation,'test_sealed':tolerance_pass,
                  'evidence':['split_manifest.csv','split_report.json']}
        p.write_json(out/'checks.json',checks)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    graph,split = sub.add_parser('graph'),sub.add_parser('split')
    for command in (graph,split):
        command.add_argument('--policy',type=Path,required=True)
        command.add_argument('--output',type=Path,required=True)
    for name in ('snapshot','adjudicated','audit'):
        graph.add_argument('--'+name,type=Path,required=True)
    for name in ('export','graph'):
        split.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    result = run_graph(args.snapshot,args.adjudicated,args.audit,args.policy,args.output) if args.command=='graph' else run_split(args.export,args.graph,args.policy,args.output)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
