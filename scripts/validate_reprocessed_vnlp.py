"""Independent payload, box, full graph and assignment checker for reprocessing.

Producer is not imported; pixels used only to check frame/format integrity.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from PIL import Image


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate(root, by_id=None):
    root = Path(root)
    metadata = read_rows(root / 'normalized_metadata.csv')
    by_id = by_id or {r['image_id']: r for r in metadata}
    master = read_rows(root / 'master_split.csv')
    group_map = {r['image_id']: r for r in read_rows(root / 'image_group_map.csv')}
    require(len(by_id) == len(metadata) == len(group_map), 'FULL_SOURCE_ACCOUNTING')
    parent = {iid: iid for iid in by_id}
    def find(iid):
        while parent[iid] != iid:
            parent[iid] = parent[parent[iid]]
            iid = parent[iid]
        return iid
    for edge in read_rows(root / 'leakage_edges.csv'):
        if edge['union'] == 'yes':
            a, b = find(edge['image_id_a']), find(edge['image_id_b'])
            parent[max(a, b)] = min(a, b)
    components = defaultdict(set)
    for iid in by_id:
        components[find(iid)].add(group_map[iid]['group_id'])
    require(all(len(gids) == 1 for gids in components.values()) and len(components) == len({g['group_id'] for g in group_map.values()}), 'FULL_GRAPH_REPLAY')
    require(len(master) == len({r['image_id'] for r in master}) and {r['image_id'] for r in master} == {i for i, r in by_id.items() if r['include_status'] == 'accepted_for_next_stage'}, 'ACCEPTED_ACCOUNTING')
    buckets = defaultdict(set)
    max_error = Decimal(0)
    payload_paths = set()
    for row in master:
        source = by_id[row['image_id']]
        require(row['group_id'] == group_map[row['image_id']]['group_id'], 'GROUP_BINDING')
        for key in ('group_id', 'image_sha256'):
            buckets[(key, row[key])].add(row['partition'])
        buckets[('text', source['normalized_plate'])].add(row['partition'])
        image_payload = (root / row['image']).read_bytes()
        require(hashlib.sha256(image_payload).hexdigest() == row['image_sha256'] == source['source_sha256'], 'IMAGE_HASH_BINDING')
        with Image.open(io.BytesIO(image_payload)) as im:
            im.load()
            require(im.size == (int(source['width']), int(source['height'])) and im.format == 'JPEG', 'IMAGE_FRAME')
        label_payload = (root / row['label']).read_bytes()
        require(hashlib.sha256(label_payload).hexdigest() == row['label_sha256'], 'LABEL_HASH_BINDING')
        values = label_payload.decode().split()
        require(len(values) == 5 and values[0] == '0', 'LABEL_FORMAT')
        xc, yc, bw, bh = map(Decimal, values[1:])
        require(all(v.is_finite() for v in (xc, yc, bw, bh)) and bw > 0 and bh > 0, 'LABEL_GEOMETRY')
        corners = (xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2)
        require(all(0 <= v <= 1 for v in corners), 'LABEL_RANGE')
        w, h = int(source['width']), int(source['height'])
        error = max(abs(v * d - Decimal(t)) for v, d, t in zip(corners, (w, h, w, h), source['approved_bbox_xyxy'].split(',')))
        require(error <= Decimal('.5'), 'BBOX_INVERSE')
        max_error = max(max_error, error)
        payload_paths.update((row['image'], row['label']))
    require(all(len(parts) == 1 for parts in buckets.values()), 'CROSS_SPLIT_LEAKAGE')
    files = {p.relative_to(root).as_posix() for base in ('benchmark_dataset', 'holdout') for kind in ('images', 'labels') for p in (root / base / kind).rglob('*') if p.is_file()}
    require(files == payload_paths, 'EXTRA_OR_MISSING_PAYLOAD')
    sizes = Counter(r['group_id'] for r in master)
    totals = [0, 0, 0]
    targets = [Fraction(len(master) * n, 10) for n in (8, 1, 1)]
    mapping = {}
    for gid in sorted(sizes, key=lambda g: (hashlib.sha256(f'20260923\0{g}'.encode()).digest(), g)):
        idx = max(range(3), key=lambda k: targets[k] - totals[k])
        totals[idx] += sizes[gid]
        mapping[gid] = ('train', 'validation', 'test')[idx]
    require(all(r['partition'] == mapping[r['group_id']] for r in master), 'DETERMINISTIC_SPLIT_REPLAY')
    return dict(status='PASS_STRUCTURAL', images=len(master), full_graph_nodes=len(by_id),
                full_graph_groups=len(components), cross_split_group_content_text=0,
                max_bbox_inverse_error_px=str(max_error), payload_files=len(payload_paths),
                semantic_label_QA='incomplete', human_signoff=False, training_runs=0)
