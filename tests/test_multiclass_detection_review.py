import gzip
import json
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from notebooks.multiclass_detection.contract import validate_record
from scripts.multiclass_detection_review import (
    Conflict, ReviewStore, export_reviewed_records, serve, write_gallery,
)
from scripts.prepare_multiclass_detection_review import build_review_queue, new_record

ALL = [0, 1, 2, 3, 4, 5]


def make_store(tmp_path, records):
    root = tmp_path / 'q'
    (root / 'records').mkdir(parents=True)
    for r in records:
        (root / 'records' / f"{r['image_id']}.json").write_text(json.dumps(r), encoding='utf-8')
    (root / 'queue.json').write_text(json.dumps({'order': [r['image_id'] for r in records]}))
    return root


def bdd_rec(tmp_path, iid='bdd_a'):
    img = tmp_path / f'{iid}.jpg'
    Image.new('RGB', (200, 100)).save(img)
    car = {'object_id': 'b1', 'class_id': 1, 'class_name': 'car', 'bbox_xyxy': [10, 10, 120, 90],
           'annotation_origin': 'BDD100K_source', 'human_confirmed': False, 'reviewer': 'BDD100K'}
    return new_record(iid, img, 200, 100, 'bdd100k_train', 'bdd_a', ['train', 'validation', 'test'],
                      [car], [1, 2, 3, 4, 5], {str(c): {'by': 'BDD100K', 'kind': 'source'} for c in range(1, 6)}, {})


def decision(objs, checked=ALL, status='complete', kind='human', reviewer='sang'):
    return {'reviewer': reviewer, 'reviewer_kind': kind, 'status': status,
            'labels_complete_for_classes': checked, 'objects': objs}


def test_stale_revision_conflicts_and_keeps_data(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    before = (root / 'records' / 'bdd_a.json').read_text()
    with pytest.raises(Conflict):
        s.submit_review('bdd_a', 5, decision([]))
    assert (root / 'records' / 'bdd_a.json').read_text() == before
    s.submit_review('bdd_a', 0, decision([], ALL[1:], 'in_review'))
    with pytest.raises(Conflict):
        s.submit_review('bdd_a', 0, decision([], ALL[1:], 'in_review'))


def test_complete_requires_all_six_classes_and_export_skips_partial(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    with pytest.raises(ValueError, match='plate'):
        s.submit_review('bdd_a', 0, decision([], [1, 2, 3, 4, 5]))
    s.submit_review('bdd_a', 0, decision([], [1, 2, 3, 4, 5], 'in_review'))
    assert export_reviewed_records(root) == []


def test_class_name_mismatch_and_bad_class_rejected(tmp_path):
    s = ReviewStore(make_store(tmp_path, [bdd_rec(tmp_path)]))
    with pytest.raises(ValueError):
        s.submit_review('bdd_a', 0, decision([{'class_id': 1, 'class_name': 'truck', 'bbox_xyxy': [0, 0, 5, 5]}]))
    with pytest.raises(ValueError):
        s.submit_review('bdd_a', 0, decision([{'class_id': 7, 'bbox_xyxy': [0, 0, 5, 5]}]))
    with pytest.raises(ValueError):
        s.submit_review('bdd_a', 0, decision([{'class_id': 1, 'bbox_xyxy': [0, 0, 500, 5]}]))


def test_car_only_complete_exports_with_car_not_empty(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    car = s.get('bdd_a')['objects'][0]
    rec = s.submit_review('bdd_a', 0, decision([car]))
    o = rec['objects'][0]
    # human accepted the BDD box: provenance kept, now human-confirmed
    assert o['annotation_origin'] == 'human_review' and o['source_origin'] == 'BDD100K_source'
    assert o['human_confirmed'] is True and o['object_id'] == 'b1'
    out = export_reviewed_records(root)
    assert len(out) == 1 and [x['class_id'] for x in out[0]['objects']] == [1]
    assert rec['class_checks']['0']['kind'] == 'human'


def test_ai_review_roundtrip_stays_unconfirmed(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    car = s.get('bdd_a')['objects'][0]
    plate = {'class_id': 0, 'bbox_xyxy': [40, 60, 70, 70]}
    rec = s.submit_review('bdd_a', 0, decision([car, plate], kind='ai', reviewer='Claude AI'))
    by_cls = {o['class_id']: o for o in rec['objects']}
    assert by_cls[0]['annotation_origin'] == 'AI_visual_review' and by_cls[0]['human_confirmed'] is False
    assert by_cls[1]['annotation_origin'] == 'BDD100K_source' and by_cls[1]['human_confirmed'] is False
    assert rec['class_checks']['0']['kind'] == 'ai'
    again = ReviewStore(root).get('bdd_a')
    validate_record(again)
    assert all(o['human_confirmed'] is False for o in again['objects'])


def test_ai_cannot_claim_human_confirmation(tmp_path):
    s = ReviewStore(make_store(tmp_path, [bdd_rec(tmp_path)]))
    with pytest.raises(ValueError):
        s.submit_review('bdd_a', 0, decision([{'class_id': 0, 'bbox_xyxy': [1, 1, 5, 5],
                                               'human_confirmed': True}], kind='ai'))
    with pytest.raises(ValueError):
        s.submit_review('bdd_a', 0, decision([], kind='robot'))


def test_edited_box_records_edit_and_history(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    rec = s.submit_review('bdd_a', 0, decision([{'object_id': 'b1', 'class_id': 3, 'bbox_xyxy': [10, 10, 130, 90]}],
                                               ALL[1:], 'in_review'))
    o = rec['objects'][0]
    assert o['class_id'] == 3 and o['edited_from']['class_id'] == 1 and o['source_origin'] == 'BDD100K_source'
    lines = (root / 'history.jsonl').read_text(encoding='utf-8').splitlines()
    assert json.loads(lines[0])['previous']['revision'] == 0
    assert rec['history'][-1]['reviewer'] == 'sang'


def test_unknown_or_path_like_ids_rejected(tmp_path):
    s = ReviewStore(make_store(tmp_path, [bdd_rec(tmp_path)]))
    for bad in ['../x', 'a/b', 'C:x', '', 'nope']:
        with pytest.raises(KeyError):
            s.get(bad)


def test_http_roundtrip_and_conflict(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    httpd = serve(root, port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f'http://127.0.0.1:{httpd.server_address[1]}'
    try:
        st = json.loads(urllib.request.urlopen(base + '/api/state').read())
        assert st['records'][0]['image_id'] == 'bdd_a'
        assert urllib.request.urlopen(base + '/api/image?id=bdd_a').read()[:2] == b'\xff\xd8'
        assert b'6' in urllib.request.urlopen(base + '/').read()

        def post(rev):
            body = json.dumps({'image_id': 'bdd_a', 'expected_revision': rev,
                               'decision': decision([], ALL[1:], 'in_review')}).encode()
            req = urllib.request.Request(base + '/api/decision', body, {'Content-Type': 'application/json'})
            return urllib.request.urlopen(req)

        assert json.loads(post(0).read())['record']['revision'] == 1
        with pytest.raises(urllib.error.HTTPError) as e:
            post(0)
        assert e.value.code == 409
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + '/api/image?id=..%2Fx')
        assert e.value.code == 404
    finally:
        httpd.shutdown()


def test_suggestions_served_read_only(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    s = ReviewStore(root)
    assert s.suggestions('bdd_a') == []
    sd = root / 'ai-review-20261106-v001' / 'suggestions'
    sd.mkdir(parents=True)
    (sd / 'bdd_a.json').write_text(json.dumps({'suggestions': [
        {'class_id': 0, 'conf': 0.4, 'bbox_xyxy': [1, 2, 30, 12], 'model': 'M0'}]}))
    got = s.suggestions('bdd_a')
    assert got == [{'index': 0, 'class_id': 0, 'conf': 0.4, 'bbox_xyxy': [1, 2, 30, 12], 'model': 'M0'}]
    assert s.get('bdd_a')['objects'][0]['object_id'] == 'b1'  # record untouched
    with pytest.raises(KeyError):
        s.suggestions('../bdd_a')
    httpd = serve(root, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{httpd.server_address[1]}'
        body = json.loads(urllib.request.urlopen(base + '/api/suggestions?id=bdd_a').read())
        assert body['suggestions'][0]['model'] == 'M0'
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + '/api/suggestions?id=nope')
        assert e.value.code == 404
    finally:
        httpd.shutdown()


def test_gallery_written(tmp_path):
    root = make_store(tmp_path, [bdd_rec(tmp_path)])
    out = write_gallery(root)
    assert 'bdd_a' in out.read_text(encoding='utf-8')


# ------------------------------------------------------------ queue builder

def test_queue_builder_on_fixtures(tmp_path):
    # BDD fixture
    bdd = tmp_path / 'bdd'
    for split in ['train', 'val']:
        (bdd / 'images' / '100k' / split).mkdir(parents=True)
    frames = {'train': [], 'val': []}
    index = []
    for split, names in [('train', ['m1', 'm2', 'x1', 'used']), ('val', ['v1'])]:
        for n in names:
            Image.new('RGB', (64, 48)).save(bdd / 'images' / '100k' / split / f'{n}.jpg')
            cat = 'motor' if n.startswith('m') else 'car'
            frames[split].append({'name': f'{n}.jpg', 'attributes': {'timeofday': 'night'},
                                  'labels': [{'category': cat, 'id': 3, 'box2d': {'x1': 1, 'y1': 1, 'x2': 70, 'y2': 20}},
                                             {'category': 'lane', 'poly2d': []}]})
            index.append({'name': f'{n}.jpg', 'bdd_split': split, 'group_id': f'bdd_{n}',
                          'timeofday': 'night', 'image_exists': True,
                          'counts': [0, 0 if cat == 'motor' else 1, 1 if cat == 'motor' else 0, 0, 0, 0]})
    labels = {}
    for split in frames:
        labels[split] = tmp_path / f'{split}.json'
        labels[split].write_text(json.dumps(frames[split]))
    idx = tmp_path / 'index.jsonl.gz'
    with gzip.open(idx, 'wt', encoding='utf-8') as f:
        for r in index:
            f.write(json.dumps(r) + '\n')
    audit = tmp_path / 'audit.json'
    audit.write_text(json.dumps({'bdd_history': {'per_image_roles': {'used.jpg': ['background_train']}}}))
    # VN fixtures
    hc = tmp_path / 'hc'
    (hc / 'originals').mkdir(parents=True)
    Image.new('RGB', (100, 80)).save(hc / 'originals' / 'a.png')
    (hc / 'manifest.json').write_text(json.dumps({'rows': [
        {'image_id': 'a', 'relative_path': 'originals/a.png', 'width': 100, 'height': 80}]}))
    (hc / 'review-progress.json').write_text(json.dumps({'decisions': {
        'a': {'status': 'approved', 'all_instances_confirmed': True, 'boxes': [[1, 1, 20, 10]],
              'reviewer': 'sang', 'group_id': 'g_a'}}}))
    web = tmp_path / 'web'
    (web / 'unreviewed').mkdir(parents=True)
    Image.new('RGB', (50, 40)).save(web / 'unreviewed' / '0001-x.jpg')
    ann = tmp_path / 'ann.json'
    ann.write_text(json.dumps({'annotator': 'Codex', 'images': {
        '1': {'index': 1, 'file': 'unreviewed/0001-x.jpg', 'width': 50, 'height': 40, 'status': 'labeled',
              'boxes_xyxy': [[2, 2, 10, 8]], 'group_id': 'w1'},
        '2': {'index': 2, 'file': 'unreviewed/0001-x.jpg', 'width': 50, 'height': 40,
              'status': 'needs_review', 'boxes_xyxy': []}}}))
    ff = tmp_path / 'ff'
    (ff / 'ai-review-20261025-v001').mkdir(parents=True)
    (ff / 'originals').mkdir()
    Image.new('RGB', (30, 30)).save(ff / 'originals' / 'f.png')
    (ff / 'manifest.json').write_text(json.dumps({'rows': [
        {'image_id': 'f', 'relative_path': 'originals/f.png', 'width': 30, 'height': 30}]}))
    (ff / 'ai-review-20261025-v001' / 'annotations.json').write_text(json.dumps({'items': [
        {'image_id': 'f', 'status': 'negative', 'boxes': []},
        {'image_id': 'f', 'status': 'uncertain', 'boxes': []}]}))
    cfg = {
        'out': str(tmp_path / 'out'), 'seed': 's', 'bdd_root': str(bdd),
        'bdd_labels': {k: str(v) for k, v in labels.items()}, 'frame_index': str(idx),
        'source_audit': str(audit),
        'bdd_train_quota': {'motorcycle': 1, 'bus': 1, 'truck': 1, 'fill': 5},
        'bdd_val_quota': {'motorcycle': 1, 'fill': 5},
        'vn_hardcase_root': str(hc), 'vn_web_root': str(web), 'vn_web_annotations': str(ann),
        'vn_fullframe_root': str(ff),
    }
    out = build_review_queue(cfg)
    q = json.loads((out / 'queue.json').read_text(encoding='utf-8'))
    ids = set(q['order'])
    assert ids == {'vn_a', 'web_0001-x', 'ff_f', 'bdd_m1', 'bdd_m2', 'bdd_x1', 'bdd_v1'}
    s = ReviewStore(out)
    a = s.get('vn_a')
    assert a['objects'][0]['annotation_origin'] == 'human_review' and a['labels_complete_for_classes'] == [0]
    assert 'test' not in a['allowed_splits']
    w = s.get('web_0001-x')
    assert w['objects'][0]['human_confirmed'] is False
    m = s.get('bdd_m1')
    assert m['objects'][0]['class_id'] == 2 and m['objects'][0]['bbox_xyxy'] == [1.0, 1.0, 64.0, 20.0]
    assert m['labels_complete_for_classes'] == [1, 2, 3, 4, 5]
    assert s.get('bdd_v1')['allowed_splits'] == ['validation', 'test']
    assert all(s.get(i)['annotation_status'] == 'pending' for i in ids)
    with pytest.raises(FileExistsError):
        build_review_queue(cfg)
