import gzip
import json

import pytest

from notebooks.multiclass_detection.contract import (
    ALL_CLASS_IDS, assert_exportable, export_blockers, map_bdd_category,
    split_conflicts, validate_record,
)
from scripts.audit_multiclass_detection_sources import (
    frame_summary, iter_bdd_frames, run,
)


# ------------------------------------------------------------ class mapping

def test_bdd_motor_alias_and_non_detection_labels():
    assert map_bdd_category('motor') == 2
    assert map_bdd_category('motorcycle') == 2
    assert map_bdd_category('traffic sign') == 5
    assert map_bdd_category('Traffic Sign ') == 5
    assert map_bdd_category('lane') is None
    assert map_bdd_category('person') is None
    assert map_bdd_category('bike') is None
    assert map_bdd_category('traffic light') is None
    assert map_bdd_category(None) is None


def test_nothing_from_bdd_maps_to_plate():
    for name in ['car', 'bus', 'truck', 'motor', 'traffic sign', 'plate', 'license plate']:
        assert map_bdd_category(name) != 0


# ------------------------------------------------------------ records

def obj(oid, cid, box, origin='human_review', confirmed=True):
    return {'object_id': oid, 'class_id': cid, 'bbox_xyxy': box,
            'annotation_origin': origin, 'human_confirmed': confirmed}


def record(**over):
    r = {'image_id': 'img1', 'source_path': 'x.jpg', 'width': 100, 'height': 80,
         'source_dataset': 'vn_fullframe', 'group_id': 'g1', 'split': 'train',
         'annotation_status': 'complete', 'labels_complete_for_classes': list(ALL_CLASS_IDS),
         'objects': [obj('o1', 1, [0, 0, 100, 80]), obj('o2', 0, [20, 50, 40, 60])]}
    r.update(over)
    return r


def test_nested_objects_of_different_classes_are_valid():
    validate_record(record())
    assert export_blockers(record()) == []


@pytest.mark.parametrize('box', [
    [float('nan'), 0, 10, 10], [10, 0, 5, 10], [0, 10, 10, 10],
    [-1, 0, 10, 10], [0, 0, 101, 10], [0, 0, 10], ['a', 0, 1, 1],
])
def test_bad_boxes_rejected(box):
    with pytest.raises(ValueError):
        validate_record(record(objects=[obj('o1', 1, box)]))


@pytest.mark.parametrize('cid', [6, -1, True, '0', 1.0])
def test_class_outside_0_5_rejected(cid):
    with pytest.raises(ValueError):
        validate_record(record(objects=[obj('o1', cid, [0, 0, 5, 5])]))


def test_class_name_must_match_id():
    o = obj('o1', 1, [0, 0, 5, 5]); o['class_name'] = 'truck'
    with pytest.raises(ValueError):
        validate_record(record(objects=[o]))


def test_ai_label_cannot_claim_human_confirmation():
    with pytest.raises(ValueError):
        validate_record(record(objects=[obj('o1', 0, [0, 0, 5, 5], 'AI_visual_review', True)]))
    validate_record(record(objects=[obj('o1', 0, [0, 0, 5, 5], 'AI_visual_review', False)]))


def test_missing_image_file_rejected(tmp_path):
    with pytest.raises(ValueError, match='not found'):
        validate_record(record(source_path=str(tmp_path / 'nope.jpg')), check_files=True)


def test_duplicate_object_ids_rejected():
    with pytest.raises(ValueError):
        validate_record(record(objects=[obj('o1', 1, [0, 0, 5, 5]), obj('o1', 2, [0, 0, 5, 5])]))


def test_pending_plate_check_blocks_export():
    # BDD image: vehicles copied from source, plate not checked yet
    r = record(source_dataset='bdd100k', annotation_status='in_review',
               labels_complete_for_classes=[1, 2, 3, 4, 5],
               objects=[obj('o1', 1, [0, 0, 50, 50], 'BDD100K_source', False)])
    validate_record(r)
    reasons = export_blockers(r)
    assert any('plate' in x for x in reasons)
    with pytest.raises(ValueError):
        assert_exportable([r], check_files=False)


def test_car_only_image_is_not_empty_background():
    r = record(objects=[obj('o1', 1, [0, 0, 50, 50])])
    assert export_blockers(r) == []
    assert r['objects']  # complete, has a car, no plate


def test_model_suggestion_blocks_export():
    r = record(objects=[obj('o1', 0, [0, 0, 5, 5], 'model_suggestion', False)])
    assert any('suggestion' in x for x in export_blockers(r))


def test_split_conflict_in_same_video_detected():
    a = record(image_id='a', group_id='bdd_v1', split='train')
    b = record(image_id='b', group_id='bdd_v1', split='validation')
    c = record(image_id='c', group_id='bdd_v2', split='test')
    assert split_conflicts([a, b, c]) == {'bdd_v1': ['train', 'validation']}
    with pytest.raises(ValueError, match='split across'):
        assert_exportable([a, b, c], check_files=False)


# ------------------------------------------------------------ streaming

@pytest.mark.parametrize('chunk_size', [1, 3, 31, 262144])
def test_streaming_handles_split_unicode_and_strings(tmp_path, chunk_size):
    data = [{'name': 'a-1.jpg', 'attributes': {'scene': 'đường, phố ] "'},
             'labels': [{'poly2d': list(range(200))}]},
            {'name': 'b-2.jpg', 'labels': []}]
    p = tmp_path / 'labels.json'
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8-sig')
    assert list(iter_bdd_frames(p, chunk_size)) == data


def test_streaming_empty_array(tmp_path):
    p = tmp_path / 'e.json'; p.write_text(' [ ] ', encoding='utf-8')
    assert list(iter_bdd_frames(p, 2)) == []


@pytest.mark.parametrize('text', ['[{"name":"a"},]', '[{"name":"a"}', '[{"name":"a"}] garbage',
                                  '[{},{} {}]', '{}', '[7]', ''])
def test_bad_json_fails_closed_with_file_and_frame(tmp_path, text):
    p = tmp_path / 'bad.json'
    p.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError, match=r'bad\.json: frame \d+'):
        list(iter_bdd_frames(p, 3))


def test_oversized_record_stops(tmp_path):
    p = tmp_path / 'big.json'
    p.write_text('[{"name": "' + 'x' * 5000 + '"', encoding='utf-8')
    with pytest.raises(ValueError, match='larger than'):
        list(iter_bdd_frames(p, 64, max_record_bytes=1000))


def test_frame_summary_counts_only_target_boxes():
    frame = {'name': 'v1-a.jpg', 'attributes': {'timeofday': 'night'}, 'labels': [
        {'category': 'car', 'box2d': {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}},
        {'category': 'motor', 'box2d': {'x1': 0, 'y1': 0, 'x2': 5, 'y2': 5}},
        {'category': 'traffic sign', 'box2d': {'x1': 1, 'y1': 1, 'x2': 2, 'y2': 2}},
        {'category': 'person', 'box2d': {'x1': 0, 'y1': 0, 'x2': 5, 'y2': 5}},
        {'category': 'lane', 'poly2d': [[0, 0]]},
        {'category': 'car', 'box2d': {'x1': 5, 'y1': 0, 'x2': 1, 'y2': 5}},  # reversed
    ]}
    s = frame_summary(frame, 'train')
    assert s['counts'] == [0, 1, 1, 0, 0, 1]
    assert s['bad_boxes'] == 1
    assert s['ignored'] == {'person': 1, 'lane': 1}
    assert s['group_id'] == 'bdd_v1-a'


# ------------------------------------------------------------ end to end

def test_run_writes_outputs_on_fixture(tmp_path):
    bdd = tmp_path / 'bdd'
    (bdd / 'labels').mkdir(parents=True)
    img = bdd / 'images' / '100k' / 'val'
    img.mkdir(parents=True)
    (img / 'v1-a.jpg').write_bytes(b'x')
    frames = [
        {'name': 'v1-a.jpg', 'attributes': {'timeofday': 'daytime', 'scene': 'city street'},
         'labels': [{'category': 'bus', 'box2d': {'x1': 0, 'y1': 0, 'x2': 9, 'y2': 9}}]},
        {'name': 'v2-b.jpg', 'attributes': {}, 'labels': []},
    ]
    lab = bdd / 'labels' / 'val.json'
    lab.write_text(json.dumps(frames), encoding='utf-8')
    prov = tmp_path / 'prov.json'
    prov.write_text(json.dumps({'ai_backgrounds': [
        {'source_name': 'v9-z.jpg', 'experiment_partition': 'background_holdout'},
        {'source_name': 'v8-y.jpg', 'experiment_partition': 'train'}],
        'withheld_backgrounds': [{'source_name': 'v7-x.jpg'}]}), encoding='utf-8')
    ckpt = tmp_path / 'best.pt'; ckpt.write_bytes(b'model')
    cfg = tmp_path / 'app.json'; cfg.write_text('{}', encoding='utf-8')
    config = {
        'bdd_root': str(bdd), 'bdd_labels': {'val': str(lab)},
        'background_provenance': str(prov), 'background_contract': str(tmp_path / 'none.json'),
        'fullframe_root': str(tmp_path / 'no-ff'), 'hard_case_roots': [],
        'app_checkpoint': str(ckpt), 'app_config': str(cfg),
        'expected_app_checkpoint_sha256': '0' * 64,
    }
    out = tmp_path / 'out'
    audit = run(config, out)
    s = audit['bdd']['splits']['val']
    assert s['frames'] == 2 and s['frames_missing_image'] == 1
    assert s['frames_with_no_target_class'] == 1
    assert s['boxes_per_class']['bus'] == 1 and s['boxes_per_class']['plate'] == 0
    assert audit['app']['m0_matches_plan'] is False
    assert sorted(audit['bdd_history']['must_stay_out_of_new_train']) == ['v7-x.jpg', 'v9-z.jpg']
    assert audit['train_ready_records'] == 0
    for name in ['source-audit.json', 'class-map.json', 'annotation-policy.md']:
        assert (out / name).is_file()
    with gzip.open(out / 'bdd-frame-index.jsonl.gz', 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert [r['name'] for r in rows] == ['v1-a.jpg', 'v2-b.jpg']
    assert rows[0]['image_exists'] is True and rows[1]['image_exists'] is False
