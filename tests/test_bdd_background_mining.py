import json
import pytest
from scripts.mine_bdd100k_backgrounds import iter_json_array, balanced_take, annotate_predictions, review_queue, scene_group


@pytest.mark.parametrize('chunk_size', [1, 3, 31, 262144])
def test_streaming_legacy_metadata_handles_split_unicode_and_strings(tmp_path, chunk_size):
    data = [{'name': 'a-1.jpg', 'attributes': {'scene': 'đường, phố ] "'}, 'labels': [{'polygon': list(range(200))}]},
            {'name': 'b-2.jpg', 'labels': []}]
    p = tmp_path / 'metadata.json'
    p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8-sig')
    assert list(iter_json_array(p, chunk_size)) == data


@pytest.mark.parametrize('text', ['[{"name":"a"},]', '[{"name":"a"}', '[{"name":"a"}] garbage', '[{},{} {}]', '{}', '[7]'])
def test_bad_metadata_fails_closed(tmp_path, text):
    p = tmp_path / 'bad.json'
    p.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError):
        list(iter_json_array(p, 3))


def row(name, tod='daytime'):
    return {'name': name, 'attributes': {'timeofday': tod, 'scene': 'city street'},
            'has_traffic_objects': True, 'objects': [], 'predictions': []}


def test_selection_is_deterministic_balanced_and_conservative_for_scene_groups():
    data = [row('a-1.jpg'), row('a-2.jpg'), row('b-1.jpg'), row('c-1.jpg', 'night'), row('d-1.jpg', 'night')]
    chosen = balanced_take(data, 4)
    assert chosen == balanced_take(list(reversed(data)), 4)
    assert len({scene_group(r['name']) for r in chosen}) == 4
    assert {r['attributes']['timeofday'] for r in chosen} == {'daytime', 'night'}


def test_vehicle_overlap_does_not_become_ground_truth_or_approval():
    r = row('a-1.jpg')
    r['objects'] = [{'category': 'car', 'box': [0, 0, 50, 50]}, {'category': 'traffic sign', 'box': [70, 0, 100, 30]}]
    p = annotate_predictions(r, [{'box_clipped_xyxy': [10, 10, 20, 20], 'confidence': .9},
                                 {'box_clipped_xyxy': [75, 5, 90, 20], 'confidence': .8}])
    assert p[0]['vehicle_overlap_fraction'] == 1
    assert not p[0]['outside_annotated_vehicle_candidate']
    assert p[1]['traffic_overlap_fraction'] == 1
    assert p[1]['outside_annotated_vehicle_candidate']
    assert not any(i['confirmed_false_positive'] for i in p)


def test_queue_keeps_model_boxes_as_unverified_suggestions():
    data = [row(f'{i:08x}-1.jpg', 'night' if i % 2 else 'daytime') for i in range(20)]
    for r in data[:10]:
        r['predictions'] = [{'confidence': .8, 'outside_annotated_vehicle_candidate': True}]
    chosen = review_queue(data, 15)
    assert len(chosen) == len({r['name'] for r in chosen}) == 15
    assert all('UNVERIFIED' in r['selection_reason'] for r in chosen)
    assert all('labels' not in r and 'decision' not in r for r in chosen)
