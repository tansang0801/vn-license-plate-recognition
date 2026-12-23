import random
import pytest
from scripts.vnlp_split_dataset import assign_groups, validate_partition


def fixture():
    rows=[dict(image_id=f'i{i}',group_id=f'g{i//2}',image_sha256=f'h{i}') for i in range(100)]
    full={r['image_id']:dict(r) for r in rows}
    full['excluded_bridge']={'group_id':'g0'}
    edges=[dict(image_id_a='i0',image_id_b='excluded_bridge',union='yes',edge_type='near_variant'),
           dict(image_id_a='excluded_bridge',image_id_b='i1',union='yes',edge_type='same_plate')]
    return rows,full,edges


def test_group_integrity_input_order_and_excluded_bridge():
    rows,full,edges=fixture()
    expected=assign_groups(rows)
    random.Random(17).shuffle(rows)
    assert assign_groups(rows)==expected
    result=validate_partition(rows,full,expected,edges)
    assert result['images']=={'train':80,'validation':10,'test':10}
    assert result['retained_full_graph_edges_checked']=={'near_variant':1,'same_plate':1}


def test_rejects_cross_group_retained_edge():
    rows,full,edges=fixture()
    full['excluded_bridge']['group_id']='another'
    with pytest.raises(Exception,match='RETAINED_EDGE_CROSSES_GROUPS'):
        validate_partition(rows,full,assign_groups(rows),edges)


def test_rejects_duplicate_content_across_partitions():
    rows,full,edges=fixture()
    assignment=assign_groups(rows)
    a=next(r for r in rows if assignment[r['group_id']]=='train')
    b=next(r for r in rows if assignment[r['group_id']]=='test')
    b['image_sha256']=a['image_sha256']
    with pytest.raises(Exception,match='EXACT_CONTENT_LEAKAGE'):
        validate_partition(rows,full,assignment,edges)


def test_rejects_duplicate_id_and_infeasible_giant_group():
    rows,full,edges=fixture()
    with pytest.raises(Exception,match='DUPLICATE_ID'):
        assign_groups(rows+[rows[0]])
    for r in rows:
        r['group_id']='giant'
        full[r['image_id']]['group_id']='giant'
    with pytest.raises(Exception,match='RATIO_IMBALANCE|EMPTY_PARTITION'):
        validate_partition(rows,full,assign_groups(rows),[])
