import json
import math
from pathlib import Path
import pytest
from PIL import Image
from scripts.hard_case_review import HardCaseStore, handler_for


@pytest.fixture
def store(tmp_path):
    return HardCaseStore(tmp_path/'corpus')


def add(store, name='a.png', color='blue'):
    import io
    buf=io.BytesIO(); Image.new('RGB',(120,80),color).save(buf,format='PNG')
    return store.import_bytes(name,buf.getvalue(),{'origin':'test fixture'})


def decision(row, **changes):
    result=dict(image_id=row['image_id'],revision=0,status='approved',boxes=[[10,15,40,35]],
                reviewer='Fixture reviewer',real_confirmed=True,all_instances_confirmed=True,
                group_confirmed=True,group_id=row['group_id'],partition='train',note='')
    result.update(changes)
    return result


def test_no_approval_or_label_on_import(store):
    row=add(store)
    assert row['width']==120 and row['height']==80
    assert store.state()['decisions']=={}
    with pytest.raises(ValueError,match='chưa duyệt'): store.export()
    assert not list((store.root/'labels').glob('*.txt'))


def test_decoded_duplicates_share_id(store):
    row=add(store); other=add(store,'renamed.png')
    assert row['image_id']==other['image_id']
    assert len(store.rows)==1 and len(store.rows[0]['provenance'])==2


@pytest.mark.parametrize('box', [[0,0,0,5],[-1,2,4,8],[0,0,121,10],[0,0,math.nan,10],[True,0,5,5]])
def test_invalid_geometry_rejected(store,box):
    row=add(store)
    with pytest.raises(ValueError): store.submit(decision(row,boxes=[box]))
    assert store.state()['decisions']=={}


@pytest.mark.parametrize('field',['reviewer','real_confirmed','all_instances_confirmed','group_confirmed','partition'])
def test_complete_review_required(store,field):
    row=add(store)
    with pytest.raises(ValueError): store.submit(decision(row,**{field:''}))


def test_background_and_positive_cannot_be_confused(store):
    row=add(store)
    with pytest.raises(ValueError): store.submit(decision(row,status='negative'))
    with pytest.raises(ValueError): store.submit(decision(row,boxes=[]))
    store.submit(decision(row,status='negative',boxes=[]))
    assert store.decisions[row['image_id']]['boxes']==[]


def test_stale_browser_save_rejected_and_persistence(store):
    row=add(store)
    store.submit(decision(row,status='draft'))
    with pytest.raises(ValueError,match='phiên'): store.submit(decision(row))
    again=HardCaseStore(store.root)
    assert again.decisions[row['image_id']]['revision']==1


def test_crop_is_pending_and_inherits_family(store):
    row=add(store)
    child=store.crop(row['image_id'],[60,20,100,60])
    assert child['parent_id']==row['image_id'] and child['group_id']==row['group_id']
    assert child['image_id'] not in store.decisions
    assert child['width']==40 and child['height']==40


def test_crop_suggests_parent_review_group_but_does_not_approve(store):
    row=add(store)
    store.submit(decision(row,group_id='scene_001',partition='validation'))
    child=store.crop(row['image_id'],[60,20,100,60])
    assert child['group_id']=='scene_001' and child['suggested_partition']=='validation'
    assert child['image_id'] not in store.decisions


def test_family_cannot_cross_partitions(store):
    row=add(store); child=store.crop(row['image_id'],[60,20,100,60])
    store.submit(decision(row))
    store.submit(decision(child,status='negative',boxes=[],partition='validation'))
    with pytest.raises(ValueError,match='cảnh|nhóm'): store.export()


def test_source_mutation_blocked(store):
    row=add(store)
    (store.root/row['relative_path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'): store.media(row['image_id'])
    with pytest.raises(ValueError,match='hash'): store.submit(decision(row))


def test_export_is_versioned_normalized_and_background_retained(store):
    row=add(store); val=add(store,'val.png','red')
    store.submit(decision(row))
    store.submit(decision(val,status='negative',boxes=[],partition='validation'))
    output=store.export(); root=Path(output['directory'])
    text=(root/'labels/train'/f"{row['image_id']}.txt").read_text()
    values=text.split(); assert values[0]=='0'
    assert [float(v) for v in values[1:]]==pytest.approx([25/120,25/80,30/120,20/80])
    assert (root/'labels/val'/f"{val['image_id']}.txt").read_text()==''
    assert (root/'images/val'/f"{val['image_id']}.png").is_file()
    assert output['image_count']==2 and Path(output['zip']).is_file()
    second=store.export(); assert output['directory'] != second['directory']


def test_manifest_mutation_rejected_on_reload(store):
    add(store)
    path=store.root/'manifest.json'; data=json.loads(path.read_text())
    data['rows'][0]['width']=999; path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='manifest'): HardCaseStore(store.root)


def test_arbitrary_media_path_not_resolved(store):
    add(store)
    with pytest.raises(KeyError): store.media('../../private')
