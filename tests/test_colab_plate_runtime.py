"""Meaningful boundaries and integration checks; no optimizer update/test pixels."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'notebooks'))
import colab_plate_runtime as pr


def test_test_payload_guard_precedes_file_access():
    with patch.object(Path,'resolve',side_effect=AssertionError('Must not resolve test payload')):
        with pytest.raises(ValueError,match='test'):
            pr.payload_path(Path('ignored'),{'partition':'test'},'image')
        with pytest.raises(ValueError,match='test'):
            pr.label_boxes({'root':Path('ignored')},{'partition':'test'})


@pytest.mark.parametrize('bad',['../train.jpg','/root/train.jpg','C:/train.jpg','a\\b.jpg','a//b.jpg'])
def test_rejects_path_traversal_and_windows_paths(bad):
    with pytest.raises(ValueError): pr.safe_relative(bad)


def test_zip_rejects_unknown_holdout_before_extraction(tmp_path):
    archive = tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('holdout/images/test/secret.jpg',b'not read')
    with pytest.raises(ValueError): pr.extract_bundle(archive,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_normalization_is_identity_and_rejects_uint8():
    images = torch.linspace(0,1,3*640*640,dtype=torch.float32).reshape(1,3,640,640)
    batch = {'img':images,'cls':torch.zeros((1,1))}
    result = pr.normalized_batch(batch,torch.device('cpu'))
    assert torch.equal(result['img'],images) and result['img'].max() == 1
    with pytest.raises(ValueError,match='float32'):
        pr.normalized_batch({'img':(images*255).to(torch.uint8)},torch.device('cpu'))


def test_resume_rejects_config_drift():
    old = {'master':'fixed','config':{'batch':8},'pretrained':'official'}
    pr.check_resume_fingerprint(old,deepcopy(old))
    changed = deepcopy(old); changed['config']['batch']=4
    with pytest.raises(ValueError,match='resume'): pr.check_resume_fingerprint(old,changed)


def test_sync_preserves_unstripped_resume_checkpoint(tmp_path):
    run,drive = tmp_path/'run',tmp_path/'drive'
    (run/'weights').mkdir(parents=True)
    (run/'weights/last.pt').write_bytes(b'optimizer-present')
    pr.sync_run(run,drive,preserve_resume=True)
    (run/'weights/last.pt').write_bytes(b'optimizer-stripped')
    pr.sync_run(run,drive)
    assert (drive/'weights/resume-last.pt').read_bytes()==b'optimizer-present'
    assert (drive/'weights/last.pt').read_bytes()==b'optimizer-stripped'


def test_validator_guard_blocks_test_before_native_call():
    Validator = pr.make_validator({})
    obj = object.__new__(Validator)
    obj.args = SimpleNamespace(split='test',augment=False,half=False)
    with pytest.raises(ValueError,match='val'): obj()


def test_bad_class_and_geometry_are_not_repaired(tmp_path):
    # Genuine parsing of hashed fixture payload; original dataset is untouched.
    runtime = PROJECT/'scripts'
    ctx = {'root':tmp_path}
    for text in ('1 0.5 0.5 0.2 0.2','0 0.99 0.5 0.2 0.2','0 0.5 0.5 -0.2 0.2'):
        p=tmp_path/'benchmark_dataset/labels/train/label.txt';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
        row={'partition':'train','label':'benchmark_dataset/labels/train/label.txt','label_sha256':pr.sha256(p),'width':'100','height':'100'}
        # Reuse the already hash-pinned adapter but point its verified read at fixture root.
        from scripts.plate_input_pipeline import read_verified
        with patch.object(pr,'attach_adapter',return_value=(None,read_verified,None)):
            with pytest.raises(ValueError): pr.label_boxes(ctx,row)
        assert p.read_text()==text
