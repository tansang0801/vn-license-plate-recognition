"""Boundary/resume fixtures: no trainer.train or optimizer.step is called locally."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import random
import sys
import zipfile
import numpy as np
import pytest
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'notebooks'))
import colab_hardcase_finetune as pr
from ultralytics.utils.torch_utils import ModelEMA,EarlyStopping


def test_test_payload_guard_before_path_access():
    with patch.object(Path,'resolve',side_effect=AssertionError('test filesystem access')):
        with pytest.raises(ValueError): pr.sample_row({'root':Path('unused')},{'partition':'test'})
    with pytest.raises(ValueError): pr.make_loader({},'test',1)
    Validator=pr.make_validator({});v=object.__new__(Validator)
    v.args=SimpleNamespace(split='test',augment=False,half=False)
    with pytest.raises(ValueError): v()


def test_checksum_wrong_archive_fails_before_extract(tmp_path):
    archive=tmp_path/'wrong.zip';archive.write_bytes(b'not a ZIP')
    with pytest.raises(ValueError,match='SUPPLEMENT_ZIP_HASH'):
        pr.extract_supplement(archive,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_missing_archive_path_is_actionable(tmp_path):
    with pytest.raises(ValueError,match='ARCHIVE_NOT_FOUND'):
        pr.stage(tmp_path/'missing.zip',tmp_path/'data',tmp_path/'local.zip','parent')


def test_normalization_is_identity_and_uint8_rejected():
    x=torch.linspace(0,1,3*640*640).reshape(1,3,640,640)
    assert torch.equal(pr.normalized_batch({'img':x},torch.device('cpu'))['img'],x)
    with pytest.raises(ValueError): pr.normalized_batch({'img':(x*255).to(torch.uint8)},torch.device('cpu'))


def test_rng_roundtrip_all_cpu_sources():
    before=pr.rng_state()
    random.seed(918);np.random.seed(918);torch.manual_seed(918)
    saved=pr.rng_state()
    expected=(random.random(),np.random.rand(3),torch.rand(3))
    pr.restore_rng(saved)
    actual=(random.random(),np.random.rand(3),torch.rand(3))
    assert pr.state_equal(expected,actual)
    pr.restore_rng(before)


def fixture_trainer(path):
    # Tiny manually populated state is an IO fixture, never a training run.
    cfg={'epochs':20,'seed':20261007,'augmentation_profile':'B'}
    Trainer=pr.make_trainer({'config':cfg})
    t=object.__new__(Trainer)
    t.model=torch.nn.Linear(3,2)
    t.optimizer=torch.optim.SGD(t.model.parameters(),lr=.001,momentum=.937)
    for index,p in enumerate(t.model.parameters()):
        t.optimizer.state[p]['momentum_buffer']=torch.full_like(p,1.234567+index)
    t.scheduler=torch.optim.lr_scheduler.LambdaLR(t.optimizer,lambda epoch:1.-epoch*.01)
    t.scheduler.last_epoch=4
    t.scaler=torch.amp.GradScaler('cuda',enabled=False)
    t.ema=ModelEMA(t.model);t.ema.updates=14
    t.stopper=EarlyStopping(patience=5)
    t.stopper.best_epoch=3;t.stopper.best_fitness=.75
    t.epoch=4;t.global_step=14;t.best_fitness=.75;t.fitness=.75;t.metrics={'fixture':0.}
    t.args=SimpleNamespace(close_mosaic=0,model='fixture-only-resume.pt')
    t.wdir=path/'weights';t.save_dir=path;t.last=t.wdir/'last.pt';t.best=t.wdir/'best.pt'
    t.read_results_csv=lambda:{'epoch':[5]}
    t._aug_counts=dict(seen_images=0,optimizer_updates=0)
    t._aug_examples=[];t._lr_min=[.001];t._lr_max=[.001]
    path.mkdir(exist_ok=True,parents=True)
    pr.json_write(path/'run-fingerprint.json',{'fixture_only':True})
    t.save_model()
    return Trainer,t,torch.load(t.wdir/'resume-last.pt',map_location='cpu',weights_only=False)


def test_full_checkpoint_keeps_fp32_training_ema_and_optimizer(tmp_path):
    _,t,c=fixture_trainer(tmp_path/'run')
    pr.validate_resume_checkpoint(c,{'fixture_only':True},20)
    assert pr.state_equal(c['training_model_state'],t.model.state_dict())
    assert pr.state_equal(c['ema'].state_dict(),t.ema.ema.state_dict())
    assert pr.state_equal(c['optimizer'],t.optimizer.state_dict())
    assert all(v['momentum_buffer'].dtype==torch.float32 for v in c['optimizer']['state'].values())
    assert pr.sha256(t.last)==pr.sha256(t.wdir/'resume-last.pt')
    assert c['global_step']==14 and c['sampler']['next_epoch']==5


def test_native_resume_restores_actual_model_optimizer_scheduler_rng_stopper(tmp_path):
    Trainer,t,c=fixture_trainer(tmp_path/'run')
    expected_rng=c['rng'];before_rng=pr.rng_state()
    resumed=object.__new__(Trainer)
    resumed.save_dir=t.save_dir;resumed.resume=True;resumed.epochs=20;resumed.args=t.args
    resumed.model=torch.nn.Linear(3,2)
    resumed.optimizer=torch.optim.SGD(resumed.model.parameters(),lr=.9,momentum=.1)
    resumed.scheduler=torch.optim.lr_scheduler.LambdaLR(resumed.optimizer,lambda epoch:1.-epoch*.01)
    resumed.scaler=torch.amp.GradScaler('cuda',enabled=False)
    resumed.ema=ModelEMA(resumed.model);resumed.stopper=EarlyStopping(patience=5)
    class Sampler:
        def set_epoch(self,epoch): self.epoch=epoch
    resumed.train_loader=SimpleNamespace(sampler=Sampler())
    resumed.resume_training(c)
    # Native _setup_train rewrites last_epoch; restore_extra is intentionally later.
    resumed.scheduler.last_epoch=999
    resumed.restore_extra()
    assert pr.state_equal(resumed.model.state_dict(),c['training_model_state'])
    assert pr.state_equal(resumed.ema.ema.state_dict(),c['ema'].state_dict())
    assert pr.state_equal(resumed.optimizer.state_dict(),c['optimizer'])
    assert pr.state_equal(resumed.scheduler.state_dict(),c['scheduler'])
    assert pr.state_equal(vars(resumed.stopper),c['stopper'])
    assert pr.state_equal(pr.rng_state(),expected_rng)
    assert resumed.global_step==14 and resumed.train_loader.sampler.epoch==5 and resumed.start_epoch==5
    pr.restore_rng(before_rng)


@pytest.mark.parametrize('field',['optimizer','scheduler','rng','sampler','stopper','training_model_state','ema'])
def test_resume_missing_state_rejected(tmp_path,field):
    _,_,c=fixture_trainer(tmp_path/'run');c.pop(field)
    with pytest.raises(ValueError): pr.validate_resume_checkpoint(c,{'fixture_only':True},20)


def test_resume_stripped_completed_and_config_drift_rejected(tmp_path):
    _,_,c=fixture_trainer(tmp_path/'run')
    for bad in ({**c,'epoch':-1},{**c,'epoch':19},{**c,'optimizer':None},{**c,'run_fingerprint':{'changed':1}},
                {**c,'resume_schema':'hardcase-finetune/1'}):
        with pytest.raises(ValueError): pr.validate_resume_checkpoint(bad,{'fixture_only':True},20)
    with pytest.raises(ValueError): pr.check_resume_fingerprint({'batch':8},{'batch':16})


def test_published_generation_survives_partial_root_overwrite(tmp_path):
    _,t,c=fixture_trainer(tmp_path/'run')
    (t.save_dir/'results.csv').write_text('epoch,fixture\n5,0\n')
    drive=tmp_path/'drive'
    pr.sync_run(t.save_dir,drive,preserve_resume=True)
    good=pr.latest_resume(drive)
    assert good.is_file() and pr.sha256(good)==pr.sha256(t.wdir/'resume-last.pt')
    (drive/'weights/resume-last.pt').write_bytes(b'interrupted root overwrite')
    assert pr.latest_resume(drive)==good
    # Immutable generations cannot be silently accepted after corruption.
    good.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='GENERATION_HASH'): pr.latest_resume(drive)


def test_completed_status_blocks_further_resume(tmp_path):
    drive=tmp_path/'drive';drive.mkdir()
    pr.json_write(drive/'training-status.json',{'status':'completed'})
    with pytest.raises(ValueError,match='RUN_COMPLETED'): pr.latest_resume(drive)


def test_budget_and_sampling_not_silently_scaled():
    cfg=dict(imgsz=640,run_root='run',run_id='fixture',epochs=20,batch=8,nbs=8,patience=5,
             seed=20261007,workers=2,device='cpu',augmentation_profile='B',
             geometry_augmentation=pr.geometry.DEFAULT,lr0=.001,lrf=.1,warmup_epochs=1.)
    args=pr.training_args({'config':cfg,'yaml':'fixture.yaml'},Path('already-existing.pt'))
    assert args['optimizer']=='SGD' and args['lr0']==.001 and args['nbs']==8
    assert args['amp'] is False and args['hsv_v']==0 and args['scale']==0 and args['degrees']==0
    with pytest.raises(ValueError): pr.training_args({'config':{**cfg,'nbs':64},'yaml':'fixture.yaml'},Path('existing.pt'))


def test_supplement_checksums_cannot_be_rewritten_to_bless_tamper(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    (tmp_path/'checksums.json').write_text('{"changed":"also changed"}')
    with patch.object(pr,'SUPPLEMENT_MANIFEST_SHA',pr.sha256(tmp_path/'manifest.json')):
        with pytest.raises(ValueError,match='SUPPLEMENT_CHECKSUMS_HASH'): pr.validate_supplement(tmp_path)


def test_existing_run_is_not_overwritten(tmp_path):
    ctx={'config':{'run_root':str(tmp_path/'runs'),'run_id':'existing'}}
    (tmp_path/'runs/existing').mkdir(parents=True)
    initial=tmp_path/'initial.pt';initial.write_bytes(b'fixture init')
    with patch.object(pr,'fingerprint',return_value={'fixture':True}),patch.object(pr,'INITIAL_SHA',pr.sha256(initial)):
        with pytest.raises(ValueError,match='RUN_ID_EXISTS'):
            pr.build_run_metadata(ctx,initial,pr.__file__,tmp_path/'drive')
    assert list((tmp_path/'runs/existing').iterdir())==[]


def test_resume_metadata_restores_generation_files_not_partial_root(tmp_path):
    _,t,c=fixture_trainer(tmp_path/'old-local')
    (t.save_dir/'results.csv').write_text('epoch,fixture\n5,0\n')
    drive=tmp_path/'drive';pr.sync_run(t.save_dir,drive,preserve_resume=True)
    resume=pr.latest_resume(drive)
    (drive/'results.csv').write_text('partial-root')
    initial=tmp_path/'initial.pt';initial.write_bytes(b'fixture init')
    work=tmp_path/'work';work.mkdir()
    root=tmp_path/'dataset';(root/'runtime/scripts').mkdir(parents=True)
    ctx=dict(config=dict(run_root=str(tmp_path/'new-local'),run_id='resumed',epochs=20),
             work=work,root=root,rows={'train':[{'image_id':'fixture'}],'validation':[]})
    fp={'fixture_only':True}
    with patch.object(pr,'fingerprint',return_value=fp),patch.object(pr,'INITIAL_SHA',pr.sha256(initial)):
        run=pr.build_run_metadata(ctx,initial,pr.__file__,drive,resume_path=resume)
    assert (run/'results.csv').read_text()=='epoch,fixture\n5,0\n'
    assert pr.sha256(run/'weights/resume-last.pt')==pr.sha256(resume)


def test_final_export_keeps_full_resume_separate(tmp_path):
    _,t,c=fixture_trainer(tmp_path/'run')
    resume_digest=pr.sha256(t.wdir/'resume-last.pt')
    from ultralytics.engine.trainer import BaseTrainer
    with patch.object(BaseTrainer,'final_eval',return_value=None): t.final_eval()
    for path in (t.best,t.last):
        clean=torch.load(path,map_location='cpu',weights_only=False)
        assert clean['optimizer'] is None and clean['epoch']==-1 and 'training_model_state' not in clean
        assert all(v.dtype==torch.float16 for v in clean['model'].state_dict().values())
    assert pr.sha256(t.wdir/'resume-last.pt')==resume_digest
