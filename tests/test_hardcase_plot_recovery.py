"""File-only recovery and the setup dependency contract; no train/install/download."""
from pathlib import Path
from types import SimpleNamespace
import ast
import hashlib
import importlib.util
import json
import shutil
import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('plot_recovery', ROOT/'notebooks/verify_hardcase_after_plot_error_colab.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def fixture(tmp_path, corrupt=False):
    run, drive = tmp_path/'local', tmp_path/'drive'
    for name in ('weights/best.pt', 'weights/last.pt', 'weights/resume-last.pt',
                 'results.csv', 'augmentation-epochs.json', 'run-fingerprint.json', 'inputs/environment.json'):
        path = run/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(('fixture:'+name).encode())
    (run/'training-status.json').write_text('{"status":"interrupted_or_failed"}')
    def sync(source, target):
        shutil.copytree(source, target, dirs_exist_ok=True)
        if corrupt: (target/'weights/best.pt').write_bytes(b'bad copy')
    def write(path, value): path.write_text(json.dumps(value))
    helper = SimpleNamespace(sync_run=sync, sha256=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(), json_write=write)
    return run, drive, helper


def test_recovery_checks_all_files_and_preserves_failure_status(tmp_path):
    run, drive, helper = fixture(tmp_path)
    before = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()}
    receipt = recovery.verify_saved_artifacts(run, drive, helper)
    assert receipt['status'] == 'CHECKPOINTS_AND_LOGS_VERIFIED'
    assert len(receipt['files']) == 7 and not receipt['retrained']
    assert all((run/name).read_bytes() == data for name, data in before.items())
    assert (drive/'training-status.json').read_text() == '{"status":"interrupted_or_failed"}'


def test_recovery_rejects_corrupt_drive_copy_without_success_receipt(tmp_path):
    run, drive, helper = fixture(tmp_path, corrupt=True)
    with pytest.raises(ValueError, match='Checksum'):
        recovery.verify_saved_artifacts(run, drive, helper)
    assert not (run/'post-plot-check.json').exists()


def test_recovery_rejects_missing_resume_before_sync(tmp_path):
    run, drive, helper = fixture(tmp_path)
    (run/'weights/resume-last.pt').unlink()
    with pytest.raises(FileNotFoundError):
        recovery.verify_saved_artifacts(run, drive, helper)
    assert not drive.exists()


def test_notebook_setup_pins_and_exercises_polars_binary_before_training():
    nb = nbformat.read(ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb', 4)
    tree = ast.parse(nb.cells[4].source)
    assigns = {node.targets[0].id: node.value for node in tree.body
               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    pins = ast.literal_eval(assigns['PINS'])
    assert pins['polars-runtime-32'] == pins['polars'] == '1.36.1'
    probe = ast.literal_eval(assigns['POLARS_PROBE'])
    ast.parse(probe)
    assert all(api in probe for api in ('pl.DataFrame', 'pl.read_csv', 'write_csv', 'to_list'))
    assert 'polars_probe.returncode==0' in nb.cells[4].source
    assert nb.cells[4].source.index('POLARS_BACKEND_FAILED') < nb.cells[4].source.index('import torch, torchvision')
