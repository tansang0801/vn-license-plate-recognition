"""Copy into a NEW Colab cell after the failed train cell. Never retrains/installs.

Uses the existing pr, RUN_ROOT, RUN_ID and DRIVE_RUN variables in that session.
Checks saved artifacts only; preserves the original failure/status for the report.
"""
from pathlib import Path
import json


def verify_saved_artifacts(run_dir, drive_dir, helper):
    run_dir, drive_dir = Path(run_dir), Path(drive_dir)
    required = (
        'weights/best.pt', 'weights/last.pt', 'weights/resume-last.pt',
        'results.csv', 'augmentation-epochs.json', 'run-fingerprint.json',
        'inputs/environment.json',
    )
    for name in required:
        if not (run_dir/name).is_file() or (run_dir/name).stat().st_size == 0:
            raise FileNotFoundError(f'Thiếu bản local: {run_dir/name}. Không train lại để tạo file.')
    helper.sync_run(run_dir, drive_dir)
    files = {}
    for name in required:
        source, target = run_dir/name, drive_dir/name
        if not target.is_file():
            raise FileNotFoundError(f'Thiếu bản Drive: {target}')
        digest = helper.sha256(source)
        if helper.sha256(target) != digest:
            raise ValueError(f'Checksum Drive không khớp: {target}')
        files[name] = dict(sha256=digest, bytes=target.stat().st_size)
    receipt = dict(status='CHECKPOINTS_AND_LOGS_VERIFIED', run_id=run_dir.name,
                   drive=str(drive_dir), files=files, retrained=False,
                   training_status_unchanged=True,
                   note='Lỗi vẽ biểu đồ giữ trong training-status.json; không coi sync là đánh giá model.')
    helper.json_write(run_dir/'post-plot-check.json', receipt)
    helper.sync_run(run_dir, drive_dir)
    if helper.sha256(run_dir/'post-plot-check.json') != helper.sha256(drive_dir/'post-plot-check.json'):
        raise ValueError('Receipt Drive không khớp.')
    return receipt


if __name__ == '__main__':
    checkpoint_report = verify_saved_artifacts(RUN_ROOT/RUN_ID, DRIVE_RUN, pr)
    print(json.dumps(checkpoint_report, indent=2, ensure_ascii=False))
    print('Checkpoint:', Path(DRIVE_RUN)/'weights/best.pt')
    print('Không chạy lại train/resume chỉ để sửa biểu đồ.')
