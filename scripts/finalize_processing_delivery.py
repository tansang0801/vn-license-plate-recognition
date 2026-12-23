"""Verify delivery references, record runtime and hash user-facing evidence."""
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    root = Path('artifacts/dataset-processing-20261005-v001')
    report = Path('docs/ket-qua-xu-ly-du-lieu-2026-10-05.md')
    contract = json.loads((root / 'execution-contract.json').read_text(encoding='utf-8'))
    inputs = json.loads((root / 'input-report.json').read_text(encoding='utf-8'))
    assert inputs['status'] == 'PASS_INPUT_STRUCTURE'
    assert sum(sum(v.values()) for v in inputs['input_counts'].values()) == 43650
    for dataset in contract['datasets'].values():
        for ref in dataset['files'].values():
            assert sha(ref['path']) == ref['sha256']
    for path, digest in contract['code'].items():
        assert sha(path) == digest
    det = Path(contract['datasets']['detection']['root'])
    producer = json.loads((det / 'provenance.json').read_text(encoding='utf-8'))
    assert producer['builder_sha256'] == sha('scripts/reprocess_vnlp_locked_split.py')
    assert producer['input_adapter_sha256'] == sha('scripts/plate_input_pipeline.py')
    links = 0
    for match in re.finditer(r'\]\(([^)]+)\)', report.read_text(encoding='utf-8')):
        target = match.group(1)
        path = Path(target) if re.match(r'^[A-Za-z]:/', target) else report.parent / target
        assert path.exists(), str(path)
        links += 1
    runtime = dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                   opencv_python_distribution=version('opencv-python'),
                   opencv_headless_distribution=version('opencv-python-headless'),
                   pillow=version('Pillow'), ultralytics=version('ultralytics'), torch=version('torch'))
    test_methods = 0
    for name, expected in [('ocr-fixtures.log', 13), ('input-fixtures.log', 5), ('detector-fixtures.log', 1)]:
        log = (root / name).read_text(encoding='utf-8')
        count = int(re.search(r'Ran (\d+) tests?', log).group(1))
        assert count == expected and re.search(r'^OK\s*$', log, re.MULTILINE)
        test_methods += count
    write(root / 'environment.json', runtime)
    previews = json.loads((root / 'preview-manifest.json').read_text(encoding='utf-8'))
    assert len(previews) == 12 and all(p['partition'] in {'train', 'validation'} for p in previews)
    write(root / 'visual-inspection.json', dict(reviewer='Codex AI visual inspection', human_signoff=False,
          inspected_images=['detection-before-after.png', 'ocr-before-after.png'], sample_count=len(previews),
          observations='Displayed full crops/frames and mapped boxes retained; one/two-row examples, Đ render and corrected vertical bbox present; validation panels identity. Partial AI transform inspection only, no whole-dataset semantic signoff.',
          inspected_at_utc=datetime.now(timezone.utc).isoformat()))
    write(root / 'delivery-validation.json', dict(status='PASS', input_images=43650, fixture_test_methods_passed=test_methods,
          report_sha256=sha(report),
          report_links_checked=links, reference_and_code_hashes_verified=True, semantic_QA_complete=False,
          test_transforms=0, training_runs=0, runtime=runtime))
    write(root / 'delivery-checksums.json', {p.relative_to(root).as_posix(): sha(p) for p in root.iterdir() if p.is_file() and p.name != 'delivery-checksums.json'})
    print(json.dumps(dict(status='PASS_DELIVERY', report=str(report.resolve()), links=links, runtime=runtime)))


if __name__ == '__main__':
    main()
