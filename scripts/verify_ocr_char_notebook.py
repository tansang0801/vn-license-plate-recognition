"""Validate notebook syntax/bundle without running setup, downloading or training."""
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import io
import json
import site
import subprocess
import sys
import zipfile

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def verify(cpu_fixture=None):
    path=ROOT/'notebooks/colab_ocr_yolo11n_dbscan.ipynb'
    nb=nbformat.read(path,as_version=4)
    nbformat.validate(nb)
    parsed=[]
    for cell in nb.cells:
        if cell.cell_type=='code':
            assert cell.execution_count is None and cell.outputs==[], 'Notebook must ship unexecuted'
            parsed.append(ast.parse(cell.source))
    assignments={}
    for tree in parsed:
        for statement in tree.body:
            if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
                try:assignments[statement.targets[0].id]=ast.literal_eval(statement.value)
                except (ValueError,TypeError):pass
    flags={k:v for k,v in assignments.items() if k.startswith('RUN_') and k!='RUN_ID'}
    assert len(flags)>=18 and all(v is False for v in flags.values()),flags
    assert assignments['RESUME'] is False and assignments['FROZEN_FOR_TEST'] is False
    assert assignments['DIAGNOSTIC_SUBSET'] is False and assignments['ALLOW_PARTIAL_ALPHABET'] is False
    assert assignments['GPU_BUDGET_HOURS'] is None
    bundle_node=next(s.value for tree in parsed for s in tree.body if isinstance(s,ast.Assign)
                     and isinstance(s.targets[0],ast.Name) and s.targets[0].id=='embedded')
    bundle=base64.b64decode(ast.literal_eval(bundle_node.args[0]),validate=True)
    digest=hashlib.sha256(bundle).hexdigest()
    metadata=nb.metadata['ocr_char']
    assert digest==metadata['bundle_sha256']
    assert assignments['HELPER_HASHES']==dict(metadata['helper_sha256'])
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        assert set(archive.namelist())==set(metadata['helper_sha256'])
        for name,expected in metadata['helper_sha256'].items():
            payload=archive.read(name)
            assert hashlib.sha256(payload).hexdigest()==expected,name
            assert payload==(ROOT/'notebooks'/name).read_bytes(),f'Stale embedded helper: {name}'
            if name.endswith('.py'):ast.parse(payload.decode('utf-8'))
        reference=json.loads(archive.read('ocr_char/parent-cohort.json'))
        cohort=reference['records']
        test=[r for r in cohort.values() if r['split']=='test']
        assert len(test)==654 and all('text' not in r and 'characters' not in r for r in test)
        counts={part:sum(r['split']==part for r in cohort.values()) for part in ('train','validation','test')}
        assert counts==dict(train=5211,validation=646,test=654),counts
    fixture_result=None
    if cpu_fixture is not None:
        # Keep these reviewable fixture artifacts; do not delete temporary trees.
        cpu_fixture=Path(cpu_fixture).resolve()
        helper=cpu_fixture/'embedded-helper'
        helper.mkdir(parents=True,exist_ok=False)
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            for name in archive.namelist():
                target=helper/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read(name))
        source='''import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.append(sys.argv[3])  # Existing third-party packages; no project fallback.
from ocr_char.common import ALPHABET
from ocr_char.evaluation import evaluate_cache
from ocr_char.ordering import order_detections
import ocr_char.evaluation as module
assert Path(module.__file__).resolve().is_relative_to(Path(sys.argv[1]))
boxes=[]
for identity, character, x, y in [('a','Đ',50,10),('b','D',70,10),('c','1',10,60),('d','2',30,60)]:
    boxes.append(dict(detection_id=identity,character=character,class_id=ALPHABET.index(character),
                      confidence=.9,bbox_xyxy_native=[x,y,x+4,y+4]))
record=dict(image_id='synthetic-cpu-fixture-only',text='ĐD12',height=100,width=100,
            layout='two_rows',annotation_status='accepted',characters=[
                dict(char_id=str(i),reading_index=i,bbox_xyxy_native=d['bbox_xyxy_native']) for i,d in enumerate(boxes)])
summary=evaluate_cache([record],{record['image_id']:boxes},sys.argv[2],max_cases=0)
assert summary['arms']['C0']['exact_accuracy']==0
assert summary['arms']['C2']['exact_accuracy']==1
assert summary['arms']['C2']['reading_order']['strict_accuracy']==1
print(json.dumps(dict(status='PASS',synthetic_fixture_only=True,helper_module=module.__file__,gpu_runs=0)))
'''
        completed=subprocess.run([sys.executable,'-I','-c',source,str(helper),str(cpu_fixture/'synthetic-fixture'),
                                  site.getusersitepackages()],capture_output=True,text=True,encoding='utf-8')
        (cpu_fixture/'fixture.log').write_text(completed.stdout+completed.stderr,encoding='utf-8')
        if completed.returncode:
            raise RuntimeError(f"Embedded CPU fixture failed; see {cpu_fixture/'fixture.log'}: {completed.stderr[-2000:]}")
        fixture_result=json.loads(completed.stdout.strip().splitlines()[-1])
    return dict(status='PASS',notebook=str(path),cells=len(nb.cells),code_cells=len(parsed),
                notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bundle_sha256=digest,
                helper_files=len(metadata['helper_sha256']),default_disabled_flags=len(flags),
                reference_counts=counts,gpu_training_runs=0,isolated_embedded_cpu_fixture=fixture_result,
                limitations='Static notebook checks and CPU fixtures only; no actual Colab GPU execution.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--cpu-fixture',type=Path,help='New directory for isolated embedded-helper CPU fixture')
    args=parser.parse_args();report=verify(args.cpu_fixture)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
