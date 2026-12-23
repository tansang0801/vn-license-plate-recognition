"""Build a train/validation-only upload ZIP from a fixed manifest allowlist."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
MASTER_SHA = '074344c79d78759bf85d029550229fccc2a5ff7e736cd176d4ceff0afea4c599'

def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def package(root, output):
    root, output = root.resolve(),output.resolve()
    assert not output.exists(), f'Output đã tồn tại: {output}'
    assert not output.is_relative_to(root), 'Output không được nằm trong dataset.'
    master = root/'master_split.csv'
    assert file_sha(master) == MASTER_SHA, 'Manifest không đúng phiên bản đã chốt.'
    with master.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    metadata = {n:root/n for n in ['master_split.csv','data.yaml','execution-contract.json','validation.json',
                'runtime/scripts/plate_input_pipeline.py','runtime/scripts/vnlp_snapshot.py','runtime/requirements-input.txt']}
    qa = PROJECT/'artifacts/merged-label-check-20261008-v001'
    metadata.update({f'qa/{n}':qa/n for n in ['summary.json','visual-review.json','partial-plate-review-queue.csv']})
    metadata.update({f'docs/{n}':PROJECT/'docs'/n for n in ['kiem-tra-khop-anh-nhan-ban-gop-2026-10-08.md','gop-vnlp-archive9-2026-10-07.md']})
    selected = [r for r in rows if r['partition'] in ('train','validation')]
    assert len(selected) == 33665
    assert all(p.is_file() for p in metadata.values()), 'Thiếu metadata/QA.'
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix('.partial.zip')
    assert not tmp.exists(), f'Có gói dang dở: {tmp}'
    count = 0
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for rel,p in metadata.items():
            z.write(p,rel)
        for i,row in enumerate(selected,1):
            # Test rows are filtered before any path resolution/stat/hash/read.
            for key in ('image','label'):
                rel = row[key]
                role = 'images' if key == 'image' else 'labels'
                assert rel.startswith(f'benchmark_dataset/{role}/{row["partition"]}/')
                assert ':' not in rel and '\\' not in rel and '..' not in rel.split('/')
                p = root/rel
                assert p.resolve().is_relative_to(root) and not p.is_symlink()
                # Hash exactly the bytes being written; avoids a second payload read.
                h = hashlib.sha256()
                with p.open('rb') as src, z.open(rel,'w',force_zip64=True) as dest:
                    for b in iter(lambda:src.read(1024*1024),b''):
                        h.update(b)
                        dest.write(b)
                assert h.hexdigest() == row[f'{key}_sha256'], f'Payload hash drift: {rel}'
                count += 1
            if i % 5000 == 0:
                print(f'Đóng gói {i}/{len(selected)} cặp',flush=True)
        index = {'version':'20261007-v001','counts':{'train':29942,'validation':3723},
                 'payload_files':count,'test_payload_files':0,'semantic_status':'QA_PENDING',
                 'metadata_sha256':{rel:file_sha(p) for rel,p in metadata.items()}}
        z.writestr('bundle-index.json',json.dumps(index,ensure_ascii=False,indent=2))
    os.replace(tmp,output)
    receipt = {'archive':str(output),'sha256':file_sha(output),'size_bytes':output.stat().st_size,**index}
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:receipt[k] for k in ['archive','sha256','size_bytes','payload_files','test_payload_files']},indent=2))

if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=DEFAULT_DATA)
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    package(args.root,args.output)
