"""Add authorized local image files through the live review API, preserving decisions."""
import argparse
import base64
import hashlib
import json
import uuid
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_CORPUS=Path('D:/TLCN/hard-cases/20261014-v001')

def sha(data): return hashlib.sha256(data).hexdigest()
def request(base,path,value=None):
    body=None if value is None else json.dumps(value,ensure_ascii=False).encode('utf-8')
    req=Request(base+path,data=body,headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=90) as response: return json.loads(response.read())
    except HTTPError as error:
        details=json.loads(error.read())
        raise ValueError(details.get('error',str(error))) from error

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    folder=args.folder.resolve(strict=True)
    if not folder.is_dir(): raise ValueError('Source is not a folder.')
    base='http://127.0.0.1:8766'
    before=request(base,'/api/state')
    if Path(before['root']).resolve()!=EXPECTED_CORPUS.resolve(): raise ValueError('Wrong live review corpus.')
    files=sorted(p for p in folder.rglob('*') if p.is_file())
    run='folder-import-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    out=ROOT/'artifacts/hard-case-review-20261014-v001'/run
    out.mkdir(parents=True,exist_ok=False)
    (out/'state-before.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
    original_ids={r['image_id'] for r in before['rows']}
    seen=set(original_ids)
    report={'source_folder':str(folder),'corpus':before['root'],'run':run,
            'file_count':len(files),'before_count':len(original_ids),'files':[],'failures':[]}
    for number,path in enumerate(files,1):
        data=path.read_bytes(); source_sha=sha(data)
        try:
            row=request(base,'/api/import',{'name':path.name,'data':base64.b64encode(data).decode('ascii')})
            existing=row['image_id'] in seen
            seen.add(row['image_id'])
            report['files'].append({'source':str(path),'source_sha256':source_sha,
                                    'image_id':row['image_id'],'relative_path':row['relative_path'],
                                    'duplicate_existing_pixels':existing,'snapshot_sha256':row['image_sha256']})
        except (ValueError,OSError) as error:
            report['failures'].append({'source':str(path),'error':str(error)})
        if sha(path.read_bytes())!=source_sha: raise ValueError('Source changed during import: '+str(path))
        (out/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        if number%10==0 or number==len(files): print(f'{number}/{len(files)} processed',flush=True)
    after=request(base,'/api/state')
    by_id={r['image_id']:r for r in after['rows']}
    for row in before['rows']:
        if row['image_id'] not in by_id or row['image_sha256']!=by_id[row['image_id']]['image_sha256']:
            raise ValueError('Existing image changed or disappeared.')
    new_ids=seen-original_ids
    if any(iid in after['decisions'] for iid in new_ids): raise ValueError('New import unexpectedly has decisions.')
    changed=[iid for iid,d in before['decisions'].items() if after['decisions'].get(iid)!=d]
    # Import does not write decisions. Any concurrent UI review is recorded, never reverted.
    report.update(after_count=len(after['rows']),added_unique=len(new_ids),
                  duplicate_files=sum(r['duplicate_existing_pixels'] for r in report['files']),
                  imported_file_count=len(report['files']),after_counts=after['counts'],
                  preexisting_decisions_unchanged=not changed,concurrent_decision_changes=changed,
                  old_image_snapshots_preserved=True,new_images_pending=True,
                  source_files_unchanged=True,train=False,model_inference=False)
    (out/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'state-after.json').write_text(json.dumps(after,ensure_ascii=False,indent=2),encoding='utf-8')
    entry=f"\n## {datetime.now().astimezone().isoformat()} — {run}\n\nNhập thư mục {folder} qua API app8766, giữ phiên mở. {len(report['files'])}/{len(files)} file nhập thành công; thêm {len(new_ids)} ảnh khác pixel, {report['duplicate_files']} file trùng gộp ID. Tổng {len(after['rows'])} ảnh. Nhãn/tiến độ cũ giữ nguyên={not changed}; thay đổi duyệt đồng thời={changed}. Ảnh mới pending,0train/0inference; ảnh nguồn và snapshot cũ giữ hash. Lỗi={report['failures']}. Receipt {out/'receipt.json'}.\n"
    for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',Path('D:/app/docs/nhat-ky-chay-app.md')):
        with journal.open('a',encoding='utf-8') as stream: stream.write(entry)
    print(json.dumps({k:report[k] for k in ('imported_file_count','added_unique','duplicate_files','after_count','preexisting_decisions_unchanged','failures')},ensure_ascii=False),flush=True)
    print('Receipt:',out/'receipt.json',flush=True)
    if report['failures']: raise SystemExit(1)

if __name__=='__main__': main()
