"""Local hard-case annotation store, explicit human review and versioned YOLO export."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=Path('D:/TLCN/hard-cases/20261014-v001')
STATUSES={'draft','approved','negative','uncertain','excluded'}
PARTITIONS={'train','validation','holdout'}

def stamp(): return datetime.now(timezone.utc).isoformat()
def digest(data): return hashlib.sha256(data).hexdigest()
def atomic(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def valid_box(box,width,height):
    if (not isinstance(box,list) or len(box)!=4 or
        any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box)):
        raise ValueError('BBox phải có bốn tọa độ số hữu hạn.')
    x1,y1,x2,y2=map(float,box)
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError('BBox nằm ngoài ảnh hoặc có diện tích bằng 0.')
    return [x1,y1,x2,y2]

class HardCaseStore:
    def __init__(self,root=DEFAULT_ROOT):
        self.root=Path(root).resolve(); self.root.mkdir(parents=True,exist_ok=True)
        for name in ('originals','negative-crops','labels','exports','incoming'): (self.root/name).mkdir(exist_ok=True)
        self.lock=threading.RLock(); self.rows=[]; self.decisions={}
        self.manifest=self.root/'manifest.json'; self.progress=self.root/'review-progress.json'
        if self.manifest.is_file():
            blob=self.manifest.read_bytes()
            if digest(blob)!=(self.root/'manifest.sha256').read_text().strip():
                raise ValueError('manifest đã thay đổi ngoài công cụ.')
            self.rows=json.loads(blob)['rows']
        if self.progress.is_file():
            self.decisions=json.loads(self.progress.read_text(encoding='utf-8'))['decisions']
        for row in self.rows:
            if not re.fullmatch('img_[0-9a-f]{32}',row['image_id']): raise ValueError('Image ID không hợp lệ.')
            rel=Path(row['relative_path'])
            if rel.is_absolute() or '..' in rel.parts or not (self.root/rel).resolve().is_relative_to(self.root):
                raise ValueError('Đường dẫn ảnh không hợp lệ.')
        if len({r['image_id'] for r in self.rows})!=len(self.rows): raise ValueError('Image ID trùng.')
        if set(self.decisions)-{r['image_id'] for r in self.rows}: raise ValueError('Tiến độ không thuộc manifest.')

    def audit(self,action,data):
        with (self.root/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'at':stamp(),'action':action,**data},ensure_ascii=False,allow_nan=False)+'\n')

    def save_manifest(self):
        atomic(self.manifest,{'schema':'plate-hard-cases/1','rows':self.rows})
        (self.root/'manifest.sha256').write_text(digest(self.manifest.read_bytes())+'\n',encoding='ascii')

    def row(self,iid):
        return next(r for r in self.rows if r['image_id']==iid)

    def media(self,iid):
        try: row=self.row(iid)
        except StopIteration: raise KeyError('Không có ảnh này.')
        data=(self.root/row['relative_path']).read_bytes()
        if digest(data)!=row['image_sha256']: raise ValueError('Ảnh thay đổi hash; dừng để kiểm nguồn.')
        return data

    def import_bytes(self,name,data,provenance=None,parent_id=None,crop_xyxy=None):
        if not data or len(data)>20*1024**2: raise ValueError('Ảnh phải nhỏ hơn 20MB.')
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {'PNG','JPEG','WEBP'}: raise ValueError('Chỉ nhận PNG/JPG/WebP.')
            if image.width*image.height>40_000_000: raise ValueError('Ảnh quá lớn.')
            image=ImageOps.exif_transpose(image).convert('RGB')
            width,height=image.size
            pixels=digest(f'{width}x{height}:'.encode()+image.tobytes())
            buf=io.BytesIO(); image.save(buf,format='PNG'); normalized=buf.getvalue()
        iid='img_'+pixels[:32]
        origin={'name':Path(name).name,'input_sha256':digest(data),'imported_at':stamp(),**(provenance or {})}
        with self.lock:
            existing=next((r for r in self.rows if r['image_id']==iid),None)
            if existing:
                if parent_id and existing['family_id']!=self.row(parent_id)['family_id']:
                    raise ValueError('Crop trùng ảnh thuộc nguồn khác; cần kiểm nhóm trước.')
                if origin not in existing['provenance']: existing['provenance'].append(origin)
                self.save_manifest(); return dict(existing)
            relative=('negative-crops' if parent_id else 'originals')+'/'+iid+'.png'
            path=self.root/relative
            if path.exists(): raise ValueError('File ảnh đã tồn tại ngoài manifest.')
            path.write_bytes(normalized)
            parent=self.row(parent_id) if parent_id else None
            row={'image_id':iid,'name':Path(name).name,'relative_path':relative,'width':width,'height':height,
                 'image_sha256':digest(normalized),'pixel_sha256':pixels,'provenance':[origin],
                 'parent_id':parent_id,'crop_xyxy':crop_xyxy,
                 'family_id':parent['family_id'] if parent else iid,
                 'group_id':self.decisions.get(parent_id,{}).get('group_id',parent['group_id']) if parent else iid,
                 'suggested_partition':self.decisions.get(parent_id,{}).get('partition','') if parent else '',
                 'suggestions':[],'source_kind':'needs_user_verification'}
            self.rows.append(row); self.save_manifest(); self.audit('import',{'image_id':iid,'name':row['name']})
            return dict(row)

    def crop(self,iid,box):
        with self.lock:
            row=self.row(iid); b=valid_box(box,row['width'],row['height'])
            b=[math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])]
            image=Image.open(io.BytesIO(self.media(iid))).convert('RGB').crop(b)
            buf=io.BytesIO(); image.save(buf,format='PNG')
            return self.import_bytes('crop-'+row['name'],buf.getvalue(),{'origin':'user_selected_crop'},iid,b)

    def submit(self,payload):
        with self.lock:
            iid=payload['image_id']; row=self.row(iid); self.media(iid)
            old=self.decisions.get(iid,{})
            if payload.get('revision')!=old.get('revision',0): raise ValueError('Có phiên khác đã sửa; tải lại trước khi lưu.')
            status=payload.get('status')
            if status not in STATUSES: raise ValueError('Trạng thái không hợp lệ.')
            boxes=payload.get('boxes',[])
            if not isinstance(boxes,list) or len(boxes)>300: raise ValueError('Danh sách bbox không hợp lệ.')
            boxes=[valid_box(b,row['width'],row['height']) for b in boxes]
            reviewer=str(payload.get('reviewer','')).strip()[:120]
            group=str(payload.get('group_id','')).strip()
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',group): raise ValueError('Mã cảnh: dùng chữ/số, dấu gạch hoặc dấu chấm.')
            part=payload.get('partition','')
            if part and part not in PARTITIONS: raise ValueError('Tập dữ liệu không hợp lệ.')
            checks={k:payload.get(k) is True for k in ('real_confirmed','all_instances_confirmed','group_confirmed')}
            if status in {'approved','negative'}:
                if not reviewer or not all(checks.values()) or not part:
                    raise ValueError('Cần tên người duyệt, xác nhận ảnh thật/đủ nhãn/nhóm cảnh và chọn tập.')
                if status=='approved' and not boxes: raise ValueError('Ảnh có biển cần ít nhất một bbox.')
                if status=='negative' and boxes: raise ValueError('Ảnh nền không được có bbox plate.')
            record={'status':status,'boxes':boxes,'reviewer':reviewer,'group_id':group,'partition':part,
                    'note':str(payload.get('note',''))[:2000],**checks,'reviewed_at':stamp(),
                    'image_sha256':row['image_sha256'],'revision':old.get('revision',0)+1}
            self.decisions[iid]=record
            atomic(self.progress,{'schema':'plate-hard-case-review/1','decisions':self.decisions})
            self.audit('save',{'image_id':iid,'previous':old,'current':record})
            return record

    def state(self):
        with self.lock:
            counts={s:0 for s in ['pending',*sorted(STATUSES)]}
            for row in self.rows: counts[self.decisions.get(row['image_id'],{}).get('status','pending')]+=1
            return json.loads(json.dumps({'root':str(self.root),'rows':self.rows,'decisions':self.decisions,'counts':counts}))

    def export(self):
        with self.lock:
            blockers=[r['name'] for r in self.rows if self.decisions.get(r['image_id'],{}).get('status')
                      not in {'approved','negative','excluded'}]
            if blockers: raise ValueError(f"Còn {len(blockers)} ảnh chưa duyệt hoặc chưa chắc: "+', '.join(blockers[:4]))
            active=[r for r in self.rows if self.decisions[r['image_id']]['status']!='excluded']
            if not active: raise ValueError('Chưa có ảnh được duyệt để xuất.')
            groups={}; families={}
            for row in active:
                self.media(row['image_id']); d=self.decisions[row['image_id']]
                if not all(d.get(k) is True for k in ('real_confirmed','all_instances_confirmed','group_confirmed')) or not d['reviewer']:
                    raise ValueError('Thiếu xác nhận duyệt.')
                pair=(d['group_id'],d['partition'])
                if d['group_id'] in groups and groups[d['group_id']]!=d['partition']:
                    raise ValueError('Cùng nhóm cảnh không được xuất sang hai tập.')
                if row['family_id'] in families and families[row['family_id']]!=pair:
                    raise ValueError('Ảnh gốc và crop phải cùng nhóm cảnh và cùng tập.')
                groups[d['group_id']]=d['partition']; families[row['family_id']]=pair
            folder=self.root/'exports'/('supplement-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
            folder.mkdir(); exported=[]
            for row in active:
                d=self.decisions[row['image_id']]; part={'validation':'val'}.get(d['partition'],d['partition'])
                image=folder/'images'/part/(row['image_id']+'.png'); label=folder/'labels'/part/(row['image_id']+'.txt')
                image.parent.mkdir(parents=True,exist_ok=True); label.parent.mkdir(parents=True,exist_ok=True)
                image.write_bytes(self.media(row['image_id']))
                lines=[]
                for box in d['boxes']:
                    x1,y1,x2,y2=valid_box(box,row['width'],row['height']); w,h=row['width'],row['height']
                    lines.append(f'0 {(x1+x2)/(2*w):.10f} {(y1+y2)/(2*h):.10f} {(x2-x1)/w:.10f} {(y2-y1)/h:.10f}')
                label.write_text('\n'.join(lines)+ ('\n' if lines else ''),encoding='ascii')
                exported.append({**row,'decision':d,'export_image':image.relative_to(folder).as_posix(),
                                 'export_label':label.relative_to(folder).as_posix()})
            (folder/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n',encoding='utf-8')
            atomic(folder/'manifest.json',{'schema':'plate-reviewed-supplement/1','rows':exported})
            receipt={'created_at':stamp(),'image_count':len(active),'background_count':sum(self.decisions[r['image_id']]['status']=='negative' for r in active),
                     'partitions':{p:sum(self.decisions[r['image_id']]['partition']==p for r in active) for p in PARTITIONS},
                     'groups':groups,'source_corpus':str(self.root),'training_ready':False,
                     'reason':'Gói bổ sung đã duyệt; cần kiểm trùng với dataset cũ và trộn dữ liệu trước fine-tune. Holdout không có trong data.yaml.'}
            atomic(folder/'receipt.json',receipt)
            atomic(folder/'checksums.json',{p.relative_to(folder).as_posix():digest(p.read_bytes()) for p in folder.rglob('*') if p.is_file()})
            zipped=folder.with_suffix('.zip')
            with zipfile.ZipFile(zipped,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for path in folder.rglob('*'):
                    if path.is_file(): z.write(path,path.relative_to(folder).as_posix())
            zipped.with_suffix('.zip.sha256').write_text(digest(zipped.read_bytes())+'  '+zipped.name+'\n',encoding='ascii')
            result={'directory':str(folder),'zip':str(zipped),**receipt}
            self.audit('export',result); return result

def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,data,mime):
            self.send_response(status); self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
        def js(self,status,value): self.send(status,json.dumps(value,ensure_ascii=False).encode(),'application/json; charset=utf-8')
        def local(self):
            host=self.headers.get('Host',''); origin=self.headers.get('Origin')
            allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            return host in allowed and (not origin or origin in {'http://'+h for h in allowed})
        def do_GET(self):
            if not self.local(): self.js(403,{'error':'Chỉ cho phép app local.'}); return
            path=urlparse(self.path).path
            try:
                if path=='/': self.send(200,(ROOT/'scripts/hard_case_review_ui.html').read_bytes(),'text/html; charset=utf-8')
                elif path=='/api/state': self.js(200,store.state())
                elif re.fullmatch('/media/img_[0-9a-f]{32}',path): self.send(200,store.media(path[7:]),'image/png')
                else: self.js(404,{'error':'Không có đường dẫn này.'})
            except (ValueError,KeyError,OSError,StopIteration) as e: self.js(400,{'error':str(e)})
        def do_POST(self):
            if not self.local() or self.headers.get('Content-Type','').split(';')[0]!='application/json':
                self.js(403,{'error':'Yêu cầu local JSON hợp lệ.'}); return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<29*1024**2: raise ValueError('Yêu cầu quá lớn.')
                p=json.loads(self.rfile.read(length)); path=urlparse(self.path).path
                if path=='/api/decision': result=store.submit(p)
                elif path=='/api/crop': result=store.crop(p['image_id'],p['box'])
                elif path=='/api/import': result=store.import_bytes(p['name'],base64.b64decode(p['data'],validate=True),{'origin':'user_upload'})
                elif path=='/api/export': result=store.export()
                else: raise ValueError('Không có thao tác này.')
                self.js(200,result)
            except (ValueError,KeyError,OSError,StopIteration,TypeError) as e: self.js(400,{'error':str(e)})
        def log_message(self,*args): pass
    return Handler

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--port',type=int,default=8766); args=parser.parse_args()
    store=HardCaseStore(args.root); server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(store))
    print(f'Hard-case review: http://127.0.0.1:{args.port}/ | {store.root}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=='__main__': main()
