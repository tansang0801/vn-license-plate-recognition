"""Review and evaluate full-frame hard cases at fixed app operating points."""
from __future__ import annotations
import argparse,hashlib,json,math,sys,threading,zipfile
from collections import Counter
from pathlib import Path
from http.server import ThreadingHTTPServer
from scripts.hard_case_review import HardCaseStore,handler_for,atomic,digest,valid_box

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=Path('D:/TLCN/hard-cases/fullframe-20261025-v001')
THRESHOLDS=(.25,.30,.35,.40,.50)

def checked_box(box):
    if not isinstance(box,(list,tuple)) or len(box)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box):
        raise ValueError('Invalid/nonfinite bbox')
    a,b,c,d=map(float,box)
    if min(a,b)<0 or a>=c or b>=d:raise ValueError('Invalid bbox area/coordinates')
    return [a,b,c,d]

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def match_predictions(gt,predictions,confidence=.25,match_iou=.5):
    if not 0<confidence<=1 or not 0<match_iou<=1:raise ValueError('Invalid operating point')
    gt=[checked_box(b) for b in gt];selected=[]
    for idx,p in enumerate(predictions):
        box=checked_box(p['box']);score=p['confidence']
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('Invalid prediction confidence')
        if score>=confidence:selected.append((idx,box,score))
    selected.sort(key=lambda a:(-a[2],a[0]));unmatched=set(range(len(gt)));pairs=[];fp=[]
    # Confidence descending, best-IoU unused GT, deterministic ties. One prediction per GT.
    for idx,box,score in selected:
        choices=sorted(((iou(box,gt[j]),j) for j in unmatched),key=lambda a:(-a[0],a[1]))
        if choices and choices[0][0]>=match_iou:
            overlap,j=choices[0];unmatched.remove(j);pairs.append(dict(prediction=idx,gt=j,iou=overlap))
        else:fp.append(idx)
    return dict(tp=len(pairs),fp=len(fp),fn=len(unmatched),gt=len(gt),predictions=len(selected),
                matches=pairs,false_positive_prediction_indices=fp,missed_gt_indices=sorted(unmatched))

def score_cases(cases,confidence=.25,match_iou=.5):
    if len({c['image_id'] for c in cases})!=len(cases):raise ValueError('Duplicate image_id in evaluation')
    details=[dict(image_id=c['image_id'],**match_predictions(c['gt'],c['predictions'],confidence,match_iou)) for c in cases]
    tp=sum(d['tp'] for d in details);fp=sum(d['fp'] for d in details);fn=sum(d['fn'] for d in details)
    return dict(images=len(cases),confidence=confidence,matching_iou=match_iou,nms_iou=.7,
                tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                fp_per_image=fp/len(cases) if cases else None,
                images_with_false_positive=sum(d['fp']>0 for d in details),details=details,
                method='fixed confidence; confidence-ordered greedy one-to-one IoU; no best-F1 threshold selection')

def partition_groups(groups,train_only=(),seed='fullframe-20261025-v001'):
    train_only=set(train_only);groups=set(groups)
    eligible=sorted(groups-train_only,key=lambda g:hashlib.sha256((seed+':'+g).encode()).hexdigest())
    count=max(1,round(len(eligible)*.2)) if len(eligible)>=3 else 0
    held=set(eligible[:count])
    return {g:'validation' if g in held else 'train' for g in sorted(groups)}

def intake_decision(exact_matches,phash_hits):
    # A screen is a conservative flag, never a declaration that scenes are independent.
    held={'validation','test','background_holdout'}
    if any(m['partition'] in held for m in exact_matches+phash_hits):
        return dict(status='held_split_conflict',include=False,train_only=False)
    if exact_matches:return dict(status='already_train',include=False,train_only=True)
    if phash_hits:return dict(status='train_related',include=True,train_only=True)
    return dict(status='clear',include=True,train_only=False)

class FullFrameStore(HardCaseStore):
    def policy(self):
        p=self.root/'review-policy.json'
        return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'members':{}}

    def validate_policy(self,iid,payload):
        member=self.policy()['members'].get(iid)
        if not member:raise ValueError('Ảnh mới cần kiểm trùng/nguồn trước khi duyệt; chưa thuộc campaign.')
        if member['screen_status'] not in {'clear','train_related'}:raise ValueError('Ảnh có cờ trùng tập giữ riêng, cần kiểm trước.')
        if payload.get('partition')!=member['partition']:raise ValueError('Giữ đúng tập (partition) đã khóa theo cảnh.')
        if payload.get('group_id')!=member['group_id']:raise ValueError('Nhóm cảnh (group) đã khóa; cần kiểm lại cả nhóm trước khi đổi.')
        return member

    def submit(self,payload):
        if payload.get('status') in {'approved','negative'}:self.validate_policy(payload['image_id'],payload)
        return super().submit(payload)

    def crop(self,iid,box):
        parent=self.policy()['members'].get(iid)
        if not parent:raise ValueError('Ảnh cha chưa kiểm trùng.')
        child=super().crop(iid,box);policy=self.policy()
        policy['members'][child['image_id']]={**parent,'parent_id':iid}
        atomic(self.root/'review-policy.json',policy)
        return child

    def export(self):
        """Only reviewed train scenes; leave pending and held-out data out of the ZIP."""
        with self.lock:
            policy=self.policy()['members'];bygroup={}
            for row in self.rows:
                m=policy.get(row['image_id'])
                if m and m['partition']=='train':bygroup.setdefault(m['group_id'],[]).append(row)
            selected=[];pending=[]
            for group,rows in bygroup.items():
                if any(self.decisions.get(r['image_id'],{}).get('status') not in {'approved','negative','excluded'} for r in rows):
                    pending.append(group);continue
                for row in rows:
                    d=self.decisions[row['image_id']]
                    if d['status']=='excluded':continue
                    self.validate_policy(row['image_id'],d)
                    if not all(d.get(k) is True for k in ['real_confirmed','all_instances_confirmed','group_confirmed']) or not d['reviewer']:
                        raise ValueError('Thiếu xác nhận nhãn/nguồn/cảnh.')
                    selected.append((row,d))
            if not selected:raise ValueError('Chưa có nhóm train đã duyệt đầy đủ; ảnh chưa duyệt không được xuất.')
            from datetime import datetime
            folder=self.root/'exports'/('fullframe-reviewed-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'));folder.mkdir()
            rows=[]
            for row,d in selected:
                iid=row['image_id'];im=folder/'images/train'/f'{iid}.png';label=folder/'labels/train'/f'{iid}.txt'
                im.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
                im.write_bytes(self.media(iid));lines=[]
                for b in d['boxes']:
                    x1,y1,x2,y2=valid_box(b,row['width'],row['height']);w,h=row['width'],row['height']
                    lines.append(f'0 {(x1+x2)/2/w:.10f} {(y1+y2)/2/h:.10f} {(x2-x1)/w:.10f} {(y2-y1)/h:.10f}')
                label.write_text('\n'.join(lines)+('\n' if lines else ''),encoding='ascii')
                rows.append(dict(row,decision=d,export_image=im.relative_to(folder).as_posix(),export_label=label.relative_to(folder).as_posix()))
            atomic(folder/'manifest.json',dict(schema='fullframe-reviewed-train/1',rows=rows))
            result=dict(image_count=len(rows),complete_train_groups=len({d['group_id'] for _,d in selected}),
                        pending_train_groups=pending,validation_images_exported=0,training_ready=False,
                        reason='Chỉ gói train bổ sung đã duyệt; cần ghép với train cũ và giữ validation cũ. Không tự train.')
            atomic(folder/'receipt.json',result)
            atomic(folder/'checksums.json',{p.relative_to(folder).as_posix():digest(p.read_bytes()) for p in folder.rglob('*') if p.is_file()})
            archive=folder.with_suffix('.zip')
            with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for p in folder.rglob('*'):
                    if p.is_file():z.write(p,p.relative_to(folder).as_posix())
            archive.with_suffix('.zip.sha256').write_text(digest(archive.read_bytes())+'  '+archive.name+'\n')
            return dict(result,directory=str(folder),zip=str(archive))

def evaluate(store,cache,output,partition='validation'):
    policy=store.policy()['members'];rows=[r for r in store.rows if not r['parent_id'] and policy.get(r['image_id'],{}).get('partition')==partition]
    reviewed=[];not_ready=[]
    for row in rows:
        iid=row['image_id'];d=store.decisions.get(iid,{})
        if d.get('status')=='excluded':continue
        if d.get('status') not in {'approved','negative'}:not_ready.append(iid);continue
        store.validate_policy(iid,d);store.media(iid)
        if not all(d.get(k) for k in ['real_confirmed','all_instances_confirmed','group_confirmed']):raise ValueError('Incomplete review')
        reviewed.append((row,d))
    if not reviewed:raise ValueError('Chưa có nhãn toàn cảnh đã duyệt trong tập đánh giá; không thể tính TP/FP/FN.')
    if cache.get('confidence_floor',1)>.25 or cache.get('nms_iou')!=.7:raise ValueError('Prediction cache operating point mismatch')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);reports=[]
    for model in cache['models']:
        for profile in cache['profiles']:
            cases=[]
            for row,d in reviewed:
                pred=cache['predictions'][row['image_id']][model][profile]
                if pred['image_sha256']!=row['image_sha256']:raise ValueError('Prediction/image hash drift')
                if pred.get('checkpoint_sha256')!=cache['models'][model]:raise ValueError('Prediction/checkpoint hash drift')
                for prediction in pred['boxes']:valid_box(prediction['box'],row['width'],row['height'])
                cases.append(dict(image_id=row['image_id'],gt=d['boxes'],predictions=pred['boxes']))
            for t in THRESHOLDS:reports.append(dict(model=model,profile=profile,**score_cases(cases,t,.5)))
    result=dict(schema='fullframe-fixed-eval/1',partition=partition,reviewed_images=len(reviewed),
                pending_images=not_ready,coverage_complete=not not_ready,models=cache['models'],reports=reports,
                scope='development/debug scenes; not an independent final test; no model promotion')
    atomic(output/'fixed-threshold-metrics.json',result)
    return result

def fullframe_handler_for(store):
    Base=handler_for(store)
    class Handler(Base):
        def do_GET(self):
            if self.path=='/' and self.local():
                html=(ROOT/'scripts/hard_case_review_ui.html').read_text(encoding='utf-8')
                html=html.replace('<title>Duyệt ảnh khó · Biển số</title>','<title>Duyệt toàn cảnh · Biển số</title>')
                html=html.replace('<h1>Duyệt ảnh khó</h1>','<h1>Duyệt ảnh toàn cảnh</h1>')
                html=html.replace('Validation bổ sung','Đánh giá toàn cảnh · giữ riêng')
                html=html.replace('Khung model chỉ để tham khảo.','Tập và nhóm cảnh đã khóa. Khung model chỉ để tham khảo.')
                html=html.replace('<button id="export">','<button id="evaluate">Đo TP / FP / FN</button><button id="export">')
                html=html.replace('Xuất nhãn YOLO đã duyệt','Xuất train đã duyệt')
                html=html.replace('<button id="delete">','<button id="copy-pred">Chép khung tham khảo vào bản nháp</button><button id="delete">')
                html=html.replace("if((row.suggestions||[]).some(v=>v.profile==='tiled640'))$('predprofile').value='tiled640';",
                    "if((row.suggestions||[]).some(v=>v.profile==='finetuned_best/standard640'))$('predprofile').value='finetuned_best/standard640';")
                bridge="""
$('copy-pred').onclick=()=>{if(!current)return;const s=(current.suggestions||[]).find(v=>v.profile===$('predprofile').value);if(!s)return;
boxes=(s.boxes||[]).map(p=>[...p.box]);selected=-1;$('status').value='draft';$('all').checked=false;edits();render();
message('Đã chép vào bản nháp. Xóa khung sai, vẽ thêm biển bị sót và kiểm đủ biển trước khi duyệt.');};
$('evaluate').onclick=async()=>{try{if(dirty)throw Error('Lưu nhãn hiện tại trước khi đánh giá.');const r=await api('/api/evaluate',{});
const rows=r.reports.filter(v=>v.confidence===.25);message(`${r.reviewed_images} ảnh toàn cảnh đã duyệt; ${r.pending_images.length} ảnh còn chờ.\\n`+
rows.map(v=>`${v.model}: TP ${v.tp}, FP ${v.fp}, FN ${v.fn}`).join('\\n'));}catch(e){message(e.message,true)}};
"""
                html=html.replace('</script>',bridge+'\n</script>')
                self.send(200,html.encode('utf-8'),'text/html; charset=utf-8');return
            super().do_GET()
        def do_POST(self):
            if self.path!='/api/evaluate':super().do_POST();return
            if not self.local() or self.headers.get('Content-Type','').split(';')[0]!='application/json':
                self.js(403,{'error':'Chỉ nhận JSON từ app local.'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<4096:raise ValueError('Invalid request size')
                json.loads(self.rfile.read(length))
                result=evaluate(store,json.loads((store.root/'predictions.json').read_text(encoding='utf-8')),store.root/'evaluation')
                self.js(200,result)
            except (ValueError,KeyError,OSError,TypeError) as exc:self.js(400,{'error':str(exc)})
    return Handler

def serve(root,port):
    store=FullFrameStore(root)
    server=ThreadingHTTPServer(('127.0.0.1',port),fullframe_handler_for(store))
    print(f'Fullframe review: http://127.0.0.1:{port} | {store.root}',flush=True)
    try:server.serve_forever()
    finally:server.server_close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['serve','evaluate','export'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--port',type=int,default=8767)
    args=p.parse_args()
    if args.action=='serve':serve(args.root,args.port);return
    store=FullFrameStore(args.root)
    if args.action=='export':result=store.export()
    else:result=evaluate(store,json.loads((args.root/'predictions.json').read_text(encoding='utf-8')),args.root/'evaluation')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
