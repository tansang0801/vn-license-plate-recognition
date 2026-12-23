"""Publish explicit AI crop review, without impersonating user approval or training."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps

PROJECT=Path(__file__).resolve().parents[1]
PARENT=Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001')
OUT=PARENT/'ai-review-20261021-v001'
ART=PROJECT/'artifacts/bdd100k-ai-review-20261021-v001'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    proposals=json.loads((OUT/'proposals.json').read_text(encoding='utf-8'))
    decisions=json.loads((OUT/'visual-decisions.json').read_text(encoding='utf-8'))
    controls=json.loads((OUT/'controls.json').read_text(encoding='utf-8'))
    control_decisions=json.loads((OUT/'control-decisions.json').read_text(encoding='utf-8'))
    source_rows=json.loads((PARENT/'review/manifest.json').read_text(encoding='utf-8'))['rows']
    by_source={r['image_id']:r for r in source_rows}
    overlap={r['image_id']:bool(r['phash_review_candidates']) for r in json.loads((PARENT/'overlap-screen.json').read_text(encoding='utf-8'))}
    assert len(proposals)==len(decisions)==400 and set(decisions)=={f'{i:03d}' for i in range(1,401)}
    assert len(controls)==len(control_decisions)==100
    assert Counter(d['verdict'] for d in decisions.values())=={'background_clear':299,'plate_or_vehicle_risk':72,'uncertain':29}
    candidate=OUT/'ai-negative-candidates'
    candidate.mkdir(exist_ok=False)
    (candidate/'images').mkdir();(candidate/'labels').mkdir()
    published=[];gallery=[];pixel_keys=set();duplicates=[]

    def publish(item,image_path,name,kind,crop_xyxy):
        parent_id=item['source_image_id']
        row=by_source[parent_id]
        with Image.open(image_path) as raw: rgb=raw.convert('RGB')
        key=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
        if key in pixel_keys:
            duplicates.append({'candidate_id':name,'pixel_sha256':key});return
        pixel_keys.add(key)
        path=candidate/'images'/f'{name}.png';label=candidate/'labels'/f'{name}.txt'
        shutil.copyfile(image_path,path);label.write_bytes(b'')
        published.append({'candidate_id':name,'kind':kind,'source_image_id':parent_id,
                          'source_name':item['source_name'],'group_id':row['group_id'],
                          'crop_xyxy':crop_xyxy,'image':path.relative_to(candidate).as_posix(),
                          'label':label.relative_to(candidate).as_posix(),'width':rgb.width,'height':rgb.height,
                          'image_sha256':sha(path),'pixel_sha256':key,'label_sha256':sha(label),
                          'annotation_origin':'AI_visual_review','reviewer':'Codex AI',
                          'label_status':'AI_negative_proposal_NOT_user_approved',
                          'parent_overlap_flag':overlap[parent_id],
                          'human_confirmed':False,'training_ready':False,
                          'new_crop_cross_dataset_overlap_audit_complete':False})

    for p in proposals:
        key=p['crop_id'];d=decisions[key]
        assert d['crop_id']==key and not d['human_confirmed']
        crop_path=OUT/'crops'/f'{key}.png'
        assert sha(crop_path)==p['crop_sha256']
        # Exact pixel check independently replays crop from original source.
        assert sha(p['source_path'])==p['source_sha256']
        with Image.open(p['source_path']) as raw:
            expected=ImageOps.exif_transpose(raw).convert('RGB').crop(p['crop_xyxy'])
        with Image.open(crop_path) as raw:
            actual=raw.convert('RGB')
            assert actual.size==expected.size and np.array_equal(np.asarray(actual),np.asarray(expected))
        if d['verdict']=='background_clear':
            publish(p,crop_path,'crop_'+key,'crop',p['crop_xyxy'])
        row=by_source[p['source_image_id']]
        gallery.append({**p,'visual_verdict':d['verdict'],'note':d['note'],
                        'human_confirmed':False,'training_ready':False,
                        'full_frame_url':'../review/'+row['relative_path']})
    for d in control_decisions:
        if d['verdict']!='background_clear':continue
        c=controls[int(d['control_id'])-1]
        assert d['native_fullframe_visually_inspected']
        row=by_source[c['review_image_id']]
        publish({'source_image_id':c['review_image_id'],'source_name':c['name']},
                PARENT/'review'/row['relative_path'],'full_control_'+d['control_id'],'full_frame',[0,0,c['width'],c['height']])
    assert len(published)==302 and not duplicates
    assert all((candidate/r['label']).read_bytes()==b'' for r in published)
    assert not (candidate/'data.yaml').exists()
    manifest={'schema':'AI-reviewed-negative-proposals/1','annotation_origin':'AI','human_confirmed':False,
              'training_ready':False,'warning':'Explicit AI judgments only. User review, cross-dataset crop overlap, scene/split reconciliation and mixing policy remain before training.',
              'rows':published}
    save(candidate/'manifest.json',manifest)
    save(OUT/'reviewed-proposals.json',gallery)
    fields=['crop_id','visual_verdict','note','source_name','source_image_id','source_group','width','height','parent_overlap_flag','human_confirmed','training_ready']
    for filename,rows in [('AI-REVIEW-400.csv',gallery),('CAN-XEM-LAI-29.csv',[r for r in gallery if r['visual_verdict']=='uncertain']),
                          ('LOAI-KHOI-NHOM-AM-72.csv',[r for r in gallery if r['visual_verdict']=='plate_or_vehicle_risk'])]:
        with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    payload=json.dumps(gallery,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Duyệt AI — BDD100K</title><style>body{font:16px Segoe UI,sans-serif;background:#f3f6f4;color:#22352f;margin:24px}h1{font-size:27px}.notice{padding:16px;background:#fff1d1;border-radius:8px;line-height:1.6}nav{position:sticky;top:0;background:#f3f6f4;padding:12px 0;display:flex;gap:8px;flex-wrap:wrap}button{padding:10px 14px;cursor:pointer;border:1px solid #78978a;border-radius:7px;background:white;color:#22352f}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(410px,1fr));gap:16px}.card{background:white;padding:14px;border:1px solid #ccd9d1;border-radius:9px}.pair{display:flex;gap:6px}.pair a{width:50%}.pair img{width:100%;height:220px;object-fit:contain;background:#eef1ee}a{color:#176446}.flag{color:#ae5300;font-weight:bold}.risk{color:#b32626}.clear{color:#176446}small{display:block;overflow-wrap:anywhere}.note{min-height:42px}</style><h1>Kết quả duyệt sơ bộ bằng AI</h1><p class="notice">400 crop đã được xem cùng vùng xung quanh: <b>299 nền rõ, 72 không dùng làm mẫu âm, 29 chưa chắc</b>. Thêm 3 ảnh toàn cảnh được AI xem ở độ phân giải gốc và không thấy biển. Đây là nhãn đề xuất của AI, chưa phải xác nhận của bạn; chưa ghép vào train. Cờ gần trùng của ảnh cha vẫn giữ nguyên. 100 ảnh đối chứng được xem tổng quan, không tự gán nhãn rỗng khi có xe hoặc không rõ. Bên trái là crop chính xác; bên phải là vùng xung quanh, có thể có biển xe nằm ngoài crop.</p><p><a href="AI-REVIEW-400.csv">Danh sách 400</a> · <a href="CAN-XEM-LAI-29.csv">29 cần xem kỹ</a> · <a href="LOAI-KHOI-NHOM-AM-72.csv">72 loại khỏi nhóm âm</a> · <a href="BAO-CAO-AI.md">Báo cáo</a></p><nav><button data-filter="uncertain">29 chưa chắc</button><button data-filter="background_clear">299 nền rõ</button><button data-filter="plate_or_vehicle_risk">72 có rủi ro</button><button data-filter="flag">Cờ trùng của ảnh cha</button><button data-filter="all">Tất cả 400</button></nav><p id="count"></p><main id="grid" class="grid"></main><script id="data" type="application/json">'''+payload+'''</script><script>const rows=JSON.parse(document.getElementById('data').textContent),grid=document.getElementById('grid');function show(filter){grid.replaceChildren();let selected=rows.filter(r=>filter==='all'||filter==='flag'&&r.parent_overlap_flag||r.visual_verdict===filter);document.getElementById('count').textContent=selected.length+' crop · AI, chưa xác nhận người dùng';for(const r of selected){let box=document.createElement('section');box.className='card';let h=document.createElement('h2');h.textContent='Crop '+r.crop_id+' · '+({background_clear:'Nền rõ',plate_or_vehicle_risk:'Không dùng làm âm',uncertain:'Chưa chắc'})[r.visual_verdict];h.className=r.visual_verdict==='background_clear'?'clear':'risk';box.append(h);let pair=document.createElement('div');pair.className='pair';for(const folder of ['crops','contexts']){let a=document.createElement('a'),im=document.createElement('img');a.href=folder+'/'+r.crop_id+'.png';im.src=a.href;im.loading='lazy';a.append(im);pair.append(a)}box.append(pair);let note=document.createElement('p');note.textContent=r.note;note.className='note';box.append(note);if(r.parent_overlap_flag){let f=document.createElement('p');f.className='flag';f.textContent='Ảnh cha có cờ pHash: cần đối chiếu, chưa chứng minh trùng.';box.append(f)}let source=document.createElement('small');source.textContent=r.source_name+' | crop '+r.width+'×'+r.height+' | '+r.crop_xyxy.join(', ');box.append(source);let original=document.createElement('a');original.href=r.full_frame_url;original.textContent='Mở toàn cảnh gốc';box.append(original);grid.append(box)}}document.querySelectorAll('button[data-filter]').forEach(b=>b.onclick=()=>show(b.dataset.filter));show('uncertain');</script></html>'''
    (OUT/'KET-QUA-DUYET-AI.html').write_text(page,encoding='utf-8')
    before=json.loads((OUT/'protected-before.json').read_text(encoding='utf-8'))
    changes=[p for p,h in before.items() if sha(p)!=h]
    report={'status':'AI_VISUAL_REVIEW_COMPLETE_PROPOSALS_NOT_TRAINING_READY',
            'created_at':datetime.now().astimezone().isoformat(),'crop_visual_reviews':400,
            'crop_counts':dict(Counter(d['verdict'] for d in decisions.values())),
            'control_overviews_inspected':100,'control_native_fullframes_inspected':5,'fullframe_negative_AI_proposals':3,
            'candidate_negatives':len(published),'candidate_parent_overlap_flags':sum(r['parent_overlap_flag'] for r in published),
            'byte_or_pixel_duplicates_in_negative_proposals':len(duplicates),'crop_pixel_replays_verified':400,
            'evidence_sheets':30,'annotation_origin':'AI','human_confirmed':False,'training_ready':False,
            'labels_empty_only_for_explicit_AI_negative_proposals':True,'positive_risk_and_uncertain_not_labeled_negative':True,
            'no_data_yaml':True,'old_model_and_review_changes_observed':changes,'model_training':False,
            'fullframe_plate_annotation_completed':False,'new_crop_cross_dataset_overlap_audit_complete':False,
            'note':'Model predictions only defined the regions to inspect. Visual judgments were recorded separately after viewing all 25 crop/context sheets, 5 control overview sheets and 5 native fullframes. No user confirmations forged.'}
    save(OUT/'receipt-ai-review.json',report);save(ART/'receipt-ai-review.json',report)
    text=f'''# Duyệt BDD100K bằng AI — 2026-10-21

Đã xem 400 crop kèm vùng xung quanh, xem tổng quan 100 ảnh đối chứng, mở thêm 5 ảnh toàn cảnh ở độ phân giải gốc. Đây là duyệt **AI**, chưa phải xác nhận người dùng và không phải gán đầy đủ bbox cho 500 ảnh toàn cảnh.

- 299 crop nền rõ ràng theo đánh giá AI.
- 72 crop có biển hoặc rủi ro chứa biển: không tạo label âm.
- 29 crop chưa chắc chắn: không tạo label âm.
- Trong 5 ảnh toàn cảnh xem kỹ, 3 ảnh không thấy biển; 2 ảnh có xe xa hoặc ở mép nên không dùng làm âm.
- Lưu 302 ứng viên âm (299 crop +3 toàn cảnh) với label rỗng trong **ai-negative-candidates**; manifest ghi rõ AI_negative_proposal_NOT_user_approved, human_confirmed=false, training_ready=false. Không có data.yaml và chưa ghép/train.
- {report['candidate_parent_overlap_flags']} ứng viên âm có ảnh cha bị gắn cờ pHash, giữ nguyên để đối chiếu. Cờ là sàng lọc chứ chưa xác nhận trùng.
- 400/400 crop kiểm lại đúng pixel ảnh nguồn theo tọa độ, 0 trùng pixel nội bộ nhóm 302. Chưa hoàn tất đối chiếu **crop mới** với pixel/gần trùng/cùng cảnh của dữ liệu cũ; kết quả không trùng của 500 toàn cảnh không được tự suy rộng sang crop.

Mở **KET-QUA-DUYET-AI.html**, mặc định hiện 29 trường hợp chưa chắc. Có bộ lọc nền rõ/rủi ro/cờ ảnh cha và liên kết crop, vùng xung quanh, toàn cảnh gốc. Nhận xét tiếng Anh ngắn được giữ theo từng crop để truy vết đối tượng đã xem. Người dùng có thể kiểm lại hoặc bỏ các trường hợp AI đánh giá sai. Các vùng có biển nước ngoài vẫn phải coi là plate; không lấy prediction làm nhãn dương tự động.

Sau đó kiểm nhóm cảnh/đối chiếu crop với dữ liệu cũ, chọn phần phù hợp môi trường Việt Nam (BDD có cảnh tuyết/cảnh nước ngoài), chốt dữ liệu rồi mới đóng gói run Colab mới. Bộ ảnh và quyết định duyệt cũ không bị ghi đè. Không có bằng chứng cải thiện model từ lần này vì chưa train/evaluate.

Kết quả: {OUT.as_posix()}. Bằng chứng: {ART.as_posix()}.
Thay đổi quan sát ở các file gốc đã bảo vệ: {changes}. Mọi file tạo trong thư mục AI riêng. Lần này không gửi thêm lệnh tắt máy.
'''
    for p in [OUT/'BAO-CAO-AI.md',ART/'README.md',PROJECT/'docs/bdd100k-ai-review-2026-10-21.md']:
        p.write_text(text,encoding='utf-8')
    for name in ['visual-decisions.json','control-decisions.json','reviewed-proposals.json']:
        shutil.copyfile(OUT/name,ART/name)
    save(candidate/'checksums.json',{p.relative_to(candidate).as_posix():sha(p) for p in candidate.rglob('*') if p.is_file()})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
