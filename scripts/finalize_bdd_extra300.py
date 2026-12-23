"""Publish 300 disjoint, visually inspected AI background crops with evidence."""
import sys,json,hashlib,shutil,csv,html,zipfile
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
import cv2
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_bdd_extra300 import PROJECT,OLD,OUT,ART,sha,save
from scripts.screen_archive9_vnlp import phash

def pixel(im):return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
def feature(im):return phash(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY))
def category(r):
    k=r['proposal_kind']
    return 'mined' if k=='model_suspected_false_positive' else 'sign' if 'sign' in k else 'upper' if 'upper' in k else 'road'

def main():
    allrows=[];decisions={};audit={}
    for root in [OUT,OUT/'round2']:
        dd=json.loads((root/'visual-decisions.json').read_text(encoding='utf-8'))
        pp=json.loads((root/'proposals.json').read_text(encoding='utf-8'))
        assert len(pp)==len(dd)
        aa={r['image_id']:r for r in json.loads((root/'overlap-audit/overlap-screen.json').read_text(encoding='utf-8'))}
        for p in pp:
            cid=p['crop_id'];d=dd[cid];assert cid not in decisions
            p={**p,'visual_verdict':d['verdict'],'note':d['note'],
               'crop_url':(root/'crops'/f'{cid}.png').relative_to(OUT).as_posix(),
               'context_url':(root/'contexts'/f'{cid}.png').relative_to(OUT).as_posix(),
               'evidence_sheet':(root/d['evidence_sheet']).relative_to(OUT).as_posix(),
               'source_url':Path(p['source_path']).as_uri(),'selected':False,'exclusion_reasons':[]}
            assert sha(p['source_path'])==p['source_sha256']
            with Image.open(p['source_path']) as raw:
                source=ImageOps.exif_transpose(raw).convert('RGB');expected=source.crop(p['crop_xyxy'])
                assert pixel(source)==p['source_pixel_sha256']
            path=OUT/p['crop_url'];assert sha(path)==p['crop_sha256']
            with Image.open(path) as raw:actual=raw.convert('RGB')
            assert actual.size==expected.size and actual.tobytes()==expected.tobytes()
            p['pixel_sha256']=pixel(actual);p['phash']=feature(actual)
            if d['verdict']!='background_clear':p['exclusion_reasons'].append(d['verdict'])
            else:
                for k in ['source','crop']:
                    a=aa[cid+'_'+k]
                    assert not a['exact_source_byte_matches'] and not a['exact_RGB_matches_train_validation']
                    if a['phash_review_candidates']:p['exclusion_reasons'].append('old_dataset_phash_'+k)
            allrows.append(p);decisions[cid]=d;audit.update(aa)
    assert len(allrows)==568
    assert len({r['source_group'] for r in allrows})==568
    oldgroups={'bdd_'+Path(r['name']).stem.split('-')[0] for r in json.loads((OLD/'selected.json').read_text(encoding='utf-8'))}
    assert not oldgroups & {r['source_group'] for r in allrows}
    oldroot=OLD/'ai-review-20261021-v001/ai-negative-candidates'
    oldrows=json.loads((oldroot/'manifest.json').read_text(encoding='utf-8'))['rows'];assert len(oldrows)==302
    oldpixels={r['pixel_sha256'] for r in oldrows};oldfeatures=[]
    for r in oldrows:
        path=oldroot/r['image'];assert sha(path)==r['image_sha256']
        with Image.open(path) as im:rgb=im.convert('RGB');assert pixel(rgb)==r['pixel_sha256'];oldfeatures.append(feature(rgb))
    pool=[]
    for r in allrows:
        if r['exclusion_reasons']:continue
        if r['pixel_sha256'] in oldpixels:r['exclusion_reasons'].append('exact_old_302_crop')
        if min((r['phash']^h).bit_count() for h in oldfeatures)<=4:r['exclusion_reasons'].append('phash_old_302_crop_le4')
        if not r['exclusion_reasons']:pool.append(r)
    # Preserve a useful mix; prefer larger readable crops within each category.
    buckets=defaultdict(list)
    for r in pool:buckets[category(r)].append(r)
    for items in buckets.values():items.sort(key=lambda r:(-r['width']*r['height'],r['crop_id']))
    chosen=[];selectedpixels=set();near_rejections=[]
    def choose(r):
        if r['pixel_sha256'] in selectedpixels:
            r['exclusion_reasons'].append('exact_internal');return False
        if any((r['phash']^s['phash']).bit_count()<=4 for s in chosen):
            r['exclusion_reasons'].append('internal_phash_le4');near_rejections.append(r['crop_id']);return False
        r['selected']=True;chosen.append(r);selectedpixels.add(r['pixel_sha256']);return True
    for kind,quota in [('mined',105),('sign',90),('upper',55),('road',50)]:
        count=0
        while buckets[kind] and count<quota:count+=choose(buckets[kind].pop(0))
    for kind in ['mined','sign','upper','road']:
        while buckets[kind] and len(chosen)<300:choose(buckets[kind].pop(0))
    counts=Counter(r['visual_verdict'] for r in allrows)
    print('review',counts,'pool',len(pool),'selected',len(chosen),'by_kind',Counter(category(r) for r in chosen),flush=True)
    assert len(chosen)==300,'Need more independently reviewed clean reserve candidates'
    for r in allrows:
        if not r['selected'] and not r['exclusion_reasons']:r['exclusion_reasons'].append('clear_reserve_not_selected')
    protected=json.loads((OUT/'protected-before.json').read_text(encoding='utf-8'))
    assert all(sha(p)==h for p,h in protected.items())
    package=OUT/'ai-background-300';package.mkdir(exist_ok=False)
    (package/'images').mkdir();(package/'labels').mkdir()
    manifestrows=[]
    for r in sorted(chosen,key=lambda r:r['crop_id']):
        cid='bdd_extra_'+r['crop_id'];image=package/'images'/f'{cid}.png';label=package/'labels'/f'{cid}.txt'
        shutil.copyfile(OUT/r['crop_url'],image);label.write_bytes(b'')
        manifestrows.append({**{k:r[k] for k in ['crop_id','source_name','source_path','source_sha256','source_pixel_sha256','source_group','crop_xyxy','width','height','proposal_kind','pixel_sha256','note']},
            'candidate_id':cid,'image':image.relative_to(package).as_posix(),'label':label.relative_to(package).as_posix(),
            'image_sha256':sha(image),'label_sha256':sha(label),'annotation_origin':'AI_visual_review',
            'human_confirmed':False,'training_ready':False,'label_status':'AI_reviewed_negative_crop',
            'old_dataset_exact_and_phash_screen_passed':True,'group_id':r['source_group']})
    manifest={'schema':'AI-reviewed-background-crops/2','created_at':datetime.now().astimezone().isoformat(),
        'count':300,'additional_to_prior_302':True,'annotation_origin':'AI_visual_review','human_confirmed':False,
        'training_ready':False,'split':'unassigned','same_scene_independence_proved':False,
        'scope':'Only these cropped regions are negative proposals. Full source images may contain license plates. No training or merge performed.',
        'rows':manifestrows}
    save(package/'manifest.json',manifest)
    readme='''# 300 crop nền bổ sung — AI duyệt

300 crop từ 300 ảnh BDD train khác nhau, ngoài 500 ảnh nguồn của lượt cũ. Có PNG giữ nguyên pixel và label YOLO rỗng theo đánh giá AI. Ảnh toàn cảnh nguồn có thể có biển: chỉ crop trong manifest được coi là ứng viên nền.

Không trùng byte/RGB dữ liệu train/validation cũ; đã bỏ cờ pHash ảnh cha/crop theo ngưỡng train<=6, validation/test<=12; không đọc ảnh test. Không trùng pixel với 302 mẫu AI cũ/nội bộ, bỏ pHash crop<=4 với nhóm 302 cũ và nội bộ mới. pHash chỉ là sàng lọc, không chứng minh độc lập cảnh hay độ chính xác 100%.

annotation_origin=AI_visual_review; human_confirmed=false. Chưa ghép vào train/validation, chưa train, chưa đo mức giảm nhận nhầm. Khi ghép phải giữ nhóm nguồn cùng tập và đánh giá lại cả bỏ sót lẫn nhận nhầm. Không tự coi toàn bộ ảnh BDD là nền; BDD không gán nhãn biển số.

Xem gallery KET-QUA-300-ANH.html ở thư mục cha để đối chiếu crop/context/ảnh gốc, lý do giữ hoặc loại. Nhóm kiểm cờ và nhóm chưa chắc không nằm trong gói 300.
'''
    (package/'README.md').write_text(readme,encoding='utf-8')
    checks={p.relative_to(package).as_posix():sha(p) for p in package.rglob('*') if p.is_file()};save(package/'checksums.json',checks)
    archive=OUT/'bdd100k_ai_background_extra300_20261022_v002.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(package).as_posix())
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n',encoding='ascii')
    for r in allrows:r.pop('phash')
    save(OUT/'reviewed-proposals.json',allrows)
    with (OUT/'DANH-SACH-300.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['candidate_id','source_name','group_id','proposal_kind','width','height','note','annotation_origin','human_confirmed']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(manifestrows)
    payload=json.dumps(allrows,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>300 mẫu nền bổ sung — AI duyệt</title>
<style>body{font:16px system-ui;margin:24px;background:#f5f7f6;color:#17372f}header{position:sticky;top:0;background:#f5f7f6;padding:12px;z-index:1}select,input{padding:10px;margin:5px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}article{background:white;padding:16px;border-radius:12px;border:1px solid #ccd8d2}figure{margin:0;display:flex;gap:8px}figure a{width:50%}img{width:100%;height:230px;object-fit:contain;background:#e9efec}small{display:block;overflow-wrap:anywhere}a{color:#176d56}p{line-height:1.5}</style>
<header><h1>300 mẫu nền mới — AI đã duyệt</h1><p>Crop từ 300 ảnh nguồn riêng biệt; loại cờ trùng theo kiểm tra hiện có. Đây là đánh giá AI, chưa ghép/train và không bảo đảm tuyệt đối. Chỉ crop là ứng viên nền; ảnh toàn cảnh có thể có biển.</p>
<a href="bdd100k_ai_background_extra300_20261022_v002.zip">Tải gói 300 PNG + label rỗng + manifest</a> · <a href="DANH-SACH-300.csv">Danh sách CSV</a> · <a href="BAO-CAO.md">Báo cáo</a><br>
<select id="filter"><option value="selected">300 đã chọn</option><option value="clear">Tất cả nền AI đánh giá rõ</option><option value="uncertain">Chưa chắc</option><option value="risk">Có biển/xe hoặc rủi ro</option><option value="excluded">Không đưa vào gói 300</option><option value="all">Toàn bộ mẫu đã xem</option></select>
<input id="query" placeholder="Tìm mã hoặc ghi chú"><strong id="count"></strong></header><main id="cards"></main>
<script id="data" type="application/json">PAYLOAD</script><script>
const rows=JSON.parse(document.getElementById('data').textContent);const filter=document.getElementById('filter'),query=document.getElementById('query'),cards=document.getElementById('cards');
function draw(){const q=query.value.toLowerCase(),mode=filter.value;const visible=rows.filter(r=>(mode==='all'||mode==='selected'&&r.selected||mode==='clear'&&r.visual_verdict==='background_clear'||mode==='uncertain'&&r.visual_verdict==='uncertain'||mode==='risk'&&r.visual_verdict==='plate_or_vehicle_risk'||mode==='excluded'&&!r.selected)&&JSON.stringify(r).toLowerCase().includes(q));cards.replaceChildren();document.getElementById('count').textContent=visible.length+' mẫu';for(const r of visible){const a=document.createElement('article'),h=document.createElement('h2');h.textContent=r.crop_id+' · '+(r.selected?'Đã chọn':r.visual_verdict);a.append(h);const fig=document.createElement('figure');for(const [url,label] of [[r.crop_url,'Crop thực'],[r.context_url,'Vùng xung quanh']]){const link=document.createElement('a');link.href=url;link.target='_blank';const im=document.createElement('img');im.src=url;im.alt=label+' '+r.crop_id;im.loading='lazy';link.append(im,document.createTextNode(label));fig.append(link);}a.append(fig);const note=document.createElement('p');note.textContent=r.note;a.append(note);const small=document.createElement('small');small.textContent=r.width+'×'+r.height+' · '+r.proposal_kind+' · '+r.source_name;a.append(small);if(!r.selected){const why=document.createElement('p');why.textContent='Để riêng: '+r.exclusion_reasons.join(', ');a.append(why);}for(const [url,label] of [[r.source_url,'Ảnh gốc'],[r.evidence_sheet,'Bằng chứng duyệt']]){const l=document.createElement('a');l.href=url;l.target='_blank';l.textContent=label;a.append(l,document.createTextNode(' · '));}cards.append(a);}}filter.addEventListener('change',draw);query.addEventListener('input',draw);draw();
</script></html>'''.replace('PAYLOAD',payload)
    (OUT/'KET-QUA-300-ANH.html').write_text(page,encoding='utf-8')
    summary={'reviewed_crops':568,'visual_verdicts':dict(counts),'selected':300,'selected_by_kind':dict(Counter(category(r) for r in chosen)),
        'selected_distinct_source_groups':300,'prior_500_source_groups_excluded':True,'prior_302_exact_crop_duplicates':0,
        'selected_old_dataset_exact_or_phash_flags':0,'selected_internal_or_prior_302_phash_le4':0,
        'near_internal_exclusions':near_rejections,'pixel_replay_verified':568,'old_test_pixel_reads':0,
        'source_inference_reused':True,'new_inference_or_training':False,'protected_files_unchanged':True,
        'human_confirmed':False,'training_ready':False,'same_scene_independence_proved':False,
        'package':str(archive),'package_sha256':sha(archive),'created_at':datetime.now().astimezone().isoformat()}
    save(OUT/'receipt.json',summary);save(ART/'receipt.json',summary)
    report=f'''# Bổ sung 300 crop nền — 2026-10-22

Đã trực tiếp xem 36 sheet gồm 568 crop kèm context, mỗi crop có quyết định AI riêng. Kết quả sơ bộ: {counts['background_clear']} nền rõ, {counts['plate_or_vehicle_risk']} có xe/biển hoặc rủi ro, {counts['uncertain']} chưa chắc. Chọn đúng 300 crop sau sàng lọc trùng, từ 300 ảnh nguồn/nhóm prefix khác nhau, không dùng lại 500 nguồn lượt cũ. Không phải 300 ảnh toàn cảnh đã gán đầy đủ GT.

Phân nhóm gói cuối: {summary['selected_by_kind']}. Mined là ROI model thực sự dự đoán với standard640/conf0.25/IoU0.7 trong log 5.000 ảnh cũ và AI nhận định là nền. Các nhóm còn lại là nền thông thường, không được tính là model nhận nhầm.

Kiểm 568/568 crop đúng pixel ảnh nguồn, source SHA khớp. Đối chiếu 33.874 train/validation RGB và 37.596 pHash metadata cũ; không đọc ảnh/nhãn test. Loại mọi cờ pHash của cả ảnh cha lẫn crop (train<=6, val/test<=12), loại trùng pixel và pHash<=4 với 302 crop cũ/nội bộ gói mới. Các kiểm tra hình ảnh này không chứng minh độc lập cùng cảnh tuyệt đối; group prefix BDD là quy tắc bảo thủ, không phải video ID được xác thực.

Gói ZIP chứa 300 PNG giữ pixel + 300 label rỗng + manifest/checksums/README. Chỉ ROI crop được đề xuất âm. Fullframe có thể chứa biển; không dùng label rỗng cho fullframe. human_confirmed=false, annotation_origin=AI_visual_review; chưa chốt split/ghép với train cũ nên training_ready=false. Không train/đổi model, không có bằng chứng giảm FP từ bộ này. Cần chọn tỷ lệ trộn và đánh giá precision/recall trước khi thay model app.

Hash model, review manifest/tiến độ và bộ AI 302 cũ giữ nguyên. Dùng lại inference sẵn có; không tải hoặc cài package. Không phát lệnh tắt máy trong yêu cầu này.

ZIP SHA256: {summary['package_sha256']}. Đường dẫn kết quả: {OUT}. Bằng chứng: {ART}.
'''
    (OUT/'BAO-CAO.md').write_text(report,encoding='utf-8');(PROJECT/'docs/bdd100k-extra300-2026-10-22.md').write_text(report,encoding='utf-8')
    for name in ['visual-decisions.json','reviewed-proposals.json','DANH-SACH-300.csv']:
        shutil.copyfile(OUT/name,ART/name)
    shutil.copyfile(OUT/'round2/visual-decisions.json',ART/'round2-visual-decisions.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
