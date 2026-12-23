"""Replay the user's scene with the existing app; record predictions, not approved labels."""
from pathlib import Path
import sys, json, hashlib
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
APP = Path('D:/app')
sys.path.insert(0, str(APP))
from pipeline.service import ModelService

OUT = ROOT/'artifacts/building-false-positive-20261013-v001'
OUT.mkdir(parents=True, exist_ok=False)
source = APP/'outputs/20261013-152709-7502bdef/image-003/original.png'
payload = source.read_bytes()
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
protected = [APP/'app_config.json', APP/'models/detection/best.pt', APP/'models/ocr/best.pt', source]
before = {str(p):sha(p) for p in protected}
service = ModelService()
runs = {}
try:
    for profile in ('standard640','standard960','tiled640'):
        runs[profile] = service.run_images([(source.name,payload)],'pipeline',inference_profile=profile)
        r = runs[profile]['results'][0]
        assert r['status'] == 'success'
        print(profile,[(p['plate_id'],round(p['detection_conf'],3),p['ocr_transcript']) for p in r['plates']],flush=True)
        (OUT/'results.json').write_text(json.dumps(runs,ensure_ascii=False,indent=2),encoding='utf-8')
finally:
    service.close()
assert all(sha(p)==before[str(p)] for p in protected)
observations = {
    'recorded_at':datetime.now().astimezone().isoformat(),
    'source_user_run':'20261013-152709-7502bdef/image-003',
    'replay_source':'Original decoded RGB PNG; not screenshot or manually selected region.',
    'unchanged_hashes':before, 'training':False, 'test_dataset_reads':0,
    'geometry_fixture_verification_reference':str(APP/'outputs/tiled-inference-update-20261013/tests-03.xml'),
    'visual_review':{'tiled_id_1':'False positive: skyline/buildings/banner region',
                    'tiled_id_2':'False positive: building facade',
                    'tiled_id_3':'Plate region on three-wheeled vehicle; OCR not approved',
                    'tiled_id_4':'Motorbike plate region; OCR not approved',
                    'standard960_id_1':'False positive: sidewalk/railings',
                    'standard960_id_2':'Incorrect large box around riders/road; not a tight plate bbox'},
    'complete_ground_truth':'Not available; no overall recall/precision computed',
    'cause_boundary':'Detector supplies false building crops; OCR produces plate-like strings from non-plate inputs.',
    'training_cause':'Unverified hypothesis: insufficient hard background examples / domain mismatch. Not established by this scene alone.'}
(OUT/'observations.json').write_text(json.dumps(observations,ensure_ascii=False,indent=2),encoding='utf-8')
rows = []
for profile,run in runs.items():
    r=run['results'][0]
    vals = ', '.join(f"#{p['plate_id']} conf{p['detection_conf']:.3f}: {p['ocr_transcript']}" for p in r['plates'])
    rows.append(f"|{profile}|{r['detection_inference']['forward_count']}|{len(r['plates'])}|{vals}|")
report = '''# Ca nhận nhầm tòa nhà — 13/10/2026

Đối chiếu ảnh người dùng gửi với output của run20261013-152709-7502bdef/image-003, đúng4bbox/confidence/transcript. Chạy lại ảnh RGB gốc qua app thật với640/960/chia ảnh; giữ confidence0,25, NMS0,7, checkpoint và config. Không thay dataset hoặc train.

|Chế độ|Forward|Bbox|Prediction (chưa phải nhãn đúng)|
|---|---:|---:|---|
'''+ '\n'.join(rows)+'''

Hai bbox phía trên ảnh chia ô là tòa nhà/vùng nền, không phải biển số: #1confidence0,478, OCR53HC00000; #2confidence0,260, OCR560055023. #2đã tồn tại trong chế độ640; #1thêm ở chia ảnh. Vì vậy lỗi không chỉ do chia ảnh. Chia ảnh thêm biển thật ở xe ba bánh nhưng cũng thêm nền sai. #3/#4là vùng biển trên xe, chưa duyệt transcript.

OCR score trên nền #1=0,735/#2=0,653 không chứng minh đó là biển. OCR là mô hình đọc chuỗi trong crop; crop không phải biển vẫn có thể cho chuỗi giống biển. NMS xóa trùng, không xác nhận vật thể. Tăng confidence0,5 loại hai nền ở ca này nhưng cũng loại biển xe ba bánh0,435; motorbike0,667 giữ lại. Không chốt threshold từ một ảnh.

Kết luận nguyên nhân ở ranh giới pipeline: detector phát sinh crop nền; OCR vẫn decode crop. Chưa chứng minh nguyên nhân huấn luyện cụ thể (thiếu hard negatives/domain shift chỉ là giả thuyết). Ghi ca lỗi để tạo nhóm đánh giá có bbox được duyệt. Không tự lấy prediction làm nhãn.

Hướng xử lý dữ liệu: thu thập ảnh nền/tòa nhà/biển hiệu dễ nhận nhầm và ảnh có biển nhỏ trong bối cảnh tương tự. Ảnh toàn cảnh có biển phải gán đủ các biển theo policy; chỉ crop đã xem và xác nhận không có biển mới dùng như mẫu nền label rỗng. Giữ nhóm đánh giá riêng theo cảnh/nguồn, không vừa tune vừa tính điểm trên ảnh này. Sau đó train run mới, so recall biển nhỏ và số false positives/ảnh. [Tài liệu Ultralytics về thu thập ca khó và nhãn](https://docs.ultralytics.com/yolov5/tutorials/train-custom-data/).

Gating theo dạng chuỗi OCR hay vị trí trên/dưới ảnh chỉ là heuristic, vẫn có thể giữ53HC00000 sai hoặc bỏ biển đúng; không dùng làm bằng chứng detector đã được sửa.
'''
report += '\n![Kết quả chia ảnh](D:/app/outputs/'+runs['tiled640']['run_id']+'/image-001/overlay.png)\n'
(OUT/'report.md').write_text(report,encoding='utf-8')
(ROOT/'docs/ca-loi-detection-toa-nha-2026-10-13.md').write_text(report,encoding='utf-8')
entry = '\n## '+observations['recorded_at']+' — BUILDING-FALSE-POSITIVE-20261013-001\n\n'+ '\n'.join(rows)+'\n\nĐã xem ảnh người dùng/log và replay3profile pipeline CPU thật. Hai bbox nền tòa nhà #1/.478 và#2/.260; #2có sẵn640, chia ảnh thêm#1 vàbiểnxe ba bánh. OCR decode nền, score không phải xác suất đó là biển. Không chốtthreshold/regex, khôngtrain/sửaweights/dataset/config; chưaGTđầyđủ hoặc nguyênnhândữliệuđượcxácminh. Hồ sơ '+str(OUT)+'; logapp từngUUID tựghi.\n'
for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',APP/'docs/nhat-ky-chay-app.md'):
    with journal.open('a',encoding='utf-8') as stream: stream.write(entry)
