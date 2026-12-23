"""Record observed implementation evidence; never executes model inference or training."""
from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
APP = Path('D:/app')
OUT = APP / 'outputs/tiled-inference-update-20261013'
ART = ROOT / 'artifacts/app-tiled-inference-20261013-v001'
ART.mkdir(parents=True, exist_ok=True)
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

now = datetime.now().astimezone().isoformat()
baseline = read(OUT/'before-hashes.json')
after = {p: sha(APP/p) for p in baseline}
for p in ('workers/detection_views.py', 'tests/test_detection_views.py', 'tests/test_pipeline_service.py'):
    after[p] = sha(APP/p)
for p in ('app.py','config.py','workers/detection_views.py','workers/detection_worker.py',
          'pipeline/service.py','tests/test_detection_views.py','tests/test_pipeline_service.py'):
    ast.parse((APP/p).read_text(encoding='utf-8'), filename=p)
settings = read(APP/'app_config.json')
assert settings['detection']['inference_profile'] == 'standard640'
model_unchanged = {p: after[p] == baseline[p] for p in baseline if p.startswith('models/')}
assert all(model_unchanged.values())
tests = ET.parse(OUT/'tests-03.xml').getroot()
suites = list(tests.iter('testsuite'))
test_count = sum(int(s.attrib['tests']) for s in suites)
assert test_count == 46 and all(int(s.attrib['errors'])+int(s.attrib['failures']) == 0 for s in suites)
checks = read(OUT/'real-image-comparison/verification.json')
records = read(OUT/'real-image-comparison/results.json')
live = read(APP/'outputs/20261013-140305-9e78035e/results.json')
assert len(live['results']) == 2
for image in live['results']:
    assert image['status'] == 'success' and len(image['plates']) == 3
    assert image['detection_inference']['forward_count'] == 13
    assert all(p['ocr_status'] == 'success' for p in image['plates'])
assert len({r['image_sha256'] for r in live['results']}) == 1
assert (OUT/'ui-browser.png').is_file()
health = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=10)
assert health.status == 200
receipt = {'recorded_at': now, 'scope': 'automatic app inference; no training',
           'app_version': '2026.10.13.1', 'model_hashes_unchanged': model_unchanged,
           'syntax': 'PASS', 'tests_passed': test_count, 'app_test': read(OUT/'ui-check.json'),
           'diagnostic': checks, 'live_browser_run': live['run_id'],
           'live_browser_input_count': 2, 'live_browser_unique_image_count': 1,
           'live_browser_duplicate_reason': 'Existing uploaded AI image retained; same-byte file re-added for hot-reloaded UI.',
           'live_browser_pipeline': 'PASS: each copy has 3 detections and 3 successful OCR requests',
           'health_status': health.status, 'default_profile': 'standard640',
           'cpu_only_verified': True, 'CUDA_verified': False,
           'formal_accuracy': 'Not evaluated: diagnostic images have no approved complete bbox GT.',
           'test_dataset_reads': 0, 'train': False, 'dataset_modified': False,
           'backup': str(OUT/'before'), 'screenshot': str(OUT/'ui-browser.png')}
save(OUT/'verification.json', receipt)
save(ART/'verification.json', receipt)
save(ART/'diagnostic-results.json', records)
save(ART/'live-browser-results.json', live)
(ART/'ui-browser.png').write_bytes((OUT/'ui-browser.png').read_bytes())

rows = []
for case in records:
    v = case['variants']
    cells = [f"{v[p]['plate_count']} / {v[p]['inference_details']['forward_count']} / {v[p]['latency_ms']:.0f}"
             for p in ('standard640','standard960','tiled640')]
    rows.append('| '+case['name']+' | '+' | '.join(cells)+' |')
report = f'''# Triển khai chia ảnh Detection trong app — 13/10/2026

App **D:/app**, phiên bản **2026.10.13.1**. Người dùng duyệt triển khai đề xuất cải thiện. Đã thêm ba lựa chọn trong **Thông số Detection → Cách tìm biển số** và chạy kiểm trên checkpoint thật; không train lại hoặc đổi dataset. Mặc định cấu hình vẫn là **Nhanh · 640**; phiên Chrome đang hiển thị kết quả chế độ chia ảnh để người dùng xem.

## Cách sử dụng

1. Mở `D:/app/start_app.cmd` hoặc app đang chạy tại http://127.0.0.1:8501/.
2. Chọn Detection hoặc Detection + OCR. Trong Thông số Detection, chọn **Nhanh · 640**, **Toàn ảnh · 960**, hoặc **Biển nhỏ · chia ảnh**.
3. Bấm Kiểm tra / nạp lại model sau khi cập nhật mã. Đưa ảnh vào và bấm Xử lý ảnh.
4. Xem overlay và crop; tải JSON/CSV/PNG để đối chiếu. Mỗi lần chạy lưu config, nguồn, model hash, số lượt forward, tọa độ từng ô, phép inverse, số bbox bị lọc/gộp và thời gian trong thư mục UUID riêng.

OCR ảnh crop không dùng bộ chọn Detection. Chia ảnh có thể tốn nhiều thời gian và tạo thêm khung nhận nhầm; không dùng số bbox làm số biển đúng.

## Mã và hình học

- `workers/detection_views.py`: tạo lưới từ RGB gốc. Ô512, overlap20%; có ô cuối sát biên, quét toàn ảnh trước, không dừng sớm khi đã thấy một biển. Ảnh nhỏ không forward ô trùng với toàn ảnh. Giới hạn256 ô; vượt giới hạn báo lỗi trước inference.
- `workers/detection_worker.py`: whole pass640 và mỗi tile640; lựa chọn960 letterbox trực tiếp ảnh gốc sang960. Mỗi view RGB → letterbox pad114 → CHW float/255 đúng một lần. Inverse bbox theo affine của view, clip, cộng offset về ảnh gốc; crop OCR từ RGB gốc.
- NMS trong view theo slider (kiểm thực0,7), confidence0,25. NMS gộp các view IoU0,5, CPU, áp max_det300 toàn cục. Bbox gần nhau có thể bị gộp sai nếu overlap lớn; NMS không bảo đảm xóa mọi khung trùng khác hình học.
- Tile thêm lọc bbox diện tích >20% diện tích ô hoặc sát đường cắt nội bộ4pixel nguồn. Biên ảnh gốc được giữ; whole-pass không lọc hai điều kiện này. Đây là heuristic chọn sau thử ảnh AI, chưa tối ưu trên validation có GT. Có thể mất vật thể lớn/bbox sát đường cắt; overlap và whole-pass giảm rủi ro nhưng không bảo đảm thu hồi.
- `pipeline/service.py`: truyền đúng profile, chống worker cũ âm thầm chạy640, giữ pipeline crop/OCR, log riêng preprocessing/forward/merge. `app.py`, `app_config.json`, `config.py`: bộ chọn và phiên bản; không cài thêm SAHI/package.

Thiết kế tham khảo slicing/overlap/whole-pass/merge từ [hướng dẫn SAHI](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md) và [bài báo SAHI](https://arxiv.org/abs/2202.06934), đã tra trong lượt đề xuất. Đây là adapter riêng cho app, không phải tái lập kết quả bài báo.

## Model và môi trường thực

Detection YOLO11n augmentation B SHA256 `{after['models/detection/best.pt']}`,5.466.714byte. OCR SHA256 `{after['models/ocr/best.pt']}`. Hai hash khớp trước cập nhật. Backup sáu file cũ và hashes nằm tại `{OUT/'before'}`.

Windows/Python3.11.9, CPU (AMD Radeon không dùng CUDA). UI Streamlit1.55.0 trong venv riêng; Detection Torch2.9.1+cpu/TorchVision0.24.1+cpu/Ultralytics8.3.241/NumPy2.2.6/OpenCV4.10.0.84/Pillow11.0.0. OCR Torch2.2.1+cpu/TorchVision0.17.1+cpu/timm0.9.16, giữ stack hiện có. Không cài/tải package/model/dataset trong lượt này. CUDA chưa kiểm.

## Kết quả kiểm

**46 kiểm thử PASS** (`tests-03.xml`): RGB, shape/range, letterbox640/960, inverse/offset bất đối xứng, coverage, biên, bbox gần/trùng, empty detections, tile limit, worker protocol, checkpoint contract, pipeline, profile logging và chống worker cũ. Kiểm bằng dependency có sẵn; không thêm pytest vào venv production. AST/JSON và healthHTTP200 PASS. AppTest ba lựa chọn, refresh hai model, khóa control khi OCR crop: không exception.

Lần kiểm đầu lưu `tests-01.xml`:35 kiểm với1failure hình học integer quá chặt,5error quyền temp pytest và29pass. Lần hai `tests-02.xml`:35pass/1failure do expectation chưa phản ánh2bbox lọc sát biên. Đã dùng basetemp trong output và sửa kỳ vọng về float/candidate phù hợp contract, lần cuối46pass. Giữ cả hồ sơ lỗi, không che bỏ.

Lượt synthetic đầu (chưa lọc tile) tìm8bbox gồm3biển và5nhận nhầm. Sau lọc, tìm3biển tự động: xe tải0,712; xe máy0,853; ô tô0,821. Pipeline thật lưu tại `D:/app/outputs/20261013-133833-ea618602`, ba crop/OCR success. Transcript AI không phải ground truth OCR.

Chrome thật: run `{live['run_id']}`, hai bản cùng byte của cùng một ảnh AI (ảnh upload cũ giữ lại và file được thêm lại sau hot reload), mỗi bản13forward/12ô,3bbox và3OCR success. Không phải hai ảnh độc lập. Đã nhìn overlay/bảng/crop và lưu screenshot; kết quả+config+source hash+model status+CSV có trên disk. Không chạy lại train.

![Bằng chứng app]({OUT.as_posix()}/ui-browser.png)

## So sánh11ảnh chẩn đoán

Mười ảnh thật đã dùng trong lượt đối chiếu cũ và một ảnh AI;33cấu hình,157forward CPU thật. Tất cả ảnh nguồn giữ hash. Baseline640 của10ảnh thật khớp kết quả cũ trong sai số1e-3. Mỗi ô bảng là **bbox / số forward / latency ms**. Một lần quan sát CPU, chưa warmup, không gồm nạp model; không coi là benchmark throughput.

| Ảnh |640|960|Chia ảnh|
|---|---:|---:|---:|
{chr(10).join(rows)}

Đã xem overlay/crop: Dieu0096 chia ảnh thêm biển xe máy bên trái (2→3) nhưng vẫn bỏ xe buýt. Motorbikes-truck vẫn bỏ biển xe tải vàng. Used-car thêm khung mặt đường/cỏ, các khung đèn/bảng quảng cáo còn nhận nhầm. DSC9543 tìm thêm nhiều biển nhỏ nhưng có khung tường, biển hiệu và mặt đường;23bbox không nghĩa23biển đúng. Không có bbox GT đầy đủ được duyệt nên không tính precision/recall/mAP cho nhóm này, không khẳng định chế độ mới tốt hơn tổng thể.

![So sánh ảnh thật]({OUT.as_posix()}/real-image-comparison/Dieu0096-comparison.png)

## Bàn giao và giới hạn

Đã triển khai cải thiện inference tùy chọn, có baseline640 và960 để so cùng checkpoint. Tất cả lượt app lưu riêng và tự append nhật ký. Bước cần thiết để tăng chất lượng model vẫn là ảnh thực có bbox được duyệt, nhãn nhất quán cho biển nhỏ/xa và nền dễ nhận nhầm, đánh giá riêng nhóm khó rồi train một run mới có kiểm soát. Dataset nguồn/split/nhãn và hai weights được giữ nguyên; không đọc test hoặc đưa ảnh AI này vào train. Chưa có thay đổi model đã train, chưa có kết luận accuracy tổng thể.

Evidence tổng: `{OUT/'verification.json'}`; kết quả33cấu hình/overlay/crop trong `real-image-comparison/`; project copy `artifacts/app-tiled-inference-20261013-v001/`.
'''
(APP/'docs/chia-anh-detection-2026-10-13.md').write_text(report, encoding='utf-8')
(ROOT/'docs/trien-khai-chia-anh-detection-2026-10-13.md').write_text(report, encoding='utf-8')
readme = (APP/'README.md').read_text(encoding='utf-8').replace('**2026.10.12.1**','**2026.10.13.1**')
readme = readme.replace('Detection decode RGB một lần, letterbox 640×640 pad 114, CHW /255 một lần;',
    'Detection decode RGB một lần, letterbox trực tiếp từng view 640×640 hoặc 960×960 pad 114, CHW /255 một lần;')
marker = '## Chọn cách tìm biển số (13/10/2026)'
if marker not in readme:
    readme += '''\n## Chọn cách tìm biển số (13/10/2026)\n\nTrong **Thông số Detection → Cách tìm biển số** chọn **Nhanh · 640** (mặc định), **Toàn ảnh · 960** hoặc **Biển nhỏ · chia ảnh**. Chia ảnh chạy whole-pass và lưới512 overlap20%, gộp bbox về ảnh gốc rồi OCR crop; có thể tìm thêm biển nhỏ nhưng chậm hơn và vẫn nhận nhầm. Sau cập nhật, bấm **Kiểm tra / nạp lại model**. Không cần cài package hay thay checkpoint.\n\nĐã kiểm46test,33cấu hình ảnh/157forward CPU và pipeline+Chrome thật. Ảnh AI tìm3biển với chia ảnh so1biển640; nhóm ảnh thật vẫn có false positives/bỏ sót. Xem [báo cáo và ảnh minh họa](docs/chia-anh-detection-2026-10-13.md). Đây là cải thiện inference tùy chọn; chưa train model mới hoặc đo accuracy trên nhóm ảnh có GT.\n'''
(APP/'README.md').write_text(readme, encoding='utf-8')
after['README.md'] = sha(APP/'README.md')
save(OUT/'after-hashes.json', after)
save(ART/'source-hashes.json', after)
entry = f'''\n## {now} — APP-TILED-IMPLEMENTATION-20261013-001\n\nTriển khai app2026.10.13.1: lựa chọn640/960/chia ảnh512 overlap20%, inverse/offset/gộp NMS, lọc tile diện tích20% và đường cắt4px; giữ mặc định640. Model Detection/OCR hash bất biến, không train/cài/tải/đổi dataset/test.46test cuối PASS; giữ2báo cáo test ban đầu có lỗi temp/kỳ vọng fixture. AppTest/AST/JSON/health200 PASS.\n\nSynthetic đầu chưa lọc8bbox (3biển+5FP), sau lọc3bbox .712/.853/.821; pipeline thật3crop/OCR success. So10ảnh thật+1AI/33cấu hình/157forward, baseline640 parity1e-3 và sourcehashbất biến. Chia ảnh thêm biển nhỏ ở Dieu0096/DSC9543 nhưng vẫnmissxe tải/xe buýt vàFPđèn/mặtđường/biểnhiệu; khôngGT đầy đủ/khôngaccuracy tổng thể.\n\nChrome run {live['run_id']} xử lý2bảncùngbyteảnhAI (1ảnhduynhất),26detforward/6OCRcrop, mỗi bản3bbox/OCRsuccess; đãxemoverlay/table vàlưu ui-browser.png. Báo cáo project docs/trien-khai-chia-anh-detection-2026-10-13.md vàapp docs/chia-anh-detection-2026-10-13.md. Artifacts {ART}; hồ sơ thô {OUT}. Nhật ký từng inference ởapp tựghi theoUUID.\n'''
for journal in (APP/'docs/nhat-ky-chay-app.md', ROOT/'docs/nhat-ky-thuc-nghiem-colab.md'):
    if 'APP-TILED-IMPLEMENTATION-20261013-001' not in journal.read_text(encoding='utf-8'):
        with journal.open('a', encoding='utf-8') as stream: stream.write(entry)
print(json.dumps({'tests': test_count,'model_hashes_unchanged':model_unchanged,
                  'live_browser_run':live['run_id'],'health':health.status,'report':str(ROOT/'docs/trien-khai-chia-anh-detection-2026-10-13.md')},ensure_ascii=False))
