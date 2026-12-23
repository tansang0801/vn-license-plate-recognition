"""Seal processed archive9 candidate and produce a short Vietnamese handoff."""
from pathlib import Path
import csv,hashlib,json,shutil

ROOT=Path(r'D:\TLCN\derived\archive9-yolo\20261007-v001')
ART=Path('artifacts/archive9-processing-20261007-v001')
DOC=Path('docs/xu-ly-du-lieu-archive9-2026-10-07.md')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    assert not (ROOT/'checksums.json').exists(),'ALREADY_SEALED'
    s=json.loads((ROOT/'processing-summary.json').read_text(encoding='utf-8'))
    v=json.loads((ROOT/'validation.json').read_text(encoding='utf-8'))
    assert v['status']=='PASS_STRUCTURAL_AND_INPUT_CENSUS'
    evidence=ROOT/'evidence';evidence.mkdir()
    for name in ('environment.json','input-validation.csv','source-first-pass.json','preview-manifest.json','detection-input-preview.png','Hung_0283-amendment.png','Hung_0384-amendment.png'):
        shutil.copyfile(ART/name,evidence/name)
    shutil.copyfile(Path('docs/chat-luong-du-lieu-nguon-archive9-2026-10-07/ket-qua-review.json'),evidence/'inherited-source-qa-120.json')
    tests=dict(command='py -3.11 -m unittest discover -s tests -p test_plate_input_pipeline.py -v',result='PASS',methods=5,
        checks=['asymmetric boundary boxes and inverse at 512/640/768 with pinned LetterBox',
                'brightness equality with pinned RandomHSV',
                'evaluation identity, deterministic local RNG, input nonmutation',
                'lossless fixture RGB and float32 /255; Unicode fixture only, no archive9 OCR labels',
                'test blocked before pixel read and generated evaluation guard'])
    dump(ART/'fixture-validation.json',tests);dump(evidence/'fixture-validation.json',tests)
    runtime=ROOT/'runtime'/'scripts';runtime.mkdir(parents=True)
    (runtime/'__init__.py').write_text('',encoding='utf-8')
    for name in ('plate_input_pipeline.py','vnlp_snapshot.py'):
        shutil.copyfile(Path('scripts')/name,runtime/name)
        assert sha(runtime/name)==sha(Path('scripts')/name)
    req='numpy==2.2.6\nopencv-python-headless==4.12.0.88\nPillow==11.0.0\nultralytics==8.3.241\n'
    (ROOT/'runtime'/'requirements-input.txt').write_text(req,encoding='utf-8')
    # This is an input adapter profile, not an Ultralytics trainer YAML.
    dump(ROOT/'input-config.json',dict(task='detection',shape=[640,640],method='letterbox',RGB=True,
        normalize='CHW float32 /255 exactly once',scaleup=True,auto=False,stride=32,padding=114,
        augmentation='detector_s8',hsv_h=0,hsv_s=0,hsv_v=.2,seed=20261007,
        validation_augmentation='identity',test_loader_access=False,offline_transformed_images=False))
    decisions=json.loads((ROOT/'duplicate-decisions.json').read_text(encoding='utf-8'))
    kept=[d for d in decisions if d['representative_image_id']]
    with (ROOT/'duplicate-representative-review.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['image_id','image_sha256','members','max_coordinate_spread_px','reason','human_verified','reviewer','decision']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for d in kept:w.writerow(dict(image_id=d['representative_image_id'],image_sha256=d['image_sha256'],members=json.dumps(d['members']),max_coordinate_spread_px=d['spread_px_sorted'],reason='kept_own_source_label_without_averaging; compare variants if semantic review is required',human_verified=False,reviewer='',decision=''))
    report=f'''# Kết quả xử lý archive9 — 07/10/2026

Đã chuẩn bị bản detection riêng theo quy trình của bộ VNLP trước: kiểm nguồn, xử lý nhãn theo bằng chứng, giảm ảnh trùng, chia tập theo nhóm, xuất YOLO, chạy preprocessing/augmentation và kiểm độc lập. Nguồn và hai bản VNLP/OCR đang dùng giữ nguyên. Chưa huấn luyện mô hình.

Nguồn: `C:\\Users\\PC\\Downloads\\archive (9)\\vn_license_plate`.

Bản xuất: [archive9-yolo/20261007-v001]({ROOT.as_posix()}/README.md).

| Phạm vi | Số ảnh |
|---|---:|
| Train + valid của nguồn | 5.068 |
| Giữ riêng 51 frame có tên thuộc họ clip4 của test | 51 |
| Được kiểm nội dung và xử lý | 5.017 |
| Loại bản dư trùng byte | 40 |
| Cách ly chờ xác minh nhãn | 19 |
| Xuất hợp lệ | **4.958** |
| Train mới | **3.966** |
| Validation mới | **992** |
| Test nguồn giữ riêng, không xuất hoặc mở nội dung | 8 |

Đầu ra có **5.860 bbox**. Kiểm đủ 5.017 cặp ảnh–nhãn ở nguồn; hash nguồn qua hai lượt không đổi. Cả 4.958 ảnh xuất giữ nguyên byte, độ phân giải và định dạng nguồn. Tên đầu ra thêm ID để tránh ảnh cùng tên ghi đè nhau.

## Nhãn và ảnh trùng được xử lý thế nào?

- Cắt về biên ảnh ba bbox vượt 1–8 pixel đã phát hiện ở QA. Ba bbox khác chỉ vượt khoảng 0,00096 pixel do số thập phân cũng được đưa về biên; một ảnh trong số đó sau đó bị cách ly vì nhãn giữa các bản trùng bất đồng.
- Bổ sung hai bbox biển số xe máy nhìn rõ ở `Hung_0283.png` và `Hung_0384.png`. Đây là sửa bằng quan sát AI, **chưa có xác nhận của người**. Tổng hồ sơ ghi tám ảnh có amendment; bảy ảnh nằm trong bản xuất.
- Cách ly năm ảnh có dấu hiệu thiếu biển bị cắt ở mép hoặc biển rất xa, và 14 ảnh thuộc bảy nhóm trùng byte có số bbox hoặc tọa độ bất đồng đáng kể. Không gắn nhãn đoán cho các ca này.
- Nguồn có 47 nhóm ảnh trùng byte, 95 tệp. Sau cách ly tám nhóm trùng có vấn đề/chưa rõ, còn 39 nhóm giữ một ảnh đại diện theo thứ tự đường dẫn; loại 40 bản dư. Nhãn đại diện giữ nhãn riêng của ảnh nguồn, không lấy trung bình các bbox. Ngưỡng chênh 5 pixel chỉ là tiêu chí đưa vào review, không khẳng định nhãn đúng/sai. Các bản đại diện còn được liệt kê để đối chiếu nhãn.
- Theo lựa chọn của bạn, **giữ các frame khác nhau trong cùng nhóm**. Không loại ảnh chỉ vì mờ/tối, biển hai hàng hoặc không đọc chắc ký tự, nếu vẫn định vị được biển cho detection.

[Hồ sơ sửa bbox]({ROOT.as_posix()}/label-amendments.json), [26 ảnh cần review ưu tiên]({ROOT.as_posix()}/semantic-review-queue.csv), [39 đại diện trùng có nhãn khác nhau cần đối chiếu]({ROOT.as_posix()}/duplicate-representative-review.csv), [toàn bộ quyết định ảnh trùng]({ROOT.as_posix()}/duplicate-decisions.json).

![Bbox bổ sung cho Hung_0283]({(evidence/'Hung_0283-amendment.png').as_posix()})

![Bbox bổ sung cho Hung_0384]({(evidence/'Hung_0384-amendment.png').as_posix()})

## Chia tập theo nhóm

Gom toàn bộ ảnh theo họ tên nguồn; các frame `clipN_*` và `clipN_new_*` vào cùng nhóm. Các ảnh trùng byte/pixel nối các họ khác nhau cũng phải chung nhóm. Replay giữ cả node đã loại/cách ly để không bỏ cầu nối. 25 họ tên hình thành 24 nhóm có ảnh xuất; train có 21 nhóm, validation có ba nhóm. Membership cố định trong manifest, seed {20261007}.

Validation gồm 869 ảnh họ Tgmt, 114 ảnh nhóm clip16/clip3.2 và chín ảnh clip36. Đây là cách chia thận trọng theo nguồn, không phải chứng minh tất cả xe/cảnh khác nhau hoàn toàn. Phân bố validation hạn chế; cần báo cáo từng nhóm khi đánh giá, không suy thành hiệu năng biển số Việt Nam nói chung. Chưa kiểm gần trùng sau resize/nén lại giữa mọi họ.

Khác bộ trước, archive9 chưa có split đáng tin được khóa. Vì vậy dựng **train/validation khoảng 80/20**, giữ tám test gốc cùng 51 frame clip4 riêng bằng metadata. Không tạo test mới từ ảnh đã xem. Không đổi manifest hay nội dung test của VNLP/OCR đang dùng. `data.yaml` không khai báo test để tránh vô tình dùng bộ tám ảnh này.

## Đầu vào giống bộ trước

Adapter dùng đúng môi trường Python 3.11.9, NumPy 2.2.6, cv2 4.12.0, Pillow 11.0.0 và Ultralytics 8.3.241. Chỉ biến đổi lúc nạp: RGB, letterbox 640×640 bilinear, pad 114, ánh xạ tất cả bbox, CHW float32 và chia 255 một lần. Brightness (`hsv_h=0`, `hsv_s=0`, `hsv_v=0,2`) chỉ ở train, RNG theo seed/epoch/draw/image ID. Validation identity. Loader chặn test trước khi đọc pixel.

Không tạo ảnh resize/augmentation hàng loạt trên đĩa. Adapter trả tensor/target, chưa là trainer hoàn chỉnh. Khi tích hợp cần tránh resize/normalize/augmentation lần hai. YAML chỉ mô tả đường dẫn dataset; chạy trainer với cấu hình mặc định không tự bảo đảm profile đầu vào trên.

![Ví dụ đầu vào thực chạy]({(evidence/'detection-input-preview.png').as_posix()})

## Kiểm độc lập và phạm vi kết luận

- **4.958/4.958 cặp ảnh–nhãn** đạt kiểm hash, decode, ghép cặp, lớp 0, bbox trong ảnh và round trip YOLO. Sai số tối đa {v['label_inverse_max_px']:.3g} pixel.
- **4.958/4.958 đầu vào** đạt tensor RGB/255, hình dạng, ánh xạ bbox/inverse; sai số phép resize/pad tối đa {v['affine_inverse_max_px']:.3g} pixel. Brightness chạy trên 3.966 train; 992 validation không augmentation. Test qua loader bằng 0.
- Không có nhóm/họ nguồn, byte hay decoded-pixel nằm chéo tập theo tiêu chí đã kiểm. Hash metadata hiện hành của VNLP/OCR khớp hồ sơ trước.
- Năm test methods của pipeline cũ đạt: LetterBox/bbox biên, RandomHSV, RNG/identity, RGB/255/lossless fixture và chặn test trước đọc ảnh. Fixture Unicode/OCR chỉ là ảnh nhân tạo của test phần mềm; archive9 không được tạo transcript OCR.
- Kế thừa 120 quan sát QA nguồn, giữ nguyên tác giả AI và phạm vi mẫu. PASS cấu trúc không phải xác nhận toàn bộ bbox đúng. Bản này là **prepared candidate, semantic QA pending**; review các ca trong queue trước huấn luyện/đánh giá chính thức. Không có mAP/CER hoặc checkpoint mới.

Hướng dẫn bbox: đánh dấu phần biển thực nhìn thấy bằng hộp axis-aligned; không suy thêm vùng bị khuất, không suy ký tự. Ca thiếu biển rất nhỏ/cắt mép chưa rõ chính sách phải review trước khi nhận lại. Mọi sửa nhãn/nhận lại ảnh cần phiên bản/amendment mới và replay nhóm, không sửa trực tiếp bản đã chốt.

[Manifest]({ROOT.as_posix()}/master_split.csv), [cấu hình YOLO]({ROOT.as_posix()}/data.yaml), [kiểm độc lập]({ROOT.as_posix()}/validation.json), [census input]({(evidence/'input-validation.csv').as_posix()}), [nguồn/provenance]({ROOT.as_posix()}/source_records.csv).

## Dùng adapter

Chạy từ `D:\\ChatGPT\\TLCN-KLTN` trong môi trường đã kiểm:

```python
from pathlib import Path
from scripts.plate_input_pipeline import manifest_rows, load_sample
root = Path(r"D:\\TLCN\\derived\\archive9-yolo\\20261007-v001")
row = manifest_rows(root, 'detection', 'train')[0]
sample = load_sample(root, row, task='detection', augmentation='detector_s8',
                     seed=20261007, epoch=0, draw=0)
# sample['image']: CHW float32; sample['target']: tất cả bbox đã ánh xạ
```

Đã đóng gói bản adapter cùng helper tại `runtime/scripts`; nếu dùng riêng, đặt `runtime` trong PYTHONPATH và dùng môi trường theo `requirements-input.txt`. Khi chuyển dataset sang máy khác, cập nhật trường `path` trong YAML bằng bản cấu hình bên ngoài; giữ manifest và checksums của bản này.

Hai lỗi vận hành đã sửa trước bàn giao: inventory cũ chỉ lưu bbox hợp lệ nên ba nhãn vượt biên phải đối chiếu raw label QA; lệnh unittest gọi tên package `tests` không tìm được module nên dùng discovery đúng thư mục. Lượt dựng lỗi chưa tạo thư mục staging/bản xuất và không sửa nguồn.
'''
    DOC.write_text(report,encoding='utf-8');(ROOT/'README.md').write_text(report,encoding='utf-8')
    # Bind output to the actual code, inherited QA and candidate inventories.
    refs=[Path('scripts')/n for n in ('prepare_archive9.py','validate_archive9.py','finalize_archive9.py','plate_input_pipeline.py','vnlp_snapshot.py')]
    refs += [Path('tests/test_plate_input_pipeline.py'),Path('artifacts/dataset-candidate-archive9-20261007/train-valid-inventory.json'),Path('docs/chat-luong-du-lieu-nguon-archive9-2026-10-07/ket-qua-review.json')]
    dump(ROOT/'code-and-evidence-provenance.json',[dict(path=str(p.resolve()),sha256=sha(p)) for p in refs])
    files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file()}
    dump(ROOT/'checksums.json',files)
    # Second pass verifies the complete published package, including copied runtime/evidence.
    assert set(files)=={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name!='checksums.json'}
    for rel,d in files.items():assert sha(ROOT/rel)==d
    delivery=dict(status='PASS_DELIVERY',root=str(ROOT),report=str(DOC.resolve()),files_checked=len(files),checksums_sha256=sha(ROOT/'checksums.json'),master_sha256=sha(ROOT/'master_split.csv'),data_yaml_sha256=sha(ROOT/'data.yaml'),fixture_methods_passed=5,total_image_bytes=sum(p.stat().st_size for part in ('train','validation') for p in (ROOT/part/'images').iterdir()))
    dump(ART/'delivery-validation.json',delivery);print(json.dumps(delivery,indent=2))
if __name__=='__main__':main()
