# Bản gộp VNLP + archive9 — 07/10/2026

Đã tạo **phiên bản detection mới**, thêm phần train archive9 vượt qua chính sách tiếp nhận vào VNLP. Nguồn, các bản dẫn xuất trước và OCR giữ nguyên. Chưa huấn luyện hoặc đánh giá model.

[Cấu hình dataset chính](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/data.yaml) · [Manifest toàn bộ membership](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/master_split.csv).

| Tập | VNLP giữ nguyên | Archive9 bổ sung | Tổng |
|---|---:|---:|---:|
| Train | 29.784 | **158** | **29.942** |
| Validation chính | 3.723 | 0 | **3.723** |
| Test | 3.722 | 0 | **3.722** |

Train và validation được chép nguyên byte ảnh/nhãn sang bản mới. **Test được YAML tham chiếu trực tiếp tới holdout VNLP cũ**; bản này không chứa bản sao test. Không mở hoặc đọc nội dung ảnh/nhãn test trong sàng lọc, gộp và kiểm đầu vào. Membership, group, đường dẫn và SHA-256 của cả 37.229 hàng VNLP khớp manifest trước. Hash metadata VNLP/OCR và gói archive9 vẫn khớp hồ sơ đã khóa.

`master_split.csv` ghi `storage_root`: train/validation dùng thư mục mới, test dùng root VNLP trước. Khi di chuyển máy phải bảo toàn root holdout hoặc cập nhật một bản cấu hình đường dẫn bên ngoài; không sửa dataset đã chốt.

## Vì sao chưa thêm cả 3.966 ảnh train archive9?

Có **3.808 ảnh được giữ ngoài phần bổ sung**:

- **3.807 ảnh** thuộc tám nhóm nguồn có ít nhất một node pHash gần validation/test VNLP, ở khoảng cách Hamming ≤12. Node bị loại/cách ly của archive9 vẫn tham gia sàng lọc để không bỏ cầu nối. Giữ ngoài cả nhóm theo chính sách thận trọng, không kết luận 3.807 ảnh này là ảnh trùng hoặc nhãn sai.
- **Một ảnh** còn trong queue xác minh amendment của archive9 (`valid/images/clip10_new_18.jpg`, đã được chia vào train archive9). Các amendment/đại diện trùng có nhãn khác nhau còn lại nằm ở những nhóm đã bị giữ ngoài hoặc ở validation archive9.

| Họ nguồn giữ ngoài | Số ảnh train |
|---|---:|
| carlong | 989 |
| clip10 | 1 |
| clip13 | 41 |
| clip17 | 51 |
| clip19 | 36 |
| clip8 | 18 |
| dieu | 495 |
| greenpack | 1747 |
| hung | 430 |

Ngưỡng 12 kế thừa từ audit VNLP để **tìm ứng viên review**. Audit trước còn kết hợp cùng chuỗi biển số; archive9 không có transcript xác minh để dùng điều kiện đó. Vì vậy ở đây chỉ dùng pHash để tạm giữ ngoài nhóm, không tự xác nhận một quan hệ cùng xe/cùng cảnh. Chính sách này có thể giữ ngoài nhiều ảnh khác nhau và làm số bổ sung nhỏ. Muốn nhận thêm cần xác minh ứng viên hoặc đăng ký chính sách mới; không âm thầm giảm ngưỡng rồi gọi là sạch rò rỉ.

Đã sàng lọc **5.017 node nguồn archive9**, bao gồm ảnh đã loại/cách ly, đối chiếu **37.229 pHash VNLP** từ metadata audit ràng buộc SHA-256. Kiểm lại thuật toán pHash trên 24 ảnh train VNLP. Có **1.087 cặp ứng viên ≤12** giữa hai bộ; không coi toàn bộ là trùng. Không có ảnh archive9 train trùng byte với bất kỳ membership VNLP nào theo manifest.

158 ảnh bổ sung thuộc 13 nhóm nguồn, giữ frame khác nhau trong nhóm theo lựa chọn của bạn. Nhãn và ảnh được lấy nguyên byte từ bản archive9 đã xử lý; không thêm amendment mới, không xác nhận nhãn là human-verified.

[Từng quyết định tiếp nhận/giữ ngoài](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/archive9-import-decisions.csv), [ứng viên pHash](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/evidence/cross-source-phash-candidates.csv), [queue nhãn archive9](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/archive9-semantic-review-queue.csv), [queue đại diện trùng](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/archive9-duplicate-review.csv).

## Validation và test

Validation VNLP giữ nguyên để so sánh VNLP-only với VNLP+archive9 trên cùng tập. 992 ảnh validation archive9 **không được chuyển sang train hoặc nhập vào validation chính**; cấu hình [archive9-validation.yaml](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/archive9-validation.yaml) trỏ tới tập này để kiểm riêng khi phù hợp.

Lưu ý trước khi gọi 992 ảnh này là đánh giá độc lập đối với model VNLP: kết quả sàng lọc còn có ứng viên chéo nguồn với VNLP. Cần xác minh các quan hệ đó, đặc biệt với train VNLP. Cấu hình chỉ giúp truy xuất; chưa chứng nhận tập archive9 validation độc lập hoàn toàn. Tám ảnh test gốc archive9 và 51 frame clip4 vẫn giữ riêng, không dùng trong bản gộp.

Các file `reference-vnlp-*` là hồ sơ đánh giá cũ để đối chiếu. Bản gộp thay đổi cohort train; các phê duyệt chạy benchmark, ngân sách hay số lượng train slice cũ không tự áp dụng cho bản mới. Test VNLP dành cho đánh giá cuối sau khi chốt lựa chọn trên validation, không dùng để chọn dữ liệu/model trong lần này.

## Kiểm tra đã thực hiện

- Replay độc lập tiêu chí tiếp nhận, full group archive9 gồm node đã loại, source hash và membership VNLP. Không có byte/group chéo partition theo manifest; không có ảnh bổ sung thuộc nhóm ứng viên pHash validation/test ≤12.
- **33.665/33.665 cặp train/validation** đạt hash ảnh/nhãn, đối chiếu nguồn dẫn xuất, decode, lớp 0 và bbox trong ảnh; tổng **33,800 bbox** trong phạm vi này. Test chỉ đối chiếu 3.722 hàng metadata.
- **33.665/33.665 đầu vào** đạt cùng adapter RGB → letterbox 640×640 → CHW float32/255 một lần. Brightness `hsv_h=0`, `hsv_s=0`, `hsv_v=0,2` trên **29.942 train**; validation không augmentation. Sai số affine inverse tối đa **2.27e-13 pixel**.
- Môi trường thực chạy: Python 3.11.9, NumPy 2.2.6, cv2 4.12.0, Ultralytics 8.3.241. Dùng lại adapter bộ trước, không resize/augment offline trên đĩa.
- Ba fixtures của merge policy đạt: cầu nối ở node bị loại, chặn nhãn pending/byte match/validation, và ranh giới screen với frame khác nhau. Loader test được mock để xác nhận chặn trước đọc pixel.
- Checksums chỉ bao phủ tệp vật lý của bản gộp; tính toàn vẹn test ngoài dựa vào hồ sơ VNLP đã khóa và nguyên tắc không ghi/đọc payload test trong tác vụ. Không gọi kết quả này là đã hash lại test.

Giới hạn: pHash không phát hiện được mọi ảnh cùng xe/video sau crop/góc nhìn khác, và sàng lọc không thay thế review bbox toàn bộ. Trạng thái **prepared candidate, semantic QA pending** được kế thừa từ VNLP/archive9. Chưa có mAP/CER, checkpoint hay bằng chứng bổ sung 158 ảnh sẽ tăng chất lượng model.

[Kiểm độc lập](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/validation.json) · [Census input](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/evidence/merged-input-census.csv) · [Hợp đồng phiên bản](D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/execution-contract.json).

## Dùng đầu vào

Đường dẫn YAML chính: `D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/data.yaml`.

Adapter đã kiểm trả tensor và target; chưa là trainer tích hợp. Khi train cần tránh resize/normalize/augmentation lần hai. YAML chỉ xác định membership/đường dẫn, không tự thiết lập toàn bộ profile adapter.

```python
from pathlib import Path
from scripts.plate_input_pipeline import manifest_rows, load_sample
root = Path(r"D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001")
row = manifest_rows(root, 'detection', 'train')[0]
sample = load_sample(root, row, task='detection', augmentation='detector_s8',
                     seed=20261007, epoch=0, draw=0)
```

Bản adapter riêng ở `runtime/scripts`; thêm `runtime` vào PYTHONPATH nếu không chạy từ project. `runtime/requirements-input.txt` ghi phiên bản phụ thuộc. OCR không thay đổi vì archive9 chưa có transcript.
