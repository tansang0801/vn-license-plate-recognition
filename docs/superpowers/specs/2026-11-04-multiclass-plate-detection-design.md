# Thử nghiệm detector biển số 6 lớp

Ngày lập: 04/11/2026, Asia/Saigon. Trạng thái: thiết kế đề xuất để thực hiện theo yêu cầu lập kế hoạch; chưa chuyển dữ liệu, chưa train và chưa triển khai model mới.

## Mục tiêu và giả thuyết

Kiểm tra việc học đồng thời biển số, xe và biển báo có giảm nhận nhầm biển số trong cảnh đường phố Việt Nam mà vẫn giữ khả năng phát hiện biển thật hay không. Đây là giả thuyết thực nghiệm, không phải cam kết thêm lớp sẽ tự làm model tốt hơn.

Khóa thứ tự lớp: `0 plate`, `1 car`, `2 motorcycle`, `3 truck`, `4 bus`, `5 traffic_sign`. Biển số bên trong khung xe là hai bbox hợp lệ. Không thêm lớp `background` hoặc `noise`.

`plate` là mặt biển đăng ký vật lý, không phải chữ sơn trên xe, logo, tên xe, bảng đại lý hoặc bảng quảng cáo. `traffic_sign` là biển báo giao thông, không phải bảng cửa hàng/quảng cáo; đèn giao thông không thuộc sáu lớp này. Loại ảnh không xác định đầy đủ các đối tượng mục tiêu; không đoán nhãn biển xa/mờ.

## Dữ liệu đã kiểm trên máy

- BDD ảnh: `C:/Users/PC/Downloads/bdd100k/bdd100k/images/100k/{train,val,test}`. Chỉ kiểm sự tồn tại thư mục; không mở ảnh test.
- Nhãn BDD train: `C:/Users/PC/Downloads/bdd100k/bdd100k/labels/bdd100k_labels_images_train.json`, 1.451.202.234 byte.
- Nhãn BDD val: cùng thư mục, `bdd100k_labels_images_val.json`, 208.257.864 byte.
- Đã đọc mẫu đầu file, chưa quét toàn bộ nhãn. Có cả annotation `lane`/`drivable area`; phải tách bbox detection khỏi polygon. File dùng tên cũ như `motor`, `traffic sign`, cần ánh xạ rõ, không dùng số lớp theo phỏng đoán.
- Bộ nền cũ `D:/TLCN/derived/vnlp-bdd-background/20261023-v001/dataset-contract.json`: 435 nền train, 109 nền development giữ riêng; nhãn AI, chưa human-confirmed. Khi thêm lớp xe, một crop không có biển nhưng có xe không còn là mẫu nền rỗng hợp lệ.
- Lượt AI toàn cảnh đã lưu trong `D:/TLCN/hard-cases/fullframe-20261025-v001/ai-review-20261025-v001`: 13 positive, 5 negative, 23 excluded, 26 uncertain; 27 bbox plate. Gói xuất train có 17 ảnh/crop; chỉ có nhãn plate, chưa đủ nhãn sáu lớp. Không đưa 26 uncertain vào train.
- Dataset biển số cũ có 30.150 ảnh train dương ở phiên bản background fine-tune. Không trộn nguyên bộ này vào sáu lớp khi các lớp xe/biển báo còn thiếu nhãn.
- Checkpoint app hiện tại `D:/app/models/detection/best.pt`: SHA256 `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f`.
- App `D:/app/workers/detection_worker.py` chỉ nhận tensor một lớp, tự đặt `model.names={0:'plate'}`; `D:/app/core/checkpoint_loader.py` cũng chặn model có `nc!=1`. Cần một thay đổi có kiểm thử để hỗ trợ sáu lớp, không chỉ chép file best mới.

## Phương án được đề xuất

Chạy một detector sáu lớp và so với detector một lớp trên cùng bộ ảnh. Phương án hai tầng xe → biển số để dành cho một thử nghiệm khác vì thay đổi cả kiến trúc suy luận và có thể bỏ sót biển khi xe không được phát hiện. Mở ngay thành toàn bộ lớp BDD chưa có cơ sở cho chi phí gán nhãn phát sinh.

Tạo tập mới, bảo toàn nguồn cũ. Mốc đầu: 300 ảnh được gán đầy đủ để kiểm quy trình và pilot. Mục tiêu kế tiếp: khoảng 1.200 ảnh toàn cảnh, dự kiến 800 BDD + 400 Việt Nam, điều chỉnh theo số ảnh thực sự dùng được và phân bố lớp. Đây là mục tiêu thu thập, không phải số lượng đã có nhãn hoặc bảo đảm đủ chất lượng.

Chia theo video/cảnh/ảnh cha trước khi augment; tỷ lệ mục tiêu 70/15/15 cho train/validation/test mới, ràng buộc lịch sử ưu tiên hơn tỷ lệ. BDD official val không vào train. Nguồn của 109 crop giữ riêng không được vào train. Ảnh từng dùng để debug chỉ làm train/development; không tự đổi thành test độc lập. Nếu chưa có test Việt Nam chưa từng dùng để chỉnh model, báo thiếu bằng chứng và chưa triển khai.

Mọi ảnh đều phải hoàn thiện cả sáu lớp mục tiêu. BDD cung cấp gợi ý xe/biển báo nhưng thiếu `plate`; bộ plate cũ làm chiều ngược lại. Dự đoán model chỉ là gợi ý, không tự thành ground truth. Lưu nguồn nhãn trên từng object, người/AI duyệt, revision và `human_confirmed=false` khi AI duyệt.

## Thiết kế so sánh

| Arm | Ý nghĩa |
|---|---|
| M0 | Checkpoint một lớp hiện tại, chỉ đánh giá, không train |
| M1 | Fine-tune một lớp plate trên đúng ảnh và lịch augmentation của M6 |
| M6 | Fine-tune sáu lớp, giữ plate=0 |

M1 và M6 có cùng ảnh, split, thứ tự lấy mẫu, seed, số epoch, cấu hình và trọng số xuất phát. M1 chỉ lọc bỏ nhãn các lớp phụ sau khi đã quyết định augmentation trên nhãn sáu lớp chung. Nhờ vậy điều kiện giữ/cắt khung xe không khiến hai arm nhìn ảnh khác nhau.

Khi mở head từ một sang sáu lớp, chuyển các trọng số tương thích và giữ nguyên nhánh/row plate theo ánh xạ đã kiểm ở Ultralytics 8.3.241; khởi tạo lớp phụ có seed. Xuất báo cáo tensor đã chuyển. Nếu không chứng minh được tương thích, dừng bước khởi tạo, không âm thầm khởi tạo lại toàn bộ head rồi coi hai run có cùng điểm xuất phát.

Pilot: 10 epoch/arm, seed 20261104. Khi dữ liệu và pilot đạt yêu cầu, chạy 30 epoch/arm với hai seed 20261104, 20261105. Batch 8, input 640, FP32/AMP tắt, SGD lr0=0.001, lrf=0.01, weight_decay=0.0005, warmup 2 epoch; không đổi model size hoặc bật tile trong cùng phép so sánh. Đây là cấu hình khởi điểm đã định trước, không phải cam kết cấu hình tối ưu.

Augmentation hình học giữ profile B: xác suất 0,5, scale 0,7–1,3, xoay ±5°, dịch ±5%, min_visibility 0,9, min_side 2 px, tối đa 8 lần thử rồi fallback. Mọi bbox/class_id đi cùng nhau; không dùng augmentation làm mất nhãn. Lịch photometric dùng chung và đóng băng từ helper hiện có; ghi toàn bộ giá trị/hash vào cấu hình run. Không thêm mosaic/mixup/lật hay augment validation/test trong phép thử này.

## Đánh giá và tiêu chí lựa chọn đề xuất

Điểm chính là riêng lớp plate tại đúng profile app: input640, confidence0,25, NMS0,7, max_det300, ghép prediction–GT một-một IoU0,5. Với model sáu lớp, lấy đúng score plate trước NMS để xe/biển báo không làm triệt khung plate. Báo riêng kết quả NMS nhiều lớp chuẩn cho các lớp phụ; không đánh đồng chúng với đường suy luận plate của app.

Báo TP/FP/FN, precision, recall, FP/ảnh, ảnh có FP, mAP50-95 plate, độ khít bbox và độ trễ; tách Việt Nam/BDD, ngày/đêm, biển nhỏ và loại lỗi chữ xe/bảng quảng cáo/cửa sổ. Validation plate cũ chỉ đo plate, không dùng làm benchmark đầy đủ sáu lớp.

Ngưỡng đề xuất để cân nhắc M6: giảm ít nhất 30% FP/ảnh so với M1 trên nhóm Việt Nam giữ riêng, recall plate giảm không quá 1 điểm phần trăm; kiểm cả biển nhỏ và ban đêm. Chạy bootstrap ghép cặp theo nhóm cảnh, khoảng tin cậy 95%; thiếu bằng chứng thì thu thập thêm, không kết luận thắng. Độ trễ p95 không tăng quá 20% trên cùng máy/profile. Không thay model app chỉ vì mAP tổng sáu lớp tăng.

Các con số trên là tiêu chí thực nghiệm đề xuất, không là kết quả đo hiện tại. Cần ít nhất 100 ảnh không có plate và 300 plate có nhãn trong các nhóm đánh giá mới cộng lại; thiếu dữ liệu lớp phụ ở train hoặc test Việt Nam độc lập phải được báo rõ trước chạy lớn.

## Ranh giới thực hiện

Lượt này chỉ tạo thiết kế và kế hoạch. Khi thực hiện: chuẩn bị/QA CPU và notebook trước; train GPU trên Colab bằng cell người dùng chủ động bật. Giữ model, cấu hình app, dữ liệu nguồn và các automation đã dừng nguyên trạng. Không cài package, tải thêm dataset/model hoặc train local theo kế hoạch này.

## Tài liệu tham chiếu

- [Ultralytics YOLO label format](https://docs.ultralytics.com/datasets/detect/): một dòng mỗi object, class ID + bbox chuẩn hóa.
- [Ultralytics annotation consistency](https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results/): đủ nhãn các lớp mục tiêu, giữ riêng tập đánh giá.
- [BDD100K native format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst): danh mục object detection; không có lớp plate chuẩn.
- Các đường dẫn, số liệu và giới hạn app ở trên được đối chiếu file local ngày 04/11/2026; không suy từ tài liệu phiên bản mới rằng pinned 8.3.241 tự hỗ trợ chuyển head theo tên lớp.
