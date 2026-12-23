# Bàn giao để làm tiếp sau khi nghỉ — 07/10/2026

Người dùng muốn nghỉ và tiếp tục vào ngày mai. Ghi chú này giữ trạng thái công việc; chưa xác minh người dùng đã ngắt runtime. Không tự chạy train hoặc đặt lịch tự động.

## Trạng thái đã hoàn thành

- Detection YOLO11s A640 đã train thật, dừng early stopping sau 27 epoch, best validation ở epoch 12. Không cần train tiếp chỉ để đủ 100 epoch.
- RUN_ID giữ `detection-baseline-20261006-v1`; không đổi tên run đã train khi sang ngày mới.
- Best validation theo log: mAP50 0.995, mAP50–95 0.8474461812742342, precision 0.997586484312148, recall 0.9991941982272361.
- Ảnh Drive người dùng gửi xác nhận nhìn thấy best.pt và last.pt, mỗi file hiển thị 156,3 MB; có metrics.csv, figures, progress/config/identity/environment/dataset_receipt và thư mục preflight/sessions. Đây là xác nhận tồn tại bằng giao diện, chưa phải load checkpoint thành công.
- Đã lưu notebook train có output, CSV trích 27 epoch, JSON tóm tắt, PNG/SVG đồ thị và ảnh Drive trong [thư mục thực nghiệm](../artifacts/colab-experiments/DET-TRAIN-20261007-001/).
- [Nhật ký thực nghiệm](nhat-ky-thuc-nghiem-colab.md) là nguồn tổng hợp lịch sử.

## Trước khi nghỉ

1. Save notebook Colab có output vào Drive; tải thêm bản .ipynb có output về máy nếu muốn giữ bản dự phòng. Không bật tùy chọn bỏ output khi lưu. Bản new3 đã được lưu trong dự án.
2. Giữ nguyên thư mục `MyDrive/plate_runs/detection-baseline-20261006-v1/`; ảnh Drive đã xác nhận best.pt/last.pt/metrics.csv có mặt. Nếu còn phiên đang chạy, chạy cell đọc checkpoint Drive để kiểm khả năng load trước khi ngắt; nếu lỗi, giữ output để xử lý.
3. Khi các file cần thiết đã ở Drive, có thể chọn Runtime → Disconnect and delete runtime để trả GPU. /content và package của VM sẽ mất; đây không phải nơi lưu bền vững. Không chỉ đóng tab rồi kỳ vọng VM giữ nguyên qua đêm. [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Làm tiếp trong phiên mới

Mục tiêu kế tiếp: xác nhận checkpoint best/last đọc được và export validation best; sau đó làm OCR. Không resume train Detection lúc này và chưa mở test.

Mở notebook Detection cùng helper 2026.10.06.2. Có thể dùng [bản đã lưu có output train](../artifacts/colab-experiments/DET-TRAIN-20261007-001/colab_detection_yolo11s_new3.ipynb). Output cũ là bằng chứng lịch sử, không thay trạng thái runtime mới.

Trước khi chạy, giữ RUN_ID cũ và đặt cờ sau ở cell cấu hình:

```python
RUN_SMOKE = False
RUN_PILOT = False
RUN_TRAIN = False
RUN_TEST = False
RESUME_CHECKPOINT = ""
EVALUATION_CHECKPOINT = "/content/drive/MyDrive/plate_runs/detection-baseline-20261006-v1/best.pt"
```

Notebook new3 có cell bổ sung ngân sách trước train đang đặt RUN_TRAIN=True. Sửa riêng dòng đó thành RUN_TRAIN=False hoặc không chạy cell đó. Chỉ sửa cờ ở cell đầu không vô hiệu hóa cell bổ sung phía sau. Không Run all với dòng RUN_TRAIN=True còn sót.

Nếu VM mới, setup lại đúng stack detection theo notebook: RUN_SETUP=True →cấu hình/helper/setup →restart session →RUN_SETUP=False →chạy lại cấu hình/helper/kiểm môi trường. Nếu cùng VM và kiểm môi trường vẫn PASS, không cần cài lại. Setup không tải dataset/model trên máy local.

Mount Drive, stage lại archive train/validation vào /content nếu local data đã mất, kiểm checksum/count và đầu vào. Chạy cell initialization để có model_factory và pretrained hash đúng contract (model tạm chỉ phục vụ xây kiến trúc trước khi nạp weights đã train). Với tất cả cờ smoke/pilot/train/test False, các bước đó bị bỏ qua.

Sau đó chạy:

1. Cell đọc checkpoint last trên Drive: yêu cầu load full state/identity thành công.
2. Cell Validation checkpoint đã chọn và xuất kết quả: dùng EVALUATION_CHECKPOINT trỏ best.pt, copy run về local khi cần rồi đánh giá. Giữ ảnh prediction, metrics validation, summary/results và biểu đồ trên Drive.
3. Gửi notebook có output hoặc file metrics/summary cho Codex để bổ sung nhật ký, xác nhận epoch của best và mẫu số validation.

Chỉ sau khi chốt kết quả Detection mới chuyển sang notebook OCR PARSeq-Ti: setup riêng, archive hợp lệ, kiểm dữ liệu/Đ/layout, smoke, pilot rồi train real-only. Stack OCR torch 2.2.1 cần Python 3.10–3.12; không chạy setup OCR trong phiên Detection Python 3.13 và không âm thầm đổi stack.

Test Detection vẫn bị khóa. Chưa có ảnh dự đoán sau train, checkpoint readback hoặc validation export sau train được gửi; đó là phần cần hoàn tất đầu tiên.
