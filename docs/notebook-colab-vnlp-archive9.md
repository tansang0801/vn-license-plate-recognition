# Bàn giao notebook detection Colab

[Notebook](D:/ChatGPT/TLCN-KLTN/notebooks/train_vnlp_archive9_colab.ipynb) · [Hướng dẫn](D:/ChatGPT/TLCN-KLTN/notebooks/README-colab-vnlp-archive9.md) · [ZIP upload Drive](D:/ChatGPT/TLCN-KLTN/artifacts/colab-detection-20261008/vnlp_archive9_20261007-v001_colab.zip).

Notebook tự chứa module trainer/validator hỗ trợ, có 26 cell: cấu hình, thư viện, Drive/staging, kiểm manifest và hash/bbox, overlay QA, forward, training/resume, validation, prediction và so sánh baseline. Training mặc định tắt; mặc định YOLO11n/640/50 epoch/batch 8/patience 10/seed 20261007, FP32 và SGD. Đây là cấu hình khởi đầu.

Dataset gộp: 29.942 train và 3.723 validation. Baseline tùy chọn: 29.784 VNLP train, dùng cùng validation. Không thêm các ảnh archive9 đã bị giữ ngoài, không chia lại group hoặc sửa nhãn. Test không được upload hay truy cập. Nhãn tiếp tục chờ QA, 26 ứng viên partial plate giữ nguyên và hiển thị để rà.

## Kết quả kiểm tra local

- Notebook đạt schema và syntax; mã runtime nhúng khớp module đã rà. Đã chạy nguyên cell forward trên CPU và xác nhận cell training bỏ qua đúng mặc định.
- 33.665 cặp train/validation được kiểm đường dẫn, label hash/định dạng/lớp/bbox, image hash/decode/kích thước; 33.800 bbox. Kiểm này đã thực thi đầy đủ. Các lần sửa harness/kiểm tích hợp sau đó dùng lại census vừa đạt; không quét lại toàn bộ khi không thay đổi dữ liệu hoặc thuật toán xử lý.
- Tensor Dataset bằng adapter đã chốt; trainer/validator không normalize lần hai. Inverse affine và phép đưa bbox về ảnh gốc của Ultralytics khớp. Worker lấy đúng seed/epoch ở hai epoch.
- Đã dựng trainer thật với pretrained tải mới từ nguồn chính thức, head một lớp, forward/loss hữu hạn. Đã chạy vòng validator trong training và standalone trên fixture hai ảnh train/validation thật; các metric fixture không được dùng làm benchmark.
- Đã thử native resume bằng checkpoint fixture có optimizer, epoch và đường dẫn phiên cũ; khôi phục được optimizer/epoch và remap đường dẫn. Fixture không phải model đã train.
- 12 kiểm tra boundary đạt: chặn payload test trước I/O, chặn đường dẫn sai, kiểm dtype/normalization, không sửa nhãn sai, chặn resume lệch config, giữ checkpoint có optimizer trước strip và chặn validator split test.
- Không optimizer step, không training dài, không đọc payload test. Hash metadata/runtime/checksums của dataset đã chốt không đổi.

## Gói dữ liệu

ZIP **3.533.809.351 byte**, SHA-256 `d755dfce3aaa03745a8ae633fb268d7195356379083f5d412471f1fbdd7259fa`.

67.343 entry gồm 67.330 ảnh/nhãn train–validation và 13 metadata/QA/tài liệu/index. Đã kiểm allowlist và metadata hash. Trong lúc đóng gói, từng payload được hash đúng bytes ghi vào ZIP, đối chiếu manifest. Có **0 payload test**. Master manifest giữ hàng metadata test làm provenance; không đóng gói hoặc mở tệp ảnh/nhãn mà các hàng đó trỏ tới.

## Phần chưa xác minh

Môi trường thực kiểm: Python 3.11.9, PyTorch 2.9.1 CPU, Ultralytics 8.3.241. Chưa chạy mount Drive, cài thư viện hoặc GPU trên Colab thực, chưa chạy đủ training hoặc đo mAP trên toàn bộ validation. Notebook ghi đúng các giới hạn này và không tạo kết quả giả.

Upload ZIP vào `MyDrive/TLCN/`, mở notebook trên Colab GPU, chạy các cell kiểm tra trước. Chủ động đổi `RUN_TRAINING=True` để train. Kết quả nằm trong `MyDrive/TLCN/runs/<RUN_ID>/`; resume dùng `weights/resume-last.pt` và cấu hình/fingerprint khớp.

[Bằng chứng kiểm tra và hash bàn giao](D:/ChatGPT/TLCN-KLTN/artifacts/colab-detection-20261008/delivery-validation.json).
