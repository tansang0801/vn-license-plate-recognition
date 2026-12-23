# Bàn giao app local — 07/10/2026

Theo yêu cầu người dùng, đã triển khai app tại **D:\app**, có Detection YOLO11s, OCR ảnh crop PARSeq-Ti và pipeline detection → crop ảnh gốc → OCR. Mở bằng start_app.cmd; dừng bằng stop_app.cmd. UI riêng đã cài và chạy ở http://127.0.0.1:8501.

Đã chạy 33 kiểm core/CPU fixtures và 3 kiểm giao diện, đều qua. Đã kiểm trực tiếp ba chế độ, thiếu checkpoint, refresh model và vòng mở/dừng/restart server. Hash 36 bản reference không đổi. Source tác giả PARSeq pin commit được đưa vào vendor, không tải weights/dataset.

**Chưa chạy model fine-tune thật trên máy**: chưa có D:\app\models\detection\best.pt và D:\app\models\ocr\best.pt. Detector đã train Colab theo nhật ký trước; cần tải best.pt về. OCR chưa có train hoàn thành được ghi nhận. Worker venv Detection/OCR chưa cài; có script setup CPU/CUDA, strict load và kiểm NMS nhưng cần thực chạy khi bổ sung checkpoint.

Ghi lại để báo cáo:

- D:\app\README.md: mở app, bổ sung weights và setup.
- D:\app\docs\VERIFICATION.md: kiểm đã chạy, lỗi đã sửa và giới hạn.
- D:\app\outputs\verification-20261007\report.json: bằng chứng máy đọc được.
- D:\app\docs\nhat-ky-chay-app.md: nhật ký setup/kiểm và các lần xử lý tương lai.
- D:\app\outputs\: JSON/CSV/ảnh gốc/crop/overlay, hash và môi trường cho từng lượt chạy riêng.

Fixture dùng để kiểm wiring không phải dự đoán thật. Không sửa dữ liệu/split/nhãn; không train lại hoặc mở đánh giá test; không thay đổi kết quả thực nghiệm Colab.

Người dùng yêu cầu tắt máy sau khi hoàn tất. Chỉ hẹn tắt sau khi lưu và đọc lại toàn bộ bàn giao; trạng thái thực của lệnh hẹn lưu ở D:\app\outputs\verification-20261007\shutdown.json.
