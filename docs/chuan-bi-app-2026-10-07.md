# Chuẩn bị prompt và file tham khảo cho app

Ngày ghi nhận: 07/10/2026, Asia/Saigon.

Người dùng yêu cầu skill prompt-optimizer viết prompt tạo app chạy cả Detection và OCR, đồng thời bỏ file cần thiết vào `D:\app` ngay trong lượt viết prompt. Đã chuẩn bị prompt triển khai và bản copy các nguồn tham khảo local. Chưa tạo app code hoặc chạy inference.

Thư mục đích có `PROMPT_COPY_PASTE.txt`, `PROMPT_NOTES.md`, `README.md`, `MODEL_STATUS.json`, hướng dẫn bổ sung checkpoints và `kit-manifest.json` kiểm SHA256 các bản copy. `reference/` chứa hai notebook, helper 2026.10.06.2, protocol/snapshot/charset, hồ sơ nghiên cứu và nhật ký, bằng chứng Detection đã ghi nhận, license, tests tham khảo và một số file tác giả PARSeq.

Checkpoint COCO khởi tạo đã tồn tại trong `artifacts/vnlp-s8-research-20260929/yolo11s.pt` được copy riêng thành `reference/pretrained/yolo11s_coco_initial.pt`; hash `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`. Không gọi đó là model biển số đã fine-tune. Không tải checkpoint mới, không nạp torch/model, không cài package, không copy dataset hoặc test split.

Chưa tìm thấy fine-tuned best.pt/last.pt hoặc OCR checkpoint trong project theo danh sách rg, `D:\app`, `D:\TLCN\detection` và các file model ở cấp đầu `C:\Users\PC\Downloads`. Không tìm toàn bộ mọi ổ đĩa; không kết luận máy chắc chắn không có checkpoint ở nơi khác. `best.pt` Detection trên Drive mới được xác nhận tồn tại bằng ảnh UI; cần người dùng tải về `D:\app\models\detection\best.pt`. OCR chưa có train/checkpoint được ghi nhận, chờ file thật tại `models/ocr/best.pt`.

Prompt yêu cầu app local tiếng Việt với ba chế độ, hai worker/venv giữ các stack Torch riêng, loader schema plate-training-state/1 dùng eval_state strict, đúng letterbox/crop/fit-pad và Đ/token mapping. Thiếu một model không ngăn model còn lại hoạt động. Không giả lập prediction hoặc tuyên bố metric thành phần là accuracy pipeline.

Đã kiểm lại SHA256 cả nguồn và đích của 36 file copy, tổng 20.454.916 bytes (19,51 MiB). Hai notebook qua nbformat và AST toàn bộ code cell; 13 file Python tham khảo qua AST. Alphabet khớp charset nguồn, đủ 34 ký tự; hai đường dẫn best.pt đích còn trống. Kết quả lưu trong `D:\app\VERIFICATION.json` và manifest. Không chạy lại fixture/model tests, không thực thi các code cell.

Lượt này chỉ kiểm tồn tại file, copy byte/hash, format/cú pháp và tính nhất quán của gói prompt. Không có lượt GPU/train/inference mới để ghi vào nhật ký thực nghiệm. Đây không phải bằng chứng app hoặc hai model đã chạy được.
