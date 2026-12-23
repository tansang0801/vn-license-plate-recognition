# Notebook thực nghiệm biển số

Detector giấy phép Apache-2.0 thay YOLO11 (đề xuất, chưa chạy): [train_deim_dfine_n_plate.ipynb](D:/ChatGPT/TLCN-KLTN/notebooks/train_deim_dfine_n_plate.ipynb) — DEIM-D-FINE-N trên đúng dữ liệu D6, so với D6; [hướng dẫn](D:/ChatGPT/TLCN-KLTN/notebooks/README-deim-dfine-n.md).

Nhánh OCR ký tự mới: [YOLO11n + DBSCAN](D:/ChatGPT/TLCN-KLTN/notebooks/colab_ocr_yolo11n_dbscan.ipynb),
kèm [hướng dẫn chạy và yêu cầu annotation bbox](D:/ChatGPT/TLCN-KLTN/notebooks/README-ocr-yolo-dbscan.md).
Notebook đã có cell thực thi; chưa train A100 và cần package bbox ký tự đã duyệt trước khi train.

Notebook fine-tune hiện hành: [train_yolo11n_hardcases_finetune.ipynb](D:/ChatGPT/TLCN-KLTN/notebooks/train_yolo11n_hardcases_finetune.ipynb).

Nạp đúng ZIP209 v002 do người dùng đính chính:29.942traincũ+209(74cũ+135mới/639bbox)=30.151train, giữ3.723validation. Giữ cờ nguồn nhãn nháp/overlap, không gọi tất cả đã duyệt. Khởi tạo từ best.pt augmentationB hiện có. [Hướng dẫn upload vào Drive mới, chạy và resume](D:/ChatGPT/TLCN-KLTN/notebooks/README-hardcases-finetune.md).

Bản để upload Colab: [D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb). Helper nhúng sẵn, không cần upload riêng. Train/pilot/probe/evaluation mặc định tắt. Không đọc ảnh/nhãn test.

Các notebook trước được giữ nguyên làm hồ sơ: [augmentation B](D:/ChatGPT/TLCN-KLTN/notebooks/README-augmentation-b.md), [VNLP+archive9](D:/ChatGPT/TLCN-KLTN/notebooks/README-colab-vnlp-archive9.md). Các cấu hình/số lượng của chúng mô tả phiên bản cũ, không thay thế manifest/hashes của phiên fine-tune mới.
