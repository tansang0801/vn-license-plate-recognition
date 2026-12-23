# Kiểm môi trường và tích hợp model YOLO11n — 11/10/2026

App `D:\app` đã chuyển sang detector mới và đã chạy pipeline thật trên CPU. Không cài/thay package, tải model/dataset hoặc train. Giao diện đã được mở lại, health HTTP200/ok tại http://127.0.0.1:8501.

## Phát hiện và xử lý

- Trước cập nhật, `models/detection/best.pt` có 74.446.192bytes, task=`ocr`, SHA256 `e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a`, trùng hoàn toàn checkpoint OCR. Loader đúng sẽ từ chối task này. Trạng thái ready trong log09/10 là của model cũ đã nạp khi đó; không dùng nó để khẳng định file hiện tại đúng.
- Model mới ở `C:\Users\PC\Downloads\best (2).pt`: native Ultralytics8.3.241, YOLO11n, nc1/names plate, imgsz640, 5.465.498bytes. Sao chép vào `models/detection/yolo11n_vnlp_archive9_best.pt`; nguồn/đích cùng SHA256 `dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235`. Giữ nguyên mọi model cũ và checkpoint OCR.
- Loader cũ chỉ nhận custom `plate-training-state/1` và dựng YOLO11s từ asset COCO. Đã bổ sung nhánh native giữ kiến trúc từ module checkpoint; kiểm phiên bản, task, shape input, một lớp plate, tên kiến trúc, tensor hữu hạn và metadata train. Không strict=False hoặc dựng model lớn khác để ép tensor nhỏ vào.
- Custom YOLO11s cũ vẫn strict load eval_state; OCR giữ toàn bộ guard schema/task/alphabet/token mapping. File OCR đặt nhầm thư mục Detection vẫn bị từ chối. Native đã strip có epoch=-1: UI không in epoch0 hoặc suy từ thông báo EarlyStopping.
- Đổi app_config/default path và nhãn UI theo model thực nạp. Tiền xử lý/NMS/crop không đổi: RGB, letterbox640 pad114, CHW float32/255 một lần, bbox inverse ảnh gốc; không dùng predictor resize lần hai. Forward và NMS cùng inference_mode.

## Môi trường đã kiểm thực tế

| Thành phần | Runtime | Kết quả |
|---|---|---|
| UI | Python3.11.9, Streamlit1.55.0; .venv-ui | version/import/pip check PASS |
| Detection | Python3.11.9, Torch2.9.1+cpu, TorchVision0.24.1+cpu, Ultralytics8.3.241, NumPy2.2.6, OpenCV4.10.0.84, Pillow11.0.0 | version/import/CPU NMS/load/forward PASS |
| OCR | Python3.11.9, Torch2.2.1+cpu, TorchVision0.17.1+cpu, timm0.9.16, NumPy1.26.4, OpenCV4.9.0.80, Pillow10.2.0 | version/import/load/forward PASS |

CPU wheels, torch.version.cuda=None; không chạy NVIDIA A100 hoặc CUDA trên máy này. Detector được train Colab với Torch2.11.0+cu130/Python3.13.15; tương thích inference trong stack local được xác nhận bằng load/forward thực tế, không phải tái lập validation Colab. Giữ full resolved versions và pip check của từng venv trong thư mục bằng chứng.

## Kiểm chứng

28 kiểm hồi quy PASS: native checkpoint guards, custom checkpoint/OCR, hình học/normalization, worker IPC và thiếu checkpoint. Native fixture nhỏ chỉ kiểm wiring. Chạy pytest bằng Python hệ thống có dependency sẵn; venv worker thật được kiểm riêng, không cài pytest vào venv.

Worker detector mới và OCR đều ready; native model dùng weight_source=model, OCR dùng eval_state. Nạp checkpoint YOLO11s cũ từ Downloads/best.pt vẫn PASS sau sửa, SHA256 `80a2313f85677eb877fc2b644f21b9f40ad9c204073ef54818629d6903f8d6cf`; chưa chạy lại accuracy cũ.

Pipeline trên **một ảnh người dùng đã thử trước**, nguồn `outputs/20261009-144403-c94c7584/image-001/original.png`, thành công. Hai prediction: `76B141873` và `59X139458`, detection confidence khoảng0,8274/0,8282. Đây là prediction thực, không phải ground truth hoặc đo accuracy. Không đọc dataset test/validation để chạy app.

![Kết quả pipeline thử trên CPU](D:/app/outputs/20261011-163157-62a39799/image-001/overlay.png)

Streamlit AppTest: refresh model, nhãn YOLO11n, cả hai ready và không exception PASS. Attempt đầu lỗi ở harness: import app.py ngoài AppTest context rồi kiểm một service khác; nhãn đã PASS, không phải lỗi app. Đã lưu riêng thất bại này và sửa harness để đọc JSON trạng thái trong đúng context. Server cũ dừng theo receipt PID/command riêng của app; mở lại và health200/ok. Chưa thao tác thử ảnh qua trình duyệt thật trong lượt này.

## Bằng chứng và sử dụng

`outputs/model-update-20261011-yolo11n/` giữ bản sao source/config trước sửa, environment ba venv, resolved versions, pip check, verification.json, model-load.json, ui-check.json, pipeline-smoke.json. Run ảnh mới: `outputs/20261011-163157-62a39799/` có JSON/CSV/crop/overlay và model/source hashes. Nhật ký app và dự án được bổ sung. Nguồn/đích model kiểm hash khớp, OCR không thay đổi.

Mở http://127.0.0.1:8501, tải lại trang rồi bấm **Kiểm tra / nạp lại model**. Chọn Detection hoặc Detection+OCR và tải ảnh để thử. Không cần setup Colab hoặc train lại.

Tham khảo chính thức đã đối chiếu: [loader Ultralytics8.3.241](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/nn/tasks.py). Bản app nạp file local trực tiếp để không tự download/auto-install khi checkpoint sai.
