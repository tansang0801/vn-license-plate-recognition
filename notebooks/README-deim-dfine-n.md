# DEIM-D-FINE-N trên dữ liệu D6 — hướng dẫn Colab

Notebook: `notebooks/train_deim_dfine_n_plate.ipynb` (bản để upload: `D:\TLCN\notebook\train_deim_dfine_n_plate.ipynb`).
**Chưa chạy trên Colab, chưa train.** `RUN_PILOT`, `RUN_TRAINING`, `RUN_EVALUATION`, `RUN_ONNX` mặc định `False`; `RUN_TEST=False` bị khóa.

Lý do: detector D6 là YOLO11n (Ultralytics, AGPL-3.0 phủ cả trọng số huấn luyện ra) → không dùng được trong sản phẩm ParkingSystem bán đóng mã nếu không mua Enterprise. DEIM ([Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM)) giấy phép Apache-2.0, bản N: 4M tham số, 7 GFLOPs, ảnh 640 (README repo; độ trễ trong README đo trên GPU).

## File trên Google Drive (cùng tài khoản mount)

| Cần có | Đường dẫn Drive | SHA-256 |
|---|---|---|
| ZIP dữ liệu D6 (đã có từ lượt `yolo11n-street-x3-m1`) | `MyDrive/TLCN/datasets/vnlp_street_20261107_v001_colab.zip` | `89a1dadda7d10a4bd1aaebf1782f92b3dbf3012253787776bf6e676c571486ca` |
| D6 (mốc so sánh) | `MyDrive/TLCN/runs/yolo11n-street-x3-m1-s20261007-20261107-v001/weights/best.pt` | `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e` |
| Checkpoint COCO DEIM-N | `MyDrive/TLCN/models/deim/deim_dfine_hgnetv2_n_coco.pth` — **notebook tự tải** ở mục 5 (gdown, id `1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e` theo README DEIM), ghi SHA lần đầu | ghi ở `deim_dfine_hgnetv2_n_coco.sha256.json` |

Không cần upload gì mới nếu hai file đầu vẫn còn trên Drive. Nếu D6 không ở đường dẫn đó: upload `D:\TLCN\notebook\m1-street-best.pt` (cùng SHA) rồi sửa `D6_WEIGHTS` ở mục 1.

## Thứ tự chạy

1. Runtime → Change runtime type → chọn GPU được cấp nhanh nhất (L4 hoặc T4; notebook **không ghim loại GPU**, mục 2 in tên GPU). Chạy mục 1→6 (setup, stage ZIP, chuyển COCO, xem preview → `PREVIEW_REVIEWED=True`, tải checkpoint COCO, ghi cấu hình).
2. `RUN_PILOT=True` → mục 7 (5 epoch / 512 ảnh). Phải PASS; xem `rough_train_hours`.
3. `RUN_TRAINING=True` → mục 8. Checkpoint/log ghi thẳng vào `MyDrive/TLCN/runs/deim-dfine-n-plate-d6data-s20261202-v001/deim/`. Bị ngắt: mở lại, chạy mục 1→7 (pilot lại), `RESUME_TRAINING=True`.
4. `RUN_EVALUATION=True` → mục 9–10: dự đoán DEIM + D6 trên validation 3.723 và 109 ảnh nền, bảng so sánh, McNemar, hình preview.
5. `RUN_ONNX=True` → mục 11: xuất 2 file ONNX vào `.../onnx/`, độ trễ CPU Colab (chỉ để tham khảo).
6. Mục 12 ghi `run-record.json`. Gửi lại notebook có output để ghi nhật ký.

## Bản Kaggle (khi Colab không cấp GPU)

Notebook: `notebooks/train_deim_dfine_n_plate_kaggle.ipynb` (bản upload `D:\TLCN\notebook\train_deim_dfine_n_plate_kaggle.ipynb`). Cùng helper, cùng công thức, cùng cách đo; chỉ khác chỗ lấy dữ liệu và chỗ lưu kết quả.

Giới hạn Kaggle theo [tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) (đọc 02/12/2026): tối đa **12 giờ/phiên** GPU, GPU **P100** hoặc **T4 x2**, RAM 29 GB, 4 nhân CPU, **20 GB** `/kaggle/working` được lưu, phiên tương tác dừng sau **20 phút** không thao tác. Hạn mức GPU mỗi tuần: trang tài liệu không ghi; con số "30 giờ/tuần" chỉ thấy ở nguồn thứ ba, chưa kiểm.

**1. Tạo một Kaggle Dataset (để Private — ảnh có biển số):** upload 2 file
- `D:\ChatGPT\TLCN-KLTN\artifacts\street-finetune-20261107-v001\vnlp_street_20261107_v001_colab.zip` (4,0 GB). Kaggle **tự giải nén** ZIP → notebook không so được SHA của ZIP, thay bằng kiểm `checksums.json` (SHA `8bf668d7…`, nằm trong ZIP) rồi kiểm SHA **từng file** trong 71.750 file.
- `D:\TLCN\notebook\m1-street-best.pt` (D6, SHA `cdc80f9f…`; notebook tìm theo SHA, tên file không quan trọng).

**2. Tạo notebook:** File → Import notebook → chọn file `_kaggle.ipynb`. Settings: Accelerator **GPU T4 x2** (có 2 GPU thì train dùng cả hai), **Internet On** (clone DEIM, cài gói, tải checkpoint COCO; Kaggle thường yêu cầu xác minh số điện thoại mới bật được — chưa kiểm lại). Add Input → dataset ở bước 1.

**3. Phiên tương tác (ngắn):** chạy mục 1→6, xem ảnh, sửa `PREVIEW_REVIEWED = True` **ngay trong cell đó**; bật `RUN_PILOT=True` chạy mục 7, xem `rough_train_hours`.

**4. Train bằng Save Version → Save & Run All** (chạy nền, không bị dừng vì không thao tác): ở mục 1 đặt `RUN_PILOT=True`, `RUN_TRAINING=True`, `RUN_EVALUATION=True`, `RUN_ONNX=True` (pilot chạy lại trong cùng phiên làm cổng kiểm). `TIME_BUDGET_HOURS=11`: tới giờ notebook dừng DEIM êm, ghi `training-status.json = paused_time_budget`, mục 9–11 tự bỏ qua, version vẫn lưu `last.pth`.

**5. Nếu bị dừng vì hết giờ:** version mới → Add Input → *Notebook output* của version trước; đặt `RESUME_TRAINING=True`, `RESUME_FROM = Path('/kaggle/input/<...>/runs/deim-dfine-n-plate-d6data-s20261202-v001/deim')`. Notebook chép thư mục `deim/` cũ (gồm `last.pth`, `best_stg1.pth`, `log.txt`) rồi train tiếp. DEIM không lưu `last.pth` trong 6 epoch cuối → nếu hết giờ trong đoạn đó, resume từ `last.pth` (sau epoch 41) sẽ chạy lại 6 epoch cuối (suy từ `det_solver.py`, chưa chạy thử).

**6. Kết quả:** tab Output của version → `runs/<RUN_ID>/` (`eval/comparison.json`, `onnx/`, `run-record.json`). Tải về và gửi lại để ghi nhật ký.

## Dữ liệu (đã kiểm local 02/12/2026 trên `D:\TLCN\derived\vnlp-bdd-street\20261107-v001`, chỉ đọc)

Chuyển nhãn YOLO → COCO bằng `deim_plate_helpers.write_coco_sets`: train 32.038 ảnh duy nhất → **34.944 mục** (ô đường phố ×3), 34.000 box, 2.343 mục nền (435 BDD + 636×3 ô nền); validation 3.723 ảnh / 3.723 box; nền holdout 109 ảnh / 0 box; tổng box train+val duy nhất **35.533** = hợp đồng D6. Kiểm kích thước thật 35.870 ảnh bằng PIL: **0 lệch**. `master_split.csv` SHA khớp `ee9c3bbd…`. Không đọc dòng test.

## Công thức (điểm khởi đầu, chưa tinh chỉnh)

Kế thừa `configs/deim_dfine/deim_hgnetv2_n_coco.yml` (commit `09d35d53`), ghi đè: 1 lớp, batch 32, lr 2e-4 (backbone 1e-4) = lr gốc 8e-4/4e-4 ở batch 128 chia tỉ lệ; 48 epoch: mosaic/mixup epoch 2–23, tăng cường tới 41, 6 epoch cuối không tăng cường; LR phẳng tới 24 rồi cosine xuống 0,5×; AMP + EMA như gốc. Chọn checkpoint theo AP50-95 validation (DEIM tự lưu `best_stg1/2.pth`).

## So sánh với D6

Cùng ảnh, cùng đoạn mã tính (`detection_metrics`, `background_metrics`, `mcnemar_exact`), ngưỡng sàn 0,001. DEIM resize thẳng 640×640 (đúng phép val của DEIM); D6 letterbox Ultralytics, NMS 0,7, max 300 box. Ultralytics chỉ cài trong `/content/venv-yolo`.

## Kiểm tra đã làm (local, không cài/tải/train)

- `python -m pytest tests/test_deim_plate_helpers.py` → 12 passed (fixture giả: đếm, lặp ô đường phố, kẹp box, khóa test, cấu hình, AP/PR/FP nền, McNemar; bản Kaggle: tìm thư mục dữ liệu, kiểm `checksums.json`, phát hiện file sửa/thiếu, tìm checkpoint theo SHA).
- Bản Kaggle trên dữ liệu thật đã giải nén (`D:\TLCN\derived\vnlp-bdd-street\20261107-v001`, chỉ đọc): tìm đúng thư mục; kiểm SHA đủ 71.750 file theo `checksums.json` → khớp hết (70 s trên máy này); tìm được `m1-street-best.pt` theo SHA D6.
- Chuyển COCO + kiểm kích thước trên dữ liệu thật (số ở trên); tính chỉ số trên 3.723 ảnh × 300 dự đoán giả: ~30 s.
- `ast.parse` mọi cell code. **Chưa chạy** phần torch/DEIM/ONNX (máy không có torch+DEIM; không cài).

## Rủi ro đã biết

- Torchvision mới gọi `transform()`/`make_params()`, DEIM commit `09d35d53` chỉ định nghĩa `_transform()`/`_get_params()` → `NotImplementedError` trong DataLoader. Mục 3 vá bằng alias (`patch_deim_transforms`), không đổi phép tính; SHA file đã vá ghi trong `ENV`.
- Không chọn GPU P100 trên Kaggle (PyTorch của image không còn hỗ trợ, theo issue Kaggle/docker-python #1546; chưa tự thử).
- Checkpoint COCO nạp bằng `weights_only=True`; nếu Torch mới từ chối → notebook dừng, không tự bật pickle.
- DEIM chỉ lưu `last.pth` trước epoch `aug_stop` → ngắt trong 6 epoch cuối thì resume phải chạy lại cả 6 epoch đó.
- Validation cùng miền ảnh đăng kiểm; cần đo thêm `street-eval` (ngoài Colab) và độ trễ trên máy làn.

Tái tạo notebook: `python scripts/build_colab_deim_notebook.py` (nhúng 3 file trong `notebooks/deim_plate/`).

## Bản Colab A100

`notebooks/train_deim_dfine_n_plate_a100.ipynb` (upload: `D:\TLCN
otebook\`). File Drive như bảng ở trên. Runtime A100 → Run all → dừng ở mục 7 → xem preview, đặt `PREVIEW_REVIEWED = True`, chạy ô đó → chọn ô mục 7 → Run after. Mặc định `BATCH=64` (lr ×2, warmup 1000 iter), khác công thức batch 32; `RUN_ID` riêng. Bị ngắt: chạy lại như trên với `RESUME_TRAINING=True`. Chưa chạy.
