# Bàn giao: fine-tune OCR với augmentation 3D (T0 / T1), 2026-11-11

Run ID: `OCR-TILT3D-20261110-001` (chạy trên Colab A100). Số liệu dưới đây lấy từ `results.md` do notebook xuất; không dùng tập test.

## Cấu hình

- Khởi tạo từ F (`OCR-FOCUSED-20261103-001/best.pt`), SHA256 `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`.
- Dữ liệu train: 5.211 crop thật, không dùng ảnh generated. Dữ liệu `20261005-v001-rd`.
- AdamW lr 2e-5, weight decay 0,01, batch 32, 8 epoch, seed 20261006.
- T0 = đối chứng: augmentation cũ trên cache repack, cùng số bước. T1 = warp 3D + photometric + repack online + JPEG q95.
- Augmentation 3D: geo_p 0,5; yaw ±45°, pitch ±35°, roll ±30°; focal_scale 1,2–3,0; margin 0,02–0,08; motion blur p 0,2 (kernel 3–7).
- `num_workers=0` (worker DataLoader bị treo trên Colab, đã thử `worker_init_fn`).
- Đánh giá: `val_real` (646 ảnh thật) và `val_tilt` (646 ảnh **tổng hợp**: warp 3D + blur theo seed). Không có `val_real_tilt`.

## Kết quả đo được

| Mô hình | val_real đúng | val_real edit | val_real CER | val_tilt đúng | val_tilt edit | val_tilt CER |
|---|---|---|---|---|---|---|
| F | 523/646 | 333 | 6,338% | 192/646 | 1921 | 36,563% |
| T0 best_tilt_candidate | 519/646 | 330 | 6,281% | 197/646 | 1905 | 36,258% |
| T1 best_tilt_candidate | 528/646 | 316 | 6,014% | 233/646 | 1666 | 31,709% |
| T1 best_eligible | 528/646 | 316 | 6,014% | 233/646 | 1666 | 31,709% |

Quyết định của notebook: `best_pt_created`, chọn `T1/best_tilt_candidate.pt`.
Gate F tái lập đúng 523 / 333 trong phiên này.

## Diễn giải (không phải số đo)

- T1 so với T0 (hiệu ứng augmentation 3D): val_tilt đúng 197 → 233, edit 1905 → 1666; val_real đúng 519 → 528, edit 330 → 316.
- T0 so với F (hiệu ứng train thêm): thay đổi nhỏ (val_tilt edit 1921 → 1905; val_real đúng 523 → 519, không đạt gate val_real).
- Cải thiện trên `val_tilt` là trên tập tổng hợp có cùng họ biến đổi với augmentation train T1, nên có phần "học đúng đề"; không được báo như ảnh thật. Cải thiện trên `val_real` (+5 ảnh đúng, edit -17 so với F) là bằng chứng thật nhưng nhỏ, 1 lần chạy, 1 seed, chưa có khoảng tin cậy.
- `val_real` đã được dùng để chọn checkpoint (gate theo từng epoch) nên không phải đánh giá độc lập; số cuối cùng phải lấy từ tập test, đang khóa.

## Đường cong theo epoch (từ `history.json` trên Drive, đo được)

Thư mục: `MyDrive/TLCN-KLTN/artifacts/OCR-TILT3D-20261110-001/{T0,T1}/history.json`. Mỗi ô: val_real đúng/edit | val_tilt đúng/edit.

| Epoch | T0 | T1 |
|---|---|---|
| 1 | 522/340 \| 192/1918 | 524/331 \| 202/1866 |
| 2 | 520/336 \| 189/1927 | 524/331 \| 214/1796 |
| 3 | 523/340 \| 193/1913 | 528/327 \| 225/1735 |
| 4 | 519/336 \| 201/1908 | 528/320 \| 227/1710 |
| 5 | 519/332 \| 195/1913 | 528/321 \| 235/1683 |
| 6 | 519/336 \| 197/1912 | 528/317 \| 234/1676 |
| 7 | 519/330 \| 197/1905 | 528/316 \| 233/1668 |
| 8 | 519/333 \| 197/1905 | 528/316 \| 233/1666 |

- Train loss: T0 0,036–0,047; T1 0,64 → 0,50 (loss T1 cao hơn nhiều vì mẫu khó hơn, không so trực tiếp với T0).
- T1 đạt gate (`eligible=True`) ở cả 8 epoch; T0 không epoch nào đạt.
- Quan sát: val_tilt edit của T1 giảm nhanh ở epoch 1–5 (1866 → 1683), sau đó gần phẳng (1683 → 1666 trong 3 epoch); val_real đứng yên 528 từ epoch 3. val_real của T0 dao động 519–523 giữa các epoch, cùng cỡ với mức chênh 5 ảnh T1 so với F.

## Chưa làm / việc còn lại

- Chưa đánh giá trên ảnh thật nghiêng/mờ (`REAL_TILT_DIR` chưa có).
- Chưa mở tập test (theo quy tắc dữ liệu).
- `best.pt` mới chưa dùng được trong app: `D:\app\core\checkpoint_loader.py` chỉ nạp checkpoint có SHA256 trong `OCR_TRUSTED_REPACK_CHECKPOINTS` (`D:\app\config.py`); cần thêm SHA của file mới (việc do người dùng quyết).

## Số đo thêm từ notebook đã chạy (`Downloads/colab_ocr_tilt3d_finetune.ipynb`, có output)

- Pilot (A100, `num_workers=0`, 100 step): 0,197 s/step; `data_wait_percent` 53,5%; VRAM đỉnh 1,36 GB; 163 step/epoch → ước 32 s/epoch chưa tính đánh giá (≈ 4–5 phút train cho 8 epoch một nhánh).
- Gate F trong phiên: 523/646, CER 6,338% (khớp mốc).
- `val_tilt`: 646 ảnh, `geo_fallback` = 0. Trạng thái repack: `fallback_original` 567, `repacked_two_row` 79. Với F, theo nhóm độ nghiêng: 0–15°: 82/228 đúng; 15–30°: 63/193; 30–45°: 47/225.
- Preview T1 (500 mẫu): `fallback_original` 381, `repacked_two_row` 119; `geo_fallback` 0.
- Mục 18 đã chạy với n=1 seed (seed 20261006): chưa có thông tin độ ổn định.
- Chưa chạy thêm seed nào; chưa có `REAL_TILT_DIR`.
