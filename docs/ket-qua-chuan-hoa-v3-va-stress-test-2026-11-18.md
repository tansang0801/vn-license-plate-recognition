# Kết quả chuẩn hóa bộ nhãn OCR `out_20261118_v3`, Synthetic Stress-Test và đánh giá mô hình OCR (2026-11-18)

Tài liệu này tổng hợp toàn bộ cấu hình, phiên bản dữ liệu, các thay đổi từ bản `v2` (`out_20261116_v2`) lên bản `v3` (`out_20261118_v3`), kết quả xây dựng bộ kiểm tra sức chịu đựng có kiểm soát (`synthetic-stress-20261118`), kết quả đánh giá các mô hình OCR hiện có (`ocr-eval-20261118`), và biên bản kiểm định chéo độc lập ngày **18/11/2026** (tiếp nối tài liệu bàn giao `docs/ban-giao-tim-anh-bien-so-kho-va-gan-nhan-2026-11-18.md`).

---

## 1. Cấu hình thực nghiệm, phiên bản dữ liệu & bảo toàn dữ liệu gốc

### 1.1. Nguồn dữ liệu đầu vào (chỉ đọc — đã kiểm định bảo toàn 100%)
- **Dataset ký tự YOLO nguồn**: `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` (**3.819** ảnh `640×640` grayscale stretch = `3.054` train / `688` valid / `77` test; tổng `7.641` tệp, `142.002.351` bytes — giữ nguyên tuyệt đối).
- **Bộ nhãn đối chiếu tiền nhiệm (chỉ đọc)**: `char_yolo_to_text/out_20261116/` (`6` tệp), `char_yolo_to_text/out_20261116_v2/` (`10` tệp, `2.868` biển VN sạch / `923` nước ngoài / `28` loại bỏ), `char_yolo_to_text/work_v2/` (`26` tệp), `char_yolo_to_text/doi_chieu_v2_nghi_van_20261117.tsv` (`10` ca nghi vấn).
- **Tập ảnh biển số khó thực tế (chỉ đọc, tách biệt hoàn toàn)**: `artifacts/ai-hard-find-20261116/` (`14.867` tệp; `300` crop thực tế, trong đó `55` mẫu đủ điều kiện chấm điểm tại `F_T1_T3_on_confirmed55.csv`).
- **Tập dữ liệu chính và tập test khóa của khóa luận (không chạm)**: `data/` (`11.018` tệp) và `artifacts/test-holdout-results/` (`10` tệp — tập test chính `654` crop `archive8` đã chạy một lần ngày `2026-11-10`, giữ nguyên khóa).

### 1.2. Môi trường thực thi & Checkpoint đã đo
- **Chế độ chạy**: Suy luận và xử lý dữ liệu cục bộ (`inference-only`), không huấn luyện mới, không cài thêm thư viện, không tải dữ liệu/model mới.
- **Runtime đánh giá OCR**: `D:\app\.venv-ocr\Scripts\python.exe` (`PyTorch 2.2.1+cpu`, `torch.set_num_threads(4)`, `batch_size = 32`, `decode_ar = True`, `refine_iters = 1`).
- **Bảng chữ cái PARSeq khóa luận (`34` ký tự, chuẩn Unicode NFC)**: `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ` (phân biệt tường minh `Đ ≠ D`, có chữ `R`).
- **Tiền xử lý chuẩn của mô hình**: `CC-DBSCAN Row Repacking` (`D:\app\vendor\ocr_dbscan_repack_runtime.py`, `SHA-256 = 9f631f07c33da540bf6002a7fcc342b60c8ba1aad47b747663a7e1971fd9e5ef`) → nén/giải nén JPEG `quality = 95` → `letterbox(64, 192, padding = 114)` → chuẩn hóa `[-1, 1]`.

| Mã mô hình | Vai trò trong thực nghiệm | Đường dẫn checkpoint | Epoch | SHA-256 (đã kiểm khớp) |
|---|---|---|---:|---|
| **`F`** | Mô hình chính khóa luận / ứng dụng demo | `D:\app\models\ocr\best.pt` | 8 | `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea` |
| **`M2`** | Baseline PARSeq-Ti + CC-DBSCAN repack | `C:\Users\PC\Downloads\model detection best\best_m2_dbscan_parseq.pt` | 15 | `4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5` |
| **`T1`** | Bản fine-tune phối cảnh nghiêng 3D (`seed 20261006`) | `C:\Users\PC\Downloads\T1_best_tilt_candidate.pt` | 6 | `8ae9c3ff4bac17a592a1ce2ba42e22dd9ac39f18d393b6f4d84b070720ac3025` |
| **`T3`** | Bản fine-tune nghiêng 3D + 207 ảnh bổ sung *(nội bộ)* | `C:\Users\PC\Downloads\T3_best_tilt_candidate.pt` | 7 | `e11683268ef2502f820b3ffb6b9234a041c5d6b9b1d25eaa38fc9c45bee5e73e` |

### 1.3. Danh mục thư mục và tệp tạo mới ngày 2026-11-18
1. `char_yolo_to_text/work_v3/audit/`: `decisions_10_nghi_van.tsv` (`10` dòng), `decisions_D_vs_ETH.tsv` (`211` dòng), ảnh gốc & vùng phóng đại tại `crops_10/` và `grids_D/`.
2. `char_yolo_to_text/work_v3/build/`: `plate_text_norm.py`, `plate_chars_v3.py`, `test_plate_chars_v3.py`, `build_dataset_v3.py`, `verify_dataset_v3.py`.
3. `char_yolo_to_text/out_20261118_v3/`: `labels_vn_clean.tsv` (`SHA-256 = d7f865b446ced4e6c065958e1c6dee028b0571da50e43a47f5a6f19e98344740`), `labels_rejected.tsv`, `foreign.tsv`, `dup_groups.tsv`, `vehicle_groups.tsv`, `summary.md`.
4. `scripts/synthetic_stress_20261118.py` và `artifacts/synthetic-stress-20261118/`: `manifest.tsv` (`600` dòng), `images/00_clean_ref..05_weather_dirt/` (`600` tệp `.png`), `preview_tiers.jpg`, `README.md`.
5. `scripts/eval_ocr_v3_and_synth_20261118.py` và `artifacts/ocr-eval-20261118/`: `predictions_v3_valid_raw640.tsv`, `predictions_v3_valid_ar_restore.tsv`, `v3_test_lock_receipt.json`, `predictions_v3_test_locked.tsv`, `predictions_synthetic_stress.tsv`, `metrics_summary.tsv` (`280` dòng), `confirmed55_reference.json`, `report.md`.

---

## 2. Các thay đổi chuẩn hóa từ `out_20261116_v2` lên `out_20261118_v3` (Mục 1, 2, 3)

### 2.1. Bảng đối chiếu tổng quan `v2` → `v3` (kết quả đã đo)

| Hạng mục | Bản `v2` (`out_20261116_v2`) | Bản `v3` (`out_20261118_v3`) | Thay đổi cụ thể |
|---|---:|---:|---|
| Tổng số ảnh nguồn | 3.819 | **3.819** | Bảo toàn 100% phân hoạch (`2850 + 923 + 46 = 3819`), `0` trùng `image` |
| `labels_vn_clean.tsv` | 2.868 | **2.850** | Loại **18** ca mờ/lóa/che khuất không đọc chắc chắn 100% |
| `foreign.tsv` | 923 | **923** | Giữ nguyên 923 ảnh biển nước ngoài |
| `labels_rejected.tsv` | 28 | **46** | `+6` từ 10 ca nghi vấn, `+13` từ `AMBIGUOUS_D_ETH` (giao `1` ảnh `ndata195`) |
| Số xe VN duy nhất (`vehicle_groups.tsv`) | 1.842 *(chưa tách file)* | **1.821** | Gom đồ thị liên thông `dup_group_id ∪ text_ascii` (`veh_0001`..`veh_1821`) |
| Cột văn bản & chữ `Đ` (`has_eth=1`) | 1 cột `text` (gộp `Đ->D`: `0` chữ `Đ`) | **Song song `text_vn` (`114` ảnh `Đ`) & `text_ascii`** | Khôi phục `Đ ≠ D` khớp chuẩn 34 ký tự PARSeq `archive8`; `0` xe mâu thuẫn `Đ`/`D` |
| Biển chứa chữ `R` (`out_of_classmap=1`) | 29 | **28** | Giảm 1 ca sau khi sửa `60R816455 -> 60B816455` (`2xemay1895`) |
| Giao tập biển số giữa `train / valid / test` | `205 / 31 / 15` (`split_clean`) | **`0 / 0 / 0`** (`split_vehicle`) | Triệt tiêu tuyệt đối rò rỉ cùng xe trên cả `text_ascii`, `text_vn` và `vehicle_group_id` |
| Trạng thái xác nhận thủ công | Chưa gắn cột riêng | **`human_confirmed = false` (100%)** | `auto_strict`: 2.644 \| `manual_review`: 88 \| `AI_visual_review`: 118 |

### 2.2. Mục 1 — Xử lý dứt điểm 10 ca nghi vấn (`decisions_10_nghi_van.tsv`)
- Đối chiếu trực tiếp trên ảnh gốc `640×640` và ảnh phóng đại vùng ký tự (`work_v3/audit/crops_10/`):
  - **Loại bỏ (`REJECT` → chuyển sang `labels_rejected.tsv`, không giữ nhãn đoán)**: **6** ảnh gồm `1xemay2398` (`617.50` vs `517.50` mờ hạt), `ndata195` (bong sơn trắng mất chữ), `ndata460` (vệt lóa che 2 chữ số đầu dòng 2), `ndata52` (`37` vs `97`/`87` tối vỡ hạt), `ndata580` (`K6` vs `KC`/`K0` lóa mất nét), `test/ndata98` (`99` vs `89`/`69` mờ nặng).
  - **Giữ nguyên (`KEEP`)**: **2** ảnh đọc rõ đầy đủ trên ảnh gốc `640×640`: `2xemay1800` (`59-N1 875.15`, khớp 2 ảnh cùng xe `6xemay193`, `3xemay1845`) và `2xemay2342` (`86-B6 218.90`, khớp `6xemay640`).
  - **Sửa chuẩn (`FIX`)**: **2** ảnh đọc rõ 100% trên ảnh gốc `640×640`: `2xemay1895` (`60R816455` → `60B816455` / `60-B8 164.55`, bụng dưới chữ `B` khép kín rõ + khớp `1xemay238`, bỏ cờ `out_of_classmap`) và `ndata193` (`99MD605727` → `text_vn = 99MĐ605727`, `text_ascii = 99MD605727`, `pretty = 99-MĐ6 057.27`).

### 2.3. Mục 2 — Chia lại `split_vehicle` chống rò rỉ 100% cùng xe
- **Đồ thị liên thông xe**: Hợp nhất bằng Union-Find hai quan hệ trên toàn bộ `2.850` ảnh biển VN sạch: (a) cùng cụm trùng/gần trùng ảnh gốc `dup_group_id` từ `v2` (`SHA-256` hoặc `cosine 32×32 >= 0,88` kèm `dHash 16×16 <= 25`) và (b) cùng chuỗi chuẩn hóa `text_ascii`, thu được **1.821** xe duy nhất (`veh_0001`..`veh_1821`).
- **Quy tắc gán tất định (`SEED = 20261118`)**:
  1. `test_lock`: mọi nhóm xe có ít nhất 1 ảnh thuộc `split_gốc == "test"` bắt buộc gán `split_vehicle = "test"` (**64** xe / **163** ảnh — bảo toàn 100% ảnh `test` gốc ở `test` và kéo toàn bộ góc chụp khác của 64 xe này về `test`).
  2. Xe đơn tập giữ nguyên: `pure_train` (**1.316** xe / **1.770** ảnh) và `pure_valid` (**246** xe / **262** ảnh).
  3. Xe vắt ngang `train ∩ valid` (**195** xe / **655** ảnh): băm tất định `u = int.from_bytes(sha256(f"20261118:{text_ascii}")[:8], "big") / 2**64`; gán `"train"` nếu `u < 0,65` (**119** xe / **426** ảnh) và `"valid"` nếu `u >= 0,65` (**76** xe / **229** ảnh), bảo toàn tỷ lệ tự nhiên `65:35` và giữ quy mô `valid` đủ đại diện.

| Tập theo `split_vehicle` | Số ảnh VN clean | Số xe duy nhất | Biển `2 dòng` | Biển `1 dòng` | Có chữ `Đ` (`has_eth=1`) | Có chữ `R` (`out_of_classmap=1`) |
|---|---:|---:|---:|---:|---:|---:|
| `train` | **2.196** | 1.435 | 1.823 | 373 | 89 | 25 |
| `valid` | **491** | 322 | 403 | 88 | 25 | 2 |
| `test` | **163** | 64 | 94 | 69 | 0 | 1 |
| **Tổng cộng** | **2.850** | **1.821** | **2.320** | **530** | **114** | **28** |

### 2.4. Mục 3 — Chuẩn hóa song song `Đ ≠ D` & sửa lỗi tách dòng `plate_chars_v3.py`
- **Module chuẩn hóa `work_v3/build/plate_text_norm.py`**: hàm `normalize_plate(text, keep_eth=True/False)` chuẩn hóa NFC, loại dấu phân cách, chuyển các biến thể Unicode đồng hình (`Ð` U+00D0, `đ` U+0111) về đúng `Đ` (`U+0110`), kiểm tra miền giá trị `[0-9A-ZĐ]+` cho PARSeq khóa luận (`keep_eth=True`) và `[0-9A-Z]+` cho công cụ ASCII (`keep_eth=False`).
- **Rà soát trực quan toàn bộ 211 ảnh chứa `D` của `v2` (`decisions_D_vs_ETH.tsv`)**:
  - `ETH` (thấy rõ nét gạch ngang chữ `Đ` trên biển xe máy điện `MĐ`): **114** ảnh → cập nhật `text_vn` chứa `Đ`, `text_ascii` giữ `D`, `has_eth = 1`.
  - `PLAIN_D` (chữ `D` thường rõ ràng không gạch ngang, vd `D1`, `D2`, `LD`, `DB`): **84** ảnh → `text_vn == text_ascii`, `has_eth = 0`.
  - `AMBIGUOUS_D_ETH` (lóa/nhòe/dè che ngay vị trí `D`/`Đ`): **13** ảnh → chuyển toàn bộ sang `labels_rejected.tsv`.
  - Đồng thời sửa **5** ảnh `auto_strict` rõ nét bị lỗi nhãn gốc Roboflow ở ký tự kế cận chữ `D`/`Đ` (`valid/ndata548`: `20D102797 -> 20MĐ102797`; `valid/2xemay1932`: `95D801179 -> 95DB01179` giúp gom đúng về cùng xe với 2 ảnh `train`; `train/ndata176`: `29HD212744 -> 29MĐ212744`; `train/ndata644`: `75UD100019 -> 75MĐ100019`; `train/ndata355`: `23MD702367 -> 23MĐ102361`).
- **Sửa triệt để `work_v3/build/plate_chars_v3.py` trên 3.819 tệp nhãn gốc**: bổ sung kiểm tra `_vn_check([one_raw]) or RE_FOREIGN.match(one_raw)` trước bước quét góc xoay `[-45°, +45°]`, nhờ đó **cứu đủ 19/19 biển VN 2 dòng bị nghiêng** (giống `v2`) đồng thời **làm hỏng 0/18 biển châu Âu 1 dòng bị nghiêng** (`foreign = 826` bảo toàn 100% như `v1`, không còn bị tách đôi giả tại khoảng trống huy hiệu EU như `v2` `foreign = 808`).

---

## 3. Kết quả thực nghiệm Mục 4A & 4B — Đánh giá OCR trên `out_20261118_v3` và `synthetic-stress-20261118`

### 3.1. Thiết kế bộ `synthetic-stress-20261118` (Mục 4A — kết quả đã đo)
- Lưu độc lập tại `artifacts/synthetic-stress-20261118/` (`is_synthetic = 1`), **tách biệt tuyệt đối** khỏi `artifacts/ai-hard-find-20261116/`.
- Chọn tất định (`seed = 20261118`) **100 xe duy nhất** từ `split_vehicle in ('valid', 'test')` (`test`: **64** xe, `valid`: **36** xe, `train`: **0**; `2 dòng`: **79** xe, `1 dòng`: **21** xe; `has_eth=1`: **11** xe, `out_of_classmap=1`: **2** xe; tổng **870** ký tự/tầng).
- Khôi phục tỷ lệ khung hình tự nhiên từ ảnh vuông `640×640` về chuẩn biển VN (`160×118 px` cho biển 2 dòng ≈ `190:140`; `240×56 px` cho biển 1 dòng ≈ `470:110`) trước khi sinh **6 tầng suy giảm** (`6 × 100 = 600` tệp `.png`, các tầng `small` giữ nguyên kích thước pixel nhỏ trên đĩa, **không upscale lại**):
  - `00_clean_ref`: đối chứng sạch (`160×118` / `240×56 px`).
  - `01_small_36px`: giảm độ phân giải thực về `width_px = 36` (`36×27 px` cho 2 dòng, `36×9 px` cho 1 dòng; `< 45 px`).
  - `02_small_28px`: giảm độ phân giải sâu về `width_px = 28` (`28×21 px` cho 2 dòng, `28×8 px` cho 1 dòng; `< 45 px`).
  - `03_tilt_25deg`: biến đổi phối cảnh 3D (`yaw ∈ [-16°, 16°]`, `pitch ∈ [-12°, 12°]`) + góc nghiêng thực `22°–28°` (`>= 20°`), mở rộng khung bao giữ đủ 100% ký tự.
  - `04_blur_lowlight`: nhòe chuyển động định hướng (`kernel 7–9 px`) + giảm sáng/gamma (`γ ∈ [1,45; 1,85]`, `gain ∈ [0,52; 0,68]`) + nhiễu Gaussian (`σ ∈ [4,0; 7,5]`).
  - `05_weather_dirt`: màn mờ ẩm + `22–34` vệt mưa xiên + đốm bẩn (`alpha <= 0,50`) + lóa cục bộ (`alpha <= 0,52`).

### 3.2. Kết quả đánh giá trên `out_20261118_v3` (Mục 4B — kết quả đã đo)
- **Chọn tiền xử lý trên `valid` trước khi mở `test` đúng 1 lần**: Do ảnh `plate-ocr.v1i.yolov11` bị kéo vuông `640×640`, phương án khôi phục tỷ lệ mù không dùng nhãn **`blind_ar_restore`** (dò bố cục 1/2 dòng bằng `CC-DBSCAN` trên ảnh gốc và bản `320×160` để đưa về `240×56` hoặc `190×140`) được so sánh với **`raw_640x640`** chỉ trên `valid` (`n = 491`). Mô hình chính `F` cải thiện từ `449/491` (`91,45%`, CER `1,25%`) lên **`464/491` (`94,50%`, CER `1,01%`)** nhờ cứu biển 1 dòng từ `70/88` (`79,55%`, CER `2,84%`) lên **`86/88` (`97,73%`, CER `0,28%`)**. Sau khi ghi biên nhận khóa `v3_test_lock_receipt.json`, tập `split_vehicle == "test"` (`n = 163`) được chạy **đúng 1 lần duy nhất** với `blind_ar_restore`.
- **Đối chiếu hai quy ước `Đ ≠ D` vs `Đ ≡ D`**: Trên toàn bộ `1.745` lượt ảnh × cấu hình đã đánh giá, cả 4 mô hình không phát sinh ca nào nhầm trực tiếp `Đ ↔ D`, nên chỉ số theo `Đ ≠ D` (`text_vn`) và `Đ ≡ D` (`text_ascii`) bằng nhau tuyệt đối. Riêng trên `25` ảnh `has_eth=1` của `valid`, cả 4 mô hình đều xuất đúng chữ `Đ` trên **`23/25` biển (`92,00%`, CER `1,60%`)** — chứng minh nếu chấm trên nhãn `v2` cũ (nơi `Đ` bị ép thành `D`) thì độ chính xác `Đ ≠ D` của `F` trên `valid` sẽ bị phạt sai từ `94,50%` xuống `89,82%` (`-4,68` điểm %).

| Tập (`split_vehicle`) | Tiền xử lý | Số ảnh (`n`) | Tổng ký tự | `F` (chính) Đúng / Acc / CER | `M2` Đúng / Acc / CER | `T1` Đúng / Acc / CER | `T3` *(nội bộ)* Đúng / Acc / CER |
|---|---|---:|---:|---|---|---|---|
| `valid` | `raw_640x640` | 491 | 4.254 | 449 (`91,45%`) · `1,25%` (53) | 450 (`91,65%`) · `1,25%` (53) | 459 (`93,48%`) · `1,08%` (46) | 458 (`93,28%`) · `1,08%` (46) |
| `valid` *(chốt)* | `blind_ar_restore` | 491 | 4.254 | **464 (`94,50%`) · `1,01%` (43)** | 467 (`95,11%`) · `0,96%` (41) | 464 (`94,50%`) · `1,01%` (43) | 465 (`94,70%`) · `0,99%` (42) |
| — `valid` (`1 dòng`) | `blind_ar_restore` | 88 | 704 | 86 (`97,73%`) · `0,28%` (2) | 86 (`97,73%`) · `0,28%` (2) | 86 (`97,73%`) · `0,28%` (2) | 86 (`97,73%`) · `0,28%` (2) |
| — `valid` (`2 dòng`) | `blind_ar_restore` | 403 | 3.550 | 378 (`93,80%`) · `1,15%` (41) | 381 (`94,54%`) · `1,10%` (39) | 378 (`93,80%`) · `1,15%` (41) | 379 (`94,04%`) · `1,13%` (40) |
| — `valid` (`has_eth=1`, `Đ`) | `blind_ar_restore` | 25 | 250 | 23 (`92,00%`) · `1,60%` (4) | 23 (`92,00%`) · `1,60%` (4) | 23 (`92,00%`) · `1,60%` (4) | 23 (`92,00%`) · `1,60%` (4) |
| — `valid` (`out_of_classmap=1`, `R`) | `blind_ar_restore` | 2 | 16 | 2 (`100,00%`) · `0,00%` (0) | 2 (`100,00%`) · `0,00%` (0) | 2 (`100,00%`) · `0,00%` (0) | 2 (`100,00%`) · `0,00%` (0) |
| **`test` *(khóa 1 lần)*** | `blind_ar_restore` | **163** | **1.373** | **150 (`92,02%`) · `1,60%` (22)** | 149 (`91,41%`) · `1,82%` (25) | 149 (`91,41%`) · `1,53%` (21) | 149 (`91,41%`) · `1,53%` (21) |
| — `test` (`1 dòng`) | `blind_ar_restore` | 69 | 554 | 67 (`97,10%`) · `1,08%` (6) | 67 (`97,10%`) · `1,44%` (8) | 67 (`97,10%`) · `0,72%` (4) | 67 (`97,10%`) · `0,72%` (4) |
| — `test` (`2 dòng`) | `blind_ar_restore` | 94 | 819 | 83 (`88,30%`) · `1,95%` (16) | 82 (`87,23%`) · `2,08%` (17) | 82 (`87,23%`) · `2,08%` (17) | 82 (`87,23%`) · `2,08%` (17) |
| — `test` (`out_of_classmap=1`, `R`) | `blind_ar_restore` | 1 | 8 | 1 (`100,00%`) · `0,00%` (0) | 1 (`100,00%`) · `0,00%` (0) | 1 (`100,00%`) · `0,00%` (0) | 1 (`100,00%`) · `0,00%` (0) |

### 3.3. Đường cong suy giảm trên `synthetic-stress-20261118` & đối chiếu `confirmed55` (kết quả đã đo)

| Tập / Tầng độ khó | Quy mô (`n` / ký tự) | Tỷ lệ `repack` 2 dòng | `F` (chính) Đúng / Acc / CER | `M2` Đúng / Acc / CER | `T1` Đúng / Acc / CER | `T3` *(nội bộ)* Đúng / Acc / CER |
|---|---|---:|---|---|---|---|
| `00_clean_ref` *(đối chứng sạch)* | 100 / 870 | 75/79 (94,9%) | 92 (`92,00%`) · `1,95%` (17) | 92 (`92,00%`) · `1,95%` (17) | 92 (`92,00%`) · `1,61%` (14) | 92 (`92,00%`) · `1,61%` (14) |
| `05_weather_dirt` *(mưa/bẩn/lóa nhẹ)* | 100 / 870 | 76/79 (96,2%) | 91 (`91,00%`) · `1,95%` (17) | 91 (`91,00%`) · `2,07%` (18) | 91 (`91,00%`) · `2,07%` (18) | 91 (`91,00%`) · `1,95%` (17) |
| `04_blur_lowlight` *(motion blur + tối)* | 100 / 870 | 72/79 (91,1%) | 89 (`89,00%`) · `2,18%` (19) | 89 (`89,00%`) · `2,18%` (19) | 89 (`89,00%`) · `2,18%` (19) | 89 (`89,00%`) · `2,07%` (18) |
| `01_small_36px` *(`width = 36 px`)* | 100 / 870 | 68/79 (86,1%) | 79 (`79,00%`) · `4,25%` (37) | 78 (`78,00%`) · `4,60%` (40) | 83 (`83,00%`) · `3,79%` (33) | **85 (`85,00%`) · `3,22%` (28)** |
| `02_small_28px` *(`width = 28 px`)* | 100 / 870 | **11/79 (13,9%)** | 68 (`68,00%`) · `7,59%` (66) | 69 (`69,00%`) · `7,13%` (62) | 70 (`70,00%`) · `5,98%` (52) | **71 (`71,00%`) · `5,86%` (51)** |
| `03_tilt_25deg` *(nghiêng `22°–28°`)* | 100 / 870 | **7/79 (8,9%)** | 59 (`59,00%`) · `8,97%` (78) | 59 (`59,00%`) · `9,43%` (82) | **73 (`73,00%`) · `6,67%` (58)** | 72 (`72,00%`) · `6,67%` (58) |
| **Gộp `all_600` *(6 tầng)*** | **600 / 5.220** | 309/474 (65,2%) | **478 (`79,67%`) · `4,48%` (234)** | 478 (`79,67%`) · `4,56%` (238) | 498 (`83,00%`) · `3,72%` (194) | **500 (`83,33%`) · `3,56%` (186)** |
| Thực tế `confirmed55` *(all 55, khớp `?`)* | 55 / — | 35/55 | 17/55 (`30,91%`) | — *(chưa lưu)* | **18/55 (`32,73%`)** | 17/55 (`30,91%`) |
| Thực tế `confirmed55` *(full 32, đủ nhãn)* | 32 / 271 | — | 12/32 (`37,50%`) · `22,51%` (61) | — *(chưa lưu)* | **13/32 (`40,62%`) · `19,93%` (54)** | **13/32 (`40,62%`) · `19,19%` (52)** |

**Các nhận xét kỹ thuật rút ra từ số liệu đo được:**
1. **Điểm gãy độ phân giải ở `28 px` và sự nhạy cảm của biển 1 dòng**: Khi chiều rộng giảm xuống `36 px` và `28 px`, biển 1 dòng (`36×9 px` và `28×8 px`) sụt mạnh độ chính xác với `F` từ `95,24%` xuống `47,62%` và `23,81%`; trong khi biển 2 dòng giữ được `87,34%` ở `36 px` (nhờ `68/79` ảnh vẫn ghép dòng thành công) trước khi gãy bước `CC-DBSCAN` ở `28 px` (chỉ còn `11/79` ảnh ghép dòng, `F` giảm còn `79,75%`).
2. **Điểm gãy góc nghiêng `>= 20°` của `CC-DBSCAN` và hiệu quả thực sự của fine-tune 3D (`T1`)**: Ở `03_tilt_25deg`, góc nghiêng vượt ngưỡng `max_tilt_deg = 14°` nên `93/100` ảnh rơi về `fallback_original` (và 7 ảnh cố ghép ngang bị cắt chéo qua 2 hàng sai `7/7`). Trên nhánh `fallback_original`, `T1` vượt trội hơn `F` **`+14` điểm % toàn tầng (`73,00%` vs `59,00%`, CER giảm từ `8,97%` xuống `6,67%`)**.
3. **Lý giải khoảng cách giữa Synthetic đơn nhân tố và `confirmed55` ngoài đường phố**: Trên ảnh thật trích từ video giao thông (`confirmed55`), các suy giảm cộng hưởng đồng thời (`small + blur_lowlight` + nén H.264 làm bệt nét, khiến 23/55 ảnh người đọc cũng phải ghi `?`), đặt ra trần thông tin vật lý mà biến đổi hình học 3D đơn thuần không khôi phục thêm nhiều (`T1` nhỉnh hơn `F` 1 ảnh: `18/55` vs `17/55`, CER trên 32 ảnh đủ nhãn giảm từ `22,51%` xuống `19,93%`).

---

## 4. Biên bản kiểm định chéo độc lập (5/5 hạng mục PASS 100%)

Toàn bộ kết quả trên đã được kiểm định độc lập bằng mã kiểm tra riêng và đối chiếu trực tiếp trên tệp ảnh:
1. **Bảo toàn dữ liệu gốc & kết quả cũ (`PASS`)**: Đối chiếu snapshot toàn bộ `data/` (`11.018` tệp), `out_20261116/` (`6` tệp), `out_20261116_v2/` (`10` tệp), `work_v2/` (`26` tệp), `artifacts/ai-hard-find-20261116/` (`14.867` tệp), `artifacts/test-holdout-results/` (`10` tệp) và `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` (`7.641` tệp) xác nhận `0` byte và `0` dấu thời gian sửa đổi nào bị thay đổi.
2. **Kiểm định trực quan Mục 1 (`PASS`)**: Xem trực tiếp ảnh gốc `640×640` của cả 4 ca giữ/sửa (`2xemay1800` `59-N1 875.15`, `2xemay1895` `60-B8 164.55`, `2xemay2342` `86-B6 218.90`, `ndata193` `99-MĐ6 057.27`) và các ca loại (`ndata460`, v.v.); xác nhận 6 ca mờ/che khuất đã chuyển hết sang `labels_rejected.tsv`, không còn nhãn đoán trong `labels_vn_clean.tsv`, và mọi quyết định duyệt mới đều mang `source = AI_visual_review`, `human_confirmed = false`.
3. **Kiểm định toàn vẹn & chống rò rỉ `split_vehicle` Mục 2 (`PASS`)**: Đọc độc lập 3 bảng xác nhận `2850 + 923 + 46 == 3819`, `0` ảnh trùng lặp, `100%` ảnh `split_gốc == "test"` có `split_vehicle == "test"`, và giao tập `train ∩ valid`, `train ∩ test`, `valid ∩ test` bằng **`0 / 0 / 0`** tuyệt đối cho cả `text_ascii`, `text_vn`, `vehicle_group_id` và `dup_group_id`.
4. **Kiểm định chữ `Đ` vs `D` & `plate_chars_v3.py` Mục 3 (`PASS`)**: Xác nhận 100% `text_vn` thuộc tập 34 ký tự PARSeq NFC `[0-9A-ZĐ]+`, `text_ascii` thuộc `[0-9A-Z]+`, kiểm mẫu trực tiếp trên ảnh gốc cho cả nhóm `has_eth=1` (`29-MĐ2 113.75`, `29-MĐ1 504.66`, `23-MĐ1 016.09`, `29-MĐ1 354.05`, `14-MĐ1 048.80`) và `has_eth=0` (`92-D1 427.05`, `59-D1 627.87`, `47-D1 172.37`) đều khớp thực tế; chạy lại độc lập `plate_chars_v3.py` trên 3.819 nhãn gốc cứu đủ `19/19` biển VN 2 dòng nghiêng và hỏng `0/18` biển châu Âu 1 dòng nghiêng.
5. **Kiểm định độc lập Mục 4A & 4B (`PASS`)**: Mở kiểm tra kích thước thực của toàn bộ `600` tệp `.png` trong `synthetic-stress-20261118` (`01_small_36px` đúng `36 px`, `02_small_28px` đúng `28 px`, không upscale giả, tách biệt hoàn toàn khỏi `ai-hard-find-20261116`); tính lại từ đầu khoảng cách Levenshtein, `Exact Match` và `CER` trên toàn bộ `1.745` dòng dự đoán của 4 tệp `predictions_*.tsv`, khớp chính xác **280/280 dòng (`100,000000%`)** trong `metrics_summary.tsv` và `report.md`.

---

## 5. Phân tách rõ: Kết quả đã đo, Giới hạn chưa kiểm thủ công & Đề xuất

### 5.1. Giới hạn và các mục chưa kiểm thủ công (bắt buộc lưu ý khi trích dẫn)
1. **Trạng thái nhãn `human_confirmed = false` (chưa kiểm thủ công)**: Toàn bộ `2.850` dòng trong `out_20261118_v3/labels_vn_clean.tsv` (và `600` mẫu kế thừa trong `synthetic-stress-20261118`) đều mang `human_confirmed = false`. Khi đưa số liệu của bộ dữ liệu phụ trợ này vào văn bản khóa luận chính thức, bắt buộc ghi rõ đây là bộ dữ liệu đối chiếu ngoài có nhãn **"chưa kiểm thủ công"** (tuân thủ Quy tắc 7 & 8 của `AGENTS.md`: không viết "AI hỗ trợ" trong văn bản khóa luận, không coi nhãn chưa kiểm thủ công ngang hàng tập test chuẩn).
2. **Nhiễu nhãn hộp ký tự gốc Roboflow còn sót (~2–3%) trong nhóm `auto_strict` chưa duyệt mắt hết**: Trong `2.644` dòng `auto_strict` thừa hưởng trực tiếp chuỗi hộp ký tự Roboflow (và ở các ký tự ngoài vị trí `D`/`Đ` của một vài ảnh kế thừa từ `auto_strict`, ví dụ `train/ndata431` `36-MĐ1 355.20` bong sơn số `1`, `train/ndata626` `17-MĐ7 ?27.58` lóa số đầu dòng 2, `valid/ndata404` `23MB102605`, `test/2xemay1189` `59T12219`), ước tính vẫn tồn tại ~2–3% nhiễu nhãn gốc như đã đo qua mẫu 220 ảnh ở bản `v2` (`6/220 = 2,73%`). Vì tuân thủ nghiêm quy tắc khóa `test` sau 1 lần chạy, các nhãn này không chỉnh sửa hồi tố sau khi chấm.
3. **Đặc trưng ảnh nguồn `plate-ocr.v1i.yolov11` & phạm vi dùng `T3`**: Ảnh nguồn đã bị Roboflow chuyển xám và kéo vuông từ trước nên thiếu thông tin màu nền biển số (vàng/xanh/trắng); mô hình `T3` có chứa dữ liệu mở rộng chưa xác minh đầy đủ giấy phép nên chỉ dùng để phân tích nội bộ, **mô hình chính báo cáo trong khóa luận vẫn là `F`** (trên tập test chính `654` crop khóa ngày `2026-11-10` đạt `509/654 = 77,83%`, CER `7,49%`).

### 5.2. Đề xuất bước tiếp theo (chưa chạy — chờ sinh viên/GVHD quyết định)
- **Đề xuất 1 (phục vụ viết Chương 4 khóa luận)**: Sử dụng bảng đường cong suy giảm trên `synthetic-stress-20261118` song song với `confirmed55` trong phần *Phân tích giới hạn hệ thống (Ablation / Stress Analysis)* để chứng minh định lượng hai ngưỡng vật lý của pipeline `CC-DBSCAN + PARSeq-Ti`: ngưỡng độ phân giải `width < 36 px` (đặc biệt biển 1 dòng chiều cao `< 10 px`) và ngưỡng góc nghiêng `>= 20°` vượt trần `CC-DBSCAN` (`14°`), kèm minh chứng hướng khắc phục bằng biến đổi phối cảnh 3D (`T1`: `+14` điểm % trên tầng nghiêng).
- **Đề xuất 2 (nếu muốn nâng cấp thành tập chuẩn có kiểm chứng người)**: Chỉ cần sinh viên kiểm tra thủ công bằng mắt `163` ảnh của `split_vehicle == "test"` (hoặc `100` ảnh gốc của `00_clean_ref`) trước khi trích dẫn như tập kiểm định phụ đã xác nhận thủ công (`human_confirmed = true`).
