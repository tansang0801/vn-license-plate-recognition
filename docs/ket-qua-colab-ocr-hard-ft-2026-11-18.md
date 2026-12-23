# Kết quả Thực nghiệm Huấn luyện Đa Seed `OCR-HARD-FT-20261118-001` trên Google Colab (`T1` vs `T4` và Đối chứng Nhân tố `F`–`T4`)

<!-- NGUON:
  - Notebook thực thi gốc: artifacts/colab-experiments/OCR-HARD-FT-20261118-001/colab_ocr_hard_finetune_20261118.ipynb (SHA-256: bdb465f94a64b04301a7b0c0b77d919e530efdf734d0cc6c6a4e7f897ee53300)
  - Bảng trích xuất tự động (không thực thi mã): artifacts/colab-experiments/OCR-HARD-FT-20261118-001/{evidence_summary.json, epoch_history.csv, metrics_from_output.csv, diagnostic_eval_from_output.csv, seed_stability_from_output.csv, seed_stability_summary_from_output.csv, ensemble_val_real_width_from_output.csv}
  - Script trích xuất & tự kiểm assert: scripts/extract_ocr_hard_ft_colab_20261118.py
-->

Tài liệu này trình bày toàn bộ bằng chứng đo được, phân tích đối chứng nhân tố đa seed (`F`, `T0`, `T1`, `T2`, `T3`, `T4`), kiểm định khoảng giá trị không chồng lấn (`non-overlapping intervals`), giới hạn phương pháp và quy trình tích hợp checkpoint từ lượt huấn luyện **`OCR-HARD-FT-20261118-001`** ngày **18/11/2026** trên Google Colab GPU `NVIDIA L4`. Tài liệu được biên soạn theo chuẩn trích dẫn trực tiếp cho **Chương 4** của khóa luận (`docs/tieu-luan/quy-tac-viet-bao-cao.md`).

---

## 1. Truy xuất Nguồn gốc Bằng chứng, Môi trường & Tài nguyên Huấn luyện

### 1.1. Phạm vi bằng chứng lưu trữ cục bộ và trên Google Drive
- **Bản sao nguyên vẹn notebook đã chạy**: [colab_ocr_hard_finetune_20261118.ipynb](file:///D:/ChatGPT/TLCN-KLTN/artifacts/colab-experiments/OCR-HARD-FT-20261118-001/colab_ocr_hard_finetune_20261118.ipynb) (`4.102.866` bytes, `42` cells, `0` lỗi thực thi; `SHA-256 = bdb465f94a64b04301a7b0c0b77d919e530efdf734d0cc6c6a4e7f897ee53300`, khớp tuyệt đối tệp gốc tải về từ Colab).
- **Bản chất các tệp CSV/JSON cục bộ**: Toàn bộ bảng số liệu và 4 ảnh PNG trong [OCR-HARD-FT-20261118-001](file:///D:/ChatGPT/TLCN-KLTN/artifacts/colab-experiments/OCR-HARD-FT-20261118-001/) là dữ liệu dẫn xuất (`derivative`) được trích xuất tự động từ JSON `stdout`/`display_data` của notebook bằng [extract_ocr_hard_ft_colab_20261118.py](file:///D:/ChatGPT/TLCN-KLTN/scripts/extract_ocr_hard_ft_colab_20261118.py) (không chạy lại mô hình cục bộ).
- **Trọng số `.pt` trên Google Drive**: Các tệp checkpoint (`best.pt`, `<arm>/best_tilt_candidate.pt`, `<arm>/best_eligible.pt`, `<arm>/last.pt`) và `summary.json` đã được xuất kèm kiểm tra khớp `SHA-256` tại `/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-20261118-001` (Mục 18 của notebook); hiện chưa tải tệp `.pt` của `T4` về ổ đĩa cục bộ.
- **Tập kiểm tra chính khóa cứng**: `TEST_LOCKED = True` (`test = 0` ảnh được stage); tập test chính của khóa luận (`654` crop `archive8` đã chạy một lần ngày `10/11/2026`) hoàn toàn không được đụng tới.

### 1.2. Cấu hình môi trường, dữ liệu đầu vào & cổng chống rò rỉ trên Colab

| Hạng mục | Giá trị xác nhận từ `stdout` phiên chạy |
|---|---|
| Mã lượt chạy (`RUN_ID`) | `OCR-HARD-FT-20261118-001` |
| Phần cứng & Phần mềm | GPU `NVIDIA L4` · Python `3.12.13` · PyTorch `2.11.0+cu128` · OpenCV `4.13.0` · `scikit-learn = True` |
| Mã nguồn PARSeq & Repack | PARSeq commit `1902db043c02` · Bảng 34 ký tự NFC (`Đ ≠ D`) · `RepackConfig()` chuẩn |
| Checkpoint khởi tạo (`F`) | `SHA-256 = 6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea` (tái lập đúng `523/646`, `333` edit trên `val_real` và `192/646`, `1.921` edit trên `val_tilt`) |
| Gói `archive8` gốc | `ocr_train_validation.zip` (`SHA-256 = 9c90890c…c77d`, manifest `6d9527ad…f2d7`): `5.211` train thật (bỏ `4.252` ảnh tổng hợp cũ), `646` validation (`5.254` ký tự), `0` test |
| Gói bổ sung sạch (`extra_train`) | `ocr_extra_train_clean_20261118.zip` (`SHA-256 = e07248bf…d9a8`): **`939` ảnh** (`851` `v3_deleak` + `88` `ai_collected_clean`; `26` nhãn đã xác nhận thủ công, **`913` nhãn đề xuất, chưa kiểm thủ công**; `82` ảnh có `Đ`; `100%` giấy phép mở `CC BY`/`CC BY-SA`/`MIT`/`Apache`/`Public domain`, `0` ảnh `maitam`) |
| Cổng chống rò rỉ lúc chạy | `nfc_overlap = 0`, `ascii_overlap = 0`, `sha256_overlap = 0` giữa `939` ảnh `extra_train` và `646` ảnh `val_real` (cộng với kiểm định `0%` trùng trên `12.679` ảnh ở Giai đoạn 2) |
| Gói chẩn đoán chỉ-đọc (`eval_pack`) | `ocr_eval_pack_20261118.zip` (`SHA-256 = 2e861190…80279`): `synthetic_stress_600` (`600` ảnh), `confirmed55` (`55` ảnh), `v3_valid_deleak` (`221` ảnh) — **chỉ đọc sau huấn luyện, không tham gia chọn `best.pt`** |
| Nhánh & Seed huấn luyện | `RUN_ARMS = ('T1', 'T4')`, 3 seed mỗi nhánh (`20261006`, `20261007`, `20261008`), tổng cộng **6 lượt train × 8 epoch = 48 epoch** |
| Siêu tham số tối ưu hóa | AdamW (`lr = 2e-5`, `weight_decay = 0,01`), CosineAnnealingLR (`T_max = 8`), `batch_size = 32`, AMP bật, `NUM_WORKERS = 0` |
| Tài nguyên đo ở Smoke & Pilot (`T4`) | Smoke: `loss = 1,6423`, `grad_norm = 14,6084` · Pilot 100 step: `0,2080` giây/step (`data_wait = 54,33%`), **VRAM đỉnh `1,36 GB`** (`1,3566 GB`); thời gian thực chạy mỗi epoch: `T1` = **`34` giây/epoch** (`163` step), `T4` = **`40–48` giây/epoch** (`193` step, trung bình `43,2` giây/epoch); tổng thời gian 48 epoch = **`1.852` giây (`30,87` phút)** |
| Ghi chú cảnh báo `stderr` | Có `17.302` dòng `FutureWarning` do cú pháp `torch.cuda.amp.GradScaler`/`autocast` trên PyTorch `2.11` (`0` ngoại lệ hay lỗi số học; toàn bộ 48 epoch hữu hạn bình thường) |

---

## 2. Phân tích Đối chứng Nhân tố Đầy đủ (`F` vs `T0` vs `T1` vs `T2` vs `T3` vs `T4`)

Mục 19 của notebook quét toàn bộ các lượt chạy `OCR-TILT3D-*` và `OCR-HARD-FT-*` trên Google Drive ở **cùng epoch 8 cuối cùng** (nhằm loại bỏ thiên lệch chọn epoch đỉnh trên tập validation), kết hợp với bảng cổng chọn checkpoint ở Mục 16 và bảng phân rã lỗi theo chiều rộng `< 45 px` ở Mục 20. Sáu cấu hình tạo thành một thiết kế thực nghiệm đối chứng nhân tố hoàn chỉnh:

- **`F` *(mốc cơ sở)***: PARSeq-Ti + CC-DBSCAN huấn luyện trên `5.211` crop thật `archive8`, không biến đổi phối cảnh 3D, không giảm phân giải.
- **`T0` *(đối chứng huấn luyện thêm)***: Khởi tạo từ `F`, train thêm `8` epoch chỉ với biến đổi quang độ nhẹ trên ảnh đã cache repack — kiểm tra xem việc train thêm bước tối ưu có tự làm giảm lỗi hay không.
- **`T1` *(nhân tố 1: biến đổi phối cảnh 3D)***: Khởi tạo từ `F`, thêm `3D perspective warp` (`geo_p = 0,5`, `yaw ±45°`, `pitch ±35°`, `roll ±30°`, `motion_blur_p = 0,2`) + chạy lại `CC-DBSCAN repack` trực tuyến trên `5.211` ảnh `archive8`.
- **`T2` *(nhân tố 1 + 2: phối cảnh 3D + giảm phân giải)***: `T1` cộng thêm `lowres_downscale` (`lowres_p = 0,35`, thu nhỏ chiều rộng về `16–48 px`, trung vị đo được `26 px`) trên tập `5.211` ảnh gốc, chưa mở rộng dữ liệu.
- **`T3` *(nhân tố 1 + dữ liệu phụ cũ)***: `T1` cộng thêm `207` ảnh bổ sung thử nghiệm ngày 15/11 (`OCR-TILT3D-20261115-T3-001`), **không** có `lowres_downscale` (lưu ý gói `207` ảnh cũ có `94` ảnh nguồn `maitam` chưa rõ giấy phép nên chỉ dùng để đối chiếu kỹ thuật nội bộ).
- **`T4` *(nhánh đề xuất đầy đủ: phối cảnh 3D + giảm phân giải + 939 ảnh sạch)***: Khởi tạo từ `F`, kết hợp đồng thời `3D perspective warp` + `lowres_downscale (16–48 px, p = 0,35)` + gói `939` ảnh bổ sung sạch giấy phép, `0%` rò rỉ (`tổng pool = 6.150` ảnh/epoch, trung bình `1.802` mẫu thu nhỏ/epoch).

### 2.1. Bảng đối chứng đa seed tại Epoch 8 cố định (`val_real` & `val_tilt`, `646` ảnh / `5.254` ký tự)

Bảng: Đối chứng nhân tố các nhánh `F` và `T0`–`T4` tại epoch 8 cố định qua các seed ngẫu nhiên
| Nhánh | Dữ liệu train | Warp 3D | Lowres `16–48 px` | Số seed (`n`) | `val_real` Đúng TB `[min..max]` | `val_real` Edit TB ± SD `[min..max]` | `val_real` CER TB (%) | `val_tilt` Đúng TB `[min..max]` | `val_tilt` Edit TB ± SD `[min..max]` |
|---|---|---|---|---:|---|---|---|---|---|
| `F` *(gốc)* | `5.211` | Không | Không | — | 523 `[523..523]` | 333 `[333..333]` | 6,338% | 192 `[192..192]` | 1.921 `[1.921..1.921]` |
| `T0` | `5.211` | Không | Không | 1 | 519,0 `[519..519]` | 333,0 ± 0,00 `[333..333]` | 6,338% | 197,0 `[197..197]` | 1.905,0 ± 0,00 `[1.905..1.905]` |
| `T1` *(gộp mọi phiên)* | `5.211` | Có | Không | 8 | 531,5 `[528..535]` | 319,5 ± 1,69 `[316..322]` | 6,081% | 231,9 `[230..233]` | 1.669,0 ± 5,90 `[1.663..1.677]` |
| `T1` *(cùng phiên 18/11)* | `5.211` | Có | Không | 3 | 531,7 `[530..535]` | 319,7 ± 0,58 `[319..320]` | 6,084% | 231,0 `[230..233]` | 1.671,3 ± 6,43 `[1.664..1.676]` |
| `T2` | `5.211` | Có | Có | 2 | 531,5 `[530..533]` | 316,5 ± 9,19 `[310..323]` | 6,024% | 231,0 `[228..234]` | 1.655,0 ± 7,07 `[1.650..1.660]` |
| `T3` *(gói 207 cũ)* | `5.211 + 207` | Có | Không | 3 | **532,3** `[529..536]` | 319,7 ± 3,21 `[316..322]` | 6,084% | 233,0 `[232..235]` | 1.654,7 ± 6,81 `[1.647..1.660]` |
| **`T4` *(đề xuất, gói 939 sạch)*** | **`5.211 + 939`** | **Có** | **Có** | **3** | 531,3 `[530..533]` | **310,7 ± 0,58 `[310..311]`** | **5,913%** | **233,7** `[232..237]` | **1.625,0 ± 7,00 `[1.620..1.633]`** |
> Nguồn: `seed_stability_from_output.csv` và `seed_stability_summary_from_output.csv` (`OCR-HARD-FT-20261118-001` Mục 19). `val_tilt` là tập tổng hợp phối cảnh 3D từ `646` ảnh validation, không phải ảnh chụp nghiêng thực tế. Nhánh `T3` thuộc lượt `OCR-TILT3D-20261115-T3-001` trên Drive (chứa nguồn chưa rõ giấy phép, chỉ dùng đối chiếu nội bộ). Trong gói `939` ảnh của `T4`, có `913` nhãn đề xuất, chưa kiểm thủ công và `26` nhãn đã xác nhận thủ công.

### 2.2. Kết quả từng seed của `T1` và `T4` tại Cổng chọn `best.pt` (Mục 16 & Mục 20)

Ở cả 6 lượt huấn luyện trong phiên `OCR-HARD-FT-20261118-001`, hai tiêu chí `best_tilt_candidate.pt` (edit thấp nhất trên `val_tilt`) và `best_eligible.pt` (thỏa đồng thời `val_real exact >= 523`, `val_real edit <= 333` và `val_tilt edit < 1.921`) đều hội tụ về **cùng một checkpoint** cho mỗi seed:

Bảng: Kết quả chi tiết 3 seed của `T1` và `T4` tại cổng chọn checkpoint và phân rã lỗi theo chiều rộng crop trên `val_real`
| Mô hình / Seed | Epoch đạt đỉnh | `val_real` Đúng / 646 (Acc %) | `val_real` Tổng Edit (CER %) | Edit nhóm `< 45 px` (`n = 298`) | Edit nhóm `>= 45 px` (`n = 348`) | `val_tilt` Đúng / 646 (Acc %) | `val_tilt` Tổng Edit (CER %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F` *(mốc cơ sở)* | 8 | 523 (80,96%) | 333 (6,338%) | 259 *(172 + 87)* | 74 | 192 (29,72%) | 1.921 (36,563%) |
| `T1` — `seed 20261006` | 6 | 530 (82,04%) | 318 (6,053%) | 249 | 69 | 231 (35,76%) | 1.664 (31,671%) |
| `T1` — `seed 20261007` | 7 | **535 (82,82%)** | 321 (6,110%) | 248 | 73 | 233 (36,07%) | 1.663 (31,652%) |
| `T1` — `seed 20261008` | 7 | 530 (82,04%) | 321 (6,110%) | 250 | 71 | 231 (35,76%) | 1.674 (31,861%) |
| **`T4` — `seed 20261006` *(chọn `best.pt`)*** | **8** | 530 (82,04%) | **310 (5,900%)** | **240** | 70 | 232 (35,91%) | **1.620 (30,834%)** |
| `T4` — `seed 20261007` | 8 | 531 (82,20%) | 311 (5,919%) | 244 | **67** | **237 (36,69%)** | 1.633 (31,081%) |
| `T4` — `seed 20261008` | 8 | 533 (82,51%) | 311 (5,919%) | 243 | 68 | 232 (35,91%) | 1.622 (30,872%) |
| *Ensemble 6 model (`T1+T4` × 3 seed)* | — | 531 (82,20%) | 333 (6,338%) | 264 | 69 | — | — |
> Nguồn: `metrics_from_output.csv`, `epoch_history.csv` và `ensemble_val_real_width_from_output.csv` (`OCR-HARD-FT-20261118-001` Mục 16, 18, 20); số `259` edit `< 45 px` của `F` đối chiếu từ mục `PHAN-TICH-LOI-F-THEO-DO-RONG` trong `docs/nhat-ky-thuc-nghiem-colab.md`. Cổng tự động chọn `T4/best_tilt_candidate.pt` (`seed 20261006`, epoch 8) làm `best.pt` chỉ dựa trên `val_real` + `val_tilt`.

**Giải thích cơ chế nhân quả từ bảng đối chứng `F` → `T4`:**
1. **`T0` bác bỏ giả thuyết "chỉ cần train thêm epoch"**: Train thêm 8 epoch không có biến đổi hình học giữ nguyên `333` edit trên `val_real` (`519/646` đúng, giảm 4 biển so với `F`).
2. **`T1` giải quyết tốt biến dạng phối cảnh 3D nhưng bão hòa ở crop nhỏ**: Thêm warp 3D giúp giảm ~`250` edit trên `val_tilt` (`1.921 -> 1.663–1.677`) và giảm ~`13` edit trên `val_real` (`333 -> 318–321`), song lỗi ở nhóm chiều rộng `< 45 px` vẫn đứng ở `248–250` edit.
3. **Tính hiệp đồng (`synergy`) giữa `lowres_downscale` và `939` ảnh `extra_train_clean` ở `T4`**:
   - Khi chỉ bật `lowres_downscale` trên `5.211` ảnh gốc (`T2`), kết quả giữa hai seed dao động rất mạnh (`310` vs `323` edit, độ lệch chuẩn `9,19`).
   - Khi chỉ thêm dữ liệu mà không có `lowres_downscale` (`T3`), lỗi `val_real` giữ nguyên ở `316–322` edit (trùng khít khoảng của `T1`).
   - Chỉ khi kết hợp **đồng thời** `939` ảnh sạch đa dạng mẫu ký tự với `lowres_downscale (16–48 px)` ở **`T4`**, cả 3 seed đều hội tụ cực kỳ ổn định tại **`310–311` edit (`SD = 0,58`)**, giảm **`22–23` lỗi ký tự so với `F`** và giảm **`8–10` lỗi ký tự so với `T1` cùng seed**. Đặc biệt, phân rã theo độ rộng ở Mục 20 chứng minh phần giảm lỗi này đến trực tiếp từ **nhóm biển nhỏ `< 45 px`** (`259` ở `F` → `248–250` ở `T1` → **`240–244` ở `T4`**).
4. **Xác nhận lại phản chứng về Ensemble trung bình softmax (Mục 20)**: Giống kết quả `OCR-ENSEMBLE-A1` ngày 13/11, việc lấy trung bình xác suất softmax của 6 checkpoint giải mã tự hồi quy (`T1+T4` × 3 seed) làm tăng vọt lỗi lên `333` edit (`264` edit ở `< 45 px`), kém hơn mọi mô hình đơn lẻ. Do đó sử dụng một checkpoint đơn `T4` vừa chính xác hơn vừa không tốn chi phí suy luận gấp 6 lần.

---

## 3. Kiểm định Khoảng Không Chồng lấn (`Non-Overlapping Intervals`) & Đánh giá Chẩn đoán `eval_pack`

### 3.1. Bảng kiểm tra khoảng giá trị `[min..max]` qua các seed giữa `T4` và `T1` / `T3`

Để đảm bảo mức cải thiện của `T4` vượt hẳn nhiễu ngẫu nhiên giữa các seed chứ không dựa vào một seed may mắn, bảng dưới đối chiếu trực tiếp khoảng `[min..max]` của 3 seed `T4` với `F`, `T1` và `T3` trên cả 4 nhóm thước đo:

Bảng: Kiểm định khoảng giá trị đa seed `[min..max]` của `T4` so với `F`, `T1` và `T3`
| Thước đo đánh giá | Tập dữ liệu | Mốc `F` | Khoảng `T1` | Khoảng `T3` *(nội bộ)* | Khoảng `T4` (`3` seed) | Tách biệt không chồng lấn (`T4` vs `T1`/`T3`)? |
|---|---|---:|---|---|---|---|
| **`val_real` Edit** *(epoch 8)* | `archive8` val (`646` ảnh) | 333 | `[319..320]` *(3 seed)* / `[316..322]` *(8 seed)* | `[316..322]` *(3 seed)* | **`[310..311]`** | **CÓ (tách biệt hoàn toàn)** |
| **`val_real` Edit `< 45 px`** *(best ckpt)* | `archive8` val nhỏ (`298` ảnh) | 259 | `[248..250]` *(3 seed)* | — | **`[240..244]`** | **CÓ (tách biệt hoàn toàn vs `F` & `T1`)** |
| **`val_tilt` Edit** *(epoch 8)* | Tổng hợp 3D (`646` ảnh) | 1.921 | `[1.663..1.677]` *(8 seed)* | `[1.647..1.660]` *(3 seed)* | **`[1.620..1.633]`** | **CÓ (tách biệt hoàn toàn)** |
| **`synthetic_stress_600` Đúng** | `6` tiers × `100` xe (`600` ảnh) | 478 | `[498..499]` *(3 seed)* | `500` *(1 seed GĐ 1)* | **`[507..508]`** | **CÓ (`+8..+10` biển đúng so với `T1`)** |
| **`synthetic_stress_600` Edit** | `6` tiers × `100` xe (`5.220` ký tự) | 234 | `[190..194]` *(3 seed)* | `186` *(1 seed GĐ 1)* | **`[178..183]`** | **CÓ (tách biệt hoàn toàn)** |
| **`confirmed55` `full_32` Edit (CER)** | `32` ảnh khó thật đủ nhãn (`271` ký tự) | 61 (22,51%) | `[54..54]` (19,93%, *3 seed*) | `52` (19,19%, *1 seed*) | **`[50..52]` (18,45%–19,19%)** | **CÓ vs `F` & `T1`** *(chạm cận dưới `52` của `T3`)* |
| **`confirmed55` `all_55` Khớp `?`** | `55` ảnh khó thật (gồm `23` ảnh có `?`) | 17 (30,91%) | `[17..18]` *(3 seed)* | `17` *(1 seed)* | `[17..18]` *(selected: `18`)* | **KHÔNG (chồng lấn hoàn toàn)** |
> Nguồn: `evidence_summary.json` (`non_overlapping_interval_checks`), `diagnostic_eval_from_output.csv` (`OCR-HARD-FT-20261118-001`) và `artifacts/ocr-eval-20261118/metrics_summary.tsv` (số đo 1 seed của `T3` ở Giai đoạn 1).

### 3.2. Đường cong suy giảm trên `synthetic_stress_600`, `confirmed55` và `v3_valid_deleak` (Mục 17 — Độc lập với chọn `best.pt`)

Bảng: Kết quả chẩn đoán mở rộng trên `eval_pack` (trung bình và khoảng `[min..max]` qua 3 seed của `T1` và `T4` so với `F` và `selected/best`)
| Bộ chẩn đoán / Tầng độ khó | Quy mô | `F` Đúng (Acc %) / Edit (CER %) | `T1` (`3` seed `[min..max]`) Đúng / Edit | `T4` (`3` seed `[min..max]`) Đúng / Edit | `selected/best` (`T4` s006) Acc / CER |
|---|---:|---|---|---|---|
| `00_clean_ref` *(đối chứng sạch)* | 100 (870 kt) | 92 (92,00%) / 17 (1,95%) | `[92..92]` / `[14..15]` | `[92..92]` / `[15..15]` | 92,00% / 1,72% (15) |
| **`01_small_36px`** *(rộng `36 px`)* | 100 (870 kt) | 79 (79,00%) / 37 (4,25%) | `[83..84]` / `[28..33]` | **`[86..86]` / `[25..26]`** | **86,00% / 2,99% (26)** |
| **`02_small_28px`** *(rộng `28 px`)* | 100 (870 kt) | 68 (68,00%) / 66 (7,59%) | `[69..70]` / `[52..54]` | **`[72..73]` / `[49..50]`** | **72,00% / 5,75% (50)** |
| **`03_tilt_25deg`** *(nghiêng `22°–28°`)* | 100 (870 kt) | 59 (59,00%) / 78 (8,97%) | `[73..74]` / `[57..58]` | **`[76..77]` / `[52..58]`** | **77,00% / 5,98% (52)** |
| **`04_blur_lowlight`** *(nhòe + tối)* | 100 (870 kt) | 89 (89,00%) / 19 (2,18%) | `[88..89]` / `[18..19]` | **`[90..90]` / `[17..17]`** | **90,00% / 1,95% (17)** |
| `05_weather_dirt` *(mưa + bẩn + lóa)* | 100 (870 kt) | 91 (91,00%) / 17 (1,95%) | `[91..91]` / `[17..18]` | `[91..91]` / `[18..18]` | 91,00% / 2,07% (18) |
| **Tổng `synthetic_stress_600`** | **600 (5.220 kt)** | **478 (79,67%) / 234 (4,48%)** | **`[498..499]` / `[190..194]`** | **`[507..508]` / `[178..183]`** | **84,67% / 3,41% (178)** |
| `confirmed55` — `all_55_wildcard` | 55 ảnh thật | 17/55 (30,91%) | `[17..18]` / 55 | `[17..18]` / 55 | 32,73% (18/55) |
| **`confirmed55` — `full_32_cer`** | **32 (271 kt)** | **12 (37,50%) / 61 (22,51%)** | **`[12..13]` / `[54..54]`** | **`[13..13]` / `[50..52]`** | **40,62% / 18,45% (50)** |
| `v3_valid_deleak` — `all` | 221 (1.915 kt) | 204 (92,31%) / 25 (1,31%) | `[204..205]` / `[24..25]` | `[205..205]` / `[22..24]` | 92,76% / 1,25% (24) |
| `v3_valid_deleak` — `has_eth=1` (`Đ`) | 24 (240 kt) | 22 (91,67%) / 2 (0,83%) | `[22..22]` / `[2..2]` | `[22..22]` / `[2..2]` | 91,67% / 0,83% (2) |
> Nguồn: `diagnostic_eval_from_output.csv` (`OCR-HARD-FT-20261118-001` Mục 17). Các tập `synthetic_stress_600` và `v3_valid_deleak` dẫn xuất từ nhãn có trạng thái chưa kiểm thủ công toàn bộ; `confirmed55` là 55 crop đường phố thực tế đã được xác nhận thủ công.

**Nhận định khoa học trên các tập chẩn đoán độc lập:**
- **Không đánh đổi độ chính xác trên biển sạch**: Trên `00_clean_ref` (`92/100`), `05_weather_dirt` (`91/100`) và `v3_valid_deleak` (`205/221 = 92,76%`, bảo toàn nguyên vẹn khả năng nhận diện chữ `Đ` `22/24 = 91,67%`), `T4` hoàn toàn không bị suy giảm trên ảnh rõ nét.
- **Cải thiện đồng loạt trên cả độ phân giải thấp lẫn góc nghiêng lớn**: So với `F`, checkpoint `selected/best` (`T4` seed `20261006`) tăng **`+7,00` điểm %** ở `36 px` (`79% -> 86%`), **`+4,00` điểm %** ở `28 px` (`68% -> 72%`, giảm `16` edit), và **`+18,00` điểm %** ở góc nghiêng `22°–28°` (`59% -> 77%`, giảm `26` edit), nâng tổng số ảnh đọc đúng trên `600` ảnh stress-test từ `478` lên **`508/600` (`84,67%`, CER giảm từ `4,48%` xuống `3,41%`)**.
- **Ý nghĩa và giới hạn thực tế trên `confirmed55`**: Trên `32` ảnh đường phố thực tế có nhãn đầy đủ (`271` ký tự), `T4` giảm CER một cách nhất quán từ `22,51%` (`61` edit ở `F`) và `19,93%` (`54` edit ở `T1`) xuống **`18,45%–19,19%` (`50–52` edit)**. Tuy nhiên, xét khớp toàn chuỗi trên cả `55` ảnh (`18/55` so với `17/55` của `F`), mức chênh chỉ `1` biển và chồng lấn với `T1` (`[17..18]`). Điều này phản ánh trung thực giới hạn thông tin vật lý trên các khung hình video nén H.264 độ phân giải cực thấp (`< 35 px` kèm nhòe chuyển động mạnh, nơi `23/55` ảnh mắt thường cũng không đọc hết được ký tự).

---

## 4. Đoạn Văn Mẫu Sẵn sàng Trích dẫn cho Chương 4 Khóa luận

*(Đoạn dưới đây tuân thủ nghiêm ngặt `docs/tieu-luan/quy-tac-viet-bao-cao.md`: không nhắc công cụ tự động, ghi rõ trạng thái "nhãn đề xuất, chưa kiểm thủ công", giữ nguyên mốc test khóa của mô hình chính `F` và trình bày `T4` như thực nghiệm cải tiến có đối chứng sau phân tích lỗi.)*

> Sau khi khóa kết quả đánh giá cuối cùng của mô hình chính `F` trên tập kiểm tra `archive8` (`509/654` biển đúng, tương đương `77,83%`, CER `7,49%`), đề tài thực hiện thêm thực nghiệm đối chứng nhân tố đa seed (`OCR-HARD-FT-20261118-001`) nhằm khắc phục hai nhóm lỗi lớn nhất đã xác định trên tập validation là biển số nghiêng phối cảnh lớn (`>= 20°`) và crop độ phân giải thấp (`< 45 px`). Từ trọng số khởi tạo `F`, hai nhánh được huấn luyện song song trong `8` epoch với ba hạt giống ngẫu nhiên độc lập (`20261006`, `20261007`, `20261008`) trên GPU `NVIDIA L4`: nhánh đối chứng `T1` chỉ bổ sung biến đổi phối cảnh 3D trên `5.211` ảnh train gốc, và nhánh đề xuất `T4` kết hợp đồng thời biến đổi phối cảnh 3D, phép giảm độ phân giải ngẫu nhiên về bề rộng `16–48 px` (`p = 0,35`), cùng `939` ảnh biển số Việt Nam bổ sung có giấy phép mở và đã lọc loại bỏ hoàn toàn trùng lặp chuỗi cũng như hình ảnh với toàn bộ `archive8` và các tập đánh giá (trong `939` ảnh này có `26` nhãn đã xác nhận thủ công và `913` nhãn đề xuất, chưa kiểm thủ công).
>
> Kết quả tại epoch 8 cố định cho thấy sự tách biệt khoảng giá trị không chồng lấn giữa ba seed của `T4` và `T1`: trên tập validation thật `val_real` (`646` ảnh, `5.254` ký tự), tổng khoảng cách chỉnh sửa của `T4` đạt `310–311` ký tự (trung bình `310,7 ± 0,58`, CER `5,91%`), thấp hơn hoàn toàn khoảng `319–320` ký tự của `T1` cùng phiên (`316–322` trên toàn bộ `8` seed) và mốc `333` ký tự của `F` (CER `6,34%`), trong đó riêng nhóm ảnh hẹp `< 45 px` giảm từ `259` lỗi ở `F` và `248–250` lỗi ở `T1` xuống còn `240–244` lỗi ở `T4`. Trên tập kiểm tra sức chịu đựng tổng hợp độc lập `600` ảnh (`6` tầng suy giảm, không tham gia chọn mô hình), `T4` đạt `507–508/600` biển đúng (`84,50%–84,67%`, CER `3,41%–3,51%`), vượt cả `F` (`478/600 = 79,67%`, CER `4,48%`) và `T1` (`498–499/600`, CER `3,64%–3,72%`), nổi bật ở tầng rộng `36 px` (`86,00%` so với `79,00%` của `F`) và tầng nghiêng `22°–28°` (`76,00%–77,00%` so với `59,00%` của `F`). Trên `32` crop đường phố thực tế đủ nhãn thuộc tập `confirmed55`, `T4` giảm CER từ `22,51%` (`61/271` ở `F`) và `19,93%` (`54/271` ở `T1`) xuống `18,45%–19,19%` (`50–52/271`), song tỷ lệ khớp toàn chuỗi trên toàn bộ `55` ảnh (`17–18/55`) vẫn chồng lấn với `T1` do giới hạn thông tin điểm ảnh ở các khung hình video nén độ phân giải rất thấp.

---

## 5. Giới hạn Phương pháp & Hướng dẫn Tích hợp `best.pt` vào Ứng dụng `D:\app`

### 5.1. Các giới hạn cần nêu rõ
1. **Không mở lại tập test chính 654 crop**: Do tập test `archive8` (`654` crop) đã được mở một lần duy nhất ngày `10/11/2026` cho mô hình `F`, tuyệt đối **không** chạy `T4` trên tập test khóa này để tránh thiên lệch chọn mô hình sau khi biết test. Trong khóa luận, `F` vẫn là mốc đánh giá cuối trên tập test khóa, còn `T4` được báo cáo trên `val_real` đa seed và các bộ stress-test độc lập.
2. **Trạng thái nhãn tập bổ sung**: `913/939` ảnh trong `ocr_extra_train_clean_20261118.zip` (cũng như nhãn gốc của `synthetic_stress_600` và `v3_valid_deleak`) là nhãn đề xuất, chưa kiểm thủ công từng ảnh 100%.
3. **Trọng số `.pt` hiện lưu trên Google Drive**: Các tệp `.pt` và `summary.json` gốc nằm tại `/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-20261118-001/`; kho mã cục bộ mới lưu bản sao `.ipynb` đã chạy và các bảng/hình trích xuất từ `stdout`.

### 5.2. Quy trình 4 bước nếu muốn tải `best.pt` (`T4`) từ Google Drive về tích hợp vào `D:\app`
*(Lưu ý: ứng dụng tại `D:\app` có cơ chế kiểm tra danh sách trắng mã băm `OCR_TRUSTED_REPACK_CHECKPOINTS` trong `D:\app\config.py` và `D:\app\core\checkpoint_loader.py`; nếu chỉ chép đè tệp `best.pt` mà chưa đăng ký mã `SHA-256`, ứng dụng sẽ từ chối nạp với mã lỗi `OCR_M2_CHECKPOINT_HASH_DRIFT`.)*

1. **Tải tệp và đối chiếu `SHA-256`**:
   - Tải hai tệp từ Google Drive `MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-20261118-001/`:
     * `best.pt` (bản sao của `T4/best_tilt_candidate.pt`, seed `20261006`, epoch `8`: `val_real 530/646, edit 310`, `val_tilt 232/646, edit 1620`).
     * `summary.json` (chứa trường `checkpoint_sha256["best.pt"]`).
   - Chạy lệnh kiểm tra băm trên Windows PowerShell:
     ```powershell
     Get-FileHash .\best.pt -Algorithm SHA256
     ```
     Đảm bảo chuỗi `Hash` (viết thường) khớp chính xác 100% với `checkpoint_sha256["best.pt"]` trong `summary.json`.
2. **Sao lưu mô hình `F` hiện tại trong `D:\app`**:
   - Sao lưu `D:\app\models\ocr\best.pt` (`SHA-256 = 6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`) sang `D:\app\models\ocr\best_F_20261103.pt.bak` trước khi chép `best.pt` mới vào `D:\app\models\ocr\best.pt` (hoặc giữ cả hai tệp và trỏ đường dẫn `ocr.checkpoint` trong `D:\app\app_config.json`).
3. **Đăng ký mã `SHA-256` mới vào `D:\app\config.py`**:
   - Mở `D:\app\config.py` (dòng `38–42`), thêm hằng `OCR_T4_HARD_CHECKPOINT_SHA256 = "<sha256_cua_best_pt_moi>"` và đưa hằng này vào tập `OCR_TRUSTED_REPACK_CHECKPOINTS` (vì `make_export_state` của notebook đã lưu đúng `schema = "parseq-repack-checkpoint/1"`, `RepackConfig()` chuẩn và `inference_config` chuẩn `[64, 192]`, `jpeg_cache_quality = 95`, bộ nạp `validate_checkpoint` sẽ thông qua ngay sau khi khớp hash).
4. **Chạy kiểm thử tự động và nạp lại trên giao diện**:
   - Chạy bộ test của ứng dụng (bỏ `tests/test_ui.py` nếu môi trường thiếu `protobuf`) để xác nhận worker OCR nạp thành công checkpoint mới, sau đó bấm **"Kiểm tra / nạp lại model"** trên giao diện Streamlit của `D:\app`.

---

## 6. Danh mục Biểu đồ & Bảng Dữ liệu Trích xuất tại `artifacts/colab-experiments/OCR-HARD-FT-20261118-001/`

- `colab_ocr_hard_finetune_20261118.ipynb` — Bản sao nguyên bản notebook đã chạy (`SHA-256 = bdb465f9…3300`).
- `evidence_summary.json` — Hồ sơ JSON tổng hợp cấu hình, môi trường, anti-leak gate, smoke, pilot, kiểm định khoảng không chồng lấn và kiểm toán `stderr`.
- `outputs.txt` — Toàn văn `stdout` và tóm tắt `stderr` của từng cell theo đúng thứ tự.
- `epoch_history.csv` — Lịch sử đầy đủ `48` epoch (`6` lượt chạy × `8` epoch).
- `metrics_from_output.csv` — Bảng `13` dòng cổng chọn `best.pt` (`val_real` + `val_tilt`).
- `diagnostic_eval_from_output.csv` — Bảng `182` dòng chẩn đoán mở rộng trên `synthetic_stress_600`, `confirmed55` và `v3_valid_deleak`.
- `seed_stability_from_output.csv` & `seed_stability_summary_from_output.csv` — Bảng `17` lượt chạy epoch 8 trên Drive và `20` dòng thống kê đa seed `T0`–`T4`.
- `ensemble_val_real_width_from_output.csv` — Bảng `7` dòng kiểm tra ensemble softmax và lỗi `< 45 px` trên `val_real`.
- `val_tilt_preview.png`, `preview_t4_augmentation.png`, `history_edit_by_epoch.png`, `t4_vs_f_cases.png` — Bốn hình ảnh minh họa và biểu đồ trích xuất nguyên gốc từ `display_data` của notebook.
