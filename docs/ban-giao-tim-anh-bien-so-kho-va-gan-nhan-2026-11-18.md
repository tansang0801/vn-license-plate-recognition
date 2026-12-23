# Bàn giao ngữ cảnh phiên `Tìm Ảnh Biển Số Khó` (2026-11-18)

Tài liệu này tóm tắt toàn bộ ngữ cảnh, quy tắc, kết quả đã đo và các đầu việc đang mở của phiên cũ `Tìm Ảnh Biển Số Khó` (`93f9bfcb-af84-4a5e-9a29-50538f0df32d`, ngày 16–17/11/2026, 1.039 bước — không mở lại phiên cũ vì DB nặng 143 MB gây lag giao diện).

---

## 1. Quy tắc bắt buộc của dự án (phải giữ nguyên ở phiên mới)

1. **Đọc `AGENTS.md` trước khi làm việc**. Trả lời bằng **tiếng Việt**.
2. **Không sửa/xóa/di chuyển dữ liệu gốc**:
   - `D:\ChatGPT\TLCN-KLTN\data\`, `D:\TLCN\`, `D:\Plate-Data-derived\`
   - `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` và `C:\Users\PC\Downloads\Viet Nam OCR plate.v1i.yolov11`
   - Các thư mục kết quả đã chốt: `char_yolo_to_text/out_20261116/`, `char_yolo_to_text/out_20261116_v2/`, `artifacts/ai-hard-find-20261116/` (nếu làm bản mới thì xuất ra thư mục hậu tố mới, không ghi đè khi chưa được yêu cầu).
3. **Tập test bị khóa**: không chạy lại test chính của đề tài, không tinh chỉnh theo test.
4. **Không train, không cài package mới, không tải dataset/model** nếu chưa hỏi trước.
5. **Không bịa số liệu, không đoán nhãn ký tự mờ**: tách rõ **đã đo** / **đề xuất** / **chưa kiểm**; nhãn do AI đọc phải ghi rõ `source = AI_visual_review`, `human_confirmed = false`.

---

## 2. Mảng việc 1 — Tập ảnh biển số khó để đánh giá OCR (`artifacts/ai-hard-find-20261116/`)

### 2.1. Những gì đã làm (đã đo trên đĩa)
- Đã thu thập qua 4 vòng đủ **300 crop biển số khó** (`images/hard_0001.png` – `images/hard_0300.png`), lưu nguyên độ phân giải gốc (không phóng to, không làm nét, không chỉnh sáng), kèm khung hình gốc trong `frames/` và khung tham chiếu trong `refs/`.
- **Nguồn**: **25** nguồn mở sạch (`CC BY 3.0`, `MIT` — chi tiết tại `artifacts/ai-hard-find-20261116/sources.csv`), tối đa 15 ảnh/nguồn, 0 xe trùng lặp, 0 nguồn trùng với `artifacts/ai-collected-1000-20261115/sources.csv`.
- **Thống kê `labels.csv` (300 dòng)**:
  - Có nhãn (`text != ""`): **115/300 (38,3%)** (`direct_read`: 84, `ref_frame`: 31; có 1 biển chứa `Đ`: `29MĐ100160`); rỗng (`label_basis = none`): **185/300 (61,7%)**.
  - Độ khó (`hard_type`, đa nhãn): `small` (`width_px < 45`): **254** (84,7%) | `blur_lowlight`: **136** (45,3%) | `tilt` (`>= 20°`): **53** (17,7%) | `weather_dirt`: **26** (8,7%).
  - Loại xe & số dòng: `motorbike` **214** (71,3%), `car` **86** (28,7%); 2 dòng **280** (93,3%), 1 dòng **20** (6,7%).
- **Rà soát hiện diện biển & đánh giá sau đó (tối 16/11)**:
  - `plate_presence.csv` (300 dòng) và `labels_plate_visible.csv` (**55** mẫu xác nhận nhìn thấy biển đủ điều kiện chấm).
  - Kết quả chấm mô hình `F`, `T1`, `T3` trên 55 mẫu đã lưu tại `F_on_confirmed55.csv` và `F_T1_T3_on_confirmed55.csv`.

### 2.2. Ý tưởng đang trao đổi dở (`step 914–937`)
- Trước khi chuyển sang chuẩn hóa nhãn ký tự YOLO, đang bàn về hướng **tạo tập ảnh biển số khó tổng hợp (synthetic stress-test)** từ ảnh biển rõ (giảm độ phân giải `< 45 px`, bẻ nghiêng phối cảnh `tilt >= 20°`, làm mờ chuyển động/thiếu sáng/lóa, thêm mưa/bẩn).
- **Nguyên tắc đã thống nhất**: nếu sinh ảnh "chế" (synthetic), **tuyệt đối không trộn** vào tập ảnh thật `ai-hard-find-20261116`, mà phải để ở thư mục riêng để làm stress-test theo từng nấc suy giảm hoặc dùng cho augmentation.
- Để có nguồn ảnh biển số rõ + nhãn chuỗi chuẩn trước khi "chế" ảnh khó (hoặc đánh giá OCR), đã chuyển sang xử lý bộ nhãn ký tự YOLO ở Mảng việc 2 bên dưới.

---

## 3. Mảng việc 2 — Thuật toán ghép nhãn ký tự YOLO thành chuỗi OCR (`char_yolo_to_text/`)

### 3.1. Dữ liệu nguồn (chỉ đọc)
- `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` (3.819 ảnh = `3.054` train / `688` valid / `77` test; ảnh `640×640` grayscale stretch) và thư mục liên quan `C:\Users\PC\Downloads\Viet Nam OCR plate.v1i.yolov11` (`3.054` train / `765` valid = gộp valid+test).
- **Bẫy quan trọng đã xác minh**: danh sách `names` trong `data.yaml` (`['0','1','10',...,'9']`) chỉ là chuỗi số thứ tự, **không phải ký tự thật**. Phải ánh xạ `class_id -> tên class -> ký tự` theo `ID_TO_CHAR` trong `char_yolo_to_text/plate_chars.py` (`tên 0–8 -> '1'–'9'`, `tên 9–28 -> A..Z` bỏ `I,J,O,Q,R,W`, `tên 29 -> '0'`). Ngoài ra ~24% dataset lẫn biển châu Âu (Czech/Croatia).

### 3.2. Thuật toán & mã nguồn hiện có
- Bản v1: `char_yolo_to_text/plate_chars.py`, `char_yolo_to_text/convert_dataset.py`, `char_yolo_to_text/README.md`, output cũ `char_yolo_to_text/out_20261116/`.
- Bản v2 (`char_yolo_to_text/work_v2/`):
  - `plate_chars_v2.py`: sửa lỗi `split_lines` của v1 khi biển 2 dòng bị nghiêng (quét góc xoay `[-45°, +45°]` để tách 2 hàng chính xác, cứu tự động 19 ca biển nghiêng; lưu ý cần giữ lọc `RE_FOREIGN` để không tách nhầm biển 1 dòng châu Âu bị nghiêng).
  - `manual_decisions.py`, `step1_prepare_grids.py` .. `step5_export_and_verify.py`: pipeline duyệt mắt các nhóm `vn_fixed` (38 ca), `unknown` (195 ca), `province_ok=0` (3 ca), kiểm mẫu ngẫu nhiên 220 ca `auto_strict`, gom cụm trùng ảnh bằng SHA-256 + cosine `32×32` + `dHash 16×16`, và kiểm tra toàn vẹn cuối.

### 3.3. Bộ nhãn chuẩn đã xuất (`char_yolo_to_text/out_20261116_v2/`)
*(Lưu ý tên tệp trên đĩa hiện có đuôi `.csv` cho các bảng chính nhưng nội dung phân cách bằng tab `\t`)*:
- **`labels_vn_clean.csv`** (**2.868** dòng dữ liệu, phân cách bằng `\t`, các cột: `image, split_gốc, text, pretty, n_lines, source, note, split_clean, dup_group_id`):
  - `auto_strict`: **2.746** ảnh | `manual_review`: **122** ảnh | `out_of_classmap` (chứa chữ `R` ngoài 30 class YOLO): **29** ảnh.
  - Theo `split_gốc`: train **2.289** / valid **512** / test **67**.
  - Theo `split_clean` (gom nhóm trùng ảnh gốc, giữ nguyên `test`): train **2.290** / valid **511** / test **67**.
- **`foreign.tsv`**: **923** ảnh biển nước ngoài (745 train / 168 valid / 10 test).
- **`labels_rejected.tsv`**: **28** ảnh loại bỏ kèm lý do (mất ký tự ở mép, lóa/nhòe không đọc chắc, bảng font, ghép 2 biển).
- **`dup_groups.tsv`**: **210** nhóm ảnh trùng/gần trùng (422 ảnh, trong đó 68 nhóm vắt ngang split).
- **`train.csv` (3.054), `valid.csv` (688), `test.csv` (77), `all.tsv`, `ocr_gt_vn.tsv`**: output chạy lại `convert_dataset.py` v1 để đối chiếu.
- **`summary.md`**: báo cáo tổng hợp chi tiết của v2.

### 3.4. Báo cáo kiểm chéo độc lập ngày 17/11 (`char_yolo_to_text/doi_chieu_v2_vs_dataset_20261117.md`)
- So sánh toàn bộ 2.868 dòng của `labels_vn_clean.csv` với nhãn box gốc:
  - **2.746** ảnh giống hệt chuỗi ghép tự động (`auto_strict`); kiểm mẫu 220 ảnh phát hiện **2,73% (6/220)** nhãn gốc Roboflow bị gán nhầm ký tự giống hình dạng (`M↔H`, `E↔F`, `Đ↔B`, `3↔5`) — 6 ca trong mẫu + 2 ca trùng ảnh đã sửa, nhưng ~2.526 ảnh `auto_strict` chưa duyệt mắt hết ước tính vẫn còn ~2–3% nhiễu nhãn gốc.
  - **122** ảnh khác chuỗi dataset (`manual_review`, chi tiết ở `doi_chieu_v2_vs_dataset_20261117.tsv`): đối chiếu lại bằng mắt khớp rõ **112/122** ca, còn **10/122 ca nghi vấn** (mờ/nghiêng/che khuất, ví dụ `60R816455`, `29U147376`, `37L28286`, `59N187515`) ghi tại `char_yolo_to_text/doi_chieu_v2_nghi_van_20261117.tsv`.

---

## 4. Các điểm chờ quyết định / hướng làm tiếp ở phiên mới

1. **Xử lý 10 ca nghi vấn** trong `char_yolo_to_text/doi_chieu_v2_nghi_van_20261117.tsv` (giữ, sửa hay chuyển sang `labels_rejected` để không giữ nhãn đoán).
2. **Chống rò rỉ cùng xe giữa các split**: hiện `split_clean` mới gom theo **ảnh trùng/gần trùng**, vẫn còn **228 chuỗi biển** xuất hiện ở nhiều góc chụp khác nhau vắt qua các split (`train∩test = 31/65`, `train∩valid = 205/460`). Nếu dùng bộ này để đánh giá hoặc fine-tune OCR thì nên tạo cột chia tập gom theo **cùng chuỗi `text` (cùng xe)**.
3. **Quy ước ký tự `Đ` (`MĐ`)**: trong `labels_vn_clean.csv` hiện quy `Đ -> D` để khớp ASCII `0–9, A–Z`, trong khi tập OCR chính của khóa luận (`archive8` / PARSeq) có phân biệt `Đ` ≠ `D`. Cần thống nhất trước khi chấm điểm hay gộp dữ liệu.
4. **Tiếp tục ý tưởng ban đầu (`step 914–937`)**: dùng bộ ảnh biển VN đã có nhãn chuỗi sạch từ `labels_vn_clean.csv` để tạo **tập synthetic stress-test** (nhỏ, nghiêng 3D, mờ, tối/lóa) ra thư mục riêng trong `artifacts/`, hoặc chạy đánh giá mô hình OCR hiện tại (`M2` / `F`) trên bộ này.
