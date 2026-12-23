# Bàn giao Gói dữ liệu sạch & Notebook Google Colab (A100) Fine-tune OCR biển số khó (`2026-11-18`)

Tài liệu này tổng hợp toàn bộ kết quả đóng gói dữ liệu huấn luyện bổ sung sạch (`ocr-finetune-pack-20261118`), thiết kế Notebook Google Colab A100 (`colab_ocr_hard_finetune_20261118.ipynb`), và biên bản kiểm định chéo độc lập ngày **18/11/2026** (tiếp nối `docs/ket-qua-chuan-hoa-v3-va-stress-test-2026-11-18.md`).

> **Trạng thái thực nghiệm**: Toàn bộ dữ liệu, mã nguồn và notebook đã hoàn tất đóng gói và kiểm thử tự động trên CPU (**15/15 `pytest` PASS**, **0% rò rỉ dữ liệu**); **CHƯA chạy huấn luyện trên Google Colab** (`RUN_SETUP = False`, `RUN_TRAIN = False`, `TEST_LOCKED = True`).

---

## 1. Cơ sở khoa học & Mục tiêu của Giai đoạn 2

Từ kết quả đo lường độc lập ở Giai đoạn 1 (`docs/ket-qua-chuan-hoa-v3-va-stress-test-2026-11-18.md`) và các thực nghiệm trước trong `docs/nhat-ky-thuc-nghiem-colab.md`, hệ thống OCR hiện tại (`F` — PARSeq-Ti + CC-DBSCAN repack) bộc lộ hai điểm gãy vật lý rõ rệt và một rào cản dữ liệu:
1. **Điểm gãy góc nghiêng phối cảnh `>= 20°`**: Vượt ngưỡng `max_tilt_deg = 14°` của `CC-DBSCAN` khiến `93/100` ảnh rơi về `fallback_original`; độ chính xác của `F` trên tầng `03_tilt_25deg` giảm xuống `59,00%` (CER `8,97%`), trong khi nhánh `T1` (có warp phối cảnh 3D) đạt `73,00%` (`+14` điểm %).
2. **Điểm gãy độ phân giải thấp `< 45 px`**: Trên `val_real` (`archive8`), nhóm `< 30 px` chiếm `52%` tổng lỗi ký tự (`172/333` edit); trên `synthetic-stress-20261118`, `F` giảm từ `92,00%` xuống `79,00%` (`36 px`) và `68,00%` (`28 px`), mà các phép phóng ảnh chỉ-suy-luận (`OCR-RESIZE-PROBE-20261112`) đều làm giảm độ chính xác.
3. **Vấn đề giấy phép và rò rỉ tiềm ẩn ở gói bổ sung cũ (`extra-train-20261115`)**: Gói `207` ảnh thử nghiệm nhánh `T3` ngày 15/11 chứa `94` ảnh từ `maitam/vietnamese-traffic-signs` chưa xác minh giấy phép nên không thể đưa vào khóa luận chính thức; trong khi bộ `out_20261118_v3` (`CC BY 4.0`) có quy mô lớn nhưng gốc `plate-ocr.v1i.yolov11` lại giao lấp chuỗi biển với `archive8` (`train`, `val`, `test`) và còn ~2–3% nhiễu hộp ký tự Roboflow ở phần `auto_strict`.

Do đó, Giai đoạn 2 giải quyết trọn vẹn cả hai khía cạnh: **(A)** xây dựng gói dữ liệu bổ sung sạch giấy phép, lọc 0% rò rỉ với mọi tập `archive8`/đánh giá và rà soát trực quan các ca nghi lỗi hộp Roboflow; **(B)** xây dựng Notebook Colab A100 với nhánh đề xuất chính **`T4`** kết hợp đồng thời dữ liệu bổ sung sạch + `3D perspective warp` + `lowres_downscale (16–48 px)`.

---

## 2. Gói dữ liệu đóng gói `artifacts/ocr-finetune-pack-20261118/`

### 2.1. Danh mục tệp nén & mã băm `SHA-256` (đã kiểm khớp 100%)

| Tên gói `.zip` | Đường dẫn cục bộ | Kích thước | `SHA-256` | Vai trò trên Colab |
|---|---|---:|---|---|
| **`ocr_extra_train_clean_20261118.zip`** | `artifacts/ocr-finetune-pack-20261118/ocr_extra_train_clean_20261118.zip` | `37.413.666` bytes (`35,68 MiB`) | `e07248bf812f19f124bbbfe7e917300bef980fa6ced27e75667e7f14570dd9a8` | Bổ sung huấn luyện cho nhánh `T3`, `T4` (giải nén vào `/content/work/<RUN_ID>/extra_train`) |
| **`ocr_eval_pack_20261118.zip`** | `artifacts/ocr-finetune-pack-20261118/ocr_eval_pack_20261118.zip` | `21.705.383` bytes (`20,70 MiB`) | `2e861190f5dfb0121c86f7fcb30052fe7daad4ee4fcc45fa7e2fca4c7c880279` | Chẩn đoán chỉ-đọc sau huấn luyện (tùy chọn, **không** tham gia chọn `best.pt`) |

Mã băm tệp bảng bên trong `ocr_extra_train_clean_20261118.zip`:
- `labels.tsv` (`path\ttext\tlabel_status`): `5af33441f0645f14efe229f10379a4211271db6df3119126724b285b73d4f702`
- `labels_meta.tsv` (19 cột đầy đủ truy xuất nguồn gốc): `37e1d675a309195452caa685a552275edb0689d4088bdae17cac4e8375fea093`

### 2.2. Quy trình lọc sạch & rà soát trực quan `extra_train_clean` (`939` ảnh giữ lại / `1.470` ảnh loại)
- **Nguồn ứng viên đầu vào (chỉ đọc)**: `out_20261118_v3` `split_vehicle == "train"` (`2.196` ảnh, giấy phép `CC BY 4.0`, khôi phục tỷ lệ tự nhiên chuẩn biển VN `190×140` cho 2 dòng / `240×56` cho 1 dòng ở định dạng `.png` lossless) + `artifacts/ai-collected-filtered-20261115/labels_checked.csv` (`213` ảnh màu gốc).
- **Lọc giấy phép & ký tự khuyết**: Loại bỏ **100%** ảnh từ nguồn `maitam/vietnamese-traffic-signs` và mọi dòng chứa ký tự không đọc được `?`, chỉ giữ các nguồn có giấy phép mở tường minh (`CC BY 4.0`: `858`, `CC BY-SA 4.0`: `35`, `CC BY-SA 3.0`: `14`, `MIT`: `11`, `Apache-2.0`/`Apache 2.0`: `8`, `CC BY-SA 2.0`: `5`, `CC BY 2.0`: `4`, `CC BY 3.0`: `3`, `Public domain`: `1`).
- **Lọc chống rò rỉ 2 vòng (trước và sau khi sửa lỗi hộp ký tự)**: Loại toàn bộ xe/ảnh trùng chuỗi (`text_vn` NFC, `text_ascii` `Đ->D`, khớp đại diện `?`) hoặc trùng/gần trùng ảnh (`SHA-256`, `pixel_sha256`, `dHash 8×8 <= 6` trên cả ảnh gốc lẫn ảnh đã khôi phục tỷ lệ) đối với **6 tập cấm** tổng cộng **`12.679` ảnh**:
  1. Toàn bộ `archive8` (`20261005-v001-rd`: `train` + `validation` + `test`, `10.763` ảnh).
  2. `artifacts/ai-hard-find-20261116/` (`300` ảnh, bao gồm `confirmed55`).
  3. `artifacts/val-hard-20261115/` (`249` ảnh).
  4. `artifacts/val-street-20261115/` (`113` ảnh).
  5. `char_yolo_to_text/out_20261118_v3/` (`valid` `491` + `test` `163` = `654` ảnh).
  6. `artifacts/synthetic-stress-20261118/` (`600` ảnh).
- **Sàng lọc bất đồng `F` + `M2` và rà soát trực quan 129 ca (`artifacts/ocr-finetune-candidates-20261118/`)**:
  - Dùng `F` và `M2` (chỉ suy luận) làm bộ dò các ứng viên mà **cả hai mô hình cùng đọc khác nhãn** (kèm 3 ca kiểm tra chữ `D`/`Đ` của nhóm `ai_collected_clean`), tuyệt đối không lấy dự đoán của model làm nhãn và không loại ảnh khó chỉ vì model đọc sai.
  - Kết quả rà soát trực quan từng ảnh (`visual_audit/decisions_train_candidates.tsv`, `129` dòng):
    * **`KEEP_GT` (`27` ca)**: Giữ nguyên các mẫu khó hợp lệ mà mắt nhìn ảnh gốc xác nhận đúng nhãn (`18` `v3_deleak` + `9` `ai_collected_clean`, gồm biển nghiêng, dập nổi, thiếu sáng, nền xanh).
    * **`FIX_TYPO` (`51` ca)**: Sửa lỗi nhãn hộp ký tự gốc Roboflow đọc chắc chắn 100% trên ảnh gốc (gồm 8 biển xe máy điện có chữ `Đ` rõ nét từng bị gán nhầm `MB`/`ML`/`U`/`B`, 1 biển ngoại giao `51NG16633`, cùng các ca nhầm `M↔H`, `C↔K`, sót số), gắn `source = AI_visual_review`, `human_confirmed = false`, `label_status = chua_kiem_thu_cong`. Sau khi sửa, cổng chống rò rỉ tự động phát hiện và loại thêm **12** ảnh có chuỗi biển sau sửa trùng với `archive8`/eval.
    * **`REJECT` (`51` ca)**: Loại bỏ các ảnh bị cắt mất nét ở rìa, lóa trắng/vỡ hạt không đọc chắc chắn, và 8 ảnh toàn cảnh đuôi xe chưa cắt vùng biển.

### 2.3. Thống kê gói `extra_train_clean` (`939` ảnh) và `eval_pack` (`876` ảnh)

| Nhóm con trong `extra_train_clean` | Số ảnh | Số mã nhóm xe (`vehicle_group_id`) | Số chuỗi biển duy nhất | `2 dòng` / `1 dòng` | Có `Đ` (`has_eth=1`) | Có `R` (`out_of_classmap=1`) | Trạng thái nhãn (`label_status`) |
|---|---:|---:|---:|---|---:|---:|---|
| `v3_deleak` | **851** | 617 | 617 | 609 / 242 | 82 | 9 | `chua_kiem_thu_cong`: 851 |
| `ai_collected_clean` | **88** | 88 *(mỗi ảnh 1 mã)* | 84 | 62 / 26 | 0 | 1 | `nguoi_xac_nhan_dung`: 26 \| `chua_kiem_thu_cong`: 62 |
| **Tổng `extra_train_clean`** | **939** | **705** | **698** | **671 / 268** | **82** | **10** | **`chua_kiem_thu_cong`: 913 \| `nguoi_xac_nhan_dung`: 26** |

Cấu thành gói chẩn đoán chỉ-đọc `ocr_eval_pack_20261118.zip`:
- `synthetic_stress_600`: **600** ảnh (`6` tiers × `100` xe).
- `confirmed55`: **55** ảnh đường phố thực tế đã được người xác nhận (`is_full_gt = 1`: **32** ảnh đủ ký tự tính CER; **23** ảnh chứa `?` chấm tương thích).
- `v3_valid_deleak`: **221** / `491` ảnh từ `out_20261118_v3` `valid` đã khôi phục tỷ lệ và lọc sạch `270` ảnh có chuỗi trùng với `archive8`.

---

## 3. Thiết kế Notebook Google Colab A100 (`colab_ocr_hard_finetune_20261118.ipynb`)

- **Tệp sinh tự động**: `notebooks/colab_ocr_hard_finetune_20261118.ipynb` (`42` cells, `185.079` bytes, `SHA-256 = 25c704d2dacac9516f5ee2d0b4167622ad143acea32a75a240e058e77978ed57`), dựng bởi `scripts/build_ocr_hard_finetune_notebook.py`.
- **Tài liệu hướng dẫn thao tác từng bước**: `docs/huong-dan-chay-colab-finetune-ocr-2026-11-18.md`.
- **Các nhánh thực nghiệm (`ALL_ARMS = ("T0", "T1", "T2", "T3", "T4")`, mặc định `RUN_ARMS = ("T1", "T4")`)**:
  - `T0`: `archive8` train (`5.211`) + photometric nhẹ trên ảnh repack cache.
  - `T1`: `archive8` train (`5.211`) + `3D perspective warp` (`GEO_P = 0.5`, `yaw ±45°`, `pitch ±35°`, `roll ±30°`, `motion_blur_p = 0.2`) — **nhánh đối chứng chuẩn** cùng phiên/seed.
  - `T2`: `T1` + `lowres_downscale` (`16–48 px`, `LOWRES_P = 0.35`).
  - `T3`: `archive8` (`5.211`) + `extra_train_clean` (`939`, lọc được theo `EXTRA_SUBSET`) + `3D perspective warp`.
  - **`T4` *(nhánh đề xuất chính)***: `archive8` (`5.211`) + `extra_train_clean` (`939`) + `3D perspective warp` + `lowres_downscale` (`16–48 px`, `LOWRES_P = 0.35`).
- **Hợp đồng kỹ thuật & chống thiên lệch chọn mô hình**:
  1. Giữ nguyên `ARCHIVE_SHA256 = 9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d`, `F_SHA256 = 6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`, `RepackConfig()` mặc định (có `assert` trực tiếp để `D:\app` nạp `best.pt` không bị từ chối), bảng 34 ký tự NFC, `NUM_WORKERS = 0`, resume theo `last.pt` và chạy đa seed qua `EXTRA_SEEDS`.
  2. Sao chép và giải nén cả 3 gói `.zip` từ Google Drive xuống ổ SSD cục bộ `/content/work/<RUN_ID>/` trước khi huấn luyện; tích hợp cổng kiểm tra chống rò rỉ ngay lúc chạy trên Colab (`extra_train ∩ val_real == 0` trên NFC, ASCII và `SHA-256`, `0` ảnh `maitam`).
  3. **Cổng chọn `best.pt` tách biệt tuyệt đối khỏi `eval_pack`**: chỉ xét ứng viên của seed chính thỏa đồng thời `val_real` (`exact >= 523` và `edit <= 333`) và `val_tilt` (`edit < F`). Mục 17 chấm `eval_pack` có `assert` kiểm tra `SHA-256` của `best.pt` trước và sau khi chạy chẩn đoán hoàn toàn không đổi.

---

## 4. Biên bản kiểm định chéo độc lập Giai đoạn 2 (4/4 hạng mục PASS 100%)

1. **Bảo toàn dữ liệu gốc, kết quả cũ & notebook cũ (`PASS`)**: Đối chiếu snapshot xác nhận `data/`, `D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd` (`10.781` tệp), `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` (`7.641` tệp), `out_20261116/`, `out_20261116_v2/`, `out_20261118_v3/`, `ai-hard-find-20261116/`, `synthetic-stress-20261118/`, `ocr-eval-20261118/`, `test-holdout-results/` (`654` crop test khóa), cùng `notebooks/colab_ocr_tilt3d_finetune.ipynb`, `notebooks/colab_ocr_m2_focused_improvement.ipynb`, `scripts/build_ocr_tilt3d_notebook.py` và `notebooks/ocr_tilt3d/augment3d.py` nguyên vẹn 100% (`0` byte và `0` mtime thay đổi).
2. **Kiểm định độc lập `0%` rò rỉ & sạch giấy phép trên `ocr_extra_train_clean_20261118.zip` (`PASS`)**: Viết script kiểm tra độc lập quét toàn bộ `939` ảnh (cả tệp đóng gói lẫn ảnh nguồn gốc) đối chiếu với toàn bộ `12.679` ảnh tham chiếu của `archive8` (`train` + `val` + `test`, `10.763` ảnh) và 5 tập đánh giá (`ai-hard-find`/`confirmed55`, `val-hard`, `val-street`, `v3 valid/test`, `synthetic-stress`): xác nhận **`0` trùng chuỗi NFC, `0` trùng chuỗi ASCII, `0` khớp đại diện `?`, `0` trùng `SHA-256`, `0` cặp `dHash(8×8) <= 6`**, **`0` ảnh `maitam`**, `100%` ký tự thuộc đúng 34 class PARSeq NFC `[0-9A-ZĐ]+`, và `eval_pack/v3_valid_deleak` (`221` ảnh) có `0` trùng với `archive8`.
3. **Kiểm định Notebook & Bộ test tự động (`PASS`)**: Kiểm tra độc lập `notebooks/colab_ocr_hard_finetune_20261118.ipynb` khớp chính xác `EXTRA_TRAIN_SHA256` và `EVAL_PACK_SHA256`, `0` output lưu sẵn, không rò đường dẫn cục bộ Windows, mặc định `RUN_SETUP = False`, `RUN_TRAIN = False`, `TEST_LOCKED = True` (`unlock_test_split = False`); chạy lại `python -B -m pytest -p no:cacheprovider tests/test_ocr_hard_finetune_20261118.py tests/test_ocr_tilt3d_augment.py -v` đạt **`15/15 PASSED`**.
4. **Cập nhật tài liệu bàn giao & nhật ký thực nghiệm (`PASS`)**: Đã lập báo cáo bàn giao này và bổ sung mục thiết kế/đóng gói `OCR-HARD-FINETUNE-PACK-20261118` (ghi rõ **CHƯA chạy Colab**) vào cuối `docs/nhat-ky-thuc-nghiem-colab.md`.

---

## 5. Lưu ý bắt buộc khi sử dụng và viết khóa luận

1. **Chưa có số đo huấn luyện nhánh `T4` (chưa chạy Colab)**: Mọi kỳ vọng về mức cải thiện của `T4` trên `val_real`, `val_tilt`, `synthetic_stress_600` hay `confirmed55` hiện mới là giả thuyết thiết kế dựa trên kết quả chẩn đoán của `F` và `T1`; chỉ ghi nhận thành kết quả thực nghiệm sau khi người dùng chạy trên Google Colab (khuyến nghị `RUN_ARMS = ("T1", "T4")` với tối thiểu 3 seed: `SEED = 20261006`, `EXTRA_SEEDS = (20261007, 20261008)` theo hướng dẫn tại `docs/huong-dan-chay-colab-finetune-ocr-2026-11-18.md`).
2. **Trạng thái nhãn của tập bổ sung**: Trong `939` ảnh của `ocr_extra_train_clean_20261118.zip`, có `26` ảnh đã được người xác nhận (`nguoi_xac_nhan_dung`) và `913` ảnh mang trạng thái **`chua_kiem_thu_cong`**. Khi trình bày trong văn bản khóa luận chính thức, bắt buộc gọi phần nhãn này là **"chưa kiểm thủ công"** (tuân thủ Quy tắc 7 & 8 của `AGENTS.md`: không nhắc đến AI trong văn bản khóa luận).
3. **Khóa cứng tập test chính**: Tập test OCR chính của khóa luận (`654` crop `archive8`, đã chạy một lần ngày `2026-11-10` đạt `509/654 = 77,83%`, CER `7,49%` với mô hình `F`) tiếp tục giữ khóa tuyệt đối, không chạy lại để chọn nhánh hay tinh chỉnh siêu tham số.
