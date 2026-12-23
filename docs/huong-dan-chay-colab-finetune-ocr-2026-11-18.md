# Hướng dẫn chạy Google Colab (A100) Fine-tune OCR biển số khó / nghiêng / nhỏ — 18/11/2026

- **Notebook**: `notebooks/colab_ocr_hard_finetune_20261118.ipynb` (`42` cells, `SHA-256 = 25c704d2dacac9516f5ee2d0b4167622ad143acea32a75a240e058e77978ed57`, sinh tự động bởi `scripts/build_ocr_hard_finetune_notebook.py`)
- **Kiểm thử tự động**: `tests/test_ocr_hard_finetune_20261118.py` (**5/5 PASS**)
- **Trạng thái hiện tại**: Đã hoàn tất thiết kế, đóng gói và kiểm thử tự động trên CPU; **chưa chạy huấn luyện trên Google Colab**.
- **Tập test khóa luận (`654` crop `archive8`)**: Khóa cứng tuyệt đối (`TEST_LOCKED = True`, `unlock_test_split = False`).

---

## 1. Chuẩn bị tệp trên Google Drive (đúng tài khoản mount `/content/drive`)

Kiểm tra hoặc tải các tệp sau lên Google Drive đúng đường dẫn mặc định (notebook có cơ chế tự dò theo tên tệp + `SHA-256` trong `MyDrive` nếu đặt lệch thư mục con, nhưng đặt đúng đường dẫn mặc định sẽ nạp nhanh nhất):

| Vai trò | Tệp nguồn trên máy | Đường dẫn trên Google Drive | SHA-256 | Bắt buộc? |
|---|---|---|---|---|
| Tập gốc `archive8` (`5.211` train + `646` val) | *(đã có sẵn từ các run trước)* | `MyDrive/TLCN/datasets/ocr_train_validation.zip` | `9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d` | **Có** |
| Checkpoint gốc `F` (`best.pt`) | `D:\app\models\ocr\best.pt` | `MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/best.pt` | `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea` | **Có** |
| Gói `extra_train` sạch (`939` ảnh = `851` `v3_deleak` + `88` `ai_collected_clean`; `37,4 MB`) | `artifacts/ocr-finetune-pack-20261118/ocr_extra_train_clean_20261118.zip` | `MyDrive/TLCN/datasets/ocr_extra_train_clean_20261118.zip` | `e07248bf812f19f124bbbfe7e917300bef980fa6ced27e75667e7f14570dd9a8` | **Có** (cho `T3`, `T4`) |
| Gói chẩn đoán chỉ-đọc `eval_pack` (`600` synthetic + `55` confirmed + `221` `v3_valid_deleak`; `21,7 MB`) | `artifacts/ocr-finetune-pack-20261118/ocr_eval_pack_20261118.zip` | `MyDrive/TLCN/datasets/ocr_eval_pack_20261118.zip` | `2e861190f5dfb0121c86f7fcb30052fe7daad4ee4fcc45fa7e2fca4c7c880279` | Tùy chọn *(khuyến nghị)* |

> **Lưu ý tốc độ I/O**: Cả 3 gói `.zip` đều được notebook copy tuần tự một lần từ Google Drive xuống ổ cứng SSD cục bộ `/content/work/<RUN_ID>/` trước khi giải nén, loại bỏ hoàn toàn hiện tượng nghẽn đọc hàng nghìn tệp nhỏ qua Google Drive FUSE. Nếu chưa kịp tải `ocr_eval_pack_20261118.zip` lên Drive, notebook sẽ tự in thông báo bỏ qua êm ái mà không báo lỗi.
>
> Kiểm tra nhanh `SHA-256` trên Windows PowerShell trước khi upload:
> ```powershell
> Get-FileHash artifacts\ocr-finetune-pack-20261118\*.zip -Algorithm SHA256
> ```

---

## 2. Mở Notebook và cấu hình Runtime Version `2026.07` + GPU `A100`

Stack `PARSeq-Ti` (`pytorch-lightning==2.2.0.post0`, `timm==0.9.16`) làm việc ổn định nhất với Python `3.10–3.12` trên Colab:

1. Upload tệp `notebooks/colab_ocr_hard_finetune_20261118.ipynb` lên Google Colab.
2. Vào menu **Runtime → Change runtime type**:
   - **Runtime type**: `Python 3`
   - **Hardware accelerator**: **`A100 GPU`** (hoặc `L4 GPU` nếu hết quota A100; giữ nguyên `BATCH_SIZE = 32`, `NUM_WORKERS = 0`).
   - **Runtime version** *(nếu Colab hiển thị menu chọn phiên bản)*: chọn **`2026.07`** (Python `3.12`) để tương thích hoàn toàn với các gói phụ thuộc đã khóa.
3. Nhấn **Save** và đợi kết nối thành công.

---

## 3. Quy trình chạy chuẩn (Preflight → Smoke → Pilot → Train)

Không bật `RUN_TRAIN = True` ngay từ đầu. Thực hiện đúng 3 bước dưới đây:

### Bước 3.1 — Cài đặt môi trường lần đầu (`RUN_SETUP`)
1. Ở **Mục 1 (Cấu hình)**, đổi tạm `RUN_SETUP = True` (giữ `RUN_TRAIN = False`).
2. Chạy **Mục 1** và **Mục 2** để cài `strhub` (commit khóa `1902db043c`), `timm==0.9.16`, `pytorch-lightning==2.2.0.post0`, `scikit-learn`. Kiểm tra dòng in `No broken requirements found.`
3. Vào **Runtime → Restart session** (không chọn *Disconnect and delete runtime*).
4. Đổi lại **`RUN_SETUP = False`** ở **Mục 1**.

### Bước 3.2 — Chạy Preflight, Cổng chống rò rỉ, Smoke & Pilot (`RUN_TRAIN = False`)
Giữ nguyên các cờ mặc định ở **Mục 1** (`RUN_SETUP = False`, `RUN_TRAIN = False`, `TEST_LOCKED = True`, `RUN_ARMS = ("T1", "T4")`), bấm **Runtime → Run all** và kiểm tra các chốt chặn:
- **Mục 3–6**: Nạp runtime `CC-DBSCAN` (`RepackConfig()` mặc định, bảng mã 34 ký tự Unicode NFC `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`), mount Drive, giải nén `archive8` (`5.211` train, `646` validation) và tạo repack cache JPEG chất lượng `95`.
- **Mục 8**: Xác nhận checkpoint `F` tái lập chính xác **`523/646` biển đúng, `333` edit, `5.254` ký tự** trên `val_real`. Nếu lệch, notebook tự dừng ngay.
- **Mục 10–11**:
  - Tạo `val_tilt` tổng hợp (`646` ảnh, `VAL_TILT_SEED = 20261110`).
  - Giải nén `ocr_extra_train_clean_20261118.zip` vào `/content/work/<RUN_ID>/extra_train`, kiểm khớp `SHA-256` và chạy **cổng chống rò rỉ trực tiếp**: giao tập chuỗi NFC, chuỗi ASCII (`Đ -> D`) và `SHA-256` ảnh với `val_real` (`646` ảnh) đều bằng **`0`**.
  - Giải nén `ocr_eval_pack_20261118.zip` (nếu có) vào `/content/work/<RUN_ID>/eval_pack`.
- **Mục 12–14**:
  - Xem ảnh preview trực quan của nhánh đề xuất `T4` (`t4_train_preview.png`) để chắc chắn chữ sau `3D warp + lowres_downscale` vẫn hợp lệ.
  - **Mục 13 (Smoke)**: `loss` và `grad_norm > 0` hữu hạn trên 1 batch `T4` (không lưu trọng số).
  - **Mục 14 (Pilot 100 step)**: Kiểm tra tốc độ thực tế trên A100 (~`0.15–0.22 s/step`, ~`30–40 giây/epoch`, peak VRAM `< 2 GB`).

### Bước 3.3 — Bật huấn luyện chính thức (`RUN_TRAIN = True`)
Khi toàn bộ kiểm tra ở Bước 3.2 đều `[OK]`:
1. Quay lên **Mục 1**, sửa `RUN_TRAIN = True` (mặc định `RUN_ARMS = ("T1", "T4")` chạy song song đối chứng `T1` và nhánh đề xuất chính `T4` trên cùng phiên/seed).
   - Nếu muốn chạy khảo sát tách nhân tố đầy đủ 4 nhánh: đặt `RUN_ARMS = ("T1", "T2", "T3", "T4")`.
   - Nếu muốn lọc riêng từng nguồn dữ liệu bổ sung: đổi `EXTRA_SUBSET = "v3_deleak"` hoặc `"ai_collected_clean"` (mặc định `"all"`).
2. Chạy lại **Mục 1**, sau đó chạy từ **Mục 15 đến Mục 20**:
   - **Mục 15**: Huấn luyện `8` epoch cho từng nhánh; tự động lưu `last.pt` + đồng bộ lên `MyDrive/TLCN-KLTN/artifacts/<RUN_ID>/<arm>/` cuối mỗi epoch. Nếu Colab ngắt kết nối giữa chừng, chỉ cần mở lại phiên, chạy Mục 1–12 rồi chạy lại Mục 15 — notebook sẽ tự khôi phục `last.pt` từ Drive và resume đúng từ epoch dở dang.
   - **Mục 16 (Cổng chọn `best.pt`)**: Chỉ tạo `best.pt` khi có ứng viên đạt đồng thời `val_real` không kém `F` (`exact >= 523` và `edit <= 333`) và `val_tilt` tốt hơn `F` (`edit < F`).
   - **Mục 17 (Đánh giá chẩn đoán `eval_pack`)**: Chấm chỉ-đọc `F` và các nhánh vừa train trên `synthetic_stress_600` (6 tiers), `confirmed55` (55 khớp `?` + 32 đủ nhãn CER) và `v3_valid_deleak`, xuất `diagnostic_eval_metrics.csv`, `diagnostic_eval_summary.json`, `diagnostic_eval_report.md` thẳng về Drive.

---

## 4. Chạy đa seed (`EXTRA_SEEDS`) để kiểm chứng độ ổn định

Để phân biệt cải thiện thực sự với nhiễu ngẫu nhiên giữa các seed (như quy ước thực nghiệm ≥ 3 seed của dự án), có 2 cách:

- **Cách 1 — Chạy gộp nhiều seed ngay trong 1 phiên A100 (khuyên dùng, nhanh nhất vì chỉ stage dữ liệu 1 lần)**:
  Ở **Mục 1**, đặt:
  ```python
  SEED = 20261006
  EXTRA_SEEDS = (20261007, 20261008)
  RUN_ARMS = ("T1", "T4")
  RUN_TRAIN = True
  ```
  Seed chính lưu tại `T1/`, `T4/`; các seed phụ tự lưu tách biệt vào `T1_seed20261007/`, `T4_seed20261007/`, `T1_seed20261008/`, `T4_seed20261008/`. Cổng chọn `best.pt` ở Mục 16 chỉ xét seed chính để tránh thiên lệch chọn theo validation, còn **Mục 19** sẽ tự gộp epoch cuối của toàn bộ 3 seed vào `OCR-HARD-FT-seed-stability/seed_stability.csv`.

- **Cách 2 — Chạy thành các phiên riêng biệt**:
  Đổi `RUN_ID = "OCR-HARD-FT-20261118-002"` và `SEED = 20261007` ở Mục 1 rồi chạy lại. **Mục 19** tự động quét mọi thư mục `OCR-HARD-FT-*/summary.json` trên Drive để gộp kết quả.

---

## 5. Tải kết quả về máy và ghi Nhật ký thực nghiệm

Sau khi **Mục 18** in `Đã xuất và kiểm hash` và **Mục 19** ghi xong `seed_stability.csv`:

1. Tải bản notebook đã có đầy đủ output (`File → Download → Download .ipynb`) và thư mục kết quả trên Drive `MyDrive/TLCN-KLTN/artifacts/<RUN_ID>/` gồm:
   - `summary.json`, `metrics.csv`, `results.md`, `arm_results.json`, `extra_train_audit.json`, `pilot_stats.json`
   - `diagnostic_eval_metrics.csv`, `diagnostic_eval_summary.json`, `diagnostic_eval_report.md`, `diagnostic_predictions/`
   - Các ảnh biểu đồ: `history_edit_by_epoch.png`, `t4_train_preview.png`, `t4_vs_f_cases.png`
   - Checkpoint `best.pt` (nếu vượt cổng) và `<arm>/best_tilt_candidate.pt`, `<arm>/history.json`
   - Bảng đa seed `MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-seed-stability/seed_stability.csv`
2. Lưu bằng chứng vào `artifacts/colab-experiments/<RUN_ID>/` và ghi nhận trung thực vào `docs/nhat-ky-thuc-nghiem-colab.md` (nêu rõ GPU, thời gian chạy, `SHA-256` dữ liệu & checkpoint, số đo từng seed, trạng thái nhãn `chưa kiểm thủ công` của tập bổ sung).
3. **Lưu ý tích hợp ứng dụng `D:\app`**: `best.pt` mới sinh ra đã tuân thủ 100% schema `parseq-repack-checkpoint/1` và `RepackConfig()` mặc định, nhưng chỉ đưa vào `D:\app\models\ocr\best.pt` (kèm cập nhật `OCR_TRUSTED_REPACK_CHECKPOINTS` trong `D:\app\config.py`) sau khi kiểm tra kết quả đa seed thực sự vượt đối chứng `T1` và được quyết định chốt. Tuyệt đối không chạy lại tập test khóa `654` crop.
