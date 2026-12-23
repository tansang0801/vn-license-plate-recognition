# Notebook fine-tune OCR cho biển chụp chéo 3D và mờ

File: `notebooks/colab_ocr_tilt3d_finetune.ipynb` (sinh bằng `scripts/build_ocr_tilt3d_notebook.py`, chưa có output).
Kế hoạch: `docs/superpowers/plans/2026-11-10-ocr-tilt3d-finetune.md`.

## Câu hỏi thí nghiệm

Fine-tune tiếp từ F với augmentation phối cảnh 3D (T1) có tốt hơn fine-tune cùng số bước với augmentation cũ (T0) không?
So T1 với T0 để biết hiệu ứng augmentation 3D; so T0 với F để biết hiệu ứng "train thêm".

## Chạy trên Colab (GPU, ví dụ A100)

1. Upload cả repo hoặc chỉ notebook lên Colab, mở notebook. Cần trên Drive: ZIP dữ liệu OCR (đường dẫn trong mục 1) và
   `OCR-FOCUSED-20261103-001/best.pt` (F, SHA256 `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`).
2. Lần đầu: `RUN_SETUP=True` ở mục 1, chạy mục 1–2, restart runtime, đặt lại `RUN_SETUP=False`.
3. Chạy tuần tự mục 1–14 (cache, kiểm F phải ra đúng **523 đúng / 333 edit / 5.254 ký tự**, tự kiểm warp, tạo `val_tilt`,
   mốc F, preview T1, smoke, pilot). Xem ảnh preview và `geo_fallback_rate` trước khi train.
4. Đọc kết quả pilot (giây/step, VRAM, % chờ DataLoader). Nếu ổn: `RUN_TRAIN=True`, chạy lại cell mục 1 rồi mục 15–17.
   Train T0 rồi T1; mất kết nối thì chạy lại, notebook resume từ `last.pt` (đồng bộ lên Drive mỗi epoch).
5. Mục 16 quyết định `best.pt`; mục 17 xuất `metrics.csv`, `summary.json`, predictions CSV, hình, `results.md` lên
   `MyDrive/TLCN-KLTN/artifacts/OCR-TILT3D-20261110-001/`.

**Đã gặp trên Colab (2026-11-10):** DataLoader với `num_workers=2` bị treo (timeout 60 s, kể cả khi có `worker_init_fn`), nên
notebook dùng `NUM_WORKERS = 0` (~0,13 s/batch 32 đo được). Đây là cách tránh, chưa tìm ra nguyên nhân.

**Runtime bị ngắt / khởi động lại:** chạy lại mục 1–14 rồi mục 15 với `RUN_TRAIN=True`. Mục 15 tự khôi phục `last.pt`, `history.json`
và các `best_*.pt` từ Drive; nếu đã đủ epoch thì không train lại, và mục 16–17 chạy được bình thường.

**Chạy thêm seed (độ ổn định):** ở mục 1 đổi `SEED` và `RUN_ID` (ví dụ `OCR-TILT3D-20261110-002`, seed khác), đặt
`RUN_ARMS = ("T1",)` nếu chỉ cần T1, rồi chạy mục 1–17. `val_tilt` giữ nguyên giữa các seed (`VAL_TILT_SEED` không đổi).
Mục 18 gộp epoch cuối của mọi run `OCR-TILT3D-*` trên Drive thành bảng mean/min/max và `seed_stability.csv`.
`best.pt` chỉ chọn trong từng run; không chọn "seed may mắn" nhất.

**Nhánh T2 (thu nhỏ crop):** F sai chủ yếu ở crop nhỏ (rộng < 45 px chiếm khoảng 78% tổng edit trên `val_real`).
T2 = T1 + bước thu nhỏ crop sau warp 3D (chỉ thu nhỏ, không phóng lại; rộng đích `LOWRES_WIDTH`, xác suất `LOWRES_P`), nhằm dạy mô hình
đúng loại ảnh nhỏ. Chạy: ở mục 1 đặt `RUN_ARMS = ("T2",)` (nhớ dấu phẩy), `RUN_TRAIN = True`, dùng `SEED` giống T1 để so cặp, `RUN_ID` mới
(ví dụ `OCR-TILT3D-20261112-001`); xem ảnh ở mục 12b trước khi train. T0/T1 không đổi (`lowres_p=0` không tiêu thụ số ngẫu nhiên).
**Nhiều seed trong một phiên:** đặt `SEED` (seed chính) và `EXTRA_SEEDS = (seed_phụ, ...)`; mỗi nhánh trong `RUN_ARMS` được train cho từng seed,
seed phụ lưu ở thư mục `T2_seed<seed>/` (seed chính giữ tên `T2/`). Dùng `RUN_ID` mới để không nhặt lại checkpoint của run cũ.
Mục 16 xếp T2 cùng T0/T1 và gate `best.pt` giữ nguyên; mục 18 gộp cả T2. Chưa chạy trên Colab.

`REAL_TILT_DIR` (tùy chọn): thư mục có `images/` + `labels.tsv` (mỗi dòng `đường_dẫn<TAB>nhãn`) với ảnh thật nghiêng/mờ,
chỉ dùng để đánh giá, không train.

## Nhánh T3 (T1 + ảnh bổ sung, chưa chạy Colab)

T3 = đúng cấu hình T1 nhưng train trên `TRAIN_RECORDS` + ảnh bổ sung đọc từ `EXTRA_TRAIN_DIR` (thư mục `images/` + `labels.tsv`
với cột `path<TAB>text<TAB>label_status`; tạo bằng `scripts/package_extra_train_set.py` → `artifacts/extra-train-20261115/`, 207 ảnh).
Cách chạy: upload thư mục đó lên Drive, đặt `EXTRA_TRAIN_DIR`, `RUN_ARMS=("T1","T3")`, `EXTRA_SEEDS` (≥3 seed mỗi nhánh), `RUN_ID` mới.
`EXTRA_REPEAT` (mặc định 1) là số lần lặp ảnh bổ sung mỗi epoch. Ảnh bổ sung chỉ để train; nhãn do công cụ gán, `label_status`
ghi rõ ảnh nào người đã xác nhận (checkpoint lưu số lượng theo trạng thái). Thiết kế đầy đủ và tiêu chí kết luận:
`docs/superpowers/plans/2026-11-15-ocr-finetune-extra-data.md`.

## Lưu ý quan trọng

- `val_tilt` là bộ **tổng hợp**; không ghi nó như ảnh thật trong báo cáo. Tập test luôn khóa và không được đọc.
- `best.pt` chỉ được tạo khi có checkpoint thỏa đồng thời: `val_real` exact ≥ 523 và edit ≤ 333, và `val_tilt` edit thấp hơn F.
  Nếu không có, quyết định là `no_eligible_candidate_keep_F`.
- **App chưa nạp được `best.pt` mới ngay.** `D:\app\core\checkpoint_loader.py` (`inspect_checkpoint_state`) chỉ nạp
  checkpoint `parseq-repack-checkpoint/1` có SHA256 nằm trong `OCR_TRUSTED_REPACK_CHECKPOINTS` (`D:\app\config.py`), nếu không sẽ báo
  `OCR_M2_CHECKPOINT_HASH_DRIFT`. Muốn dùng model mới trong app phải thêm SHA256 của file đó vào danh sách này (việc riêng, do bạn quyết).
- Bước gom hàng giữ nguyên `RepackConfig()` mặc định (`max_tilt_deg=14`); biển nghiêng quá ngưỡng vẫn rơi về `fallback_original`.

## Kiểm tra local (CPU, không train)

```
D:\app\.venv-ocr\Scripts\python.exe tests\test_ocr_tilt3d_augment.py
python -m pytest tests/test_ocr_tilt3d_augment.py
```

`.venv-ocr` không có `pytest` và `nbformat`, nên chạy file test trực tiếp (runner có sẵn, bỏ qua test notebook) và chạy
pytest cùng build notebook bằng Python hệ thống: `python scripts/build_ocr_tilt3d_notebook.py`.
