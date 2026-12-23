# Fine-tune M0 với ô ảnh đường phố (M1) — hướng dẫn Colab

Notebook: `notebooks/train_yolo11n_street_finetune.ipynb` (bản giao: `D:\TLCN\notebook\train_yolo11n_street_finetune.ipynb`).
Chưa chạy trên Colab; **chưa train**. `RUN_TRAINING`, `RUN_TEST`, `RUN_EVALUATION`, `RUN_RESUME_PROBE` mặc định `False`.

## File cần upload lên Google Drive (đúng tài khoản mount)

| File trên máy | Đường dẫn Drive | SHA-256 |
|---|---|---|
| `artifacts/street-finetune-20261107-v001/vnlp_street_20261107_v001_colab.zip` (4,0 GB) | `MyDrive/TLCN/datasets/vnlp_street_20261107_v001_colab.zip` | `89a1dadda7d10a4bd1aaebf1782f92b3dbf3012253787776bf6e676c571486ca` |
| `D:\app\models\detection\best.pt` (M0) | `MyDrive/TLCN/models/detection/best.pt` | `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f` |

Checksum ZIP cũng nằm ở `vnlp_street_20261107_v001_colab.zip.sha256`. Lưu ý: `best.pt` cũ trên Drive (SHA `0ddd9fb2…`, dùng cho run 23/10) **sẽ bị notebook từ chối** — ghi đè bằng M0 hoặc đặt tên thư mục khác rồi sửa `INITIAL_WEIGHTS`.
Kiểm hash trên Windows: `certutil -hashfile <file> SHA256`.

## Nội dung dataset

- Train duy nhất 32.038 = 30.585 cũ (30.150 dương gồm 208 bổ sung + 435 nền BDD) + 1.453 ô đường phố (817 có biển/1.095 box, 636 nền; nhãn người duyệt).
- Validation 3.723 giữ nguyên; 109 nền holdout giữ nguyên; **không có ảnh/nhãn test** trong ZIP; ảnh `street-eval` không nằm trong train.
- Lấy mẫu ô đường phố ×3 **bằng lặp trong danh sách train** (ZIP lưu mỗi ô một lần; hợp đồng `street_repeat=3`). Mỗi epoch = 34.944 mẫu; mỗi bản lặp dùng `draw` augmentation khác nhau.
- 19 nhãn ô đường phố bị kẹp vào trong khung ô (lệch làm tròn ≤ 3e-4 px) ở bản sao; thư mục ô gốc không đổi.

## Sau khi train

Đo `best.pt` mới trên street-eval (không nằm trong notebook): `python scripts/evaluate_street_eval_m0.py --model <best.pt> --imgsz 1280 --tag m1`, so với M0-1280 (P 0,405 / R 0,718), kèm validation cũ + nền (mục 10 notebook).

Tái tạo: `python scripts/build_street_finetune_dataset.py` (cần thư mục đích chưa tồn tại) rồi `python scripts/build_colab_street_finetune_notebook.py`. Test CPU: `python tests/test_street_finetune_cpu.py`.
