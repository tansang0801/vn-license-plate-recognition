# Bàn giao: fine-tune M0 với ô ảnh đường phố (07/11/2026)

## Trạng thái
- M0 = `D:\app\models\detection\best.pt` (YOLO11n, 1 lớp plate, SHA `7e861ab3…`).
- Bộ đánh giá đường phố (KHÔNG train): `D:\TLCN\street-eval-20261106-v001`, 162 ảnh complete, 361 biển.
  Đo bằng `scripts/evaluate_street_eval_m0.py`. Mốc M0: imgsz 640 P 0,206 R 0,308; imgsz 960 P 0,308 R 0,615; **imgsz 1280 P 0,405 R 0,718**.
- Dữ liệu train mới: `D:\TLCN\derived\street-train-tiles-20261107-v001` — 1.453 ô 640×640 YOLO (817 có biển, 1.095 box; 636 nền), nhãn người duyệt, `manifest.json`.
- Dataset fine-tune cũ (tham chiếu cấu trúc): `D:\TLCN\derived\vnlp-bdd-background\20261023-v001` (+ notebook `D:\TLCN\notebook\background-finetune-20261023-v001`, generator `scripts/build_colab_background_finetune_notebook.py`, `scripts/build_background_finetune_dataset.py`).

## Việc tiếp theo
1. Tạo dataset ghép mới (bản sao, không sửa bộ cũ): train cũ (30.585) + 1.453 ô đường phố; validation cũ giữ nguyên; test không đóng gói.
   Lấy mẫu ô đường phố ×3 (lặp file hoặc sampler) — ghi rõ trong manifest.
2. Notebook Colab fine-tune từ M0, imgsz 640, augmentation B, RUN_TRAIN/RUN_TEST mặc định False, run_id mới; dựa trên generator background-finetune.
3. Đóng gói ZIP + checksum, README upload Drive.
4. Sau train: đo `best.pt` mới bằng `evaluate_street_eval_m0.py --model <new> --imgsz 1280 --tag m1`, so với M0-1280; kiểm thêm validation cũ.

## Quy tắc
- Không đưa ảnh `street-eval` vào train. Không sửa dữ liệu gốc. Ghi mọi lượt chạy vào `docs/nhat-ky-thuc-nghiem-colab.md`.
