# Kế hoạch: notebook fine-tune OCR cho biển chụp chéo 3D và mờ

Ngày lập: 10/11/2026 (Asia/Saigon). Người lập kế hoạch: Claude. Người viết code: Gemini (Argon).
Trạng thái: kế hoạch, chưa có code, chưa train. Mọi số liệu dưới đây là số **đã đo** từ các lượt trước, trừ chỗ ghi "đề xuất".

---

## 0. Đọc trước khi code (bắt buộc)

| File | Lấy gì |
|---|---|
| `notebooks/colab_ocr_m2_focused_improvement.ipynb` | Notebook F, 27 cell. Dùng lại gần như nguyên mục 1–8 và 13 |
| `scripts/build_ocr_focused_notebook.py` | Cách build notebook mới bằng `nbformat` từ notebook cũ (deepcopy cell, sửa source) |
| `D:\app\vendor\ocr_dbscan_repack_runtime.py` | `RepackConfig`, `repack_plate_cc_dbscan`, `compute_ocr_metrics`, `levenshtein_distance` |
| `D:\app\core\ocr_repack.py` | `repack_rgb`: repack BGR → JPEG q95 encode/decode → RGB, đúng như app |
| `D:\app\core\checkpoint_loader.py` | Điều kiện app chấp nhận checkpoint `parseq-repack-checkpoint/1` |

Không sửa bất kỳ file nào ở trên. Chỉ tạo file mới (mục 7).

## 1. Mục tiêu và câu hỏi thí nghiệm

**Mục tiêu:** model đọc tốt hơn crop biển bị chụp chéo trong không gian 3D (yaw/pitch lớn, kèm roll) và hơi mờ, mà không kém F trên ảnh thường.

**Câu hỏi:** fine-tune tiếp từ F với augmentation phối cảnh 3D (T1) có tốt hơn fine-tune cùng số bước với augmentation cũ (T0) không?

- T0 tách được hiệu ứng "train thêm" khỏi hiệu ứng "augmentation 3D".
- Không so T1 với F rồi quy toàn bộ chênh lệch cho augmentation 3D.

## 2. Hiện trạng đã xác minh

**Model khởi tạo = F**
- Drive: `MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/best.pt`
- SHA256 `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`
- Bản local giống hệt: `D:\app\models\ocr\best.pt`

**Checkpoint F (đã đọc trực tiếp)**
- Các khóa: `schema`, `state_dict` (175 tensor), `epoch`=8, `val_metrics`, `repack_config`, `parent_m2_sha256`, `run_id`, `inference_config`, `weight_interpolation_alpha_A`, `meets_selection_gate`, `selection_rule`.
- `inference_config` = `{decode_ar: True, refine_iters: 1, jpeg_cache_quality: 95, img_size: [64,192]}`.
- `repack_config` phải **bằng đúng** `RepackConfig()` mặc định; app từ chối nếu khác (`OCR_REPACK_CONFIG_DRIFT`).

**Validation của F (646 ảnh, 5.254 ký tự)**
- 523 biển đúng, edit 333, CER 6,338%.
- Theo nhánh repack:

| Nhánh | Số ảnh | Đúng toàn biển | CER |
|---|---|---|---|
| `repacked_two_row` | 235 | 93,2% | 1,9% |
| `fallback_original` | 411 | 74,0% | 9,0% |

**Test** (đã dùng ngày 10/11, không được dùng lại): F đạt 509/654, CER 7,49%.

**Công thức train của F** (notebook focused, mục 1 và 11)
- AdamW, lr 2e-5, weight_decay 0.01, CosineAnnealing theo epoch, 8 epoch, batch 32, AMP (GradScaler), seed 20261006, 2 worker.
- Loss: hàm `parseq_training_loss` (permutation loss gốc, label_smoothing 0).
- **Augmentation cũ áp lên ảnh ĐÃ repack trong cache** (`augment_train_bgr`, gồm sáng/tương phản, blur 3×3, downscale-upscale, JPEG 75–95).

**Giới hạn của bước gom hàng (quan trọng)**
- `RepackConfig` có `enable_tilt_compensation=True` nhưng `max_tilt_deg=14.0`.
- Biển nghiêng quá khoảng 14° gần như chắc chắn rơi về `fallback_original`, và PARSeq phải đọc nguyên crop nghiêng.
- Lượt này **không** đổi `RepackConfig`: app cần đúng cấu hình mặc định. Mục tiêu là PARSeq đọc tốt crop nghiêng mà nó nhận được. Việc mở rộng bù nghiêng hoặc nắn thẳng trước khi repack là thí nghiệm riêng (mục 10).

## 3. Augmentation phối cảnh 3D

### 3.1 Thứ tự xử lý (bắt buộc)

```
crop gốc BGR (train, chưa repack)
  → [p_geo] warp phối cảnh 3D
  → [photometric] sáng/tương phản, blur (Gaussian hoặc motion), downscale-upscale, JPEG
  → repack_plate_cc_dbscan(cfg mặc định)       # online, mỗi lần lấy mẫu
  → JPEG q95 encode/decode                       # giống app và cache cũ
  → parseq_transform (fit-pad 64×192, pad 114, /255, 2x−1)
```

- Lý do: lúc chạy app, crop nghiêng đi vào repack trước. Nếu warp ảnh đã repack, model học trên ảnh không bao giờ xuất hiện khi suy luận.
- Repack có chi phí CPU thấp (≈2,5 ms/ảnh, đo trên validation local). Vẫn phải đo lại ở pilot (mục 6.10).

### 3.2 Hình học

Mô hình hóa crop là mặt phẳng đặt cách camera một khoảng, xoay quanh tâm crop.

1. Kích thước crop `w × h`. Tiêu cự `f = s · max(w, h)`, với `s ~ U(s_min, s_max)`.
   - Đề xuất: `s ∈ [1.2, 3.0]`. s nhỏ cho méo mạnh như chụp gần.
2. Bốn góc trong hệ tọa độ 3D, tâm ở gốc: `P = (x − w/2, y − h/2, 0)`.
3. Ma trận xoay `R = Rz(roll) · Ry(yaw) · Rx(pitch)`. Góc lấy đều trong khoảng cấu hình.
4. Đặt mặt phẳng ở `Z0 = f`. Điểm camera `Pc = R·P + (0, 0, Z0)`. Chiếu `u = f·Xc/Zc + w/2`, `v = f·Yc/Zc + h/2`.
5. Tính `H = cv2.getPerspectiveTransform(src_4góc, dst_4góc)`.
6. Kích thước khung đích: lấy bbox của 4 góc chiếu, dịch về gốc (nhân thêm ma trận tịnh tiến), cộng lề ngẫu nhiên 2–8% để giống crop detector.
7. `cv2.warpPerspective(img, H_total, (W_out, H_out), flags=INTER_LINEAR, borderMode=BORDER_REPLICATE)`.
   - Đề xuất `BORDER_REPLICATE`, tránh nền đen giả. Ghi lựa chọn vào config.

### 3.3 Khoảng tham số (đề xuất, nằm ở cell cấu hình)

| Tham số | Mặc định |
|---|---|
| `GEO_P` | 0.5 (xác suất áp dụng warp 3D cho một mẫu) |
| `YAW_DEG` | ±45 |
| `PITCH_DEG` | ±35 |
| `ROLL_DEG` | ±30 |
| `FOCAL_SCALE` | [1.2, 3.0] |
| `MIN_PROJECTED_WIDTH_RATIO` | 0.35 |
| `MIN_PROJECTED_HEIGHT_PX` | 12 |
| `MAX_RESAMPLE` | 8 |

- **Loại mẫu quá méo:** nếu chiều rộng hoặc chiều cao bbox chiếu dưới ngưỡng (`MIN_PROJECTED_WIDTH_RATIO` × chiều rộng gốc, `MIN_PROJECTED_HEIGHT_PX`), hoặc có `Zc ≤ 0.1·f`, thì lấy lại góc. Sau `MAX_RESAMPLE` lần vẫn không đạt thì dùng ảnh không warp và đếm vào thống kê `geo_fallback`.
- **Photometric:** dùng lại `augment_train_bgr` của F, thêm motion blur kernel 3–7 px với xác suất 0.2 (đề xuất).
- Không lật ngang, không MixUp/CutMix, không xóa nét, không đổi nhãn.

### 3.4 Ngẫu nhiên

- Mỗi lần `__getitem__` sinh biến thể mới, kể cả khi cùng một index được lấy lại trong một epoch.
- Dùng RNG riêng mỗi worker, khởi tạo từ `SEED ^ torch.initial_seed()` như notebook F.
- Hàm warp nhận `rng` hoặc `seed` để test tái lập được.

## 4. Đánh giá

| Tập | Nội dung | Cách tạo |
|---|---|---|
| `val_real` | 646 ảnh validation gốc | repack cache như F, không augmentation |
| `val_tilt` | Cùng 646 ảnh, warp 3D + blur cố định | seed = `int(sha256(image_id)[:8], 16) ^ VAL_TILT_SEED`; luôn warp (p=1); cùng khoảng góc và cùng luật loại mẫu; sau đó repack + JPEG q95; lưu cache PNG một lần và `val_tilt_manifest.csv` (image_id, yaw, pitch, roll, f, blur, geo_fallback) |
| `val_real_tilt` (tùy chọn) | Ảnh thật nghiêng/mờ do người dùng cung cấp | biến `REAL_TILT_DIR=None` mặc định; nếu có thì gồm `images/` + `labels.tsv` (path<TAB>text); chỉ đánh giá, không train |

- `val_tilt` là bộ **tổng hợp**. Mọi bảng và báo cáo phải ghi rõ "tổng hợp, không phải ảnh thật".
- Đánh giá F trên `val_real` và `val_tilt` **trước** khi train, làm mốc.

**Metric mỗi tập:** dùng `rt.compute_ocr_metrics`.
- exact match, tổng edit distance, CER = tổng edit / tổng ký tự GT;
- lỗi Đ/D;
- theo `repack_status` (số ảnh, exact, CER) và theo `repack_reason`.
- Riêng `val_tilt`: báo thêm theo bin |yaw| (0–15, 15–30, 30–45).

## 5. Các nhánh và chọn checkpoint

| Nhánh | Khởi tạo | Dữ liệu train | Augmentation |
|---|---|---|---|
| T0 (đối chứng) | F | 5.211 crop thật | augmentation cũ trên ảnh repack cache, đúng như F |
| T1 | F | 5.211 crop thật | mục 3 (warp 3D → photometric → repack online) |

- Cùng optimizer, LR, epoch, batch, seed, số bước. Mặc định 8 epoch như F; nếu pilot cho thấy kịp thì cho phép đổi `EPOCHS`, nhưng hai nhánh phải dùng cùng giá trị.
- Không dùng 4.252 ảnh generated, không dùng test.

**Lưu checkpoint (luôn lưu, gate không chặn việc lưu):**
- `<arm>/last.pt`: cuối mỗi epoch, kèm optimizer, scheduler, scaler, epoch, RNG để resume.
- `<arm>/best_tilt_candidate.pt`: CER thấp nhất trên `val_tilt`, tie-break theo CER `val_real`.
- `<arm>/history.json`: mỗi epoch ghi loss, metric `val_real` và `val_tilt`, thời gian, `geo_fallback_rate`.

**`best.pt` của cả lượt:** chỉ tạo khi có checkpoint thỏa **đồng thời**
1. `val_real` exact ≥ 523 **và** edit ≤ 333 (không kém F);
2. `val_tilt` edit < edit của F trên `val_tilt`.

Nếu nhiều checkpoint đạt, chọn edit `val_tilt` thấp nhất. Nếu không có checkpoint nào đạt, ghi `"decision": "no_eligible_candidate_keep_F"` và **không** tạo `best.pt`.

**Định dạng checkpoint xuất** (để app nạp được không cần sửa code):

```python
{"schema": "parseq-repack-checkpoint/1",
 "state_dict": model.state_dict(),           # 175 tensor, nạp strict=True
 "epoch": int >= 1,
 "repack_config": rt.asdict(rt.RepackConfig()),   # đúng mặc định
 "inference_config": {"decode_ar": True, "refine_iters": 1,
                      "jpeg_cache_quality": 95, "img_size": [64, 192]},
 "val_metrics": met_val_real, "val_tilt_metrics": met_val_tilt,
 "parent_sha256": F_SHA256, "run_id": RUN_ID, "arm": "T1",
 "augmentation": {...toàn bộ tham số mục 3.3...},
 "selection_rule": "val_real_not_worse_than_F_and_val_tilt_better"}
```

Sau khi lưu, nạp lại từng file, đánh giá lại `val_real` và assert khớp số đã ghi.

## 6. Cấu trúc notebook (`notebooks/colab_ocr_tilt3d_finetune.ipynb`)

Cờ mặc định: `RUN_SETUP=False`, `RUN_TRAIN=False`. Không có `RUN_UNLOCK_FINAL_TEST`; truyền `unlock_test_split=False` cố định.

| Mục | Nội dung | Nguồn |
|---|---|---|
| 1 | Cấu hình: RUN_ID `OCR-TILT3D-YYYYMMDD-001`, đường dẫn Drive, `F_CHECKPOINT`, `F_SHA256`, seed, epochs, LR, tham số mục 3.3, `VAL_TILT_SEED`, `REAL_TILT_DIR` | mới, theo mẫu mục 1 của F |
| 2 | Setup có pin phiên bản | copy mục 2 của F |
| 3 | Nạp helper CC-DBSCAN (bundle base64 + kiểm hash) | copy mục 3 của F |
| 4 | Mount Drive, kiểm GPU | copy mục 4 của F |
| 5 | Stage ZIP theo SHA, kiểm 5.211/646, alphabet | copy mục 5 của F |
| 6 | Repack cache train/validation | copy mục 6 của F |
| 7 | Nạp PARSeq đúng commit, `parseq_transform`, `parseq_training_loss`, `evaluate_validation_records` | copy mục 7 của F |
| 8 | Nạp F, kiểm SHA, **gate: `val_real` phải ra đúng 523 / 333 / 5.254**, lệch thì dừng | sửa từ mục 8 của F (M2 526/345 → F 523/333) |
| 9 | Hàm warp 3D + tự kiểm nhanh trong notebook (góc 0 ≈ ảnh gốc; seed cố định cho kết quả lặp lại) | mới |
| 10 | Tạo cache `val_tilt` + lưới minh họa 6×4: gốc / warp / sau repack, kèm repack_status | mới |
| 11 | Đánh giá F trên `val_tilt` (mốc) + `val_real_tilt` nếu có | mới |
| 12 | Preview augmentation train T1: lưới 6×4 kèm nhãn; in `geo_fallback_rate` trên 500 mẫu | mới |
| 13 | Smoke: 1 batch T1 forward/backward, loss và gradient hữu hạn, không lưu checkpoint | mới |
| 14 | Pilot: 100 step T1, đo giây/step, VRAM, % thời gian cho DataLoader; ước tính thời gian 1 epoch | mới |
| 15 | Train T0 rồi T1 (RUN_TRAIN), resume từ `last.pt` nếu có | sửa từ `train_arm` của F |
| 16 | So sánh F / T0 / T1: bảng `val_real` + `val_tilt` (+ `val_real_tilt`), biểu đồ theo epoch, ảnh 12 ca T1 đúng mà F sai và 12 ca ngược lại trên `val_tilt`; quyết định `best.pt` | mới |
| 17 | Xuất Drive: checkpoint, `history.json`, `metrics.csv`, `summary.json`, predictions CSV, hình, `results.md` tiếng Việt; đọc lại SHA sau copy | sửa từ mục 13 của F |

**Predictions CSV** gồm: `image_id, set, gt_text, pred_text, exact_match, edit_distance, confidence, repack_status, repack_reason` (`val_tilt` thêm `yaw, pitch, roll`).

**`results.md`** chỉ ghi số đo được trong phiên. Phân biệt `val_real` (ảnh thật) với `val_tilt` (tổng hợp). Không ghi số test.

## 7. File Gemini tạo

| File | Nội dung |
|---|---|
| `notebooks/ocr_tilt3d/augment3d.py` | `sample_pose(rng, cfg)`, `perspective_homography(w, h, yaw, pitch, roll, focal_scale, margin)`, `warp_plate_3d(bgr, rng, cfg) -> (img, info)`, `photometric(bgr, rng, cfg)` |
| `notebooks/ocr_tilt3d/__init__.py` | rỗng |
| `scripts/build_ocr_tilt3d_notebook.py` | Build notebook từ notebook F (theo mẫu `build_ocr_focused_notebook.py`), nhúng `augment3d.py` vào cell 9 dạng source (không dùng đường dẫn Windows trong Colab) |
| `notebooks/colab_ocr_tilt3d_finetune.ipynb` | Sinh ra từ script trên, không có output |
| `tests/test_ocr_tilt3d_augment.py` | Test CPU (mục 8) |
| `notebooks/README-ocr-tilt3d.md` | Hướng dẫn chạy ngắn bằng tiếng Việt |

## 8. Kiểm chứng trên CPU local (Gemini tự chạy, không train)

Chạy bằng `D:\app\.venv-ocr\Scripts\python.exe -m pytest tests/test_ocr_tilt3d_augment.py`. Môi trường này có sẵn torch, cv2, numpy; không cài thêm package.

1. yaw = pitch = roll = 0, margin 0: homography ≈ đơn vị (sai số < 1e-6), ảnh warp gần như trùng ảnh gốc.
2. Cùng seed → ảnh và `info` giống hệt từng byte. Khác seed → khác.
3. Với 1.000 lần lấy ngẫu nhiên trên crop 120×90: mọi góc chiếu hữu hạn, `Zc > 0`, kích thước đầu ra > 0. Tỷ lệ `geo_fallback` được in ra.
4. Yaw +40°: cạnh xa ngắn hơn cạnh gần (biển thành hình thang đúng chiều).
5. Ảnh rất nhỏ (24×19, cỡ nhóm `too_few_components`) không gây lỗi.
6. Chuỗi đầy đủ trên 3 ảnh thật lấy từ `D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd\images\train\` (chỉ đọc): warp → repack (`D:\app\vendor\ocr_dbscan_repack_runtime.py`) → JPEG q95 → fit-pad, ra tensor (3, 64, 192) trong [-1, 1].
7. `nbformat.validate` notebook; `ast.parse` mọi code cell; không cell nào chứa `D:\` hoặc `C:\`.
8. Checkpoint giả với `state_dict` 175 khóa đúng tên (lấy tên khóa từ `D:\app\models\ocr\best.pt`, chỉ đọc) đi qua được `validate_checkpoint` của app (import từ `D:\app\core\checkpoint_loader.py`, không sửa file).

Báo cáo cuối của Gemini phải tách rõ: phần đã chạy local và kết quả; phần chỉ chạy được trên Colab (GPU, train, tốc độ).

## 9. Không được làm

- Không sửa dataset, nhãn, split, `RepackConfig` mặc định, file trong `D:\app`, notebook hay script cũ.
- Không đụng tập test 654 ảnh.
- Không train, không cài package, không tải model hay dataset trên máy local.
- Không bịa metric. Số chỉ có sau khi người dùng chạy trên Colab.
- Không thay model trong app; người dùng quyết sau khi xem kết quả.

## 10. Ngoài phạm vi lượt này (ghi để không lẫn)

- Nắn thẳng crop (ước lượng 4 góc biển → homography ngược) trước repack, hoặc mở rộng `max_tilt_deg`: là thay đổi pipeline suy luận, cần thí nghiệm và sửa app riêng.
- Gán nhãn ảnh thật nghiêng/mờ để train.
- Số test mới: cần tập test mới chưa dùng.

## 11. Sau khi người dùng chạy Colab

Claude kiểm notebook có output. Sau đó ghi `docs/nhat-ky-thuc-nghiem-colab.md` (config, dữ liệu, kết quả `val_real`/`val_tilt`, quyết định `best.pt`). Nếu có `best.pt` đạt gate, kiểm nạp trong app bằng `scripts/compare_ocr_m0_m2.py`-style trên `val_real` trước khi đề xuất thay model.
