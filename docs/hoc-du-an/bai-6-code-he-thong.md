# Bài 6 — Code & hệ thống (tóm tắt bài giảng)

> Tài liệu học, không phải nội dung báo cáo. Mọi thứ dưới đây là **đọc code/file** (kiểm 22/11/2026), không chạy app, không train. Chỗ nào là số đo thì ghi nguồn; chỗ nào là nhận xét của tôi thì ghi "nhận xét".

## 0. Bản đồ một dòng
`dữ liệu thô → scripts/ (làm sạch, chia split) → package_inputs.py (ZIP + SHA) → Drive → notebook Colab (train) → checkpoint + SHA → sổ ghi (docs/, artifacts/) → D:\app (chạy thử: detector D6 + OCR T4)`

## 1. `scripts/` — 161 file `.py` + 6 file `.ps1`/`.html` (đếm 22/11/2026; CLAUDE.md ghi "~200" là số ước lượng)
Tên file có tiền tố → đoán được vai trò. Năm nhóm:

| Nhóm | Tiền tố / ví dụ | Vai trò |
|---|---|---|
| A. Chuẩn bị & audit dữ liệu | `vnlp_*` (19), `prepare_*`, `audit_*`, `data6_*`, `archive8_*`, `validate_*`, `screen_*`, `merge_*` | Dựng manifest, chia split theo **nhóm** (chống rò rỉ), kiểm hash, kiểm số lượng. Kết quả ra **bản dẫn xuất**, không sửa dữ liệu gốc |
| B. Build notebook Colab | `build_colab_*`, `build_ocr_*`, `verify_*notebook*`, `package_*` | Sinh file `.ipynb` bằng code (nbformat) thay vì gõ tay; `verify_*` kiểm notebook ở local trước khi tốn giờ GPU |
| C. App duyệt nhãn | `hard_case_review.py`, `multiclass_detection_review.py`, `vnlp_s3_review_app.py`, `processing_review_app.py` (+ `.html`) | Web app nhỏ để người duyệt ảnh/nhãn, ghi quyết định ra file |
| D. Đánh giá | `evaluate_*`, `val_*`, `*_probe.py`, `diagnose_*`, `val_real_mcnemar.py` | Chạy model đã có trên validation (hoặc test — đã khóa, đã mở 1 lần) và xuất số |
| E. Dựng báo cáo | `thesis_md2docx.py`, `thesis_docx.py`, `thesis_fig_ch*.py`, `word_export_pdf.ps1` | Markdown → Word → PDF; vẽ hình từng chương |

Cách tìm nhanh: `ls scripts | grep tiền_tố`, hoặc graphify (mục 5). Nhóm khác nhỏ: `record_*` (ghi lại một lượt duyệt), `finalize_*` (đóng gói giao hàng), `download_*`.

### 1.1 Bốn–năm file tiêu biểu (đã đọc từng đoạn)
1. **`scripts/calculate_sha256.py`** (30 dòng) — đọc file từng khối 1 MiB (`while block := handle.read(1024*1024)`) rồi `digest.update(block)`. Vì sao khối? Checkpoint/ZIP nặng hàng trăm MB–GB, không nạp cả file vào RAM. SHA-256 = "vân tay" file: đổi 1 byte → hash khác hoàn toàn. Dùng để xác nhận đúng checkpoint (ví dụ T4 `873e62db…`).
2. **`D:\TLCN\notebook\tools\package_inputs.py`** (133 dòng, ngoài repo) — đóng gói dữ liệu thành ZIP. Điểm đáng học:
   - Mặc định **dry-run** (`--write` mới ghi). `--split test` bị chặn trừ khi có thêm `--allow-test` (`TEST_GATE_CLOSED`) → luật "test khóa" được **viết thành code**.
   - `plan_package`: kiểm hash metadata so với `project_snapshot.json` (`SOURCE_METADATA_DRIFT`), kiểm số lượng (`SOURCE_COUNT_DRIFT`), kiểm mỗi `group_id` chỉ nằm một split (`SOURCE_GROUP_LEAKAGE`), kiểm ký tự nằm trong bộ 34 (`CHARSET_DRIFT`), kiểm file TSV nhãn khớp manifest.
   - `package`: ghi ra `.partial` rồi mới `rename` (không để lại ZIP dở), từ chối ghi vào trong thư mục nguồn (`OUTPUT_MUST_NOT_BE_INSIDE_SOURCE`), cuối cùng ghi `archive_sha256` + file `.sha256`.
3. **`notebooks/colab_plate_runtime.py`** (486 dòng) — runtime YOLO cho Colab. Ba ý: (a) hằng `SEALED` = hash "đóng dấu" của manifest/runtime — lệch là dừng; (b) `payload_path` chặn đọc partition `test` **trước cả khi đụng filesystem**; (c) `extract_bundle` giải nén có allow-list, chống path traversal/symlink, kiểm dung lượng trống. Nhận xét: code chứa nhiều hàng rào hơn là logic train — vì rủi ro lớn nhất của dự án là rò rỉ dữ liệu, không phải thuật toán.
4. **`scripts/build_ocr_hard_finetune_notebook.py`** — sinh notebook OCR 20/11 từ notebook gốc `colab_ocr_m2_focused_improvement.ipynb`; hàm `sub()` thay chuỗi và **báo lỗi nếu nguồn đã lệch** (`Source drift`). Docstring ghi rõ "Does not execute Colab, train, install packages".
5. **`tests/test_vnlp_split_dataset.py`** — xem mục 4.

## 2. Vòng đời một lượt train trên Colab
```
D:\TLCN\...(dữ liệu, chỉ đọc) ──package_inputs.py──► ZIP + .sha256 (local)
        ──upload──► Drive: MyDrive/TLCN/datasets/*.zip
        ──notebook (.ipynb) mở trên Colab A100──►
             cell 1  cấu hình + cờ (RUN_TRAIN=False mặc định, TEST_LOCKED=True)
             cell 5  stage ZIP + kiểm ARCHIVE_SHA256, manifest, split
             cell 8  "gate": đo lại mô hình gốc F, phải ra đúng 523/646, nếu không dừng
             smoke 1 batch → pilot 100 step → mới bật RUN_TRAIN
             train (T1, T4…) ; mỗi epoch lưu last.pt + đồng bộ Drive (để resume)
             cổng chọn best.pt: CHỈ dùng val_real + val_tilt
        ──xuất──► Drive: MyDrive/TLCN-KLTN/artifacts/<RUN_ID>/ (best.pt, metrics.csv, summary.json, results.md)
        ──tải về, tính SHA──► ghi sổ
```
Chứng cứ trong notebook `colab_ocr_hard_finetune_20261118.ipynb` (42 cell): `RUN_ID = "OCR-HARD-FT-20261118-001"`, `F_SHA256 = 6ac518ec…`, `EPOCHS = 8`, `LEARNING_RATE = 2e-5`, `BATCH_SIZE = 32`, `SEED = 20261006`, `RUN_ARMS = ("T1","T4")`, `RUN_TRAIN = False` (người dùng tự bật). Với notebook này, "cổng chọn `best.pt`": `val_real` ≥ 523 đúng **và** edit ≤ 333 đồng thời `val_tilt` tốt hơn F.

**Ghi sổ** (luật số 6 của dự án): `docs/nhat-ky-thuc-nghiem-colab.md` (mọi lượt chạy), `artifacts/train-ledger-20261117/runs.csv` (sổ 25 lượt, 28 cột: cấu hình, dữ liệu, seed, GPU, SHA checkpoint, quyết định…).

**Vì sao local chỉ CPU/AMD** (đo được: CLAUDE.md ghi máy chỉ có GPU AMD, không có CUDA): PyTorch/Ultralytics ở đây dựa CUDA → train local không thực tế; local dùng cho xử lý dữ liệu, suy luận (CPU), đánh giá, báo cáo. App ở local đo: profile 640: 79 ms, 1280: 251 ms (CPU, từ CLAUDE.md, chưa tự đo lại hôm nay).

**Vì sao nhiều venv** (đọc `requirements/*.txt` của `D:\app`): detector cần `ultralytics==8.3.241`, `numpy==2.2.6`, `Pillow==11.0.0`; OCR cần `numpy==1.26.4`, `Pillow==10.2.0`, `timm==0.9.16`, `pytorch-lightning==2.2.0.post0`. **Hai bộ phiên bản xung đột** (numpy 2.x vs 1.x) → mỗi mô hình một venv. Thực tế có **3 venv**: `.venv-detection`, `.venv-ocr`, và `.venv-ui` (giao diện Streamlit, không import Torch). Bài giao nói "hai venv" — chính xác là hai venv cho model + một cho UI.

## 3. App `D:\app` — luồng từ ảnh đến chuỗi biển (chỉ đọc code, không chạy)
Cấu hình `app_config.json`: detector `models/detection/best.pt`, `inference_profile: standard1280`, `confidence 0.25`, `nms_iou 0.7`, `max_det 300`, `crop_margin 0.0`, OCR `models/ocr/best.pt`, mỗi worker có `python` riêng (`.venv-detection/…`, `.venv-ocr/…`), `worker_timeout_seconds 180`. SHA tính lại hôm nay: `models/detection/best.pt` = `cdc80f9f…` (**D6**), `models/ocr/best.pt` = `873e62db…` (**T4**) — khớp `config.py` (`OCR_T4_CHECKPOINT_SHA256`) và CLAUDE.md.

Luồng (`app.py` UI → `pipeline/service.py::ModelService.run_images`):
```
bytes ảnh ─► kiểm dung lượng ≤20MB, định dạng JPG/PNG/WebP, ≤40M pixel
  ─► decode_image_bytes: cv2.imdecode → RGB uint8, ĐÚNG MỘT LẦN (bỏ EXIF xoay)
  ─► lưu source-rgb.npy
  ─► WorkerClient (subprocess, JSON Lines qua stdin/stdout) ─► detection_worker.py
        detection_views('standard1280') → 1 view toàn ảnh, input 1280
        prepare_detection_tensor: letterbox pad 114, CHW /255
        model(inp) → single_class_nms(conf floor, iou=0.7, max_det=300)
        inverse_boxes: đưa khung về toạ độ ảnh gốc → clip → crop_xyxy
  ─► crop_image(rgb, crop_xyxy) cho từng khung (crop_margin = 0)
  ─► WorkerClient ─► ocr_worker.py (batch 16)
        repack_rgb: CC-DBSCAN tách hàng, ghép 2 hàng thành 1 dải (không tách được → fallback giữ nguyên)
                    + JPEG q95 khứ hồi (khớp cache lúc train)
        prepare_ocr_tensor: fit-pad 64×192 pad 114, CHW /255, 2x−1
        PARSeq-Ti (AR + 1 lần refine) → softmax → decode → chuỗi + score
  ─► overlay.png (khung + id + conf + chuỗi), results.json/csv, journal
```
Điểm kiến trúc đáng nhớ:
- **Worker là tiến trình con riêng** (client.py): mỗi worker chạy bằng python của venv riêng; UI không import Torch. Timeout → `_terminate()`.
- **Chốt an toàn**: `config.py` có `OCR_TRUSTED_REPACK_CHECKPOINTS` (whitelist SHA M2/F/T4); `ocr_repack.config_from_checkpoint` từ chối nếu `RepackConfig` lệch (`OCR_REPACK_CONFIG_DRIFT`) hoặc `vendor/ocr_dbscan_repack_runtime.py` đổi hash (`OCR_REPACK_SOURCE_DRIFT`). Tức: **tiền xử lý lúc suy luận phải y hệt lúc train**, kiểm bằng hash.
- **Không có biển → không gọi OCR** ("Không phát hiện biển số; OCR không được gọi").
- Profile có 4 loại: `standard640/960/1280`, `tiled640` (cắt ô; thử và dừng vì làm tăng khung nhầm).

### Chỗ tài liệu của app còn cũ (đã thấy hôm nay)
- `README.md` (v2026.11.02.1) ghi detection là "YOLO11n augmentation B" (SHA `0ddd9fb2…`) và OCR là M2 → **cũ**: file thực tế là D6/T4.
- `MODEL_STATUS.json` (recorded 2026-10-07) ghi detector YOLO11s, `checkpoint_sha256: null`, `local_model_inference_run: false` → **cũ**.
- Nhật ký (OCR-T4-APP-WHITELIST-20261118) cũng ghi: T4 nạp thử được, **chưa mở app, chưa chạy pytest, chưa cập nhật README/MODEL_STATUS**. Số hiện hành lấy từ nhật ký thực nghiệm + SHA file.
- Chưa xác minh: độ chính xác của T4 *trong app* (chưa đánh giá lại).

## 4. pytest trong `tests/` (~45 file; mỗi test bảo vệ một "hợp đồng")
Chạy minh họa hôm nay (basetemp ở scratchpad, `-p no:cacheprovider`): `tests/test_calculate_sha256.py` + `tests/test_vnlp_split_dataset.py` → **5 passed in 0.12 s**; không ghi vào thư mục dữ liệu. (Chỉ 2 file này; không chạy cả bộ — CLAUDE.md ghi chưa kiểm một lệnh chạy toàn bộ.)

1. `test_calculate_sha256.py` — "abc" phải ra `ba7816bf…15ad` (vector chuẩn của SHA-256). Bảo vệ: công cụ kiểm file không âm thầm sai.
2. `test_vnlp_split_dataset.py` — 4 test:
   - kết quả chia nhóm **không phụ thuộc thứ tự đầu vào** (xáo trộn rồi chia lại vẫn y nhau) và đúng 80/10/10 trên fixture 100 ảnh;
   - cạnh giữa hai ảnh cùng nhóm bắc qua nhóm khác → `RETAINED_EDGE_CROSSES_GROUPS`;
   - ảnh trùng nội dung (cùng `image_sha256`) rơi vào hai split → `EXACT_CONTENT_LEAKAGE`;
   - id trùng / nhóm khổng lồ → lỗi. **Bảo vệ: chống rò rỉ giữa train/val/test** — thứ làm số liệu đáng tin.
3. `test_colab_plate_runtime.py` (cần torch, **không chạy hôm nay**) — `payload_path` với partition `test` phải ném lỗi *trước khi* `Path.resolve` được gọi (test dùng `patch` để chứng minh); đường dẫn `../`, `C:/`, `a\b` bị từ chối; ZIP lạ bị từ chối trước khi giải nén; `resume` bị từ chối nếu cấu hình lệch.
Nhận xét: các test này kiểm **hàng rào an toàn dữ liệu**, không kiểm "mô hình đúng bao nhiêu %". Độ chính xác nằm ở nhật ký/artifacts, không ở pytest. `D:\app\tests\` (11 file `test_*.py`) là bộ test riêng của app; nhật ký ghi venv OCR không có pytest.

## 5. Tra đồ thị graphify
- Mở **`graphify-out/GRAPH_REPORT.md`** (đầu file: Community Hubs; mục God Nodes dòng ~250, Knowledge Gaps dòng ~1107, Suggested Questions dòng ~1112). **Không đọc nguyên `graph.json`**: hôm nay nặng 9,1 MB (6.979 nút, 16.216 cạnh, dựng 20/11/2026) — CLAUDE.md còn ghi bản cũ 2.687 nút / ~3,7 MB (14/11) → khi con số lệch, tin file hiện tại.
- Mẫu truy vấn: `graphify-out/truy-van-mau.md` (`graphify query "…"`, `graphify explain "D6 (detector)"`, `graphify path A B`, và `python -I -X utf8 graphify-out/p3_query.py <id_nút> --edges` để thấy split/n_samples/nhãn).
- Hạn chế (ghi trong chính file đó): truy vấn BFS đôi khi lẫn nút nhiễu; câu "app đang dùng gì" cho kết quả kém. Graph **không phủ code**; muốn xem code thì đọc file. `mau-thuan-nguon.md` = 18 chỗ nguồn mâu thuẫn.
- Quy trình đúng: graph để **định hướng**, rồi mở file gốc xác nhận.

## 6. Quy tắc làm việc an toàn
1. Không sửa dữ liệu/nhãn/split/model/app gốc; làm trên bản sao. 2. Test khóa (đã mở 1 lần); chọn mô hình bằng validation. 3. Không train/cài/tải khi chưa được yêu cầu. 4. Tách **đo được / đề xuất / chưa xác minh**. 5. Không mở app, không chụp giao diện khi chưa hỏi. 6. Sau mỗi lượt chạy ghi sổ. 7. Thư mục tạm (`.pytest-*`, `.tmp*`, `docx_*qa*`, `qa_*`) **không xóa/dọn** khi chưa được yêu cầu, không dùng làm nguồn số liệu. 8. `D:\ChatGPT\TLCN-KLTN` có git (`git status` thấy toàn `??`, 1 commit) dù CLAUDE.md viết "không phải git repo" → vẫn **không commit** khi chưa được yêu cầu.
- Mẫu hình "hàng rào bằng code": cờ `--allow-test`, `TEST_LOCKED=True`, `SEALED` hash, whitelist SHA, ghi `.partial` rồi rename.

## 7. Bản vẽ cần nhớ (tự vẽ lại được là đạt bài)
Ảnh → decode RGB (1 lần) → [detector D6, profile 1280, conf 0,25, NMS 0,7] → khung → crop (margin 0) → [CC-DBSCAN repack + JPEG q95] → [PARSeq-Ti T4, 64×192] → chuỗi + score. Mỗi khối model chạy ở **worker/venv riêng**.

## 8. Ví dụ cụ thể cho từng phần (bổ sung theo yêu cầu sinh viên)
Mỗi phần có 3 loại ví dụ: **(a) theo dấu một đầu vào qua code thật**, **(b) "muốn làm X thì mở file nào"**, **(c) một test/hàng rào bảo vệ điều gì bằng đầu vào/đầu ra**. Số trong ví dụ (a) của mục 8.3 là **giả định minh họa** (ảnh 1920×1080, khung do tôi chọn); các phép tính là thật, tôi tính lại bằng đúng công thức trong `core/image_ops.py`.

### 8.1 Nhóm script
- (a) Theo dấu một lệnh: gõ `python scripts/calculate_sha256.py file.zip` → `main()` parse `file` → `sha256_file(path)` đọc 1 MiB/lần → `print(hexdigest)` ra 64 ký tự hex. Đầu vào `b"abc"` luôn ra `ba7816bf…15ad`.
- (b) "Muốn biết VNLP chia train/val/test thế nào" → mở `scripts/vnlp_split_dataset.py` (đầu file: `RATIOS = (8/10, 1/10, 1/10)`, `SEED = 20260923`, hàm `assign_groups`). "Muốn biết sao ra notebook OCR 20/11" → `scripts/build_ocr_hard_finetune_notebook.py`. "Muốn sửa app duyệt ảnh khó" → `scripts/hard_case_review.py` + `hard_case_review_ui.html`. "Muốn dựng Chương 3 ra Word" → `scripts/thesis_md2docx.py`.
- (c) Hàng rào: `package_inputs.py` với `--split test` mà không có `--allow-test` → dừng với `TEST_GATE_CLOSED`, chưa mở ảnh nào.

### 8.2 Vòng đời train Colab
- (a) Theo dấu **một con số cấu hình**: `EPOCHS = 8` nằm ở dòng 112 của `scripts/build_ocr_hard_finetune_notebook.py` → được ghi vào cell 1 của `notebooks/colab_ocr_hard_finetune_20261118.ipynb` → dòng 1280 của builder dùng `CosineAnnealingLR(optimizer, T_max=EPOCHS)` → mỗi lần chạy xuất `summary.json`/`results.md` (tôi chưa mở các file xuất này để xác nhận có ghi `EPOCHS`) → hàng tương ứng trong `artifacts/train-ledger-20261117/runs.csv` (cột `so_epoch`). Một số, bốn nơi.
- (b) "Muốn đổi số epoch/learning rate cho lượt sau" → thay ở **builder** (nguồn) rồi build lại notebook, chứ không sửa tay `.ipynb` (file sinh ra từ builder; sửa tay sẽ lệch nguồn). Việc này chỉ là đề xuất; chưa ai bảo làm. "Muốn biết lượt nào dùng seed nào" → `runs.csv`, cột `seed`. "Muốn biết checkpoint tải về có đúng không" → tính SHA bằng `calculate_sha256.py`, so với `F_SHA256`/cột `duong_dan_checkpoint_sha256`.
- (c) Hàng rào: `colab_plate_runtime.check_resume_fingerprint` — resume với `batch=4` trong khi lượt cũ `batch=8` → ném lỗi "resume" (đây chính là `test_resume_rejects_config_drift`). Ý nghĩa: không "nối" hai lượt train khác cấu hình rồi coi là một.

### 8.3 Luồng app — đi theo MỘT ảnh qua code thật
Giả định: người dùng nạp ảnh `xe.jpg` 1920×1080 (nhẹ hơn 20 MB, JPEG), có một biển nằm ở toạ độ ảnh gốc khoảng (900,180)–(1050,240).
1. `pipeline/service.py::ModelService.run_images` kiểm kích thước byte ≤ 20 MB, định dạng JPEG, 1920×1080 = 2,07 triệu pixel ≤ 40 triệu.
2. `core/image_ops.py::decode_image_bytes` → mảng RGB `uint8` (1080, 1920, 3), lưu `source-rgb.npy` vào `outputs/<run_id>/image-001/`.
3. `workers/detection_views.py::detection_views(1080, 1920, 'standard1280')` → đúng **1 view** toàn ảnh, `input_size = 1280`.
4. `core/image_ops.py::letterbox((1280,1280))`: `ratio = min(1280/1080, 1280/1920) = 0,6667`; ảnh co thành 1280×720; đệm trên/dưới `(1280−720)/2 = 280` pixel màu 114. `affine = {sx: 0.6667, pad_top: 280, pad_left: 0}`.
5. `detection_worker.handle_predict`: `model(tensor)` → `single_class_nms(conf ≥ 0,25, IoU 0,7)`. Giả sử model trả khung trên canvas (600,400)–(700,440).
6. `inverse_boxes` đưa về ảnh gốc: x = 600/0,6667 = **900**; y = (400−280)/0,6667 = **180**; x2 = 1050; y2 = (440−280)/0,6667 = **240**. → `clip_and_validate_box` → `get_integer_crop_box` (floor/ceil, margin 0) → `crop_xyxy = (900,180,1050,240)`.
7. `crop_image(rgb, crop_xyxy)` cắt từ **ảnh gốc** (không cắt từ canvas hay overlay): crop 150×60 → `crop-001.npy/png`.
8. `ocr_worker.handle_predict` → `repack_rgb`: CC-DBSCAN thử tách hàng; biển 150×60 gần vuông có thể là biển 2 hàng → ghép thành 1 dải; không tách được → giữ nguyên + ghi `repack_status/reason`. Rồi JPEG q95 khứ hồi.
9. `prepare_ocr_tensor` (cũng dùng `letterbox`, đích 64×192): giả sử crop sau repack vẫn 150×60: `ratio = min(64/60, 192/150) = 1,0667` → 160×64, đệm trái/phải 16 px màu 114; chia 255 rồi `2x−1` ∈ [−1,1].
10. PARSeq-Ti T4 → softmax → `tokenizer.decode` → chuỗi (ví dụ dạng `31F5724`; chuỗi này chỉ minh họa định dạng) + `score` = trung bình xác suất lớn nhất các ký tự, **không** tính EOS, **không** phải độ chính xác đã hiệu chỉnh.
11. `overlay_image` vẽ khung + `plate_id · conf · chuỗi` → `overlay.png`; ghi `result.json`, `results.csv`, `model_status.json`, `journal`.
- (b) "Muốn đổi conf mặc định" → `D:\app\app_config.json` khoá `confidence` (hiện 0.25). "Muốn biết vì sao ảnh toàn cảnh nhỏ bị bỏ sót" → `workers/detection_views.py` (profile) và `workers/detection_worker.py`. "Muốn biết app tin checkpoint nào" → `D:\app\config.py` (`OCR_TRUSTED_REPACK_CHECKPOINTS`). "Muốn biết OCR chuẩn hóa ảnh thế nào" → `core/image_ops.py::prepare_ocr_tensor`. (Chỉ đọc; không sửa file app.)
- (c) Hàng rào: nếu checkpoint OCR có `RepackConfig` khác mặc định → `config_from_checkpoint` ném `OCR_REPACK_CONFIG_DRIFT`; app từ chối chạy thay vì cho ra chuỗi sai âm thầm.

### 8.4 pytest — vào/ra cụ thể
- `test_calculate_sha256.py`: vào file chứa `b"abc"` → ra đúng `ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`. Sai một ký tự hex → test đỏ → công cụ kiểm file bị hỏng.
- `test_vnlp_split_dataset.py::test_group_integrity_...`: vào 100 ảnh `i0..i99`, mỗi 2 ảnh một nhóm (`g0..g49`). Ra: `assign_groups` cho 50 nhóm → **40 train / 5 validation / 5 test** nhóm (tôi chạy lại hôm nay: Counter ra đúng 40/5/5), tức ảnh 80/10/10; xáo trộn thứ tự đầu vào vẫn cho cùng kết quả.
- `test_rejects_duplicate_content_across_partitions`: vào: lấy một ảnh train và một ảnh test, gán **cùng `image_sha256`** → ra: `validate_partition` ném `EXACT_CONTENT_LEAKAGE`. Bảo vệ: cùng một bức ảnh không được vừa học vừa thi.
- `test_colab_plate_runtime.py::test_test_payload_guard_...` (cần torch, không chạy hôm nay): vào `{'partition':'test'}`, và `Path.resolve` bị thay bằng hàm ném `AssertionError` → ra: `ValueError` chứa "test" mà **`resolve` chưa được gọi** → chứng minh chặn đọc test xảy ra trước mọi truy cập file.
- (b) "Muốn biết luật chống rò rỉ có đang được kiểm không" → `tests/test_vnlp_split_dataset.py`, `tests/test_vnlp_build_leakage_graph.py`. "Muốn thêm hàng rào mới" → viết test dạng: vào xấu → `pytest.raises(match='MÃ_LỖI')` (đề xuất, chưa làm).

### 8.5 graphify
- (a) Theo dấu một câu hỏi: "SHA của detector trong app?" → `graphify-out/truy-van-mau.md` Câu 4 gợi ý lệnh `python -I -X utf8 graphify-out/p3_query.py model_d6`. Tôi chạy hôm nay: ra nút `D6 (detector)`, `sha256 = cdc80f9f…124e1e`, nguồn `docs/tong-hop-cac-luot-train-2026-11-08.md` (bảng Detection, dòng 14), ghi chú "Trong nhật ký D6 gọi là M1". → Mở file nguồn đó xác nhận → so với `sha256` của `D:\app\models\detection\best.pt` (đã tính: khớp).
- (b) "Muốn biết bảng nào trong báo cáo dùng số 78→3" → `graphify query` / `p3_query.py metric_det-d5-bg109-fp-c025 --edges`. "Muốn danh sách chỗ nguồn mâu thuẫn" → `graphify-out/mau-thuan-nguon.md`. "Muốn nhìn các cụm lớn" → `GRAPH_REPORT.md` đầu file.
- (c) Giới hạn có thật: `truy-van-mau.md` Câu 4 ghi lệnh `graphify query` hỏi chung "mô hình đang dùng trong app" trả về nút OCR M2 cũ → câu hỏi chung chung dễ ra kết quả nhiễu; phải hỏi bằng id nút cụ thể rồi đối chiếu file gốc.

## 9. Câu hỏi kiểm tra (đáp án thêm sau khi sinh viên làm xong)
1. Kể 5 nhóm script và cho mỗi nhóm một ví dụ tiền tố.
2. Vì sao `calculate_sha256.py` đọc từng khối 1 MiB? SHA dùng để làm gì trong vòng đời train?
3. `package_inputs.py` chặn đọc test bằng cách nào? Kể 3 lỗi `*_DRIFT`/`LEAKAGE` nó kiểm.
4. Kể thứ tự vòng đời một lượt train, từ dữ liệu local đến dòng ghi sổ.
5. Cổng chọn `best.pt` của notebook OCR 18/11 dùng tập nào và tuyệt đối không dùng tập nào?
6. Vì sao app tách `.venv-detection` và `.venv-ocr`? Có mấy venv thực tế?
7. Vẽ luồng ảnh → chuỗi biển số trong app, nêu conf/NMS/profile và thứ tự crop → repack → OCR.
8. Vì sao app kiểm SHA/`RepackConfig` của checkpoint OCR? Điều gì hỏng nếu bỏ?
9. `test_vnlp_split_dataset.py` đang bảo vệ điều gì? Hai test pytest đó nói gì về độ chính xác mô hình?
10. README/MODEL_STATUS của app ghi gì cũ? Số hiện hành lấy ở đâu? Và khi muốn tra "D6 giảm nhận nhầm bao nhiêu" thì dùng công cụ nào, đọc gì trước?
