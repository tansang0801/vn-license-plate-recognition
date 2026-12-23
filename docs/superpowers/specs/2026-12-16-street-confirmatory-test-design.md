# Đặc tả thiết kế: Tập test đường phố Việt Nam độc lập (150 ảnh) và đánh giá xác nhận ngoài miền cho mô hình cuối D6 & toàn quy trình D6 + T4

- **Ngày lập:** 16/12/2026 (Asia/Saigon)
- **Trạng thái:** Đặc tả thiết kế đã chốt đầy đủ theo quyết định của người dùng (150 ảnh gồm cả cảnh nền khó có vật thể giống biển; chỉ chấm mô hình cuối `D6` và `D6 + T4`; tự động tuyển chọn/kiểm chứng video ở Giai đoạn 2; gán nhãn theo Cách 1: nháp trực quan mù model → người dùng duyệt cuộn 15 trang × 10 ảnh).
- **Kho mã nguồn:** `d:\ChatGPT\TLCN-KLTN` (chỉ đọc đối với `D:\app` và toàn bộ dữ liệu gốc).
- **Thư mục dữ liệu độc lập mới:** `D:\TLCN\street-test-independent-202612-v001`

---

## 1. Bối cảnh và Mục tiêu Học thuật

Trong báo cáo khóa luận hiện tại (`docs/tieu-luan/noi-dung/chuong-4.md` v13 và `artifacts/thesis-stats-20261215/stats_report.md`):
1. Hai tập test khóa cũ (`VNLP test` 3.722 ảnh mở ngày 09/11/2026 và `archive8 OCR test` 654 biển mở ngày 10/11/2026) đều thuộc miền ảnh đăng kiểm chụp gần, đã mở đúng một lần và **đóng băng vĩnh viễn**.
2. Tập 162 ảnh đường phố hiện có (`D:\TLCN\street-eval-20261106-v001`, 18 video, 361 biển) là **tập phát triển ngoài miền**: đã dùng để chọn `D6` và cấu hình ứng dụng, đồng thời có `110/162` ảnh mang nhãn đề xuất chưa kiểm thủ công; chế độ chia ô `tiled640` cũng chưa từng được đo với `D6`.
3. Khả năng chống nhận nhầm nền hiện mới đo trên `109` ảnh nền BDD100K nước ngoài (nhãn rỗng đề xuất, chưa đại diện cho biển hiệu/chữ số tiếng Việt ngoài đường phố); mô hình nhận dạng cuối `T4` chưa có số đo trên tập test khóa; và toàn quy trình `D6 + T4` chưa được đo trên ảnh đường phố toàn cảnh 100% kiểm thủ công.

### 1.1 Mục tiêu của phân hệ này
Xây dựng **tập test đường phố Việt Nam độc lập hoàn toàn mới gồm đúng `150` ảnh** từ **`20` video YouTube mới `1080p`** (`~120–125` ảnh giao thông có biển số thật + `~25–30` ảnh nền khó đường phố Việt Nam có `0` biển số nhưng chứa các vật thể dễ nhầm như biển hiệu, số điện thoại, số nhà, biển báo, băng-rôn, chữ sơn trên xe/tường), kiểm chứng **0% rò rỉ** với toàn bộ dữ liệu cũ, thực hiện gán nhãn trung thực 2 bước (**Cách 1**: AI nhìn ảnh gốc tạo nhãn nháp mù model `AI_visual_review` / `human_confirmed = false` → người dùng trực tiếp duyệt cuộn `15` trang × `10` ảnh trên web cục bộ để kiểm tra/chỉnh sửa và xác nhận lên `100% human_confirmed = true`), niêm phong (`seal.json`) kèm đăng ký trước (`preregistration.json`), rồi **chạy suy luận xác nhận đúng 1 lần duy nhất trên CPU** cho đúng bộ mô hình cuối đang triển khai trong `D:\app`:
- **Khâu phát hiện (`D6`):**
  - Chuẩn Ultralytics ở `imgsz = 1280` và `imgsz = 640` (`conf = 0,25`, `NMS = 0,70`, `IoU = 0,50`) để đối chiếu đồng chuẩn với Bảng 4.11.
  - Qua tiến trình `DetectionWorker` của `D:\app` trên **cả 4 cấu hình ứng dụng**: `standard640`, `standard960`, `standard1280`, `tiled640` (`tile_size = 512`, `overlap = 0,2`).
- **Khâu toàn quy trình End-to-End (`D6 + T4`):**
  - Qua đúng chuỗi `DetectionWorker` → `core.image_ops.crop_image` → `OCRWorker` của `D:\app` trên cả 4 cấu hình ứng dụng (`standard1280` làm cấu hình đường phố chính; đối chiếu có cặp với mặc định `standard640`, `tiled640` và `standard960`), chấm trên tập biển đọc rõ thuộc bảng 34 ký tự (`ocr_eval_eligible`), đồng thời đo số khung nhận nhầm `FP` bị đẩy vào OCR trên toàn tập 150 ảnh và riêng trên nhóm `~25–30` ảnh nền khó `0` biển.
  - Kèm phép đo chẩn đoán **`T4` độc lập trên ảnh cắt thẳng từ bbox GT `ocr_eval_eligible`** trong cùng lượt chạy duy nhất để tách rõ sai số do khâu Phát hiện và sai số do khâu Nhận dạng.
- **Không chạy các mô hình cũ (`D5`, `F`, `M0`, `M2`)** trên tập test khóa này.
- *(Tách riêng ở tầng phát triển, chạy trước khi niêm phong tập test mới)*: Đo bổ sung cấu hình `tiled640` của `D6` trên 162 ảnh phát triển cũ (`D:\TLCN\street-eval-20261106-v001`) bằng `scripts/benchmark_app_profiles_street.py`.

### 1.2 Quy tắc bất biến
1. **Không sửa dữ liệu gốc và không sửa `D:\app`:** Chỉ đọc đối với `data/`, `D:\TLCN\detection`, `D:\TLCN\derived\*`, `D:\TLCN\street-train-google-20261106-v001`, `D:\TLCN\street-eval-20261106-v001`, `D:\TLCN\hard-cases\*`, `D:\Plate-Data-derived\*` và `D:\app`.
2. **Không chạm hai tập test khóa cũ:** Không đọc ảnh, không chạy lại suy luận và không thêm kiểm định trên `VNLP test` (3.722 ảnh) hay `archive8 OCR test` (654 biển).
3. **Tuyển chọn ảnh nền khó và gán nhãn mù 100% đối với model (`human_confirmed = true` trước niêm phong):**
   - Tuyệt đối **không chạy `D6` hay `T4`** để săn ảnh khó hay gợi ý khung/chữ trong suốt Giai đoạn 2 và Giai đoạn 3 (tránh thiên lệch chọn mẫu và thiên lệch neo khung). Các ảnh `0` biển có vật thể giống biển được chọn hoàn toàn bằng quan sát trực quan nội dung cảnh đường phố trước khi chạy model.
   - Bản nháp trực quan do AI tạo ở Bước 3A bắt buộc lưu `annotation_origin = "AI_visual_review"`, `human_confirmed = false`, `annotation_status = "in_review"`. Chỉ thao tác bấm xác nhận của người dùng trên trình duyệt ở Bước 3B mới nâng bản ghi lên `annotation_origin = "human_review"`, `human_confirmed = true`, `annotation_status = "complete"`.
4. **Không cài gói mới, không huấn luyện lại, niêm phong trước và chạy test đúng 1 lần duy nhất.**

---

## 2. Tài nguyên Cố định và Cấu trúc Thư mục

### 2.1 Hai tệp trọng số cuối của ứng dụng `D:\app` (kiểm SHA-256 nghiêm ngặt)

| Mã gọi | Vai trò | Đường dẫn tuyệt đối | SHA-256 đầy đủ |
|---|---|---|---|
| `D6` (`Det_M1`) | Bộ phát hiện biển số cuối của `D:\app` | `D:\app\models\detection\best.pt` | `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e` |
| `T4` (`OCR_T4`) | Bộ nhận dạng ký tự cuối của `D:\app` | `D:\app\models\ocr\best.pt` | `873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed` |

Môi trường thực thi sẵn có trên máy (0 cài thêm gói):
- Python hệ thống (`python`): `pytest 9.1.1`, `numpy`, `scipy`, `PIL`, `cv2`, `yt-dlp`, `ffmpeg 9.0.2`.
- Venv phát hiện: `D:\app\.venv-detection\Scripts\python.exe` (PyTorch CPU + Ultralytics 8.3.241 + OpenCV + SciPy).
- Venv nhận dạng: `D:\app\.venv-ocr\Scripts\python.exe` (PyTorch CPU + PARSeq + scikit-learn DBSCAN).

### 2.2 Cấu trúc thư mục độc lập
1. **Dữ liệu và nhãn tập test đường phố độc lập:** `D:\TLCN\street-test-independent-202612-v001\`
   - `youtube-video-list.json` — danh sách `20` video YouTube `1080p` mới đã qua kiểm tra trực quan biển không bị làm mờ và `0` trùng `video_id`/URL lịch sử (`schema: "youtube-street-video-list/2"`).
   - `nguon-video.csv` — nhật ký đoạn cắt thực tế đã tải (`video_id`, `segment`, `height`, `url`, `channel`, `location`, `time_of_day`).
   - `videos/` — các tệp `.mp4` đoạn cắt (`yt_<video_id>_seg<k>_<start>-<end>.mp4`).
   - `frames/` — đúng `150` ảnh khung hình `.jpg` (`JPEG quality = 95`, cạnh dài tối đa `1920 px`).
   - `frames-manifest.json` — biên bản trích khung kèm `SHA-256` từng video và từng ảnh.
   - `leak-check-report.json` — biên bản đối chiếu rò rỉ 0% trên 100% tập dữ liệu lịch sử.
   - `queue.json`, `records/<image_id>.json`, `history.jsonl`, `gallery.html` — dữ liệu nhãn và lịch sử chỉnh sửa nguyên tử.
   - `label-audit-report.json` — biên bản kiểm toán nhãn sau khi người dùng duyệt xong `15` trang (`100% human_confirmed = true`).
   - `seal.json` — bản niêm phong bất biến toàn bộ `150` ảnh và nhãn trước khi mở khóa chạy 1 lần.
2. **Kết quả đánh giá xác nhận khóa 1 lần:** `d:\ChatGPT\TLCN-KLTN\artifacts\test-holdout-results\`
   - `street_holdout_access.jsonl` — sổ cái ghi nhận mở khóa tập test đường phố độc lập (chặn cứng mọi nỗ lực chạy suy luận lần thứ 2 trên cùng `seal_sha256`).
   - `street-confirmatory-<YYYYMMDDTHHMMSSZ>/`
     - `preregistration.json` — ghi và kiểm hash **trước** khi giải mã ảnh test đầu tiên.
     - `raw_predictions.json` — toàn bộ dự đoán thô mức ảnh/khung/crop của lượt chạy duy nhất (phục vụ tái kiểm thống kê chỉ-đọc `--recompute-only` mà không bao giờ chạy lại model).
     - `det_per_image.csv`, `det_per_video.csv` — số đếm `TP, FP, FN` từng ảnh (kèm cờ ảnh giao thông có biển vs ảnh nền khó `0` biển) và từng video cho Ultralytics `640/1280` cùng 4 cấu hình ứng dụng của `D6`.
     - `e2e_per_plate.csv` — kết quả từng biển `ocr_eval_eligible` của `D6 + T4` qua cả 4 cấu hình ứng dụng.
     - `e2e_spurious_fp_ocr.csv` — chi tiết các khung nhận nhầm `FP` bị đẩy vào `T4` (chuỗi sinh ra, `ocr_score`, loại cảnh `0` biển hay có biển).
     - `gt_crop_ocr_diagnostic.csv` — kết quả `T4` trên ảnh cắt thẳng từ bbox GT `ocr_eval_eligible`.
     - `summary.json`, `stats_report.md` — tổng hợp toàn bộ ước lượng điểm, KTC 95% cluster bootstrap, kiểm định có cặp giữa các cấu hình ứng dụng (Wilcoxon + hoán vị chính xác + Holm).

---

## 3. Tuyển chọn 20 Video, Trích 150 Khung (Gồm Cảnh Nền Khó Giống Biển) và Kiểm Rò Rỉ 0%

### 3.1 Tiêu chí tự động lọc và kiểm chứng trực quan `20` video mới (theo ủy quyền của người dùng)
1. **Độc lập nguồn tuyệt đối:** Không trùng `video_id` (11 ký tự YouTube) hoặc URL với toàn bộ **45 `video_id` YouTube lịch sử** đã quét trong dự án (`22` video trong `street-eval-20261106-v001`, `22` video trong `ai-hard-find-20261116/sources.csv`, `1` video trong `docs/`) và mọi URL trong `street-train-google-20261106-v001`, `hard-cases\*`, `ocr-finetune-pack-20261118`, `val-hard-*`, `val-street-*`. Ưu tiên kênh YouTube mới.
2. **Chất lượng kỹ thuật:** Xác minh bằng `yt-dlp --dump-json --no-download` có luồng `height >= 1080`; khi tải đoạn cắt chỉ nhận tệp thực tế `>= 720p` (ưu tiên `1080p` `H.264/avc1`); kiểm trực quan khung trích xác nhận **biển số không bị chủ kênh làm mờ** (nếu phát hiện video làm mờ biển số thì loại toàn bộ video đó và thay bằng video mới trước khi gán nhãn).
3. **Cơ cấu phân tầng `150` ảnh trên `20` cụm video (`group_id`):**
   - **Thời điểm:** `12` video ban ngày (`day`) và `8` video ban đêm (`night`).
   - **Vùng miền & góc máy:** Kết hợp TP.HCM, Hà Nội, miền Trung (Đà Nẵng / Huế / Nha Trang), miền Tây / Quốc lộ; gồm cả POV xe máy, dashcam ô tô và góc đi bộ phố thương mại.
   - **Cơ cấu hai nhóm cảnh trong `150` ảnh:**
     - **Nhóm A — Giao thông có biển số thật (`~120–125` ảnh):** Phương tiện lưu thông/dừng đèn đỏ/đỗ ven đường có biển 1 hàng và 2 hàng ở nhiều cự ly.
     - **Nhóm B — Cảnh đường phố `0` biển số nhưng giàu vật thể nhìn khá giống biển (`~25–30` ảnh `hard_negative_lookalike`):** Khung cảnh đường phố/vỉa hè/giao lộ/mặt tiền cửa hàng Việt Nam hoàn toàn **không có biển số xe nào**, nhưng có mật độ cao các cấu trúc chữ–số khung chữ nhật dễ gây nhận nhầm như bảng hiệu cửa hàng, biển số điện thoại, biển số nhà/ngõ, biển tên đường/biển chỉ dẫn giao thông, hộp đèn LED ban đêm, băng-rôn khuyến mãi. **Bắt buộc chọn mù trước khi chạy `D6` (tuyệt đối không chạy `D6` để lọc ảnh có FP).**

### 3.2 Trích khung sắc nét và chống trùng nội bộ toàn cục (`scripts/extract_street_test_frames.py`)
- Mỗi video YouTube (`yt_<video_id>_seg<k>_...`) thuộc duy nhất một cụm `group_id = "street_yt_<video_id>"`.
- Bước cửa sổ tối thiểu `step_s >= 4.0` giây, trong mỗi cửa sổ lấy `5` ứng viên và giữ khung có phương sai `Laplacian` cao nhất.
- **Chống trùng toàn cục:** So `dHash 16×16` (256 bit) của khung mới với **toàn bộ các khung đã giữ trước đó trên mọi đoạn và mọi video**; loại bỏ ngay nếu khoảng cách Hamming `<= 20` bit.
- Cạnh dài tối đa `1920 px` (`cv2.INTER_AREA` nếu nguồn 2K/4K), ghi `.jpg` chất lượng `95`, chốt tổng số khung đưa vào hàng đợi đúng **`150` ảnh**.

### 3.3 Kiểm rò rỉ 0% toàn diện (`scripts/verify_street_test_zero_leak.py`)
Quét **100% toàn bộ tệp (không đặt `limit` lấy mẫu)** trên cả tệp ảnh rời lẫn tệp ảnh bên trong `.zip` của 6 nguồn lịch sử:
1. `street_train_d6`: `D:\TLCN\street-train-google-20261106-v001` (`images/`, `excluded-editorial/`, metadata CSV/JSON).
2. `street_eval_dev`: `D:\TLCN\street-eval-20261106-v001` (`frames/`, `youtube-video-list.json`, `nguon-video.csv`).
3. `hard_cases_all`: Toàn bộ 11 thư mục con trong `D:\TLCN\hard-cases\*`.
4. `vnlp_source`: Toàn bộ `D:\TLCN\detection` (không chạm thư mục holdout đã khóa `split-v1\holdout`).
5. `ai_hard_find`: `d:\ChatGPT\TLCN-KLTN\artifacts\ai-hard-find-20261116` (`frames/`, `images/`, `refs/`, `sources.csv`).
6. `ocr_t4_supplement_and_eval`: `d:\ChatGPT\TLCN-KLTN\artifacts\ocr-finetune-pack-20261118` (quét trực tiếp cả ảnh bên trong `ocr_extra_train_clean_20261118.zip` — 939 ảnh — và `ocr_eval_pack_20261118.zip`), `artifacts/val-hard-*`, `artifacts/val-street-*`, và `D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd`.

- **Điều kiện ĐẠT cổng rò rỉ (`PASS`):** `video_id_overlaps == 0`, `url_overlaps == 0`, `sha256_overlaps == 0`, `dhash_le20_external_overlaps == 0`, `dhash_le20_internal_pairs == 0`, và mọi nguồn đều có `reference_counts > 0`.

---

## 4. Schema Nhãn `street-test-record/1` và Quy trình Gán nhãn Cách 1 (15 Trang Cuộn)

### 4.1 Hợp đồng dữ liệu `street-test-record/1`
Mỗi tệp `records/<image_id>.json` lưu thông tin một khung ảnh trong `150` ảnh:
- **Cấp ảnh (`record`):**
  - `schema`: `"street-test-record/1"`
  - `image_id`, `source_path`, `image_sha256`, `width`, `height`, `source_dataset`, `group_id`, `split: "test"`
  - `time_of_day`: `"day"` | `"night"`
  - `has_lookalike_distractors`: `bool` (đánh dấu ảnh có biển hiệu/chữ số/vật thể dễ nhầm với biển số; bắt buộc `true` đối với các ảnh nền khó `0` biển của Nhóm B, kèm mô tả ngắn trong `note`, ví dụ `"bảng hiệu số điện thoại, số nhà, hộp đèn chữ nhật"`)
  - `annotation_status`: `"pending"` | `"in_review"` | `"complete"` | `"excluded"`
  - `labels_complete_for_classes`: `[0]`
  - `class_checks`: `{"0": {"by": "<reviewer>", "kind": "ai" | "human", "at": "...", "source": "..."}}`
  - `objects`: danh sách hộp biển số thật (`[]` đối với ảnh `0` biển)
  - `revision`, `history`, `note`
- **Cấp đối tượng biển số (`objects[i]`):**
  - `object_id` (`"r1"`, `"r2"`, …), `class_id: 0`, `class_name: "plate"`, `bbox_xyxy: [x1, y1, x2, y2]` (`0 <= x1 < x2 <= width`, `0 <= y1 < y2 <= height`)
  - `annotation_origin`: `"AI_visual_review"` (khi ở bước nháp 3A) → `"human_review"` (sau khi người dùng xác nhận ở bước 3B, lưu vết `source_origin: "AI_visual_review"`)
  - `human_confirmed`: `false` (bước 3A) → `true` (bước 3B)
  - `readability`: `"readable"` | `"unreadable"`
  - `out_of_alphabet`: `bool`
  - `ocr_eval_eligible`: `bool` — tính tất định bằng `(readability == "readable") and (not out_of_alphabet)`
  - `plate_text`: chuỗi chuẩn hóa Unicode `NFC` viết hoa (`Đ != D`)
  - `layout`: `"1_row"` | `"2_row"` | `"unknown"`

### 4.2 Quy tắc bất biến cấp đối tượng (`OCR_ALPHABET` 34 ký tự + trường hợp biên)
Bảng ký tự chuẩn của mô hình OCR ứng dụng (`D:\app\config.py`):
`OCR_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"` (34 ký tự, chuẩn hóa `NFC`).

| Trường hợp biển số thật | `readability` | `out_of_alphabet` | `plate_text` | `layout` | Đưa vào GT Phát hiện? | `ocr_eval_eligible` (Mẫu số E2E / OCR?) |
|---|---|---|---|---|---|---|
| **1. Biển đọc rõ chuẩn** | `"readable"` | `false` | Chuỗi NFC dài `4..15`, **100% ký tự thuộc `OCR_ALPHABET`**, không `?` | `"1_row"` hoặc `"2_row"` | **Có** | **`true`** |
| **2. Biển thật đọc rõ nhưng có ký tự ngoài bảng 34 ký tự** *(ví dụ `I, O, W` trên biển đặc thù/ngoại giao/xe nước ngoài)* | `"readable"` | `true` | Chuỗi NFC viết hoa dài `2..25`, mọi ký tự `ch.isalnum()`, không `?`, **bắt buộc có ≥ 1 ký tự ngoài `OCR_ALPHABET`** | `"1_row"` hoặc `"2_row"` | **Có** | **`false`** *(tách minh bạch khỏi mẫu chấm OCR)* |
| **3. Biển thật nhưng mờ/nhỏ/lóa/che khuất không đọc chắc đủ 100% ký tự ngay trên khung hình này** | `"unreadable"` | `false` | Bắt buộc `""` | `"1_row"`, `"2_row"` hoặc `"unknown"` | **Có** | **`false`** |

### 4.3 Quy trình 2 bước Cách 1 và Công cụ Duyệt Cuộn 15 Trang (`scripts/street_test_label_tool.py` + `.html`)
1. **Bước 3A — Tạo nhãn nháp trực quan mù model (`reviewer_kind = "ai"`):**
   - Agent xem trực tiếp từng khung hình gốc trong `150` ảnh (tuyệt đối **không gọi `D6` hay `T4`**), xác định các hộp biển số thật (hoặc xác nhận ảnh nền khó `0` biển + ghi nhận loại vật thể giống biển trong `note`), cắt phóng đại vùng hộp để đọc chuỗi ký tự rõ, và ghi qua `StreetTestLabelStore` với `reviewer_kind = "ai"`.
   - Server cưỡng bức `annotation_origin = "AI_visual_review"`, `human_confirmed = false`, `annotation_status = "in_review"` (cấm cứng `reviewer_kind == "ai"` đặt `"complete"` hoặc `human_confirmed = true`).
2. **Bước 3B — Người dùng duyệt cuộn `15` trang × `10` ảnh trên `http://127.0.0.1:8775` (`reviewer_kind = "human"`):**
   - **Chế độ Duyệt Cuộn Theo Trang (10 ảnh/trang — mặc định):** Mỗi trang hiển thị `10` thẻ ảnh rõ nét; mỗi thẻ gồm ảnh toàn cảnh vẽ sẵn các khung đánh số `#1, #2...` (hoặc huy hiệu nổi bật `"ẢNH NỀN KHÓ 0 BIỂN — CÓ VẬT THỂ GIỐNG BIỂN"` kèm ghi chú vật thể giống biển để người dùng kiểm nhanh xem có sót biển thật nào ở xa không) + cột **Live Crop 4×** từng biển kèm ô sửa trực tiếp `plate_text`, `readable`/`unreadable`, `1_row`/`2_row`, `day`/`night` + nút **`[Sửa/Vẽ thêm khung trên Canvas 800%]`** ngay trên thẻ đó.
   - Cuối mỗi trang 10 ảnh có nút **`[✓ Tôi đã xem kiểm cả 10 ảnh trang này — Xác nhận Hoàn thành & Sang trang kế]`** (`POST /api/batch_decision` với `expected_revision` từng ảnh và `reviewer_kind = "human"`), chuyển đồng loạt 10 ảnh đã kiểm sang `annotation_origin = "human_review"`, `human_confirmed = true`, `annotation_status = "complete"`.
   - Chế độ `--gallery` xuất `gallery.html` tĩnh cho toàn bộ 150 ảnh để lưu hồ sơ kiểm tra trực quan.

---

## 5. Niêm phong, Đăng ký trước và Thiết kế Thống kê (Chỉ `D6` & `D6 + T4`)

### 5.1 Bước phát triển tách riêng trước khi niêm phong
Chạy tách riêng trên **162 ảnh phát triển cũ** (`D:\TLCN\street-eval-20261106-v001`):
- `D:\app\.venv-detection\Scripts\python.exe -X utf8 scripts\benchmark_app_profiles_street.py --profiles standard640 standard960 standard1280 tiled640 --tag m1-app-with-tiled`
- Lưu vào `artifacts/street-eval-results/`, không chạm tập test 150 ảnh mới.

### 5.2 Kiểm toán nhãn và Tạo `seal.json` (`scripts/seal_street_test.py`)
Chỉ tạo `seal.json` khi `verify_street_test_zero_leak.py` và `audit_street_test_labels.py` cùng đạt `PASS`:
- Đúng `150` bản ghi `"complete"` (`0` `"pending"`, `0` `"in_review"`, `0` `"uncertain"`), thuộc $G = 20$ cụm video (`min_complete_videos = 18`).
- Có tối thiểu `20` ảnh `"complete"` thuộc nhóm nền khó `0` biển (`len(objects) == 0` và `has_lookalike_distractors is True`).
- `100%` đối tượng trong mọi bản ghi `"complete"` có `annotation_origin == "human_review"` và `human_confirmed is True`; `0` cặp khung trong cùng ảnh có `IoU >= 0.80`.

### 5.3 Quy tắc ghép khung và chấm điểm (cho `D6` và `D6 + T4`)
1. **Ghép khung Phát hiện trên toàn bộ biển vật lý GT ($G_{\text{all}}$):**
   - Ghép tham lam 1–1 theo `(-confidence, pred_idx)` với `IoU >= 0,50` (phá hòa theo `(-IoU, gt_idx)`) trên **toàn bộ** hộp GT vật lý trong ảnh.
   - Trên ảnh `0` biển (`|G_{\text{all}}| = 0`), mọi khung dự đoán có `conf >= 0,25` đều là `FP` (và ảnh có $\ge 1$ khung `FP` được tính vào `images_with_fp`).
2. **Chấm điểm Toàn quy trình `D6 + T4` trên tập con `ocr_eval_eligible` ($G_{\text{ocr}} \subseteq G_{\text{all}}$):**
   - Giữ nguyên ánh xạ ghép 1–1 từ Bước 1 (không ghép lại trên riêng $G_{\text{ocr}}$).
   - Ảnh cắt đưa vào `OCRWorker` dùng đúng `core.image_ops.crop_image(rgb, d["crop_xyxy"])` của `D:\app`.
   - Biển $g \in G_{\text{ocr}}$ phát hiện đúng (`TP`) được tính `e2e_exact = 1` nếu chuỗi dự đoán khớp chính xác $y_g$; nếu bỏ sót (`FN`), `e2e_exact = 0`, `edit_distance = |y_g|` trong `E2E Corpus CER`, và `plate_macro_cer = 1,0` trong `E2E Macro CER`.
   - Mọi khung `FP` (không khớp biển vật lý nào) bị đẩy sang `OCRWorker` được thống kê vào `spurious_fp_to_ocr_per_image` (chung 150 ảnh và tách riêng trên nhóm ảnh nền khó `0` biển).

### 5.4 Phân cấp Thống kê trong `preregistration.json` (`seed = 20261110`, `2.000` lần cluster bootstrap theo $G$ cụm video)
1. **Tầng 1 — Ước lượng xác nhận chính của mô hình cuối `D6` và `D6 + T4` (KTC 95% cluster bootstrap bách phân vị `2,5%–97,5%`):**
   - *Phát hiện `D6`:* `Precision`, `Recall`, `F1`, `FP/ảnh` (trên toàn bộ `150` ảnh) và `FP/ảnh` + tỉ lệ `images_with_fp` (riêng trên nhóm ảnh nền khó `0` biển có vật thể giống biển) cho Ultralytics (`1280`, `640`) và 4 cấu hình ứng dụng (`standard640`, `standard960`, `standard1280`, `tiled640`).
   - *Toàn quy trình `D6 + T4`:* `E2E Exact`, `E2E Corpus CER`, `E2E Macro CER`, `spurious_fp_to_ocr_per_image` và độ trễ CPU (`det_ms`, `ocr_ms`, `total_ms` — `mean / median / p95`) tại cấu hình đường phố chính `standard1280` và 3 cấu hình còn lại (`standard640`, `standard960`, `tiled640`).
2. **Tầng 2 — Kiểm định có cặp giữa các cấu hình ứng dụng của `D6 + T4` trên ảnh đường phố `1080p`:**
   - Dùng kiểm định **Wilcoxon signed-rank hai phía theo cụm video** (làm tròn hiệu `12` chữ số thập phân trước xếp hạng + hoán vị dấu chính xác `k <= 22`, $\alpha = 0,05$) kèm hiệu chỉnh **Holm ($m = 3$)** trên 3 cặp cấu hình trọng tâm cho hai chỉ số `Detection F1` (trên các video có `all_gt > 0`) và `E2E Exact` (trên các video có `eligible_gt > 0`):
     1. `standard1280` vs `standard640` (đánh giá mức tăng hiệu năng đường phố khi nâng trần từ mặc định 640 lên 1280),
     2. `tiled640` vs `standard640` (đánh giá hiệu quả thực tế của tùy chọn chia ô `tiled640` đang mở trên giao diện ứng dụng so với mặc định 640),
     3. `tiled640` vs `standard1280` (đối chiếu chia ô `640` với toàn ảnh `1280` đặt cạnh đánh đổi `FP/ảnh` và độ trễ CPU).
3. **Tầng 3 — Phân tầng chẩn đoán khai trước (chỉ KTC 95% cluster bootstrap, không chạy p-value):**
   - Phân rã `D6` và `D6 + T4` (`standard1280` & `standard640`) theo: `Ban ngày` vs `Ban đêm`; loại cảnh (`giao thông có biển` vs `nền khó 0 biển có vật thể giống biển`); chiều cao biển (`< 20 px`, `20–40 px`, `>= 40 px`); bố cục (`1_row` vs `2_row`).
   - **Chẩn đoán `T4` độc lập trên crop cắt thẳng từ bbox GT `ocr_eval_eligible`:** Đo `Exact Accuracy` và `CER` của `T4` khi có khung cắt chuẩn, từ đó định lượng chính xác bao nhiêu phần trăm lỗi của `D6 + T4` đến từ khâu Phát hiện và bao nhiêu đến từ khâu Nhận dạng.

---

## 6. Thực thi Suy luận Khóa 1 Lần (`scripts/run_street_confirmatory_test.py`)

1. **Cổng an toàn 5 bước trước khi đọc ảnh đầu tiên:**
   - Bắt buộc truyền cờ `--i-understand-street-test-is-final`.
   - Kiểm tra `street_holdout_access.jsonl`: từ chối ngay (`TEST_ALREADY_UNLOCKED`) nếu đã có lượt mở khóa cho `seal_sha256` này (trừ chế độ chỉ-đọc `--recompute-only <run_dir>` đọc từ `raw_predictions.json` mà không nạp ảnh hay model).
   - Kiểm khớp 100% `seal.json` trên toàn bộ `150` ảnh và `150` tệp JSON nhãn.
   - Kiểm khớp `SHA-256` của 2 tệp trọng số `D6` (`cdc80f9f…`) và `T4` (`873e62db…`).
   - Ghi `preregistration.json` và dòng `"unlock_started"` vào `street_holdout_access.jsonl` trước khi đọc ảnh đầu tiên.
2. **Suy luận CPU gọn trong 1 lượt duy nhất (~2 phút CPU):**
   - *Nhánh Ultralytics (`D:\app\.venv-detection`):* Chạy `D6` ở `imgsz = 1280` và `imgsz = 640` (`conf = 0,25`, `iou = 0,70`, `max_det = 300`, `device = "cpu"`).
   - *Nhánh `DetectionWorker` (`D:\app\.venv-detection`):* Chạy `D6` qua 4 profile `standard640`, `standard960`, `standard1280`, `tiled640` (`conf = 0,25`, `iou = 0,70`, `max_det = 300`), trích `.npy` crop tạm bằng `core.image_ops.crop_image` cho các khung phát hiện và bộ crop cắt từ bbox GT `ocr_eval_eligible`.
   - *Nhánh `OCRWorker` (`D:\app\.venv-ocr`):* Chạy duy nhất `T4` trên toàn bộ `.npy` crop của 4 profile + bộ crop GT `ocr_eval_eligible`.
3. **Hậu kiểm (`verification-before-completion`) & khóa sổ:** Kiểm tra `0 NaN/Inf`, tái tính chỉ-đọc khớp `0.00e+00`, ghi `"completed"` vào `street_holdout_access.jsonl`, xóa thư mục `.npy` tạm.

---

## 7. Lộ trình Thực thi và Các Mốc Dừng Duyệt

| Giai đoạn | Nội dung thực hiện | Cổng kiểm chứng & Mốc dừng người dùng |
|---|---|---|
| **Giai đoạn 1** | Hoàn tất Spec này và Kế hoạch TDD chi tiết (`writing-plans`). | **MỐC DỪNG 1 (Hiện tại):** Người dùng duyệt Spec + Plan. |
| **Giai đoạn 2** | Viết TDD bộ trích khung & kiểm rò rỉ → tự động tuyển chọn, kiểm chứng trực quan `20` video `1080p` mới (0 mờ biển, 0 trùng 45+ ID cũ), tải đoạn cắt, trích đúng `150` ảnh (gồm `~25–30` ảnh nền khó `0` biển có vật thể giống biển, chọn mù model) → chạy kiểm rò rỉ 100% toàn dự án. | Kiểm chứng `leak-check-report.json` đạt `PASS` (`0%` rò rỉ) + pass unit tests (báo cáo danh sách 20 video kèm kết quả Giai đoạn 3A để người dùng duyệt một lượt trên web). |
| **Giai đoạn 3** | Viết TDD schema & web tool duyệt cuộn 15 trang × 10 ảnh → **Bước 3A:** AI gán nháp trực quan mù model cho 150 ảnh (`human_confirmed = false`) → **Bước 3B:** Mở `http://127.0.0.1:8775` để người dùng cuộn duyệt 15 trang, chỉnh sửa nếu cần và xác nhận `100% human_confirmed = true` → chạy `audit_street_test_labels.py` & xuất `gallery.html`. | **MỐC DỪNG 3:** Người dùng duyệt xong 15 trang trên trình duyệt; kiểm chứng `100% human_confirmed = true`, `150` ảnh `"complete"`, `0` khung đè. |
| **Giai đoạn 4** | Chạy tách riêng `tiled640` trên 162 ảnh dev cũ → tạo `seal.json` + `preregistration-preview.json` → viết TDD bộ thống kê & runner → chạy `code-review-and-quality` và `scientific-thinking-scholar-evaluation`. | **MỐC DỪNG 4:** Toàn bộ unit tests & 2 vòng thẩm định đạt; dừng chờ người dùng ra lệnh mở khóa chạy test 1 lần. |
| **Giai đoạn 5** | Chạy `run_street_confirmatory_test.py --i-understand-street-test-is-final` đúng 1 lần cho `D6` & `D6 + T4` trên CPU → kiểm chứng `--recompute-only` lệch `0.00e+00`, `0 NaN/Inf` → ghi nhật ký `docs/nhat-ky-thuc-nghiem-colab.md`. | **MỐC DỪNG 5:** Báo cáo kết quả xác nhận; dừng chờ người dùng yêu cầu mới sang Giai đoạn 6. |
| **Giai đoạn 6** *(Chỉ khi có yêu cầu)* | Dùng `scientific-thinking-scholar-evaluation` + `avoid-ai-writing` + `quy-tac-viet-bao-cao.md` cập nhật khóa luận, chạy `pytest tests/test_thesis_math.py`, dựng `chuong-4-v14.docx` và `cuon-hoan-chinh-v7.docx`. | **MỐC DỪNG 6:** Xác minh `.docx` XML, khối `<!-- NGUON -->` và nhật ký viết báo cáo. |
