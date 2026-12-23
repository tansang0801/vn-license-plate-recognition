# Chạy baseline OCR YOLO11n + DBSCAN trên Colab A100

Notebook thực thi: [colab_ocr_yolo11n_dbscan.ipynb](D:/ChatGPT/TLCN-KLTN/notebooks/colab_ocr_yolo11n_dbscan.ipynb).
Các helper và metadata đối chiếu dataset đã nhúng vào notebook, không cần upload thêm file Python.
Đây là nhánh OCR ký tự mới; các notebook detection và PARSeq hiện có được giữ nguyên.

**Chưa thể train bằng ZIP OCR transcript hiện tại.** Model này cần bbox và class của từng ký tự
trên ảnh crop biển số. Cần chuẩn bị annotation đã kiểm trước khi bật GPU. Notebook chặn package
thiếu annotation, không tự suy ra bbox từ chuỗi nhãn hoặc dùng nhãn draft như ảnh âm tính.

## Chuẩn bị dữ liệu

Package ZIP chứa `manifest.json` và các ảnh crop có đường dẫn tương đối theo manifest.
Có thể đặt tất cả trong một thư mục gốc bên trong ZIP. Không gộp test vào ZIP train/validation.

Manifest dùng `schema_version: "ocr-char-dataset/1"`, `dataset_version`, `parent_manifest_sha256`,
`alphabet`, `records`. Parent manifest được khóa theo phiên `20261005-v001-rd`:
`b386faefc3073a201a95501ee07cfdd5b3a0cfbe5c6467ad4ad36fe082c40a44`.

Alphabet34 theo đúng thứ tự: `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`.
`D=13`, `J=18`, `Đ=33`. Không thay Đ thành D, không thêm I/O/W.

Mỗi record cần các trường sau:

| Trường | Nội dung |
|---|---|
| `image_id`, `group_id` | ID ảnh và nhóm gốc, đối chiếu metadata parent |
| `image`, `image_sha256`, `width`, `height` | Đường dẫn ảnh crop, hash và kích thước native |
| `split`, `source_kind` | `train` / `validation`; nguồn `cropped` |
| `text` | Transcript gốc; nếu cần sửa nhãn phải có amendment/version riêng |
| `layout` | `one_row`, `two_rows`, hoặc `unknown` nếu chưa xác minh |
| `annotation_status` | `accepted`, `needs_review`, hoặc `draft` |
| `characters` | Danh sách bbox/class/order đã review; chưa có thì để danh sách rỗng và không đặt `accepted` |

Mỗi character cần `char_id`, `class_id`, `character`, `bbox_xyxy_native: [x1,y1,x2,y2]`,
`row_index`, `reading_index`. Bbox dùng pixel trên ảnh native; chỉ số bắt đầu từ0.
Đọc hàng trên trước, trong hàng từ trái sang phải. Với record `accepted`, phải đủ ký tự,
chuỗi nối theo `reading_index` phải bằng `text`, và layout/hàng phải được xác minh.
Không dùng tọa độ của ảnh đã resize cho bbox native.

Phiên chính thức đối chiếu đủ646 ảnh validation; chỉ các ảnh accepted được export vào
YOLO train/val. **Exact accuracy và CER vẫn tính toàn646 ảnh OCR validation**, kể cả ảnh
chưa có character boxes. Số lượng train accepted và support từng class được báo riêng.
Generated train và Data6 chưa được tự động nhập vào nhánh này.

Pilot có thể bật `DIAGNOSTIC_SUBSET=True` để dùng tập con thực sự đã gán nhãn.
Nếu chủ động chấp nhận lớp chưa xuất hiện, bật `ALLOW_PARTIAL_ALPHABET=True`;
không coi kết quả này là baseline đầy đủ. Chế độ chính thức mặc định chặn lớp train thiếu.
Ảnh EXIF orientation khác1 cần xử lý bằng một phiên dữ liệu có tọa độ tương ứng;
không sửa xoay ảnh tại chỗ rồi giữ nguyên hash/bbox.

## Thứ tự chạy

1. Upload notebook vào Colab, chọn A100 và phiên riêng cho OCR ký tự. Sửa đường dẫn ZIP,
   SHA256, `RUN_ID` và `GPU_BUDGET_HOURS`. Mọi phase mặc định tắt.
2. Bật `RUN_SETUP`, chạy setup, restart runtime. Tắt setup, chạy lại cấu hình và cell helper.
   Môi trường được pin torch2.9.1/torchvision0.24.1/cu126, Ultralytics8.3.241,
   NumPy2.2.6 và sklearn1.6.1. Cell inventory phải pass trên runtime thật.
3. Bật mount, environment, stage, validate và preview. Xem overlay bbox/class/thứ tự đọc.
   Mọi lỗi hash, mapping, split, group, annotation phải được giải quyết trước bước GPU.
4. Bật tải pretrained, smoke FP32 rồi AMP, và resume probe. Probe dùng tập con nhỏ thật,
   ngắt ở ranh giới epoch và mở process mới để resume; không dùng điểm probe làm kết quả.
5. Chạy pilot thời gian/VRAM trước khi bật `RUN_TRAIN`. Fresh run cần ID mới.
   Pilot chỉ là đo các batch dùng thử, chưa phải ước lượng một epoch bằng stock trainer.
6. Sau train, bật detector validation, inference và ablation. Bật benchmark riêng để đo batch1.
   Bật export để lưu preflight, kết quả và biểu đồ lên Drive. Nên export sau khi run đã tạo;
   export vào một run ID chưa train sẽ làm fresh-run collision gate chặn ID đó.

Khi Colab mất phiên: giữ `RUN_ID` và toàn bộ cấu hình train/dataset, stage lại vào local disk,
chạy lại readiness và các gate preflight, đặt `RESUME=True`. Notebook lấy generation đã kiểm
hash trên Drive; optimizer, scaler, scheduler, live model, EMA và RNG được lưu riêng.
Epoch đang chạy dở sẽ chạy lại từ checkpoint epoch đã commit. Không tuyên bố trajectory
bit-identical với worker prefetch. Không resume bằng stock `best.pt` hoặc `last.pt` đã strip.

## Kết quả được tạo khi chạy

| Kết quả | Vị trí trong output |
|---|---|
| Loss train/val, precision, recall, mAP theo epoch | Run: `results.csv`, `results.png`, các plot của trainer |
| Checkpoint train tiếp và model chọn theo validation fitness | `weights/resume-last.pt`, `weights/selection-best.pt` |
| mAP50, mAP50–95 và plot ký tự | Evaluation: `detector/`; chỉ subset có bbox |
| Prediction từng ảnh, trạng thái/fallback C0/C1/C2 | `ablation/predictions-validation-C*.csv`, `ordering-validation-C*.json` |
| Exact accuracy, CER, edit counts, layout support, thứ tự ký tự | `ablation/validation-summary.json`, `results.md` |
| Biểu đồ accuracy/CER và overlay lỗi trên ảnh thật | `ablation/figures/` |
| Candidate/NMS/error ledger và hash model/cohort/cache | `cache/cache-receipt.json`, `frozen-boxes.json` |
| Latency FP32 batch1, p50/p95,20 warmup,3 lượt validation | `benchmark/latency.csv`, `latency-summary.json` |

C0 chỉ sort-x; C1 dùng khoảng cách hàng; C2 dùng DBSCAN với fallback C1/C0 có ghi lý do.
Ba nhánh dùng cùng frozen predicted boxes, không dùng GT length/layout để inference,
không xóa noise để làm đẹp chuỗi. Exact/CER tính cả ảnh lỗi và không detection.
Chỉ số thứ tự ký tự dùng matching bbox độc lập class với IoU≥0,5; strict cần đủ box và đúng
thứ tự, còn pairwise chỉ tính các cặp đã match và luôn kèm support.

So PARSeq: điền CSV `image_id,ground_truth,prediction` của cùng cohort vào cấu hình rồi bật
`RUN_PARSEQ_COMPARISON`. Điểm lịch sử79,57%/CER6,53% không được coi là kết quả nhánh mới.
Import CSV chỉ so chất lượng; notebook chưa đo tốc độ PARSeq cùng điều kiện. Không dùng
throughput batch lớn cũ để kết luận nhánh mới nhanh/chậm hơn.

Test cuối dùng ZIP riêng với654 ảnh và cần bật cả `RUN_TEST`, `FROZEN_FOR_TEST`, SHA256.
Khóa model/tham số trước đó, không dùng test để chọn threshold. Output test nằm trong
`test-final/`, tên CSV/summary ghi rõ test. Metadata test nhúng chỉ gồm ID/hash/group/kích thước,
không chứa transcript hay pixel test.

## Kiểm chứng khi tạo notebook

Sửa setup ngày01/11: Colab Python3.13.16 báo `ipython 7.34.0 requires jedi, which is not installed`.
Setup hiện pin thêm `jedi==0.19.2` trước `pip check`. Nếu đang mở bản notebook cũ đã cài xong
các package khác, chạy cell sau ngay trong Colab để bổ sung đúng dependency thiếu:

```python
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "jedi==0.19.2"], check=True)
subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
```

Khi thấy `No broken requirements found.`, restart runtime, đặt `RUN_SETUP=False`, chạy lại
mục1/2 và tiếp tục mục4. Không cần cài lại toàn bộ Torch cho lỗi thiếu Jedi này.
Jedi0.19.2 có hỗ trợ Python3.13 theo [changelog chính thức](https://pypi.org/project/jedi/0.19.2/).
Điều đó không thay thế environment/smoke test của toàn bộ stack OCR trên A100.

Nếu Colab có nhiều distribution OpenCV (`opencv-python` và `opencv-python-headless`),
inventory ghi lại các phiên bản cài đặt cùng phiên bản `cv2` thực sự được nạp và kiểm
thao tác resize/chuyển màu. Việc có nhiều metadata wheel tự nó không còn chặn cell.
Giữ `environment.json` để đối chiếu phiên chạy thực tế; nguồn `cv2` có thể khác bản
`opencv-python` đã pin do các distribution cùng cung cấp module `cv2`.

Notebook đã được kiểm schema/cú pháp, hash helper nhúng và fixture CPU về data, geometry,
ordering, metric, checkpoint/resume state. **Chưa chạy GPU, train, hoặc benchmark A100**.
Các phase Colab opt-in phải pass với package bbox thật trước khi báo kết quả thí nghiệm.
Chi tiết lệnh và kết quả ở [VERIFICATION.md](D:/ChatGPT/TLCN-KLTN/artifacts/ocr-character-notebook-20261101-v001/VERIFICATION.md).

Sau khi sửa helper, chạy builder rồi verifier để notebook không nhúng phiên cũ:

```powershell
python scripts/build_ocr_char_notebook.py
python scripts/verify_ocr_char_notebook.py
```
