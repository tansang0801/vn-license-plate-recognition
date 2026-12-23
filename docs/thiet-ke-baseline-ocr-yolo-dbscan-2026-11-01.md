# Thiết kế baseline OCR ký tự YOLO11n + DBSCAN

Ngày thiết kế: **01/11/2026**, Asia/Saigon. Trạng thái: **thiết kế, chưa triển khai hoặc thực nghiệm**. Lượt này chỉ đọc hồ sơ/metadata/code và nguồn kỹ thuật, viết tài liệu; không sửa notebook/model/dataset, gán nhãn, cài package, tải weights hoặc train.

## 1. Quyết định và câu hỏi thực nghiệm

Người dùng đã chọn pipeline:

**Detector biển số hiện có → crop → YOLO11n phát hiện/nhận dạng từng ký tự → DBSCAN phân hàng → sắp thứ tự → chuỗi biển số.**

- YOLO11n ký tự có34 lớp; mỗi output gồm bbox, class và confidence.
- DBSCAN chỉ nhóm hình học theo hàng, không nhận dạng hoặc sửa ký tự.
- Một hàng đọc trái→phải; hai hàng đọc hàng trên trái→phải rồi hàng dưới trái→phải.
- Giữ Đ khác D. Không áp luật tỉnh/thành để đoán hoặc đổi ký tự.
- **PARSeq-Ti giữ làm đối chứng, không chạy như fallback mặc định.** YOLO ký tự thay recognizer khi inference phương án mới.
- Detector biển số và protocol detection hiện có không bị thay đổi. Không chuyển weights detector plate một lớp thành model34 lớp rồi gọi đó là cùng detector.

Đây là quyết định mới, **thay phần lựa chọn component→repack→PARSeq** trong [báo cáo nghiên cứu trước](danh-gia-baseline-ocr-va-gom-cum-2026-11-01.md). Tài liệu trước giữ nguyên để truy vết. Baseline ký tự chưa có checkpoint hoặc chỉ số mới.

Câu hỏi cần trả lời:

1. YOLO11n đã được huấn luyện bằng nhãn ký tự có tìm đủ và phân loại đúng ký tự trong crop Việt Nam không?
2. Với **cùng predicted boxes/classes/confidences**, DBSCAN giúp thứ tự đọc tốt hơn sort-x và rule phân hàng đơn giản không?
3. So với PARSeq-Ti, hệ thống OCR mới có trade-off accuracy/CER và latency như thế nào trên cùng cohort?

Đổi kiến trúc recognizer và thêm clustering là hai tác động khác nhau. Chênh lệch YOLO+DBSCAN so PARSeq không tự chứng minh riêng hiệu quả DBSCAN.

## 2. Hiện trạng đã đối chiếu

| Nguồn | Điều đã xác nhận và giới hạn |
|---|---|
| [Kết quả PARSeq08/10](ket-qua-baseline-ocr-2026-10-08.md), [validation metrics](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation-metrics.json), [summary notebook](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/training-summary-from-notebook.json) | PARSeq-Ti real-only đã train18 epoch; best epoch10; **514/646 exact=79,57%, CER6,53%**. Validation dùng chọn checkpoint, không phải test độc lập |
| [Archive8 contract](archive8-ocr-contract.md), [execution-contract](../artifacts/dataset-processing-20261005-v001/execution-contract.json), [amendment06/10](ket-qua-loai-anh-ocr-sau-duyet-2026-10-06.md) | Root `20261005-v001-rd`;5.211 real train +4.252 generated;646 real val;654 real test. Real-only run chưa dùng generated |
| Metadata `charset.json`, `validation.json` tại root hiện hành |34 ký tự; counts khớp. Không có bộ character boxes được xác nhận cho archive8 trong hồ sơ đã đọc |
| Notebook/helper của run, được rà trong [nghiên cứu01/11](danh-gia-baseline-ocr-va-gom-cum-2026-11-01.md) | Input PARSeq RGB64×192 fit-pad, /255 rồi2*x−1; output chuỗi; có tokenizer/head/positional adaptation. Không có tọa độ ký tự để đưa trực tiếp vào DBSCAN |
| Layout trong evaluation PARSeq |646 unknown, support một/hai hàng bằng0. Chưa có thống kê lỗi thứ tự hàng đã xác minh |
| [QA data6](data6_original_quality_review_2026-10-03.md), [hồ sơ mapping](superpowers/plans/2026-10-03-data6-ocr-execution.md) | Có bbox cũ nhưng mapping/class18 và semantic readiness chưa giải quyết. Không là nguồn ký tự sẵn sàng tự nhập vào nhánh mới |

Root OCR được kế thừa:

```text
D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd
```

Trong các hồ sơ OCR được kiểm chưa có run YOLO ký tự/DBSCAN. Không tuyên bố đã quan sát mọi phiên Colab bên ngoài workspace. Những dòng “chưa train” trong báo cáo06/10/contract xử lý cũ không thay kết quả train08/10.

**Nghi vấn ảnh–nhãn cần giữ riêng:** mục2.4 của báo cáo01/11 ghi ảnh `e6786f08…1515ec86`, manifest `60LD02277`, prediction/quan sát hình ảnh gần `51F19537`. Đây chưa là quyết định sửa nhãn. Giữ toàn bộ artifact và điểm PARSeq lịch sử; nếu sau này có adjudication thì tạo amendment/version, kiểm graph/leakage và đánh giá mọi arm trên cùng nhãn mới. Không tự sửa trong lượt thiết kế này.

Hiện có metrics tổng, notebook output, CSV lịch sử train và ảnh minh họa; CSV prediction đủ646 mẫu và checksum checkpoint đầy đủ từ Drive còn cần lấy khi triển khai so sánh. Test chưa được mở trong lượt này.

## 3. Brainstorming trong kiến trúc đã chốt

Các phương án sau chỉ là lựa chọn tích hợp bên trong YOLO ký tự+DBSCAN, không mở lại quyết định recognizer.

| Quyết định | Phương án được chọn | Lý do và giới hạn |
|---|---|---|
| Nguồn nhãn đầu tiên | Gán bbox/class trên **real train archive8**, sidecar/version riêng | Cùng miền và transcript để đối chiếu PARSeq; chưa có bbox nên cần công người kiểm |
| Tận dụng data6 | Chưa nhập | Có thể giảm công nếu sau này schema/overlap/Đ được xác minh, nhưng hiện thiếu điều kiện |
| Đặc trưng gom hàng | Baseline **cy/H của crop gốc** | Đơn giản, dễ giải thích; ảnh nghiêng nhiều hoặc hai hàng chồng khoảng y có thể thất bại |
| Deskew/residual | Chưa bật ở baseline đầu | Tự ước lượng hướng thêm giả định; chỉ mở sau error analysis, bằng ablation riêng |
| Fallback | Rule hình học C1, rồi sort-x có cờ ambiguity | Không chạy thêm recognizer; giữ mọi detection đã qua policy, không giấu noise |
| Input ký tự | Letterbox vuông320 khởi điểm;640 chỉ là challenger có điều kiện | Tách khỏi64×192 của PARSeq và640 của plate detector. Phải kiểm chiều cao bbox sau resize bằng nhãn thực |

Các lựa chọn là điểm khởi đầu để kiểm, chưa phải cấu hình đã chứng minh tối ưu. Ngân sách GPU/annotation chưa chốt không cản viết thiết kế; chúng quyết định quy mô triển khai sau pilot.

## 4. Thiết kế dataset ký tự

### 4.1. Quan hệ với dữ liệu đã khóa

Tạo annotation/version ký tự mới, trỏ về ảnh native đã có, giữ image hash, group và membership train/validation/test. Không sửa bytes/transcript/split của archive8. Không đặt annotation mới vào bản derived bất biến đang làm baseline.

Khởi đầu chỉ dùng **real train**. Generated giữ ngoài run đầu; nếu sau này dùng, cần bbox thực hoặc generator có tọa độ truy vết được và review riêng, không chia đều transcript để tạo nhãn. Không dùng generated evaluation hoặc chuyển val/test sang train để lấp lớp thiếu.

`char_train_ready` là tập con train đã được gán **đủ mọi ký tự mục tiêu và kiểm chứng**; không mặc định bằng5.211. `char_val_ready` là tập con validation có bbox hoàn chỉnh để tính mAP. `ocr_val_all` vẫn là646 ảnh/nhãn chuỗi đang khóa để tính exact/CER cho cả PARSeq và nhánh mới. Ba mẫu số phải báo riêng.

Nếu một crop có ký tự chưa xác định bbox/class, không xuất nó thành YOLO positive thiếu annotation hoặc empty-label negative. Dataset format YOLO chuẩn không tự cung cấp semantics “ignore ký tự chưa gán”. Giữ ảnh trong ledger `needs_review`, chưa nhận vào supervised character train; không xóa nó khỏi cohort OCR evaluation chỉ để đẹp điểm.

### 4.2. Mapping34 lớp

Mapping lấy trực tiếp `character_to_index` của charset hiện hành, không dùng ID từ data6 hoặc special tokens PARSeq. Detector không có blank/BOS/EOS/PAD; **nc=34**, ID0–33.

| ID | Ký tự | ID | Ký tự | ID | Ký tự |
|---:|:---:|---:|:---:|---:|:---:|
|0|0|12|C|24|Q|
|1|1|13|D|25|R|
|2|2|14|E|26|S|
|3|3|15|F|27|T|
|4|4|16|G|28|U|
|5|5|17|H|29|V|
|6|6|18|J|30|X|
|7|7|19|K|31|Y|
|8|8|20|L|32|Z|
|9|9|21|M|33|Đ|
|10|A|22|N| | |
|11|B|23|P| | |

Chuỗi theo ID:

```text
0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ
```

Không có I/O/W trong alphabet hiện hành. Nếu nhìn thấy ký tự ngoài alphabet hoặc transcript không khớp ảnh, chuyển review; không tự ép về1/0 hoặc thêm lớp. Đặc biệt **ID18 của archive8 là J**, không thừa kế convention/class18 chưa rõ của data6.

### 4.3. Annotation schema chuẩn

Annotation master dùng JSON/JSONL hoặc bảng liên kết tương đương; YOLO TXT chỉ là định dạng export cho trainer, không đủ giữ review/order/provenance.

| Mức | Trường bắt buộc |
|---|---|
| Dataset/version | schema_version, annotation_version, source_dataset_version, source_manifest_sha256, class_map_sha256, guideline_version |
| Ảnh | image_id, image_sha256, export_relative_path, width, height, group_id, split, transcript_source, transcript_normalized |
| Bố cục | layout=`one_row/two_rows/unknown`, layout_verification, reviewer/evidence; không lấy từ Type/folder |
| Ký tự | char_id duy nhất trong ảnh, class_id, character, bbox_xyxy_native, visibility/truncation/readability, annotation_status |
| Thứ tự GT | row_index0-based trên→dưới, reading_index0-based cho toàn biển khi đã review; unknown dùng null |
| Review | reviewer, reviewed_at, status=`draft/needs_review/accepted`, reason_codes, source/evidence; lịch sử sửa |

Quy ước bbox: float `[x1,y1,x2,y2]` trong ảnh native, x sang phải/y xuống dưới, biên phải/dưới theo continuous edge;0≤x1<x2≤W,0≤y1<y2≤H. Export YOLO theo `(xc/W,yc/H,w/W,h/H)` với class ID integer. Không làm tròn nguyên tọa độ hoặc clamp hàng loạt để che bbox sai.

Validator cần kiểm: map ký tự↔ID đúng; hash/kích thước ảnh; bbox hữu hạn/đúng biên; unique char_id và reading_index; một ký tự một annotation; thứ tự đã review ghép lại bằng transcript chuẩn hóa. Nếu khác transcript thì **block annotation export và review**, không tự sửa label để pass.

Theo [format YOLO chính thức](https://docs.ultralytics.com/datasets/detect/), mỗi object là một dòng class+normalized xywh, class zero-based. Sidecar giữ các trường layout/order/uncertainty không có trong TXT. Mọi derivative phải có manifest/checksum riêng và accounting nhận/chưa nhận theo parent group/split.

### 4.4. Guideline gán ký tự

| Tình huống | Quy tắc thiết kế |
|---|---|
| Ký tự rõ | Bbox axis-aligned ôm toàn nét ký tự nhìn thấy, tránh quá nhiều nền. Không dùng khoảng cách dòng TXT làm reading order |
| Đ | Một class/một bbox gồm thân D và gạch ngang; không tách gạch thành ký tự khác hoặc đổi sang D |
| Sát nhau/dính nét | Tách bbox theo glyph đã xác minh; bbox có thể chồng nếu nét/hình học thật yêu cầu. Không tách theo connected components đơn thuần |
| Nghiêng | Bbox axis-aligned bao nét đã xoay trong frame native. Row/order được xem theo hàng trên ảnh, không sort-y toàn cục để tự tạo GT |
| Sát mép/cắt ký tự | Ghi truncated; chỉ xác nhận class khi bằng chứng đủ. Không suy nét ngoài crop hoặc vẽ amodal bbox không có cơ sở |
| Mờ/che khuất | Không dùng transcript/prediction làm bằng chứng duy nhất. Chưa xác định được→needs_review, chưa train bằng label đoán |
| Dấu chấm/gạch phân cách | Không gán class vì target normalization đã bỏ dấu. Không gộp dấu vào bbox chữ lân cận nếu tách được rõ |
| Logo/ốc vít/viền biển | Không phải ký tự đăng ký cần nhận dạng; không tự gán object34 lớp cho chúng |
| Crop thiếu/nhãn chuỗi nghi vấn | Giữ bằng chứng và trạng thái; không tự loại khỏi evaluation hoặc sửa source |

Hướng dẫn cần được thử với người gán nhãn trước khi gán rộng. Review proposal từ model là một cách tăng tốc, nhưng proposal chưa thành ground truth cho đến khi được kiểm. Không coi attention map hoặc chia đều chiều rộng theo transcript là annotation.

### 4.5. Pilot annotation và ước tính công

Đề xuất pilot **32 real train +16 real validation**, seed20261101, trước khi chọn quy mô train. Lấy theo group, bao phủ aspect ratio/độ rõ/độ sáng và alphabet từ metadata; không chỉ chọn ảnh đẹp hoặc prediction sai. Chỉ người nhìn ảnh mới xác nhận một/hai hàng; nếu thiếu một bố cục trong pilot thì bổ sung có ghi ledger, không đổi split.

Double-annotate tối thiểu8 train+4 validation trong pilot để kiểm guideline, class/order và bbox agreement; ghi danh tính vai trò review, không giả định output AI là human signoff. Báo thời gian thao tác, thời gian review, số box, lỗi class/order, unresolved và coverage. Con số48 là **pilot công việc**, không là training set được tuyên bố đủ.

```text
T_annotation ≈ N_images × median_time_per_image
             + N_reviewed × median_review_time
             + thời gian giải quyết ca bất đồng
```

Ước tính thêm theo stratum vì hai hàng/mờ có thể tốn công khác. Ký tự thiếu/hiếm, nhất là Đ/J, phải có support train và report riêng; có một ví dụ chỉ đủ kiểm wiring, không chứng minh generalization. Không xóa lớp thiếu để giữ mAP cao. Chưa có timing annotation nên chưa có ước lượng số giờ thật.

Sau pilot: mở rộng char_train_ready theo learning curve và class/layout support; mở rộng char_val_ready độc lập theo cùng membership. Muốn báo subgroup chính xác trên646 thì cần layout sidecar đầy đủ hoặc giữ unknown. Nếu chưa đủ nhãn cho detector, dừng ở trạng thái chuẩn bị dữ liệu, không chạy train từ transcript giả.

## 5. Model và preprocessing

### 5.1. Khởi tạo

YOLO11n detection, COCO pretrained `yolo11n.pt`, head34 lớp. Backbone/neck và các tensor có shape tương thích được transfer theo framework; head phân loại được tạo lại/transfer phần tương thích, phải lưu transfer report và hash weights lúc triển khai. Không dùng COCO label index như ID ký tự và không coi COCO pretrained đã đọc Đ.

Nguồn: [YOLO11 model](https://docs.ultralytics.com/models/yolo11/), [DetectionTrainer v8.3.241](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/models/yolo/detect/train.py), [model construction/transfer](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/nn/tasks.py). Giữ bản n trước; chưa thêm s hoặc recognizer khác chỉ vì có A100.

### 5.2. Hình học và output

Khởi điểm `imgsz=320`, vuông320×320, letterbox giữ aspect ratio, pad114; train/val/predict khóa rectangular behavior để nhận cùng shape đã khai báo. Trainer nhận ảnh native uint8, chuyển RGB và float /255 theo pipeline được kiểm; **không dùng normalization[-1,1] của PARSeq** và không đưa tensor đã /255 vào stock loader làm thêm lần nữa.

Transform mọi bbox theo affine thật và inverse predictions về tọa độ crop native trước clustering. Lưu resize/pad thực tế, xử lý EXIF nhất quán, kiểm overlay ở biên/asymmetric. Có thể dùng stock YOLO data pipeline nếu fixture xác nhận hình học/RGB/normalization; không coi việc đặt imgsz là đã kiểm xong. Không yêu cầu copy custom adapter S8 của plate detector khi không cần.

320 là điểm thử giảm chi phí input trên crop; không có chứng cứ tối ưu. Sau có bbox thật, profile chiều cao/rộng ký tự sau transform, nhất là ký tự nhỏ/Đ/hàng trên. Nếu ảnh320 mất nét hoặc recall ký tự nhỏ thấp, challenger duy nhất là640 với cùng dữ liệu/model. Upscale ảnh27×20 không tạo lại thông tin đã mất. Đổi resolution phải ghi thành thí nghiệm riêng, không ghép vào đóng góp DBSCAN.

Output sau inverse, trước sorting:

```text
image_id, detection_id, bbox_xyxy_native, class_id, character, confidence
```

`detection_id` gắn với chỉ số candidate nguồn/canonical order, không là GT reading_index. Lưu raw candidates và danh sách bị suppression để truy nguyên lỗi thiếu/ký tự trùng.

### 5.3. Cấu hình khởi điểm được đề xuất

| Tham số | Giá trị thiết kế | Căn cứ/điều kiện |
|---|---|---|
| Model/classes | YOLO11n, nc34, single_cls=False | Lựa chọn user và charset đã đối chiếu |
| Shape |320×320; rect=False, multi_scale=False | Đề xuất ban đầu; kiểm actual train/val/predict shape |
| Batch/nbs |32/32, accumulation mục tiêu1 | Đề xuất; kiểm warmup/effective batch và VRAM |
| Optimizer | AdamW; lr0=0.001; beta1=.9, beta2=.999; decay=.0005 theo parameter groups | Framework hỗ trợ; giá trị khởi đầu, không phải kết quả tune ký tự |
| LR | cosine; lrf=.01; warmup3 epoch, warmup_bias_lr=0 | Đề xuất; log LR thực và minimum warmup steps của framework |
| Budget | cap100 epoch; patience15; seed20261101 | Điểm khởi đầu sau đủ nhãn; cần pilot thời gian và ngân sách trước chạy |
| Selection | Best validation character mAP50–95; hòa chọn epoch sớm hơn | Không chọn checkpoint bằng test hoặc tune DBSCAN mỗi epoch |
| AMP | FP32 smoke rồi AMP FP16 nếu pass | Nêu precision train/eval riêng |
| Workers/cache | workers2, cache=False; local disk | Tăng sau số đo, không mặc định cache toàn RAM |
| Augment đầu tiên | Chỉ mild brightness hsv_v=.1; hsv_h/s=0; flip, rotation, translate, scale, shear, perspective, mosaic, mixup, copy-paste, cutmix đều0 | Thiết kế cô lập baseline; tắt cả auto Albumentations gây blur/CLAHE nếu được bật |
| Các cờ | compile=False, deterministic=True, RUN_TRAIN=False, RUN_TEST=False | Notebook thiết kế, chưa chạy |

Các giá trị số mới là đề xuất. Không sao chép quy tắc S8 về budget4 giờ hoặc final EMA sang run ký tự. Run này có budget riêng chưa chốt. [Default config bản pin](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/cfg/default.yaml) và [optimizer code](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/engine/trainer.py) được dùng kiểm khả năng đặt explicit args; tránh optimizer=auto đổi phương pháp theo số iteration.

Trong [metrics.py bản pin](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/utils/metrics.py), fitness detection đặt trọng số1 cho mAP50–95. Dùng annotated_val cố định cho detector selection; tính thêm OCR exact/CER với C1 cố định để theo dõi, không dùng sweep DBSCAN mỗi epoch để chọn checkpoint. Nếu stock trainer ghi đè best khi metric hòa, selection adapter phải lưu checkpoint-index và giữ bản sớm nhất theo quy tắc của thiết kế; không mặc định tên best.pt luôn thể hiện tie rule đã chọn.

Rotation nhỏ có thể hữu ích nhưng chỉ mở sau khi có lỗi cho thấy cần; augmentation phải cập nhật bbox và giữ chữ đủ đọc, không flip trái/phải hoặc trên/dưới. Validation/test không augmentation.

## 6. Confidence, NMS và cache cho ablation

Tách hai mục đích:

1. **Detector AP chuẩn:** evaluator class-aware, confidence floor0.001, NMS IoU0.7, max_det300, IoU matching sweep0.5:0.95; ghi rõ FP32/shape và lớp có support. Đây là cấu hình báo AP/selection, không phải ngưỡng xuất chuỗi.
2. **OCR operating point:** top1 class/candidate, confidence khởi điểm0.25, **class-agnostic NMS IoU0.5**, giữ đủ detections, max_det300 như trần tài nguyên. Không cắt về số ký tự GT hoặc độ dài biển “hợp lệ”.

NMS không phân lớp ở operating point giúp tránh một glyph bị in thành hai ký tự khi hai class cạnh tranh trên cùng vị trí; rủi ro suppress nhầm hai chữ thật có bbox chồng phải kiểm trên pilot. Đề xuất tune confidence nhỏ `{.15,.25,.35}` trên validation bằng C1 cố định, còn NMS policy/IoU khóa trước ablation. Không thay riêng threshold cho C2 để tạo lợi ích giả. Nếu đổi policy sau pilot thì version cache và chạy lại tất cả arm.

Nguồn [NMS code Ultralytics](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/utils/nms.py) và [validator](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/models/yolo/detect/val.py) cho phép phân biệt class-aware/agnostic. Không đồng nhất AP chuẩn với precision/recall tại operating point.

Để tie-break tái lập: pipeline OCR định nghĩa stable greedy NMS theo key `(-score,class_id,y1,x1,y2,x2,raw_candidate_index)` trên CPU hoặc implementation tương đương được kiểm; IoU>threshold thì suppress. Không đổi score bằng epsilon theo class để ưu tiên một chữ. Ties của [torchvision NMS](https://docs.pytorch.org/vision/0.24/generated/torchvision.ops.nms.html) không được bảo đảm giống CPU/GPU; sort output sau NMS không khôi phục candidate đã bị chọn khác. Phần deterministic NMS là thiết kế cần triển khai/đo, không tuyên bố stock NMS đã có tie policy đó.

Sau chọn checkpoint/operating point, đóng băng cache bbox/class/confidence native cho mọi image_id, hash cache/config. **C0/C1/C2 dùng cùng cache byte-identical**, cùng NMS và không sửa class. Ghi số box trước/sau confidence/NMS; nếu chạm trần tài nguyên thì đánh dấu overflow, không coi model chỉ dự đoán tối đa10 ký tự. Không có detection tạo empty-string result có status, vẫn được chấm OCR.

## 7. DBSCAN và khôi phục thứ tự

### 7.1. Feature cơ sở và số cụm

Với bbox native, tính `cx=(x1+x2)/2`, `cy=(y1+y2)/2`, `z=cy/H_native`. Chạy DBSCAN Euclidean1D trên các z của **một crop**, không gom ký tự của nhiều biển/ảnh chung. Không lấy H320 hoặc chiều cao có padding làm denominator.

Thiết kế pilot: `eps∈{.03,.06,.10}`, `min_samples∈{2,3}`; khởi điểm `.06/2`. Đây là6 cấu hình nhỏ để kiểm, không là tham số paper chứng minh đúng. Chọn theo OCR validation và failure accounting, freeze trước test. Không dùng default min_samples5 vì một hàng có thể ít hơn5 ký tự.

[DBSCAN1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.DBSCAN.html) không yêu cầu K trước; min_samples gồm chính điểm đó, noise label−1. Điều này không có nghĩa tự động trả đúng1/2 hàng. [Paper gốc](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf) định nghĩa nối mật độ; điểm cầu nối có thể nhập hai hàng. Không ép K2 cho mọi biển và không bỏ noise.

### 7.2. Gate hình học và rule C1

Để có thiết kế xác định được, dùng các gate khởi điểm sau, **chưa tune**:

- `tau_span=.25`: độ trải `max(z)-min(z)` tối đa trong một hàng được chấp nhận;
- `tau_gap=.10`: khoảng trống dọc tối thiểu giữa hai nhóm, đo `min(z_lower)-max(z_upper)`;
- Mọi bbox/centroid phải hữu hạn, valid native; mọi detection đi vào phải được giữ đúng một lần trong chuỗi hoặc ghi rõ lỗi pipeline.

**C1 rule phân hàng không clustering:** sort các detection theo `(cy,cx,detection_id)`, tìm largest adjacent gap; ties chọn vị trí nhỏ nhất. Nếu gap≥tau_gap và mỗi phía có span≤tau_span thì chấp nhận2 hàng, kể cả một phía chỉ1 detection. Nếu không, nhưng toàn bộ span≤tau_span thì1 hàng. Còn lại `ambiguous_geometry`, best-effort sort-x(C0). Đây là heuristic có thể sai khi nghiêng/missing, không là ground truth.

**C2 DBSCAN:** chỉ nhận trực tiếp khi có1 hoặc2 cụm, không noise, span mỗi cụm≤tau_span; với2 cụm còn cần gap≥tau_gap. Một cụm span quá rộng bị reject để giảm ca cầu nối. Không bảo đảm phát hiện được mọi bridge; vẫn cần fixture và validation.

Nếu C2 có noise,0/>2 cụm, vi phạm gate hoặc hàng ngắn không thành core, **fallback C1 trên toàn bộ cùng detections**, không xóa noise hoặc tự đổi class. Nếu C1 cũng không chắc, xuất C0 best-effort và status ambiguity. Vì output vẫn có thể sai, không gọi mọi fallback là nhận dạng thành công. Empty input trả chuỗi rỗng; singleton giữ ký tự nhưng row status=`insufficient_geometry`, không khẳng định GT chỉ có một hàng.

Các ngưỡng gate được giữ chung cho C1/C2 khi so. Muốn sửa phải đăng ký amendment chung và chạy lại mọi arm; không tune gate riêng trên từng ảnh bằng GT. Ghi cảnh báo với bbox heights rất khác nhau thay vì loại tùy ý; D/Đ có thể khác extent nhưng không khác semantics về hàng.

### 7.3. Canonicalization và sorting

Sau có hàng được chấp nhận, sort hàng theo `(median(cy),median(cx),min(detection_id))`. Remap row0 là trên, row1 là dưới; không dùng label0/1 của DBSCAN như thứ tự đọc.

Trong từng hàng sort theo `(cx,cy,-confidence,class_id,detection_id)`. Ghép class characters đúng mapping theo hàng trên rồi hàng dưới. Không thêm dấu phân cách, không đổi O→0/D→Đ hoặc chọn chuỗi đúng luật tỉnh. Một hàng chỉ sort trái→phải. Ties cố định cho cùng cache; không khẳng định inference floating-point bit-identical trên mọi GPU.

Một bbox bị missed không thể được clustering khôi phục. False-positive box có thể làm bridge/noise; phải phân tích detector và ordering riêng. Duplicate candidates được xử lý ở NMS chung, không cho C2 tự thêm bước loại box để điểm cao hơn C1.

### 7.4. Nghiêng và perspective

`cy/H` giả định các hàng còn tách được theo trục dọc; không xử lý chắc chắn crop xoay mạnh, hai hàng có khoảng y chồng nhau hoặc perspective nặng. C1 fallback cũng có giới hạn tương tự. Các ảnh đó giữ trong denominator và báo slice/status.

Nếu lỗi xác minh cho thấy cần, extension riêng là ước lượng slope chỉ từ geometry/pixels và dùng residual `cy-slope*(cx-x_mid)`, rồi sort theo hướng hàng. Không dùng GT row assignment trong inference, không PCA toàn bộ hai hàng rồi mặc định đó là slope đúng. Estimator cần support/uncertainty gate và ablation với cùng boxes; chưa thuộc baseline đầu tiên.

### 7.5. Pseudocode thiết kế

```text
PREPARE_DETECTIONS(crop, model, frozen_policy):
    raw = model(preprocess_native_crop(crop))
    native = inverse_bbox_transform(raw)
    candidates = top1_class_and_confidence_filter(native, frozen_policy)
    D, suppression_ledger = stable_class_agnostic_NMS(candidates, frozen_policy)
    return freeze_by_image_id(D), suppression_ledger

ORDER(D, H_native, arm, frozen_parameters):
    if D empty: return "", no_detection
    if arm == C0: return concatenate(sort_x(D)), x_only
    if arm == C1: return rule_largest_gap_then_sort(D), rule_status

    labels = DBSCAN([cy/H_native for each detection in canonical_order(D)])
    if no_noise(labels) AND valid_1_or_2_rows(labels, D, frozen_parameters):
        rows = canonicalize_top_to_bottom(labels, D)
        return concatenate(left_to_right_each_row(rows)), dbscan_accepted
    prediction, state = C1_on_all_same_detections(D)
    return prediction, fallback_from_dbscan_with_reason(state, labels)

EVALUATE_ALL_IMAGES:
    reuse the same frozen D for C0, C1, C2
    store prediction/status/row mapping for every image, including failure
    join ground truth only in evaluator, never pass it to ORDER
```

Đây chưa là code chạy được và không tạo predicted boxes giả. Output schema cần `image_id,prediction,status,method_used,fallback_reason,cluster_labels,row_assignment,ordered_detection_ids,config_hash,cache_hash,timing`.

## 8. Protocol đánh giá và tách đóng góp

### 8.1. Các arm

| Arm | Đầu vào postprocess | Cách xuất chuỗi | Mục đích |
|---|---|---|---|
| P0 | Cùng native crop | PARSeq-Ti best lịch sử, đúng adapter/normalization/decode | So cả kiến trúc OCR;79,57%/6,53% là mốc lịch sử, cần rerun matched khi nhãn/phiên đo đổi |
| C0 | Cùng frozen YOLO boxes/classes/confidences | Sort-x toàn bộ | Mốc không nhận biết hàng |
| C1 | **Cùng cache nhưC0** | Rule gap/span, fallbackC0 | Đối chứng hình học đơn giản |
| C2 | **Cùng cache nhưC0/C1** | DBSCAN+gate, fallbackC1/C0 | Phương pháp mới |

**C2−C1** là so hai chiến lược phân hàng trong cùng hệ; C2−P0 là so hai recognizer/pipeline, không quy mọi chênh lệch cho clustering. C2 gồm fallback nên phải báo cả điểm overall, tỷ lệ DBSCAN được dùng và diagnostic trên các trường hợp DBSCAN được chấp nhận. Không chỉ chọn subset thành công làm điểm chính.

Ngưỡng confidence/NMS chọn bằng C1 trước, checkpoint chọn bằng character mAP trước; sau đó khóa cache và tune6 cấu hình DBSCAN. Gate values ban đầu cố định chung; tránh lặp lại tuning tùy ý. Validation đã dùng nhiều bước lựa chọn nên kết quả có selection bias, không gọi CI validation là bằng chứng test độc lập.

### 8.2. Metric và mẫu số

| Nhóm | Định nghĩa và điều kiện |
|---|---|
| Character detection | mAP50/mAP50–95 trên char_val_ready có bbox hoàn chỉnh; báo số ảnh/GT từng class và AP chỉ khi có support. P/R tại operating point tính riêng với matching class+IoU.5, one-to-one |
| OCR exact | Số prediction đúng toàn chuỗi / N ảnh evaluation; Đ/D phân biệt; không ép GT length khi decode |
| CER | Tổng Levenshtein distance / tổng ký tự GT; substitution/insertion/deletion từ alignment đã định nghĩa; không gọi NED là CER |
| Row count | Đúng số hàng trên tất cả ảnh có layout verified; unknown/ambiguous prediction tính sai khi GT biết; không bỏ ca missed/no_detection |
| Reading order | Trên ảnh có bbox+row/order GT: matching không phụ thuộc class theo IoU.5, deterministic one-to-one. Báo conditional order trên matched detections và tỷ lệ đủ coverage; metric strict yêu cầu đủ ký tự GT, không extras và thứ tự đúng |
| Reliability | no_detection, noise, >2clusters, bridge suspicion, fallbackC1/C0, overflow, inference error; mẫu số toàn cohort |
| Layout slices | one_row/two_rows chỉ từ sidecar verified; support và unknown luôn ghi; không suy từ Type/transcript/aspect ratio |

Chấm OCR toàn646 validation khi cùng GT version được giữ. Detector mAP trên subset có bbox không được gắn nhãn “mAP của toàn646” nếu còn thiếu annotation. Không tự tính mAP0 cho lớp absent rồi trung bình34 lớp hoặc gọi mAP trên lớp có support là full alphabet coverage.

Empty-string prediction vẫn tính exact sai nếu GT không rỗng và CER theo edit distance. Inference failure tạo record rỗng/status và vẫn hạch toán denominator; error rate tách riêng. GT chưa được adjudicate không tự bỏ khỏi cohort; nếu thay nhãn thì version và rerun tất cả arm trước so.

Để phân biệt lỗi detector và sắp chữ: lưu matching bbox, class confusion, GT reading_index và thứ tự predicted detection IDs. Conditional order không bị gọi là full OCR accuracy. Oracle dùng GT boxes chỉ là diagnostic tách riêng, không là điểm pipeline có thể deploy.

Ghi paired C1 đúng→C2 sai và C1 sai→C2 đúng; tương tựP0↔C2. Nếu có CI, resample group cùng draws cho hai arm, không coi nhiều ảnh tương quan là độc lập. So nhiều seed detector khi ngân sách cho phép; DBSCAN không thay seed để chọn kết quả đẹp.

### 8.3. Leakage và test

Mọi model/scaler học từ train; validation chọn checkpoint/threshold/DBSCAN, không sửa split cho đủ layout/class. DBSCAN fit_predict trên points của **chính một ảnh inference** hợp lệ khi không nhận GT của ảnh; chọn eps/row count theo GT từng ảnh test thì không hợp lệ.

Lượt thiết kế không đọc ảnh/nhãn test. Sau cấu hình freeze, chỉ mở test theo protocol và quyền ở bước đó. Nếu cần character boxes cho test, annotation phải theo guideline đã khóa, người đánh giá độc lập và không dùng để tune/retrain. OCR whole-string test vẫn giữ membership654 theo metadata, không tự chuyển dữ liệu.

Toàn pipeline cần full-image→bbox→transcript paired GT được xác minh; hai bộ detection/OCR riêng chưa tạo điểm end-to-end. Không nhân mAP plate với accuracy OCR.

## 9. Đo latency và throughput công bằng

Đo P0 và C2 trên **cùng máy A100 trong cùng đợt đo**, input crop bytes/IDs giống nhau, native decode giống quy tắc; mỗi model được dùng input/normalization đúng thiết kế của nó và phải báo khác biệt. Không lấy số1,97giây/646 validation gồm loss/metric ở run cũ làm latency batch1 của PARSeq.

Protocol đề xuất:20 warmup, sau đó3 lượt theo cùng danh sách validation, batch1, warm process; CUDA synchronize ở biên đo. Báo kết quả từng lượt và distribution per-image p50/p95; timing không bao gồm setup/install/download/process startup nhưng phải có bảng overhead riêng. Số lượt có thể giảm vì budget với ghi nhận thiếu, không bịa đủ lượt.

Tách và cộng đúng phần không chồng lấp:

```text
T_OCR_new = T_decode + T_geometry/H2D + T_YOLO
            + T_D2H + T_confidence_NMS + T_DBSCAN_gate_sort
T_OCR_P0  = T_decode + T_PARSeq_geometry/H2D
            + T_PARSeq_decode + T_output_transfer
```

Chuyển GPU→CPU phải nằm trong timing, không chỉ đo hàm DBSCAN trên dữ liệu đã copy từ trước. CPU threads, GPU precision, eval mode, fusion/compile, crop resolution và loader cache được ghi. Lần so chuẩn dùng FP32 cả hai; có thể báo thêm FP16 cả hai nếu smoke pass, không âm thầm cho một model FP16 và model kia FP32.

PARSeq cần runtime torch cũ, YOLO runtime mới: dùng worker môi trường riêng theo lượt trên cùng GPU; đo từ request vào worker đã khởi tạo, không tính interpreter startup vào một bên. Nếu so deployment gồm IPC thì tính IPC cho cả hai theo cùng giao thức. Không sửa stack/checkpoint PARSeq chỉ để đưa vào chung process.

Throughput batch32 là bảng riêng, tổng số ảnh hoàn tất / synchronized walltime gồm cả postprocess trên từng crop. Batch1 latency, model-only speed và end-to-end OCR speed không thay nhau. Đo toàn ALPR cần cộng plate detector/crop trên paired set, giữ detector như nhau. Chưa có số đo mới nên chưa kết luận phương án nhanh/chậm hơn.

## 10. Môi trường Colab mới và kiểm tương thích

Tạo notebook/runtime **OCR ký tự riêng**, không cài thêm vào môi trường PARSeq hoặc runtime plate đang dùng. Kế thừa các pin nền đã có trong dự án và kiểm requirements mới:

| Thành phần | Pin đề xuất | Bằng chứng và trạng thái |
|---|---|---|
| Python |3.12, freeze patch thực tế | Chọn Linux x86-64 Colab; kiểm phiên thật, không giả định có đúng patch cũ |
| torch/torchvision |2.9.1 /0.24.1, CUDA wheel cu126 | [PyTorch official pair](https://pytorch.org/get-started/previous-versions/); dùng đúng cu126 index, không lấy default PyPI rồi gọi cu126 |
| Ultralytics |8.3.241 **base** | [Tagged dependencies](https://github.com/ultralytics/ultralytics/blob/v8.3.241/pyproject.toml); giữ API/code có thể đối chiếu |
| numpy /OpenCV/Pillow |2.2.6 /opencv-python4.10.0.84 /11.0.0 | Pin nền dự án; [OpenCV package requirements](https://pypi.org/project/opencv-python/4.10.0.84/) với NumPy này trên Python3.12 thỏa declared bounds |
| scikit-learn |1.6.1 | [Release metadata](https://pypi.org/project/scikit-learn/1.6.1/): Python≥3.9, NumPy≥1.19.5, SciPy≥1.6, joblib≥1.2, threadpoolctl≥3.1; có wheel cp312 Linux |
| scipy |1.15.3 | [Metadata](https://pypi.org/project/scipy/1.15.3/): Python≥3.10, NumPy≥1.23.5,<2.5;2.2.6 thỏa; có wheel cp312 |
| joblib /threadpoolctl |1.4.2 /3.5.0 | [joblib](https://pypi.org/project/joblib/1.4.2/), [threadpoolctl](https://pypi.org/project/threadpoolctl/3.5.0/): Python≥3.8, pure-Python wheels |

Đã kiểm **constraints khai báo và wheel availability của pin cốt lõi**, chưa cài/full resolve/import hay smoke A100. Còn dependencies transitives như matplotlib, PyYAML, requests, psutil, polars, ultralytics-thop và CUDA wheels phải vào full lock khi triển khai. Không coi bảng là môi trường đã PASS.

Không dùng `ultralytics[export]` với lock trên: extra export trong bản pin yêu cầu NumPy<2, xung đột2.2.6. Export model không thuộc baseline train+DBSCAN; nếu cần sau này dùng môi trường export riêng/constraints khác được kiểm. Chỉ cài một distribution cung cấp cv2, tránh OpenCV/headless/contrib cùng lúc.

Torch/vision cu126 có wheel cp312 manylinux2_28; kiểm glibc/Python/driver phiên thật. Theo [NVIDIA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html), driver/runtime có quan hệ tương thích chứ không cần cùng số; vẫn phải kiểm tensor CUDA, NMS và forward/backward. Không mặc định A10040/80GB, RAM/CPU/disk/lifetime cố định.

Inventory khi triển khai: Python/OS/glibc, GPU name/VRAM/driver, CPU/RAM/disk, torch.version.cuda, versions, pip check, wheel/source hashes. Test import numpy/cv2/scipy/sklearn, fixture DBSCAN và NMS trên GPU. Nếu Python không có wheel phù hợp, dừng setup để chọn runtime tương thích có ghi amendment, không tự nâng tất cả package.

## 11. Notebook, artifact và resume sau này

### 11.1. Notebook dự kiến

Tên dự kiến `notebooks/colab_ocr_yolo11n_dbscan.ipynb`; **chưa tạo trong lượt này**. Phân cell:

1. Giới thiệu model/nhãn và run/version identity.
2. Config tập trung: Drive archive, local/Drive output, seed, batch, budget, `RUN_TRAIN=False`, `RUN_TEST=False`.
3. Setup pin→restart khi cần→inventory/import checks.
4. Copy archive train/validation vào `/content`, checksum, annotation/mapping/split readiness.
5. Overlay GT và smoke loader/geometry/Đ.
6. Init34-class YOLO11n và forward/loss/backward, AMP, mini-run/save/resume.
7. Pilot thời gian/VRAM, thiết lập GPU budget thật.
8. Train character detector, log/validate/checkpoint.
9. Chọn checkpoint detector và operating policy; export frozen boxes.
10. C0/C1/C2, bảng metric/case study, chọn params và freeze.
11. Benchmark matched P0/C2 bằng worker phù hợp.
12. Test cuối có gate riêng; export results/report.

Helper interfaces dự kiến: annotation validation/export, character model wrapper, stable operating NMS/cache, row-ordering, evaluator, timing và artifact writer. Chưa viết code/helper hoặc scaffold project.

### 11.2. Lưu bền vững

Train đọc file local; Drive lưu archive/config/log/checkpoint. Run ID mới như `ocr-char-yolo11n-dbscan-v1` chỉ là mẫu tên, không ghi đè `ocr-baseline-20261007-v1`. Lưu dataset/annotation/classmap hashes, source commit, environment lock, initialized weight hash, optimizer policy và confidence/NMS/clustering config.

Phân biệt:

- `best.pt`: checkpoint inference/selection theo character mAP đã khai báo;
- `last.pt`: trạng thái gần nhất của framework;
- `resume-last.pt` hoặc snapshot chưa strip kèm state sidecar: bản giữ để khôi phục train;
- `boxes_validation.*`: predictions đóng băng, không phải checkpoint;
- `postprocess-config.json`: policy đã chọn, có version/hash riêng.

Nguồn [trainer bản pin](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/engine/trainer.py) lưu EMA/optimizer/scaler nhưng có bước final export/strip. Không mặc định file last sau kết thúc còn đủ state hoặc stock checkpoint giữ toàn bộ live weights FP32/RNG. Giữ snapshot trước strip, lưu scheduler/epoch/global step và RNG Python/NumPy/torch/CUDA, sampler/worker seed cần thiết. Nếu cần full FP32 state, adapter checkpoint phải lưu đúng và test tương thích; không tự đưa file custom vào stock resume.

Checkpoint+sidecar phải được ghi theo generation/manifest để không ghép weights epochN với RNG epochN−1. Copy local→Drive theo epoch, kiểm đọc/hash rồi công bố generation. Resume trong process mới bằng đúng version; kiểm weights/optimizer/scaler/scheduler/LR/epoch và dataset/classmap identity. Chỉ load weights là fine-tune mới, không resume. Stock rounding/EMA và CUDA có thể làm không bit-identical; báo giới hạn, không hứa tái lập tuyệt đối.

## 12. Gate kiểm chứng và fixture

| Gate | Kiểm cần có trước đi tiếp |
|---|---|
| G0 — nhãn | Source hashes/split/map34 đúng; annotation đầy đủ; ghép GT order=transcript; unresolved không biến thành negative; support train/val theo class |
| G1 — loader | Bbox normalized↔native↔letterbox inverse, case bất đối xứng/chạm biên, RGB/255 đúng một lần, shape320; không đổi pixel source |
| G2 — model | Head34, transfer report, class33=Đ, batch loss hữu hạn, backward/step, FP32 rồi AMP; save→process mới→resume |
| G3 — pilot |20 warmup+100 timed training batches nếu đủ budget, validation time, peak VRAM/RAM và Drive I/O; dự báo full run, không hứa số giờ trước đo |
| G4 — train | Best/last/resume có readback, annotated_val cố định, không mở test; metrics/log/config đầy đủ |
| G5 — ordering | C0/C1/C2 cùng hash input/cache; giữ mỗi detection đúng1 lần; không GT vào inference; fallback/noise được accounting |
| G6 — freeze/test | Model/config/policy/cohort hashes đã khóa; test gate trước đọc dữ liệu; không đổi params theo kết quả test |

Fixture postprocess đề xuất, chưa chạy:

| Case | Kỳ vọng cần kiểm |
|---|---|
| Một hàng | Tất cả ký tự theo x; không bị ép2 hàng |
| Hai hàng lệch ngang | Gom theo hàng; top→bottom, không xen kẽ do x |
| Hàng trên chỉ1–2 detections | DBSCAN có thể noise; fallback giữ đủ ký tự và gắn đúng method/status |
| Có Đ | Giữ ID33/Đ, không đổi D hoặc bỏ nét gạch trong annotation |
| Duplicate khác class cùng glyph | Shared NMS policy chọn nhất quán; suppression ledger có mặt |
| Điểm noise | Không biến mất khỏi prediction vì clustering; dùng toànD ở fallback |
| Điểm cầu nối | Test ca merge thành1 cụm rộng; gate/fallback có accounting, không tuyên bố mọi bridge đều được phát hiện |
| >2 cụm | Không ghép tùy tiện hoặc bỏ cụm để còn2; fallback xác định |
| Nghiêng/perspective | Hạn chế1D được thể hiện; ambiguity không làm rớt mẫu số |
| Empty/singleton | Empty record có status; singleton không tự xác nhận số hàng GT |
| Ties và hoán vị input | Canonicalization/NMS/sort tái lập với cùng candidate identities |
| Partial annotation | Fail export train-ready, không coi phần chưa gán là nền |

Mini-run chỉ kiểm wiring, không được dùng làm accuracy baseline. Với OOM phải sửa batch/effective batch trước scored run và lưu config; không tự hạ resolution hoặc precision riêng một arm.

## 13. Đầu ra sau thực nghiệm và bảng chưa chạy

Cấu trúc artifact dự kiến:

```text
run/
  config.json, environment.json, resolved-lock.txt, dataset-receipt.json
  class-map.json, annotation-receipt.json, initialization-transfer.json
  weights/{best,last,resume-last}.pt + resume state manifest
  detector-metrics.csv
  frozen-boxes-validation.jsonl + hash
  predictions-validation-{P0,C0,C1,C2}.csv
  postprocess-config.json, validation-summary.json, latency.csv
  figures/{loss,map,class-confusion,ocr-accuracy,cer,latency,case-studies}.png
  results.md
```

Prediction CSV phải có image_id/hash, GT, prediction, exact, edit distance, status, method_used, raw/noise/kept counts và ordered IDs. Matching/order diagnostic lưu ở sidecar chi tiết; GT được join ở evaluator, không truyền vào ordering. Nếu chỉ một detector checkpoint thì accuracy/CER C0/C1/C2 là bảng/biểu đồ theo arm; không dựng đường accuracy theo epoch nếu chưa thực sự evaluate từng epoch.

Ảnh case study cần cùng crop và boxes được tô màu theo hàng, detection IDs, thứ tự số, noise màu riêng, GT/pred của các arm. Lấy cả ca cải thiện và làm hỏng ca từng đúng, không chỉ ảnh đẹp. Hiện **chưa có ảnh clustering hoặc predicted bbox mới**, không tạo ảnh giả để minh họa như đã chạy.

| Arm | N và nhãn | Exact accuracy | CER | Ordering/fallback | Latency batch1 |
|---|---|---|---|---|---|
| P0 lịch sử |646, version08/10 |79,57% |6,53% |Layout646 unknown |Chưa đo theo protocol mới |
| P0 matched rerun |Cùng cohort/version đã khóa |Chưa chạy |Chưa chạy |Theo sidecar mới |Chưa đo |
| C0 |Cùng cohort |Chưa chạy |Chưa chạy |Không phân hàng |Chưa đo |
| C1 |Cùng cache C0 |Chưa chạy |Chưa chạy |Chưa đo |Chưa đo |
| C2 |Cùng cache C0/C1 |Chưa chạy |Chưa chạy |Chưa đo |Chưa đo |

Character mAP/coverage có bảng riêng theo annotated_val; không dùng bảng OCR để che lớp thiếu hoặc lỗi localization. Thời gian tính toànrun và latency request là hai mục khác nhau. Không có chỉ số mới trong tài liệu thiết kế này.

## 14. Rủi ro, chi phí và trình tự tiếp theo

**Việc đầu tiên khi triển khai là pilot annotation, không phải chạy train YOLO từ transcript.** Chuỗi công việc: thống nhất guideline/map→pilot/đo công→review→mở rộng annotation có điều kiện→export version→loader/model smoke→pilot GPU→train detector→freeze boxes→C0/C1/C2→benchmarkP0/C2→freeze/test.

| Rủi ro | Hệ quả và cách kiểm |
|---|---|
| Thiếu bbox/class, ký tự mờ không gán chắc | Không có train-ready character dataset; annotation pilot và adjudication trước |
| Ít support Đ/J hoặc thiếu lớp | Head có lớp không nghĩa học được; báo support và learning curve, không mượn val/test hoặc drop lớp |
| Nghi vấn ảnh–nhãn cũ | Có thể ảnh hưởng mọi điểm OCR; giữ lịch sử và xử lý amendment riêng, không gọi đó là lỗi thứ tự hàng |
| Sai class/missed boxes | DBSCAN không sửa được; phân loại lỗi detector vs ordering |
|1D không tách được ảnh nghiêng | Report ambiguity, fallback và thất bại; mở residual extension chỉ khi có evidence |
| Fallback nhiều | C2 overall có thể chủ yếu làC1; báo usage/coverage, không tự gọi tất cả là lợi ích DBSCAN |
| Nhiều lựa chọn trên cùng validation | Selection bias; sweep nhỏ, registry config và test cuối khóa |
| Data6/provenance chưa rõ | Chưa nhập; mapping/Đ/overlap/review là dự án dữ liệu riêng có điều kiện |
| Stack/model mới | Chưa resolve/smoke trên A100; các pin chỉ có bằng chứng metadata/source |

Chưa có tổng ngân sách annotation/GPU, chưa biết source character boxes nào đủ chuẩn ngoài archive8, chưa có layout/row-order GT toànvalidation và chưa có tốc độ mới. Các điểm này được ghi là điều kiện triển khai, không bịa số mẫu đủ, số giờ hoặc accuracy mục tiêu.

Thiết kế đủ cụ thể để tạo guideline, dữ liệu và notebook theo từng gate. Chưa có căn cứ nói YOLO11n+DBSCAN tốt/nhanh hơn PARSeq-Ti. Đóng góp có thể chứng minh nằm ở policy hình học/clustering/fallback và ablation trên dữ liệu Việt Nam; dùng DBSCAN có sẵn không tự tạo thuật toán mới.

## 15. Nguồn primary dùng trong thiết kế

1. [YOLO11 chính thức](https://docs.ultralytics.com/models/yolo11/), [YOLO detection dataset format](https://docs.ultralytics.com/datasets/detect/).
2. Ultralytics v8.3.241: [default config](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/cfg/default.yaml), [detection trainer](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/models/yolo/detect/train.py), [validator](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/models/yolo/detect/val.py), [NMS](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/utils/nms.py), [fitness/metrics](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/utils/metrics.py), [checkpoint/optimizer trainer](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/engine/trainer.py), [dependencies](https://github.com/ultralytics/ultralytics/blob/v8.3.241/pyproject.toml).
3. Ester và cộng sự.1996. *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.* [Paper gốc KDD](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf); [DBSCAN scikit-learn1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.DBSCAN.html).
4. Laroca và cộng sự.2021. *An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector.* [Full text §3.3](https://arxiv.org/html/1909.01754v4), DOI10.1049/itr2.12030. Nguồn cho character detection/order theo geometry/layout, không phải bằng chứng DBSCAN mới đã thắng trên VN.
5. Gao và cộng sự.2020. *EDF-LPR: a new encoder–decoder framework for license plate recognition.* [Full publisher text](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-its.2019.0253). DBSCAN-like trong bài nhóm candidate plates; không sao chép thành claim về row sorting của đề tài.
6. [PyTorch wheel pairs](https://pytorch.org/get-started/previous-versions/), [torchvision NMS tie behavior](https://docs.pytorch.org/vision/0.24/generated/torchvision.ops.nms.html), [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
7. Release metadata: [scikit-learn1.6.1](https://pypi.org/project/scikit-learn/1.6.1/), [SciPy1.15.3](https://pypi.org/project/scipy/1.15.3/), [NumPy2.2.6](https://pypi.org/project/numpy/2.2.6/), [OpenCV4.10.0.84](https://pypi.org/project/opencv-python/4.10.0.84/), [Pillow11](https://pypi.org/project/Pillow/11.0.0/), [joblib1.4.2](https://pypi.org/project/joblib/1.4.2/), [threadpoolctl3.5.0](https://pypi.org/project/threadpoolctl/3.5.0/).

Nguồn/code được đọc để kiểm thiết kế; package metadata không thay full environment test. Các tham số đề xuất và gate mới được đánh dấu, không trở thành protocol đã thực nghiệm chỉ vì được ghi trong Markdown.
