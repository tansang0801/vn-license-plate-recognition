# Bàn giao thử nghiệm augmentation B — 11/10/2026

Đã triển khai thu/phóng, xoay và dịch **đồng thời cho ảnh và toàn bộ bbox**, trong một notebook Colab mới. Đây là chuẩn bị thí nghiệm cải tiến YOLO11n, chưa có kết quả train/model B mới. [Kế hoạch](../plans/detection-augmentation-b-2026-10-11.md) và [hướng dẫn chạy](../notebooks/README-augmentation-b.md).

## Sản phẩm

| Sản phẩm | Đường dẫn |
|---|---|
| Notebook tự chứa helper, 30 cell | `D:/TLCN/notebook/train_vnlp_archive9_augmentation_b.ipynb` |
| Bản trong dự án | `notebooks/train_vnlp_archive9_augmentation_b.ipynb` |
| Hình học và clipping | `notebooks/plate_geometry_augmentation.py` |
| Loader/trainer/fingerprint/log mở rộng | `notebooks/colab_plate_aug_runtime.py` |
| Runtime nền giữ nguyên | `notebooks/colab_plate_runtime.py` |
| Tạo lại notebook | `scripts/build_colab_plate_aug_notebook.py` |
| Kiểm CPU có dữ liệu thật | `scripts/verify_colab_plate_aug.py` |
| Kiểm fixtures | `tests/test_plate_geometry_augmentation.py` |

Notebook baseline, adapter sealed, dữ liệu nguồn/derived, split/group, nhãn, checkpoint và app không được sửa. Không tạo thêm ảnh vào dataset; augmentation được thực hiện trong loader mỗi epoch. Không có Mosaic, blur/JPEG, hard negatives hoặc OCR trong thay đổi này.

## Thiết kế đã chốt

B giữ brightness baseline V gain 0,8–1,2; xác suất thử hình học 0,5, scale 0,7–1,3, rotation ±5°, translation ±5%. Một warp bilinear gộp letterbox và hình học từ RGB gốc sang 640×640, padding 114. Bbox có cùng ma trận, clip polygon trước khi lấy AABB, normalize YOLO xywh. Bù quy ước tâm pixel OpenCV và tọa độ cạnh bbox. Không resize hoặc normalize lần hai trong trainer.

Không bỏ nhãn: mọi target phải giữ ít nhất 90% diện tích polygon biến đổi và cạnh tối thiểu 2 px. Nếu không đạt thì lấy lại tối đa 8 lần, sau đó dùng nguyên preprocessing baseline. Ghi số lần retry/fallback và phép thực được chấp nhận. Không coi inverse của AABB xoay là bbox gốc; kiểm nghịch đảo bằng bốn góc trước clip.

A đối chứng và validation giữ adapter sealed cũ. B khi không được chọn/fallback cũng qua adapter cũ. Đây là amendment hình học dành cho **run augmentation mới**, không thay execution contract gốc hay quy tắc S8. Bbox xoay là khung bao annotation ban đầu, không thay thế việc kiểm annotation gốc.

Dataset sealed `20261007-v001`: 29.942 train gồm 29.784 VNLP + 158 archive9; 3.723 validation. Membership của 3.722 test chỉ có trong metadata; không đọc ảnh/nhãn test. Trạng thái nhãn `QA_PENDING`, 26 ứng viên partial-plate giữ nguyên. Không dùng số lượng detection snapshot trước khi merge để cấu hình run này.

YOLO11n pretrained COCO, input 640, batch 8/workers 2/seed 20261007, SGD LR 0,01, momentum 0,937, weight decay 0,0005, FP32, tối đa 50 epoch/patience 10 như baseline merged. Torch/TorchVision tham chiếu theo output train đã nhận: 2.11.0+cu130 / 0.26.0+cu130; Ultralytics 8.3.241. Không tự thay stack khi Colab thay đổi. Giữ evaluator validation nguyên bản, precision/recall từ evaluator framework không phải phép đo ở confidence cố định của app.

## Kiểm đã chạy

[Kết quả máy đọc](../artifacts/augmentation-b-20261011-v001/verification.json), [audit mẫu](../artifacts/augmentation-b-20261011-v001/sample-audit.json), [JUnit](../artifacts/augmentation-b-20261011-v001/tests.xml).

- 31 test + 6 subtest PASS: affine biết trước, trường hợp biên/asymmetric, polygon visibility, RGB/tâm pixel, retry/fallback, deterministic RNG, normalization, test gate, checksum tamper, collate/trainer wiring, fingerprint drift, snapshot sâu config và bảo toàn resume checkpoint của runtime nền. Lượt cuối 5,47 giây.
- Nbformat và AST của 30 cell PASS; helper nhúng khớp source, hai bản notebook khớp byte, các cờ train/pilot/test mặc định tắt. Helper nền SHA256 vẫn `f54f9d0028eef8ffabe31662eb78d49c50fdffd6f1508a569875ab5fb4d0594e`.
- Đọc metadata sealed và đối chiếu toàn membership/đường dẫn train+validation. Kiểm preprocessing trên 16 ảnh train + 2 ảnh validation thật: 10 phép hình học được chọn/áp dụng, không fallback trong mẫu này và không mất bbox. Đây là mẫu kiểm wiring, không phải ước lượng tỷ lệ fallback toàn dataset. Nhánh A/validation khớp tensor và nhãn adapter cũ chính xác; inverse bốn góc PASS.
- Kiểm cùng hai ảnh train ở epoch 3/4 với hai worker: 4 batch khớp kết quả chạy một tiến trình; đúng seed/epoch, không lệ thuộc thứ tự worker.
- Tiny random detector trên CPU thực hiện forward/loss/backward với batch của loader mới: loss hữu hạn, gradient hữu hạn và có gradient khác 0, tham số giữ nguyên. **0 optimizer update**, không gọi `trainer.train`. Đây là fixture wiring, không phải YOLO11n fine-tune hoặc phép đo chất lượng.
- Fingerprint đổi tham số bị từ chối trước khi nạp checkpoint; zero-update fixture kiểm nhánh resume và bản metadata đồng bộ đọc lại. Chưa kiểm train/resume đầy đủ qua phiên Colab cho B; không coi fixture này là checkpoint dùng được.
- Hash metadata sealed và 18 cặp ảnh/nhãn trước/sau khớp. Không sửa dataset. Không cài package, tải model/dataset, dùng GPU hoặc đọc test.

Môi trường kiểm thực tế và thời gian từng lần nằm trong JSON. Lượt đầu fixtures gặp lỗi thư mục tạm chưa có parent; sau đó một test fingerprint phát hiện object dùng chung trong mock. Đã sửa việc fingerprint lấy bản dict riêng và chạy lại đạt; không có train thất bại hay kết quả GPU trong các lượt này. Thêm snapshot sâu config để đổi knob sau prepare phải bị chặn. Bản kiểm lần đầu giữ riêng `verification-01.json`; bản cuối là `verification.json`.

## Ảnh minh họa

Từ trái sang phải: ảnh gốc với GT, A qua adapter baseline, B với bbox đã cập nhật. Đây là GT do loader biến đổi, không phải prediction của model B.

![Thu nhỏ và xoay, bbox đi cùng ảnh](D:/ChatGPT/TLCN-KLTN/artifacts/augmentation-b-20261011-v001/preview-00.png)

![Phép hình học khác trên ảnh train](D:/ChatGPT/TLCN-KLTN/artifacts/augmentation-b-20261011-v001/preview-04.png)

Đã xem hai montage trên để kiểm khung bám vùng GT sau biến đổi; annotation gốc có thể không bao cả viền biển. Giữ annotation gốc, chưa xác nhận lại toàn bộ ngữ nghĩa nhãn. Có thêm bốn montage, gồm hai validation identity, trong thư mục artifacts.

## Lưu bằng chứng và bước còn lại

Notebook lưu audit/preview/smoke/pilot thành các mốc riêng trên Drive, có timestamp/config/source hash và readback hash. Khi train, mỗi epoch đồng bộ metrics, log, best/last/resume-last và thống kê augmentation/optimizer updates; không ghi đè run cũ. Resume yêu cầu chính run B/A mới cùng fingerprint và checkpoint chưa strip.

Cần chạy trên Colab: CUDA NMS, YOLO11n pretrained forward/loss/backward FP32, overlay người dùng xác nhận, pilot tài nguyên nếu cần, train B, validation toàn 3.723 ảnh, rồi đối chứng A cùng initialization/stack. Resume native qua phiên và Drive mount/sync chưa được xác nhận trên Colab ở lượt bàn giao này. Callback nhật ký native và đường lưu preflight được chuẩn bị, chưa có artifact Drive mới thực tế.

Giới hạn còn lại: phép thử A/B có early stopping nên số bước thực có thể khác; notebook ghi ngân sách thực để tránh quy toàn bộ khác biệt cho augmentation. Retry/fallback làm lệch phân bố biến đổi được chấp nhận; bbox AABB xoay có thể rộng hơn vật thể; giới hạn ±5°/0,7–1,3 là khởi điểm cần validation. Mục tiêu giảm bỏ sót/khung lệch ngoài miền chưa được chứng minh; mAP cao trên validation cũ không thay thế tập ảnh ứng dụng độc lập có GT. Không dùng sáu ảnh đã chọn hướng cải tiến làm test cuối độc lập.

Thiết kế dựa trên [hướng dẫn augmentation của Ultralytics](https://docs.ultralytics.com/guides/yolo-data-augmentation/) và [mã tác giả tag 8.3.241](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/data/augment.py); chính sách no-drop/retry/visibility 90% là lựa chọn của thí nghiệm này, không phải chính sách mặc định được tác giả chứng minh tối ưu cho biển số.
