# Kết quả xử lý dữ liệu từ nguồn — 05/10/2026

Đã dựng lại VNLP và archive8 từ ảnh/CSV nguồn, áp dụng lại các quyết định nhãn đã có, giữ nguyên nhóm và membership train/validation/test. Đây là bản dữ liệu dẫn xuất mới; nguồn và các bản trước không bị ghi đè. Nhãn chưa đủ chứng cứ tiếp tục chờ xác minh. Chưa huấn luyện hoặc công bố cải thiện mAP/CER.

## Bản dữ liệu mới

| Bộ dữ liệu | Nguồn ảnh | Xuất hợp lệ | Train | Validation | Test giữ nguyên |
|---|---:|---:|---:|---:|---:|
| VNLP detection | 37.297 | 37.229 | 29.784 | 3.723 | 3.722 |
| archive8 OCR | 12.190 | 10.797 | 9.488 | 655 | 654 |

OCR train gồm **5.236 crop thực +4.252 generated**. Validation/test chỉ có crop thực. Real-only baseline dùng 5.236 crop train thực, không dùng cả 9.488 ảnh làm real-only.

- VNLP: [thư mục phiên bản mới](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-processing-20261005-v001).
- OCR: [thư mục phiên bản mới](D:/Plate-Data-derived/archive8-ocr/20261005-v001).
- Đường dẫn, hash metadata, cấu hình đầu vào và trạng thái: [execution-contract.json](../artifacts/dataset-processing-20261005-v001/execution-contract.json).
- [Môi trường thực chạy](../artifacts/dataset-processing-20261005-v001/environment.json): Python 3.11.9, NumPy 2.2.6, **cv2 đang nạp 4.12.0**, Pillow 11.0.0, Ultralytics 8.3.241, Torch 2.9.1. Hồ sơ ghi cả hai distribution OpenCV đã cài để phân biệt phiên bản package với thư viện thực sự dùng.

## Chín bước thực hiện

| Bước | Công việc đã thực hiện | Kết quả/phạm vi |
|---|---|---|
| 1 | Kiểm nguồn và hồ sơ phiên bản | Đối chiếu inventory, SHA-256 và các quyết định nhãn với snapshot. Mỗi nguồn qua hai lượt hash; không ghi vào nguồn. |
| 2 | Kiểm tệp, decode, kích thước | Dựng VNLP từ 37.297 ảnh nguồn; archive8 kiểm cả 12.190 ảnh. Generated PNG mang đuôi .jpg được nhận diện theo nội dung, không tái nén JPEG. |
| 3 | Xử lý nhãn theo bằng chứng | VNLP tái áp dụng một bbox đã sửa, xuất lại YOLO từ tọa độ được duyệt. OCR giữ raw label và chuẩn hóa NFC/dấu phân cách theo hợp đồng; không đoán hoặc sửa transcript mới. QA nội dung chưa hoàn tất. |
| 4 | Kiểm nhóm/trùng và loại/cách ly | Replay toàn graph VNLP 37.297 node/20.923 nhóm và graph OCR 6.142 nhóm. Giữ cả node bị loại khi kiểm cầu nối. Không tính lại similarity policy hoặc tự nhận backlog vào cohort. |
| 5 | Khóa split | So manifest mới với manifest cũ: toàn bộ hàng giữ nguyên. Không phát hiện rò rỉ theo các tiêu chí group/hash/text đã kiểm trong từng dataset. Chưa chứng minh mọi session/cảnh đều độc lập. |
| 6 | Xuất phiên bản mới từ nguồn | VNLP 37.229 cặp ảnh–YOLO; OCR 10.797 ảnh cùng TSV/manifest/charset. Mỗi bản có provenance, review queue, báo cáo và checksums. Test giữ nguyên byte và membership. |
| 7 | Chạy preprocessing đầu vào | Toàn bộ 33.507 VNLP và 10.143 OCR train/validation đã qua adapter. Detection letterbox 640×640; OCR toàn crop fit-and-pad 64×192. RGB, CHW float32, chia 255 một lần; không cắt hoặc tách hàng. |
| 8 | Thêm augmentation train | Detection brightness theo S8 (`hsv_h=0`, `hsv_s=0`, `hsv_v=0,2`). OCR baseline identity; trial riêng brightness p=0,5, gain 0,9–1,1 đã kiểm trên toàn train/validation. RNG theo seed/epoch/draw/image ID. Validation không augmentation; loader chặn test trước khi đọc pixel. |
| 9 | Kiểm độc lập và bàn giao | Validators cấu trúc, kiểm input toàn tập, ảnh trước–sau, fixtures và queue xác minh nhãn. Không chuyển PASS cấu trúc thành xác nhận toàn bộ nhãn đúng. |

VNLP có **29 ảnh cách ly +39 ảnh loại** theo quyết định kế thừa. OCR có **244 ảnh trùng loại +9 ảnh cách ly +1.140 generated loại khỏi các nhóm evaluation**. Không tự dùng lại những ảnh này trong supervised cohort.

## Bằng chứng kiểm tra

- VNLP validator: `PASS_STRUCTURAL`, 74.458 tệp ảnh/nhãn; sai số inverse YOLO lớn nhất **2,004×10⁻⁷ pixel**.
- OCR validator: `PASS`; generated evaluation bằng 0; không có cross-split group/byte/decoded-pixel/transcript theo kiểm tra hiện hành.
- Checksums bản xuất: **74.476 tệp VNLP +10.813 tệp OCR** khớp.
- **19 test methods đạt**: 13 OCR, 5 input pipeline, 1 validator VNLP. Bao gồm fault injection nhãn/split/cầu nối bị loại; box bất đối xứng/chạm biên ở 512/640/768; đối chiếu LetterBox/RandomHSV đúng Ultralytics 8.3.241; PNG lossless; RGB/255; giữ Đ; chặn test/generated evaluation; RNG và ảnh đầu vào không bị mutate.
- [Báo cáo input toàn tập](../artifacts/dataset-processing-20261005-v001/input-report.json), [bảng VNLP](../artifacts/dataset-processing-20261005-v001/detection-input-validation.csv), [bảng OCR](../artifacts/dataset-processing-20261005-v001/ocr-input-validation.csv).
- Cả **43.650 đầu vào đạt PASS**; sai số inverse riêng phép resize/pad tối đa **5,684×10⁻¹⁴ pixel**. Detection brightness áp dụng trên 29.784 ảnh train; OCR baseline không augmentation, trial brightness áp dụng trên **4.638/9.488** ảnh train trong lần kiểm seed 20261005/epoch 0/draw 0. Validation identity; test qua pipeline bằng 0.
- [Ảnh trước–sau detection](../artifacts/dataset-processing-20261005-v001/detection-before-after.png), [ảnh trước–sau OCR](../artifacts/dataset-processing-20261005-v001/ocr-before-after.png), [manifest ảnh minh họa](../artifacts/dataset-processing-20261005-v001/preview-manifest.json). Chỉ có train/validation; hình phóng OCR để xem, không tạo chứng cứ ký tự mới.

Ảnh xuất trên đĩa giữ độ phân giải và byte nguồn. Preprocessing/augmentation được thực thi lúc nạp và đã chạy kiểm toàn train/validation; không tạo hàng loạt bản resize/augmentation trên đĩa. Cách này giữ một lần biến đổi, tránh nén mất dữ liệu và tránh dùng biến thể augmentation ở validation/test.

## Phần còn cần xác minh trước huấn luyện/đánh giá chính thức

[Queue xác minh nhãn](../artifacts/dataset-processing-20261005-v001/semantic-review-queue.csv) ghi source hash, group, partition, nhãn hiện hành và cột proposed/adjudicated/reviewer/evidence. Có V024/V082, kiểm overlay bbox đã sửa, OCR unresolved, J, Đ, thứ tự hai hàng và census **655 crop validation thực**. [Hướng dẫn review](../artifacts/dataset-processing-20261005-v001/REVIEW-GUIDELINE.md) và [nhận xét QA kế thừa](../artifacts/dataset-processing-20261005-v001/inherited-qa-evidence.csv) phân biệt quan sát AI với human signoff.

Queue có **3 VNLP +1.008 OCR**, không đồng nghĩa có từng ấy nhãn sai. Trong 42 crop OCR chưa xác minh ở mẫu QA nguồn, 40 thuộc cohort xuất và được đưa vào queue; hai mẫu còn lại đã bị loại/cách ly theo hồ sơ hiện hành. Không tự nhận lại chúng vào train/validation. Toàn bộ 240 quan sát QA nguồn được giữ trong sidecar để truy vết.

Các ca chưa đọc chắc không tự là nhãn sai và cũng chưa là ground truth đã xác nhận. Bản dữ liệu đang ở trạng thái **prepared candidate, semantic QA pending**. Đổi nhãn sau review cần amendment/version và replay graph, không sửa trực tiếp bản đã xuất.

Đã có [hướng dẫn dùng adapter](../artifacts/dataset-processing-20261005-v001/USE-INPUT-PIPELINE.md). Adapter trả tensor/target, chưa là trainer YOLO/OCR hoàn chỉnh. Cần tích hợp để không resize/normalize/augmentation lần hai; chọn recognizer đọc toàn crop hai hàng, tokenizer và blank/BOS/EOS trước train. Nhãn train/validation dài nhất 10 ký tự; sau fit OCR, vùng ảnh nhỏ nhất theo từng chiều là rộng 20 pixel/cao 37 pixel, không bảo đảm mọi ký tự đều đọc được.

B1/B2 detection và O-A/O-B/O-C OCR chưa chạy. Offline PNG O640 mới kiểm equivalence qua fixture; chưa vật hóa toàn arm. Chưa có model metrics, checkpoint hoặc lựa chọn preprocessing thắng. Kế hoạch đối chứng và tài liệu khoa học vẫn ở [báo cáo nghiên cứu](de-xuat-xu-ly-du-lieu-dua-tren-qa-2026-10-05.md).

## Nhật ký lỗi đã xử lý

Lượt dựng VNLP đầu lỗi khi ghi provenance do schema S1 khác các bước sau; staging lỗi được giữ riêng, bản mới chỉ công bố sau retry đạt validator. Lượt ghép QA đầu dùng manifest xuất để tìm cả các mẫu bị loại; đã sửa sang source_records đầy đủ và chạy lại. Log gốc và retry lưu ở [thư mục bàn giao](../artifacts/dataset-processing-20261005-v001). Hai lỗi này không làm thay đổi nguồn, quyết định nhãn hoặc split.
