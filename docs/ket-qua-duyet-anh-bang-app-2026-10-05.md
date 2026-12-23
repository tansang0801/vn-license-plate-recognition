# Kết quả kiểm ảnh bằng app duyệt biển số

Đã sử dụng giao diện app hiện có tại http://127.0.0.1:8765 để xem ảnh đầy đủ, bbox/crop VNLP và full crop OCR. Chế độ queue mới chạy bằng `python -X utf8 -m scripts.processing_review_app`; server chỉ nghe localhost.

## Phạm vi thực tế

Đã kiểm 47/1.011 ảnh trong semantic-review-queue: cả 3 ca VNLP, cả 40 crop OCR có cờ `source_whole_string_unresolved`, và cả 4 ảnh thuộc nhóm chữ J hiếm. Còn 964 ảnh chưa kiểm trong lượt này. Đây là quan sát AI, **không phải xác nhận của người duyệt và không phải hoàn thành toàn bộ semantic QA**.

| Kết luận AI | Số ảnh |
|---|---:|
| Nhãn/bbox hiện hành phù hợp theo quan sát | 5 |
| Chưa xác minh được | 41 |
| Đề xuất sửa nhãn, chưa áp dụng | 1 |

## Phát hiện

- **V061**: ảnh nguồn có biển số đứng dọc. Bbox hiện hành `130,70,257,617` và crop bám vùng biển; không còn bbox ngang sai trong tên file nguồn. Chấp nhận hình học hiện hành theo quan sát AI.
- **V024 và V082**: bbox hiện hành bám vùng chữ nhưng bỏ một phần mép tấm biển. Cần chốt guideline bao toàn tấm biển hay vùng ký tự trước khi sửa tọa độ; chưa đề xuất tọa độ mới.
- **OCR `cropped/type3_000.jpg`**: ảnh 98×21 hiển thị `28TD-000.67`; chữ sau T nhìn thấy là D, không thấy nét ngang Đ. Nhãn hiện hành `28TĐ00067`; đề xuất `28TD00067` để người duyệt xác nhận. Chưa đổi manifest hay nhãn dữ liệu.
- **39 crop OCR khó đọc còn lại**: độ phân giải rất thấp, nghiêng, nhòe hoặc nét M/Đ không rõ; không đủ chắc để xác nhận toàn chuỗi. Phóng nearest-neighbour chỉ phục vụ xem pixel, không khôi phục chi tiết bị mất. Một số crop đọc được từng phần nhưng vẫn giữ kết luận chưa xác minh.
- **Nhóm chữ J**: hai crop thật `type2_843.jpg` (83 / 283-J) và `type2_827.jpg` (60 / 715-J) phù hợp `83283J` và `60715J`; hai bản sinh tương ứng render đúng. Bản sinh không được dùng làm bằng chứng độc lập để xác nhận nhãn ảnh thật.

## Lưu trữ và tính toàn vẹn

Kết quả nằm tại `artifacts/dataset-review-app-20261005-v001/review_decisions.csv`; tiến độ trong `review_progress.json`. Mỗi ảnh đã kiểm có ghi chú bằng chứng, reviewer `Codex AI assisted`, `human_verified=False`. Các kết luận chỉ lưu ở gói review riêng; không sửa dataset hay tiến độ human review S3 cũ.

App kiểm hash metadata và ảnh khi mở/lưu quyết định, chỉ cho truy cập ảnh train/validation thuộc queue. Thư mục OCR hiện là `D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd`: được tìm thấy sau khi đường dẫn trong contract không còn tồn tại, và hash toàn bộ metadata được ràng buộc khớp contract. Chi tiết trong `resolved_bindings.json`; contract gốc không sửa.

Đã chạy 6 kiểm thử app (adapter và app cũ), đều đạt: đổi tên thư mục chỉ được chấp nhận nếu hash khớp duy nhất; chặn test partition; chặn metadata/ảnh thay đổi; xuất quan sát AI và lưu tiến độ không sửa manifest; từ chối tên người duyệt không thuộc phiên AI và ghi chú trống.

## Việc còn lại

Người duyệt cần xác nhận đề xuất D/Đ, chốt guideline bbox, và xử lý các crop không đủ thông tin. Không đưa các kết luận AI này thành human signoff. Census 655 ảnh validation OCR chưa hoàn tất xác nhận thủ công; chưa dùng kết quả lượt này để tuyên bố bộ dữ liệu đã được xác minh toàn bộ.

## Bổ sung: các lỗi chuỗi biển số detection đã duyệt trước đây

Sau khi người dùng nhắc nhóm khoảng 10 ảnh detection sai biển số, đã đối chiếu lịch sử `artifacts/vnlp-s3-review/review_progress.json`, CSV duyệt cũ và `normalized_metadata.csv` của bản processing hiện tại. Có 10 ca nhầm/thiếu/thừa ký tự sau, ngoài các ca chuẩn hóa chữ hoa hoặc bỏ tiền tố/hậu tố đã ghi riêng trong lịch sử. Đây là đối chiếu hồ sơ, không phải một lượt kiểm hình ảnh mới.

| Chuỗi nguồn | Chuỗi đã sửa trong metadata hiện tại |
|---|---|
| 33H522 | 33H5242 |
| 299Z7034 | 29Z7034 |
| 3600204 | 36A00204 |
| 3638096 | 36A38096 |
| 36A08025 | 36A38025 |
| 3626505 | 36A26505 |
| 3633392 | 36A33392 |
| 396A14323 | 36A14323 |
| 36M089 | 36M0819 |
| 29A814 | 29A81473 |

Chi tiết ID, đường dẫn và provenance: `artifacts/dataset-review-app-20261005-v001/detection-existing-plate-corrections.csv`. Cả 10 ca có `normalized_plate` khớp chuỗi đã sửa. `raw_plate` và tên file nguồn còn giữ giá trị cũ để truy vết, nên thấy tên file cũ không có nghĩa metadata sửa bị mất. Nhãn YOLO detection chứa lớp và bbox; chuỗi biển số được lưu ở metadata. Kết luận một ca OCR nghi sai trong lượt kiểm 47 ảnh không phải tổng số lỗi label của toàn bộ hai nguồn.
