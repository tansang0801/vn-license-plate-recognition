# Loại ảnh OCR sau khi người dùng duyệt — 2026-10-06

Đã áp dụng trực tiếp vào bộ OCR đang dùng: [20261005-v001-rd](D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd).

Phạm vi là 39 crop OCR có cờ enhancement_preview. Theo kết quả đã lưu và xác nhận của người dùng trong chat, giữ 5 ảnh, loại 34 ảnh chưa được chấp nhận. App lưu bằng tài khoản Codex AI; xác nhận của người dùng trong chat là căn cứ áp dụng, không tự nhận tài khoản đó là danh tính người duyệt.

Giữ: `type3_004.jpg`, `type2_680.jpg`, `type3_007.jpg`, `type3_002.jpg`, `type3_005.jpg`.

34 ảnh bị loại gồm 25 train và 9 validation. Đã chuyển file ảnh ra khỏi images, bỏ dòng manifest và nhãn TSV; source_records.csv giữ lịch sử với status review_excluded. Bản sao khôi phục ảnh và metadata cũ nằm tại [recovery-review-exclusions-20261006-v002](D:/Plate-Data-derived/archive8-ocr/recovery-review-exclusions-20261006-v002).

| Tập | Crop thật | Generated | Tổng |
|---|---:|---:|---:|
| Train | 5.211 | 4.252 | 9.463 |
| Validation | 646 | 0 | 646 |
| Test | 654 | 0 | 654 |
| Tổng | 6.511 | 4.252 | 10.763 |

Giữ nguyên group và phân hoạch; test.tsv không đổi byte. Không sửa ảnh hoặc nhãn của 5 ảnh giữ lại. Detection và archive nguồn không bị sửa. 25 ảnh generated liên quan vẫn giữ vì yêu cầu này chỉ áp dụng cho 39 crop đang duyệt; không tự suy rộng sang ảnh generated hoặc ảnh cùng transcript.

Kiểm tra độc lập: PASS cho cấu trúc, checksum, byte/pixel ảnh, nhãn TSV, charset, group và leakage. 13 fixture OCR và 7 test app đạt. Lần thử ghi group_map gặp lỗi cột CSV, đã tự khôi phục toàn bộ trước khi chạy lại; checksum đầu vào lần sau khớp bản gốc. Kết quả cuối đã kiểm tra và áp dụng thành công.

App hiện có 977 ảnh trong queue hoạt động, nhóm enhancement_preview còn 5 ảnh. Lịch sử review_progress vẫn giữ nguyên; CSV xuất chỉ gồm ảnh còn hoạt động.

Chi tiết: [review_exclusions.json](D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd/review_exclusions.json), [validation.json](D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd/validation.json).

## Xác nhận validation OCR từ người dùng

Người dùng xác nhận đã kiểm tra đủ 646 crop validation còn lại và trả lời: “Tất cả nhãn đều đúng, giữ nguyên”. Ghi nhận chấp nhận toàn bộ nhãn validation hiện hành theo xác nhận trực tiếp trong chat. Không tạo giả quyết định duyệt từng ảnh trong app; không thay đổi ảnh, nhãn, split hoặc checksum của dataset. Xác nhận được gắn với SHA-256 của manifest, labels/validation.tsv và split hiện tại; mỗi ảnh được liệt kê trong [biên bản](D:/ChatGPT/TLCN-KLTN/artifacts/dataset-review-app-20261005-v001/ocr-validation-user-confirmation-20261006.json). Đây là kết quả kiểm tra do người dùng xác nhận, chưa phải kết quả CER hoặc exact-plate accuracy của mô hình.
