# Kiểm tra chất lượng nguồn VNLP tại D:\TLCN\detection

Ngày 03/10/2026. Phạm vi: ảnh nguồn VNLP trong `D:\TLCN\detection`, bỏ subtree audit. Đây là đánh giá nguồn bằng bằng chứng audit hiện có và xem lại mẫu nguồn; không chạy lại preprocessing, không sửa ảnh và không train.

## 1. Bằng chứng và mức xác minh

- Audit nguồn: `D:\TLCN\detection\audit\_raw_report`.
- Snapshot S1: `D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43`.
- Audit ghi 37.301 file, trong đó 37.297 JPG và 4 non-image. Audit đã decode toàn bộ 37.297 ảnh thành công; không có decode failure tại thời điểm audit.
- S1 checks.json ghi G01–G03 PASS với 2 passes SHA nguồn, 3.736.151.581 byte/pass. Đây là kết quả lịch sử của S1, không phải lượt xác minh toàn nguồn mới ngày lập báo cáo này.
- Ngày lập báo cáo: đối chiếu 37.297 dòng image_quality_metrics.csv với source_files.csv S1 theo relative_path+SHA; 37.297 path duy nhất và 0 join mismatch. Vì vậy thống kê dưới đây thuộc đúng baseline VNLP đã khóa.
- Xem lại 6 mẫu nguồn có chủ đích; trước khi mở, SHA từng mẫu khớp S1 và stat trước/sau đọc không đổi. Đã hash 503.259 byte cho 6 mẫu, thêm các lượt đọc để hiển thị ảnh. Không rehash/decode toàn bộ nguồn hiện tại; không tuyên bố toàn bộ nguồn hiện tại đã được xác minh lại.
- Quan sát mới là Codex AI-assisted, không phải human signoff nhãn/khả năng OCR. Không chép chuỗi biển số hoặc ảnh cá nhân vào báo cáo.

## 2. Chất lượng kỹ thuật và kích thước vùng biển

| Metric toàn baseline | Min | P5 | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| BlurScore toàn ảnh | 23,462 | 444,849 | 787,957 | 2.970,756 | 9.882,713 |
| Mean luminance, 0–255 | 9,413 | 46,979 | 99,866 | 130,252 | 177,941 |
| Luminance std | 13,272 | 41,291 | 58,649 | 75,153 | 93,445 |
| Bbox width native, px | 28 | 43 | 178 | 513 | 3.621 |
| Bbox height native, px | 23 | 44 | 71 | 128 | 836 |
| Bbox area/image area | 0,002266 | 0,006406 | 0,070247 | 0,156689 | 0,685 |

Percentile dùng nội suy tuyến tính trên sorted values. Width/height percentile là phân bố riêng, không ghép chúng thành một bbox percentile giả. Nhóm two_rows có bbox area median khoảng 0,0123: biển nhỏ hơn tương đối trong frame, cần slice biển nhỏ khi đánh giá detector. Kích thước native không phải kích thước sau runtime letterbox.

| Cờ audit | Số ảnh | Cách diễn giải |
|---|---:|---|
| Quá tối theo robust z | 15 | Queue, không tự rejected |
| Quá sáng theo robust z | 1 | Nền sáng có thể tạo cờ dù biển còn tốt |
| Tương phản thấp | 8 | Cần xem vùng biển |
| Blur robust z dưới -3,5 | 0 | Cutoff audit khoảng -303,86 ngoài miền score khả dĩ; không chứng minh không mờ |
| Độ phân giải hiếm | 3 | Review frame/orientation khi có evidence |
| Bbox area >0,50 | 6 | Review geometry, không tự kết luận bbox sai |

Cờ chồng lấp, không cộng thành số unique lỗi. Audit manual_review_results.csv có 320 mẫu phân tầng, 25 được đánh dấu nghi mờ nhẹ. Không suy 25/320 là tỷ lệ ảnh mờ của toàn dataset. BlurScore toàn ảnh có thể cao do nền nhiều chi tiết dù biển nhỏ/mờ; không dùng một cutoff để blacklist nguồn.

## 3. Xem lại mẫu nguồn

Các sample được chọn từ metric, không phải holdout ngẫu nhiên. Source SHA là ref truy vết vào inventory; không ghi filename chứa plate text.

| Sample | Stratum | Bbox native | Quan sát AI sơ bộ | Source SHA |
|---|---|---|---|---|
| Q01 | BlurScore nhỏ nhất | 463×64 | Biển vẫn định vị được, nét mềm và perspective nghiêng; không suy chữ chính xác từ filename | 93e7f7882c361e4d939b98a5b80d0c41b651eb0e9bb0d99b37496db9c430cc0f |
| Q02 | Mean tối nhất | 151×115 | Toàn cảnh rất tối, vùng biển vẫn có nét tương phản; không tự loại theo mean toàn ảnh | cb455f7c0285cf0fba5cc08fd56134685d2de842f4de15eb9fe93a695b1bfe53 |
| Q03 | Mean sáng nhất | 106×79 | Nền cháy sáng/ngược sáng, vùng biển vẫn thấy; metric toàn ảnh không thay quality ROI | 9ce0aa3bd788aa89e65f4eb81df737f1da6a591ecf55d8201911b5cc747df9e3 |
| Q04 | One_row median blur | 419×71 | Biển lớn, nét rõ hơn mẫu Q01, thuận lợi định vị | 9aa4938f7bec8f530eb88d846ddd2c7a0c6d87f37f1412542735e77136a01af6 |
| Q05 | Two_rows median blur | 46×44 | Biển nhỏ trong toàn cảnh xe/trạm, chi tiết ký tự hạn chế ở frame này | a1121a820395a1610174c59e978a6f276ef977a93670b81441bf6880eae67467 |
| Q06 | Xe máy median blur | 105×81 | Biển định vị rõ, kích thước vừa; chưa ký xác nhận OCR từng ký tự | c7e791dad3e791c30de22c813da0d30b1c3c5e8497281b7b78e4bac6781faf57 |

Với detection, ảnh khó đọc ký tự vẫn có thể có bbox hợp lệ và hữu ích. Với OCR, cần thêm crop-level/readability review từng ký tự; không tự dùng nhãn filename làm ground truth OCR. Không so BlurScore VNLP và data6 trực tiếp để xếp nguồn tốt/xấu vì scale, framing và cách đo khác nhau.

## 4. Chất lượng nhãn, duplicate và đa dạng của nguồn

Audit gốc ghi toàn bộ 37.297 bbox xyxy hợp lệ về geometry, nhưng tính hợp lệ cú pháp không xác nhận semantic mọi nhãn. Có 31 exact groups/62 paths với metadata xung đột; 41 filename cấu trúc chuỗi lạ; 5 mismatch trong mẫu review. Những phát hiện gốc đã là input cho adjudication S3/S4; không coi chúng là số lỗi chưa xử lý của artifact dẫn xuất mới nhất.

Nguồn gồm 19.086 one_row, 12.618 two_rows, 5.593 two_rows_label_xe_may. Tên thư mục không thay layout đã review. Prefix 36 chiếm 27.659/37.256 chuỗi cấu trúc hợp lệ, khoảng 74,24%; bối cảnh trong mẫu chủ yếu đăng kiểm, không thấy cảnh đêm rõ trong 320 mẫu. Không suy toàn nguồn tuyệt đối không có ảnh đêm.

Biển lặp và near variants làm random image split đánh giá quá lạc quan. Chất lượng dataset còn bao gồm grouping và độ đa dạng; ảnh rõ không khắc phục được thiếu bối cảnh/địa phương độc lập.

## 5. Kết luận cho nguồn VNLP

Nguồn VNLP có chất lượng kỹ thuật tốt và có nhiều ảnh hữu ích cho pilot/fine-tune detection: decode thành công, geometry baseline hợp lệ và mẫu cho thấy biển thường định vị được. Tuy vậy ảnh/biển có độ rõ và kích thước khác nhau; metric blur toàn ảnh có hạn chế, và thiên lệch bối cảnh/prefix cùng duplicate cao làm giảm độ tin cậy khi suy rộng.

Không tự loại ảnh do dark/bright/blur score. Dùng quality slices để review và đánh giá, theo dõi recall biển nhỏ. Quy trình S1–S8 và split đã có artifact riêng; báo cáo này không chạy lại hoặc thay đổi chúng. Không có kết quả mô hình mới và không chứng minh chất lượng OCR/full-system chỉ từ quality audit nguồn.

Nguồn số liệu: inventory.csv, image_quality_metrics.csv, manual_review_results.csv, 00_audit_summary.md, 05_image_quality.md, 07_final_decision.md và S1/source_files.csv,checks.json tại các root ghi ở mục 1.
