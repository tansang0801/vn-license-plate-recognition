# Kiểm tra chất lượng ảnh nguồn data6

Ngày 03/10/2026. Phạm vi là file nguồn hiện có tại `D:\Plate-Data\data6`, trước export/chuẩn hóa của pipeline OCR. Đây là crop đã tồn tại, không có bằng chứng rằng chúng là ảnh camera nguyên bản trước mọi preprocessing.

## Phương pháp và integrity

Đối chiếu listing, size, mtime_ns và stream SHA-256 của 4.564 file data6 với `D:\Plate-Data\audit\_raw\_report\inventory.csv`. 4.564/4.564 file khớp, gồm 2.282 ảnh và 2.282 nhãn; không phát hiện thiếu/thừa, hash/mtime drift hoặc đổi file trong lượt đọc. Đọc một pass SHA với 57.649.775 byte ảnh+nhãn ở mức ứng dụng. Đây không phải snapshot được publish hoặc kiểm nguồn sau chạy bằng pass hash thứ hai.

Tái sử dụng 2.282/2.282 dòng chất lượng đã đo trong image_quality_metrics.csv, join file_id/path qua inventory có SHA khớp nguồn. Không chạy lại audit ảnh/decode toàn bộ. Sau đó mở 7 file nguồn theo strata thấp/median/cao blur, tối nhất, sáng nhất, tương phản thấp và crop dài median blur. Mẫu có chủ đích để hiểu giới hạn, không dùng suy tỷ lệ lỗi toàn tập. Người quan sát: Codex AI-assisted; chưa có human signoff về khả năng đọc từng ký tự hoặc nhãn.

## Thống kê toàn nguồn từ audit có integrity khớp

| Metric | Min | P5 | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| Blur normalized long side≤640 | 3,056 | 4,031 | 6,333 | 68,823 | 120,271 |
| Brightness mean, 0–255 | 62,289 | 98,291 | 140,683 | 173,185 | 208,191 |
| Brightness std | 42,820 | 58,105 | 72,046 | 98,288 | 106,466 |
| Dark pixel ratio | 0,000094 | 0,020905 | 0,098400 | 0,277524 | 0,449992 |
| Bright pixel ratio | 0 | 0 | 0,016498 | 0,379359 | 0,647493 |

Percentile dùng nội suy tuyến tính trên sorted values. Blur là metric của toàn crop, phụ thuộc hình ảnh/scale/layout; không có ngưỡng phổ quát suy unreadable từ giá trị này. Median nhỏ được diễn giải cùng ảnh xem trực quan, không tự tạo blacklist.

| Cờ audit | Crop | Ý nghĩa |
|---|---:|---|
| Blur outlier tương đối | 0 | Không chứng minh toàn nguồn sắc nét |
| Bottom 5% blur | 115 | Queue theo ranking; không phải 115 nhãn sai |
| Dark/bright mean outlier | 46 / 17 | Cần xem vùng ký tự |
| Dark/bright pixel ratio outlier | 67 / 628 | Nền biển sáng/đen có thể tạo cờ; không đồng nghĩa glare hay cháy ký tự |
| Low contrast outlier | 6 | Review, không tự loại |
| Aspect/small-image/size flags | 504 mỗi loại | Tương ứng crop dài 780×165 trong audit; không cộng thành 1.512 ảnh lỗi |

Độ phủ kích thước: 1.778 crop 760×560, 504 crop 780×165. Nhãn nguồn có 19.485 bbox ký tự, 32 ID; ID 18 có 2 bbox, ID 19/24/26/32 không xuất hiện trong khoảng 0–35. Ý nghĩa ký tự của ID chưa được schema nguồn xác nhận. Các số mapping/coverage không xác nhận nhãn semantic đúng.

## Quan sát trực tiếp 7 ảnh nguồn

Không chép chuỗi biển số vào báo cáo. Ref file sau dùng để tái xem mẫu, không phải quyết định accepted/rejected.

| Stratum | Relative path trong data6 | Nhận xét AI sơ bộ |
|---|---|---|
| Blur thấp nhất | images/train/4xemay2071.jpg | Mờ mạnh, một số nét hàng trên khó phân biệt; cần review khả năng đọc và nhãn |
| Blur median | images/val/13xemay683.jpg | Mềm/mờ rõ, vẫn thấy hình dạng nhiều ký tự; không xác minh toàn chuỗi chỉ bằng metric |
| Blur cao nhất | images/test/5CarLongPlate555.jpg | Crop dài, cạnh ký tự rõ hơn các mẫu hai hàng; có nghiêng/perspective |
| Mean tối nhất | images/train/3CarLongPlate782.jpg | Tối nhưng vẫn nhìn thấy nhiều nét ký tự; không tự loại vì brightness |
| Mean sáng nhất | images/test/6xemay397.jpg | Mờ, vùng sáng và hàng trên nhạt; cần review ambiguity. Hình dạng giống mẫu blur thấp, có thể là biến thể; chưa xác nhận duplicate |
| Contrast thấp nhất | images/train/4xemay2288.jpg | Mờ/softness đáng kể, chưa đủ evidence human để quyết định đọc chắc mọi ký tự |
| Crop dài median blur | images/train/3CarLongPlate566.jpg | Đọc hình dạng ký tự dễ hơn vài mẫu hai hàng, vẫn có softness ở viền |

Kích thước pixel lớn không khôi phục chi tiết mất do crop/phóng to. Từ mẫu này thấy sự khác biệt chất lượng giữa các crop, nhưng không kết luận tỷ lệ blur/unreadable cho toàn nguồn hoặc rằng mọi crop dài đều tốt hơn crop hai hàng.

## Kết luận và việc cần làm

Dữ liệu nguồn có integrity khớp audit và có tiềm năng dùng pilot ký tự có điều kiện. Chưa đủ bằng chứng gọi toàn bộ 2.282 crop sẵn sàng làm ground truth OCR: chất lượng nét ký tự không đồng đều, mapping thiếu schema, lớp hiếm/absent, review semantic từng crop chưa được người ký.

Trước accepted/export: profile nguồn bằng audit đã khớp SHA, review toàn bộ crop được giữ với overlay, xác minh từng ký tự/order/bbox; lưu readable/difficult_but_readable/unreadable/uncertain cùng evidence. Crop khó nhưng nhãn xác minh được có thể giữ như slice khó; ambiguity chưa giải quyết quarantine. Không tự sharpen/upscale, không dùng OCR proposal làm ground truth, không loại chỉ dựa blur/brightness.

Quality gate O16 trong spec/plan đánh giá evidence và coverage, không chứng minh chất lượng mô hình. Validator output là bước bổ sung sau đó, không thay thế review chất lượng ảnh nguồn.
