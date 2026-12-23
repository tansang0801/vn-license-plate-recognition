# Đánh giá sơ bộ bộ vn_license_plate trong archive (9)

Ngày 07/10/2026. Người dùng hỏi bộ này có phù hợp bổ sung các trường hợp khó cho model Detection hiện tại hay không.

Nguồn local: C:\Users\PC\Downloads\archive (9)\vn_license_plate. Chưa xác minh URL nguồn/license. Không nạp file license_plate_detector.pt đi kèm, không sửa dữ liệu, không gộp/train.

## Kết luận

Có tiềm năng làm nguồn bổ sung cho Detection, nhưng chưa phù hợp để dùng nguyên trạng. Một số ảnh được xem có biển số Việt Nam thật, cảnh tối, góc nghiêng, ảnh đường phố và nhiều biển cùng ảnh. Tuy nhiên còn nhiều cảnh/xe lặp, ảnh crop cận biển và trùng giữa split; chưa chứng minh toàn bộ 5.076 ảnh đều là ảnh khó hoặc sẽ cải thiện model.

## Kiểm đã chạy

| Split | Ảnh | File nhãn |
|---|---:|---:|
| train | 3.814 | 3.814 |
| valid | 1.254 | 1.254 |
| test | 8 | 8 |

Đã đọc ảnh/nhãn train và valid để kiểm header, YOLO class 0, số cột, giá trị hữu hạn, miền tọa độ và hình học bbox. Test chỉ đếm file; không mở ảnh/nhãn test. Có 5.969 bbox qua kiểm hình học trong train/valid, 609 ảnh có từ hai bbox hợp lệ trở lên, cao nhất chín bbox. Chưa kiểm ngữ nghĩa toàn bộ bbox/biển bị bỏ nhãn.

Phát hiện ba nhãn có bbox vượt biên: train greenpack_1555.png, train greenpack_1663.png, valid greenpack_1464.png. Cần xem và xử lý minh bạch trong derivative; không âm thầm sửa nguồn.

SHA256 train/valid phát hiện 47 nhóm ảnh trùng byte, tương ứng 48 ảnh dư. Trong đó **16 nhóm trùng nằm ở cả train và valid**, nên split sẵn có gây rò rỉ trực tiếp. Ví dụ train clip13_38.jpg và valid clip13_new_0.jpg cùng hash.

Đã xem train carlong_0018.png và valid carlong_0019.png: cùng biển 51F-687.84/cùng xe trong bối cảnh bãi đỗ, khác frame. Như vậy ngoài trùng byte còn có ít nhất một ví dụ cùng xe qua hai split. Các prefix greenpack/carlong/Tgmt/Dieu/Hung xuất hiện ở cả train/valid; prefix chỉ là dấu hiệu, không phải group ID đã xác minh.

Không thấy hash file trùng với image_sha256 trong master_split.csv bộ Detection hiện hành. Đây chỉ là so byte: ảnh đổi codec/resize vẫn có thể trùng nội dung; cần kiểm pixel/perceptual/xe-video trước khi gộp. Không mở ảnh/nhãn test của bộ hiện hành để đối chiếu.

Nhãn hiện thấy là bbox YOLO một lớp License_Plate, chưa thấy transcript OCR. Vì vậy bộ này dùng trực tiếp cho Detection; muốn dùng cho OCR cần crop và gán/kiểm nhãn chuỗi riêng.

dataset.yaml đặt ở root nhưng ghi ../train/images, ../valid/images, ../test/images. Khi tích hợp cần ghi lại đường dẫn đúng trong derivative; không dùng nguyên YAML mà chưa kiểm resolution đường dẫn.

## Đề xuất nếu triển khai bổ sung

1. Xác minh nguồn/license và đối chiếu trùng/gần trùng với toàn bộ dữ liệu hiện hành bằng metadata/features được phép dùng.
2. Gom candidate theo xe/video/cảnh đã xác minh; loại trùng và xử lý ba bbox vượt biên qua một derivative có manifest/quyết định.
3. Chọn các cảnh khó/cảnh đa biển có nhãn đầy đủ, tránh để hàng trăm frame tương tự lấn át dữ liệu mới.
4. Tạo split candidate theo group; giữ split/nhãn/test khóa của bộ hiện hành. Không gộp nguyên train/valid/test của candidate vào train.
5. Fine-tune run riêng, so validation hiện hành và nhóm validation khó mới; chưa mở test để chọn cấu hình.

Bằng chứng máy đọc được: artifacts/dataset-candidate-archive9-20261007/audit.json và train-valid-inventory.json. Script: scripts/audit_archive9_candidate.py. Không có lần train/model inference trong đánh giá này.
