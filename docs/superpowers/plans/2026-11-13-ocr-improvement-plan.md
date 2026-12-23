# Kế hoạch cải thiện OCR biển số (2026-11-13)

Nguồn: góp ý của thầy (nhận 2026-11-13), phân tích lỗi của F, các thử nghiệm đã chạy (T0/T1/T2, thử phóng ảnh, thử cắt đôi crop), kết quả tìm kiếm của phiên nhánh.
Mọi con số dưới đây là số đo trong dự án (validation `val_real` 646 ảnh); ngưỡng thành công/dừng là **đề xuất**, chưa chạy. Tập test OCR đã mở một lần (2026-11-10, F 509/654), **không dùng để chọn mô hình**.

## 0. Bằng chứng hiện có (đã đo)

| Điều | Số đo | Nguồn |
|---|---|---|
| F trên validation | 523/646 đúng, edit 333, CER 6,34% | gate F |
| T1 (3D) hai seed | đúng 528 và 535, edit 316 và 320 | OCR-TILT3D-20261110/112 |
| T2 (T1 + thu nhỏ) hai seed | đúng 533 và 530, edit 323 và 310; không khác T1 vượt nhiễu seed | OCR-TILT3D-20261112-001/002 |
| Lỗi theo chiều rộng crop | dưới 45 px: 78% tổng edit | PHAN-TICH-LOI-F-THEO-DO-RONG |
| 123 ảnh sai: nhóm nguyên nhân (xem tay, một người gán) | quá nhỏ 47% ảnh / 42% edit; chéo 24% / 17%; tối-mờ 13% / 19%; cháy sáng 3% / 8%; crop sai 2% / 6%; nhãn nghi sai 4% / 5% | OCR-ERROR-REVIEW-20261113 |
| 87% ảnh sai vào OCR dưới dạng crop gốc (`fallback_original`) | 107/123 | như trên |
| Ảnh vuông rơi về crop gốc | 232 ảnh, sai 39%, 240/333 edit (72%) | probe cắt đôi |
| Cắt đôi crop khi gom hàng thất bại | tốt nhất 498/646, edit 475 (kém baseline) | OCR-SPLIT-FALLBACK-PROBE |
| Phóng ảnh / đổi nội suy trước OCR | 509–521 đúng (kém baseline) | OCR-RESIZE-PROBE-20261112 |

Điều **chưa đo**: chất lượng crop do detector YOLO thực sự cắt trong pipeline đầy đủ; hiệu năng trên biển chéo thật (chưa có tập được người xác nhận).

## 1. Nguyên tắc theo góp ý của thầy

1. Xử lý nhóm lỗi lớn nhất trước (đã thống kê ở mục 0).
2. Nếu crop vào OCR còn chéo/méo thì sửa khâu detect + căn chỉnh trước. Mới có bằng chứng một phần (29/123 ca sai còn chéo; crop validation không phải đầu ra YOLO).
3. Huấn luyện OCR trên ảnh đã qua đúng các bước như lúc suy luận (rectify nếu có, gom hàng, JPEG q95), không huấn luyện trên ảnh thẳng rồi kiểm tra trên ảnh chéo.

## 2. Giai đoạn A: không train, chi phí thấp (làm trước)

| Mã | Việc | Đo bằng | Thành công | Dừng |
|---|---|---|---|---|
| A1 | Ensemble T1 + T2 (trung bình softmax, hai seed, cả hai checkpoint đã có) | Tổng edit và số đúng trên 646 ảnh; theo nhóm rộng | Edit thấp hơn checkpoint đơn tốt nhất | Không thấp hơn → bỏ |
| A2 | Đo pipeline đầy đủ YOLO → crop → OCR trên mẫu ảnh nguyên khung có nhãn (ví dụ 500 ảnh VNLP, nhãn trong tên file) so với crop theo hộp nhãn; đo IoU hộp YOLO so với hộp nhãn, tỉ lệ crop thiếu/lệch, và chuỗi đúng | Tỉ lệ chuỗi đúng của hai đường; IoU trung bình; số crop lệch | Biết được lỗi detect/crop chiếm bao nhiêu | Dùng chỉ để quyết định có làm giai đoạn D |
| A3 | Báo cáo 5 ảnh validation nghi nhãn sai (có `??` hoặc không khớp ảnh) cho bạn xác nhận | Danh sách ảnh | Bạn xác nhận | Không sửa nhãn nếu bạn chưa duyệt |

## 3. Giai đoạn B: tập đánh giá chéo/nhỏ thật (cần công của bạn)

- Chọn khoảng 200–300 crop nhỏ hoặc chéo từ nguồn đã có hợp lệ về giấy phép (ví dụ ảnh nguyên khung VNLP hoặc ảnh đường phố), **bạn tự gán chuỗi biển**; đặt tên riêng (ví dụ `val_hard`), không đưa vào train.
- Dùng tập này để: (1) đo T1/T2/F trên cùng tập; (2) đếm nhóm lỗi (chéo, nhỏ, mờ, cháy sáng) trên ảnh thật; (3) quyết định giai đoạn D.
- Kiểm trùng ảnh với train/validation/test archive8 trước khi dùng.

## 4. Giai đoạn C: train có đối chứng (cần bạn đồng ý, chạy trên Colab)

Cùng giao thức T1: init từ F, 8 epoch, batch 32, lr 2e-5, gate `val_real` (≥ 523 đúng, edit ≤ 333), tối thiểu **3 seed**, báo theo nhóm rộng, kiểm cặp (McNemar) cho F so với mô hình mới.

| Mã | Việc | Thành công (đề xuất) | Dừng |
|---|---|---|---|
| C1 | VNLP hạ độ phân giải: lấy vài nghìn crop VNLP (bỏ chuỗi trùng archive8, kiểm ảnh gần trùng), hạ xuống 16–48 px bằng chuỗi suy giảm nhiều bước (mờ, nhiễu, JPEG, thu nhỏ), trộn với 5.211 crop thật; gọi là nhãn nguồn chưa xác nhận | Edit trung bình giảm ≥ 15 so với T1 và giảm ở nhóm dưới 45 px | Không đạt gate, hoặc khoảng giữa các seed trùng khoảng của T1 |
| C2 | Mô hình lớn hơn (PARSeq cỡ lớn hơn Tiny) | Vượt T1 vượt nhiễu seed | Không vượt. **Lưu ý:** cần tải trọng số (cần bạn đồng ý) và app hiện chỉ nạp kiến trúc Tiny với danh sách SHA tin cậy; dùng mô hình khác phải sửa app |

## 5. Giai đoạn D: căn chỉnh/rectify (chỉ làm nếu giai đoạn A–B chứng minh cần)

Điều kiện kích hoạt (đề xuất): trên `val_hard` và trên mẫu YOLO ở A2, nhóm chéo/méo chiếm ≥ 30% tổng edit.
- Cần mô hình dự đoán 4 góc biển (keypoint hoặc phân đoạn) và dữ liệu có nhãn 4 góc. `duydieunguyen/licenseplates` theo mô tả có polygon góc biển, **chưa xác minh giấy phép và nội dung**.
- Warp về mặt phẳng, rồi huấn luyện OCR trên ảnh sau rectify, với augmentation nhỏ mô phỏng sai số của rectifier (không dùng yaw ±45° như T1).
- Rủi ro: rectify sai làm ảnh méo, có thể kém hơn ảnh gốc; ảnh quá nhỏ khó xác định góc.

## 6. Chưa khuyên làm lúc này

- Siêu phân giải: không có cặp thấp/cao thật; phóng ảnh đơn giản đã làm kém F; mô hình có thể bịa ký tự.
- Giải mã ràng buộc định dạng biển: 0↔9, 5↔6 vẫn hợp lệ nên ít hiệu quả (đánh giá, chưa đo).
- Tự huấn luyện bằng nhãn giả: nhãn sai tích lũy lỗi.

## 7. Quy tắc chung

- Không dùng tập test để chọn; không sửa dữ liệu gốc, nhãn, split; làm trên bản sao.
- Ghi mỗi lần chạy vào `docs/nhat-ky-thuc-nghiem-colab.md` (cấu hình, dữ liệu, kết quả, chưa kiểm).
- Tách rõ: đo được / đề xuất / chưa xác minh. Các nguồn bài báo mà phiên nhánh trích dẫn (Atienza, CLIP4STR, SVTRv2, UFPR-SR-Plates, TextZoom...) **chưa xác minh toàn văn**; mở từng nguồn trước khi đưa vào báo cáo.
- Muốn dùng mô hình mới trong app: thêm SHA256 vào `OCR_TRUSTED_REPACK_CHECKPOINTS` (việc do bạn quyết).

## 8. Thứ tự đề xuất

A1 → A2 → A3 (không train) → B (gán nhãn) → C1 (nếu A/B cho thấy ảnh nhỏ vẫn là điểm nghẽn) → C2 → D (nếu đủ điều kiện kích hoạt).

## 9. Quyết định cần bạn

1. Cho phép chạy A1 và A2 (chỉ suy luận, trên máy local).
2. Nguồn ảnh cho `val_hard` và bạn có thời gian gán khoảng 200–300 chuỗi không.
3. Có đồng ý tải trọng số PARSeq lớn hơn cho C2 không (và chấp nhận phải sửa app nếu muốn dùng).
