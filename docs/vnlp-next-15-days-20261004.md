# Định hướng 15 ngày: 04–18/10/2026

Mục tiêu đến 18/10: có một phiên bản nhận diện biển số chạy được từ ảnh đầu vào đến chuỗi ký tự, có kết quả đánh giá, checkpoint có thể chạy lại và demo để trình bày. Ưu tiên hoàn tất một hệ thống cơ bản có bằng chứng trước khi mở rộng tính năng.

Đây là kế hoạch đề xuất. Việc viết tài liệu này không chạy train, không sử dụng tập test, không thay đổi dataset hoặc tăng ngân sách GPU.

## Điểm xuất phát đã kiểm tra

- Dataset detector VNLP đã chia theo group: train 29.784, validation 3.723, test 3.722; validation.json PASS. Bản hiện hành là `D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1`.
- Kế hoạch thí nghiệm detector G19 đã chốt; G20 và chia tập đã hoàn tất. Mã adapter resize/evaluator và runtime A100 vẫn cần triển khai/kiểm tra; chưa có kết quả huấn luyện.
- Có dataset OCR riêng `D:/Plate-Data-derived/archive8-ocr/20261003-v001`: train 9.488, validation 655, test 654. Validation/test chỉ dùng ảnh cropped; generated bổ sung train. Đây là dataset nhãn chuỗi, không phải bbox từng ký tự. Nhãn nguồn phần lớn chưa được người kiểm chứng; bản data6 cũ không phải hướng OCR đang hoạt động.
- Alphabet archive8 có ký tự Đ; model OCR và bộ mã hóa phải giữ Đ. Khả năng đọc cả biển một/hai hàng cần kiểm tra thực tế.

## Lịch làm việc

| Ngày | Việc ưu tiên | Đầu ra cần có |
|---|---|---|
| 04–05/10 | Chuẩn bị notebook Colab, loader/evaluator, kiểm tra A100 và package checksums. Kiểm tra bbox sau resize, RGB và offline/runtime letterbox tương đương. Kiểm tra mẫu nhãn OCR và tương thích alphabet/layout. Kiểm tra overlap giữa các nguồn dùng trong pipeline; nếu phát hiện train–test overlap, giải quyết bằng version mới trước train. | Notebook chạy smoke test; cấu hình/runtime được lưu; danh sách lỗi dữ liệu/adapter có hướng xử lý. |
| 06–07/10 | Chạy đợt B1/B2 đã đăng ký, tổng tối đa 4 giờ A100, gồm sàng lọc và xác nhận nếu đủ thời gian. Dùng validation để so sánh, giữ nguyên test. | Bảng so sánh resize/size, mAP50–95, recall biển nhỏ và thời gian/bộ nhớ; quyết định có đủ bằng chứng hay chưa. |
| 08–11/10 | Train detector với cấu hình được chọn, theo dõi validation để dừng khi chất lượng ổn định. Đồng thời xây OCR baseline đọc chuỗi và đánh giá trên validation; fine-tune nếu baseline chưa đáp ứng và còn thời gian. Các lượt GPU xếp lần lượt, không giả định có nhiều A100. | Checkpoint detector; OCR baseline/checkpoint phù hợp; đường cong học, log và lỗi mẫu. |
| 12–14/10 | Nối detector → crop biển → OCR → chuỗi chuẩn hóa. Xử lý thứ tự biển hai hàng và hiển thị ảnh/bbox/kết quả. Làm demo ảnh trước, sau đó video ngắn hoặc webcam nếu ổn định. | Pipeline chạy từ ảnh đầy đủ; demo cơ bản; đo latency trên máy Windows thực tế. |
| 15–16/10 | Đóng băng model, resize, thresholds và cách chuẩn hóa. Khi có quyền đánh giá test cuối cùng, chạy các tập test được giữ riêng; đánh giá detector, OCR trên crop và toàn pipeline trên bộ ảnh có transcript đáng tin cậy. | Bảng kết quả test, mẫu lỗi, denominator và giới hạn nhãn rõ ràng; không chỉnh model theo test rồi gọi cùng test là độc lập. |
| 17–18/10 | Hoàn thiện phần phương pháp/thí nghiệm, bảng/biểu đồ, video demo và hướng dẫn chạy. Dành thời gian sửa lỗi tích hợp và kiểm tra chạy lại. | Báo cáo, slide, video demo, model/config/log đã lưu và bản demo có thể mở lại. |

## Các chỉ số cần báo

- Detector: mAP50, mAP50–95, precision/recall; recall biển nhỏ theo định nghĩa đã đóng băng, tốc độ trên máy triển khai.
- OCR: tỷ lệ đúng nguyên chuỗi biển và CER (tỷ lệ lỗi ký tự); báo riêng nhóm một/hai hàng khi layout đã được kiểm chứng. Kết quả trên nhãn nguồn chưa review phải ghi đúng mức bằng chứng.
- Toàn pipeline: tỷ lệ đọc đúng nguyên biển từ ảnh đầy đủ và latency; báo rõ số ảnh/biển có transcript được kiểm tra, số bỏ sót và lỗi OCR. Điểm OCR trên crop đẹp không thay thế điểm pipeline trên crop do detector tạo.
- Quyền dùng test để đánh giá cuối cùng là bước riêng với quyền chia tập; kế hoạch này chưa thực hiện đánh giá đó.

## Thứ tự ưu tiên khi thiếu thời gian

1. Giữ notebook tái lập, detector hoạt động, OCR baseline và demo ảnh hoàn chỉnh.
2. Giảm số lượt tuning/fine-tune có lợi ích chưa rõ; không mở tìm kiếm nhiều họ model cùng lúc.
3. Để webcam/tracking nâng cao, giao diện đẹp, đóng gói installer và tính năng lịch sử phức tạp sang sau.
4. Nếu thí nghiệm 4 giờ chưa đủ bằng chứng, giữ cấu hình reference 640 để xây baseline và báo lựa chọn chưa được chứng minh tối ưu. Chỉ mở rộng ngân sách khi được phép.
5. Giữ phần viết báo cáo chạy cùng quá trình thực nghiệm; không dồn việc ghi log/chụp hình/bảng kết quả vào ngày cuối.

Trần 4 giờ đã duyệt chỉ áp dụng đợt thí nghiệm tiền xử lý detector. Train detector chính thức và OCR là công việc riêng; ước tính thời gian từ tốc độ đo thực tế, ghi ngân sách trước khi chạy. Không cam kết trước một tỷ lệ accuracy hoặc FPS khi chưa có đo đạc.

## Nguồn và nguyên tắc triển khai

- [Ultralytics validation](https://docs.ultralytics.com/modes/val/): các chỉ số và cơ chế validation; mã YOLO11 đã ghim phiên bản trong G19 vẫn là nguồn quyết định API cụ thể.
- [Ultralytics export](https://docs.ultralytics.com/modes/export/): phương án xuất model để tích hợp; phải kiểm tra chất lượng và tốc độ bản export trên máy triển khai.
- [PaddleOCR text recognition](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html): tham khảo OCR baseline. Chưa chọn model/phiên bản chỉ từ tên thư viện; phải kiểm tra charset, Đ và layout với dữ liệu hiện hành.
- Hồ sơ tại `docs/archive8-ocr-execution.md`, `docs/archive8-ocr-contract.md` và validation.json của split VNLP được đọc để xác định điểm xuất phát. Lịch và phạm vi 15 ngày là lựa chọn quản lý công việc, không phải dự báo thời gian train của tài liệu nguồn.
