# Ca nhận nhầm tòa nhà — 13/10/2026

Đối chiếu ảnh người dùng gửi với output của run20261013-152709-7502bdef/image-003, đúng4bbox/confidence/transcript. Chạy lại ảnh RGB gốc qua app thật với640/960/chia ảnh; giữ confidence0,25, NMS0,7, checkpoint và config. Không thay dataset hoặc train.

|Chế độ|Forward|Bbox|Prediction (chưa phải nhãn đúng)|
|---|---:|---:|---|
|standard640|1|2|#1 conf0.260: 560055023, #2 conf0.489: 79M185951|
|standard960|1|2|#1 conf0.423: 23N1876, #2 conf0.394: 53AC0038|
|tiled640|7|4|#1 conf0.478: 53HC00000, #2 conf0.260: 560055023, #3 conf0.435: 20HC0000, #4 conf0.667: 79M105951|

Hai bbox phía trên ảnh chia ô là tòa nhà/vùng nền, không phải biển số: #1confidence0,478, OCR53HC00000; #2confidence0,260, OCR560055023. #2đã tồn tại trong chế độ640; #1thêm ở chia ảnh. Vì vậy lỗi không chỉ do chia ảnh. Chia ảnh thêm biển thật ở xe ba bánh nhưng cũng thêm nền sai. #3/#4là vùng biển trên xe, chưa duyệt transcript.

OCR score trên nền #1=0,735/#2=0,653 không chứng minh đó là biển. OCR là mô hình đọc chuỗi trong crop; crop không phải biển vẫn có thể cho chuỗi giống biển. NMS xóa trùng, không xác nhận vật thể. Tăng confidence0,5 loại hai nền ở ca này nhưng cũng loại biển xe ba bánh0,435; motorbike0,667 giữ lại. Không chốt threshold từ một ảnh.

Kết luận nguyên nhân ở ranh giới pipeline: detector phát sinh crop nền; OCR vẫn decode crop. Chưa chứng minh nguyên nhân huấn luyện cụ thể (thiếu hard negatives/domain shift chỉ là giả thuyết). Ghi ca lỗi để tạo nhóm đánh giá có bbox được duyệt. Không tự lấy prediction làm nhãn.

Hướng xử lý dữ liệu: thu thập ảnh nền/tòa nhà/biển hiệu dễ nhận nhầm và ảnh có biển nhỏ trong bối cảnh tương tự. Ảnh toàn cảnh có biển phải gán đủ các biển theo policy; chỉ crop đã xem và xác nhận không có biển mới dùng như mẫu nền label rỗng. Giữ nhóm đánh giá riêng theo cảnh/nguồn, không vừa tune vừa tính điểm trên ảnh này. Sau đó train run mới, so recall biển nhỏ và số false positives/ảnh. [Tài liệu Ultralytics về thu thập ca khó và nhãn](https://docs.ultralytics.com/yolov5/tutorials/train-custom-data/).

Gating theo dạng chuỗi OCR hay vị trí trên/dưới ảnh chỉ là heuristic, vẫn có thể giữ53HC00000 sai hoặc bỏ biển đúng; không dùng làm bằng chứng detector đã được sửa.

![Kết quả chia ảnh](D:/app/outputs/20261013-153039-901dc28b/image-001/overlay.png)

Quan sát overlay960: một khung lan can/vỉa hè0,423 và một khung lớn bao xe/người/mặt đường0,394; không phải bbox biển đúng. Tăng input960 không khắc phục ca này. Tổng replay9forward Detection và8crop OCR thật, không đổi mã app.
