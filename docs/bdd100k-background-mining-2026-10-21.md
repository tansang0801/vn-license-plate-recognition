# BDD100K — chuẩn bị ảnh nền khó, 2026-10-21

Đã hoàn tất phần tự động: kiểm bản tải, lấy mẫu train, chạy detector thật, chọn ảnh để duyệt, kiểm trùng và chuẩn bị app. **Chưa hoàn tất duyệt/gán nhãn, chưa có dataset train nền mới, chưa fine-tune và chưa thay model.**

## Đầu vào và cách chọn

- Nguồn: C:/Users/PC/Downloads/bdd100k/bdd100k; ZIP đi kèm 5.829.172.026 byte, MD5 10807adc4280714cbc38d4399f4a9352 khớp bản Zenodo 7332349 đã kiểm link trước đó. Không tải thêm hoặc cài package.
- 70.000 ảnh train, 10.000 val, 20.000 test. Chỉ liệt kê tên val/test; không decode/quét các ảnh này.
- Metadata train cũ: 69.863 bản ghi, 137 ảnh train không có metadata nên không dùng vào lấy mẫu. Có 12 loại nhãn BDD cũ gồm lane/drivable area, không có lớp biển số.
- Lấy mẫu 5.000 train với seed cố định; cân bằng thời điểm/cảnh/có đèn-biển báo, một ảnh mỗi nhóm prefix tên file. Prefix chỉ là gợi ý nhóm, chưa chứng minh độc lập cùng cảnh.
- Dùng chính DetectionWorker của D:/app, RGB/letterbox640/pad114/CHW/255, confidence 0,25, NMS IoU 0,7, FP32 CPU. Model SHA256 0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3.

## Kết quả thực tế

- Suy luận thành công **5.000/5.000**, không lỗi; 1481 ảnh có ít nhất một prediction, tổng 2311 bbox. Đây không phải số FP vì chưa có GT biển số độc lập.
- Thời gian handle_predict trung bình 53.20 ms/ảnh; toàn bộ pha tạo bộ duyệt 539.10 giây. Đây là số đo CPU của lần chạy này, không phải benchmark GPU hoặc cam kết độ trễ app.
- Chọn **500 ảnh**: 400 ảnh có prediction nằm ngoài vùng xe gán nhãn BDD và 100 ảnh cân bằng cảnh. Vị trí tương đối với nhãn BDD chỉ là heuristic, không xác nhận FP.
- Thời điểm: {"dawn/dusk": 150, "daytime": 183, "night": 132, "undefined": 35}. Có 48 ảnh metadata tuyết; BDD là cảnh nước ngoài, người duyệt có thể loại cảnh không phù hợp ứng dụng.
- Tạo 500 snapshot PNG, 25 ảnh tổng quan, CSV, launcher app riêng cổng 8767. **500 pending, 0 quyết định duyệt, 0 label train, 0 export train**.
- Nhìn trực tiếp 4 ảnh chẩn đoán và trang tổng quan đầu: có các box nhầm trên thẻ kính xe, bảng chữ nhật, biển AHEAD; có cả biển xe thật trong cùng ảnh. Không suy ra toàn ảnh là ảnh nền. Chưa xem/gán nhãn đủ mọi biển trên 500 ảnh.

## Kiểm trùng và kiểm tra kỹ thuật

- Không có trùng byte với metadata dữ liệu cũ; không có trùng RGB với **33.874** ảnh train/validation cũ, đối chiếu cache đã khóa hash cùng 209 ảnh bổ sung cũ.
- pHash đối chiếu **37.596** bản ghi cũ, gồm metadata test đã cache, xoay mới 0/90/180/270; ngưỡng train ≤6, val/test ≤12. **52 ảnh có cờ cần kiểm thêm**, không phải 52 ảnh trùng đã xác nhận. Không mở ảnh/nhãn test cũ. Chưa chứng minh độc lập cùng cảnh.
- 34/34 tests đạt với basetemp riêng. Lần đầu pytest dùng temp mặc định có 31 lỗi quyền truy cập fixture và 3 pass; chạy lại với temp trong artifacts đạt hết, không sửa môi trường/cài package.
- 21/21 kiểm tra file/API đạt: 500 snapshot decode/hash, nguồn train, model/config/master/tiến độ cũ giữ hash; API khớp manifest và hiện 52 cờ; server phục vụ HTML/media, chặn export khi chưa duyệt, không tạo file export.
- Server duyệt riêng đã được khởi động lại sau khi thêm metadata cờ, chỉ dừng đúng listener do lần chạy này tạo, không có quyết định đang lưu. Không đổi app nhận diện hoặc bộ duyệt cũ.

## Mở lại và bước tiếp theo

1. Bật máy, mở D:/TLCN/hard-cases/bdd100k-background-20261021-v001/MO-APP-DUYET.cmd.
2. Đọc HUONG-DAN.md; xem CAN-KIEM-TRUNG-52.csv và các cờ trong Nguồn ảnh trên app.
3. Ảnh có biển: vẽ đủ biển thật, bao gồm biển nước ngoài. Cần ảnh nền: ưu tiên crop chắc chắn không có biển và duyệt crop riêng. Ảnh mờ/không chắc giữ Chưa chắc chắn; không tự suy ra không có biển từ việc model không detect hoặc BDD không ghi nhãn.
4. Đối chiếu 52 cờ, kiểm cùng cảnh/crop và chia nhóm rồi mới đóng gói phiên bản bổ sung. Các ảnh dùng sửa model không trở thành test cuối độc lập. Sau đó mới tạo run Colab mới và so với model cũ trên cùng protocol.

Không có bằng chứng model đã cải thiện trong lần này vì chưa train/evaluate với GT mới.

## Tài liệu và trạng thái tắt máy

- Bộ duyệt: D:/TLCN/hard-cases/bdd100k-background-20261021-v001.
- Bằng chứng: D:/ChatGPT/TLCN-KLTN/artifacts/bdd100k-mining-20261021-v001.
- Script: scripts/mine_bdd100k_backgrounds.py, scripts/screen_bdd_background_overlap.py, scripts/verify_bdd_background_queue.py.
- Nhật ký ghi lúc 2026-10-21T00:53:54.982827+07:00. Người dùng yêu cầu tắt máy sau khi xử lý. Chỉ gửi shutdown.exe /s /t 0 sau khi lưu xong và kiểm tác vụ Codex khác; không /f. Xem shutdown-action.jsonl để biết có phát lệnh/exit code hay không. Việc lưu báo cáo không xác nhận Windows đã tắt.
