# Duyệt BDD100K bằng AI — 2026-10-21

Đã xem 400 crop kèm vùng xung quanh, xem tổng quan 100 ảnh đối chứng, mở thêm 5 ảnh toàn cảnh ở độ phân giải gốc. Đây là duyệt **AI**, chưa phải xác nhận người dùng và không phải gán đầy đủ bbox cho 500 ảnh toàn cảnh.

- 299 crop nền rõ ràng theo đánh giá AI.
- 72 crop có biển hoặc rủi ro chứa biển: không tạo label âm.
- 29 crop chưa chắc chắn: không tạo label âm.
- Trong 5 ảnh toàn cảnh xem kỹ, 3 ảnh không thấy biển; 2 ảnh có xe xa hoặc ở mép nên không dùng làm âm.
- Lưu 302 ứng viên âm (299 crop +3 toàn cảnh) với label rỗng trong **ai-negative-candidates**; manifest ghi rõ AI_negative_proposal_NOT_user_approved, human_confirmed=false, training_ready=false. Không có data.yaml và chưa ghép/train.
- 30 ứng viên âm có ảnh cha bị gắn cờ pHash, giữ nguyên để đối chiếu. Cờ là sàng lọc chứ chưa xác nhận trùng.
- 400/400 crop kiểm lại đúng pixel ảnh nguồn theo tọa độ, 0 trùng pixel nội bộ nhóm 302. Chưa hoàn tất đối chiếu **crop mới** với pixel/gần trùng/cùng cảnh của dữ liệu cũ; kết quả không trùng của 500 toàn cảnh không được tự suy rộng sang crop.

Mở **KET-QUA-DUYET-AI.html**, mặc định hiện 29 trường hợp chưa chắc. Có bộ lọc nền rõ/rủi ro/cờ ảnh cha và liên kết crop, vùng xung quanh, toàn cảnh gốc. Nhận xét tiếng Anh ngắn được giữ theo từng crop để truy vết đối tượng đã xem. Người dùng có thể kiểm lại hoặc bỏ các trường hợp AI đánh giá sai. Các vùng có biển nước ngoài vẫn phải coi là plate; không lấy prediction làm nhãn dương tự động.

Sau đó kiểm nhóm cảnh/đối chiếu crop với dữ liệu cũ, chọn phần phù hợp môi trường Việt Nam (BDD có cảnh tuyết/cảnh nước ngoài), chốt dữ liệu rồi mới đóng gói run Colab mới. Bộ ảnh và quyết định duyệt cũ không bị ghi đè. Không có bằng chứng cải thiện model từ lần này vì chưa train/evaluate.

Kết quả: D:/TLCN/hard-cases/bdd100k-background-20261021-v001/ai-review-20261021-v001. Bằng chứng: D:/ChatGPT/TLCN-KLTN/artifacts/bdd100k-ai-review-20261021-v001.
Thay đổi quan sát ở các file gốc đã bảo vệ: []. Mọi file tạo trong thư mục AI riêng. Lần này không gửi thêm lệnh tắt máy.


Bộ duyệt gốc ở cổng 8767 vẫn giữ 500 pending vì không ghi đè quyết định của người dùng bằng đánh giá AI. Để xem kết quả lần này, mở KET-QUA-DUYET-AI.html trong thư mục AI riêng; mặc định hiện 29 crop chưa chắc chắn. Gallery đã kiểm cú pháp JavaScript bằng Node; chưa chạy kiểm thử trình duyệt đồ họa.
