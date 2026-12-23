# Duyệt ảnh toàn cảnh để sửa nhận nhầm

Mở **http://127.0.0.1:8767**. Nếu công cụ chưa chạy, bấm đúp **start_review.cmd** trong thư mục này. App nhận diện D:/app vẫn dùng model hiện tại; công cụ duyệt chạy riêng.

## Đã chuẩn bị

Có 59 ứng viên trong manifest. Đã để riêng 7 ảnh render, ảnh ghép hoặc crop cận cảnh không phù hợp. Còn **52 ảnh chờ hoàn thiện nhãn: 44 ảnh train bổ sung và 8 ảnh đánh giá development riêng**. Ảnh đầu tiên là ca cao tốc bị nhận nhầm chữ LUXURY mà bạn vừa thử.

Đã chạy model khởi tạo và model fine-tune nền trên cả 59 ảnh, cùng input 640, confidence floor 0,01 và NMS IoU 0,7. Khung tham khảo hiển thị tại confidence 0,25. Dự đoán không tự trở thành nhãn đúng.

Các ảnh cùng trang nguồn hoặc có pHash gần được gom nhóm trước khi chia tập. Cảnh đã dùng debug hoặc có cờ liên quan train cũ chỉ được đưa vào train. Ảnh trùng hoặc có cờ liên quan validation/test cũ được để ngoài hàng chờ. Không đọc ảnh/nhãn test cũ. Đây là sàng lọc, chưa chứng minh độc lập cảnh tuyệt đối.

## Cách duyệt

1. Chọn **Chưa duyệt** trong bộ lọc. Bật **Xem khung model**, chọn `finetuned_best/standard640` để xem model mới hoặc `initial/standard640` để xem model cũ.
2. Có thể bấm **Chép khung tham khảo vào bản nháp**. Nút này đổi trạng thái về bản nháp và bỏ xác nhận đủ nhãn. Xóa khung trên chữ, logo hoặc biển quảng cáo; vẽ thêm tất cả biển thật bị bỏ sót. Phóng to 150–300% khi cần.
3. Bbox chỉ ôm vùng biển số vật lý. Biển không đọc được chữ vẫn cần bbox nếu xác định được biên. Nếu quá mờ, không xác định được hết biển hoặc không chắc nguồn ảnh thực, chọn **Chưa chắc chắn** thay vì lưu nhãn thiếu.
4. Điền tên người duyệt. Giữ nhóm cảnh và tập đã khóa. Các lựa chọn mặc định kế thừa sở thích trước đây; chỉ xác nhận sau khi đã kiểm thực tế. Chọn kết luận phù hợp rồi bấm **Lưu nhãn và kết luận**.
5. Có thể dùng **Vẽ crop nền** để lấy vùng chữ xe hoặc logo sau khi lưu ảnh cha. Crop mới chờ duyệt riêng và giữ cùng nhóm/tập. Chỉ chọn **Đã duyệt · không có biển** khi chắc chắn toàn vùng không chứa biển thật.

## Đánh giá và xuất

Nút **Đo TP / FP / FN** so hai model trên các ảnh toàn cảnh đã duyệt trong nhóm 8 ảnh giữ riêng. Các ngưỡng confidence là 0,25 / 0,30 / 0,35 / 0,40 / 0,50; IoU ghép với nhãn là 0,5 và NMS IoU là 0,7. Báo cáo ghi rõ nếu chưa duyệt đủ ảnh, không dùng ngưỡng best-F1 thay cho ngưỡng app. Kết quả lưu vào `evaluation/fixed-threshold-metrics.json`.

Hiện chưa có nhãn hoàn chỉnh đã duyệt cho bộ này nên chưa thể báo TP/FP/FN thực. Công cụ sẽ chặn tính các chỉ số khi chưa có nhãn; các kiểm thử có nhãn giả lập được ghi riêng.

Nút **Xuất train đã duyệt** chỉ gói những nhóm train đã duyệt đầy đủ. Ảnh/crop chưa duyệt và 8 ảnh giữ riêng không được đưa vào ZIP train. Gói xuất nằm trong `exports/`, có ảnh PNG nguyên kích thước, nhãn YOLO, manifest và checksum. Công cụ chưa tự ghép dataset hoặc train.

Sau khi hoàn thiện nhãn, cần ghép phần train bổ sung với train cũ, giữ validation cũ và nhóm toàn cảnh riêng. Snapshot và notebook fine-tune mới phải khớp dữ liệu đã duyệt; không dùng notebook gói 544 cũ bằng cách chỉ đổi tên ZIP.

## Lệnh dự phòng

Chạy từ D:/ChatGPT/TLCN-KLTN:

```powershell
D:\app\.venv-ui\Scripts\python.exe -X utf8 -m scripts.fullframe_campaign serve
D:\app\.venv-ui\Scripts\python.exe -X utf8 -m scripts.fullframe_campaign evaluate
D:\app\.venv-ui\Scripts\python.exe -X utf8 -m scripts.fullframe_campaign export
```

Đã đạt 46 kiểm thử và 10 kiểm tra bàn giao, kiểm cú pháp Python/JavaScript và mở giao diện thực. Các ảnh nguồn, dataset cũ, model và cấu hình app được giữ nguyên. Chưa train thêm và chưa có bằng chứng model cải thiện từ bộ ảnh mới.

Hồ sơ: D:/ChatGPT/TLCN-KLTN/artifacts/fullframe-improvement-20261025-v001.
