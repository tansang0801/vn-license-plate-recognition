# Đề xuất cải thiện detection — 13/10/2026

Ưu tiên hai mục tiêu đã có bằng chứng: giảm bỏ sót biển nhỏ/xa và giảm nhận nhầm đèn, mặt đường, bảng quảng cáo. Giữ model augmentation B hiện tại làm mốc. Đề xuất này chưa đổi app, dataset hoặc chạy train.

## Căn cứ từ các lượt thử

- So sánh hai checkpoint trên10ảnh app: B sửa được biển xe đen/khung nhà và bánh xe Range Rover; vẫn bỏ biển nhỏ trong cảnh nhiều xe, có FP đèn/mặt đường và bảng quảng cáo. [Báo cáo](danh-gia-model-detection-augmentation-b-2026-10-12.md).
- Một ảnh AI: whole640 tìm1biển, whole960 tìm2biển; ba crop vùng xe chọn thủ công/input640 đều tìm biển. Không phải pipeline tự động3/3; crop thay cả kích thước lẫn ngữ cảnh. [Bằng chứng](../artifacts/synthetic-detection-scale-20261013-v001/report.md).
- Validation dataset mAP50–95≈0,854 không thay thế đánh giá cảnh thực; nhãn còn QA_PENDING. B đã early stop46/best36. Chưa có bằng chứng tăng epoch đơn thuần giải quyết nhóm lỗi này.

## 1. Chốt một nhóm đánh giá ảnh thực có nhãn

Khởi đầu khoảng100–200ảnh thật là đề xuất thực dụng để review, không phải số mẫu đủ chứng minh chất lượng tổng thể. Bao gồm biển gần/nhỏ/xa, một/hai hàng, cảnh nhiều xe, chạng vạng/đèn chói và ảnh không có biển thật. Người dùng duyệt đủ biển nhìn thấy, bbox sát vùng biển, định nghĩa thống nhất bảng quảng cáo không phải biển đăng ký. Kiểm nhãn đang chờ QA trước khi dùng điểm validation chọn run.

Dùng nhóm này cho chẩn đoán/validation lựa chọn cấu hình; nhóm10ảnh đã dùng để cải thiện và ảnh AI không phải test cuối độc lập. Giữ test cuối riêng, split/group theo video/nguồn/cảnh/xe và chống ảnh gần trùng trước khi train. Không thay membership hoặc nhãn dataset sealed hiện hành; bổ sung/sửa nhãn cần derivative phiên bản mới và lịch sử.

Các số cần nhìn: số biển bị bỏ sót theo nhóm nhỏ/xa, số bbox nhận nhầm, độ khít bbox khi cóGT (IoU/mAP50–95), thời gian mỗiảnh. Không dùng số bbox tăng hoặc confidence làm accuracy.

## 2. Thử tự động chia ảnh trước khi train lại

So sánh cùng checkpoint trên đúng nhóm ảnh/nhãn: whole640 hiện tại, whole960, whole640 + tiles tự động. Ưu tiên tiles vì crop vùng xe đã phục hồi biển xa trong ca AI; đây là suy luận cần kiểm trên ảnh thực, không cam kết tiles sẽ thắng.

Khởi điểm thử nghiệm: tile512–640pixel từ ảnhRGBgốc, overlap20%, mỗi tile letterbox640; giữ whole-image pass để bắt biển lớn. Quy đổi bbox về tọa độ gốc, gộp prediction trùng bằng NMS/NMM có quy tắc và log rõ. NMS toànảnhIoU0,5 là một cấu hình khởi điểm, khác NMS trong mỗi tile0,7 và phải kiểm trên validation. Không crop theo vị trí biết trước biển/GT. Không chỉ bật fallback khi whole pass trả0bbox: ca AI whole640 có1bbox nhưng vẫn miss2biển.

Đo cả FP và chi phí: tiles cần nhiều forward, nhất là máyCPU; chẩn đoán11/10 trên model cũ cho thấy tìm thêm biển nhưng cũng thêm FP. Chỉ chuyển cấu hình mặc định khi recall biển nhỏ cải thiện và FP/thời gian chấp nhận được. Có thể cung cấp chế độ nhanh640/chế độ kiểm kỹtiles để người dùng lựa chọn sau khi đánh giá.

[Tài liệu tác giả SAHI](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md) mô tả slice–detect–merge, overlap và whole-image pass. [Paper SAHI](https://arxiv.org/abs/2202.06934) là cơ sở phương pháp; kết quả của paper trên dataset/model khác không phải mức cải thiện dự báo cho biển số Việt Nam.

## 3. Bổ sung dữ liệu sát lỗi thực tế

Thu thập cảnh thật có biển nhỏ/xa, thiếu sáng, nhiều xe và góc nghiêng; gán nhãn đầy đủ mọi biển trong ảnh. Bổ sung ảnh nền khó chứa bánh xe, đèn, mặt đường, nhà và bảng quảng cáo mà không có biển đăng ký, sau khi review chắc chắn không bỏ nhãn biển thật. Nếu một ảnh vừa có vật gây nhầm vừa có biển thật, vẫn gán đủ biển thật; không đánh toàn ảnh là negative.

Đây là lựa chọn dựa trên lỗi đã quan sát. [Hướng dẫn Ultralytics](https://docs.ultralytics.com/yolov5/tutorials/train-custom-data) khuyến nghị thu thập edge cases và kiểm lại nhãn. Nội dung dữ liệu có thể vận dụng; code/stackYOLOv5 không thay cho trainerYOLO11 đã pin.

Giữ augmentation B đã kiểm, bổ sung thử darkness/contrast/blur vừa phải nếu ảnh thật cho thấy thiếu các nhóm này. Preview và kiểm bbox sau mọi phép hình học; không làm biển mất khả năng nhìn thấy rồi giữ nhãn không đổi. Các augmentation chỉ áp dụng train. ẢnhAI giữ riêng cho chẩn đoán; nếu thử đưa vào train, dùng nhóm so sánh riêng có kiểm nhãn, không coi transcript/geometryAI làGT tự động.

## 4. Train run mới có kiểm soát

Sau khi chốt nhãn/data và inference, thửYOLO11n train960. Đổi input và đổi dataset là hai thay đổi khác nhau: nên tách run để biết cải thiện đến từ đâu. So input640/960 trên cùng dataset, initialization/seed/preprocessing/optimizer/LR và quy tắc chọncheckpoint; báo số optimizer updates và compute thực. Với bổ sung dữ liệu, ghi sampling/mẫu đã thấy và dùng cùng optimizer-step budget khi muốn so ảnh hưởng dữ liệu.

Chạy smoke/pilotA100 trước để chọn batch theoVRAM thực và đo thời gian; không suy train960 sẽ vừa ngân sách từ run640. Tăng kích thước input tăng chi phí; [Ultralytics train docs](https://docs.ultralytics.com/modes/train/) giải thích vai tròimgsz và augmentation. Tài liệu hiện tại minh họa phiên bản mới, không sao chép floating defaults/pip install -U vào stack8.3.241 hiện hành.

Chưa ưu tiên đổi model lớn hoặc kéo dài run cũ. Có thể đánh giá YOLO11s sau nếu input/data/inference đã cải thiện mà recall/FP chưa đạt, như một thí nghiệm kiến trúc riêng; kích thướcMB không phải thước đo chất lượng. Không triển khai model mới trong đề xuất này.

## Thứ tự thực hiện

Nhóm ảnh thực + nhãn review → so whole640/960/tiles tự động → bổ sung/sửa dữ liệu theo lỗi → train run mới có kiểm soát. Bước có thể làm sớm nhất là kiểm tiles tự động trên ảnh đã có, đồng thời chuẩn bị nhóm nhãn thật; chưa đủ để bật tiles mặc định hoặc kết luận chất lượng tổng thể.

Nguồn đã đối chiếu ngày13/10/2026: SAHI docs/paper, Ultralytics train/custom-data/augmentation. Đề xuất cấu hình khởi điểm và quy mô review do người viết lựa chọn, không phải yêu cầu của paper hoặc protocolS8; đây không phải thay đổi campaignS8.
