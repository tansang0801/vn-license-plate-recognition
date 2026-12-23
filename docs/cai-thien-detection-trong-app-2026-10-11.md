# Cải thiện Detection trong app — 11/10/2026

Người dùng phản ánh model mới còn bỏ sót biển số hoặc khung bị lệch. Đã xem sáu ảnh người dùng chạy trong app và thử bốn cấu hình inference trên đúng checkpoint YOLO11n hiện tại. **Tăng input lên 960 có ích ở một số ảnh; chưa có cấu hình thắng trên mọi ảnh. Ưu tiên kiểm nhãn, bổ sung cảnh khó và ảnh nền trước khi train một run cải tiến.**

## Những lỗi đã nhìn thấy

- `xehay_bien so gia_080726-2.jpg`: ở 640/conf0,25, khung nhầm bao một phần ngôi nhà; biển xe trắng được tìm thấy nhưng biển xe đen bị bỏ sót.
- `range-rover.jpg`: biển phía trước được tìm thấy, đồng thời bánh xe bị nhận là biển số với confidence khoảng0,776. Đây là nhận nhầm vật thể, không chỉ khung quanh biển bị lệch vài pixel. Biển ngoại quốc ở ảnh này không được dùng để đánh giá OCR tiếng Việt.
- `Dieu_0061.png`: hai biển xe máy gần được tìm thấy, biển vàng trên xe tải bên trái bị bỏ sót.
- `Clip32_new_15.jpg`: biển xe lớn được tìm thấy; ở confidence thấp xuất hiện hai khung chồng nhau quanh cùng vùng. Tăng input lên960 cũng phát sinh khung nhầm ở vùng cản/đèn.
- Ảnh quảng cáo VF9 có bảng tên sản phẩm trên đầu xe. Không dùng khả năng đọc bảng quảng cáo để kết luận độ chính xác nhận diện biển số giao thông.

Các nhận xét trên là quan sát hình ảnh, chưa phải bộ nhãn GT được người dùng xác nhận. Sáu ảnh đã được dùng để chẩn đoán, không được coi là test cuối độc lập hoặc đưa vào train rồi dùng lại để báo hiệu quả.

## Thử nghiệm đã chạy

ID `APP-DET-DIAG-20261011-001`. Sáu ảnh từ app outputs16:40–16:42 ngày11/10, không dùng ảnh/nhãn test dataset. Model `D:\app\models\detection\yolo11n_vnlp_archive9_best.pt`, SHA256 `dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235`.

Môi trường CPU Windows/Python3.11.9, Torch2.9.1+cpu, TorchVision0.24.1+cpu, Ultralytics8.3.241; môi trường đầy đủ trong verification.json. Không cài package, tải model/dataset, train hoặc dùng GPU. Không thay cấu hình app đang phục vụ.

| Cấu hình | Số prediction trên sáu ảnh | Trung vị thời gian inference CPU |
|---|---:|---:|
| 640, confidence0,25 — mốc hiện tại | 9 | 79,5ms |
| 640, confidence0,10 | 11 | 79,5ms, dùng lại cùng forward640 |
| 960, confidence0,25 | 11 | 164,5ms |
| Toàn ảnh640 + tiles640, confidence0,25 | 14 | 477,0ms |

Số prediction **không phải số biển đúng**. Thời gian chỉ là một lượt CPU sau warmup cho từng ảnh, không gồm nạp model, OCR, lưu file hoặc toàn thời gian app; không phải benchmark throughput.

Ở640 và960, decode dùng bản RGB gốc đã lưu, letterbox trực tiếp tới kích thước đích/pad114, CHW float32/255 một lần, forward+NMS trong inference_mode, inverse về tọa độ gốc một lần. NMS trong mỗi ảnh/crop giữ IoU0,7. Không phóng lớn canvas640 để tạo đầu vào960.

Tiles là thử nghiệm nhỏ lấy ý tưởng slicing của SAHI: cửa sổ khoảng55,6% chiều cao/rộng ảnh, bước khoảng80% kích thước cửa sổ, có cửa sổ cuối chạm biên; mỗi crop RGB gốc được letterbox640. Sau inverse cộng offset crop, hợp cùng prediction toàn ảnh640 rồi NMS toàn ảnh IoU0,5. Do làm tròn, một số chiều có thêm cửa sổ cuối; danh sách thực tế lưu trong JSON. **Không dùng thư viện SAHI và không gọi đây là tái lập paper.** Tổng42 forward trên ảnh/crop, cộng2 warmup; bốn điều kiện × sáu ảnh tạo24 bảng prediction, nhánh confidence thấp dùng lại forward640.

Kiểm cú pháp AST PASS. Fixtures bất đối xứng/chạm biên, inverse bbox, RGB/shape/dtype/[0,1] tại640 và960 PASS. Prediction640/conf0,25 tái tạo khớp cả sáu output app trong sai số1e-3 pixel/confidence, kể cả khung nhầm. Chưa thấy bằng chứng lỗi dịch tọa độ đồng loạt trong các kiểm này; chưa thể loại trừ mọi lỗi hình học từ chỉ sáu ảnh.

## Kết quả có ý nghĩa

1. **Ảnh hai xe trắng/đen:** 960/conf0,25 tìm được cả hai biển và không còn khung ngôi nhà trong lượt này. Confidence biển xe đen từ dưới0,25 lên khoảng0,84. 640/conf0,10 cũng tìm thấy biển xe đen nhưng giữ khung nhầm nhà. Tiles tìm cả hai biển nhưng tăng khung nhầm nhà.
2. **Range Rover:** 960 giữ biển và loại khung bánh xe. Hạ confidence hoặc tiles vẫn giữ khung bánh xe.
3. **Cảnh xe máy/xe tải:** tiles tìm thêm biển vàng xe tải; 960 vẫn chỉ tìm hai biển xe máy. Không suy rằng mọi biển nhỏ đều đã được tìm thấy.
4. **Ảnh VF9 và cảnh đường phố1080p:** 960 thêm khung nhầm ở kính/cản/đèn. Tiles thêm khung nhầm ở đèn hậu trên ảnh Toyota. Vì vậy chưa nên bật960 hoặc tiles thành mặc định chỉ dựa trên hai ảnh có lợi.

![So sánh hai xe — 640, confidence thấp, 960 và tiles](D:/ChatGPT/TLCN-KLTN/artifacts/app-detection-diagnostic-20261011-v001/20261011-164058-88eb53d1-001.png)

![Tiles tìm thêm biển xe tải](D:/ChatGPT/TLCN-KLTN/artifacts/app-detection-diagnostic-20261011-v001/20261011-164137-f3bf70d5-001.png)

![960 cũng có thể thêm khung nhầm](D:/ChatGPT/TLCN-KLTN/artifacts/app-detection-diagnostic-20261011-v001/20261011-164235-bba4f337-001.png)

## Thứ tự cải thiện đề xuất

**1. Chốt nhóm lỗi và kiểm nhãn trước.** Review26 ứng viên biển không đầy đủ còn `QA_PENDING` trong hồ sơ train. Kiểm mẫu train/validation có bbox quá rộng, thiếu biển trong cảnh nhiều xe, hoặc bbox gắn vào vật thể khác. Hash/decode PASS chỉ xác nhận file hợp lệ, không xác nhận nhãn đúng. Chưa có bằng chứng khẳng định train hiện tại chứa nhãn bánh xe/nhà; cần xem ảnh nhãn trước khi quy nguyên nhân. Giữ dataset cũ, membership/group và mọi quyết định loại; nếu phát hiện nhãn sai, đề xuất amendment và derivative mới có lịch sử thay đổi.

**2. Bổ sung dữ liệu sát app.** Thu thập cảnh nhiều xe, biển nhỏ/xa, góc nghiêng, biển vàng, ánh sáng khó. Thu thập ảnh nền dễ nhầm như bánh xe, đèn và nhà. Gán đủ mọi biển thuộc phạm vi trong ảnh; chỉ dùng nhãn rỗng cho ảnh/crop đã kiểm không có biển. Không lấy ảnh có biển bị bỏ sót làm ảnh âm. Đây là hướng tôi ưu tiên từ lỗi quan sát, phù hợp vòng lặp thu thập edge cases của [hướng dẫn tác giả Ultralytics](https://docs.ultralytics.com/yolov5/tutorials/train-custom-data).

Tạo derivative/version bổ sung riêng. Chia theo nguồn/video/xe trước augmentation, kiểm trùng với dữ liệu hiện có. Sáu ảnh chẩn đoán này giữ làm ví dụ lỗi; cần ảnh mới độc lập để xác nhận cải thiện. Mốc50–100 ảnh mới có nhãn thủ công là khởi điểm thực dụng cho kiểm app, **không phải số lượng đủ được paper bảo đảm**. Dữ liệu bổ sung train và kiểm ngoài miền phải tách theo group; không trộn test cũ vào chọn model.

**3. Đánh giá640 so với960 trước khi chọn chế độ app.** Dùng cùng weights, ảnh GT, confidence và NMS; báo recall, precision, IoU các cặp khớp, số FP/ảnh, số miss, thời gian. Báo riêng biển nhỏ và cảnh nhiều xe. Quét confidence trên validation có nhãn để chọn điểm phù hợp, không lấy confidence làm accuracy. Input/conf/NMS là các tham số inference có trong [tài liệu chính thức](https://docs.ultralytics.com/modes/predict/); thử nghiệm này vẫn giữ pipeline tensor của dự án.

**4. Train run mới có augmentation phù hợp.** Loader hiện tại dùng profile detector_s8: thay đổi brightness V±20%; không có scale/translate/rotation/perspective/mosaic. Đề xuất thử thêm biến thiên kích thước, nghiêng nhẹ, ánh sáng và blur/compression nhẹ; phải biến đổi bbox đúng, xem batch trước train, không áp dụng vào validation. Với chữ/biển số, mặc định không dùng flip tạo chữ ngược. Các kỹ thuật augmentation có trong [hướng dẫn Ultralytics](https://docs.ultralytics.com/guides/yolo-data-augmentation/), còn mức phù hợp phải đo trên dữ liệu của đề tài.

Thay đổi input/augmentation/dataset là thí nghiệm mới với run_id/fingerprint mới; không resume âm thầm run cũ. Không chỉ sửa imgsz trong notebook đang khóa shape640: adapter/dataset/trainer/validator và fixtures đều phải được cập nhật đồng bộ. Chạy trên Colab theo quy trình smoke → pilot → train, lưu checkpoint/log như hiện tại.

**5. Tiles hoặc YOLO11s là nhánh so sánh sau.** [SAHI, ICIP2022](https://arxiv.org/abs/2202.06934) nghiên cứu slicing cho vật thể nhỏ; kết quả paper trên VisDrone/xView không bảo đảm mức tăng cho biển số Việt Nam. Tiles trong lượt này tăng nhận nhầm và chậm khoảng6lần trung vị, nên chỉ đáng thử có kiểm soát cho cảnh biển nhỏ. Nếu còn thiếu năng lực sau QA/dữ liệu, so YOLO11n với YOLO11s trên cùng dataset/input/optimizer/budget và tập kiểm; [YOLO11 chính thức](https://docs.ultralytics.com/models/yolo11/) có các biến thể n/s. File cũ150MB chứa trạng thái train và khác thí nghiệm, không dùng dung lượng file để kết luận model tốt hơn.

Chưa nên train thêm epoch vào run đã early stop rồi kỳ vọng tự khắc phục. Cũng chưa nên dùng lọc tỉ lệ bbox hoặc score OCR để loại mọi khung xấu: có thể loại mất biển hai hàng/biển nghiêng và che lỗi Detection. Padding crop cho OCR không sửa độ chính xác bbox Detection.

## Bằng chứng và phần chưa kiểm

[Prediction/timing từng ảnh](D:/ChatGPT/TLCN-KLTN/artifacts/app-detection-diagnostic-20261011-v001/results.json), [môi trường/hash/kiểm chứng](D:/ChatGPT/TLCN-KLTN/artifacts/app-detection-diagnostic-20261011-v001/verification.json), [script chạy lại bằng venv có sẵn](D:/ChatGPT/TLCN-KLTN/scripts/diagnose_app_detection.py). Toàn bộ sáu montage có trong cùng thư mục artifacts. Giữ nguyên source photos, checkpoint, app config và dataset.

Chưa có GT độc lập nên chưa tính mAP, recall, precision hoặc IoU định lượng cho sáu ảnh; chưa chứng minh960 tốt hơn toàn bộ app, chưa train run cải tiến, chưa kiểm A100 cho cấu hình mới. Validation trước đó mAP50≈0,995/mAP50–95≈0,848 là kết quả trên validation dataset, không thay thế kiểm ảnh thực tế của app. Những ảnh quảng cáo/ngoại quốc cũng cần xác định phạm vi trước khi báo kết quả đề tài.
