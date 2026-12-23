# Kiểm nhận nhầm trên ảnh thực — 25/10/2026

Đã xác minh checkpoint trong app và hai log chạy ngày25/10 đều SHA256 `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f`, đúng best mới. File best(5).pt tải về cũng cùng SHA. Không phải app đang dùng nhầm model cũ.

Ảnh nguồn820×615: `2aoboqupvc4aguciqeegdai9fkdh60ea4ltohjs81.jpg`, input640/conf0.25/IoU0.7. Xem ảnh gốc và overlay thật: khung trên chữLUXURY của xe khách là nhận nhầm; tiled thêm khung trên biển quảng cáo. OCR đọcra chữ/số không xác nhận vùngđó làbiểnsố thật. Chưa gán đầyđủ GT cho ảnh nên không công bố recall/precision/TP/FP tổng cho ảnh.

Replay bằng chính DetectionWorker, CPU, model không đổi:

| Model | Profile | Số khung≥0.25 | Số khung≥0.4 |
|---|---|---:|---:|
|initial|standard640|0|0|
|initial|standard960|1|1|
|initial|tiled640|4|1|
|finetuned_best|standard640|5|0|
|finetuned_best|standard960|1|1|
|finetuned_best|tiled640|10|2|

Đây là số ứng viên, không phải số biển đúng. Tại standard640, hai khung biển nhìn thấy rõ trên pickup/xe khách chỉ có confidence0.380266/0.360382; nângconf0.4 làm mất cả chúng và toàn bộ5khung. Tại tiled640, hai khungởhai biển này tănglên0.643721/0.749083; conf0.4 còn2khung. Trên đúng ảnh này standard960 chỉ còn1khung trên biển xe khách, có thể bỏsót biển khác. Không tự đổi default để tối ưu một ảnh.

Đối chiếu single_class_nms của app với non_max_suppression canonical Ultralytics8.3.241: cả2model×2input640/960 khớp shape và mọi phần tửtol1e-5. Replaystandard640/tiled640 model mới khớp cảbbox vàconfidence log người dùng. Không thấy lỗi NMS hoặc nạp nhầm trọng số từ kiểm này; chưa phải audit mọi khả năng lỗi pipeline.

Kết quả78→3FP trên109crop nền BDD vẫn là kết quả thực của developmentholdout đó, không chứng minh fullframe giao thông ViệtNam. Trênảnhthực mới này mô hình vẫnnhậnnhầm. Precision/recallUltralytics trong báo cáo validation dùng max-F1 index (ultralytics/utils/metrics.py dòng832), không mặcđịnhlàrecalltạiconf0.25củaapp; không diễn giải99.97% thành tỷlệ bắtđủ ngoài thực tế.

Tiếp theo nên dùng các ca fullframe thực nhưảnhnày để đánh giá tại confidence cốđịnh, gánđủbiểnthật và xácnhậncácvùng chữxe/biểnquảngcáo lànền; giữmộtnhómcảnhriêngđểđo. Nếufine-tune tiếp cần ghép thêm fullframe dương+hardnegative loại này, so lại cảFP vàbiểnnhỏbịbỏsót. Chưa chạy train mới, chưa sửa nhãn, chưa đổiapp/checkpoint/ngưỡng/thiếtlậpmặcđịnh.

Bằng chứng diagnostic.json, ảnh gốc/overlay/logmodel trong thưmục artifacts/background-realcase-diagnostic-20261025-v001.
