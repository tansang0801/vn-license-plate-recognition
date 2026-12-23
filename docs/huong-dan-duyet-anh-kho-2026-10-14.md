# Duyệt dữ liệu bổ sung cho Detection — 14/10/2026

Đã chuẩn bị công cụ local và23ảnh khác nhau đã dùng thử trong app. Các bản cùng pixel được gom một ID, nguồn/lượt chạy giữ trong provenance. Ảnh AI chẩn đoán đã biết và ảnh tên synthetic/ChatGPT được bỏ qua (12 quan sát/lượt, không phải12ảnh độc lập). **23ảnh đều chờ bạn xác nhận**, chưa có nhãn được phê duyệt hoặc bộ train mới.

## Mở và lưu

- App đang chạy tại **http://127.0.0.1:8766/**. Đây là app gán nhãn, khác app dự đoán cổng8501.
- Lần sau double-click [start_review.cmd](D:/TLCN/hard-cases/20261014-v001/start_review.cmd) hoặc [launcher trong dự án](D:/ChatGPT/TLCN-KLTN/start_hard_case_review.cmd).
- Dữ liệu nằm tại `D:/TLCN/hard-cases/20261014-v001`. Không cần cài package. Server dùng môi trường UI sẵn có của `D:/app`; không nạp Torch/model.
- `manifest.json` và `manifest.sha256`: ảnh, kích thước, hash, nguồn, quan hệ ảnh gốc/crop, khung model tham khảo.
- `review-progress.json`: nhãn/conclusion/revision đã lưu. `history.jsonl`: lịch sử thay đổi, không ghi đè lịch sử.
- Các ảnh snapshot ở `originals/`, crop ở `negative-crops/`. Không sửa file bên ngoài app: hash khác sẽ chặn đọc/lưu/xuất. Bản nguồn trong app và dataset cũ giữ nguyên.

## Làm từng ảnh

1. Nhấn tên ảnh bên trái. Điền tên/mã người duyệt. Nút **Thêm ảnh** nhận JPG/PNG/WebP đến20MB; ảnh thêm mới luôn chờ duyệt. Muốn đủ khoảng30ảnh cho vòng đầu, có thể thêm7ảnh thật từ các cảnh khác nhau.
2. Tắt **Xem khung model** nếu khung cam gây nhiễu. Khi bật, chọn khung640/960/chia ảnh; đó là prediction cũ để tham khảo, không phải nhãn. Công cụ không copy prediction vào nhãn hay tự xác nhận ảnh đúng.
3. Chọn **Vẽ biển**, kéo hình chữ nhật quanh mỗi biển thật theo quy tắc bbox đang dùng trong dataset. Gán đủ các biển nhìn thấy đủ để xác định theo policy; không bao cả xe. Không cần nhập transcript cho Detection. Ảnh nghi là biển nhưng không xác định chắc: **Chưa chắc chắn**, chưa dùng train.
4. **Chọn / sửa khung**: kéo bên trong để di chuyển, kéo góc để đổi kích thước. Chọn khung rồi **Xóa khung chọn** để xóa bbox sai. Có zoom150/200/300%; tọa độ luôn tính về ảnh gốc. Ảnh lớn có thanh cuộn trong vùng ảnh; cuộn để nhìn đủ phần dưới/phải.
5. Đặt **Mã cảnh / nguồn** bằng chữ/số/gạch, ví dụ`scene_001`. Nhiều frame cùng video/cảnh hoặc ảnh gần trùng dùng cùng mã. ID tự điền chỉ là mã ảnh, không chứng minh hai ảnh khác cảnh; cần bạn kiểm. Chọn **Train bổ sung**, **Validation bổ sung** hoặc **Để riêng**. Ảnh gốc và crop của nó giữ cùng mã và cùng tập.
6. Sau khi xem xong, tích xác nhận ảnh thực, đủ nhãn/không có biển, và nhóm cảnh. Chọn **Đã duyệt · có biển thật** rồi **Lưu nhãn và kết luận**. Muốn nghỉ giữa chừng, chọn **Bản nháp · đang vẽ** và lưu; chưa cần hoàn thành xác nhận. Mở lại trang vẫn giữ bản nháp và ảnh đã chọn trên trình duyệt.

## Ảnh nền và crop tòa nhà

Với ảnh đường phố đang mở: vẽ các biển thật, không gán bbox tòa nhà. Chưa chắc biển quá nhỏ thì lưu chưa chắc, không tự xem đó là nền.

Muốn thêm mẫu nền khó: lưu bản nháp ảnh gốc trước, chọn **Vẽ crop nền**, kéo quanh vùng tòa nhà/cửa sổ bị nhận nhầm. App tạo một crop riêng và mở crop đó. Tên thư mục`negative-crops` chỉ ghi mục đích tạo crop, **không tự xác nhận crop là negative**. Kiểm toàn crop; nếu chắc chắn không có biển thì để không bbox, xác nhận và chọn **Đã duyệt · không có biển**. Nếu crop có biển thật thì gán bbox và duyệt như ảnh có biển; nếu không chắc thì giữ chưa chắc. Crop mới chưa được duyệt dù ảnh cha đã được duyệt.

Không đánh toàn cảnh đường phố là negative nếu trong ảnh có biển. Không tạo lớp tòa nhà/đèn; model vẫn chỉ có`0: plate`. Với ảnh đã chỉnh/xoay/crop, không tái dùng bbox cũ nếu chưa quy đổi và kiểm lại.

## Xuất

Nút **Xuất nhãn YOLO đã duyệt** chặn khi còn ảnh pending/draft/uncertain. Bạn phải duyệt tiếp hoặc chọn **Không sử dụng** cho ảnh không đưa vào gói này; nguồn vẫn được giữ. App cũng chặn ảnh cùng nhóm sang hai tập, ảnh gốc/crop khác nhóm/tập, bbox ngoài ảnh, negative có bbox, positive không bbox và ảnh đổi hash.

Gói xuất mới tại `exports/supplement-<timestamp>-<uuid>/` và ZIP+SHA256 cạnh nó, không ghi đè gói cũ. Có `images/train`, `images/val`, `images/holdout` theo lựa chọn; `labels/` tương ứng. NhãnYOLO gồm `0 cx cy w h` chuẩn hóa0–1; negative được giữ với file nhãn rỗng. Gói chứa manifest, reviewer/provenance/group, receipt và checksums. `data.yaml` không trỏ holdout.

**Gói bổ sung chưa tự sẵn sàng train**: receipt ghi`training_ready=false`. Trước fine-tune cần đối chiếu hash/pixel/ảnh gần trùng với dataset cũ, kiểm membership train/validation/test, bảo đảm các nguồn/cảnh liên quan không rò rỉ, rồi tạo derivative mới trộn phần train bổ sung với train cũ. Các ảnh ở đây đã được dùng debug nên không coi là test cuối độc lập. Chưa tự ghép dữ liệu, sửa nhãn/split sealed, tạo thêm model hoặc chạy train trong lượt triển khai này.

## Kiểm đã thực hiện

-26 kiểm backend/HTTP PASS: geometry, số hữu hạn, nhãn nền/positive, xác nhận, tiến độ/revision, hash tamper, duplicate pixels, nhóm/crop, YOLO normalize, giữ negative, exportUUID, gate chưa duyệt và Host/Origin local.
- Kiểm Chrome trên corpus fixture riêng cổng8767: vẽ;150%giữ tọa độ nguồn; xóa; move+resize; save→reload; crop mới pending; upload trùng không tạo ảnh mới; export nháp bị chặn. Fixture không vào corpus23ảnh và không xác nhận nhãn ảnh thật.
- AST Python/JavaScript syntax và launcher/healthPASS. Launcher Windows PowerShell ban đầu lỗi đọcUTF8 khôngBOM; đã sửaUTF8BOM, chạy lạiPASS. Không cài/tải package/model/dataset, không chạy inference mới hoặc train.
- Nguồn app/checkpoint giữ hash; nhật ký tại `docs/nhat-ky-thuc-nghiem-colab.md`, `D:/app/docs/nhat-ky-chay-app.md`, artifact`artifacts/hard-case-review-20261014-v001/`.

![App đã triển khai](D:/ChatGPT/TLCN-KLTN/artifacts/hard-case-review-20261014-v001/review-app.png)

## Mặc định theo yêu cầu ngày14/10/2026

Ảnh chưa lưu mở với Train bổ sung, cả ba ô xác nhận đã tích và kết luận Đã duyệt · có biển thật. Vẽ/sửa/xóa khung không tự bỏ tích hoặc chuyển về nháp. Bạn có thể đổi các mục khi cần; kết luận/nhãn chỉ ghi khi bấm Lưu. Ảnh đã lưu giữ các lựa chọn trước đó; crop giữ tập gợi ý từ ảnh cha nếu có. Negative vẫn phải đổi kết luận sang không có biển, positive vẫn cần bbox; không tự phê duyệt toàn bộ ảnh. Đã kiểm JavaScript và năm giá trị trên Chrome, không đổi tiến độ đã lưu.
