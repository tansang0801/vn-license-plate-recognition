# Triển khai chia ảnh Detection trong app — 13/10/2026

App **D:/app**, phiên bản **2026.10.13.1**. Người dùng duyệt triển khai đề xuất cải thiện. Đã thêm ba lựa chọn trong **Thông số Detection → Cách tìm biển số** và chạy kiểm trên checkpoint thật; không train lại hoặc đổi dataset. Mặc định cấu hình vẫn là **Nhanh · 640**; phiên Chrome đang hiển thị kết quả chế độ chia ảnh để người dùng xem.

## Cách sử dụng

1. Mở `D:/app/start_app.cmd` hoặc app đang chạy tại http://127.0.0.1:8501/.
2. Chọn Detection hoặc Detection + OCR. Trong Thông số Detection, chọn **Nhanh · 640**, **Toàn ảnh · 960**, hoặc **Biển nhỏ · chia ảnh**.
3. Bấm Kiểm tra / nạp lại model sau khi cập nhật mã. Đưa ảnh vào và bấm Xử lý ảnh.
4. Xem overlay và crop; tải JSON/CSV/PNG để đối chiếu. Mỗi lần chạy lưu config, nguồn, model hash, số lượt forward, tọa độ từng ô, phép inverse, số bbox bị lọc/gộp và thời gian trong thư mục UUID riêng.

OCR ảnh crop không dùng bộ chọn Detection. Chia ảnh có thể tốn nhiều thời gian và tạo thêm khung nhận nhầm; không dùng số bbox làm số biển đúng.

## Mã và hình học

- `workers/detection_views.py`: tạo lưới từ RGB gốc. Ô512, overlap20%; có ô cuối sát biên, quét toàn ảnh trước, không dừng sớm khi đã thấy một biển. Ảnh nhỏ không forward ô trùng với toàn ảnh. Giới hạn256 ô; vượt giới hạn báo lỗi trước inference.
- `workers/detection_worker.py`: whole pass640 và mỗi tile640; lựa chọn960 letterbox trực tiếp ảnh gốc sang960. Mỗi view RGB → letterbox pad114 → CHW float/255 đúng một lần. Inverse bbox theo affine của view, clip, cộng offset về ảnh gốc; crop OCR từ RGB gốc.
- NMS trong view theo slider (kiểm thực0,7), confidence0,25. NMS gộp các view IoU0,5, CPU, áp max_det300 toàn cục. Bbox gần nhau có thể bị gộp sai nếu overlap lớn; NMS không bảo đảm xóa mọi khung trùng khác hình học.
- Tile thêm lọc bbox diện tích >20% diện tích ô hoặc sát đường cắt nội bộ4pixel nguồn. Biên ảnh gốc được giữ; whole-pass không lọc hai điều kiện này. Đây là heuristic chọn sau thử ảnh AI, chưa tối ưu trên validation có GT. Có thể mất vật thể lớn/bbox sát đường cắt; overlap và whole-pass giảm rủi ro nhưng không bảo đảm thu hồi.
- `pipeline/service.py`: truyền đúng profile, chống worker cũ âm thầm chạy640, giữ pipeline crop/OCR, log riêng preprocessing/forward/merge. `app.py`, `app_config.json`, `config.py`: bộ chọn và phiên bản; không cài thêm SAHI/package.

Thiết kế tham khảo slicing/overlap/whole-pass/merge từ [hướng dẫn SAHI](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md) và [bài báo SAHI](https://arxiv.org/abs/2202.06934), đã tra trong lượt đề xuất. Đây là adapter riêng cho app, không phải tái lập kết quả bài báo.

## Model và môi trường thực

Detection YOLO11n augmentation B SHA256 `0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3`,5.466.714byte. OCR SHA256 `e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a`. Hai hash khớp trước cập nhật. Backup sáu file cũ và hashes nằm tại `D:\app\outputs\tiled-inference-update-20261013\before`.

Windows/Python3.11.9, CPU (AMD Radeon không dùng CUDA). UI Streamlit1.55.0 trong venv riêng; Detection Torch2.9.1+cpu/TorchVision0.24.1+cpu/Ultralytics8.3.241/NumPy2.2.6/OpenCV4.10.0.84/Pillow11.0.0. OCR Torch2.2.1+cpu/TorchVision0.17.1+cpu/timm0.9.16, giữ stack hiện có. Không cài/tải package/model/dataset trong lượt này. CUDA chưa kiểm.

## Kết quả kiểm

**46 kiểm thử PASS** (`tests-03.xml`): RGB, shape/range, letterbox640/960, inverse/offset bất đối xứng, coverage, biên, bbox gần/trùng, empty detections, tile limit, worker protocol, checkpoint contract, pipeline, profile logging và chống worker cũ. Kiểm bằng dependency có sẵn; không thêm pytest vào venv production. AST/JSON và healthHTTP200 PASS. AppTest ba lựa chọn, refresh hai model, khóa control khi OCR crop: không exception.

Lần kiểm đầu lưu `tests-01.xml`:35 kiểm với1failure hình học integer quá chặt,5error quyền temp pytest và29pass. Lần hai `tests-02.xml`:35pass/1failure do expectation chưa phản ánh2bbox lọc sát biên. Đã dùng basetemp trong output và sửa kỳ vọng về float/candidate phù hợp contract, lần cuối46pass. Giữ cả hồ sơ lỗi, không che bỏ.

Lượt synthetic đầu (chưa lọc tile) tìm8bbox gồm3biển và5nhận nhầm. Sau lọc, tìm3biển tự động: xe tải0,712; xe máy0,853; ô tô0,821. Pipeline thật lưu tại `D:/app/outputs/20261013-133833-ea618602`, ba crop/OCR success. Transcript AI không phải ground truth OCR.

Chrome thật: run `20261013-140305-9e78035e`, hai bản cùng byte của cùng một ảnh AI (ảnh upload cũ giữ lại và file được thêm lại sau hot reload), mỗi bản13forward/12ô,3bbox và3OCR success. Không phải hai ảnh độc lập. Đã nhìn overlay/bảng/crop và lưu screenshot; kết quả+config+source hash+model status+CSV có trên disk. Không chạy lại train.

![Bằng chứng app](D:/app/outputs/tiled-inference-update-20261013/ui-browser.png)

## So sánh11ảnh chẩn đoán

Mười ảnh thật đã dùng trong lượt đối chiếu cũ và một ảnh AI;33cấu hình,157forward CPU thật. Tất cả ảnh nguồn giữ hash. Baseline640 của10ảnh thật khớp kết quả cũ trong sai số1e-3. Mỗi ô bảng là **bbox / số forward / latency ms**. Một lần quan sát CPU, chưa warmup, không gồm nạp model; không coi là benchmark throughput.

| Ảnh |640|960|Chia ảnh|
|---|---:|---:|---:|
| Toyota | 1 / 1 / 67 | 1 / 1 / 112 | 1 / 1 / 41 |
| two-cars | 2 / 1 / 44 | 2 / 1 / 92 | 2 / 3 / 133 |
| motorbikes-truck | 2 / 1 / 47 | 2 / 1 / 92 | 2 / 3 / 132 |
| VF9-advertising | 1 / 1 / 40 | 1 / 1 / 97 | 1 / 1 / 46 |
| Range-Rover | 1 / 1 / 51 | 1 / 1 / 97 | 1 / 3 / 135 |
| street-1080p | 1 / 1 / 74 | 1 / 1 / 127 | 1 / 16 / 714 |
| used-car | 2 / 1 / 45 | 2 / 1 / 90 | 3 / 5 / 205 |
| home-banner | 1 / 1 / 66 | 3 / 1 / 107 | 1 / 16 / 684 |
| Dieu0096 | 2 / 1 / 42 | 3 / 1 / 90 | 3 / 3 / 130 |
| DSC9543 | 2 / 1 / 200 | 5 / 1 / 235 | 23 / 71 / 3214 |
| synthetic-street | 1 / 1 / 65 | 2 / 1 / 111 | 3 / 13 / 581 |

Đã xem overlay/crop: Dieu0096 chia ảnh thêm biển xe máy bên trái (2→3) nhưng vẫn bỏ xe buýt. Motorbikes-truck vẫn bỏ biển xe tải vàng. Used-car thêm khung mặt đường/cỏ, các khung đèn/bảng quảng cáo còn nhận nhầm. DSC9543 tìm thêm nhiều biển nhỏ nhưng có khung tường, biển hiệu và mặt đường;23bbox không nghĩa23biển đúng. Không có bbox GT đầy đủ được duyệt nên không tính precision/recall/mAP cho nhóm này, không khẳng định chế độ mới tốt hơn tổng thể.

![So sánh ảnh thật](D:/app/outputs/tiled-inference-update-20261013/real-image-comparison/Dieu0096-comparison.png)

## Bàn giao và giới hạn

Đã triển khai cải thiện inference tùy chọn, có baseline640 và960 để so cùng checkpoint. Tất cả lượt app lưu riêng và tự append nhật ký. Bước cần thiết để tăng chất lượng model vẫn là ảnh thực có bbox được duyệt, nhãn nhất quán cho biển nhỏ/xa và nền dễ nhận nhầm, đánh giá riêng nhóm khó rồi train một run mới có kiểm soát. Dataset nguồn/split/nhãn và hai weights được giữ nguyên; không đọc test hoặc đưa ảnh AI này vào train. Chưa có thay đổi model đã train, chưa có kết luận accuracy tổng thể.

Evidence tổng: `D:\app\outputs\tiled-inference-update-20261013\verification.json`; kết quả33cấu hình/overlay/crop trong `real-image-comparison/`; project copy `artifacts/app-tiled-inference-20261013-v001/`.
