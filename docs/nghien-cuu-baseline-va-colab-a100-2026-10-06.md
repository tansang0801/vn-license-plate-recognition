# Nghiên cứu baseline và môi trường Colab A100 cho nhận diện biển số Việt Nam

Ngày nghiên cứu: **06/10/2026**. Phạm vi: đối chiếu hồ sơ dự án, nghiên cứu nguồn trên mạng và thiết kế thực nghiệm. Chưa cài package, tải dataset/checkpoint, sửa dữ liệu hoặc chạy train. Những cấu hình mới bên dưới là **đề xuất**, không thay thế protocol đang có hiệu lực.

## 1. Lựa chọn đề xuất

**Detection: giữ YOLO11s pretrained COCO, một lớp biển số, letterbox 640. OCR: fine-tune PARSeq-Ti trên crop nguyên biển, alphabet tùy chỉnh có Đ, hình học 64 × 192 theo hồ sơ hiện hành. Dùng hai notebook và runtime Colab riêng.**

YOLO11s giữ tính liên tục với thí nghiệm preprocessing đã chốt. PARSeq-Ti là lựa chọn OCR để kiểm chứng khả năng học whole-string từ biển một/hai hàng mà chưa cần nhãn ký tự hoặc từng hàng. Lựa chọn OCR dựa trên cấu trúc attention dùng đặc trưng ảnh hai chiều và checkpoint công khai; chưa có bằng chứng nó tốt nhất trên archive8. Việc đổi alphabet và kích thước checkpoint cần tích hợp, kiểm thử trước train dài. [Bài PARSeq, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880177.pdf), [cấu hình bản tiny](https://github.com/baudm/parseq/blob/main/configs/experiment/parseq-tiny.yaml).

Nếu có ngân sách mở rộng, mỗi phần chỉ thêm **một** đối chứng: YOLO11n cho trade-off kích thước model; TRBA cho hướng OCR attention truyền thống. Không bắt buộc thực hiện cả hai. CRNN và YOLOv8s được khảo sát để giải thích lựa chọn, không đưa vào toàn bộ ma trận train.

Câu hỏi baseline:

- Detector: với dữ liệu, split và hình học đã chuẩn bị, YOLO11s định vị biển chính xác đến đâu, đặc biệt ở nhóm biển tương đối nhỏ?
- OCR: recognizer pretrained sau fine-tune có đọc đúng toàn chuỗi trên crop thật, giữ Đ và đúng thứ tự hàng không?
- Pipeline: khi đưa lỗi phát hiện/crop vào, tỷ lệ đúng nguyên biển từ ảnh đầy đủ giảm bao nhiêu so với OCR trên crop ground truth? Câu hỏi này cần tập dữ liệu ghép đã xác minh riêng.

Không chuyển số mAP, accuracy hoặc FPS tác giả báo cáo thành kết quả của đề tài.

## 2. Hiện trạng có hiệu lực trong dự án

### 2.1. Hồ sơ đã đối chiếu

| Hồ sơ | Vai trò khi lựa chọn cấu hình |
|---|---|
| [Kế hoạch 15 ngày](vnlp-next-15-days-20261004.md), [báo cáo xử lý VNLP](vnlp_data_processing_report.md), [hợp đồng archive8](archive8-ocr-contract.md) | Bối cảnh và mục tiêu; số lượng cũ không ưu tiên hơn bản cập nhật |
| [Audit xử lý 04/10](../artifacts/dataset-process-audit-20261004-v001/REPORT.md) | Lịch sử kiểm tra, không phải bằng chứng model đã train |
| [QA dữ liệu nguồn](chat-luong-du-lieu-nguon-2026-10-04/bao-cao-chat-luong-du-lieu-nguon.md) | Những lỗi ảnh/nhãn thực sự ảnh hưởng học và đánh giá |
| [Nghiên cứu xử lý theo QA](de-xuat-xu-ly-du-lieu-dua-tren-qa-2026-10-05.md), [kết quả xử lý](ket-qua-xu-ly-du-lieu-2026-10-05.md) | Hình học, alphabet, split và các quyết định xử lý |
| [Kết quả duyệt bằng app](ket-qua-duyet-anh-bang-app-2026-10-05.md), [loại ảnh và xác nhận validation 06/10](ket-qua-loai-anh-ocr-sau-duyet-2026-10-06.md) | Bản cập nhật OCR mới nhất, ưu tiên hơn thống kê 05/10 |
| [execution-contract.json](../artifacts/dataset-processing-20261005-v001/execution-contract.json), [adapter đầu vào](../scripts/plate_input_pipeline.py) | Root hiện hành, checksum, contract tensor; adapter chưa phải trainer hoàn chỉnh |

Protocol detector được đọc trực tiếp từ `recommended_config.json` và `evaluation_protocol.json` tại root detection bên dưới, không lấy cấu hình mặc định của tài liệu Ultralytics mới nhất thay cho cấu hình đã pin.

### 2.2. Dataset đang dùng

| Thành phần | Phiên bản hiện hành | Train | Validation | Test | Nhãn |
|---|---|---:|---:|---:|---|
| Detection | VNLP derived `…-processing-20261005-v001` | 29.784 | 3.723 | 3.722 | YOLO bbox, class 0 plate; tổng 37.229 ảnh |
| OCR | archive8 derived `20261005-v001-rd`, sau review 06/10 | 9.463 | 646 | 654 | Crop + transcript whole-string; tổng 10.763 ảnh |

OCR train gồm **5.211 crop thật + 4.252 generated**; validation/test chỉ gồm crop thật. Sau review đã loại 25 train và 9 validation, giữ split/group và test.tsv. Người dùng xác nhận đủ 646 nhãn validation còn lại đều đúng; [biên bản gắn checksum](../artifacts/dataset-review-app-20261005-v001/ocr-validation-user-confirmation-20261006.json). Đây là xác nhận nhãn của người dùng, chưa phải accuracy OCR hay xác nhận toàn bộ train.

Root chính xác để đóng gói sau này:

```text
Detection:
D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-processing-20261005-v001

OCR:
D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd
```

Alphabet hiện hành gồm 34 ký tự, giữ nguyên thứ tự trong `charset.json`:

```text
0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ
```

Không gộp Đ thành D, không tự thêm I/O/W hoặc đổi quy tắc chuẩn hóa nhãn. Những ví dụ dùng đường dẫn OCR `20261005-v001` và 655 validation trong hồ sơ cũ cần cập nhật khi viết notebook. 25 generated liên quan tới crop bị loại vẫn được giữ theo phạm vi quyết định trước; không tự suy rộng việc loại dữ liệu.

### 2.3. Rủi ro chất lượng ảnh hưởng trực tiếp đến baseline

| Điểm đã biết | Tác động | Cách xử lý trong thiết kế |
|---|---|---|
| QA nguồn là review mẫu, không kiểm tay toàn bộ bbox/transcript train | Kiểm hình học hợp lệ không chứng minh bbox/nhãn đúng về nội dung | Kiểm overlay/crop một mẫu train/validation và xem lỗi model sau pilot; không tuyên bố sạch 100% |
| Nguồn từng có bbox sai rõ ở V061 và biên bbox cần xem lại | Crop có thể mất nét chữ hoặc nhiều nền | Dùng derived mới và lịch sử sửa; hai ca biên chưa rõ không tự sửa theo suy đoán |
| Ảnh mờ, chói, độ phân giải nhỏ; nhiều generated có phân phối khác ảnh thật | Giới hạn thông tin và domain gap | Baseline giữ ảnh đã được chấp nhận; đánh giá trên real validation; tránh enhancement mạnh mặc định |
| Chữ J rất hiếm; hồ sơ thống kê ghi 4 lần trong train, không có ở val/test | Điểm tổng không phản ánh khả năng đọc J | Giữ alphabet; báo support, không suy ra đã đọc tốt ký tự hiếm |
| Nhãn layout và tên Type/folder chưa được xác minh đầy đủ | Không đủ căn cứ báo accuracy một/hai hàng cho toàn bộ tập | Chỉ báo slice có nhãn layout xác minh; unknown giữ riêng, không đoán từ tên thư mục |
| Detection và archive8 chưa có ánh xạ ảnh đầy đủ–bbox–transcript được xác minh | Hai điểm thành phần không tạo ra điểm end-to-end | Đánh giá riêng trước; tạo manifest ghép khi có dữ liệu đúng |

Các điểm trên là căn cứ chọn baseline và kiểm đầu vào; không mở lại audit toàn dataset ngoài phạm vi yêu cầu. Lần nghiên cứu này chỉ đọc hồ sơ/metadata, không mở ảnh hoặc nhãn test để thiết kế.

## 3. Bài báo và tài liệu nên dùng

| Nguồn gốc | Nội dung cần đọc | Áp dụng cho đề tài |
|---|---|---|
| Shi, Bai, Yao; CRNN, preprint 2015 / TPAMI 2017; [bài gốc](https://arxiv.org/abs/1507.05717) | CNN → recurrent sequence → CTC, học từ nhãn chuỗi | Cơ sở baseline đơn giản và giải thích giới hạn đọc theo chiều ngang |
| Baek và cộng sự; ICCV 2019; [bài gốc](https://openaccess.thecvf.com/content_ICCV_2019/html/Baek_What_Is_Wrong_With_Scene_Text_Recognition_Model_Comparisons_Dataset_ICCV_2019_paper.html), [code tác giả](https://github.com/clovaai/deep-text-recognition-benchmark) | So sánh STR trên cùng dữ liệu; tổ hợp TPS–ResNet–BiLSTM–Attention (TRBA) | Làm đối chứng attention, tránh so model trên split/preprocessing khác nhau |
| Bautista, Atienza; ECCV 2022; [paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880177.pdf) | PARSeq, permutation language modeling và attention | Cơ sở OCR chính; khả năng ảnh có hướng chữ khác nhau chưa chứng minh riêng biển hai hàng VN |
| Laroca và cộng sự; IET ITS 2025, 19:e70086; [bản xuất bản](https://raysonlaroca.github.io/papers/laroca2025advancing-published.pdf), [DOI](https://doi.org/10.1049/itr2.70086) | Đánh giá 16 OCR trên 12 dataset, real + synthetic và cross-dataset | Căn cứ thử generated bằng ablation; không coi generated archive8 chắc chắn có lợi. Bài xuất bản năm 2025, dù bản arXiv xuất hiện năm 2026 |
| Laroca và cộng sự; IJCNN 2018; [dataset và paper tác giả](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/) | ALPR, dữ liệu ảnh đầy đủ và annotation nhiều mức | Tham khảo thiết kế đánh giá pipeline và tình huống xe máy |
| VNLP; [repository nguồn](https://github.com/fict-labs/VNLP), dẫn MAPR 2022 [DOI](https://doi.org/10.1109/MAPR56351.2022.9924802) | Dữ liệu biển Việt Nam, bố cục một/hai hàng | Dùng để mô tả nguồn VNLP; chi tiết paper MAPR chưa đối chiếu toàn văn trong lượt này |
| [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/) | Model, weights và đặc tính framework | Nguồn kỹ thuật chính thức; không gọi trang YOLO11 là paper phản biện khoa học |

Đã đọc abstract/nội dung liên quan của bài gốc, README và các file loader/config/model cần thiết; không tuyên bố tái lập số liệu paper. Bảng paper cung cấp cơ sở lựa chọn, không phải bảng thành tích của dự án.

## 4. So sánh và chọn detector

| Ứng viên | Khởi tạo / nhãn / preprocessing | Phù hợp, công tích hợp và giới hạn | Quyết định |
|---|---|---|---|
| **YOLO11s** (Ultralytics, 2024; tài liệu kỹ thuật) | `yolo11s.pt`, COCO; bbox một lớp; letterbox 640; Ultralytics 8.3.241 | Đã có protocol, chi phí tích hợp thấp nhất. COCO không phải pretrain biển Việt Nam. Độ tốt với biển nhỏ phải đo trên VNLP | **Chính**, giữ cấu hình hiện hành |
| YOLO11n (cùng họ và nguồn) | `yolo11n.pt`, COCO; cùng nhãn và input | Model nhỏ hơn; thích hợp kiểm trade-off deploy. Chỉ thay kích thước model khi so, không đồng thời đổi xử lý ảnh | **Một đối chứng có điều kiện**, ngoài chiến dịch S8 |
| YOLOv8s (Ultralytics, 2023; [tài liệu](https://docs.ultralytics.com/models/yolov8/)) | `yolov8s.pt`, COCO; bbox; cùng letterbox nếu so | Thuận tiện nếu cần đối chiếu nghiên cứu cũ, nhưng đổi họ model thêm biến độc lập, chưa có lý do thay baseline | Không train trong ma trận tối thiểu |

Theo [bảng COCO chính thức YOLO11](https://docs.ultralytics.com/models/yolo11/), bản n có khoảng 2,6 triệu tham số, s khoảng 9,4 triệu. Đây là thông số model tham chiếu; mAP COCO và tốc độ của bảng không dự báo kết quả biển số/A100 của người dùng. Cả ba dùng cùng hệ Ultralytics; khi triển khai dùng các định dạng export được hỗ trợ và đo lại trên máy đích.

Giữ weight URL đã ghi trong protocol: [YOLO11s release v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt), cùng SHA-256 đã có trong `recommended_config.json`. Không tự tải trong lượt nghiên cứu này. Khi fine-tune `nc=1`, dùng cơ chế transfer của bản framework đã pin và ghi các tensor được chuyển; không cố giữ nguyên output head COCO 80 lớp.

Kích thước 512/640/768 là yếu tố preprocessing của S8, không phải ba model mới. Không tăng lên 1280 chỉ vì có A100; cần pilot để biết tác động biển nhỏ, VRAM và thời gian.

## 5. So sánh và chọn OCR

| Ứng viên | Paper / checkpoint / nhãn | Ưu điểm | Rủi ro và công tích hợp |
|---|---|---|---|
| CRNN–CTC | Shi và cộng sự; checkpoint CRNN có trong STR Hub; crop + whole-string | Đơn giản, decode CTC không cần nhãn từng ký tự, thuận tiện diễn giải | Đặc trưng tuần tự theo chiều rộng gây khó biển hai hàng. Đổi head + CTC blank; phải kiểm số timestep đủ cho label và ký tự lặp. Không chọn chính cho crop hai hàng nguyên ảnh |
| TRBA | Baek và cộng sự, 2019; Clova gốc hoặc bản tái hiện STR Hub; crop + whole-string | TPS, ResNet, BiLSTM và attention; hướng cổ điển có cơ sở thực nghiệm LPR | Attention decoder không tự giải quyết hai hàng: implementation gộp chiều cao trước BiLSTM. TPS có thể làm méo bố cục. Cần custom token/head và forward ở 64 × 192 |
| **PARSeq-Ti** | Bautista/Atienza, 2022; `parseq_tiny-e7a21b54.pt`; crop + whole-string | Encoder ảnh dạng patch + attention; bản tiny tiết kiệm hơn bản lớn; học chuỗi mà chưa cần row boxes | Tích hợp vừa/cao: Unicode, charset, embedding/head, positional embedding ảnh, normalization. Không có bảo đảm đọc Đ hoặc hai hàng khi chạy checkpoint trực tiếp |

Nguồn implementation: [Clova benchmark](https://github.com/clovaai/deep-text-recognition-benchmark), [STR Hub model list](https://github.com/baudm/parseq), [TRBA model](https://github.com/baudm/parseq/blob/main/strhub/models/trba/model.py), [PARSeq encoder](https://github.com/baudm/parseq/blob/main/strhub/models/parseq/modules.py). Những nhận xét về rủi ro hai hàng là suy luận từ cấu trúc code và dữ liệu đề tài, cần kiểm bằng pilot.

Checkpoint tham khảo chính xác trong [registry tác giả](https://github.com/baudm/parseq/blob/main/strhub/models/utils.py): PARSeq-Ti `parseq_tiny-e7a21b54.pt`, TRBA `trba-cfaed284.pt`, CRNN `crnn-679d0e31.pt`, đều ở release v1.0.0. Clova báo pretrain bằng MJSynth/SynthText; nghiên cứu PARSeq có cấu hình dùng synthetic và real scene text. Chưa xác minh đầy đủ danh sách mẫu pretrain cho từng file checkpoint STR Hub: ghi provenance này là cần xác minh trước đánh giá cross-dataset, không mặc định toàn bộ checkpoint có cùng pretrain.

### 5.1. Chạy pretrained trực tiếp và fine-tune là hai tình huống khác nhau

Chạy trực tiếp dùng đúng input, alphabet và decoder của checkpoint để kiểm tích hợp ban đầu. Nó chưa phải baseline OCR đã thích nghi archive8; alphabet checkpoint không có Đ nên không thể đại diện bài toán đầy đủ. Điểm nếu đo phải ghi rõ hạn chế và mẫu có Đ, không lặng lẽ bỏ chúng khỏi mẫu số.

Baseline chính là fine-tune với alphabet 34 ký tự, validation 646 real. Chọn checkpoint bằng exact plate accuracy; nếu hòa chọn CER thấp hơn, rồi checkpoint sớm hơn. Không dùng test để chọn alphabet, hyperparameter hoặc crop margin.

### 5.2. Bốn việc phải làm đúng trước khi fine-tune PARSeq-Ti

**Unicode và metric.** Loader gốc mặc định `normalize_unicode=True`, dùng NFKD rồi encode ASCII với `ignore`, có thể xóa Đ. Đề xuất tắt tùy chọn này, giữ nhãn NFC theo contract dự án, kiểm label trước/sau loader giống nhau. Cả `charset_train` và `charset_test` phải là cùng 34 ký tự; không dùng mặc định 36 chữ thường. Kiểm round-trip ví dụ `30Đ12345`, Đ ≠ D. [Loader tác giả](https://github.com/baudm/parseq/blob/main/strhub/data/dataset.py).

**Recognition head và token.** Tải checkpoint gốc với đúng cấu hình gốc trước, rồi tạo model đích. Chuyển các tensor tương thích; remap head và text embedding theo **ký tự**, giữ đúng EOS/BOS/PAD, khởi tạo Đ mới. Phải lưu bảng token→ID và danh sách tensor chuyển/khởi tạo. Đổi số lớp rồi gọi load trực tiếp sẽ lỗi kích thước; `strict=False` đơn thuần không xử lý tensor có shape khác. [Cách tạo/load model](https://github.com/baudm/parseq/blob/main/strhub/models/utils.py), [head và embedding](https://github.com/baudm/parseq/blob/main/strhub/models/parseq/model.py). CRNN dùng blank của CTC; TRBA dùng token attention, không chia sẻ máy móc bộ token PARSeq.

**Hình học ảnh và positional embedding.** Checkpoint PARSeq dùng H32 × W128; dữ liệu dự án đang quy định H64 × W192. Với patch H4 × W8, lưới ảnh đổi 8 × 16 sang 16 × 24. Cần nội suy positional embedding theo lưới hai chiều và kiểm load/forward, giữ backbone/decoder tương thích; đây là adaptation được đề xuất, code hiện có chưa làm. Giữ `max_label_length=25` của checkpoint ở lần đầu để tránh đổi thêm query embeddings, dù hồ sơ train/validation hiện có chuỗi tối đa 10; báo lỗi nếu nhãn vượt giới hạn, không cắt. [Cấu hình chung](https://github.com/baudm/parseq/blob/main/configs/main.yaml), [patch và decoder](https://github.com/baudm/parseq/blob/main/configs/model/parseq.yaml).

**Normalization.** Hình học hiện hành là fit-pad bilinear 64 × 192, padding 114, RGB, `/255` một lần. Transform PARSeq mặc định resize bicubic rồi normalize mean/std 0.5, tức [-1,1]. Đề xuất giữ hình học dự án và thêm chuyển miền `2*x-1` sau tensor [0,1], thay vì chạy tiếp resize/ToTensor mặc định. Ghi amendment normalization riêng; train, validation và inference giống nhau. Đây chưa phải biến đổi được phê chuẩn trong contract cũ. [Transform tác giả](https://github.com/baudm/parseq/blob/main/strhub/data/module.py).

Việc học hai hàng kiểm bằng crop train/validation đã xác minh layout: transcript hàng trên từ trái sang phải, rồi hàng dưới từ trái sang phải. Không tự chẻ đôi theo giữa ảnh hoặc dùng tên Type làm layout. Nếu pilot lỗi chủ yếu ở thứ tự hàng, đánh giá bổ sung nhãn layout/row trước khi thiết kế recognizer theo từng hàng; đó là mở rộng công dữ liệu.

## 6. Dataset tham khảo, không tải hoặc trộn

| Dataset và nguồn | Nhãn / bố cục / alphabet / split | Điều kiện sử dụng và vai trò |
|---|---|---|
| [VNLP nguồn](https://github.com/fict-labs/VNLP) | Khoảng 37.300 ảnh, bbox + chuỗi theo README, một/hai hàng. Split dự án là bản derived trong mục 2 | README cho tải miễn phí nhưng chưa xác minh giấy phép dữ liệu rõ; cần kiểm trước phân phối. Là nguồn detector đang dùng, **không phải external test độc lập** |
| [UFPR-ALPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/) | 4.500 ảnh/150 phương tiện Brazil; vị trí xe, biển, ký tự + transcript; xe hơi/xe máy. Train/val/test 40/20/40; biển Brazil khác alphabet/bố cục VN, không có Đ | Chỉ nghiên cứu học thuật phi thương mại theo trang nguồn. Tốt để tham khảo paired annotation, camera và split phương tiện; chưa cần thêm vào baseline |
| [CCPD](https://github.com/detectRecog/CCPD) | Biển Trung Quốc, bbox + bốn góc + mã chuỗi trong filename; nhiều subset theo độ khó. Có split files; phải ghi rõ phiên bản 2018/2020. Không dùng một số tổng cho mọi phiên bản | Repository nói dữ liệu MIT. Khác chữ tỉnh Trung Quốc, độ dài và chủ yếu bố cục ngang; hữu ích cho domain shift/rectification, chưa thích hợp thay test VN |
| [MJSynth / Synth90k](https://www.robots.ox.ac.uk/~vgg/data/text/) | Khoảng 9 triệu crop chữ synthetic, 90 nghìn từ tiếng Anh; word labels, split tác giả | Tham khảo pretrain STR; không có đặc trưng biển hai hàng/Đ. Trang đã đọc yêu cầu trích dẫn; điều khoản đầy đủ cần kiểm trước tái phân phối. Chưa đề xuất tải lại nếu dùng pretrained |
| [SynthText](https://www.robots.ox.ac.uk/~vgg/data/scenetext/) | Khoảng 800 nghìn ảnh scene, khoảng 8 triệu word instances; transcript, word/character boxes; không phải biển số | Theo Terms of Access của dataset và ảnh nền. Dùng để hiểu nguồn pretrain OCR; không cần gán nhãn ký tự archive8 theo nó |

Nguy cơ overlap: dùng MJSynth/SynthText làm test cho checkpoint đã pretrain trên chúng sẽ không là kiểm tra độc lập. Với VNLP và archive8, hiện chưa có bằng chứng xác nhận trùng mẫu với checkpoint OCR được chọn; cũng chưa đủ provenance để khẳng định tuyệt đối không trùng. Khi thêm external evaluation, lưu nguồn/version/split của checkpoint và dataset, so trùng ảnh nếu có thể, không gộp điểm từ các quốc gia thành điểm biển Việt Nam.

Không tự thay split đã khóa bằng split nguồn trên mạng. README VNLP không thay thế kiểm tọa độ đã làm trong dự án: adapter phải theo bbox format thực đã xác minh, không đoán `xywh` từ mô tả nguồn.

## 7. Brainstorming phương án model và môi trường

Đây là nghiên cứu tính khả thi và thiết kế, kết thúc bằng khuyến nghị và tài liệu; chưa chuyển sang triển khai.

| Phương án | Lợi ích | Chi phí / hạn chế | Lựa chọn |
|---|---|---|---|
| **YOLO11s + PARSeq-Ti, hai runtime** | Giữ detector đã chốt; OCR phù hợp whole-string; cô lập stack cũ/mới; dễ ghi cấu hình riêng | Có bước adaptation OCR 64 × 192/Đ; tốn công tạo adapter và lưu môi trường | **Khuyến nghị**, bắt đầu bằng smoke test adaptation |
| YOLO11s + TRBA trong runtime OCR riêng | Cơ sở OCR attention cổ điển, có code/pretrained; không cần ViT positional migration | TPS và gộp chiều cao cần kiểm biển hai hàng; head/token vẫn phải đổi | Đối chứng duy nhất cho OCR nếu có ngân sách; có thể chuyển làm chính bằng quyết định ghi lại nếu PARSeq không qua kiểm tích hợp |
| YOLO11s + CRNN cùng stack mới | Ít phụ thuộc hơn nếu có implementation đã chạy trên torch mới; dễ giải thích | Chưa có trainer CRNN tương thích được kiểm; whole-crop hai hàng bất lợi về cấu trúc | Không chọn làm baseline chính chỉ vì code ngắn hơn |

Một runtime chung torch 2.9.1 có thể thuận tiện nối pipeline, nhưng port PARSeq/Lightning/timm tạo thêm việc kiểm tương thích. Hai runtime độc lập giúp train thành phần ổn định trước; nối inference sau bằng môi trường đã kiểm cho cả hai hoặc process tách biệt. Chưa cần chọn runtime phục vụ deploy khi máy đích chưa xác định.

Các thông tin còn thiếu gồm tổng ngân sách A100, máy triển khai đích và khả năng tạo tập paired. Chúng ảnh hưởng đối chứng/latency/end-to-end, chưa cản chọn baseline tối thiểu. Tài liệu đưa cả mức tối thiểu và mức mở rộng, không tự coi 4 giờ là tổng ngân sách.

## 8. Môi trường Colab A100

### 8.1. Hai stack và mức độ xác minh

| Thành phần | Notebook detector | Notebook OCR PARSeq/TRBA |
|---|---|---|
| Python | Theo protocol `>=3.11,<3.14`; pin patch thực tế của Colab trước chạy | Đề xuất Python 3.12 nếu runtime thực là 3.12; pin patch thực tế |
| PyTorch / torchvision | **2.9.1 / 0.24.1**, CUDA wheel **cu126** | **2.2.1 / 0.17.1**, CUDA wheel **cu121** |
| Framework | **ultralytics 8.3.241**, commit đã ghi trong protocol | STR Hub/PARSeq: pin commit được lấy khi triển khai, không train từ floating `main` |
| Phụ thuộc chính | numpy 2.2.6, opencv-python 4.10.0.84, Pillow 11.0.0 theo protocol | Lightning 2.2.0.post0, timm 0.9.16, numpy 1.26.4, Pillow 10.2.0; train thêm hydra-core 1.3.2, omegaconf 2.3.0, lmdb 1.4.1, opencv-python 4.9.0.80 theo lock tác giả |
| Bằng chứng | Cặp torch/vision/cu126 được [PyTorch liệt kê chính thức](https://pytorch.org/get-started/previous-versions/); các pin khác kế thừa protocol | [Lock tác giả](https://github.com/baudm/parseq/blob/main/requirements/core.txt) mặc định CPU; [Makefile](https://github.com/baudm/parseq/blob/main/Makefile) có cơ chế sinh CUDA build; official [torch wheels](https://download.pytorch.org/whl/cu121/torch/) và [vision wheels](https://download.pytorch.org/whl/cu121/torchvision/) có Linux cp312 |
| Trạng thái | Chưa cài/resolve/smoke test trên Colab của người dùng | Có wheel không đồng nghĩa toàn dependency graph đã resolve; chưa smoke test |

Đây là **pin cốt lõi có nguồn**, chưa phải full lock đã kiểm chạy. Các phụ thuộc train/test còn lại lấy từ [train lock](https://github.com/baudm/parseq/blob/main/requirements/train.txt), [test lock](https://github.com/baudm/parseq/blob/main/requirements/test.txt) và [pyproject](https://github.com/baudm/parseq/blob/main/pyproject.toml) ở commit đã chọn; không chỉ cài torch/timm rồi coi trainer đủ môi trường. Khi triển khai phải resolve trong runtime sạch, `pip check`, kiểm import và export full freeze/wheel hash. Tránh cùng lúc cài hai distribution OpenCV đưa về một `cv2`; hồ sơ local từng có lệch phiên bản. Không sửa pin detector sang torch mới nhất hoặc stack OCR một cách im lặng.

Clova gốc ghi môi trường tested Python 3.6, torch 1.3.1/CUDA 10.1; không dùng nguyên stack này làm môi trường A100 hiện hành. Đề xuất TRBA implementation trong STR Hub để dùng cùng runtime OCR. [Dependency Clova](https://github.com/clovaai/deep-text-recognition-benchmark#dependency).

### 8.2. Kiểm phiên thực tế trước chọn batch

Colab không bảo đảm tài nguyên/lifetime cố định. Inventory [backend-info](https://github.com/googlecolab/backend-info) không thay thế thông tin phiên đang chạy. Không mặc định A100 40 GB/80 GB hoặc RAM 12,7 GB. [Colab FAQ](https://research.google.com/colaboratory/faq.html).

Những lệnh dưới đây là **cell kiểm tra đề xuất, chưa được chạy trên Colab**:

```bash
python --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -h
df -h /content
python -m pip check
python -m pip freeze --all
```

Ghi thêm bằng API framework: torch/torchvision/framework versions; `torch.version.cuda`, CUDA availability, GPU capability, CPU count, VRAM allocated/reserved/peak. Thử CUDA tensor và forward/backward; detector thử `torchvision.ops.nms` trên GPU. Lưu bản inventory với timestamp vào run directory.

`nvidia-smi` phản ánh driver và mức CUDA driver hỗ trợ; `torch.version.cuda` phản ánh CUDA build của framework. Chúng không bắt buộc cùng số phiên bản. CUDA 12.x có minor compatibility theo điều kiện driver NVIDIA, kèm giới hạn tính năng/PTX; cần kiểm runtime và phép toán thực, không chỉ nhìn tên A100. [NVIDIA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

### 8.3. Batch, AMP, workers, cache và OOM

- Detector S8: batch 32, effective batch 32, accumulation 1, AMP FP16, workers 2, cache false theo protocol. Preflight arm lớn nhất. Nếu OOM, dừng và ghi amendment batch chung cho mọi arm trước so sánh; không giảm riêng arm chậm/lớn.
- OCR: khởi điểm batch 32, accumulation 1; smoke test FP32 rồi thử FP16 mixed precision. Workers 2, pin memory nếu giúp đo throughput, không cache RAM toàn bộ mặc định. Chỉ tăng batch/workers sau khi đo VRAM và loader wait.
- Nếu OCR OOM: thử batch 16, accumulation 2 để giữ effective batch 32; ghi cấu hình và kiểm lại schedule/BN/timing. Giữ cùng cấu hình trong cặp ablation. Accumulation không bảo đảm hoàn toàn tương đương batch vật lý.
- Nếu dùng Lightning, để plugin precision quản lý scaler. Với torch 2.2.1, dùng API AMP phù hợp phiên bản; không chép máy móc API mới của detector. [AMP tại tag 2.2.1](https://github.com/pytorch/pytorch/blob/v2.2.1/docs/source/amp.rst).

### 8.4. Dữ liệu local và checkpoint bền vững

Thiết kế đóng gói train/validation của **đúng derived hiện hành**, kèm manifest/split/charset/checksum; copy archive từ Drive sang `/content`, giải nén tại local disk và kiểm số lượng/hash. Chỉ đóng gói test ở bước đánh giá cuối theo protocol. Đọc ảnh nhỏ trực tiếp từ Drive dễ chịu chi phí I/O; Colab cũng khuyến nghị giảm small reads và giải nén trên VM. [Colab FAQ về Drive](https://research.google.com/colaboratory/faq.html).

Train ghi ra local, đồng bộ log/config và checkpoint sau mỗi epoch sang Drive. Lưu `best` cho chọn model bằng validation và `last` để resume; S8 đánh giá final epoch EMA theo protocol, không đổi sang best. Không ghi đè artifact campaign cũ. Mỗi run lưu dataset hashes, source commit, notebook, environment lock, alphabet/token mapping, seed, batch/LR thực và lịch sử tensor adaptation.

Checkpoint OCR cần weights, optimizer, scheduler, scaler, epoch/global step, best metric và trạng thái RNG Python/NumPy/torch/CUDA; nếu recognizer dùng RNG riêng cho permutations thì cũng lưu trạng thái đó. Resume ở ranh giới epoch giảm nhu cầu phục hồi vị trí sampler giữa epoch. Phải thử save → process mới → resume trong mini-run; chỉ load weights là initialization/fine-tune mới. [PyTorch checkpoint recipe](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html), [PARSeq resume](https://github.com/baudm/parseq), [Ultralytics resume](https://docs.ultralytics.com/modes/train/).

Không dựa vào stock `last` để cam kết tái lập bit-for-bit khi framework bỏ optimizer, đổi AMP hoặc thay dependency; cần kiểm artifact thực. Đọc lại bản Drive sau copy, lưu version checkpoint và không giả định local disk còn tồn tại sau mất phiên.

## 9. Cấu hình khởi điểm

### 9.1. Detector: protocol hiện hành và full baseline riêng

| Tham số | S8 có hiệu lực | Đề xuất train baseline đầy đủ sau S8 |
|---|---|---|
| Init/model | YOLO11s COCO, một lớp | Giữ như S8 |
| Input | A640 runtime letterbox baseline; challenger D640/O640/A512/A768 | Bắt đầu A640; chỉ dùng kết luận preprocessing nếu campaign có đủ bằng chứng |
| Batch/optimizer | 32; AdamW; lr0 0.001; beta1 0.9, beta2 0.999; decay 0.0005 | Giữ điểm khởi đầu để hạn chế biến mới |
| LR schedule | Cosine, lrf 0.01; warmup 1 epoch, framework có minimum warmup steps | Giữ và ghi LR thực tế |
| Epoch/selection | Screening 5; confirmation 15; final EMA; patience 0 | Đề xuất cap 100 epoch, early stopping patience 15 theo val mAP50–95; best validation checkpoint |
| Augmentation | Chỉ hsv_v 0.2 train; hình học/composite và auto augmentation khác tắt | Baseline giữ như S8; chưa thêm mosaic/rotation để quy cải thiện cho model |
| Seed/budget | Screening 20260923; confirmation 20260924/25; tổng campaign 4 giờ A100 | Seed khởi điểm 20261006; ngân sách riêng chưa chốt, đo pilot trước |

Các giá trị S8 kế thừa `recommended_config.json`; cap 100/patience 15/seed mới là lựa chọn kỹ thuật đề xuất, chưa có bằng chứng tối ưu trên VNLP. Full baseline không được trộn vào kết quả fixed-budget S8.

Loader phải decode source frame, transform bbox đúng một lần và đưa prediction về tọa độ gốc. Stock loader có thể resize trước LetterBox; đổi `imgsz` đơn thuần chưa đảm bảo contract. Adapter tham khảo hiện có cần tích hợp trainer, kiểm không second resize/normalization/augmentation. Arm O640 còn cần derivative lossless và kiểm pixel tương đương, chưa coi đã sẵn sàng.

### 9.2. OCR: đề xuất tối thiểu để fine-tune

| Tham số | Điểm khởi đầu | Căn cứ |
|---|---|---|
| Init | PARSeq-Ti checkpoint release v1.0.0; ghi SHA khi có file | Registry tác giả; chưa tải |
| Input | RGB; fit-pad bilinear H64 W192, pad 114; `/255` một lần rồi `2*x-1` | Hình học dự án; normalization theo checkpoint là amendment đề xuất |
| Label/tokens | Alphabet 34 ký tự giữ Đ; NFC; không filter/cắt label; max length 25; BOS/EOS/PAD đúng tokenizer | Contract dự án + cấu trúc model |
| Dữ liệu baseline O0 | 5.211 real train; validation 646 real; không thay membership split | Đo khả năng học từ dữ liệu thật trước |
| Batch/AMP | Batch 32; effective 32; accumulation 1; FP16 sau FP32 smoke pass | Điểm khởi đầu cần đo |
| Optimizer/LR | AdamW; effective peak LR khoảng 1e-4; weight decay 0 | Fine-tune conservative proposal; không coi là giá trị paper tối ưu |
| Scheduler | OneCycleLR; warmup fraction 0.075; horizon cố định trước run | Cùng họ scheduler/khởi động của code tác giả |
| Budget | 20 epoch kế hoạch O0, khoảng 3.260 optimizer steps với batch 32 không drop-last; validation mỗi epoch; patience 8 | Điểm khởi đầu; early stop là cap, không lời hứa hội tụ |
| Augmentation | Identity ở baseline; không bật RandAugment mặc định | Contract dữ liệu; cô lập dữ liệu/model |
| Decode | Autoregressive, refinement 1; giữ cố định trong so sánh | Đề xuất theo cấu hình tác giả; không thêm luật sửa chuỗi |
| Seed/selection | 20261006; best exact accuracy, tie CER rồi epoch sớm | Đề xuất reproducibility và chọn checkpoint |

**Lưu ý LR quan trọng:** STR Hub tự scale LR theo `accumulation * sqrt(num_devices) * batch_size / 256`. Một GPU, batch 32, accumulation 1: cấu hình `lr=7e-4` của PARSeq tương ứng effective peak 8,75e-5. Nếu muốn peak 1e-4, cấu hình đầu vào khoảng 8e-4 theo công thức hiện tại, hoặc trainer mới phải định nghĩa trực tiếp peak; luôn log optimizer LR thực để tránh scale hai lần. [Code optimizer/scheduler tác giả](https://github.com/baudm/parseq/blob/main/strhub/models/base.py).

NED trong code tác giả dùng mẫu số max độ dài prediction/GT; **không phải CER**. Cần tính CER riêng theo mục 11, không đổi tên `val_NED` thành CER.

## 10. Ma trận thực nghiệm nhỏ và thứ tự triển khai

### 10.1. Phần bắt buộc, phần có điều kiện

| ID | Thay đổi duy nhất / mục đích | Ngân sách và điều kiện |
|---|---|---|
| D0 | YOLO11s + A640 làm baseline detector | Nếu chạy S8 thì tuân fixed-budget S8; full train là run riêng |
| O0 | PARSeq-Ti fine-tune real-only, identity | Baseline OCR chính; chọn bằng real validation |
| O1 | Như O0, thêm generated train; khởi điểm sampler 26 real + 6 generated mỗi batch 32 | Cùng init, preprocessing, scheduler horizon và số optimizer steps như O0; sampler/tỷ lệ là đề xuất, chưa hiệu lực |
| D1, tùy chọn | YOLO11n thay YOLO11s | Sau D0 ổn; cùng input/data/budget, ngoài S8; chỉ khi cần trade-off deploy |
| O2, tùy chọn | TRBA thay PARSeq-Ti | Sau O0 ổn; cùng alphabet, dữ liệu O0 và hình học; kiểm TPS; cùng bước train nhưng báo thêm GPU-time vì compute khác |

Không bắt buộc O1 nếu còn lỗi label/loader. 20 epoch với 9.463 mẫu tạo nhiều update hơn 20 epoch với 5.211 mẫu; vì vậy ablation real/generated dùng **fixed optimizer steps**, báo cả số lượt real/generated đã thấy và sampling. So sánh O0/O1 bằng checkpoint tại cùng mốc steps để phân tích dữ liệu; best validation mỗi run là kết quả triển khai riêng. Nếu một run dừng sớm, chỉ so những mốc chung đã hoàn tất, không gọi đó là so đủ toàn ngân sách.

Không train toàn bộ mọi model, mọi resolution và mọi augmentation cùng lúc. Brightness OCR `p=.5, gain=.9..1.1` chỉ cân nhắc sau O0/O1 và khi lỗi validation cho lý do cụ thể; không mặc định cần làm.

### 10.2. Chiến dịch preprocessing detector S8 phải được giữ nguyên

Screening: A640, D640, O640, A512, A768, cùng 5 epoch/seed 20260923. Confirmation: A640 + một challenger được chọn theo protocol, cùng 15 epoch ở seeds 20260924/25, fresh pretrained initialization; không reuse pilot checkpoint. Đánh giá final EMA, không best epoch. Trần tổng **240 GPU phút**, bắt đầu kết thúc/báo cáo từ phút 220; setup/idle/validation/failure đều tính vào trần.

S8 có quy tắc chọn challenger, CI, guardrails và thiếu support trong JSON hiện hành; bảng này chỉ tóm tắt, không ghi đè. Nếu không hoàn thành đủ screening, không công bố xếp hạng đầy đủ. Nếu preflight dự đoán không đủ confirmation trong trần, dừng/hoãn thay vì giảm epoch riêng arm. Không thêm YOLO11n hoặc OCR vào 4 giờ này.

### 10.3. Từ smoke test đến đánh giá

1. **Chốt inventory và inputs:** đọc manifest/split/checksum current; stage train/validation local; ghi phiên bản package/commit; không tải test vào loader phát triển.
2. **Smoke loader/geometry:** detector overlay bbox trước/sau và inverse map ở case biên; OCR shape/RGB/pad, label không đổi, Đ round-trip, layout đã xác minh. Kiểm số mẫu đúng, không âm thầm filter.
3. **Smoke model/loss:** load checkpoint native trước; adaptation OCR riêng; forward, loss hữu hạn, backward có gradient, optimizer step; thử một/hai hàng, label dài và ký tự lặp. CTC nếu dùng phải tránh che lỗi alignment bằng `zero_infinity`.
4. **Mini-run và resume:** overfit khoảng 16–32 mẫu train để phát hiện lỗi wiring, không dùng nó làm validation accuracy; save/restore full state sang process mới. Kết quả smoke chỉ xác nhận tích hợp.
5. **Đo tài nguyên:** sau warmup đo batches đồng bộ GPU, loader wait, VRAM/RAM/disk và validation time. Điều chỉnh batch chung trước các run chấm điểm, ghi amendment nếu cần.
6. **Train thành phần:** D0 và O0; nếu đang chạy S8 thì giữ fixed protocol. Chỉ mở O1/D1/O2 khi câu hỏi baseline chính đã có kết quả đáng tin.
7. **Freeze:** chốt model, input, decoder, threshold/crop margin bằng validation; lưu config/hash, checkpoint và metric implementation.
8. **Đánh giá cuối:** mở test theo protocol có hiệu lực và phạm vi được phép ở bước đó; không sửa cấu hình dựa trên test. Báo số mẫu/nhóm/layout support.
9. **Nối pipeline:** cùng contract inference, có paired evaluation mới đo điểm end-to-end; nếu chưa có thì demo định tính và báo giới hạn.

### 10.4. Ước tính thời gian từ pilot

Với run thông thường, đo 20 warmup + khoảng 100 timed training batches, một vòng validation và thời gian checkpoint sau khi input đã stage. Các bước calibration dùng model trạng thái dùng thử, không tái sử dụng làm init scored run. Với S8, thực hiện đúng procedure/budget của `recommended_config.json`.

```text
steps_per_epoch = ceil(N_train / physical_batch)   # nếu không drop-last
T_run ≈ T_setup + số_training_batches × T_batch
        + số_validation × T_validation + T_checkpoint
```

Nếu accumulation > 1, phân biệt microbatch và optimizer step. Nếu sampler O1 định nghĩa epoch bằng steps, dùng số batches kế hoạch thay công thức N. Đo các arm riêng: đổi resolution/model có thể đổi tốc độ. Dùng độ trễ cao quan sát được và phần dự phòng mất phiên; không cam kết số giờ/accuracy/FPS trước pilot.

Mức tối thiểu: D0 + O0 + validation + artifact tái lập. Mở rộng thứ nhất: O1 để kiểm generated. Sau đó chọn **một** nhu cầu đối chứng phù hợp máy đích/ngân sách. Hai seed cho kết quả chính nếu đủ thời gian giúp thấy biến thiên, không tự thêm hai seed vào ngân sách S8 đã cố định.

## 11. Metric và pipeline tối thiểu

### 11.1. Detection

Ghi mAP50, mAP50–95, precision, recall và số GT/predictions. Theo evaluator hiện hành: AP confidence floor 0.001, NMS IoU 0.7, max_det 300; precision/recall operating point confidence 0.25, matching IoU 0.5, one-to-one class 0 trong tọa độ ảnh gốc, validation FP32. Không nhầm ba ngưỡng NMS/matching/AP.

Nhóm biển nhỏ dùng quartile diện tích bbox **tương đối ảnh gốc đã khóa**, không recompute theo input size. Flag cũ area_ratio < 0.001 có support 0 nên không cung cấp metric recall hữu ích. Slice có ít nhóm chỉ mô tả, không suy rộng kết luận. Phân tích confidence/threshold chỉ trên validation.

### 11.2. OCR

```text
Exact plate accuracy = số chuỗi dự đoán đúng hoàn toàn / số GT plates
CER = tổng edit distance(prediction, GT) / tổng số ký tự GT
```

Đúng hoàn toàn gồm Đ, thứ tự và đủ ký tự. CER có thể > 1 khi nhiều insertion. Không strip Đ/lowercase/filter theo charset lúc chấm để làm điểm cao hơn. Quy tắc dấu/khoảng trắng phải theo nhãn chuẩn hóa hiện hành, cố định trước test. Prediction lỗi/rỗng vẫn tính mẫu; báo failed inference riêng nhưng không xóa mẫu khỏi denominator.

Report overall và layout đã xác minh, kèm support; unknown tách riêng. Xem confusion D/Đ, B/8, S/5 như error analysis trên validation; chữ hiếm thiếu support không suy thành kết luận tổng quát. Nếu dùng CI, resample group thay vì ảnh generated tương quan, đồng thời nói rõ một seed chưa mô tả training variance.

### 11.3. Nối detector → crop → OCR

```mermaid
flowchart LR
    A[Ảnh đầy đủ RGB] --> B[YOLO11s]
    B --> C[Bbox trong tọa độ ảnh gốc]
    C --> D[Crop nguyên biển]
    D --> E[Fit-pad 64 × 192 và normalize]
    E --> F[PARSeq-Ti đã fine-tune]
    F --> G[Chuỗi biển số có Đ]
```

Baseline crop theo bbox axis-aligned, margin 0 ban đầu; clamp ở bước crop để an toàn chỉ số, log bbox/crop không hợp lệ và trả failure. Margin khác 0 chỉ thử/chọn trên validation paired. Không làm perspective rectification khi chưa có corners đáng tin. Baseline không dùng rule sửa chuỗi theo tỉnh hoặc thay Đ bằng D.

OCR trên crop ground truth đo recognizer với crop đúng. OCR trên crop detector còn chịu mất nét/cắt chữ/thừa nền. Phải chạy hai chế độ trên **cùng paired set** mới quy được mức giảm cho phát hiện/crop.

Manifest paired cần tối thiểu `image_id`, `group_id`/vehicle hoặc nguồn quan hệ nếu có, `split`, full-image path/hash, bbox GT, transcript GT đã kiểm, layout đã xác minh hoặc unknown và quy tắc thứ tự đọc. Có thể khảo sát transcript nguồn VNLP theo README, nhưng cần kiểm liên kết và đúng nhãn trước coi là ground truth pipeline; không ghép archive8 với VNLP chỉ vì cùng chuỗi.

End-to-end plate accuracy dùng số GT plates làm mẫu số: chỉ tính đúng khi có detection match IoU đã chốt và OCR exact đúng; bỏ sót là sai. Nếu nhiều biển, match one-to-one; báo false-positive plate outputs riêng. Không nhân mAP detector với OCR accuracy để tạo điểm pipeline. Khi chưa có paired ground truth, chưa được báo accuracy pipeline định lượng.

Tốc độ đo A100 gồm batch, precision, warmup, CUDA synchronization; tách inference model với decode/crop/I/O, báo latency batch 1 và throughput nếu cần. Kết quả A100 chỉ mô tả runtime đó; latency triển khai đo riêng trên máy đích.

## 12. Những điểm cần xác minh trước khi triển khai

| Chưa xác minh | Cách đóng điểm thiếu |
|---|---|
| Full Colab environment cho hai stack | Resolve sạch, pip check, lock đủ, CUDA forward/backward/NMS; không dùng môi trường Windows làm bằng chứng |
| PARSeq-Ti adaptation 64 × 192/custom charset | Kiểm shape/tensor mapping/positional interpolation, Đ round-trip, normalization và mini-run resume |
| Hiệu năng một/hai hàng | Review layout của mẫu train/validation thích hợp, báo unknown và support; pilot mới kết luận |
| Provenance chính xác checkpoint OCR | Ghi release/hash/config và nguồn pretrain; không coi model tái hiện là checkpoint tác giả CRNN/Clova gốc |
| Dataset paired cho pipeline | Tạo/kiểm manifest full-image–bbox–transcript theo group/split; không đổi test membership hiện có |
| Tổng ngân sách và máy deploy | Chọn mức mở rộng sau pilot; giữ baseline tối thiểu đã nêu |

Nếu PARSeq adaptation không qua smoke test, dừng train dài, ghi lỗi và quyết định chuyển TRBA có phiên bản; không âm thầm đổi sang native 32 × 128 rồi gọi cùng preprocessing. Nếu cả hai chưa đọc được crop hai hàng trong mini-run, kiểm nhãn/thứ tự ảnh trước mở thêm model.

## 13. Tài liệu tham khảo và khả năng truy vết

Các URL code ở nhánh `main` là nguồn đã đọc ngày 06/10/2026, có thể thay đổi; khi triển khai cần lưu commit cố định. Những giá trị đề xuất do thiết kế ghi rõ ở mục 9–10, những giá trị có hiệu lực lấy từ JSON/hồ sơ dự án mục 2.

1. Shi, B.; Bai, X.; Yao, C. **An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition.** [arXiv 1507.05717](https://arxiv.org/abs/1507.05717).
2. Baek và cộng sự. **What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis.** ICCV 2019. [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Baek_What_Is_Wrong_With_Scene_Text_Recognition_Model_Comparisons_Dataset_ICCV_2019_paper.html), [repository](https://github.com/clovaai/deep-text-recognition-benchmark).
3. Bautista, D.; Atienza, R. **Scene Text Recognition with Permuted Autoregressive Sequence Models.** ECCV 2022. [ECVA paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880177.pdf), [repository](https://github.com/baudm/parseq).
4. Laroca và cộng sự. **Advancing Multinational License Plate Recognition Through Synthetic and Real Data Fusion: A Comprehensive Evaluation.** IET ITS 2025. [DOI 10.1049/itr2.70086](https://doi.org/10.1049/itr2.70086).
5. Laroca và cộng sự. **A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector.** IJCNN 2018. [Trang dataset/paper UFPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/).
6. Xu và cộng sự. **Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline.** ECCV 2018. [CCPD repository/paper](https://github.com/detectRecog/CCPD).
7. Jaderberg và cộng sự. **Synthetic Data and Artificial Neural Networks for Natural Scene Text Recognition.** 2014. [Dataset MJSynth chính thức](https://www.robots.ox.ac.uk/~vgg/data/text/).
8. Gupta, A.; Vedaldi, A.; Zisserman, A. **Synthetic Data for Text Localisation in Natural Images.** CVPR 2016. [SynthText chính thức](https://www.robots.ox.ac.uk/~vgg/data/scenetext/).
9. [VNLP nguồn](https://github.com/fict-labs/VNLP); README dẫn bài **Layout-invariant license plate detection and recognition**, MAPR 2022, [DOI](https://doi.org/10.1109/MAPR56351.2022.9924802).
10. Ultralytics: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/), [train/resume](https://docs.ultralytics.com/modes/train/).
11. PyTorch: [bảng phiên bản và CUDA wheels](https://pytorch.org/get-started/previous-versions/), [checkpoint recipe](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html), [AMP code/docs v2.2.1](https://github.com/pytorch/pytorch/blob/v2.2.1/docs/source/amp.rst).
12. Google: [Colab FAQ](https://research.google.com/colaboratory/faq.html), [backend-info](https://github.com/googlecolab/backend-info). NVIDIA: [CUDA minor compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
13. PARSeq implementation đối chiếu: [requirements](https://github.com/baudm/parseq/blob/main/requirements/core.txt), [Makefile](https://github.com/baudm/parseq/blob/main/Makefile), [loader Unicode](https://github.com/baudm/parseq/blob/main/strhub/data/dataset.py), [transform](https://github.com/baudm/parseq/blob/main/strhub/data/module.py), [checkpoint registry](https://github.com/baudm/parseq/blob/main/strhub/models/utils.py), [optimizer/metric](https://github.com/baudm/parseq/blob/main/strhub/models/base.py), [PARSeq model](https://github.com/baudm/parseq/blob/main/strhub/models/parseq/model.py).

Kết quả thực hiện của lượt này là tài liệu nghiên cứu và đề xuất thực nghiệm. `execution-contract.json` vẫn ghi số model training runs bằng 0; không có điểm train, kiểm tương thích Colab hay checkpoint mới được tạo bởi lượt này.
