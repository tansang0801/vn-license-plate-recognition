# Đề xuất xử lý VNLP và archive8 dựa trên bằng chứng QA

Ngày nghiên cứu: **05/10/2026**, Asia/Saigon. Phục vụ TLCN/KLTN; cân bằng detection và OCR.

**Khuyến nghị:** tiếp tục dùng các bản dẫn xuất bất biến hiện hành. Ưu tiên kiểm nhãn còn mơ hồ, hợp đồng loader và việc giữ đủ nội dung biển trước khi thử cải thiện ảnh. Detection giữ frame và ảnh khó có bbox tin cậy; OCR giữ toàn crop, thứ tự hai hàng và chữ Đ. Lợi ích của resize, tỷ trọng generated hoặc augmentation phải được đo bằng đối chứng trên validation.

Lượt này **chỉ nghiên cứu và lập kế hoạch**. Không sửa ảnh, bbox, CSV, nhãn xuất hoặc split; không tạo biến thể dữ liệu, chạy preprocessing hàng loạt, model hay train. Chỉ tạo tài liệu này và kiểm đường dẫn/SHA của sáu file tham chiếu. Không mở thêm ảnh nguồn hoặc ảnh test. Chưa có mAP, recall, CER hoặc accuracy thực nghiệm của dự án.

## 1. Căn cứ, phiên bản và mức độ bằng chứng

### 1.1 Hồ sơ đã đọc

| Hồ sơ | Vai trò và cách sử dụng |
|---|---|
| [Báo cáo chất lượng nguồn 04/10](chat-luong-du-lieu-nguon-2026-10-04/bao-cao-chat-luong-du-lieu-nguon.md), [README](chat-luong-du-lieu-nguon-2026-10-04/README.md), `tong-hop-review.json`, `thong-ke-nguon.json` | Kết quả QA thực tế mới nhất tìm được: thống kê nguồn và 240 ảnh đã xem. Nhận xét ảnh do AI hỗ trợ, chưa có human signoff độc lập. |
| [Nghiên cứu và kế hoạch QA 04/10](dataset-quality-research-and-qa-plan-2026-10-04.md) | Phương pháp, rubric và kế hoạch lấy mẫu; **không** coi các bước/cỡ mẫu/gate đề xuất là kết quả đã thực hiện. |
| [Báo cáo xử lý VNLP](vnlp_data_processing_report.md) | Lịch sử S1–S8, bbox xyxy, phân xử, grouping và split. |
| [Hợp đồng OCR](archive8-ocr-contract.md), [delivery OCR](../artifacts/archive8-ocr-delivery-20261003-v001/REPORT.md) | Chuỗi đầy đủ, NFC, Đ, quarantine, generated chỉ ở train và dữ liệu đã xuất. |
| [Audit xử lý 04/10](../artifacts/dataset-process-audit-20261004-v001/REPORT.md), [chỉ mục hiện hành](../artifacts/dataset-process-audit-20261004-v001/current_dataset_contract.json) | Kết quả kiểm bản dẫn xuất, các khoảng trống và đường dẫn hiệu lực. |
| `...-s8-v7/benchmark/recommended_config.json` | Thiết kế detection đã chọn theo ủy quyền; kế thừa thiết kế này, không lập một benchmark trùng hoặc yêu cầu duyệt lại. |

Quy ước trong tài liệu:

- **[Nguồn đo]**: thống kê toàn nguồn hoặc kết quả quan sát mẫu, ghi rõ mẫu số.
- **[Dẫn xuất]**: validator, quyết định sửa/cách ly, grouping và split đã có.
- **[Chưa xác minh]**: nghi vấn, nội dung chưa đọc chắc, thiếu dữ liệu hoặc thiếu review độc lập.
- **[Đề xuất]**: điều chỉnh của dự án, chưa thực hiện và chưa chứng minh tăng chất lượng model.

120 ảnh mỗi bộ gồm 60 mẫu seeded và 60 mẫu ưu tiên rủi ro. Các tổng quan sát **không** là mẫu ngẫu nhiên đại diện toàn bộ dataset; không chuyển thành tỷ lệ lỗi dân số hoặc khoảng tin cậy. VNLP: 103 train, 12 validation, 5 backlog. OCR: 71 cropped + 49 generated, thuộc 94 nhóm train, 17 nhóm validation, 9 backlog. Sáu generated gắn nhóm validation bị loại khỏi bản xuất; chúng không phải generated evaluation. Mẫu loại toàn nhóm test, kể cả thành viên nguồn chưa được xuất.

### 1.2 Đường dẫn và phiên bản đã xác nhận

Đặt `ID = ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43`.

| Thành phần | Đường dẫn / quy mô hiệu lực |
|---|---|
| Nguồn VNLP | `D:\TLCN\detection`: 37.297 ảnh; không tính subtree `audit` như dữ liệu ảnh mới. |
| Nguồn archive8 | `C:\Users\PC\Downloads\archive (8)`: 6.643 cropped thực đã cắt sẵn + 5.547 generated có sẵn, hai CSV nguồn. |
| Detection hiện hành | `D:/TLCN/derived/vnlp-yolo/<ID>-split-v1`: 37.229 accepted; train/val/test = 29.784/3.723/3.722. 29 quarantine + 39 rejected giải thích 68 nguồn không xuất. |
| Input detection | `benchmark_dataset/data.yaml`, `master_split.csv` dưới root split; ZIP chỉ train/validation. |
| Metadata detection hiệu lực | `D:/TLCN/derived/vnlp-yolo/<ID>-evaluation-metadata-v1`: `evaluation_protocol.json`, `evaluation_slices.csv`, `layout_provenance.csv`. Không lấy bảng layout cũ trong ZIP làm bản hiệu lực. |
| Thiết kế detection đã chọn | `D:/TLCN/derived/vnlp-yolo/<ID>-s8-v7/benchmark/recommended_config.json`; tham chiếu tương đối kế thừa phải resolve theo S8 cha. |
| OCR hiện hành | `D:/Plate-Data-derived/archive8-ocr/20261003-v001`: 10.797 ảnh; train 9.488 = 5.236 thực + 4.252 generated, val 655 thực, test 654 thực. |
| Trạng thái OCR | 244 duplicate_excluded, 9 quarantine, 1.140 synthetic_eval_excluded; ảnh xuất nguyên bytes/kích thước, alphabet 34 ký tự giữ Đ, nhãn còn lại `source_unreviewed`. |

Ngày 05/10 kiểm tồn tại hai root nguồn; SHA-256 của detection `data.yaml`, `master_split.csv`, evaluation protocol hiệu lực, S8 recommended config và OCR `manifest.csv`, `charset.json` đều khớp chỉ mục audit 04/10. Đây là kiểm **sáu tham chiếu**, không phải audit lại toàn dataset. Kết quả decode/hash toàn nguồn và payload dẫn xuất được kế thừa từ hồ sơ 04/10; chưa chạy lại trong lượt nghiên cứu này.

Không chuẩn hóa text lần hai trong loader. Không đọc tên file nguồn để thay bbox YOLO đã sửa. Không nhập lại các nhóm OCR quarantine hoặc generated bị loại. Nếu sau này sửa nhãn/layout, tạo amendment/version mới, giữ bản cũ và kiểm ảnh hưởng tới graph; không đổi membership để cân bằng ký tự hay làm metric đẹp hơn.

## 2. Bảng vấn đề QA và tác động huấn luyện

### 2.1 Detection VNLP

| Vấn đề | Bằng chứng | Phạm vi đã biết / trạng thái | Tác động tới train và đánh giá |
|---|---|---|---|
| D1 — README mô tả sai dạng tọa độ | [Nguồn đo] Tên file dùng xyxy; hiểu xywh làm 32.990/37.297 box không hợp lệ. | Toàn nguồn đã kiểm hình học. [Dẫn xuất] Đã chuyển đúng sang YOLO; không phải 32.990 nhãn YOLO sai. | Loader parse lại theo README sẽ tạo giám sát vị trí sai hàng loạt. |
| D2 — bbox nguồn sai rõ | V061: `one_row/6_3353_1_36C14506_9_134_480_221.jpg`; box nguồn `[9,134,480,221]` cắt ngang biển đang đứng dọc. | 1/120 ảnh xem, được chủ đích chọn vì từng sửa. [Dẫn xuất] Đã sửa thành `[130,70,257,617]`; ảnh nguồn giữ nguyên, không tạo ảnh xoay. | Dùng lại box nguồn sẽ tái nhập lỗi; không cần sửa lại bản hiện hành hoặc xoay tất cả ảnh. |
| D3 — guideline biên bbox chưa thống nhất | V024 `two_rows/4_3189_0_36C28021_229_173_409_256.jpg`; V082 `one_row/5_4140_1_36N3170_178_252_535_323.jpg`: biên sát chữ, bỏ một số mép tấm biển. | 2/120 cần review; **chưa kết luận sai** nếu chưa chốt target tấm biển/vùng chữ/khung đỡ. | Policy lẫn lộn gây nhiễu localization, crop downstream có thể sát chữ. Không mở rộng box tự động. |
| D4 — biển nhỏ, tối/mờ nhưng định vị được | 75/120 khó còn nhận ra vị trí; V085 ROI 28×32 px. Bbox width min 28/P5 43; height min 23/P5 44 px. | Kích thước là hai phân bố riêng, không ghép các phân vị thành một box. Không có cutoff loại ảnh đã kiểm chứng. | Lọc theo OCR readability sẽ làm mất hard detection cases. Kích thước input có thể ảnh hưởng biển nhỏ, cần recall theo slice. |
| D5 — cảnh/biển lặp và nhãn metadata bất đồng | Nguồn có 31 nhóm byte/62 file; 343 nhóm ứng viên gần trùng. | [Dẫn xuất] Graph đầy đủ 37.297 node/20.923 group; giữ 436 near edges và cầu nối qua exclusions. Chưa biết mọi scene/session. | Random split từng ảnh hoặc sinh biến thể trước group dễ leakage; grouping hiện hành đã xử lý các tín hiệu biết được. |
| D6 — layout và completeness chưa đủ xác minh | Mẫu: 36 một hàng + 1 một hàng xoay 90° + 83 hai hàng. Chưa thấy bỏ sót biển thứ hai rõ trong mẫu. | Tên folder không là layout truth. Trong 33.507 train/val, 33.236 layout unknown; val có 15/13 mang giá trị một/hai hàng, chưa đủ signoff độc lập. Mọi ảnh xuất có một box, chưa có negative/multiple-plate benchmark đầy đủ. | Không gọi recall hai hàng đáng tin từ folder, không coi vùng ngoài một box chắc chắn là negative. Giới hạn kết luận về camera thực. |

117/120 chưa thấy sai bbox rõ chỉ mô tả lượt xem; không chứng nhận 117 box đã được review độc lập hoặc mọi box dân số đúng. 37.206 metadata chuỗi `structure_valid_unverified` và 23 `verified` là trạng thái **chuỗi biển**, không phải thống kê bbox.

### 2.2 OCR archive8

| Vấn đề | Bằng chứng | Phạm vi đã biết / trạng thái | Tác động tới train và đánh giá |
|---|---|---|---|
| O1 — transcript nguồn sai rõ | `car_352`: 30A31588 so với ảnh 30A34588; `car_390`: BOE90955 so với 30E90955; `car_522`: 80G31553 so với 30G31553. | 3/71 cropped trong mẫu, đều backlog đã biết. [Dẫn xuất] Đã quarantine nhóm, chưa sửa CSV hoặc nhận lại. Hai conflict byte/pixel pairs là car338/352 và car522/553, không cộng thành bốn cặp lỗi. | Preprocessing không sửa giám sát ký tự. Nhập lại nguồn bỏ qua disposition sẽ train trên nhãn sai. |
| O2 — ký tự mơ hồ và crop thiếu chi tiết | 42/71 chưa đọc chắc toàn chuỗi, gồm 25 ca nhỏ chủ đích. `type2_372`: raw `57 082IL`, I/1 còn mơ hồ; O070 `type3_241` chỉ 9×6 px. | [Nguồn đo] 203/6.643 cropped có cạnh dài ≤20 px; 343 cao ≤12 px. Đây là mô tả, không là ngưỡng cách ly. Type2_372 và render liên quan đã quarantine; 42 ca không đồng nghĩa 42 nhãn sai hoặc 42 ca đã cách ly. | Upsize không phục hồi chi tiết đã mất. Cần phân xử trước quyết định supervised full-string; giữ ảnh khó nhưng nhãn đọc chắc. |
| O3 — một/hai hàng và ký tự sát mép | Mẫu 120: 32 một hàng, 63 hai hàng, 25 chưa xác minh. Có crop đọc khớp theo thứ tự trên→dưới. | Dataset có một transcript/crop; chưa có box ký tự hoặc row boundaries. Không có frame cha để kết luận mọi crop đã giữ đủ biển. `Type` chưa rõ nghĩa. | Crop giữa ảnh, ép cao quá thấp hoặc decoder chỉ đọc một dòng có thể bỏ hàng/ký tự. Không suy Type/aspect ratio thành layout truth. |
| O4 — Đ, chữ hiếm và chữ nguồn chưa đúng | Nguồn Đ 199 cropped +199 generated; J 2+2 lượt ký tự, I 1+1, O 1+0, W 0. | Lượt ký tự không là cảnh độc lập. Bản xuất 34 chữ, giữ Đ; I/O không xuất do nhóm vấn đề. J không có val/test. | Tokenizer/glyph sai làm mất Đ; oversampling ít group dễ học thuộc. Không khẳng định khả năng J bằng metric không có J. |
| O5 — generated sạch hơn và lặp template | 49/49 mẫu render khớp CSV, một render có crop I/1 chưa chắc. Quan sát font/nền đơn giản lặp; nguồn generated median width 177/height 90, cropped 46/31 px. | Chỉ xác nhận sample render, không toàn bộ generated; phân vị rộng/cao riêng. Generated từ CSV không là reviewer độc lập của crop thật. | Synthetic có thể bổ sung hình dạng chữ nhưng lệch phân bố chi tiết; phải so real-only/real+generated bằng real validation. |
| O6 — duplicate/lineage và input format | Nguồn 253 byte buckets, 256 pixel buckets; generated PNG dù tên .jpg. | [Dẫn xuất] Graph toàn nguồn giữ exclusions làm cầu nối, 6.142 group; generated chỉ train, ảnh xuất đúng .jpg/.png. Chưa biết hết scene/session. | Trộn derivatives qua split hoặc tin extension nguồn có thể gây leakage/lỗi loader. Không cần đổi codec/copy lại ảnh đã xuất đúng. |

26/71 cropped được đối chiếu khớp; 42 chưa chắc và 3 sai rõ là ba nhóm khác nhau. Validator PASS chứng minh bản xuất đúng CSV/hợp đồng đã khóa, không chứng minh mọi CSV đúng nội dung ảnh. Cropped là ảnh thực **đã cắt sẵn**, không gọi là camera raw chưa xử lý.

### 2.3 Khoảng trống cần xử lý trước kết luận mạnh

Chưa có review người độc lập cho QA mẫu mới, audit ngữ nghĩa toàn nhãn, lỗi model theo layout, phép đo lợi ích preprocessing hoặc corner/row annotations. Loader/evaluator detection và runtime A100 chưa kiểm; metadata amendment chưa tự được tích hợp. OCR chưa chốt model hỗ trợ đọc cả hai hàng. Chưa có bộ paired full-frame+bbox+transcript để đánh giá detection→crop→OCR; chưa xác minh nguồn/license archive8 và nghĩa Type.

Sáu chuỗi chung giữa hai dataset đều train/train theo audit là kiểm **chuỗi**, chưa chứng minh scene independence. Không thêm dữ liệu/split mới để lấp các khoảng trống này trong lượt nghiên cứu.

## 3. Nghiên cứu theo vấn đề: chín nguồn gốc

Áp dụng **search-first** để tìm phương pháp/code có sẵn; **iterative-retrieval** qua ba vòng: (1) lấy vấn đề từ QA và truy vấn rộng bbox errors, plate multiline, padding, synthetic, duplicates; (2) đọc phần liên quan trong toàn văn và tài liệu chính thức, kiểm repo; (3) thu hẹp vào điều kiện Việt Nam/Đ/hai hàng, phiên bản S8, nhãn sẵn có và giới hạn nhân quả. Có researcher phụ trách ba bài OCR theo workflow của search-first; kết quả được đối chiếu với hồ sơ dự án.

Truy vấn tiêu biểu: `ObjectLab 2309.00832`, `license plate layout independent 1909.01754`, `scene text recognition comparisons 1904.01906`, `automatic rectification 1603.03915`, `synthetic scene text 1406.2227`, `license plate near duplicates 2304.04653`, `Ultralytics LetterBox v8.3.241`, `Albumentations bbox min_visibility`.

Kênh đã dùng: hồ sơ repo bằng rg, web, bài gốc, official docs, author repositories. Không khảo sát npm/PyPI hoặc cài package vì không triển khai phần mềm. Loại bài/blog tổng quát không gắn vấn đề QA; không chọn super-resolution hay tăng cường tương phản làm mặc định. Cả bảy bài khoa học có toàn văn và đã kiểm phần phương pháp/kết quả liên quan; hai nguồn kỹ thuật đọc được docs/code. **Không có nguồn cuối chỉ đọc abstract.** Việc đọc không phải tái lập thực nghiệm bài gốc.

### 3.1 Bảng phương pháp và bằng chứng

Các số trong bảng là **kết quả bài gốc**, không phải kết quả VNLP/archive8. Cột áp dụng là đề xuất của dự án.

| ID — bài/tài liệu, tác giả, năm, nơi công bố | Phương pháp thực sự và bằng chứng | Dữ liệu cần; áp dụng theo QA; chi phí/rủi ro; điều cần thử |
|---|---|---|
| **R1** — U. Tkachenko, A. Thyagarajan, J. Mueller, 2023, *ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data*, ICML Workshop on Data-centric Machine Learning Research. [Toàn văn](https://arxiv.org/html/2309.00832v1). | Dùng prediction ngoài mẫu xếp hạng box thiếu, lệch, sai class để review. COCO-full P@100: 0,71/0,57 với hai detector, so 0,22/0,17 khi xếp bằng per-image mAP; đo tìm lỗi, không phải mức tăng mAP sau sửa. | VNLP D2/D3/D6: dùng taxonomy để review trước train; scoring cần bbox/class + out-of-sample predictions, chưa có. [Code benchmark](https://github.com/cleanlab/object-detection-benchmarks), [cleanlab](https://github.com/cleanlab/cleanlab). Review thủ công chi phí thấp–vừa; 5-fold training cao. Detector một class hạn chế nhánh swap; model bỏ sót ảnh khó không chứng minh nhãn sai. Scoring để sau, cần đo precision queue bằng người, không tự sửa. |
| **R2** — Ultralytics contributors, *LetterBox*, tài liệu/code chính thức, không có năm xuất bản riêng; truy cập 2026. [Docs](https://docs.ultralytics.com/reference/data/augment/#ultralytics.data.augment.LetterBox), [code v8.3.241](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/data/augment.py). | Resize cùng hệ số hai trục, thêm padding và cập nhật bbox. Đây là đặc tả triển khai; không là bằng chứng letterbox luôn thắng resize trực tiếp. | VNLP D1/D4: full frame+bbox, dùng implementation đã pin trong S8. Chi phí thấp runtime, input lớn tốn VRAM/time; offline tốn storage. Rủi ro double resize, sai padding/box. Kiểm affine/overlay/inverse và so mAP/recall theo thiết kế S8. Docs mới không thay tagged code của dự án. |
| **R3** — Albumentations contributors, *Bounding Box Augmentation for Object Detection*, official docs, không có năm riêng; truy cập 2026. [Docs](https://albumentations.ai/docs/3-basic-usage/bounding-boxes-augmentations/), [repo](https://github.com/albumentations-team/albumentations). | Spatial transforms cập nhật box/class đồng bộ; bbox-safe crops bảo vệ box, còn min_area/min_visibility có thể loại box. Tài liệu API, không có ablation lợi ích riêng cho VNLP. | D3/D4: có bbox và guideline mới cân nhắc crop/rotation train-only sau S8. Không bắt buộc thêm dependency; pin API tương thích khi triển khai. Chi phí thấp–vừa, nhưng crop đổi phân bố; loại box trong khi biển còn thấy gây supervision sai. Overlay, accounting box trước/sau và controlled validation; không dùng visibility threshold làm ngưỡng chất lượng OCR. |
| **R4** — J. Baek, G. Kim, J. Lee, S. Park, D. Han, S. Yun, S. J. Oh, H. Lee, 2019, *What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis*, ICCV, 4715–4723. [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Baek_What_Is_Wrong_With_Scene_Text_Recognition_Model_Comparisons_Dataset_ICCV_2019_paper.html), [PDF](https://arxiv.org/pdf/1904.01906). | So 24 cấu hình dưới điều kiện chung. Model tốt nhất: MJSynth 80,0%, SynthText 75,6%, cả hai 84,1% trên benchmark word thật; chưa là ablation padding hoặc chứng minh generated archive8 có lợi. | O3/O5: crop+transcript, thử hình học và nguồn train riêng. [Author code](https://github.com/clovaai/deep-text-recognition-benchmark), [loader](https://raw.githubusercontent.com/clovaai/deep-text-recognition-benchmark/master/dataset.py). Chi phí adapter thấp–vừa; training riêng. `--PAD` vẫn ép ngang crop vượt width cap; defaults grayscale/lowercase/filter chữ không phù hợp Đ. Không copy mặc định; kiểm alphabet, đủ hai hàng, metric và matched train budget. |
| **R5** — R. Laroca, L. A. Zanlorensi, G. R. Gonçalves, E. Todt, W. R. Schwartz, D. Menotti, 2021 (preprint 2019), *An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO detector*, IET Intelligent Transport Systems 15, 483–503, DOI 10.1049/itr2.12030. [PDF v4](https://arxiv.org/pdf/1909.01754v4). | Pipeline vehicle→plate/layout→character detection; sắp chữ theo layout/toạ độ. Trung bình tám dataset: 96,9±1,0% so 94,8±1,4% khi layout undefined và bỏ rules. So sánh gộp, không tách lợi ích padding. | O3/O4: ý tưởng kiểm row order hữu ích; tái lập cần character boxes/class, vehicle/layout labels archive8 chưa có. [Author resources](https://web.inf.ufpr.br/vri/publications/layout-independent-alpr/); chưa xác minh license/code chạy đầy đủ. Chi phí cao nếu thêm nhãn. Bài gộp O/0, không có Đ; không nhập rules nước khác để sửa nhãn Việt Nam. Chưa chọn pipeline này cho vòng tối thiểu. |
| **R6** — M. Jaderberg, K. Simonyan, A. Vedaldi, A. Zisserman, 2014, *Synthetic Data and Artificial Neural Networks for Natural Scene Text Recognition*, NIPS Workshop on Deep Learning. [Trang tác giả](https://www.robots.ox.ac.uk/~vgg/publications/2014/Jaderberg14c/), [PDF](https://arxiv.org/pdf/1406.2227). | Render font/màu/biến dạng/nền/noise; Figure 3 thêm natural-image blending tăng 6,2 điểm phần trăm trên SVT trong thiết lập DICT-SVT-Full. Bằng chứng diversity trong ngữ cảnh từ tiếng Anh. | O4/O5: muốn tạo thêm cần transcript train đáng tin, font Đ, row layout và renderer. [Author data](https://www.robots.ox.ac.uk/~vgg/data/text/); chưa xác minh generator code/license. Dùng generated sẵn trước: chi phí thấp; engine mới vừa–cao. Rủi ro glyph/font/lineage/domain gap. Thử real+generated trước rồi mới thử diversity mới; không áp dictionary/32×100/grayscale của bài làm default. |
| **R7** — B. Shi, X. Wang, P. Lyu, C. Yao, X. Bai, 2016, *Robust Scene Text Recognition with Automatic Rectification*, CVPR, 4168–4176. [PDF](https://arxiv.org/pdf/1603.03915). | RARE học fiducial points và TPS trong STN, dùng loss transcript; không cần nhãn điểm. IIIT5K không lexicon: RARE 81,9% so SRN-only 79,7% (Table 1). Đây là learned module, không phải CLAHE/homography thủ công. | O3: chỉ mở khi review xác nhận biến dạng gây khó đọc. Tăng độ phức tạp model và compute; không còn phép so preprocessing đơn thuần giữ nguyên architecture. [Repo tác giả hiện chuyển sang ASTER](https://github.com/bgshih/aster), không gọi là bản RARE Torch7 nguyên gốc đã tái lập. Rủi ro warp mất nét/ghép hai hàng; cần protocol riêng, chưa thử ở vòng tối thiểu. |
| **R8** — D. Hendrycks, T. Dietterich, 2019, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR. [PDF](https://arxiv.org/pdf/1903.12261), [author code](https://github.com/hendrycks/robustness). | ImageNet-C đánh giá classifier với 15 corruption×5 mức. Cho thấy cần đo robustness theo dạng suy giảm; không chứng minh blur/brightness augmentation cải thiện plate OCR hoặc đặt cutoff ảnh nguồn. | D4/O2/O5: dùng để đặt tên slice blur/lighting/compression và thiết kế train perturbations có điều kiện. Chi phí thấp–vừa; tác động glyph lớn ở tiny crop. Severity phải calibration trên train ảnh thật; chỉ một họ perturbation mỗi trial. Không train trên bộ corruption evaluation của bài. |
| **R9** — R. Laroca, V. Estevam, A. S. Britto Jr., R. Minetto, D. Menotti, 2023, *Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition*, IJCNN, DOI 10.1109/IJCNN54540.2023.10191584. [PDF](https://arxiv.org/pdf/2304.04653), [supplement tác giả](https://raysonlaroca.github.io/supp/lpr-train-on-test/). | Sáu recognizer, AOLP/CCPD; fair split không near duplicates làm trung bình CCPD 80,3→77,6%; ranking AOLP-B thay đổi. Bằng chứng leakage làm lệch đánh giá, không phải phương pháp tăng score. | D5/O6: giữ group trước mọi variants; needs bytes/pixels/text/lineage và review. Tái dùng graph đã có, chi phí bổ sung thấp; scene discovery mới có công review. Cùng text không chắc cùng cảnh; graph có thể gộp rộng hoặc thiếu liên hệ. Không chia lại để tái lập fair splits của bài; kiểm lineage variants trong cùng group khi thực thi. |

Mức chi phí là ước lượng tương đối cho dự án, chưa đo reviewer-hours hoặc runtime mới. Repo là điểm bắt đầu đọc implementation; chưa cài, chạy hoặc kiểm tương thích môi trường. Giấy phép code không thay quyền dùng/phát hành lại dữ liệu nguồn.

**Ba nguồn nên đọc trước:**

1. **R5 Laroca 2021, §3.3 và Table 9:** gần bài toán biển số/hai hàng nhất; đọc đồng thời yêu cầu character boxes và giới hạn rules.
2. **R4 Baek 2019, §4.1–4.2 và `AlignCollate`:** cách so phương án công bằng, tách nguồn train và kiểm preprocessing trong code.
3. **R9 Laroca 2023, §III và Tables I–III:** lý do giữ group/lineage trước variants để kết quả thực nghiệm đáng tin.

Sau đó đọc R2 trước viết loader detection và R6 trước cân nhắc renderer mới. Khuyến nghị đọc có chọn lọc các phần trên; không cần tái lập toàn bộ hệ thống trong các bài.

## 4. Ánh xạ QA → hành động cụ thể

Ưu tiên **P0**: hợp đồng/nhãn cần đóng trước train; **P1**: vòng đối chứng đầu tiên; **P2**: có điều kiện hoặc vòng sau. Đây là ưu tiên dự án, không là chuẩn khoa học.

### 4.1 Detection

| QA → tham khảo | Đề xuất cụ thể / loại hành động | Điều kiện áp dụng hoặc giữ nguyên | Kiểm chứng | Ưu tiên |
|---|---|---|---|---|
| D1/D2 → R1/R2 | **Làm sạch/hợp đồng:** nạp nhãn YOLO hiện hành, kiểm V061 dùng corrected box; không parse lại bbox từ tên nguồn. | Đã xử lý: giữ nguyên ảnh, quyết định S3/S4 và split. Không mở job sửa lại. | Version/SHA, inverse về pixel theo manifest, overlay V061 train fixture khi thực thi. | P0 |
| D3 → R1 | **Review nhãn:** chốt bbox target và policy visible/truncated; phân xử V024/V082 trước mọi proposal mở rộng mép. | Chỉ sửa khi ảnh + guideline đủ chứng cứ. Nếu box đúng target, giữ nguyên. | Lưu hai box độc lập, reason, provenance; amendment nếu cần. | P0 |
| D4 → R2 | **Input:** full-frame runtime letterbox A640 làm baseline tham chiếu; so kích thước/resize theo S8. | Giữ ảnh khó có box tin cậy; không threshold/sharpen để đọc chữ. Không resize lại trên đĩa trước loader. | Bbox transform/inverse, mAP50–95, small recall, time/VRAM; cohort/slice cố định. | P1, kế thừa S8 |
| D4 → R3/R8 | **Train augmentation:** vòng sau mới thử một yếu tố ánh sáng hoặc geometry nhẹ, có cập nhật box. | S8 đã dùng brightness jitter nhẹ và tắt geometry/composite. Không chèn thêm vào benchmark đó. Nếu không có bằng chứng cải thiện, giữ cấu hình. | Overlay và số target trước/sau; không drop box khi biển còn hiện mà policy yêu cầu gán; matched validation. | P2 |
| D5 → R9 | **Group:** mọi crop/offline letterbox/augmentation variant kế thừa parent ID/group/split. | Group hiện hành giữ nguyên. Generated/transforms không tạo một scene độc lập. | Allowlist train/val, variant→parent mapping, không edge đã biết cắt split. | P0 |
| D6 → R1/R5 | **Metadata:** xác minh layout trên train/val, dùng amendment hiệu lực; review full frame để kiểm annotation completeness. | Không lấy tên folder làm truth. Không thêm negatives/biển thứ hai giả trong source hiện hành. | Layout provenance, counts group/unknown; slice thiếu support chỉ mô tả. | P0 cho scope; coverage mới P2 |

### 4.2 OCR

| QA → tham khảo | Đề xuất cụ thể / loại hành động | Điều kiện áp dụng hoặc giữ nguyên | Kiểm chứng | Ưu tiên |
|---|---|---|---|---|
| O1/O2 → R4; taxonomy R1 chỉ hỗ trợ nguyên tắc review | **Làm sạch nhãn:** giữ quarantine hiện hành; review mù các crop unresolved. Ca sửa được phải adjudicate theo ảnh, giữ raw label. | Không auto B→3/O→0/I→1 bằng format, không lấy generated làm đáp án ảnh thật. Ca vẫn không đọc được giữ unresolved; nếu cần loại khỏi supervised phải có disposition/version. | Transcript reviewer/source, vị trí bất đồng, full-string evidence; replay graph nếu sửa text/group. | P0 |
| O3 → R4/R5 | **Input:** giữ toàn crop RGB; thử fit-and-pad giữ tỷ lệ ở cả hai trục trên canvas chung với resize trực tiếp. Không center-crop hoặc cắt hàng dưới. | Chưa có frame cha nên không nới crop để lấy lại chữ ngoài ảnh. Padding chỉ thêm canvas; native crop đủ nội dung là điều kiện. | Native→input montage, đủ ký tự/hai hàng/Đ; validation exact/CER theo layout verified. | P1 |
| O3 → R5 | **Hai hàng:** baseline đọc toàn crop theo trên trái→phải rồi dưới trái→phải. Không flatten bằng cắt giữa ảnh. | Model phải đọc 2D/đa hàng đã được kiểm bằng fixtures. Row split chỉ nghiên cứu vòng sau khi có ranh giới hàng đáng tin và transcript từng hàng. | Fixture ví dụ 29A / 095.86 → 29A09586; không row interleave; báo lỗi hàng riêng. | P0 contract; row split P2 |
| O2 → R4/R8 | **Chất lượng thấp:** giữ crop khó nhưng nhãn chắc; không auto loại theo pixel/blur. Upsize để đáp ứng tensor, ghi rõ nội suy. | Không khẳng định chi tiết đã hồi phục. Crop không đủ truth cần review/cách ly riêng; không chọn lọc validation theo lỗi model. | Readability/label status, accounting dispositions và coverage; exact/CER tiny slice nếu reference đủ. | P0/P1 |
| O4 → R4/R5/R6 | **Ký tự:** giữ alphabet Đ riêng D; kiểm encoder/decoder round-trip. Sampling rare ở train hoặc sinh mới chỉ sau review các group hiếm. | Đ199+199 không là 398 cảnh; J không có eval nên chỉ báo support. Không thêm I/O/W vào target vì render tạo được. | Unicode U+0110, glyph stroke, confusion Đ/D; group frequency/unique transcripts, không chỉ char counts. | P0 glyph; sampling P2 |
| O5 → R4/R6 | **Nguồn train:** so cropped-only với cropped+generated hiện hành trước tạo renderer mới. | Generated chỉ từ train groups hợp lệ; không đưa 1.140 synthetic eval exclusions trở lại. Bắt đầu tỷ lệ batch 80% real/20% generated đề xuất, chưa là tối ưu. | Same steps/model/geometry; real-only val; source counts và layout/Đ error analysis. | P1 |
| O5/O2 → R6/R8 | **Train augmentation:** thử riêng brightness nhẹ trước; blur/compression/rotation chỉ nếu mức thật đủ rõ và biến thể không đổi transcript. | Đối với crop rất nhỏ ưu tiên identity. Nếu mất stroke Đ, edge char, cả hàng hoặc đổi glyph phải bỏ biến thể, không giữ nhãn cũ. Không mặc định horizontal flip/MixUp/CutMix/erasing. | Calibration trên train, config/seed; visual validity rồi mới matched model trial. | P2 |
| O3 → R7 | **Rectification:** chưa chọn làm mặc định; giữ crop nghiêng đọc chắc. | O005 nghiêng vẫn đọc được không chứng minh cần warp. Homography cần bốn góc đáng tin, không suy từ axis-aligned bbox. TPS học là model change riêng, cần đủ verified cases hai hàng. | Kiểm mất chữ/row, đối chứng trên cohort fixed; kiến trúc TPS cần protocol riêng. | P2, chưa đủ căn cứ |
| O6 → R9 | **Input/group:** decode export đúng format, dùng graph/membership hiện hành trước tạo variants. | Không transcode PNG→JPEG hoặc copy lại bản đã đúng chỉ để đồng nhất extension. | Manifest→TSV→actual decoder; variant parent/group; evaluation chỉ real. | P0 |

### 4.3 Ba tầng hành động và những phần giữ nguyên

**Làm sạch/sửa nhãn** quyết định đáp án và disposition, có evidence/version; không làm ảnh rõ hơn để che transcript sai. **Preprocessing đầu vào** là phép biến đổi xác định lúc nạp, áp dụng nhất quán train/val của từng arm; không đổi đáp án. **Augmentation** là ngẫu nhiên chỉ ở train, tạo biến thiên giữ ý nghĩa nhãn và cùng group.

Giữ nguyên bytes nguồn, bản đã xuất, membership và sealed test; giữ màu trong baseline; giữ ảnh khó có nhãn đáng tin. Không mặc định grayscale, threshold, sharpen, CLAHE, super-resolution hoặc chỉnh phối cảnh. Nếu về sau có slice với nguyên nhân cụ thể và reference chắc, mới thử **một** phép xử lý cùng identity; không trộn một chuỗi nhiều phép rồi gán toàn bộ lợi ích cho từng thành phần.

Crop/padding trong pipeline detection→OCR tương lai khác với archive8 crop đã có: nếu có full frame và box đáng tin, có thể đề xuất margin 0% so 5% mỗi phía trên train/val paired data, clamp biên và lưu thiếu context. Đây là thử nghiệm tương lai, chưa có dữ liệu paired đủ để chạy và không là lệnh mở rộng mọi bbox detection. Nới bằng pixel nền bên trong frame có thể lấy thêm mép; padding ngoài crop hiện tại không lấy lại chữ bị mất.

## 5. /plan quy trình riêng cho từng bộ

Các bước bên dưới là **kế hoạch lượt thực thi sau**, chưa được đánh dấu hoàn thành bởi báo cáo này.

### 5.1 Detection VNLP

1. **Cần hoàn tất trước train:** dùng contract/version hiệu lực; chốt guideline biên/completeness, nối observations đã có với ID; đóng các lỗi rõ chưa có disposition trong dữ liệu sử dụng. Kiểm V061 đã sửa thay vì sửa lại. Review V024/V082 và metadata layout có điều kiện; không gọi đó là lỗi đã xác minh.
2. **Cần hoàn tất trước benchmark:** resolve S8 cha và metadata amendment, thực hiện adapter full-source decode→transform một lần; RGB và chia 255 đúng một lần, xử lý EXIF theo source pixel frame đã khóa. Không bật auto-rotation ảnh rồi để bbox nguyên.
3. **Kiểm hợp lệ:** fixture bất đối xứng, box chạm biên, biển nhỏ/đứng dọc; kiểm shape/stride, box/class và inverse về source. Overlay trước/sau, không silent clipping. Geometry pass chỉ xác nhận đúng phép biến đổi, chưa xác nhận model tốt hơn.
4. **Phương pháp cần đối chứng:** chạy B1/B2 S8 sau readiness/resource preflight, cùng train/val IDs, initialization, model và evaluator. Không thêm một job “resize toàn bộ” song song.
5. **Áp dụng sau xác minh:** nếu policy và review chứng minh box cần sửa, xuất amendment/derived version mới, cập nhật metrics/provenance/graph liên quan. Nếu cần crop cho OCR downstream, lập paired cohort riêng.
6. **Giữ nguyên:** ảnh gốc, lớp plate, split/groups/test, hard cases tin cậy, protocol augmentation S8. Geometry augmentation/camera coverage mới để vòng sau.

Tái dùng validators/manifests và các fixture kế hoạch hiện có; không viết một pipeline xuất YOLO thứ hai. Mẫu nguồn 120 vừa rồi chưa hoàn thành kế hoạch QA xác suất F1/F2 hoặc census review của tài liệu 04/10. Chọn mức review phù hợp pilot và ghi claim limits; không bắt buộc human-verify toàn train để bắt đầu một pilot được mô tả đúng phạm vi.

Hợp đồng hình học khi thực thi: với letterbox, lưu hệ số `r`, padding trái `px`, trên `py` từ implementation đã pin; mỗi góc bbox dùng `x'=r*x+px`, `y'=r*y+py`, inverse trừ padding rồi chia `r`. Direct resize lưu riêng `sx=Wt/W`, `sy=Ht/H`. Dùng chính rounding/padding của thư viện, không tính lại bằng một affine gần đúng khác; chuẩn hóa box theo tensor dimensions sau transform. Rotation/perspective tương lai phải map mọi góc, tính box bao theo policy và kiểm visibility, không chỉ di chuyển tâm box.

### 5.2 OCR archive8

1. **Cần hoàn tất trước train:** giữ quarantine/duplicate exclusions; review train/val unresolved theo rubric đủ thông tin và đối chiếu transcript. Ưu tiên known conflicts, two-row order và glyph Đ; kiểm toàn train occurrences J theo group. Lập cohort/disposition cố định trước so model.
2. **Phương pháp sau xác minh:** chỉ sửa transcript bằng evidence, lưu raw→proposed→adjudicated và reviewer. Sửa text có thể thay group nên replay graph/version; không tự nhận backlog lại vào train/val cũ. Không suy nhận dạng từ Type/format biển.
3. **Hợp đồng input/model:** full crop RGB, NFC target hiện hành không lowercase; charset Đ round-trip; đủ max label length, BOS/EOS hoặc CTC blank đúng. Không silently drop samples/chars. Chốt recognizer đọc toàn crop hai hàng trước ablation; dataset hiện chưa có model đã chọn.
4. **Preprocessing tối thiểu:** fit toàn ảnh vào canvas bằng `s=min(Wt/W,Ht/H)`, resize một lần và pad phần còn lại; không cap width bằng cách ép riêng trục. Canvas thử ban đầu **H=64, W=192**, RGB, bilinear, padding 114, vị trí giữa; đều là lựa chọn pilot đề xuất, chưa tối ưu. Kiểm cả cực trị aspect/label length trên train và khả năng model hỗ trợ shape; nếu không đạt, sửa common config trước scored runs, không sửa riêng arm.
5. **Phương pháp cần đối chứng:** giữ crop cohort, model, tokenizer và budget; so geometry một lần rồi so nguồn real/generated ở geometry baseline. Train-only augmentation để trial sau nếu có signal cần.
6. **Giữ nguyên:** source/exports, real validation/test, graph và các mẫu khó đọc chắc. Không recrop archive8 khi thiếu frame cha, không flatten hai hàng bằng heuristic, không sinh thêm để che thiếu Đ/J real evaluation.

Reviewer có thể phóng crop để xem nhưng phải ghi nội suy chỉ là hiển thị; không biến hình phóng thành nguồn chứng cứ mới. Unresolved không là “đúng”, cũng không tự là “sai”. Nếu ảnh không có full-string truth đáng tin, đưa vào queue và quyết định phạm vi supervised riêng; báo số/loại bị cách ly, không tạo nhãn đoán hoặc âm thầm bỏ ca khó khỏi validation. Với validation chính thức 655 crop thực, census review theo kế hoạch cũ là công việc khả thi nhưng **chưa thực hiện**.

## 6. Kế hoạch thí nghiệm tối thiểu và tiêu chí chọn

### 6.1 Nguyên tắc chung

Khóa annotation/cohort, group membership, normalization, model/weights/architecture, optimizer/schedule, seeds, batch và budget trước scored runs. Thay **một yếu tố mỗi phép so**; dùng validation chọn phương án, test giữ sealed. So ảnh thật và generated bằng budget optimizer steps/số ảnh đã nạp, không “cùng epochs” trên hai tập khác kích thước. Nếu đổi nhãn giữa runs, chạy lại tất cả arms liên quan trên cùng annotation version, không ghép metric cũ/mới.

Không chọn trực quan làm bằng chứng tăng accuracy. Transform pass gồm đủ ký tự/box/màu đúng và source untouched; model quality pass đòi matched validation metrics. Ghi runtime/code/config hashes, disposition accounting và các trial không hoàn thành. Không tiếp tục tuning tùy ý trên validation rồi gọi CI sau selection là xác nhận độc lập.

### 6.2 Detection: kế thừa hai câu hỏi S8, không thêm chiến dịch

| Phép so đã chọn | Arms | Điều cô lập / lưu ý |
|---|---|---|
| **B1 — hình học/pipeline** | A640 runtime letterbox; D640 resize trực tiếp; O640 offline letterbox PNG lossless | Cùng 640, full frame/bbox. O640 so cả pipeline encode/decode/storage, không là pure interpolation study. Runtime/offline decoded pixels phải bằng nhau trước photometric aug; tránh loader resize lần hai. |
| **B2 — input size** | A512, A640, A768 runtime letterbox | Chỉ size thay đổi. Không đổi model/batch/augmentation theo arm; theo dõi small recall và chi phí. |

Baseline A640 là **reference có preprocessing tối thiểu của protocol**, không phải model đã thắng. Cấu hình đã chọn YOLO11s, Ultralytics **8.3.241**, batch 32; brightness `hsv_v=0.2`, geometry/composites/flip/mosaic/mixup/cutmix tắt để cô lập B1/B2. Không tự đổi thành zero-augmentation baseline hoặc dùng defaults mới của thư viện.

Thiết kế hiện hành: screening năm arms ×5 epochs, seed 20260923; confirmation chỉ A640 và một challenger ×15 epochs ×2 paired seeds 20260924/25 từ fresh initialization. Pilot-to-confirmation không resume checkpoint. Tổng đã duyệt **4 A100 GPU-hours**, gồm setup/idle/validation/failures; preflight đo khả thi. Không thêm một vòng preprocessing vào budget đó; thiếu thời gian thì báo incomplete, không cắt epoch riêng arm chậm. Lặp tùy chọn chỉ theo trigger/budget S8.

Đo mAP50–95 và recall source-coordinate; small slice dùng quartile source-relative area đã khóa trong metadata, không định nghĩa lại theo arm. Recall conf 0,25/matching IoU 0,5, NMS IoU 0,7 là ba tham số khác nhau. Báo group/GT/image support và slice unknown; S8 yêu cầu tối thiểu 20 group cho inference của slice, đây là policy dự án. Layout chưa đủ người xác minh không thành guardrail “đã chứng minh cả hai hàng”.

Tiêu chí **đã chọn trong S8**, không đề xuất lại: 2.000 paired group bootstrap draws, CI95%; practical margins mAP ±0,005, small recall ±0,01, supported-slice recall loss 0,02. Promote chỉ khi lower CI của mAP hoặc small recall dương, metric còn lại và slice có support không vượt loss margin; disagreement seeds chưa giải quyết thì không promote. Equivalent phải cả CI trong margins rồi xét p95 load/VRAM; không chỉ so CI chồng nhau. CIs sau screening trên cùng val là exploratory/conditional. Chi tiết quyết định ưu tiên file recommended_config đã kiểm SHA.

### 6.3 OCR: ba arms đầu, hai phép so một yếu tố

Đây là thiết kế **mới đề xuất**, không nằm trong ngân sách detection S8 và chưa có kết quả/budget GPU đã đo.

| Arm | Nguồn train và input | So sánh / giả thuyết |
|---|---|---|
| **O-A baseline** | Cropped train hiện hành sau disposition cố định; whole crop RGB fit-and-pad 64×192; không augmentation ngẫu nhiên | Tham chiếu tối thiểu giữ tỷ lệ, đủ một/hai hàng; chưa khẳng định tối ưu. |
| **O-B geometry** | Cùng real cohort, resize trực tiếp toàn crop đến 64×192; mọi thứ khác như O-A | O-B vs O-A chỉ đổi geometry. Cả hai không cắt ảnh; đo tác động méo chữ/chiều cao hàng, không mặc định pad thắng. |
| **O-C nguồn train** | Geometry như O-A; batch 80% cropped +20% generated hợp lệ trong train version hiện hành | O-C vs O-A chỉ đổi nguồn sampling. Tỷ lệ 20% là candidate thấp để thử, không tỷ lệ nguồn tự nhiên hoặc kết quả tối ưu. |

Số real train tối đa 5.236 và generated tối đa 4.252 theo version; nếu QA tạo amendment/disposition mới, khóa counts mới và dùng cùng cohort real trong A/B/C. Không dùng raw generated thuộc val/test group. Không thay bố cục input giữa real/generated. Sampling trong nguồn giữ cơ chế chung; chưa thêm rare-char weighting vào O-C.

Proposal pilot: cùng model đọc đa hàng, random initialization/pretrained hash, tokenizer, batch **32**, **5.000 optimizer steps/arm**, cuối run fixed checkpoint, hai paired seeds **20261005/20261006**; cùng schedule và validation cadence. Preflight chung kiểm feasibility/memory trước khi khóa scored protocol; nếu không khả thi giảm steps/batch **cho tất cả arms trước chạy**, không giảm riêng arm. Đây là budget đề xuất, không đảm bảo đủ hội tụ; pilot cho tín hiệu, chưa chứng minh tối ưu cuối. Với batch 32, O-C dùng 26 real +6 generated (81,25/18,75% thực tế), ghi tỷ lệ thật. Bằng optimizer steps là compute opportunity chung, **không** bằng số real exposures; O-C thay một phần real draws bằng synthetic. Báo exposures từng nguồn, các epochs tương đương và throughput; không kết luận “tăng đa dạng thuần túy” mà bỏ qua thay đổi này.

Nếu cần giữ số real exposures để chẩn đoán, đó là thí nghiệm bổ sung khác budget, không trộn vào vòng core. Ba arms×hai seeds là sáu runs; có thể screening một seed trước, nhưng không gọi kết quả một seed là confirmation. Budget OCR phải đo/chốt riêng khi thực thi; report này không đặt hàng GPU hoặc khởi chạy train.

Vòng sau **chỉ chọn một** candidate khi core còn câu hỏi: tăng canvas đồng tỷ lệ 64×192→128×384 (same geometry, nhằm giữ nhiều feature-row pixels), hoặc brightness nhẹ vs identity trên train, hoặc rare-group sampling. Không đồng thời tăng size, thêm generated và blur. Size lớn chỉ thay representation/compute, không tạo chi tiết mới. Rectification/row splitting/renderer mới chưa nằm trong core vì thiếu evidence/annotations hoặc đổi model.

### 6.4 Metric OCR, uncertainty và quy tắc chọn đề xuất

**Primary:** exact plate accuracy = số normalized whole strings đúng / số crop reference đủ truth. **Secondary:** CER micro = tổng Levenshtein distance / tổng số ký tự reference, giữ Đ khác D; không tính accuracy từng ký tự rồi gọi đó là plate accuracy. Normalization giữ đúng contract, không strip thêm chữ hoặc sửa theo format lúc chấm.

Real validation hiện có 655 crop; báo số evaluation IDs, independent groups, unresolved/excluded và annotation version. Nếu cần loại reference không đủ truth theo policy đã khóa, dùng cohort giống nhau cho mọi arm, công bố coverage và sensitivity; không gọi score cohort đọc được là score toàn 655 nếu đã loại. Không chấm unresolved bằng nhãn nguồn đoán như truth đã xác nhận.

Báo tổng cùng các slice **layout đã xác minh** một/hai hàng, tiny/readability/source, Đ-containing và length nếu đủ support; unknown giữ riêng, không suy từ Type/aspect. Với ít group, báo numerator/denominator và mô tả, không claim cải thiện slice chắc chắn. Confusion Đ/D, mất/đảo hàng, mất ký tự đầu/cuối và substitutions giúp giải thích. J không có val/test: không score khả năng đọc J, không dời group hoặc synthesize eval để bù.

Quy tắc lựa chọn cần khóa trước scored runs, đề xuất:

1. Mọi arm phải đạt valid-transform/input/tokenizer và comparable-run gate; sai Đ hoặc mất hàng là lỗi contract, không chấp nhận chỉ vì metric tổng tăng.
2. Báo delta exact accuracy/CER từng seed và **2.000 paired group bootstrap draws** (CI95% exploratory, không dùng ảnh như độc lập khi cùng group). Seeds ít không đo hết training variance; group CI không thay seed variance.
3. Candidate có lower CI của delta accuracy >0, upper CI delta CER ≤0, và không tín hiệu mất hàng/Đ ở các slice support đủ mới được đề xuất promote. Nếu exact/CER tradeoff hoặc seeds trái dấu, giữ kết luận chưa rõ, không chọn theo một run cao nhất.
4. Đề xuất practical-equivalence margins exact accuracy **±1 điểm phần trăm**, CER **±0,005**; chỉ gọi tương đương khi cả CI trong margins, rồi chọn time/VRAM thấp hơn. Đây là mức quản trị dự án, **không** là ngưỡng từ bài báo. Với 655 crop, 1 điểm ≈6–7 biển; noise nhãn phải nhỏ hơn chênh lệch muốn diễn giải. Thiếu precision thì báo inconclusive.
5. Slice nhỏ không đủ CI/guardrail: báo missing evidence và giới hạn claim. Kết quả aggregate có thể hướng dẫn pilot, nhưng chưa tuyên bố tốt với Đ hoặc mọi biển hai hàng. Validation selection có bias; test chỉ dùng đánh giá cuối sau khóa phương án theo protocol riêng.

## 7. Đầu ra cần có ở lượt thực thi và cách viết TLCN/KLTN

Tái dùng hồ sơ đã có; phần mới tối thiểu là guideline/disposition amendment nếu cần, loader/input contract và fixtures, experiment config/hash, run accounting, validation predictions/metrics theo group và error table. Không phải mọi nghi vấn đều dẫn tới sửa dataset; outcome “giữ nguyên vì thiếu bằng chứng cải thiện” là hợp lệ.

Đoạn có thể dùng cho **phần phương pháp đề xuất**:

> Từ audit cấu trúc và QA nội dung nguồn, nghiên cứu tách sửa nhãn, preprocessing xác định và augmentation trong training. Dữ liệu gốc và split theo nhóm được bảo toàn. Detection đối chứng hình học và kích thước đầu vào theo protocol đã đăng ký; OCR kiểm toàn chuỗi một/hai hàng, giữ Đ và đối chứng hình học riêng với nguồn real/generated. Mọi phương án sử dụng cùng validation cohort, model và ngân sách trong từng phép so; test không dùng tuning. Kiểm trực quan chứng minh phép biến đổi hợp lệ, còn lợi ích huấn luyện được xác định bằng metric model và độ bất định.

Khi viết phần kết quả, dùng số thực tế và annotation/run versions; chưa viết “đã cải thiện” ở thời điểm này. Không chuyển 1/120 bbox sai, 3/71 transcript sai hoặc 42/71 unresolved thành tỷ lệ lỗi toàn nguồn. Không dùng thành công scene text tiếng Anh/plate nước khác để khẳng định lợi ích cho Việt Nam, Đ hoặc hai hàng.

### Tài liệu tham khảo TLCN/KLTN

Thông tin bibliographic đầy đủ và liên kết gốc nằm ở R1–R9 (§3.1), có thể dùng các ID này làm citation keys. Bảy nguồn khoa học: R1 workshop 2023; R4 ICCV 2019; R5 IET 2021 (preprint 2019); R6 NIPS workshop 2014; R7 CVPR 2016; R8 ICLR 2019; R9 IJCNN 2023. Tổng là **bảy bài khoa học + hai nguồn kỹ thuật** (R2, R3). Các repository đi kèm là tài liệu triển khai của cùng nguồn, không đếm thành bài độc lập.

Ngày truy cập mọi URL: 05/10/2026. Với R2/R3 ghi corporate author, title tài liệu, không bịa năm công bố hoặc venue phản biện; lưu tagged version/commit khi triển khai. Với R5 trích năm journal 2021 và DOI; R6 trích đúng workshop, không gọi là main NIPS conference; R1 không gọi là main ICML. Không dùng tỷ lệ hay ngưỡng trong bài làm ngưỡng QA của dataset này.

**Đính chính so với ghi chú nghiên cứu QA cũ:** trang tác giả Jaderberg có dữ liệu/models, nhưng lượt này chưa xác minh một generator implementation và license; không viết “đã có code generator sẵn để dùng”. Repo `bgshih/rare` hiện chuyển sang ASTER; không gọi phiên bản hiện tại là RARE nguyên gốc. [Repo Albumentations cũ](https://github.com/albumentations-team/albumentations) đã archived, tài liệu online hiện có API khác bản cũ; cần đối chiếu package/version khi triển khai. Chưa chọn dependency mới hoặc thay pinned Ultralytics của S8.
