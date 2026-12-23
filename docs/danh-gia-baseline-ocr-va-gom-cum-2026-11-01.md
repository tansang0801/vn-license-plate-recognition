# Xem lại baseline OCR và thiết kế bổ sung gom cụm

Ngày nghiên cứu: **01/11/2026**, Asia/Saigon. Phạm vi: đọc hồ sơ, code và bằng chứng đã có; nghiên cứu nguồn trên mạng; đề xuất thực nghiệm. Không sửa notebook/model/dataset, cài package, tải checkpoint, chạy gom cụm toàn tập hoặc train. Không thay detector biển số/protocol detection.

## 1. Kết luận và phương án được chọn

**Giữ PARSeq-Ti đã train làm baseline B0. Hướng cải tiến chính để thăm dò là gom các thành phần ảnh theo hàng bằng DBSCAN, ghép hai hàng thành một dải theo thứ tự trên→dưới, rồi nhận dạng bằng cùng PARSeq-Ti.** Đây là giả thuyết preprocessing, chưa có kết quả chứng minh tốt hơn B0 trên archive8.

Hướng này ít thay đổi hơn huấn luyện YOLO nhận dạng từng ký tự: tận dụng nhãn whole-string hiện có, không cần đoán vị trí của ký tự từ đầu ra PARSeq. Cần kiểm chất lượng component và đường cắt hàng; nếu không đủ tin cậy, giữ nguyên crop. Không xem connected component là một ký tự hoàn chỉnh.

**Phương án dự phòng duy nhất:** nếu component không ổn định và mục tiêu đề tài bắt buộc thao tác trực tiếp trên ký tự, tạo bộ nhãn bbox/class ký tự được kiểm chứng, train YOLO11n ký tự rồi DBSCAN theo tọa độ để sắp thứ tự. Đây là kiến trúc OCR mới, có chi phí gán nhãn; không phải thêm một hàm sau chuỗi PARSeq. Không mặc định kích hoạt phương án này.

Có hai việc cần hoàn thành trước khi train cải tiến: lấy CSV prediction theo image_id của baseline từ Drive và xác minh layout/khớp ảnh–nhãn trên mẫu nghiên cứu. Hiện chưa đủ bằng chứng rằng lỗi thứ tự hàng là nguyên nhân chính của 132 prediction sai. Không chọn gom cụm chỉ vì tên đề tài có từ “gom cụm”.

## 2. Hiện trạng baseline đã xác minh

### 2.1. Nguồn bằng chứng và thứ tự ưu tiên

| Hồ sơ đã đọc | Kết luận sử dụng |
|---|---|
| [Nghiên cứu baseline 06/10](nghien-cuu-baseline-va-colab-a100-2026-10-06.md) | Là đề xuất lịch sử; dòng “chưa train” chỉ đúng thời điểm lập tài liệu |
| [Kết quả baseline OCR 08/10](ket-qua-baseline-ocr-2026-10-08.md) | Đã train PARSeq-Ti real-only và nạp lại best để đánh giá validation |
| [Notebook có output](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/colab_ocr_parseq_tiny1.ipynb), [summary trích notebook](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/training-summary-from-notebook.json), [metrics validation](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation-metrics.json) | Bằng chứng trực tiếp về model/config/cohort và chỉ số; đã đối chiếu output train/evaluation |
| [Hợp đồng archive8](archive8-ocr-contract.md), [execution-contract](../artifacts/dataset-processing-20261005-v001/execution-contract.json), [review amendment 06/10](ket-qua-loai-anh-ocr-sau-duyet-2026-10-06.md) | Nhãn chuỗi, dataset version, group/split và cập nhật loại ảnh; trường model_training_runs=0 trong contract xử lý cũ không phủ định run 08/10 |
| [Code tạo báo cáo tiến độ cũ](../scripts/create_revised_progress_report.py) | Từng nêu mục tiêu gom tọa độ dọc ký tự bằng DBSCAN. Đây là dấu hiệu về ý định đề tài, không là implementation hay protocol hiện hành |

Đã kiểm SHA-256 notebook: `3d2f7161000fbfbd91675e48499b92c649fd1ce6c43eafc1b9b234e67c01c165`, khớp summary. Bundle nhúng được đọc trong bộ nhớ, không chạy notebook hay giải nén ra dataset: SHA-256 `53a83c66878c8ca919028d090cfee59d0689b8d93a5e8cf3ac565b3de3407b9c`.

Đã đọc trực tiếp các phần `ocr.py`, `data.py`, `training.py` trong bundle để xác minh loader, tokenizer, output, metric và visualization. [Bản ocr.py được lưu trong nguồn slide](slides/tlcn_progress_15slides_ppt169_20261026/sources/embedded-ocr-bundle/helpers/plate_colab/ocr.py) có SHA-256 `6b5fd9db3d2f332499e2eacf72bdcbbd1365f249e28668d1201675f28cf69a3e`, khớp code hash của run. Không coi bản sao trong slide là trainer mới được phát triển.

Trong các hồ sơ OCR và thư mục `artifacts/colab-experiments/OCR-*` đã rà, run train có bằng chứng là `OCR-TRAIN-20261008-001`. Không thấy bằng chứng run clustering hoặc OCR cải tiến sau đó ở phạm vi này; không khẳng định đã kiểm mọi phiên Colab bên ngoài dự án.

### 2.2. Model, dữ liệu và kết quả thực tế

| Nội dung | Hiện trạng được bằng chứng xác nhận |
|---|---|
| Model/run | PARSeq-Ti; `ocr-baseline-20261007-v1`; đã fine-tune, không chỉ pretrained chạy trực tiếp |
| Dataset | archive8 derived `20261005-v001-rd`; 5.211 real train, 646 real validation; không dùng 4.252 generated trong run |
| Test | 654 real theo metadata; chưa có đánh giá test trong bằng chứng. Lượt nghiên cứu không mở ảnh/nhãn test |
| Nhãn | Whole-string; chưa có bbox/class ký tự hay row boundaries trong manifest archive8 |
| Alphabet | `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`; 34 ký tự, Đ khác D |
| Input | RGB fit-pad bilinear H64×W192, padding114; /255 một lần rồi 2*x−1; identity augmentation |
| Adaptation | Head/text embedding remap theo ký tự, positional embedding ảnh được thích nghi; tokenizer round-trip có Đ |
| Inference | Autoregressive, refinement1; model→logits→tokenizer decode→chuỗi; không có bbox ký tự trong output thông thường |
| Train | Batch32, workers2, seed20261006, AMP; AdamW peak LR1e-4; OneCycle; tối đa20 epoch, patience8 |
| Kết thúc | Early stopping sau18 epoch; chọn epoch10 theo exact accuracy, hòa thì CER thấp hơn |
| Best validation | **Exact accuracy 79,5666% = 514/646; CER 6,5284%; loss 0,4097368782** |
| Layout evaluation | one_row support0; two_rows support0; **unknown646**. Không có điểm một/hai hàng đáng tin trong output |
| Môi trường đã chạy | Colab A100-SXM4-40GB; Python3.12.13; torch2.2.1+cu121; vision0.17.1+cu121; Lightning2.2.0.post0; timm0.9.16; NumPy1.26.4; Pillow10.2.0; OpenCV4.9.0.80 |

Model inference không được truyền độ dài GT: helper dùng `system(batch["img"])`. GT chỉ dùng để tính loss/metric. Điều này phù hợp cho đối chứng, và không tạo tọa độ để ghép trực tiếp thuật toán row clustering. [Mã PARSeq tại commit được dùng](https://github.com/baudm/parseq/blob/1902db043c029a7e03a3818c616c06600af574be/strhub/models/parseq/model.py).

Root OCR đang được contract dẫn tới:

```text
D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd
```

Đã đọc header manifest và validation.json tại root: có text, source_type, group, split, đường dẫn/hash/kích thước ảnh; không có trường character boxes/row boundaries. Counts metadata khớp snapshot trên. Chưa rà toàn bộ ảnh hoặc tính lại graph trong lượt nghiên cứu.

### 2.3. Có thể nói gì về lỗi baseline?

Output ghi 28 prediction ngắn hơn GT, 10 dài hơn GT và 132 biển không exact. **Ngắn hơn không đồng nghĩa chỉ bị deletion; dài hơn không đồng nghĩa chỉ insertion.** Các chuỗi vẫn có thể đồng thời chứa substitution. Cần CSV prediction để alignment edit-distance và phân loại lỗi chính xác.

Có13 biển validation chứa Đ; `D_stroke_errors=4` đếm biển chứa Đ mà toàn chuỗi sai, không chứng minh có4 lỗi nhận dạng chính ký tự Đ. Không có thống kê row-order error đã xác minh. Tên Type, độ dài transcript hoặc tỷ lệ khung hình không thay nhãn layout.

Train loss giảm tới khoảng0,0301 trong khi best validation đã ở epoch10. Đây là lý do giữ best và phân tích lỗi, không tự train lâu thêm hoặc kết luận thêm clustering chắc chắn tăng điểm.

### 2.4. Một nghi vấn ảnh–nhãn cần đối chiếu trước khi quy lỗi cho model

Khi xem [ảnh minh họa validation của run](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation_examples.png), có ca GT `60LD02277`, prediction `51F19537`. Đã đối chiếu manifest và mở đúng ảnh derived:

- image_id: `e6786f08de3b3ba2c9bf52d1ea64de786ed85b8bd82f619bfe8fa2be1515ec86`;
- nguồn: `cropped/type3_845.jpg`;
- manifest text: `60LD02277`;
- SHA-256 ảnh: `ccc8f549df7fa2ef8e8c8fe68c43b1f85205cc45c2bcafac9cfa722990d7154f`, đã kiểm khớp file;
- quan sát ảnh nhỏ cho thấy hình dạng chữ gần `51F` / `19537`, cũng gần prediction được in; đây là **nghi vấn cần người đối chiếu**, chưa ban hành transcript thay thế.

[Mở ảnh derived của ca cần đối chiếu](D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd/images/validation/e6786f08de3b3ba2c9bf52d1ea64de786ed85b8bd82f619bfe8fa2be1515ec86.jpg).

Trước đây người dùng đã xác nhận toàn bộ646 transcript đúng. Ghi nhận xác nhận đó vẫn có giá trị lịch sử; quan sát mới không được dùng để tự sửa/xóa mẫu hoặc sửa điểm baseline. Ca này cho thấy phải kiểm nguyên nhân ảnh–nhãn/inventory trước khi gọi mọi prediction sai là “model không đọc được hai hàng”. Nếu sau này sửa nhãn, cần amendment và kiểm ảnh hưởng group/transcript leakage, không chỉ đổi CSV rồi so với điểm cũ.

## 3. Brainstorming: ba vị trí có thể đưa clustering vào

| Hướng | Vấn đề/đối tượng gom cụm | Thay đổi và nhãn cần | Đánh giá, chi phí và quyết định |
|---|---|---|---|
| **A. Gom thành phần/ký tự theo hàng** | Tâm component hoặc bbox ký tự của một crop; tìm hàng và thứ tự đọc | Component không biết class: có thể tìm separator và repack rồi dùng PARSeq; cần review layout/đường cắt. Nếu dùng YOLO ký tự: cần bbox+class từng ký tự | Gần mục tiêu đề tài nhất. Chọn nhánh component→repack→PARSeq để thăm dò trước; chi phí vừa, độ tin cậy component là gate |
| B. Gom toàn crop theo bố cục/đặc trưng | Feature hình học/ảnh/embedding; tìm nhóm để phân tích lỗi, cân nhắc preprocessing | Giữ recognizer; cần xem đại diện để biết cụm theo màu/nền/camera hay layout. Cluster ID không phải nhãn hàng | Hữu ích cho audit/selection, nhưng chưa là cải tiến OCR inference. Không chọn làm đóng góp chính chỉ vì dễ thực hiện |
| C. Gom embedding để hỗ trợ train | Cluster/pseudo-label từ feature; mục tiêu sampling hoặc representation | Cần extractor, fit train-only, kiểm pseudo-label, nhiều giả định và ablation | Đã có supervised whole-string labels và chưa có bằng chứng thiếu representation cụ thể; chi phí cao, chưa chọn |

Ý định gom tọa độ dọc đã xuất hiện trong code báo cáo cũ, nên tài liệu ưu tiên A mà chưa cần hỏi lại mục đích. Nếu người dùng muốn B/C thì thay đổi câu hỏi nghiên cứu; không đánh đồng ba hướng trong một ma trận.

### Dữ liệu bbox cũ có giúp tránh gán nhãn mới không?

[QA data6](data6_original_quality_review_2026-10-03.md) ghi 2.282 crop, 19.485 bbox ký tự, 32 ID quan sát. Tuy nhiên [hồ sơ thực hiện data6](superpowers/plans/2026-10-03-data6-ocr-execution.md) ghi mapping/class18 còn chưa giải quyết và schema chưa được ký, chưa đủ điều kiện xuất bộ đã chấp nhận. Contract archive8 đã thay data6 làm hướng OCR đang hoạt động.

Vì vậy không tự nhập data6 vào train, không coi convention0–9/A–Z là mapping đã xác minh, và không giả định có lớp Đ. Nếu cân nhắc lại phải giải quyết mapping, chất lượng bbox, alphabet coverage và overlap với archive8 trước. Nghiên cứu này không mở lại pipeline dữ liệu cũ.

## 4. Bài báo, tài liệu và mã nguồn đã đối chiếu

Các kết quả tác giả thuộc dataset/protocol của họ; không chuyển thành điểm dự kiến của đề tài. Không tìm thấy một nguồn đã xác minh chứng minh trực tiếp “DBSCAN trên component + PARSeq-Ti” thắng trên archive8 Việt Nam.

| Nguồn primary | Thuật toán và vị trí thực tế | Mức đã đọc; áp dụng và giới hạn |
|---|---|---|
| **Ester, Kriegel, Sander, Xu, 1996**, *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise*, KDD; [paper gốc](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf) | DBSCAN trên điểm không gian theo mật độ/neighborhood, có noise | Đọc định nghĩa/method; cơ sở thuật toán, không phải thí nghiệm OCR hay thuật toán chuyên biệt hai hàng |
| **Gao, Cai, Ge, Lu, 2020**, *EDF-LPR: a new encoder–decoder framework for license plate recognition*, IET ITS14(8),959–969; [full text/DOI](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-its.2019.0253) | Character detector tạo class/box/confidence; DBSCAN-like mở rộng bbox để nhóm candidate plate regions; seq2seq decoder lọc và sắp ký tự | Đọc method. Có clustering thật, nhưng **không phải DBSCAN một chiều tách hai hàng**, cần nhãn ký tự; chưa xác minh author code/checkpoint để dùng ngay |
| **Park, Yoon, Park, 2019**, *Multi-Style License Plate Recognition System using K-Nearest Neighbors*, TIIS13(5),2509–2528; [DOI](https://doi.org/10.3837/tiis.2019.05.015), [PDF publisher](https://itiis.org/digital-library/manuscript/file/22100/TIISVol13No5-15.pdf) | DBSCAN nhóm outlines thành LP candidates; phần phân hàng dùng quan hệ góc giữa centroids; KNN là classifier ký tự có giám sát | Đối chiếu method qua nguồn primary của lượt nghiên cứu. Không gọi KNN là clustering hoặc nói DBSCAN trong bài chịu trách nhiệm tách hàng. Rules Hàn/US không nhập nguyên cho VN |
| **Stefanović và cộng sự, 2018**, *An Adaptive Car Number Plate Image Segmentation Using K-Means Clustering*, Sinteza74–78; [conference](https://portal.sinteza.singidunum.ac.rs/paper/604), [PDF](https://portal.sinteza.singidunum.ac.rs/Media/files/2018/74-78.pdf), DOI10.15308/Sinteza-2018-74-78 | K-means cho pixel/intensity/color quantized qua histogram, chọn K; segmentation/localization | Clustering thật nhưng đối tượng là pixel/region, không phải character boxes thành hai hàng; chưa chứng minh tăng CER/accuracy của recognizer đang dùng |
| **Zheng, He, 2011**, *Character segmentation for license plate recognition by K-means algorithm*, ICIAP, LNCS6979,444–453; [institutional record](https://researchoutput.csu.edu.au/en/publications/character-segmentation-for-license-plate-recognition-by-k-means-a/), DOI10.1007/978-3-642-24088-1_46 | Modified K-means + lọc SIFT keypoints để xác định cluster number và loại vùng không ký tự | Chỉ xác minh abstract/metadata; thiếu chi tiết feature để tái hiện. Không mô tả thành row clustering và không lấy số tăng điểm của bài làm kỳ vọng trên archive8 |
| **Laroca và cộng sự, 2021** (preprint2019), *An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector*; [full text §3.3](https://arxiv.org/html/1909.01754v4), [tác giả/model resources](https://web.inf.ufpr.br/vri/publications/layout-independent-alpr/), DOI10.1049/itr2.12030 | CR-NET detect/recognize ký tự; layout/vehicle type và hình học giúp xác định hai hàng; postprocessing theo layout | Đọc phần recognition. Gần bài toán biển nhiều layout, nhưng là **detection + heuristic/layout classification**, không paper DBSCAN. Không áp claim của các model segmentation-free cũ cho PARSeq hiện tại; không nhập luật gộp O/0 hoặc luật quốc gia khác |

**Phân biệt implementation:** [CRAFT official postprocess](https://github.com/clovaai/CRAFT-pytorch/blob/master/craft_utils.py) threshold region/affinity rồi connected components; không phải K-means/DBSCAN và không tự nhận dạng Đ. Không thêm CRAFT chỉ để tạo một module gom cụm. [OpenCV connectedComponentsWithStats](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html) cung cấp component labels, bbox, area và centroid cho ảnh nhị phân; chúng là ứng viên hình học, không phải ground truth ký tự.

Kênh nghiên cứu dùng local `rg`, nguồn web primary/publisher, repository và tài liệu framework. Không cần cài package, truy cập registry hay chạy GitHub CLI để kết luận tính khả thi. Retrieval được thu hẹp từ vị trí clustering → method/code → đối chiếu nhãn của dự án, tối đa3 vòng cho nhánh nghiên cứu nguồn.

## 5. Shortlist thuật toán cho hàng

Giả định đầu vào đã có component/character boxes đủ tốt. Mọi feature phải lấy từ crop **trước fit-pad 64×192**, tránh padding làm sai khoảng cách. Với nhánh component, một glyph có thể sinh nhiều component, nhiều glyph có thể dính thành một; không đặt số điểm bằng số ký tự GT.

| Thuật toán | Feature/số cụm/tham số | Noise và điều kiện thất bại | Lựa chọn |
|---|---|---|---|
| **DBSCAN** | Đề xuất `z=cy/H_native`; khoảng cách Euclidean1D; `eps`, `min_samples`. Không cần K trước | Hàng ngắn dễ thành noise; điểm cầu nối có thể nhập hai hàng; nghiêng làm một hàng trải rộng. Không bảo đảm luôn trả1/2 cụm | **Chính** cho thăm dò có gate/fallback |
| K-means | Cùng z để so công bằng; xét K1 vàK2, seed/n_init integer cố định | Mọi điểm bị gán cụm; outlier kéo tâm. K2 giảm inertia không chứng minh có hai hàng; cần gate khoảng cách/độ trải/cut | **Đối chứng thuật toán tùy chọn**, chưa cần train thêm recognizer |
| GMM | z;1/2 components, BIC, covariance regularization, seed/n_init | Ít điểm dễ ước lượng covariance không ổn; Gaussian chưa chắc đúng; BIC không là layout truth, không có noise class tự nhiên | Không đưa vào ma trận tối thiểu |

Nguồn API: [DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html), [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html). DBSCAN `min_samples` gồm chính điểm đó; label−1 là noise. Với vài ký tự/biển không dùng mặc định5 một cách máy móc. Không xóa ký tự/foreground tương ứng noise để tăng exact score. Theo [định nghĩa density reachability](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf), kết nối bắc cầu có thể nhập nhóm; số cụm không tự động mang ý nghĩa hàng.

Đây là thiết kế feature của đề tài, không là thông số tối ưu được paper xác nhận. Nếu dùng residual sau deskew thì thêm estimator/gate và ablation riêng; chưa mặc định ước lượng slope bằng PCA trên toàn điểm vì bố cục hai hàng có thể làm sai hướng. Không dùng Euclidean2D không cân trọng số rồi kỳ vọng luôn chia trên/dưới thay vì trái/phải.

## 6. Thiết kế phương án chính: component → DBSCAN → repack → PARSeq

### 6.1. Pipeline và giao diện

Baseline đã có:

```mermaid
flowchart LR
    I[Crop biển RGB] --> P[Fit-pad 64×192 và normalize]
    P --> R[PARSeq-Ti best epoch10]
    R --> T[Chuỗi biển số]
```

Phương án nghiên cứu mới:

```mermaid
flowchart LR
    I[Crop RGB gốc] --> M[Mask nhị phân tạm]
    M --> C[Connected components và centroids]
    C --> D[DBSCAN theo tọa độ dọc]
    D --> G{Hai hàng và separator đủ tin cậy?}
    G -->|Có| S[Cắt dải RGB đầy đủ, ghép hàng trên rồi hàng dưới]
    G -->|Không| K[Giữ crop gốc, ghi lý do fallback]
    S --> P[Fit-pad và normalize đúng một lần]
    K --> P
    P --> R[Cùng PARSeq-Ti]
    R --> T[Chuỗi, trạng thái xử lý và provenance]
```

| Bước | Input → output | Điều kiện cần giữ |
|---|---|---|
| Proposal mask | Native RGB → mask foreground | Gray/threshold chỉ để tìm hàng; không đưa mask thay RGB vào recognizer mặc định |
| Components | Mask → bbox/centroid/area | Filter sơ bộ nhiễu/khung là hypothesis; giữ mapping và ledger, không gọi component là character class |
| Clustering | z theo cy/H → cluster labels | Không dùng transcript/GT layout trong inference; noise không bị xóa khỏi ảnh đầu vào |
| Separator | Clusters → đường cắt trong khoảng nền | Chỉ chấp nhận khi foreground hai hàng được bảo toàn, không cắt nét Đ hoặc ký tự nghiêng |
| Repack | Hai dải RGB → một dải theo thứ tự trên rồi dưới | Giữ toàn chiều rộng và margin an toàn; không reorder các component bên trong một hàng |
| Recognizer | RGB transform →34-char string | Giữ tokenizer Đ/D, shape, normalization và decode của baseline |

**Không cần transcript riêng của từng hàng** nếu chỉ ghép hai dải thành một ảnh và vẫn train/evaluate theo toàn chuỗi. Nếu chuyển sang chạy recognizer hai lần rồi ghép prediction, đó là biến thể khác; huấn luyện từng hàng sẽ cần row transcripts/nhãn bổ sung và latency khác, chưa chọn.

### 6.2. Gate, tham số và fallback

Khởi điểm đề xuất cho pilot sau này, chưa chạy: một cách tạo mask được chốt từ mẫu train; `eps∈{0.03,0.06,0.10}` theo đơn vị cy/H, `min_samples∈{2,3}`. Đây là6 cấu hình clustering nhỏ, không phải ngưỡng có hiệu lực. Tune chỉ train/validation; freeze trước test. Thử đối chứng K-means chỉ khi cần phân biệt lựa chọn algorithm, không mở thêm sweep GMM.

Hai cụm chỉ được nhận khi đủ support component, có khoảng phân cách dọc và tìm được đường cắt không làm mất foreground có thể là chữ. Bố cục nghiêng/perspective nặng, polarity không ổn, thành phần dính hai hàng, thiếu proposal, 0 hoặc >2 cụm, noise không phân giải an toàn: **fallback identity**. Một cụm cũng giữ crop gốc; không coi đó là nhãn one_row đã xác minh.

Gate trên mask chỉ kiểm foreground mà bước threshold đã nhìn thấy; nét mờ bị mask bỏ sót vẫn có thể bị cắt. Vì vậy nó không chứng minh bảo toàn toàn bộ chữ. Pilot phải xem cả RGB trước/sau, nhất là Đ và ký tự sát separator; khi chưa đủ tin cậy thì không áp dụng repack.

Nếu repack làm chữ quá nhỏ sau fit-pad, giữ crop gốc. Đo chiều cao vùng chữ/khả năng đọc trên mẫu kiểm trước khi tăng resolution; không đồng thời đổi64×192 để rồi quy lợi ích cho clustering. Không chọn giữa ảnh gốc/repack bằng việc prediction nào khớp GT; baseline thiết kế không chạy hai nhánh rồi dùng oracle.

Không nới `eps` cho từng ảnh bằng nhãn thật, không loại ca fallback khỏi mẫu số và không tự sửa ký tự bằng luật biển. Khi noise hoặc separator không chắc, ghi lại để phân tích; không “cứu” kết quả bằng transcript.

### 6.3. Pseudocode mức thiết kế

```text
RECOGNIZE(crop_RGB, frozen_parameters, fixed_recognizer):
    mask, proposals = PROPOSE_COMPONENTS(crop_RGB, frozen_parameters)
    labels = DBSCAN(vertical_feature(proposals), frozen_parameters)
    rows, cut, reason = CHECK_TWO_ROW_GEOMETRY_AND_FOREGROUND(mask, proposals, labels)

    if rows are confidently separated AND cut is safe:
        image = CONCATENATE_RGB_ROWS_TOP_THEN_BOTTOM(crop_RGB, cut)
        if information_retention_check(image) fails:
            image = crop_RGB
            reason = fallback_small_or_clipped_content
    else:
        image = crop_RGB

    tensor = BASELINE_FIT_PAD_AND_NORMALIZE_ONCE(image)
    prediction = fixed_recognizer(tensor)  # không nhận GT/độ dài GT
    return prediction, labels, cut, reason, original_to_repacked_mapping
```

Đây là pseudocode nghiên cứu, chưa là module đã triển khai. Chưa có tọa độ cụm thực tế hoặc kết quả OCR mới.

### 6.4. Nhu cầu nhãn và chi phí thực tế

Không cần gán toàn bộ ký tự để bắt đầu nhánh component. Cần sidecar có image_id/hash, layout được xem ảnh, separator chấp nhận được/không tách an toàn và lý do. Đề xuất bắt đầu khoảng40 real train +40 real validation được lấy có quy tắc bao phủ crop ngang/vuông, độ sáng và độ rõ khác nhau; đây là smoke sample, không đại diện toàn646 và không đủ tự suy kết luận thống kê theo hàng.

Chọn mẫu không chỉ lấy các prediction sai. Người kiểm nhãn layout không nên thấy prediction khi gán layout/cut để giảm thiên lệch. Muốn báo chỉ số đầy đủ theo một/hai hàng thì cần kiểm layout trên toàn bộ646 validation, giữ unknown nếu chưa rõ. Bbox từng ký tự không bắt buộc cho nhánh này, nhưng metric thứ tự ký tự định vị cần annotation bổ sung tương ứng.

Chi phí gồm xem ảnh/sidecar, thiết kế component/cut gate, render overlay, integration transform, đo latency và matched ablation. Chưa có số phút/ảnh nên không ước lượng thời gian hoàn tất giả. Sau một pilot annotation nhỏ mới tính `số ảnh × thời gian/ảnh + lượt kiểm lại`. Đọc nguồn/helper đã có cho phép giữ tokenizer/model và phần lớn trainer, nhưng không bỏ qua khâu kiểm lại nguồn ảnh sau repack.

## 7. Phương án dự phòng: YOLO ký tự + DBSCAN

Nếu mục tiêu cần đọc/sắp các **ký tự có bbox**, chọn YOLO11n detection làm điểm khởi đầu cho character detector; khởi tạo từ weights detection và fine-tune với34 lớp ký tự của dự án. Đây là đề xuất tiết kiệm độ phức tạp model, không phải chứng minh n tốt nhất hoặc model COCO đọc được Đ. [YOLO11](https://docs.ultralytics.com/models/yolo11/), [format bbox/class YOLO](https://docs.ultralytics.com/datasets/detect/).

Pipeline: crop native→YOLO ký tự→bbox/class/confidence→confidence/NMS cố định→gom hàng→sort trái/phải trong hàng, trên/dưới giữa hàng→chuỗi. Phải phân biệt detector ký tự này với detector một lớp biển số đang dùng; không đổi weights/head hoặc protocol detector biển số.

Chi phí mới: bbox và class cho tất cả ký tự trên các ảnh train được chọn; layout/row assignment và reading_index được kiểm cho validation; review ký tự mờ/Đ; train detector mới. Không tự sinh character boxes bằng chia chiều rộng transcript hoặc coi attention là nhãn thật. Pseudo-label chỉ là proposal phải kiểm. Một ảnh có8 ký tự đồng nghĩa khoảng8 box cần gán, chưa tính kiểm lại; dùng mẫu pilot để đo công thay vì coi5.211 transcript sẵn có là5.211 annotation detection.

Lỗi thiếu ký tự là lỗi detector/recognizer, DBSCAN không tạo lại nét/ký tự đã mất. Với noise/bố cục bất định, nhánh ký tự phải báo ambiguity; nếu có fallback PARSeq thì ghi đó là hệ lai mới, báo coverage/latency và có ablation. Không gọi cả cải thiện kiến trúc so PARSeq là “lợi ích DBSCAN”. Nhánh này chỉ nên mở khi nhánh component không qua gate hoặc người dùng ưu tiên character-level research và có nguồn nhãn đáng tin.

## 8. Thiết kế thực nghiệm để tách đóng góp

### 8.1. Ma trận tối thiểu của hướng chính

| Arm | Input/nhận dạng | Mục đích |
|---|---|---|
| **B0** | Crop gốc→PARSeq-Ti best đã lưu | Đối chứng frozen-weight; điểm lịch sử79,57%/6,53% giữ nguyên |
| **B1** | Cùng mask/proposals; tìm separator bằng projection profile không clustering→cùng repack/gate→cùng PARSeq | Đối chứng cơ chế tìm hàng đơn giản |
| **B2** | Cùng mask/proposals; DBSCAN tìm hàng→cùng repack/gate→cùng PARSeq | Đo phương pháp đề xuất |

**B2−B1** phản ánh thay module tìm hàng bằng DBSCAN trong cùng pipeline; **B2−B0** phản ánh cả repack + gate + clustering. Hai phương pháp có thể tạo separator khác nhau vì đó là biến đang thử; giữ cùng quy tắc margin/repack/foreground safety và cùng tài nguyên. B0/B1/B2 dùng cùng checkpoint, full validation và decoder; không cần train lại chỉ để chạy thăm dò inference.

Nếu distribution shift của repack khiến cần fine-tune, mở B0′/B1′/B2′ mới: tất cả cùng initialization từ best baseline, dữ liệu real-only, optimizer-step budget, LR/schedule, seed và checkpoint-selection rule. B0′ phải có số update bổ sung bằng các arm kia. Không so B2′ thêm train với B0 lịch sử rồi quy tăng điểm cho clustering. Không đổi generated cùng lúc; thử generated là câu hỏi độc lập.

Với phương án YOLO dự phòng, phải có cùng một bộ bbox/class/confidence dự đoán được giữ cố định: sort-x đơn giản, rule hàng không clustering và DBSCAN. Cặp cuối cô lập module clustering tốt hơn so YOLO+DBSCAN với PARSeq. GT boxes chỉ được dùng ở diagnostic oracle tách riêng, không làm điểm hệ thống có thể chạy thực tế.

### 8.2. Metric và tiêu chí quyết định

- Exact plate accuracy: số chuỗi đúng hoàn toàn / toàn bộ số crop đánh giá.
- CER: tổng Levenshtein distance / tổng số ký tự GT; giữ Đ khác D, không gộp hoặc lọc prediction cho dễ đúng.
- Layout slices: chỉ tính trên layout đã xác minh; ghi support và unknown. Row-count accuracy/valid cut cần nhãn layout/cut; reading-order accuracy theo ký tự cần mapping ký tự/row order tương ứng, chưa được suy từ cluster ID.
- Hiệu ứng paired: số ảnh B0 đúng→B2 sai và B0 sai→B2 đúng; tương tự B1→B2. Bootstrap theo group nếu đủ dữ liệu, ghi đây là validation đã dùng tune/chọn model, không xác nhận độc lập cuối cùng.
- Latency: CPU mask/CC/clustering/repack tách khỏi GPU recognizer, warmup và CUDA synchronization; ghi batch, dtype, máy. Báo tỷ lệ áp dụng transform, fallback/noise/failure và thời gian p50/p95. Không gọi fallback identity là thành công tách hai hàng.

Chỉ giữ đề xuất khi có cải thiện OCR downstream đủ rõ và không đổi mẫu số; báo cả thiệt hại với ảnh từng đúng. Nếu không cải thiện, noise/fallback quá nhiều hoặc thông tin ảnh bị mất, giữ B0 và kết luận giả thuyết chưa được hỗ trợ. Silhouette/BIC/inertia chỉ là diagnostic, không thay exact accuracy/CER. Không cam kết trước số phần trăm hoặc FPS.

### 8.3. Tránh leakage và lựa chọn theo kết quả

Giữ split/group; không tạo lại split cho đủ hai hàng. Feature extractor/scaler nếu có phải fit train-only; validation chọn ít tham số đã đăng ký; test không tham gia thiết kế. Với z=cy/H không có bước fit scaler toàn tập.

DBSCAN `fit_predict` trên các component **của chính một ảnh inference** là một phần thuật toán hợp lệ, không phải dùng test để train khi không sử dụng GT của ảnh. Ngược lại chọn eps theo GT từng ảnh test hoặc gom toàn train/validation/test để điều chỉnh feature là không hợp lệ. Cấu hình chính phải được khóa trước đánh giá test.

Thêm annotation sidecar không thay pixel/nhãn chuỗi. Nếu phát hiện nhãn sai thực sự, ghi riêng và xử lý bằng version/amendment, kiểm graph; phải đánh giá lại mọi arm trên cùng version trước so điểm. Không bỏ ảnh khó hoặc noise để nâng accuracy.

## 9. Biểu đồ và ảnh minh họa cần xuất sau này

Hiện có [loss](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/loss.png), [accuracy](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/accuracy.png), [CER](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/cer.png) và ảnh validation của baseline. Chúng là kết quả cũ, không là ảnh chạy clustering.

![Ví dụ validation của baseline đã có; chưa tô cụm](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation_examples.png)

Ảnh trên được helper chọn8 lỗi theo edit-distance và8 ca đúng, không là mẫu ngẫu nhiên. Không dùng riêng16 ảnh để suy tỷ lệ lỗi layout. Một nghi vấn ảnh–nhãn đã ghi tại mục2.4; chưa sửa ảnh hay caption gốc.

Khi triển khai, thiết kế mỗi case study gồm crop RGB, mask, bbox component, màu cụm theo tâm y, separator, RGB sau repack, GT và prediction B0/B1/B2. Cluster IDs phải được canonicalize theo trung vị y; màu không tự mang nghĩa “hàng thật”. Với noise dùng màu riêng và vẫn chỉ rõ pixel được bảo toàn/fallback. Overlay gắn image_id/hash/split để tránh ghép nhầm ảnh và prediction.

Mẫu bảng kết quả dự kiến, **chưa chạy**:

| Arm | N | Exact accuracy | CER | one_row/two_rows support | Apply/fallback rate | Added latency |
|---|---:|---|---|---|---|---|
| B0 lịch sử | 646 | 79,57% | 6,53% | 0/0;646 unknown | Không có transform | Chưa đo theo protocol mới |
| B0 chạy lại đối chứng | Cùng cohort đã khóa | Chưa chạy | Chưa chạy | Chưa xác minh đủ layout | Không có transform | Chưa đo |
| B1 projection+repack | Cùng cohort | Chưa chạy | Chưa chạy | Cùng sidecar | Chưa đo | Chưa đo |
| B2 DBSCAN+repack | Cùng cohort | Chưa chạy | Chưa chạy | Cùng sidecar | Chưa đo | Chưa đo |

Biểu đồ cần có: paired accuracy/CER theo arm, coverage/fallback theo layout, added latency, ảnh thành công và thất bại. Nếu fine-tune thì thêm train/val loss, accuracy/CER theo optimizer step. Không vẽ cột cải thiện giả từ bảng chưa chạy.

## 10. Trình tự đề xuất và điểm còn thiếu

1. **Giữ baseline và lấy artifact thiếu:** giữ notebook/log/weights cũ; lấy summary.json, checkpoint SHA và predictions_validation.csv từ Drive khi triển khai. Hiện project có metrics tổng và output notebook, chưa có CSV prediction đầy đủ646 để audit từng lỗi ngoài Colab.
2. **Khóa câu hỏi và bằng chứng lỗi:** xác minh lại ca ảnh–nhãn nêu trên, review layout/cut trên mẫu train/validation; không sửa source trong lượt nghiên cứu. Chưa có căn cứ gọi132 lỗi là row-order errors.
3. **Pilot component có giới hạn:** sau khi được yêu cầu triển khai, thử mask/CC trên mẫu nhỏ đã chọn và render overlay. Nếu không giữ được foreground/Đ hoặc không có separator an toàn, dừng nhánh repack; không mở sweep toàn tập.
4. **Inference ablation B0/B1/B2:** cùng checkpoint/646 validation; đủ image_id mapping, timing và fallback accounting. Chưa cần train mới.
5. **Chỉ fine-tune matched arms khi cần:** ghi distribution shift và nguồn initializer; không trộn generated/model/resolution cùng lúc.
6. **Phương án dự phòng:** chỉ mở YOLO ký tự khi nhãn ký tự đã đủ điều kiện và có ngân sách annotation. Data6 không tự động được nhận lại.
7. **Freeze rồi test:** giữ test đóng trong nghiên cứu/tune; chạy đánh giá cuối theo protocol khi đã chốt. Không suy accuracy toàn pipeline từ detector và archive8 độc lập.

Môi trường OCR đã có bằng chứng chạy thành công; ưu tiên giữ stack/source commit của baseline, thêm clustering CPU bằng phiên bản scikit-learn tương thích được resolve ở bước triển khai. Các trang stable đọc hôm nay hiển thị phiên bản mới hơn stack cũ: không cài latest vào môi trường OCR rồi gọi đó là cùng môi trường. Chưa chọn pin sklearn hoặc xác nhận forward/runtime mới trong lượt này.

Đóng góp khoa học có thể kiểm chứng là **thiết kế feature, gate, xử lý noise/fallback và bằng chứng lợi ích/giới hạn của clustering trên biển một/hai hàng Việt Nam**. Dùng DBSCAN/K-means có sẵn không tự tạo thuật toán mới; cần ablation và error analysis, chưa có bảo đảm cải thiện.

## 11. Tài liệu tham khảo

1. Ester, M.; Kriegel, H.-P.; Sander, J.; Xu, X. 1996. *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.* KDD. [Bản gốc AAAI](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf).
2. Gao, F.; Cai, Y.; Ge, Y.; Lu, S. 2020. *EDF-LPR: a new encoder–decoder framework for license plate recognition.* IET ITS14(8),959–969. [DOI10.1049/iet-its.2019.0253](https://doi.org/10.1049/iet-its.2019.0253).
3. Park, Soungsill; Yoon, Hyoseok; Park, Seho. 2019. *Multi-Style License Plate Recognition System using K-Nearest Neighbors.* TIIS13(5),2509–2528. [DOI10.3837/tiis.2019.05.015](https://doi.org/10.3837/tiis.2019.05.015).
4. Stefanović, H.; Veselinović, R.; Bjelobaba, G.; Savić, A. 2018. *An Adaptive Car Number Plate Image Segmentation Using K-Means Clustering.* Sinteza74–78. [DOI10.15308/Sinteza-2018-74-78](https://doi.org/10.15308/Sinteza-2018-74-78).
5. Zheng, L.; He, X. 2011. *Character segmentation for license plate recognition by K-means algorithm.* ICIAP, LNCS6979,444–453. [DOI10.1007/978-3-642-24088-1_46](https://doi.org/10.1007/978-3-642-24088-1_46).
6. Laroca, R. và cộng sự. 2021. *An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector.* IET ITS15(4),483–503. [DOI10.1049/itr2.12030](https://doi.org/10.1049/itr2.12030), [HTML v4](https://arxiv.org/html/1909.01754v4).
7. Bautista, D.; Atienza, R. 2022. *Scene Text Recognition with Permuted Autoregressive Sequence Models.* [Paper và repository tác giả](https://github.com/baudm/parseq), [model commit được run sử dụng](https://github.com/baudm/parseq/blob/1902db043c029a7e03a3818c616c06600af574be/strhub/models/parseq/model.py).
8. Scikit-learn: [DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html), [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html).
9. OpenCV: [connected components API](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html). NAVER: [CRAFT official postprocess](https://github.com/clovaai/CRAFT-pytorch/blob/master/craft_utils.py).
10. Ultralytics: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [detection dataset format](https://docs.ultralytics.com/datasets/detect/).

Các URL `stable`, `4.x`, `main/master` có thể thay đổi; khi triển khai cần pin version/commit. Báo cáo này ghi riêng kết quả baseline đã có và đề xuất chưa chạy; không tạo metric clustering hoặc kết quả OCR mới.
