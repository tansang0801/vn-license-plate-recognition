# Nghiên cứu và kế hoạch QA chất lượng VNLP / archive8

Ngày tra cứu: **04/10/2026**, Asia/Saigon. Phạm vi: nghiên cứu và lập kế hoạch; chưa thực hiện QA mới trên ảnh, chưa sửa ảnh/nhãn/split, chưa chạy model hoặc huấn luyện. Các số dataset bên dưới lấy từ hồ sơ hiện có, không phải phép đo lại trong lượt nghiên cứu.

**Kết luận:** hai dataset có nền tảng cấu trúc và truy vết đủ tốt để chuẩn bị pilot có kiểm soát. Chưa đủ bằng chứng để gọi toàn bộ annotation là ground truth đã xác minh, hoặc dùng benchmark nội bộ để kết luận về camera thực. Ưu tiên tiếp theo là QA ngữ nghĩa trên train/validation, tách chất lượng cho detection và OCR, rồi đóng các vấn đề có hệ thống trước khi chọn preprocessing.

Trong báo cáo, **“Nguồn”** là nội dung được bài/tài liệu hỗ trợ; **“Đề xuất”** là thiết kế điều chỉnh cho dự án, chưa có kết quả thực nghiệm trên hai dataset. Mọi cỡ mẫu, mức ngân sách lỗi và điều kiện gate đề xuất đều là lựa chọn dự án, không phải chuẩn chất lượng phổ quát.

## A. Nguồn tham khảo và mức kiểm chứng

Áp dụng search-first để tìm phương pháp/công cụ có sẵn trước khi đề xuất mã mới; iterative-retrieval để thu hẹp qua ba vòng:

1. Đọc bốn hồ sơ bắt buộc; tìm các nhóm từ khóa integrity, corruption, annotation errors, near duplicates, synthetic OCR, agreement và sampling.
2. Thu hẹp vào paper gốc, toàn văn, repository tác giả và tài liệu chính thức; tìm riêng vấn đề bbox, transcript, review độc lập và khoảng tin cậy.
3. Đối chiếu phiên bản, nơi công bố và khả năng áp dụng; loại blog/checklist chung, phương pháp tự xóa nhãn và kết luận không có bằng chứng. Kiểm thêm REC✓D mới để tránh chỉ dựa vào tài liệu cũ.

Ví dụ truy vấn tái lập: `site.arxiv.org object detection label errors`, `site.arxiv.org datasheets for datasets`, `site.aclanthology.org inter coder agreement`, `site.itl.nist.gov binomial proportion Wilson confidence interval`, `site.pillow.readthedocs.io Image verify load`, `site.docs.voxel51.com near duplicates`. Tìm kiếm web có thể thay đổi; khi triển khai cần lưu phiên bản nguồn và ngày truy cập. Không khảo sát registry hoặc cài package trong lượt này vì chưa triển khai phần mềm.

**Trạng thái đọc:** cả 9 bài nghiên cứu bên dưới đều truy cập được toàn văn PDF/HTML và đã kiểm các phần liên quan; ba nguồn kỹ thuật đọc được nội dung chính thức. Không có nguồn trong danh sách cuối chỉ dựa vào abstract. Không có blog được dùng làm bằng chứng phương pháp. “Đọc toàn văn” ở đây là có và đã kiểm phần phương pháp/kết quả/giới hạn liên quan, không có nghĩa thẩm định độc lập toàn bộ bài.

| ID — nguồn gốc, năm, nơi công bố, liên kết | Nguồn: phương pháp và bằng chứng | Dữ liệu, công sức, công cụ | Đề xuất áp dụng và giới hạn |
|---|---|---|---|
| **S01** — Pillow contributors, *Image module: verify/load*, tài liệu chính thức, không ghi năm xuất bản riêng; bản online hiển thị 12.3.0. [API gốc](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.verify). | `verify()` kiểm file mà chưa giải mã pixel; cần mở lại và `load()` để đọc pixel. Đây là hợp đồng API, không phải nghiên cứu hiệu quả QA. | Bytes, format, dimensions; CPU/I/O toàn tập, Pillow; lưu exception và version decoder. | Kế thừa validator hiện có cho cả hai bộ. Decode được không chứng minh ảnh đúng cảnh, rõ biển hoặc nhãn đúng. Không cần viết lại validator đã hoạt động. |
| **S02** — Dan Hendrycks, Thomas Dietterich (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR. [Paper](https://arxiv.org/abs/1903.12261), [PDF](https://arxiv.org/pdf/1903.12261), [mã tác giả](https://github.com/hendrycks/robustness). | ImageNet-C: 15 corruption, mỗi loại 5 mức; đo ảnh hưởng tới classifier. Có mã tái tạo và benchmark noise/blur/weather/digital. | Ảnh; chạy benchmark gốc cần classifier và compute. Dùng taxonomy để review không cần model. | Tách các dạng suy giảm trong ROI/crop. Không chuyển mức severity hoặc metric classification thành cutoff đạt/rớt biển số; không coi corruption tổng hợp là coverage camera thật. |
| **S03** — Ulyana Tkachenko, Aditya Thyagarajan, Jonas Mueller (2023), *ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data*, ICML Workshop on Data-centric Machine Learning Research. [Paper](https://arxiv.org/abs/2309.00832), [HTML](https://arxiv.org/html/2309.00832v1), [benchmark](https://github.com/cleanlab/object-detection-benchmarks). | Tìm missing/mislocated/misclassified boxes bằng prediction ngoài mẫu; COCO-full P@100 0,71/0,57 cho hai detector, so với 0,22/0,17 khi xếp bằng per-image mAP. | Bbox/class và prediction, 5-fold CV, GPU và reviewer; công sức cao hơn review không model. | Dùng taxonomy cho VNLP ngay; scoring chỉ cân nhắc sau pilot. Một class hạn chế nhánh sai class; bbox thừa không được xử lý đầy đủ. Điểm chỉ xếp hàng review, không xác nhận lỗi. |
| **S04** — Curtis G. Northcutt, Anish Athalye, Jonas Mueller (2021), *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks*, NeurIPS Datasets and Benchmarks. [Paper](https://arxiv.org/abs/2103.14749), [HTML v4](https://arxiv.org/html/2103.14749v4), [repo](https://github.com/cleanlab/label-errors). | Confident Learning đề xuất ứng viên, 5 người kiểm; trên 10 benchmark báo mức lỗi trung bình tối thiểu 3,3%. Có trường hợp mơ hồ/không có nhãn thích hợp. | Nhãn classification, prediction ngoài mẫu và nhiều reviewer; cần compute nếu dùng CL. | Cơ sở để kiểm nhãn đánh giá và lưu unresolved. Không suy tỷ lệ lỗi sang hai bộ; không áp CL classification trực tiếp cho chuỗi/bbox. Reviewer bài nhìn nhãn thay thế, nên không lấy đó làm mẫu review mù của dự án. |
| **S05** — Ron Artstein, Massimo Poesio (2008), *Inter-Coder Agreement for Computational Linguistics*, Computational Linguistics 34(4), 555–596, DOI 10.1162/coli.07-034-R2. [ACL](https://aclanthology.org/J08-4004/), [PDF](https://aclanthology.org/J08-4004.pdf). | Phân tích percent agreement, κ/π/α, prevalence, bias và hàm khoảng cách. Tổng quan phương pháp, không đưa cutoff dùng được cho mọi nhiệm vụ. | Ít nhất hai annotation độc lập cùng đơn vị; chi phí review đôi; bảng confusion và công cụ thống kê. | Dùng κ/α cho layout/rubric/readability, kèm agreement thô. IoU cho bbox và edit distance cho OCR là điều chỉnh của dự án; bài không chứng minh dùng κ trên tọa độ hoặc toàn chuỗi. |
| **S06** — Jeonghun Baek, Geewook Kim, Junyeop Lee, Sungrae Park, Dongyoon Han, Sangdoo Yun, Seong Joon Oh, Hwalsuk Lee (2019), *What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis*, ICCV, 4715–4723. [Paper](https://arxiv.org/abs/1904.01906), [PDF](https://arxiv.org/pdf/1904.01906), [repo](https://github.com/clovaai/deep-text-recognition-benchmark). | Chỉ ra khác biệt subset/filtering/nhãn làm so sánh STR thiếu nhất quán; IC03 có bản 860/867 ảnh, IC13 có 857/1015. Có framework so sánh tái lập. | Manifest, transcript, normalization và danh sách exclusion; review hợp đồng không cần model; benchmark model có compute riêng. | Khóa alphabet, Unicode, subset và metric archive8. Không nhập filtering alphanumeric/lowercase, kích thước hoặc giả định một dòng từ repo; bài chưa định nghĩa thứ tự đọc biển hai hàng. |
| **S07** — Max Jaderberg, Karen Simonyan, Andrea Vedaldi, Andrew Zisserman (2014), *Synthetic Data and Artificial Neural Networks for Natural Scene Text Recognition*, Workshop on Deep Learning, NIPS; arXiv 1406.2227. [Trang tác giả và BibTeX](https://www.robots.ox.ac.uk/~vgg/publications/2014/Jaderberg14c/), [PDF](https://arxiv.org/pdf/1406.2227). | Sinh text với font, màu/nền, phối cảnh, blending, noise/blur/JPEG; chứng minh hiệu quả trên scene-text benchmark thật. Có code/data qua trang tác giả. | Khi tái tạo cần generator và tham số; QA archive8 chỉ cần ảnh generated, transcript và lineage. | Kiểm đa dạng và độ đúng render, tách real/generated. Thành công với text tiếng Anh không xác nhận synthetic archive8, chữ Đ hoặc hai hàng; kích thước render trong bài không là minimum OCR. |
| **S08** — Björn Barz, Joachim Denzler (2020; preprint 2019), *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*, Journal of Imaging 6(6), 41, DOI 10.3390/jimaging6060041. [PDF nhà xuất bản](https://mdpi-res.com/d_attachment/jimaging/jimaging-06-00041/article_deploy/jimaging-06-00041-v2.pdf?version=1592375970), [ciFAIR tác giả](https://cvjena.github.io/cifair/). | Retrieval ứng viên và kiểm cặp thủ công; CIFAR test có khoảng 3,3%/10% ảnh duplicate, gồm overlap và nội bộ test. Exact pixel không đủ. | Ảnh, feature/index và người kiểm cặp; dùng CNN trong bài cần train. | Kiểm cả full-image/ROI, cùng cảnh và derivative. Hash không chứng minh hết leakage; không sao chép tiêu chí dừng sau 20 cặp khác nhau hay dùng một reviewer như bảo đảm recall. |
| **S09** — Voxel51, *FiftyOne Brain: exact/near duplicates and leaky splits*, tài liệu chính thức, không ghi năm xuất bản riêng; bản online hiển thị 1.22.1. [Docs gốc](https://docs.voxel51.com/brain/index.html). | Exact bằng filehash, near bằng embedding và similarity index; docs nói threshold thay đổi theo data/model, có false positive/negative. Cung cấp API/views, không chứng minh recall trên VNLP. | Metadata/ảnh; exact dùng CPU, embedding cần model, index và tài nguyên thêm; App hỗ trợ review. | Công cụ xem queue/slices tùy chọn. Không gọi API near mặc định trong pha cấm model; không dùng operator xóa duplicate. Ưu tiên hash/code sẵn và gallery nhẹ trước khi thêm dependency. |
| **S10** — Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé III, Kate Crawford (2021; preprint 2018), *Datasheets for Datasets*, Communications of the ACM 64(12), 86–92. [Paper v8](https://arxiv.org/abs/1803.09010), [PDF](https://arxiv.org/pdf/1803.09010). | Hồ sơ composition, collection, labeling, use, maintenance; phát triển qua phản hồi và ví dụ dataset. Là phương pháp tài liệu hóa, không thử nghiệm chứng nhận chất lượng. | Manifest, nguồn/lineage, sampling và hướng dẫn annotation; cần công curator, không GPU. | Bổ sung coverage, Type unknown, provenance/license và giới hạn sử dụng. Datasheet tốt không thay kiểm ảnh hay đo tỷ lệ lỗi. |
| **S11** — NIST/SEMATECH, *e-Handbook of Statistical Methods §7.2.4.1: Confidence intervals*, tài liệu thống kê chính thức, không ghi năm riêng trên trang. [Nguồn gốc](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). | Wilson interval và exact binomial khi ít lỗi/mẫu nhỏ; có phương trình và ví dụ kiểm chứng. | Mẫu xác suất, số lỗi và mẫu số; chi phí compute thấp, reviewer quyết định chi phí chính. | Báo uncertainty của tỷ lệ lỗi từng dân số/split. Không áp CI nhị thức đơn giản cho risk queue, mẫu cluster hoặc mẫu phân tầng không trọng số; tổng thể hữu hạn có thể dùng hypergeometric. |
| **S12** — Sarina Penquitt, Jonathan Klees, Rinor Cakaj, Daniel Kondermann, Matthias Rottmann, Lars Schmarje, *From Label Error Detection to Correction: A Modular Framework and Benchmark for Object Detection Datasets*, arXiv preprint (2025), **bản v2 30/01/2026**; chưa xác minh nơi xuất bản phản biện. [HTML v2](https://arxiv.org/html/2508.06556v2), [metadata](https://arxiv.org/abs/2508.06556), [repo tác giả](https://github.com/JonathanKlees/rechecked). | REC✓D tách thu thập bbox và validation bằng nhiều annotator/microtask; v2 báo ít nhất 18% missing/inaccurate pedestrian labels ở KITTI; phương pháp tự động vẫn bỏ sót tới 66% lỗi. | Box candidates, review nhiều người; pipeline đầy đủ có detector. Review thủ công không cần model. | Tách localization, completeness và ambiguity cho VNLP. Không nhập tỷ lệ KITTI hay yêu cầu 11 người/object thành chuẩn dự án. Chỉ dùng v2: abstract v1 từng nêu 24%, không trộn hai phiên bản. |

**Nên đọc đầu tiên:** S12 để thấy giới hạn của phát hiện lỗi tự động và thiết kế phân xử; S06 cho hợp đồng OCR; S05 cho đo đồng thuận; S11 cho lấy mẫu/độ bất định; S08 cho near duplicate/leakage. S03 hữu ích khi sau này muốn thêm model để ưu tiên queue.

## B. Đối chiếu với audit hiện có

Đã đọc trước khi nghiên cứu:

- [Báo cáo VNLP](vnlp_data_processing_report.md).
- [Hợp đồng archive8](archive8-ocr-contract.md).
- [Delivery OCR](../artifacts/archive8-ocr-delivery-20261003-v001/REPORT.md).
- [Audit 04/10](../artifacts/dataset-process-audit-20261004-v001/REPORT.md).

Đọc bổ sung ghi chú quality VNLP và phase 05 cũ để nhận diện tài liệu tái dùng. Phase 05 đề cập data1–data6: chỉ tái dùng nguyên tắc ROI/provenance, không đưa data6 trở lại phạm vi archive8. Kế hoạch hiện tại không tự đổi lựa chọn preprocessing S8 đã phê duyệt.

| Chủ đề | Đã có bằng chứng | Còn thiếu / việc cần làm |
|---|---|---|
| Integrity/schema | VNLP 37.297 nguồn → 37.229 xuất; OCR 12.190 nguồn → 10.797 xuất. Decode/hash/schema/lineage và independent validators đạt. | Không cần audit cấu trúc lại từ đầu nếu snapshot không đổi. Kiểm hash đầu vào QA và validator sau amendment; xem nội dung ảnh/nhãn mới trả lời chất lượng ngữ nghĩa. |
| Bbox | VNLP class 0, đúng một box/ảnh; round-trip sai số rất nhỏ, overlay có xác nhận. | Chưa có ước lượng ngẫu nhiên về lệch box, box quá rộng/hẹp, thiếu biển thứ hai, class/object sai. Overlay signoff không chứng minh mọi ảnh đã review độc lập. |
| Transcript | OCR xuất đúng CSV/hợp đồng NFC; alphabet 34 ký tự giữ Đ. 9 ảnh quarantine; các nhãn còn lại `source_unreviewed`. | Kiểm đọc mù, chữ mơ hồ, crop thiếu ký tự và thứ tự hàng. VNLP có 37.206 chuỗi `structure_valid_unverified`, 23 verified: đây là metadata chuỗi, không phải thống kê bbox đúng/sai. |
| Image quality | Có tín hiệu/ghi chú chất lượng và review có mục tiêu trước đây; ảnh giữ nguyên byte/kích thước. | Cần metric riêng full-image và plate ROI/crop, khả năng định vị/đọc của con người; chưa có cutoff chất lượng đã calibration cho từng nhiệm vụ. Không nhập ngưỡng Laplacian cũ làm gate. |
| Layout | Trong 33.507 VNLP train/val, 33.236 layout chưa xác minh; các giá trị còn lại phần lớn heuristic/quan sát chưa có human signoff. | Xác minh layout thật; không dùng folder hoặc OCR Type làm truth. Val mới có 15/13 ảnh mang giá trị một/hai hàng, chưa đủ kết luận slice. |
| Duplicates/leakage | Split theo toàn graph, giữ node loại làm cầu nối. VNLP có 31 same-byte, 436 near-variant, 16.359 same-plate edges. OCR kiểm bytes/pixels/transcript/filename/near-cropped; 0 overlap theo tín hiệu kiểm. | Scene/session/camera/vehicle ID chưa đầy đủ; typo transcript có thể che liên hệ. Near hash có thể bỏ sót crop khác hoặc perspective. Same transcript là grouping bảo thủ, không chứng minh cùng xe. |
| Real/generated | OCR train 5.236 cropped + 4.252 generated; val 655, test 654 đều cropped. 1.140 synthetic thuộc group eval đã loại. | Chưa kiểm chất lượng render/font/Đ, diversity, generated-only lineage; cần báo distribution riêng. Generated nhiều không tự tăng số cảnh thật độc lập. |
| Coverage | VNLP lệch nguồn đăng kiểm; audit cấu trúc từng thấy prefix 36 chiếm 74,24% trong dân số chuỗi hợp lệ lúc đó. OCR J chỉ 4 lần train, không có val/test; I/O/W không xuất. | Không đồng nhất prefix với nơi chụp. Thiếu bằng chứng night/weather/camera mới, negative/multiple plates; không thể đánh giá J từ eval hiện hành. |
| Cross-dataset | Sáu chuỗi chung được phát hiện, đều train/train. | Chưa matching crop OCR với frame detector; không chứng minh nguồn độc lập hoàn toàn. Cần audit cross-dataset theo pixel/crop/lineage trong pha phù hợp. |
| Evaluation/runtime | Test niêm phong; train/val riêng; adapter/runtime và resolver còn thiếu. | QA dữ liệu không thay smoke test loader. Bảng layout trong ZIP cũ cần amendment hiệu lực; protocol kế thừa có trường cũ phải resolve từ S8 cha. |

Mẫu 320 VNLP trước đây và 5 ca mismatch là **mẫu ưu tiên rủi ro**. Không tính `5/320` thành tỷ lệ lỗi dân số hoặc coi kết quả đó là audit nhãn detection.

## C–D. Quy trình ưu tiên và đầu ra từng bước

### Quy tắc chung trước khi thực hiện

Pha QA development chỉ truy cập **train/validation**: VNLP 29.784/3.723; archive8 real 5.236/655 và generated train 4.252. Test giữ ngoài review UI, sample frame và lựa chọn cutoff. Các kiểm tra leakage với test, nếu cần, thuộc pha kiểm định benchmark riêng do curator xử lý; không mở ảnh test trong development.

Khóa `qa_protocol.json` gồm input hash, dataset version, split allowlist, annotation guideline version, seed, sampling frame, inclusion probability, reason codes, người review, estimand và kế hoạch mở rộng. Tách hai sổ:

- **R — mẫu xác suất:** ước lượng tỷ lệ lỗi nhãn/chất lượng trong một dân số xác định.
- **Q — queue rủi ro:** tìm lỗi, phân tích nguyên nhân và đo yield; không ước lượng tỷ lệ lỗi toàn bộ.

Mọi cờ máy chỉ sinh đề nghị review. “Không có cờ” không có nghĩa đã được người xác minh; lưu `not_reviewed` riêng với bốn mức rubric. Không dùng chuỗi plate-format hợp lệ hoặc prediction làm đáp án.

Các ca đã quarantine/rejected nằm trong backlog nguồn riêng, ngoài dân số R của bản xuất. Có thể lập kế hoạch phân xử chúng bằng ID/SHA gốc, nhưng không cộng lượt xem backlog vào mẫu số ước lượng lỗi train/val; không tự nhận lại chúng vào split.

### QA detection VNLP

| Ưu tiên / bước | Mục tiêu và cách kiểm | Metric / lấy mẫu | Bằng chứng phải lưu | Khi chuyển hoặc mở rộng review thủ công |
|---|---|---|---|---|
| **D0 — hợp đồng bbox** | Chốt target `plate`: biên biển, có/không gồm khung đỡ; visible/amodal khi che; biển cắt biên, không đọc được; quy tắc mọi biển xuất hiện. Ví dụ train gồm biển, vùng không phải biển và ca mơ hồ; không gọi vùng nền là ảnh negative đã có. | 30–50 ảnh calibration đa điều kiện, hai reviewer; không dùng làm mẫu R đánh giá cuối. | Guideline, ví dụ, blind annotations, discrepancy log; đánh dấu `annotation_complete`. | Reviewer hiểu khác biên/đối tượng → sửa guideline trước review chính. Chưa rõ target thì không phán bbox sai chỉ bằng IoU. |
| **D1 — toàn bộ kiểm máy** | Nối ID/SHA/version; kế thừa decode/schema/split PASS. Lập inventory dimensions/box count/source, phân bố box area/short side/border contact. Nếu cần metric thì đọc train/val, không sửa ảnh. | 100% train/val; counts, missing joins, box geometry, source px. Đây là phân tích không model. | Input contract, manifest fingerprint, code/config/version, logs và metric table có scope. | Mismatch/hash/schema mới → chặn QA bản đó; box bất thường chỉ vào Q. Không suy bbox hợp lệ hình học = đúng object. |
| **D2 — chất lượng theo ROI** | Đo full-image và ROI riêng: blur proxy, luminance quantiles/dispersion, vùng cực tối/sáng theo cấu hình, contrast; ghi kích thước biển. Xem noise/JPEG/glare/occlusion/perspective và biên thật ở native pixels. | 100% metric khả thi; quantiles theo source/layout đã xác minh, không score tổng. R và Q ở D3; metric null nếu ROI quá nhỏ/không ổn định. | ROI geometry/rounding, units, decoder, formula, flags; review ảnh gốc + overlay + crop không che nội dung. | Tail/outlier, border contact, metric bất đồng với mắt hoặc null → Q; lấy cả ảnh không flag để tìm false negative. |
| **D3 — annotation và completeness** | Vòng 1 ảnh nguyên không filename/transcript/bbox nguồn: tự đếm mọi biển, đánh layout/quality và vẽ box. Vòng 2 mới bật bbox nguồn để so; không đọc được chữ vẫn có thể đúng detection. | R riêng train/val; Q theo source, small ROI, blur/glare, border, layout unknown, review ngoại lệ. Báo lỗi/ảnh và loại lỗi/object; bbox thiếu/thừa, class semantic sai, tỷ lệ chưa phân xử. | Annotation mù, overlay sau reveal, box nguồn/reviewer, reason và confidence, ảnh/SHA. | Bất đồng số biển/biên; có vẻ biển thứ hai; label gắn nhầm vùng hoặc có pattern lỗi → R2/adjudicator và mở rộng cùng nguyên nhân. |
| **D4 — đồng thuận và phân xử** | Hai người độc lập trên phần R đủ lớn và toàn ca Q mơ hồ. Ghép object một-một, kiểm unmatched; R3 xử ca không đồng thuận bằng guideline/ảnh. | Count agreement, unmatched rate; IoU distribution, median/P10 và sai số cạnh chuẩn hóa theo w/h reference đã nêu. κ/α cho layout/rubric kèm confusion. | Hai bộ box trước phân xử, matching rule, quyết định R3 và lịch sử; không ghi consensus trước adjudication. | IoU thấp, box còn cắt biển hoặc bất đồng layout/readability → phân xử. Không đặt IoU 0,5/0,9 thành universal annotation threshold. |
| **D5 — lineage và coverage** | Review cặp near full-frame/ROI khác transcript; tái kiểm các nguồn ngoại lệ S3. Bổ sung source/camera/session nếu chứng minh được; đánh dấu unknown. Lập coverage ma trận theo cảnh dự kiến. | 100% graph/metadata inventory train/val; review Q pairs + sample non-candidates; số group độc lập/slice, verified/unknown, candidate precision; không gọi recall nếu thiếu gold pairs. | Pair gallery, edge type/status/evidence, provenance; slice table và known gaps. | Confirmed train–val dependent group → chặn so sánh đáng tin, lập amendment riêng. Lỗi xuyên nhóm do typo → không chỉ sửa text rồi giữ graph cũ. |
| **D6 — quyết định release QA** | Tổng hợp R/Q, lỗi hệ thống, coverage và các amendment đề xuất; chỉ sau tác vụ thực thi được ủy quyền mới xuất version sửa. Giữ ảnh khó có box xác định được. | Error CI riêng train/val; unresolved, complete annotation, budget và coverage gate. | QA report, changelog, original→amended mapping, validators, chữ ký review và access log. | Chưa giải quyết lỗi completeness/box hệ thống hoặc vượt budget → chưa promotion; giới hạn deployment thì giới hạn kết luận, không che bằng PASS. |

Class 0 đúng không đủ: box có thể bao logo hoặc vùng xe. Ngược lại, ảnh có chữ quá mờ cho OCR nhưng xác định được biên biển vẫn dùng được detection. VNLP metadata transcript không được đổi thành OCR ground truth qua D3.

### QA OCR archive8

| Ưu tiên / bước | Mục tiêu và cách kiểm | Metric / lấy mẫu | Bằng chứng phải lưu | Khi chuyển hoặc mở rộng review thủ công |
|---|---|---|---|---|
| **O0 — hợp đồng đọc** | Giữ NFC, case và Đ; bỏ whitespace/chấm/gạch nối đúng contract. Chốt đọc từng hàng trái→phải, từ hàng trên xuống dưới cho biển bố cục thông thường; ngoại lệ phải review. Không suy Type=layout. | 30–50 crop train calibration, có một/hai hàng, Đ và ambiguity; hai reviewer. | Guideline, raw row transcripts, normalization examples, alphabet/version. | Nguồn transcript có thứ tự khác → chốt policy và amendment, không reorder toàn bộ bằng heuristic. |
| **O1 — toàn bộ kiểm máy** | Kế thừa independent validator; phân bố raw→normalized, độ dài, ký tự/position, source kind, dimensions, ratio, Unicode codepoint. Tách counts real/generated. | 100% train/val; char frequency, #distinct transcripts/groups, length hist, unseen chars; J kiểm toàn bộ occurrences trong train. | Frozen CSV/TSV SHA, char table, normalization diff và config, `Type_unknown`. | Ký tự/case/Unicode mới, collision normalization hoặc path/label mismatch → Q; dạng lạ không tự là nhãn sai. |
| **O2 — chi tiết và crop** | Đo proxy trên crop gốc; xem blur/noise/compression/glare/occlusion/perspective và ký tự sát biên; kiểm có đủ hai hàng. Ước lượng character height bằng đánh dấu thủ công trên sample, không dùng crop height chia tùy ý. | 100% metric khả thi; R/Q O3. Char height px theo row, effective detail/readability rubric, truncation rate, unknown. | Native crop, zoom với scale/method rõ; row polygons/char extent tùy chọn chỉ phục vụ QA, không biến thành nhãn train ngầm. | Mất nét ký tự, hàng dưới bị cắt, I/1 hoặc Đ/D chưa phân biệt → Q/R2. Upscale/sharpen không tạo chứng cứ ký tự nguyên gốc. |
| **O3 — transcript mù** | Không hiển thị filename/CSV/nhãn/model: reviewer gõ raw text theo hàng và ghi vị trí không đọc được. Sau submit mới đối chiếu normalized với source. Marker uncertainty lưu sidecar, không đưa vào TSV/alphabet. | R riêng real train, real val, generated train. Q: rare chars, length/layout outliers, tails, known conflicts, generated-only/unanchored. Exact mismatch và confirmed-error/ảnh; unreadable tách error. | Raw/normalized reviewer/source, row order, unresolved character positions, SHA, review timing. | Mismatch, ký tự mơ hồ, không đủ toàn chuỗi → R2/R3; không chọn ký tự chỉ vì mẫu biển hợp lệ. |
| **O4 — đồng thuận/phân xử** | Hai người tự chép độc lập; R3 xem ảnh và hai phương án, không prediction. Ký tự không thể đọc không ép consensus. | Exact string agreement; raw edit distance, normalized edit disagreement; char confusion chỉ trên alignments xác định; row-order disagreement, unresolved. | Hai transcript trước adjudication, alignment và normalization version; evidence/reason từng sửa. | Bất đồng Đ/D, O/0, I/1, B/8, row order hoặc crop thiếu → review. CER giữa người là bất đồng, chưa là accuracy đối với truth. |
| **O5 — generated/lineage/coverage** | Kiểm image render có đúng transcript, đủ ký tự/hàng, không font thay glyph Đ. So distributions real/generated; kiểm generated-only và anchor relation chỉ là candidate. Candidate matching với VNLP train/val nếu có lineage hợp lệ. | Metadata/hash toàn train/val; random generated R và Q theo render family. Tỷ lệ nguồn/group, font/background nếu biết, layout/length/char distributions và unknown. | Render family/seed/anchor evidence nếu có; pair gallery, distribution tables, graph proposal. | Lỗi render cùng font/template → review toàn family; không tăng synthetic tỷ trọng để bù coverage real mà không đánh giá riêng. |
| **O6 — quyết định release QA** | Tách crop khó đọc được khỏi nhãn chưa biết và crop không đủ thông tin cho full-string OCR. Sau sửa text phải replay grouping toàn graph trong version mới, giữ generated ngoài eval. | CI confirmed errors từng dân số; ambiguous/missing-content rate; real eval adjudication completeness. | QA report, change proposals và version lineage; validator sau sửa ở lượt triển khai. | Lỗi normalization/row order có hệ thống, generated semantic sai hoặc lineage thay → chặn promotion cho tới amendment được kiểm. |

### Metric ảnh: chỉ dùng để định vị rủi ro

**Đề xuất của dự án:** lưu `Var(Laplacian(gray))` hoặc Tenengrad như blur proxy với channel, bit depth, native scale, kernel/border và công thức cố định; luminance median/P05/P95; contrast như P95−P05; dimensions và plate short side. Không đưa một con số cutoff vào báo cáo như chuẩn quốc tế. Các phép đo này không phải detector chất lượng đã được kiểm chứng bởi S02.

Noise/texture có thể làm gradient cao dù ký tự kém; ROI gồm khung/nền làm contrast tăng; ảnh tối toàn frame vẫn có biển sáng; highlight pixel không chứng minh sensor clipping. Ước lượng noise không tham chiếu phụ thuộc vùng/texture; compression metadata hoặc file size không xác nhận artifact. Các trường này có thể lưu `unknown` và kiểm mắt thay vì thêm metric thiếu tin cậy.

Occlusion, crop completeness và perspective ưu tiên nhãn người: không/nhẹ/nặng/không xác định, cùng evidence. Chỉ ước lượng góc/homography khi có corner annotation đáng tin; aspect ratio một mình không đo được góc chụp hoặc số hàng.

Ảnh 1920×1080 có ROI nhỏ vẫn ít chi tiết. Crop đã upscale có nhiều pixel nhưng stroke mờ; không có ảnh gốc/lineage thì ghi `upscale_history=unknown`, `effective_detail=unverified`. Dùng native pixels để xem mất nét, cho phép phóng to có ghi phương pháp hiển thị; không xem nội suy là thông tin mới. Sau này, lựa chọn resize/rectification phải kiểm trên train/val, không lấy pixel cutoff từ test.

## D bổ sung. Lấy mẫu, độ bất định, đồng thuận và review mù

### Hai mục đích lấy mẫu phải báo riêng

**Mẫu R:** chọn ngẫu nhiên không hoàn lại từ danh sách ảnh hợp lệ đã khóa, seed cố định, **riêng từng split và source kind**. Mẫu số là ảnh, estimand là tỷ lệ ảnh có ít nhất một lỗi annotation đã xác nhận. Báo thêm tỷ lệ từng loại lỗi, tỷ lệ mơ hồ và số group độc lập. Tỷ lệ lỗi/object là estimand khác; VNLP có thể phát hiện thêm object chưa được gán nên không dùng số bbox nguồn làm mẫu số completeness.

**Mẫu Q:** ưu tiên tiny ROI, blur/glare tails, border, aspect/length lạ, layout unknown, rare characters, review ngoại lệ, near pairs, generated template. Có thể phân tầng 20–30 ca/tầng cho discovery; số này là effort budget. Các flag chồng lấp phải dedupe bằng image ID; mỗi review lưu nhiều reason. Ghi yield = lỗi xác nhận/số đã review queue, không gọi là prevalence.

Giữ ảnh không flag trong R. Lấy một ảnh/group sẽ làm giảm cơ hội chọn ảnh từ group lớn; nếu dùng cách đó cần estimand nhóm hoặc inclusion probability/trọng số rõ. Đề xuất R ban đầu là SRS ảnh trong mỗi dân số để đơn giản; review quan hệ theo nhóm là queue riêng. CI hiệu năng model sau này phải xét phụ thuộc nhóm, không nhầm với CI audit nhãn hiện tại.

### Cỡ mẫu và cách báo uncertainty

S11 hỗ trợ Wilson/exact binomial. **Các phép tính dưới đây là minh họa do dự án tính**, không phải cỡ mẫu đặc thù CV từ bài:

- Với tỷ lệ chưa biết, sai số xấp xỉ ±5 điểm phần trăm, mức 95%: `n0 = 1.96² × 0.5 × 0.5 / 0.05² ≈ 384.16`, làm tròn **385**. Công thức là xấp xỉ worst-case để lập kế hoạch, không bảo đảm phát hiện lỗi hiếm.
- Nếu SRS trực tiếp trên toàn 33.507 VNLP train/val hoặc 5.891 real OCR train/val, finite-population correction cho khoảng **380/361** ảnh. **Không áp các số đó cho từng split**, và không cộng generated vào mẫu số real. Kế hoạch thực tế bên dưới tách split để không bị train áp đảo.
- Nếu 0 lỗi trong 300 quan sát theo giả định nhị thức, cận trên một phía 95% là `1−0.05^(1/300) ≈ 0.994%`; 0/600 cho khoảng **0.498%**. Cần 299/598 quan sát không lỗi để có cận tương ứng dưới 1%/0,5%. Không kết luận “dataset không có lỗi”.
- Wilson **hai phía** và exact **một phía** có cận khác nhau: ghi phương pháp, mức và phía trong báo cáo. Với mẫu nhỏ/ít lỗi ưu tiên exact; với SRS không hoàn lại mà sampling fraction lớn, dùng CI hypergeometric hữu hạn hoặc census. Không mặc nhiên dùng interval nhị thức cho mẫu cluster/phân tầng không trọng số.
- Nếu lấy mẫu phân tầng không cân theo population, báo `p_hat = Σ (N_h/N) p_hat_h`, cùng uncertainty theo thiết kế; không dùng `Σ errors/Σ samples` làm tỷ lệ tổng. Khoảng tin cậy của từng split không tự thành khoảng chung.

Mơ hồ/unresolved không được tính như “đúng”. Báo `e/n` lỗi xác nhận và `(e+u)/n` nếu tất cả unresolved là lỗi, cùng `u/n`; CI chỉ mô tả sampling uncertainty, không bao phủ lỗi reviewer. Dùng cả đánh giá mù đôi và adjudication để kiểm sai lệch reviewer.

Chốt trước vòng lấy mẫu và điều kiện mở rộng. Không lấy thêm mẫu đến khi một CI 95% vừa đạt rồi dùng CI đó như thể chỉ có một lần kiểm. Sau remediation, lấy **mẫu xác suất mới** chưa dùng tìm lỗi, hoặc dùng thiết kế sequential hợp lệ và khai báo rõ.

### Khi nào mở rộng hoặc kiểm toàn bộ

1. Mọi lỗi hard/schema/hash và conflict exact-image phải được giải quyết; checks máy chạy toàn dân số phù hợp.
2. Một lỗi gây ảnh hưởng có hệ thống như sai thứ tự hàng, nhầm glyph Đ, bbox dùng sai biên hoặc bảng nhãn lệch dòng → rà toàn phạm vi liên quan, kể cả khi phát hiện từ một ca. Hai lỗi cùng pattern trong reviewer sample là tín hiệu mở rộng Q theo nguồn/template/session, **không phải test thống kê**.
3. Review toàn bộ rare-character occurrences, nhóm conflict đã biết và generated family có lỗi render. Không cần chờ tỷ lệ lỗi tổng cao.
4. Nếu R cho cận trên vượt ngân sách lỗi đã khóa hoặc unresolved đáng kể → chưa đạt gate; tìm nguyên nhân, sửa theo version ở lượt thực thi rồi audit mới. Nếu chỉ CI còn rộng, tăng mẫu theo thiết kế đã định trước.
5. Validation OCR chỉ 655 real crops: census khả thi hơn tiếp tục tranh luận về cỡ mẫu. Detection train lớn dùng R+Q trước; không cần review toàn bộ 29.784 ảnh để bắt đầu pilot có giới hạn.

### Tổ chức review mù và đo đồng thuận

Curator tạo ID ngẫu nhiên, bỏ filename/path/source label/split/predictions/quality score khỏi giao diện vòng 1. Detection vẫn xem nguyên ảnh để tìm object bị bỏ sót; OCR vẫn xem crop native và hai hàng. Reviewer biết task/guideline nhưng không biết ca thuộc R hay Q. Không hoàn toàn che được nội dung bối cảnh nhìn thấy trong ảnh; ghi giới hạn này.

Mỗi người submit độc lập, không xem đáp án người kia. Sau đó mới reveal nhãn nguồn để chẩn đoán và phân xử. R3 ghi guideline/evidence, không bỏ lịch sử khác nhau để làm agreement cao giả. Nếu thiếu reviewer thứ hai, ghi “single-review”, không gọi độc lập đôi.

Detection: matching object một-một, báo unmatched trước khi IoU; có box sát nhau thì curator xác minh matching. Sai lệch cạnh có dấu: `(x_left_A−x_left_B)/w_ref`, tương tự cạnh phải và y theo `h_ref`, ghi reference. Với biển nhỏ, vài pixel có thể làm IoU giảm mạnh; báo cả px và normalized. Chỉ class0 thì κ class không có giá trị chứng minh localization.

OCR: báo exact agreement raw và normalized; `d(A,B)/max(1,|A|,|B|)` là **normalized edit disagreement đối xứng**. Nếu dùng `CER(A→B)=d(A,B)/|B|`, phải ghi chiều/reference; chưa có ground truth adjudicated thì đây là disagreement. Sau adjudication, CER nguồn so với reference mới mô tả sai lệch nhãn. Không gộp nguyên chuỗi thành hàng nghìn class rồi lấy κ tổng.

Layout/readability/rubric: percent agreement, confusion, κ cho hai người hoặc α với distance phù hợp nếu nhiều người/missing. Ghi prevalence và uncertainty; không dùng cutoff κ cố định 0,8 như chuẩn phổ quát. Calibration yếu hoặc bất đồng theo nguồn/layout cần làm rõ guideline trước promotion.

## E. Rubric riêng cho từng nhiệm vụ

Rubric là **đề xuất**; đánh giá nhãn và chất lượng ảnh trên hai trục, rồi mới quyết định disposition. Một ảnh cùng lúc `detection=difficult_valid`, `ocr=quarantine` là hợp lệ. `not_reviewed` là trạng thái bằng chứng riêng, không mặc định là “đạt”.

| Mức | Detection VNLP | OCR archive8 | Hành động đề xuất |
|---|---|---|---|
| **Đạt** | Xác định được target và biên theo guideline; mọi biển thuộc phạm vi đã gán; box đúng object/class. | Toàn chuỗi quan sát được, raw/normalized transcript và thứ tự hàng được xác nhận; crop đủ nội dung. | Giữ; lưu verified status và người/evidence. Không nâng toàn dân số thành verified từ sample. |
| **Khó nhưng dùng được** | Nhỏ, mờ, tối, nghiêng hoặc che nhưng vẫn gán box tin cậy theo visible/amodal policy; chữ có thể không đọc được. | Có suy giảm nhưng hai người vẫn đọc được toàn chuỗi độc lập, không phải đoán từ format; adjudication nếu cần. | Giữ và tag slice khó; tránh lọc mất hard cases. |
| **Cần review** | Biên/số biển không thống nhất, nghi box lệch/thừa/thiếu; policy truncation chưa rõ; cờ máy chưa phân xử. | Transcript–ảnh không khớp, glyph/Unicode/row order chưa chắc, nghi crop cắt; lineage/render family chưa rõ. | Vào queue; label nghi sai chưa dùng như truth đã xác nhận. Cờ máy đơn lẻ không tự cách ly toàn bộ ảnh. |
| **Cách ly** | Corrupt/mismatch hard; target/biên không thể xác định theo policy; annotation conflict chưa thể giải quyết. | Crop thiếu phần chuỗi hoặc ký tự không đủ bằng chứng để có đáp án duy nhất; corrupt, conflict nhãn/lineage chưa giải quyết. | Ngoài release supervised tương ứng cho đến xử lý; giữ nguồn và reason. Không đổi thành negative hay bịa ký tự; challenge/unreadable task riêng cần protocol khác. |

Nhãn có lỗi rõ nhưng sửa được đi qua `needs_review → proposed_correction → adjudicated` rồi mới trở lại rubric phù hợp. Không “cách ly vì model dự đoán sai”; chất lượng khó và lỗi annotation là hai vấn đề khác nhau.

## F. Hai phương án thực hiện

### F1 — tối thiểu trước pilot

Mục tiêu là phát hiện lỗi hệ thống và có ước lượng ban đầu; không chứng nhận tất cả nhãn sạch.

| Hạng mục | VNLP | archive8 |
|---|---|---|
| Calibration | 30–50 train images, hai người | 30–50 train crops, hai người, real/generated và cả hai layout |
| Mẫu R | **150 train + 150 validation**, SRS riêng | **150 real train + 150 real validation + 100 generated train**, ba dân số riêng |
| Queue Q ban đầu | Khoảng 100 ảnh/pairs theo rủi ro, ưu tiên completeness, tiny/border và ngoại lệ S3 | Khoảng 100 crop/pairs; known flags/rare chars/Đ/row order/generated-only |
| Review thứ hai | Ít nhất 50% R được chọn ngẫu nhiên; mọi ca mơ hồ/sửa/loại và Q khó | Như VNLP; tăng phần đôi khi transcript đọc chưa nhất quán |
| Kiểm máy | Inventory/metric/graph train/val toàn bộ, không chạy model | Inventory/charset/metric/lineage toàn train/val, không chạy model |
| Gate pilot | Không hard error mới; known/systematic annotation errors đã có disposition; guideline usable; CI và unresolved báo đúng; test vẫn sealed | Như detection, thêm Đ/Unicode/row order rõ, generated giữ train-only và không lỗi render hệ thống chưa giải quyết |

150 ảnh một split không bảo đảm lỗi hiếm: 0/150 vẫn có cận exact một phía 95% khoảng 1,98%. Không cộng 150 train và 150 val để tuyên bố từng split dưới 1%. Nếu chưa sửa lỗi rõ, chỉ triển khai QA tiếp, chưa đưa ca đó vào nhãn supervised.

Ước lượng effort giả định: detection 45–60 giây/lượt, OCR 45–90 giây/lượt, 50% lượt R lặp, review đôi calibration, khoảng 50% Q cần lượt hai và thêm 20–30% công phân xử. Khoảng **25–45 reviewer-hours** cho cả hai bộ, chưa gồm setup và mở rộng systemic review. Đây là ước tính kế hoạch, cần bấm giờ calibration để thay bằng số thực; reviewer-hours là tổng giờ công, không phải elapsed time của hai người.

### F2 — đầy đủ hơn trước đánh giá chính thức

- VNLP: **400 R train + 400 R val**; review đôi toàn mẫu R. Q ban đầu khoảng 300 theo nguồn/ROI/layout/near pairs, mở rộng theo nguyên nhân. Nếu muốn chứng minh cận lỗi ≤0,5% mỗi split và quan sát 0 lỗi thì lập trước mẫu khoảng 600/split, không tự tăng đến lúc đạt.
- OCR: **400 real train + census 655 real validation + 400 generated train**, Q ban đầu khoảng 200–300 crop/pairs. Real validation review mù đôi toàn bộ; train/generated R review đôi. Rare chars/known conflicts/template errors kiểm toàn phạm vi liên quan.
- Dữ liệu coverage cần nhãn layout/readability đã xác minh trên đủ group của mỗi slice. Báo số ảnh, group, unknown và CI; slice quá ít chỉ mô tả. Bổ sung bộ nguồn camera/negative/multiple-plate và paired full-frame+bbox+transcript là công việc dataset tương lai, không tự thêm vào split hiện hành.
- Sau khi train/val QA và protocol đã ổn, nếu QA nhãn test cần thực hiện **quy trình mù riêng** bên dưới; test không tham gia chọn preprocessing hoặc calibration metric thresholds.

Budget lỗi đề xuất để lập protocol: validation dùng đánh giá chính thức có **cận trên một phía 95% của lỗi annotation nghiêm trọng ≤1%**; mọi known systemic error và unresolved ảnh dùng làm reference phải giải quyết. Đây là mức quản trị sai số của dự án, không phải chuẩn khoa học; với study so chênh lệch dưới 1 điểm phần trăm, cần budget nghiêm hơn hoặc phân tích sensitivity. Không gọi hai model khác nhau đáng kể chỉ vì noise annotation nằm gần chênh lệch cần đo.

QA development F2 ước khoảng **85–150 reviewer-hours** với review đôi, calibration, Q và phân xử, tùy số lỗi hệ thống. Chi phí test tính riêng; census OCR dễ hơn detector. Review train toàn bộ chỉ ưu tiên nếu có lỗi hàng loạt, nguồn mới hoặc budget/error evidence đòi hỏi.

### QA test riêng, mù và có version

1. Curator khóa guideline đã phát triển trên train/val, sample/census policy, reason code, amendment rule và model/preprocessing protocol trước mở nội dung test. Curator quản lý holdout và access log; team chọn model không nhận gallery test hoặc quality tails dùng để tuning.
2. Reviewer nhận ID ẩn, ảnh và task, không split/source label/model prediction/score. Detection vòng 1 đếm/vẽ toàn ảnh; OCR chép từng hàng. Ít nhất hai người cho OCR census **654 crops** và mọi ca detection ambiguous/sửa/loại.
3. Với VNLP **3.722 test images**, phương án khả thi: review toàn bộ lần 1 để completeness; review lần 2 **mẫu xác suất 20% ≈745 ảnh** cùng mọi ca bất đồng/rủi ro, dùng để ước lượng lỗi còn sót sau vòng 1. Nếu đòi toàn ground truth có hai lượt độc lập thì review đôi 100%; không mô tả phương án 20% như review đôi toàn bộ.
4. R3 phân xử trước khi mở kết quả model. Sửa nhãn giữ bản gốc, SHA, reviewer, guideline và reason; phát hành `test_annotation_v2`/amendment bất biến, không overwrite. Nếu text sửa làm thay grouping hoặc xác nhận leakage, lập dataset/protocol version mới và đánh giá ảnh hưởng; không lặng lẽ chuyển ảnh sang train.
5. Không loại ca chỉ vì model thất bại. Nếu ảnh không thể có truth đáng tin và policy cho phép loại, khai báo trước, lưu accounting cả bản gốc/sửa/cách ly và thay đổi dân số đánh giá. Membership thay đổi phải có version và sensitivity reporting, không chỉ báo score tốt hơn.
6. Niêm phong lại; kết quả QA nhãn dùng để bảo đảm reference, không điều chỉnh preprocessing. Nếu chỉ phát hiện bug sau khi xem prediction, ghi là post-evaluation audit; kết quả đánh giá cũ và version sửa không được trộn.

Effort test giả định: VNLP lần 1 +20% lần 2 ở 45–60 giây/lượt khoảng **56–75 giờ**, chưa phân xử; review đôi toàn bộ khoảng **93–124 giờ**. OCR 654×2 ở 45–90 giây khoảng **16–33 giờ**, chưa phân xử. Không bắt buộc trả giá review đôi toàn detector test trước pilot; lựa chọn thuộc yêu cầu độ tin cậy benchmark chính thức.

## G. /plan thực hiện và điều kiện sẵn sàng

Đây là kế hoạch để thực hiện ở lượt sau; các ô bên dưới **chưa thực hiện**.

| Pha / thứ tự | Việc và công cụ đề xuất | Deliverable tái lập | Điều kiện hoàn tất |
|---|---|---|---|
| **P0 — khóa QA** | Dùng `current_dataset_contract.json`, hash/version, split allowlist; resolve VNLP metadata amendment và S8 cha. Chốt estimand, guideline, sampling/budget. | `qa_protocol.json`, `input_contract.json`, access policy | Đường dẫn/SHA hiệu lực; test ngoài development UI; không nhân đôi audit cấu trúc cũ. |
| **P1 — inventory/metric** | Tái dùng `scripts/archive8_ocr_validate.py`, manifest VNLP và logic hash hiện có. Khi được thực thi: Pillow/OpenCV/NumPy, stdlib CSV hoặc pandas; hashlib/unicodedata. | `quality_metrics.csv`, `coverage_inventory.csv`, `metric_config.json`, environment/code hashes | Join đầy đủ; metric có units/scope; không mutation và không label decision tự động. |
| **P2 — calibration** | Gallery HTML offline nhẹ + công cụ vẽ box/export JSON nếu cần; CVAT tùy chọn sau kiểm workflow. Hiển thị native/full image, blind IDs và nhập raw rows. | Guideline v1, 30–50 ca/dataset, raw independent annotations | Policy bbox/row order/uncertainty rõ; agreement đủ theo mục tiêu và discrepancy có giải thích. |
| **P3 — sample/review** | Python RNG với seed và sample frame đã khóa; tạo R/Q riêng. Không dùng pretrained embedding/model ở pha này. | `sampling_frame.csv`, `sample_R.csv`, `queue_Q.csv`, `review_R1/R2.jsonl` | Sample IDs/π/strata/seed đầy đủ; đủ cả non-flag và source kinds; reviewer submit độc lập. |
| **P4 — adjudicate/analysis** | Matching IoU/edit distance; SciPy hoặc statsmodels nếu đã có và version khóa cho CI; bảng confusion, graph/pair review. | `adjudication.csv`, `agreement.json`, `error_rates.json`, evidence links | Known conflicts, systematic errors và unresolved có disposition; CI đúng design; R/Q không trộn. |
| **P5 — amendment nếu cần** | Chỉ sau khi thực hiện QA và tác vụ sửa được ủy quyền: correction manifest → version derived mới; replay whole graph/validator theo ảnh hưởng, giữ source chỉ đọc. | Change proposal rồi changelog/version mới, original→new labels, validator logs | Không sửa artifact cũ; grouping/split effects rõ; labels/metadata/ROI metrics cùng annotation version. |
| **P6 — gate pilot** | Báo quality/coverage và giới hạn; chuyển sang smoke test loader, sau đó pilot theo S8 ở tác vụ khác. | `QA_REPORT.md`, `qa_gate.json` | Đạt F1; không lỗi hard/systematic tồn đọng trong dữ liệu sử dụng; scope pilot được ghi đúng. |
| **P7 — gate official eval** | Thực hiện F2, QA test mù nếu cần; benchmark runtime/protocol khóa và cohort hiệu lực. | Train/val QA release, test amendment/seal riêng, datasheets | Error budget + reference validity + group policy đạt; các slice claim có evidence; test chưa dùng tuning. |

**Lựa chọn công cụ:** ưu tiên tái dùng validator/manifests và tạo module QA nhỏ chỉ đọc, thay vì dựng pipeline mới. Gallery HTML có ít dependency, phù hợp máy Windows và review mù. FiftyOne hữu ích khi cần lọc slice/pair lớn nhưng là tùy chọn; tránh API sinh embedding ngầm. ObjectLab/REC✓D model-assisted ranking là nghiên cứu cho giai đoạn sau, không nằm trong pha không model. Không cài công cụ, không chạy các lệnh QA và không tạo annotation trong lượt này.

**Dataset sẵn sàng cho bước tiếp theo** khi có đủ bằng chứng cho chính bước đó:

- **Phân tích QA:** snapshot/schema hiện hành khớp, guideline và sample frame train/val rõ; không cần chứng minh model performance trước mới kiểm dữ liệu.
- **Pilot:** F1 có report và disposition, không lỗi hệ thống đã biết bị bỏ mặc, OCR full-string/read-order/Đ đúng contract, generated train-only. Error uncertainty và coverage gaps được thừa nhận. Không yêu cầu mọi ảnh train đã human-verified, cũng không gọi chúng đã verified.
- **Đánh giá nội bộ chính thức:** F2/gate đã khóa đạt; reference val/test được review đủ theo claim; sửa nhãn và lineage có version; runtime/loaders đã kiểm ở tác vụ riêng. Coverage đủ cho những lát cắt thực sự báo cáo, không suy ra readiness camera thực.
- **Kết luận triển khai:** cần bộ đánh giá độc lập gần môi trường sử dụng, gồm camera/session mới, negative/multiple plates/night và cặp detection→crop→OCR với truth đã kiểm. Hai dataset hiện tại chưa cung cấp bằng chứng này; số lượng ảnh hoặc structural PASS không thay thế được.

Khi chưa biết camera/môi trường triển khai, viết datasheet theo miền đã biết và để `deployment_target=not_specified`; không gọi thiếu sót mọi điều kiện tưởng tượng là lỗi dữ liệu. Nếu mục tiêu chỉ TLCN/KLTN benchmark nội bộ, giới hạn kết luận vào VNLP/archive8 chuẩn bị theo protocol đã công bố.

## Cách trình bày trong TLCN/KLTN

Đề xuất mô tả phương pháp: “Nghiên cứu tách kiểm định cấu trúc khỏi kiểm định ngữ nghĩa. Toàn bộ dữ liệu được kiểm hash/schema/giải mã; mẫu xác suất dùng ước lượng tỷ lệ lỗi và khoảng tin cậy, còn mẫu ưu tiên rủi ro dùng tìm lỗi hệ thống. Annotation được review độc lập theo rubric riêng cho detection và OCR, phân xử và lưu provenance. Chất lượng đánh giá được giới hạn theo nguồn, layout đã xác minh và quan hệ nhóm đã biết; test không dùng lựa chọn preprocessing.”

Đoạn này là mô tả **phương pháp đề xuất**. Khi viết báo cáo kết quả, phải thay bằng số sample/reviewer/error/CI/version thực tế; không dùng thì quá khứ cho các bước QA chưa làm. Dẫn S01 cho decode, S03/S12 cho taxonomy bbox, S06 cho OCR contract, S05 cho agreement, S08 cho near duplicates, S10 cho documentation và S11 cho uncertainty. Không tuyên bố một phương pháp “tốt nhất”; lựa chọn ở đây ưu tiên bằng chứng có thể tái lập, ít compute trước pilot và effort reviewer phù hợp.
