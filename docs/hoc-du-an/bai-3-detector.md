# Bài 3 — Detector (phát hiện biển số): tóm tắt bài giảng

> Tài liệu học, không phải nội dung báo cáo. Soạn 22/11/2026. Nguồn: `docs/tieu-luan/noi-dung/chuong-3.md` (v6), `chuong-4.md` (v6), `chuong-1.md` §1.3, §1.7, §1.8.3; `docs/nhat-ky-thuc-nghiem-colab.md`; `artifacts/train-ledger-20261117/` (runs.csv, `diem-yeu-va-cach-xu-ly-tung-lan-train.md`); `artifacts/test-holdout-results/test-m{0,1}-imgsz640-*.json` (chỉ **đọc** file kết quả đã có, không chạy lại test). Mỗi số ghi rõ tập **val** hay **test**; nhãn: **[Đo]** = có trong nguồn, **[Ví dụ tự dựng]** = số minh họa để tính tay, không phải kết quả của đề tài, **[Đề xuất]** = chưa chạy, **[Chưa xác minh]**.

---

## 1. Object detection và YOLO

**Bài toán.** Phân loại ảnh trả lời "ảnh này là gì?"; *object detection* trả lời "có những vật gì, **ở đâu**?" → mỗi vật là một **bounding box** (khung chữ nhật, dạng `x1,y1,x2,y2`) + **nhãn lớp** + **confidence** (độ tin, 0–1). Đề tài chỉ có **1 lớp: `plate`**.

**YOLO ("You Only Look Once")** [chuong-1 §1.3.1]: một mạng duy nhất nhìn cả ảnh **một lần** rồi trả hết khung, thay vì quét hàng nghìn cửa sổ.

Hình dung bằng ví dụ đời thường — *tờ giấy kẻ ô vuông phủ lên ảnh*:
1. Mạng rút đặc trưng ở 3 độ phân giải (nhỏ/vừa/lớn; vật bé được xử lý ở bản đồ mịn).
2. Mỗi **điểm lưới** (grid cell) tự hỏi: "tâm của một biển có nằm gần tôi không? nếu có thì 4 cạnh cách tôi bao xa?" → ra điểm lớp + 4 khoảng cách.
3. **Anchor-free**: không có "khung mẫu" định sẵn (anchor box) để so; điểm lưới đoán thẳng khoảng cách tới 4 cạnh (chuong-1 §1.3.3: Head "không dùng khung neo"). YOLO11 biểu diễn mỗi khoảng cách bằng phân phối 16 giá trị (DFL) thay vì 1 số.
4. Hệ quả: **một biển thật sinh ra nhiều khung chồng nhau** (các điểm lưới lân cận cùng kêu "tôi thấy biển!").

**Confidence + ngưỡng.** Chỉ giữ khung có confidence ≥ ngưỡng. App dùng **0,25** (chuong-3 §3.2.3). Ngưỡng cao → ít khung nhầm nhưng dễ mất biển khó (ví dụ trong chuong-4 §4.4.2: hai biển thật ở xa chỉ đạt 0,38 và 0,36 nên nâng ngưỡng lên 0,40 sẽ mất cả hai).

**NMS (Non-Maximum Suppression)** — dọn khung trùng:
1. Xếp khung theo confidence giảm dần.
2. Giữ khung cao nhất; **xóa mọi khung khác có IoU với nó ≥ ngưỡng NMS** (app: **0,70**, tối đa 300 khung).
3. Lặp với khung còn lại.
Ví dụ: 3 khung quanh cùng 1 biển, conf 0,91 / 0,85 / 0,60, IoU với khung 0,91 là 0,8 / 0,75 → giữ 0,91, xóa 2 khung còn lại. Một biển khác ở xa (IoU 0) không bị ảnh hưởng. Bẫy: hai biển sát nhau/chồng nhau có thể bị NMS xóa nhầm khi ngưỡng quá thấp.

**Letterbox** (tiền xử lý): resize ảnh giữ nguyên tỉ lệ rồi đệm xám 114 cho thành hình vuông `S×S` (640/960/1280), chia 255. Tọa độ khung được đổi ngược về ảnh gốc, rồi **cắt biển từ ảnh RGB gốc** (không cắt từ ảnh đã resize) đưa sang OCR (chuong-3 §3.2.3).

---

## 2. Chỉ số đánh giá — tính tay

### 2.1 IoU (Intersection over Union)
`IoU = diện tích phần giao / diện tích phần hợp` (0 = không chạm, 1 = trùng khít).

**[Ví dụ tự dựng]** Khung thật G = (100, 50, 200, 100): rộng 100, cao 50 → diện tích 5.000. Khung dự đoán P = (110, 55, 210, 105): cũng 100×50 = 5.000.
- Giao: x từ 110 đến 200 = 90; y từ 55 đến 100 = 45 → 90×45 = **4.050**.
- Hợp: 5.000 + 5.000 − 4.050 = **5.950**.
- IoU = 4.050 / 5.950 = **0,681**.

Khung chỉ lệch 10 px mỗi chiều mà IoU đã xuống 0,68 — IoU rất "khó tính" với vật nhỏ. Ý nghĩa: P được tính **đúng (TP)** nếu IoU ≥ τ; ngược lại là **FP**. Biển thật không có khung nào khớp là **FN**.

### 2.2 Precision, Recall
- **Precision** = TP/(TP+FP) — "khung tôi đưa ra, bao nhiêu % là biển thật?" (đo **khung nhầm**).
- **Recall** = TP/(TP+FN) — "biển thật có, tôi tìm ra bao nhiêu %?" (đo **sót**).

**[Đo]** Ảnh đường phố 162 ảnh, 361 biển, D6 @1280, conf 0,25 (chuong-4 Bảng 4.11; nguồn `m1-1280-…json`): TP 256, FP 111, FN 105 → P = 256/367 = **0,698**; R = 256/361 = **0,709**. Kiểm lại: D5 @1280 có TP 259, FP 381, FN 102 → P = 259/640 = 0,405; R = 259/361 = 0,717. ⇒ D6 **giảm FP 70,87% (381→111)**, recall gần như giữ nguyên.

### 2.3 AP, mAP50, mAP50–95
Sắp các khung dự đoán theo confidence giảm dần, đi từng khung, ghi (Recall, Precision) tích lũy → đường cong P–R. **AP = diện tích dưới đường P–R** (dùng "đường bao" để precision không tăng giảm lởm chởm).

**[Ví dụ tự dựng]** Có 4 biển thật. Model đưa 5 khung (đã xếp theo conf), IoU ≥ 0,5 coi là khớp:

| # | conf | Kết quả | TP tích lũy | FP tích lũy | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 | 0,95 | TP | 1 | 0 | 1/1 = 1,00 | 1/4 = 0,25 |
| 2 | 0,90 | TP | 2 | 0 | 2/2 = 1,00 | 2/4 = 0,50 |
| 3 | 0,80 | FP | 2 | 1 | 2/3 = 0,67 | 0,50 |
| 4 | 0,60 | TP | 3 | 1 | 3/4 = 0,75 | 3/4 = 0,75 |
| 5 | 0,40 | FP | 3 | 2 | 3/5 = 0,60 | 0,75 |

Đường bao precision (max precision ở recall ≥ r): recall 0→0,5: **1,00**; 0,5→0,75: **0,75**; 0,75→1: **0** (biển thứ 4 không bao giờ tìm ra).
AP = 0,5×1,00 + 0,25×0,75 + 0,25×0 = **0,6875**. (Ultralytics lấy 101 điểm recall cách đều như COCO nên ra ≈ 0,69; cùng ý nghĩa.)

Bài toán 1 lớp ⇒ **mAP = AP**.
- **mAP50** = AP khi τ = 0,5 (chỉ cần khung "chồng vừa phải").
- **mAP50–95** = trung bình AP ở 10 ngưỡng τ = 0,50; 0,55; …; 0,95 (đòi khung **khít**).

Quay lại ví dụ IoU 0,681: khung đó đúng ở τ = 0,50 / 0,55 / 0,60 / 0,65 và **sai** ở 0,70 → 0,95, tức đúng **4/10** ngưỡng. Vì vậy mAP50 rất dễ bão hòa (≈ 99,5%) còn mAP50–95 (≈ 85%) mới phân biệt được "khoanh khít hay lỏng". Chú ý cách đọc: P và R trong báo cáo Ultralytics lấy tại ngưỡng conf làm **F1 lớn nhất** (và đánh giá ở conf 0,001), **không** phải conf 0,25 của app (chuong-4 §4.1.2). Vì vậy P/R validation (≈ 99,8%) và P/R đường phố (≈ 0,70) không so thẳng với nhau được.

### 2.4 imgsz 640 / 960 / 1280
Ảnh càng lớn → biển nhỏ giữ được nhiều điểm ảnh → tìm ra nhiều hơn, nhưng mạng tính nhiều hơn → chậm. **[Đo]** D6 qua đường chạy của app, CPU máy cá nhân, 162 ảnh đường phố, conf 0,25 (chuong-4 Bảng 4.12; tập phát triển, nhãn phần lớn chưa kiểm thủ công):

| Profile | Precision | Recall | FP/ảnh | Thời gian TB |
|---|---|---|---|---|
| standard640 | 0,423 | 0,349 | 1,06 | 79,3 ms |
| standard960 | 0,595 | 0,571 | 0,86 | 134,8 ms |
| **standard1280** (mặc định từ 15/11/2026) | 0,671 | 0,701 | 0,77 | 250,7 ms |

Đáng chú ý: mô hình **huấn luyện ở 640** nhưng **suy luận ở 1280** vẫn tốt hơn nhiều trên ảnh toàn cảnh, vì biển trong ảnh đường phố chỉ vài chục pixel (ở 640, biển < 20 px bị sót hoàn toàn: R = 0,000, chuong-4 §4.4.2). Cái giá: ~3,2 lần thời gian (251 so với 79 ms). Lưu ý: FP/ảnh ở 640 (1,06) còn **cao hơn** ở 1280 (0,77) và P thấp hơn hẳn (0,423 so với 0,671) — nghĩa là 640 vừa sót nhiều vừa nhầm nhiều trên ảnh đường phố, không phải "640 ít khung nhầm hơn". (Chưa giải thích được nguyên nhân từ nguồn; [Chưa xác minh].)

---

## 3. Chuỗi detector D1 → D6 và lý do từng bước

> **Chính tả tên (hay nhầm):** brief ban đầu ghi "D2–D4 YOLO11n, augmentation B". Theo `runs.csv` và chuong-3 Bảng 3.1: **D2** = YOLO11n (chưa augmentation B, thêm 158 ảnh archive9); **D3** = YOLO11n **+ augmentation B**; **D4** = tinh chỉnh từ D3 với 209 ảnh khó (**bị loại**); D5 và D6 đều tinh chỉnh **từ D3 / D5**, không phải từ D4. Trong nhật ký và các thư mục cũ, **D5 gọi là "M0"** và **D6 gọi là "M1"** (khác M0/M2/F/T4 của OCR!). **App chạy D6** (SHA `cdc80f9f…`), không phải D5 — chuong-4 v6 đã sửa.

Số validation = 3.723 ảnh VNLP (nhãn nguồn), P/R tại F1 lớn nhất (D1 tại conf 0,25), **[Đo]**, chuong-4 Bảng 4.3:

| Lượt | Thay đổi chính | P | R | mAP50 | mAP50–95 (val) | Vì sao ra đời / kết luận |
|---|---|---|---|---|---|---|
| **D1** | YOLO11s (COCO) làm baseline; AdamW, AMP, batch 32 | 99,76% | 99,92% | 99,50% | 84,74% | Mốc cơ sở. Best epoch 12, dừng ở 27/100 (val loss tăng nhẹ sau epoch 12 → dừng sớm). |
| **D2** | Đổi sang YOLO11n (nhỏ hơn: 2,59 triệu so với 9,43 triệu tham số, theo chuong-3 §3.2.1) để chạy CPU; thêm 158 ảnh archive9; SGD, FP32, batch 8 | 99,94% | 99,95% | 99,50% | 84,83% | Cần mô hình đủ nhẹ cho app CPU. **Không so được D1↔D2 trực tiếp** vì đổi cùng lúc kiến trúc + dữ liệu + optimizer + batch. |
| **D3** | + augmentation hình học nhóm B (co giãn 0,7–1,3, xoay ±5°, dịch ±5%, sáng V; tắt lật, Mosaic) | 99,84% | 100,00% | 99,48% | **85,40%** | Giảm lệch khung; hơn D2 0,57 điểm % cùng kiến trúc/dữ liệu/optimizer (1 seed, chưa đo dao động). **Cao nhất trên val**, nhưng *không* giải quyết khung nhầm ngoài đường. |
| **D4** | D3 + 209 ảnh khó (639 khung; 135 ảnh nhãn đề xuất) | 99,87% | 99,98% | 99,47% | 85,15% | **Bỏ**: val giảm 0,25 điểm %; 209 ảnh quá ít, không có ảnh nền. |
| **D5** (= "M0") | Từ D3, thêm 208 ảnh khó + **435 ảnh nền BDD100K** (nhãn rỗng) | 99,88% | 99,97% | 99,50% | 85,27% | Dạy "chỗ này **không** có biển". Trên 109 ảnh nền holdout (BDD, nhãn đề xuất) ở conf 0,25: **khung nhầm 78 → 3**, ảnh có nhầm 61 → 2 (val: mAP50–95 giảm 0,13 điểm %). **Là tác động gộp** của 208 ảnh khó + 435 ảnh nền, không tách được. |
| **D6** (= "M1") | Từ D5, thêm 1.453 ô đường phố 640×640 (817 ô có biển/1.095 khung + 636 ô nền, từ 167 ảnh Wikimedia, do tác giả kiểm), lặp ×3 mỗi epoch; lr 0,001 | 99,81% | 99,97% | 99,45% | 85,04% | Ảnh nền BDD là cảnh nước ngoài nên D5 vẫn nhận nhầm nhiều ở đường phố VN (381 khung / 162 ảnh @1280). D6 → **381 → 111 (−70,87%)**, R 0,717 → 0,709. Chọn epoch 5/10. |

**Test VNLP (3.722 ảnh, mở **một lần** 09/11/2026, ảnh 640, conf 0,001, NMS 0,7; nhãn nguồn)** [Đo, đọc từ `test-m*-imgsz640-*.json`]:
- D6: P 99,67% · R 99,89% · mAP50 99,30% · mAP50–95 **83,96%**
- D5: P 99,85% · R 99,89% · mAP50 99,47% · mAP50–95 **84,14%**
Hai mô hình sát nhau (−0,18 điểm %), một seed, không khoảng tin cậy → **không kết luận hơn kém trên miền VNLP**. Test này **không** dùng để chọn D6; D6 được chọn *trước* khi mở test bằng ảnh đường phố + validation.

**Nghịch lý phải hiểu (trọng tâm của bài):** từ D3 → D5 → D6, mAP50–95 trên validation **giảm** (85,40 → 85,27 → 85,04), nhưng mô hình **tốt hơn** ở ảnh đường phố. Vì validation VNLP là ảnh trạm đăng kiểm (640×480, một xe, biển to) — đo "giỏi trong miền đã học"; D5/D6 được dạy thêm những thứ validation không chứa (nền, đường phố), nên "trả" một chút ở miền cũ. Một con số mAP duy nhất **chỉ đúng với phân phối ảnh mà nó được đo**.

Cảnh báo cho chính các số đường phố: **[Đo, nhưng có thiên lệch]** 162 ảnh đường phố (18 video YouTube) đã dùng để **chọn D6 và 1280** ⇒ số có thể lạc quan; 110/162 ảnh (248/361 biển) nhãn chưa kiểm thủ công; riêng 52 ảnh đã kiểm P của D6 chỉ 0,624. Ảnh train đường phố (Wikimedia) và ảnh đánh giá (YouTube) tách nguồn, nên không rò rỉ trực tiếp. Chưa có tập đường phố độc lập hoàn toàn.

Tồn tại của D6 [Đo, chuong-4 §4.4.2]: mất 8 biển < 20 px so với D5 ở 1280 (R trên nhóm này 0,530 so với 0,627); ban đêm (P 0,596/R 0,669) kém ban ngày (P 0,773/R 0,734).

---

## 4. Khung nhầm (false positive) ở ảnh đường phố

**Triệu chứng.** Khung mọc trên chữ "LUXURY" ở nóc xe khách, biển hiệu/quảng cáo, đèn xe, bánh xe, mặt đường, tường nhà. Mỗi khung nhầm sinh ra **một chuỗi OCR vô nghĩa** trên giao diện (chuong-4 §4.2.4).

**Nguyên nhân gốc [Nhận định có cơ sở]:** *lệch miền* (domain shift) — VNLP phần lớn chụp ở trung tâm đăng kiểm; model chưa từng phải phân biệt biển với chữ/biển hiệu trong cảnh phức tạp. mAP50 99,5% trên val vì thế **không đo được** lỗi này.

**Các cách đã thử và kết quả:**
| Cách | Kết quả | Trạng thái |
|---|---|---|
| **Tiling kiểu SAHI** (cắt ô 512 chồng 20% rồi gộp NMS; trong app là `tiled640`, 13/10/2026) | Tìm thêm biển nhỏ nhưng **thêm nhiều khung nhầm** (ví dụ 5 khung ở chế độ 640 → 10 khung chia ảnh trên ảnh có chữ LUXURY; một ảnh sinh 23 khung / 71 lượt forward / 3,2 giây). Chưa có nhãn đầy đủ để tính P/R; **chưa đo với D6**. | **Dừng** (chỉ còn là tùy chọn trong app) |
| **Fine-tune 209 ảnh khó (D4)** | mAP50–95 val 85,15% so với 85,40% của D3; không có ảnh nền | **Bỏ** |
| **Ảnh nền BDD100K (D5)** | 78 → 3 khung nhầm trên 109 ảnh nền (nhãn đề xuất; cảnh nước ngoài) | **Giữ**, nền tảng của D6 |
| **Ảnh đường phố VN (D6)** | 381 → 111 trên 162 ảnh @1280 | **Đang dùng** |
| **Chiến dịch duyệt toàn khung** (52 ảnh `fullframe-20261025-v001`, duyệt/gán nhãn cả ảnh; 25–26/10/2026) | Người làm dữ liệu yêu cầu dừng; ghi chú tiến độ cho thấy chưa lưu nhãn nào của đợt này (theo ghi chép, [Chưa xác minh] lại) | **Dừng**; sau đó chuyển sang gán nhãn chỉ-biển-số trên khung video đường phố (tập đánh giá 162 ảnh) |

**Hướng 6 lớp — [Đề xuất, CHƯA chạy huấn luyện].** Kế hoạch 04/11/2026 (`docs/superpowers/plans/2026-11-04-multiclass-plate-detection.md`): detector có 6 lớp `plate, car, motorcycle, truck, bus, traffic_sign`. Ý tưởng: khi model cũng học "xe" và "biển báo", biển số sẽ có đặc trưng riêng và bớt nhầm với chữ/biển hiệu; app chỉ chuyển lớp `plate` sang OCR. Dự định so 3 nhánh (model hiện tại / fine-tune 1 lớp / fine-tune 6 lớp), tiêu chí thành công: FP giảm ≥ 30% với R giảm ≤ 1 điểm %. Hiện (theo ghi chép đến 06/11/2026) mới có kiểm nguồn, công cụ và hàng đợi gán nhãn 302 ảnh; **chưa có kết quả huấn luyện nào**. [Chưa xác minh] tiến độ duyệt nhãn từ sau 06/11 — hỏi lại người làm dữ liệu.

---

## 5. Hai khái niệm nền: fine-tune và hard negative

**Transfer learning / fine-tuning.** Mạng đã học trên bài lớn (COCO: hàng trăm nghìn ảnh, 80 lớp) đã có sẵn "con mắt": nhận cạnh, góc, hình khối. Ta lấy trọng số đó làm điểm xuất phát rồi huấn luyện tiếp với dữ liệu biển số, thay vì khởi tạo ngẫu nhiên. Ví dụ đời thường: thuê một người đã biết nhìn ảnh, chỉ cần dạy riêng "biển số là gì". Trong đề tài có **hai tầng**: (i) từ COCO → biển số (D1, D2, D3); (ii) từ mô hình đã train → tinh chỉnh với dữ liệu mới (D4, D5, D6), dùng **learning rate nhỏ 0,001** (so với 0,01 khi train từ COCO — bảng 3.1) để *điều chỉnh nhẹ*, không phá những gì đã học. Rủi ro: **catastrophic forgetting** — học miền mới làm tụt miền cũ, đúng như mAP50–95 val giảm nhẹ ở D5, D6.

**Hard negative mining (khai thác mẫu âm khó).** "Mẫu âm" = ảnh/vùng **không** có biển. Mẫu âm "dễ" (bầu trời) thì model đã loại được; mẫu âm "khó" là thứ **model đang nhầm** (chữ trên xe, biển hiệu). Cách làm: cho model cũ chạy lên ảnh không có biển, thu lại vùng nó khoanh nhầm, rồi đưa chính những mẫu đó vào train với nhãn rỗng để dạy "đây không phải biển". Đề tài làm đúng như vậy: 435 ảnh nền BDD100K chọn theo vùng D3 nhận nhầm (`BDD-BACKGROUND-MINING-20261021-001`). Lưu ý phương pháp: **không tách được** tác động của ảnh nền với ảnh khó trong D5; và nhãn "không có biển" của 544 ảnh BDD chưa kiểm thủ công (nhãn đề xuất, `human_confirmed = false`). D6 cũng dùng ý tưởng này: 636/1.453 ô đường phố là ô nền.

**Lặp ×3 mỗi epoch (D6).** Dữ liệu đường phố chỉ chiếm 1.453/32.038 ảnh (~4,5%) → bị "chìm". Cách xử lý: liệt kê các ô đường phố 3 lần trong mỗi epoch (không nhân bản tệp) → 34.944 mẫu/epoch (~12,5% là đường phố); mỗi bản lặp có biến đổi ngẫu nhiên riêng (`draw` ∈ {0,1,2}).

---

## 5b. Mỗi khái niệm — một ví dụ cụ thể (bổ sung theo yêu cầu sinh viên)

**IoU — [Ví dụ tự dựng, tính tay].** Hai khung rộng 10, cao 4: thật G = (0,0,10,4), dự đoán P = (5,0,15,4). Giao = 5×4 = 20; hợp = 40 + 40 − 20 = 60 → IoU = 20/60 = **0,333**. Dịch chỉ nửa chiều rộng mà IoU đã tụt xuống 0,33 → dưới ngưỡng 0,5, khung bị tính **FP** dù mắt thường thấy "gần đúng". Ví dụ thứ hai ở mục 2.1 (IoU 0,681).

**Precision / Recall — [Ví dụ tự dựng] + [Đo].**
- Tự dựng: ảnh có 10 biển; model đưa 10 khung, 7 trúng, 3 trượt. P = 7/10 = 0,7; R = 7/10 = 0,7 (FN = 3). Nếu hạ ngưỡng conf cho ra 20 khung, 9 trúng: P = 9/20 = 0,45, R = 9/10 = 0,9 → **hạ ngưỡng: R tăng, P giảm**.
- Đo thật (đường phố, 162 ảnh, conf 0,25, D6 @1280; nhật ký/`m1-1280-…json`, tập phát triển): TP 256, FP 111, FN 105. Hiểu: trong ~100 khung app vẽ, ~70 là biển thật (P 0,698); trong 100 biển thật xuất hiện, app tìm ra ~71 (R 0,709).

**AP / mAP — [Ví dụ tự dựng, tính tay].** Một cách hiểu khác của ví dụ mục 2.3: nếu đổi thứ tự khung thành FP (conf 0,95), TP, TP, TP, FP với 4 biển thật thì đường P–R: (R 0; P 0) rồi 1 FP trước → P lần lượt 0/1, 1/2, 2/3, 3/4, 3/5 = 0; 0,5; 0,67; 0,75; 0,6, với R = 0; 0,25; 0,5; 0,75; 0,75. Đường bao: max P ở R ≥ r là 0,75 cho r ≤ 0,75 → AP = 0,75×0,75 = **0,5625**, thấp hơn 0,6875 của mục 2.3. **Cùng một tập khung, chỉ khác thứ tự confidence, AP đổi** → AP thưởng cho việc *khung đúng có confidence cao hơn khung sai*. Ví dụ mAP50 vs mAP50–95: xem khung IoU 0,681 đúng ở 4/10 ngưỡng (mục 2.3).

**NMS — [Ví dụ tự dựng, tính tay].** Ba khung quanh một biển: A = (100,50,200,100) conf 0,91; B = (110,55,210,105) conf 0,85; C = (102,52,202,102) conf 0,60.
- IoU(A,B) = 4.050/5.950 = 0,681; IoU(A,C): giao = 98×48 = 4.704, hợp = 10.000 − 4.704 = 5.296 → 0,888.
- Giữ A. Với ngưỡng NMS **0,70** (app): C bị xóa (0,888 ≥ 0,70) nhưng **B còn lại** (0,681 < 0,70) → ra hai khung cho một biển. Với ngưỡng 0,50 thì B cũng bị xóa. Bài học: ngưỡng NMS cao thì sót việc dọn khung lệch; thấp quá thì có nguy cơ xóa nhầm biển thật sát nhau. (Số tự dựng; ngưỡng 0,70 lấy từ cấu hình app, chuong-3 §3.2.3.)

**False positive (khung nhầm) — [Đo, tình huống ảnh thật].** Ảnh toàn cảnh giao thông VN, xe khách có chữ "LUXURY" trên nóc (nhật ký `BACKGROUND-REALCASE-APP-DIAGNOSTIC-20261025-001`, chuong-4 §4.4.2; detector D5, SHA `7e861ab3…`, conf 0,25): chế độ 640 → 5 khung, chia ảnh → 10 khung; chữ LUXURY bị khoanh như biển. Hai biển thật ở xa chỉ đạt conf 0,38 và 0,36, nên nâng ngưỡng lên 0,40 sẽ **mất cả hai biển thật** mà vẫn khó gỡ hết khung nhầm.
- **Vì sao nhầm** [Nhận định, chưa kiểm từng khung]: dãy chữ in hoa nằm ngang, nét đậm trên nền tương phản, hình chữ nhật dài — giống biển số về hình dạng; model từng học chủ yếu trên ảnh đăng kiểm (một xe, biển to, nền gọn), chưa phải phân biệt biển với chữ/biển hiệu trong cảnh phức tạp. mAP50 99,5% trên validation không bắt được điều này vì ảnh val không có những thứ đó.
- Hệ quả thấy được: mỗi khung nhầm tạo ra một chuỗi OCR vô nghĩa trên giao diện.

**Fine-tune — [Đo].** D5 khởi tạo từ trọng số tốt nhất của D3 (SHA `0ddd9fb2…`) chứ không từ COCO; chạy 20 epoch với lr0 = **0,001** (D2–D3 từ COCO dùng 0,01; chuong-3 Bảng 3.1). Ví dụ đời thường: tay nghề thợ đã vững, chỉ cần dạy thêm một việc mới bằng nhịp học chậm hơn để không "quên" việc cũ. Dấu vết của việc quên nhẹ: mAP50–95 validation D3 85,40% → D5 85,27% → D6 85,04% (val, VNLP).

**Hard negative mining — [Đo, tình huống thật].** Chạy D3 lên ảnh BDD100K (5.000 ảnh) không có biển, thu lại những vùng nó khoanh nhầm làm ảnh nền (544 ảnh nền: 435 vào train, 109 để holdout). Ghép vào D5 (435 ảnh ≈ 1,42% tập train 30.585). Kết quả trên **109 ảnh nền holdout**, conf 0,25: khung nhầm **78 → 3** (ảnh có nhầm 61 → 2). Hạn chế: nhãn "không có biển" là nhãn đề xuất, chưa kiểm thủ công; cảnh nước ngoài; gộp với 208 ảnh khó. D6 dùng lại ý tưởng này: 636/1.453 ô đường phố là ô nền.

**D1 → D6 — [Đo].** Kể như một người học nghề:
| Bước | Việc làm | Ví dụ số (nguồn) |
|---|---|---|
| D1 | Học bản "to" (YOLO11s) trên ảnh đăng kiểm | val mAP50–95 84,74% |
| D2 | Đổi sang bản nhẹ cho CPU | 2,59 triệu so với 9,43 triệu tham số; val 84,83% |
| D3 | Tập "biến hóa" ảnh (augmentation B) | val 85,40% (cao nhất) |
| D4 | Thêm 209 ảnh khó, không ảnh nền | val 85,15%, bỏ |
| D5 | Thêm ảnh nền khó | nền BDD holdout: 78 → 3 khung nhầm |
| D6 | Thêm cảnh đường phố VN | đường phố 162 ảnh @1280: FP 381 → 111; FP/ảnh 2,35 → 0,69 (tập phát triển, 110/162 nhãn chưa kiểm) |
Tình huống minh họa chung: chữ LUXURY bị nhầm ở D5 là loại lỗi mà D6 được dạy để bớt (381 → 111 khung nhầm trên cả 162 ảnh). Chưa có số riêng cho từng ảnh LUXURY với D6 [Chưa xác minh].

---

## 6. Đọc mã liên quan (chỉ đọc, không chạy)

| File | Làm gì | Chỗ cần hiểu |
|---|---|---|
| `scripts/evaluate_street_eval_m0.py` | Đo detector trên tập đường phố | `iou()` (L26–31) = đúng công thức bài 2.1. `match()` (L34–51): xếp dự đoán theo conf giảm, **mỗi biển thật chỉ ghép được một khung** (tập `used`), IoU ≥ 0,5 → TP, không ghép được → FP, biển thật còn lại → FN. `model.predict(..., imgsz, conf=0.25, iou=0.7, max_det=300)` (L94) = đúng thông số app. `summarize()`: P = tp/(tp+fp), R = tp/(tp+fn), FP/ảnh. Còn chia theo video, ngày/đêm, cỡ biển (<20/20–40/≥40 px), nhãn người/AI. |
| `scripts/evaluate_detection_test_holdout.py` | Mở test **đúng một lần** | `verify_seal()` kiểm SHA-256 từng file test (7.446 file); bắt buộc cờ `--i-understand-test-is-final`; gọi `m.val(conf=0.001, iou=0.7)` rồi ghi `holdout_access.jsonl` làm bằng chứng đã mở. `mAP50_95 = r.box.map`. Đây là lý do conf 0,001 (quét hết đường P–R) khác conf 0,25 của app. |
| `notebooks/street_finetune/colab_street_finetune.py` | Fine-tune D6 trên Colab | L122–127: lặp `street_repeat` lần cho hàng đường phố, kiểm `REPEAT_COUNT`; L146–150: lưu `sampling.json` giải thích mỗi bản lặp có `draw` khác; `lr0`, `lrf`, `nbs`, resume checkpoint (`validate_resume_checkpoint`) — dẫn tới việc D6 dừng sau epoch 8 rồi chạy tiếp. Cơ chế kiểm (`require(...)`) bảo vệ khỏi chạy sai cấu hình. |
| `notebooks/train_yolo11n_*.ipynb`, `notebooks/colab_plate_runtime.py`, `plate_geometry_augmentation.py` | Notebook train D2–D6 và augmentation B | Augmentation B: letterbox + biến đổi hình học gộp một ma trận affine; mẫu chỉ nhận khi mọi khung còn thấy ≥ 90% và cạnh ≥ 2 px, thử lại ≤ 8 lần (chuong-3 §3.2.2). |
| `scripts/val_street_prepare.py`, `val_street_eval_f.py` | Chuẩn bị/đánh giá **OCR** trên ảnh đường phố (thuộc bài sau), đừng nhầm với detector | |

---

## 7. Điều cần nhớ để tự giải thích (mục tiêu bài)

1. **D6 khác D1 ở đâu:** D1 = YOLO11s học **chỉ ảnh có biển, miền đăng kiểm** (baseline); D6 = YOLO11n qua chuỗi tinh chỉnh học thêm **nền khó** (BDD) và **đường phố VN** (lặp ×3) để bớt khoanh nhầm. Trên val, D1 và D6 gần như bằng nhau (84,74% so với 85,04% mAP50–95 — nhưng *không* so trực tiếp được vì đổi nhiều thứ cùng lúc); khác biệt thật nằm ngoài miền val (khung nhầm 381 → 111 trên đường phố, đo trên tập phát triển).
2. **mAP cao vẫn sai ở ảnh thật:** (a) val và test VNLP cùng miền ảnh đăng kiểm, lệch miền với đường phố; (b) mAP50 bão hòa ở 99,5%; (c) P/R trong báo cáo Ultralytics lấy ở ngưỡng khác ngưỡng app; (d) mAP không đếm riêng "khung nhầm trên ảnh không có biển".
3. **Không nhân độ chính xác** detector và OCR để ra độ chính xác toàn quy trình; **chưa có** đánh giá đầu–cuối có nhãn chuỗi trên ảnh toàn cảnh [chuong-4 §4.5].

## 8. Chỗ hay hiểu nhầm
- "D6 mAP thấp hơn D3 nên D6 tệ hơn" → sai: đo ở miền khác nhau.
- "78→3 là nhờ riêng ảnh nền" → không tách được, gộp với 208 ảnh khó; và đo trên ảnh BDD nước ngoài, nhãn đề xuất.
- "Test VNLP đã chứng minh D6 tốt" → test chỉ chứng minh D6 **không tệ hơn nhiều** ở miền VNLP (83,96% so với 84,14%).
- "640 nhanh nên dùng 640" → ảnh đường phố ở 640 mất hầu hết biển nhỏ (R 0,35).
- "Số đường phố là kết quả cuối" → là tập phát triển, 110/162 nhãn chưa kiểm.
- "Tiling sửa được khung nhầm" → ngược lại, làm tăng khung nhầm.

## 9. Câu hỏi kiểm tra (đáp án chỉ thêm sau khi sinh viên trả lời)
1. YOLO11 "anchor-free" nghĩa là gì? Vì sao một biển thật lại sinh ra nhiều khung trước NMS?
2. Cho khung thật (0,0,10,10) và dự đoán (5,0,15,10): tính IoU. Khung đó đúng ở bao nhiêu trong 10 ngưỡng của mAP50–95?
3. Model có 5 khung (conf giảm dần: TP, FP, TP, TP, FP) với 4 biển thật. Lập bảng P–R, tính AP theo đường bao.
4. Vì sao P/R ≈ 99,8% trên validation nhưng P/R ≈ 0,70 trên ảnh đường phố? Kể ít nhất 3 lý do.
5. Giải thích: vì sao mAP50–95 val của D6 (85,04%) thấp hơn D3 (85,40%) mà vẫn chọn D6?
6. Trong 78 → 3, bạn có được nói "ảnh nền BDD giảm 96%" không? Vì sao (hai điều kiện)?
7. Hard negative mining là gì? Đề tài đã áp dụng ở đâu (kể hai lần)?
8. Vì sao app chạy imgsz 1280 dù mô hình train ở 640? Đánh đổi bao nhiêu ms (số đo)?
9. Kể hai thử nghiệm đã dừng và lý do dừng; hướng 6 lớp đang ở trạng thái nào ([Đề xuất] hay [Đo])?
10. Test VNLP đã mở bao nhiêu lần? Nếu hôm nay thấy D7 cho mAP50–95 test cao hơn D6, có được chọn D7 theo số đó không?
