# Bài 5 — Đánh giá & thống kê (tóm tắt bài giảng)

> Tài liệu học, không phải nội dung báo cáo. Soạn 22/11/2026. Mọi số lấy từ file nguồn ghi ở từng mục; các phép tính lại (McNemar, bootstrap) được chạy **chỉ đọc** trên `test_predictions.csv` và `val_real_predictions.csv` có sẵn — không chạy lại model, không đụng ảnh test. Nhãn: **[ĐO]** = có trong file kết quả; **[TÍNH LẠI]** = tôi tính từ file dự đoán, khớp nhật ký; **[ĐỀ XUẤT]** = ý kiến giảng dạy/chưa chạy.

## 1. Vì sao có validation và test; "mở test một lần"

| Tập | Vai trò | Được dùng để chọn gì |
|---|---|---|
| train | học trọng số | — |
| validation | **chọn** mô hình, checkpoint, tham số, tiền xử lý | được dùng nhiều lần |
| test | **báo cáo** điểm cuối, một lần | tuyệt đối không dùng để chọn |

- Mỗi lần ta nhìn điểm validation rồi chọn cái tốt nhất, validation "thấm" một chút thông tin vào quyết định → điểm validation của cái được chọn hơi **lạc quan**. Test là tập chưa từng tham gia quyết định nào, nên là ước lượng trung thực.
- **Test leakage** = thông tin test lọt vào quá trình chọn/huấn luyện (trùng ảnh train–test, hoặc xem điểm test rồi chọn mô hình/ngưỡng). Hậu quả: điểm test không còn là điểm của dữ liệu "chưa thấy", báo cáo mất giá trị; mở lần hai thì mỗi lần thử là một lần chọn → test biến thành validation thứ hai.
- Dự án làm thế nào [ĐO]:
  - Ghi trước mô hình chính vào `preregistration.json` (OCR: F, "chọn bằng validation only") **trước khi** mở test.
  - **Validation gate**: trước khi chạy test, tái tạo lại số validation (F 523/333, M2-R2 526/340, M2 526/345, M0 514/343) — khớp mới được mở test (`summary.json` → `validation_gate`, cả 4 `ok: true`). Mục đích: chắc đúng file model, đúng pipeline.
  - **Leak check**: 0 ảnh/nhóm/chuỗi trùng giữa test và train/val (`summary.json` → `dataset.leak_check`). Với detector, kiểm chỉ bắt ảnh trùng *y hệt* (ID/SHA256), **không** bắt ảnh gần giống (nhật ký 09/11).
  - **Nhật ký truy cập**: `ocr_holdout_access.jsonl` ghi `ocr_test_opened` 14:08 → `ocr_test_finished` 14:13 ngày 10/11/2026 — đúng một lần.
  - Detector test (VNLP, 3.722 ảnh) mở 09/11/2026; OCR test (654 crop) mở 10/11/2026.
- Hệ quả nghiêm túc: từ đó **cấm** dùng test chọn gì nữa. Ví dụ [ĐO]: "M2 tinh chỉnh 2 vòng" chọn trên validation lại kém trên test (CER 8,07% so với F 7,49%) — ta **ghi nhận**, không quay lại chọn lại.
- Thực tế còn một lớp lỏng: nhãn test OCR là nhãn nguồn, chưa người duyệt, và test cùng miền (ảnh đăng kiểm) với validation → test "sạch" về quy trình nhưng **không** đại diện ảnh đường phố.

## 2. So sánh hai mô hình trên cùng tập

### 2.1 Tại sao "509 vs 494" chưa đủ
F đúng 509/654, M0 đúng 494/654, chênh 15 ảnh. Hai mô hình đọc **cùng** 654 ảnh nên so sánh phải **theo cặp**: chỉ các ảnh mà hai mô hình **bất đồng** mới mang thông tin.

### 2.2 Bảng 2×2 và McNemar [TÍNH LẠI từ `test_predictions.csv`, khớp nhật ký dòng 1410]

OCR **test**, F vs M0 (n = 654):

| | M0 đúng | M0 sai | Tổng |
|---|---|---|---|
| **F đúng** | 480 | **29** | 509 |
| **F sai** | **14** | 131 | 145 |
| Tổng | 494 | 160 | 654 |

- 480 + 131 = 611 ảnh hai bên **giống nhau** (cùng đúng/cùng sai) → không giúp phân biệt.
- Chỉ **43 ảnh bất đồng** (29 + 14) quyết định. Giả thuyết "hai mô hình ngang nhau" (H0) ⇒ mỗi ảnh bất đồng như tung đồng xu công bằng. McNemar chính xác = kiểm định nhị thức: P(lệch ≥ 29–14 trong 43 lần tung) hai phía.
- Công thức: p = 2·Σ_{i=0}^{14} C(43, i) / 2^43 = **0,0315** (≈ 0,032) → dưới ngưỡng 0,05 quy ước.
- Đọc đúng: *"Có bằng chứng thống kê (ở mức 5%) rằng F và M0 khác nhau về tỷ lệ đúng cả biển trên tập test này."* **Không** đọc là "xác suất F tốt hơn là 96,8%", cũng không là "F tốt hơn ở mọi miền".

Các cặp khác trên test [TÍNH LẠI]: M2 vs M0 → 27/15, p = 0,088 (chưa có ý nghĩa); F vs M2 → 8/5, p = 0,58.

### 2.3 TILT3D T1/T3 vs F — **validation** `val_real` (646 ảnh) [TÍNH LẠI từ `val_real_predictions.csv`, khớp nhật ký dòng 1652]

| So cặp | Chỉ A đúng | Chỉ B đúng | A đúng tổng | B đúng tổng | p |
|---|---|---|---|---|---|
| T1 vs F | 12 | 5 | 530 | 523 | 0,144 |
| T3 vs F | 13 | 7 | 529 | 523 | 0,263 |
| T3 vs T1 | 3 | 4 | 529 | 530 | 1,0 |

- T1 cao hơn F 7 ảnh (530 vs 523), nhưng có 12 ảnh T1 hơn và 5 ảnh T1 kém: tổng 17 bất đồng, lệch 12–5. Với 17 lần tung đồng xu, lệch 12–5 xảy ra khá thường (p = 0,14) → **chưa đủ bằng chứng**, không chứng minh được T1 tốt hơn F; cũng **không** chứng minh T1 = F ("không bác bỏ được" ≠ "chứng minh bằng nhau"). Bài học: *khác vài mẫu ≠ có ý nghĩa*.
- Thêm cảnh báo [ĐO, nhật ký dòng 1622]: cùng seed 20261006, T1 cho 530/319 ở phiên này nhưng 528/316 ở phiên 20261110 → **chạy lại cùng cấu hình đã lệch vài ảnh** (nhiễu huấn luyện). Chênh T3−T1 nhỏ hơn mức nhiễu này.
- Ngoài ra T4 vs F: 15/8, p = 0,21 (nhật ký dòng 1708) — cũng chưa có ý nghĩa.

### 2.4 Khoảng tin cậy bootstrap cho CER
- CER = tổng edit distance / tổng số ký tự thật (F test: 398/5.317 = 7,49%) — **không** phải trung bình CER từng ảnh.
- Bootstrap theo cặp: lấy mẫu **có hoàn lại** 654 ảnh (2.000 lần), mỗi lần tính lại CER; lấy phân vị 2,5%–97,5%. Cần ghép đúng cả cột edit lẫn số ký tự của cùng ảnh.
- [ĐO] F: CER 7,49%, CI95 [6,09; 8,99]. [TÍNH LẠI] tôi lấy lại đúng [6,09; 8,99].
- Hiệu CER F − M0 = −0,19 điểm; CI95 nhật ký [−0,70; +0,32]; tôi tính lại [−0,70; +0,30] (lệch nhỏ do hạt giống/cách chia bootstrap — không phải khác biệt về kết luận). **Khoảng chứa 0** → về CER không thể nói F khác M0, dù về "đúng cả biển" McNemar có p = 0,032. Hai thước đo cho hai câu hỏi khác nhau (cả biển đúng vs số ký tự sai); một cái qua ngưỡng, cái kia không là điều **cần nêu thẳng**, không giấu.
- [ĐỀ XUẤT, ý kiến giảng dạy] p = 0,032 là một trong nhiều phép so sánh (F–M0, M2–M0, F–M2, CER…); nếu hiệu chỉnh nhiều phép so sánh (Bonferroni) thì sẽ không còn dưới 0,05. Nhật ký chưa làm bước này.

## 3. Hạn chế phải nêu thẳng
1. **Cỡ mẫu**: test OCR 654 crop; CI độ chính xác F rộng ~6 điểm (74,6–80,9%). Ảnh nhỏ (<30 px) chiếm 52% edit của F trên validation [ĐO, dòng 1652].
2. **Một seed/cấu hình**: ta không biết một lần train khác cho bao nhiêu; T1 chạy lại đã lệch vài ảnh.
3. **Lệch miền**: VNLP và OCR archive8 phần lớn ảnh đăng kiểm/biển rõ; mAP50 99,5% trên validation **không** phản ánh ảnh đường phố (detector test 0,8396 mAP50–95 cùng miền).
4. **Nhãn test OCR chưa người duyệt**; nhãn đường phố 162 ảnh chủ yếu nhãn đề xuất chưa kiểm thủ công.
5. **Tập đã dùng để chọn**: 162 ảnh đường phố đã dùng chọn D6 và profile → chưa là tập kiểm độc lập.
6. **Chưa có đánh giá toàn quy trình** trên ảnh toàn cảnh có nhãn do người duyệt.
7. **Không nhân độ chính xác hai mô hình**: acc_pipeline ≠ acc_detector × acc_OCR vì (a) hai tập đánh giá khác nhau (OCR chạy trên crop *đúng* của nhãn, không phải crop do detector cắt), (b) lỗi không độc lập — detector cắt lệch/thiếu thì OCR đọc sai theo, nhưng detector tìm khung khó thì crop khó, (c) mAP không phải "tỷ lệ tìm đúng", OCR "đúng cả biển" lại khác "đúng từng ký tự". Muốn biết toàn quy trình phải **đo trực tiếp** ảnh → chuỗi trên tập có nhãn chuỗi.

## 4. Đánh giá app (đo trên ảnh đường phố) [ĐO, nhật ký dòng 1585–1615; `artifacts/street-eval-results/m1-app-profiles-20261115T144720Z.json`]
Điều kiện: detector D6 (nhật ký gọi "M1"), 162 ảnh đường phố (361 biển), **CPU**, conf 0,25, NMS 0,7, khớp IoU 0,5, đường chạy của app, một máy, một lần chạy.

| Profile | TP | FP | FN | Precision | Recall | ms/ảnh (tb / p95) |
|---|---|---|---|---|---|---|
| 640 | 126 | 172 | 235 | 0,423 | 0,349 | 79 / 113 |
| 960 | 206 | 140 | 155 | 0,595 | 0,571 | 135 / 183 |
| 1280 | 253 | 124 | 108 | 0,671 | 0,701 | 251 / 273 |

- Đọc: tăng độ phân giải → cả P và R tăng, **đổi lại** thời gian ×3 (79→251 ms). Biển nhỏ ở ảnh toàn cảnh cần nhiều pixel hơn.
- Phải kèm: latency không gồm nạp model; số ultralytics.predict khác số của app ở 640 (P 0,49/R 0,29 so 0,42/0,35) vì tiền xử lý letterbox khác nhau → **báo số theo đúng đường chạy nói tới**.
- Giới hạn: tập này đã dùng để chọn D6 và 1280; nhãn phần lớn chưa người duyệt; "FP" có thể gồm biển thật chưa gán nhãn. Chưa đo tile 640 với D6.

## 5. Cách đọc nhật ký, sổ train, kết quả test (truy nguồn từng số)
Quy trình 5 bước cho **mỗi con số**:
1. Xác định **tập nào** (validation hay test? tập bổ sung nào?) và **mô hình nào** (nhớ: detector M0/M1 trong mục test = D5/D6; OCR M0/M2/F là tên khác).
2. Tìm dòng trong `docs/nhat-ky-thuc-nghiem-colab.md` (~1.700 dòng, mỗi mục `## ngày — MÃ-LƯỢT`): ví dụ test detector dòng ~1370, test OCR dòng ~1393–1413, McNemar val dòng 1649–1659.
3. Mở **file gốc** nhật ký trỏ tới: `artifacts/test-holdout-results/` (`summary.json`: metrics, ci, `validation_gate`, `leak_check`; `test_predictions.csv`: từng ảnh; `preregistration.json`; `ocr_holdout_access.jsonl`), `artifacts/street-eval-results/*.json`, `artifacts/val-real-mcnemar-20261116/`.
4. Đối chiếu **SHA256** checkpoint (F: `6ac518ec…`, D6: `cdc80f9f…`, M2: `4a0126a3…`) để chắc đúng file.
5. Với số train: `artifacts/train-ledger-20261117/runs.csv` (25 lượt; cột seed, epoch được chọn, quy tắc chọn checkpoint, kết quả), `report.md`, `inconsistencies.md` (các chỗ sổ tự lệch). Lưu ý "epoch chọn" khác "epoch cuối" (ví dụ T1/T3 McNemar dùng `best_tilt_candidate` epoch 6/7, bảng seed dùng epoch 8) — phải nêu epoch.
- Mẹo: phân biệt "đo được" / "đề xuất" trong từng mục; mục ghi "Đề xuất... chưa chạy" không phải kết quả. Nhật ký có dòng "giờ chạy thực tế: KHÔNG TÌM THẤY" → sổ thừa nhận thiếu, đừng tự điền.

## 6. Mâu thuẫn số liệu giữa các nguồn: xử lý
Nguồn: `graphify-out/mau-thuan-nguon.md` (18 mục C-01…C-18), `docs/tieu-luan/kiem-cheo-so-lieu-2026-11-14.md`, `artifacts/train-ledger-20261117/inconsistencies.md`.
- Nguyên tắc (CLAUDE.md): **không tự chọn số "đúng"** — ghi **cả hai + nguồn**, nêu mục ảnh hưởng, hỏi người quyết.
- Ví dụ [ĐO]:
  - **C-11**: chênh validation→test "≈3,6 điểm" (nhật ký) vs 3,13–4,05, trung bình 3,82 (tính lại từ `summary.json`); Ch1 viết đúng "3,1–4,1", Ch4 viết 3,6 → lệch cần sửa.
  - **C-01…C-03**: TILT3D T0 edit 333 vs 330 (epoch 8 vs `best_tilt_candidate`) — cùng một lượt, hai điểm chọn khác nhau, **không phải lỗi tính**.
  - **C-05**: 646 nhãn validation OCR "tác giả kiểm toàn bộ" (quy tắc báo cáo) vs `label_status = source_unreviewed` 646/646 (manifest) — **quyết định thuộc người làm đề tài**; nếu không xem từng ảnh phải ghi "xác nhận theo lô".
  - **C-04/C-12**: tài liệu cũ ghi mô hình app D5/F, test "chưa chạy"; nguồn mới: D6, test đã mở.
- Cách xử lý chung: (1) nhận ra loại mâu thuẫn — làm tròn/epoch khác/phạm vi gộp khác/tài liệu cũ/lỗi thật; (2) mở file nguồn mới nhất và file gốc; (3) ghi cả hai vào báo cáo nội bộ, **không sửa nguồn**; (4) hỏi tác giả; (5) trong báo cáo chỉ dùng số đã được tác giả chốt, nêu epoch/tập.

## 6b. Mỗi khái niệm một ví dụ đời thường → nối sang số thật
> Quy ước: "Ví dụ đời thường" là số **giả định để minh họa**, không phải số của dự án. Số trong "Nối sang dự án" có nguồn và ghi val/test. Tính tay đã đối chiếu với kết quả tính bằng máy.

### A. Test leakage
- **Đời thường**: thầy cho 5 đề thi thử (validation). Bạn luyện, chọn sách tốt nhất theo điểm 5 đề đó. Đề thi thật (test) thầy khóa trong tủ. Nếu bạn lén xem đề thật rồi chọn sách theo nó, điểm "thi thật" của bạn không còn đo khả năng với đề lạ — nó đo việc bạn đã biết đề.
- **Nối sang dự án** (F, OCR): validation 523/646 = 80,96%; test 509/654 = 77,83% → test thấp hơn 3,13 điểm (`summary.json`; cả 4 mô hình thấp hơn 3,13–4,05 điểm). Lưu ý: chênh này là **tối ưu tự nhiên do chọn trên validation**, *không* phải bằng chứng đã rò rỉ; nó cho thấy nếu ta báo số validation thì sẽ lạc quan ~3 điểm. Rò rỉ thật sẽ làm test đẹp hơn thực tế, và dự án chặn bằng: ghi trước mô hình (`preregistration.json`), gate validation, leak check 0 trùng, log truy cập một lần.

### B. p-value và McNemar (tung đồng xu)
- **Đời thường**: tung đồng xu 10 lần, được 8 mặt ngửa. Nếu đồng xu công bằng, xác suất ≥ 8 ngửa là (C(10,8)+C(10,9)+C(10,10))/1024 = (45+10+1)/1024 = 56/1024 ≈ 0,055 (một phía); hai phía (ngửa hay sấp lệch đều tính) ≈ 0,109. **p-value = xác suất thấy kết quả lệch ít nhất như vậy nếu giả thuyết "không khác gì nhau" đúng.** p nhỏ → kết quả khó giải thích bằng may rủi. Nó **không** là xác suất giả thuyết đúng.
- **Hai bạn làm cùng bài kiểm tra**: An và Bình làm 100 câu. Hơn nửa số câu cả hai đều đúng hoặc đều sai — không cho biết ai giỏi hơn. Chỉ các câu **hai bạn khác nhau** mới quyết định. Nếu 29 câu chỉ An đúng, 14 câu chỉ Bình đúng, hỏi "An giỏi hơn thật, hay do may?" = hỏi 43 đồng xu ra 29 ngửa có lạ không.
- **Nối sang dự án — bảng 2×2 tính tay, OCR test, F vs M0, n = 654** (`test_predictions.csv`, nhật ký dòng 1410):

| | M0 đúng | M0 sai | Tổng |
|---|---|---|---|
| F đúng | 480 | 29 | 509 |
| F sai | 14 | 131 | 145 |
| Tổng | 494 | 160 | 654 |

  Kiểm tay: 480+29 = 509 (F đúng); 480+14 = 494 (M0 đúng); 480+29+14+131 = 654. Chỉ 29+14 = 43 ảnh bất đồng. Kỳ vọng nếu ngang nhau: 21,5 / 21,5; thực tế 29 / 14. McNemar chính xác hai phía → **p = 0,0315**. Cùng cách đọc cho M2 vs M0 (test): 27 vs 15 → p = 0,088 (chưa có ý nghĩa).
- **Nối sang dự án — bảng 2×2, OCR validation `val_real` 646 ảnh, T1 vs F** (`val_real_predictions.csv`, nhật ký dòng 1652):

| | F đúng | F sai | Tổng |
|---|---|---|---|
| T1 đúng | 518 | 12 | 530 |
| T1 sai | 5 | 111 | 116 |
| Tổng | 523 | 123 | 646 |

  Kiểm tay: 518+12 = 530; 518+5 = 523; tổng 646. 17 ảnh bất đồng, lệch 12–5 ≈ 17 đồng xu ra 12 ngửa → p = 0,144, không lạ. Vậy "T1 hơn F 7 ảnh" **chưa** là bằng chứng. T3 vs F: 13–7, p = 0,263.

### C. Cỡ mẫu
- **Đời thường**: tung 10 lần ra 7 ngửa — chưa nghi ngờ gì. Tung 1.000 lần ra 700 ngửa (cùng tỷ lệ 70%) — gần như chắc chắn đồng xu lệch. Cùng tỷ lệ, mẫu to cho kết luận chắc hơn.
- **Nối sang dự án** (tính tay xấp xỉ): độ chính xác F test p̂ = 0,778, n = 654; sai số chuẩn ≈ √(0,778×0,222/654) ≈ 0,0163; ±1,96 lần ≈ ±3,2 điểm → khoảng ≈ 74,6–81,0%. Bootstrap trong `summary.json` cho 74,62–80,89% — khớp. Tức một tập test 654 ảnh chỉ cho độ chính xác với **độ mơ hồ cỡ ±3 điểm**, nên chênh 1–2 điểm giữa hai mô hình không đủ để phân biệt.

### D. Bootstrap CI
- **Đời thường (số giả định)**: 5 bạn có điểm 6, 7, 7, 8, 9 (trung bình 7,4). Muốn biết trung bình này "rung" bao nhiêu mà không có thêm bạn nào: bốc **có hoàn lại** 5 điểm từ túi, tính trung bình; ví dụ lần 1 được 7,7,8,9,9 → 8,0; lần 2 được 6,6,7,7,8 → 6,8; lặp 2.000 lần, sắp xếp, lấy mốc 2,5% và 97,5% → khoảng tin cậy 95%. Giống như "thi lại" bằng dữ liệu sẵn có.
- **Nối sang dự án**: thay "bạn" bằng **ảnh** (654 ảnh test), thay "điểm" bằng (edit, số ký tự) của ảnh đó; mỗi lần bốc lại 654 ảnh rồi tính CER = tổng edit / tổng ký tự. F: CER = 398/5.317 = 7,49% (tính tay: 398 ÷ 5.317 ≈ 0,0749); bootstrap CI95 [6,09; 8,99] (`summary.json`; tôi tính lại cùng kết quả). Hiệu CER F − M0: 398/5.317 − 408/5.317 = −10/5.317 ≈ −0,19 điểm; CI [−0,70; +0,30] chứa 0 → "chưa thấy khác về CER".

### E. Một seed
- **Đời thường**: bạn nấu cùng công thức hai lần, tô ngon lần này 8 điểm, lần kia 7,5 — vì lửa, thứ tự thái, may rủi. Nếu so hai công thức mà mỗi công thức chỉ nấu một lần, chênh 0,5 điểm có thể là nhiễu của lần nấu.
- **Nối sang dự án** [ĐO]: cùng cấu hình T1 và cùng seed 20261006, phiên này cho 530 đúng/319 edit, phiên 20261110 cho 528/316 (nhật ký dòng 1622) → nhiễu tự có ≈ 2 ảnh. Các nhánh T1/T3 chênh nhau ~1 ảnh (530 vs 529) nên hoàn toàn nằm trong nhiễu. Hạn chế: mỗi cấu hình thường **một seed** (T1, T3 có 3 seed trong lượt T3-001 nhưng McNemar dùng seed 20261006).

### F. Lệch miền
- **Đời thường**: bạn tập lái xe cả tháng trong sân tập vắng, thi sát hạch trong sân tập được 99 điểm. Ra đường phố đông, xe máy chen ngang → điểm rất khác. Điểm cao ở sân tập không nói gì về đường phố.
- **Nối sang dự án** [ĐO]: detector D6 trên **test VNLP** (ảnh đăng kiểm, cùng miền validation) đạt mAP50–95 = 0,8396 (nhật ký mục 2026-11-09, quanh dòng 1370–1376); nhưng trên **162 ảnh đường phố** (đường chạy app, conf 0,25): 640 → P 0,42 / R 0,35; 1280 → P 0,67 / R 0,70 (nhật ký dòng 1593). Hai con số cùng "đo D6" nhưng **khác miền, khác thước đo** nên không so thẳng được; nhãn đường phố lại phần lớn chưa người duyệt.

### G. Không nhân độ chính xác hai mô hình
- **Đời thường**: chuỗi hai công đoạn "tìm đúng cửa hàng" rồi "đọc đúng biển hiệu". Nếu bạn đo công đoạn 2 trên các biển hiệu **ta chọn sẵn đẹp, chụp rõ**, nhân với công đoạn 1 sẽ không ra tỷ lệ thực: ngoài đời công đoạn 1 đưa cho 2 những ảnh cắt lệch, mờ, khó hơn.
- **Nối sang dự án**: OCR đo trên crop nhãn archive8 (654 test), detector đo trên ảnh VNLP — hai tập khác nhau; "0,8396 × 77,83%" không phải số đo nào cả. Muốn biết toàn quy trình: **chưa đo** (hạn chế chính thức).

## 7. Câu hỏi kiểm tra (đáp án ngắn để tự đối chiếu)
1. Tại sao chọn checkpoint bằng validation chứ không bằng test? *(test dùng để chọn → thành validation, điểm lạc quan.)*
2. "Mở test một lần" gồm những bước bảo vệ nào trong dự án? *(preregistration, validation gate, leak check, access log.)*
3. Bảng 2×2 F vs M0: 29 và 14 nghĩa là gì? Vì sao 480 và 131 không dùng? *(ảnh bất đồng; ảnh giống nhau không phân biệt hai mô hình.)*
4. T1 hơn F 7 ảnh (530 vs 523) nhưng p = 0,14. Kết luận nào đúng, nào sai?
5. Cùng test, F vs M0: McNemar p = 0,032 nhưng CI hiệu CER chứa 0. Giải thích vì sao không mâu thuẫn.
6. Vì sao tính CER bootstrap phải lấy mẫu *ảnh* chứ không lấy mẫu *ký tự*?
7. Vì sao không được kết luận "toàn quy trình đúng ≈ mAP × độ chính xác OCR"?
8. Đọc bảng profile: 960 → 1280 tăng R từ 0,571 lên 0,701 nhưng thời gian gần gấp đôi. Nói được và không nói được gì?
9. Cho một con số trong báo cáo ("F đúng 77,83%"): liệt kê các bước truy nguồn.
10. Hai nguồn ghi 333 và 330 edit cho T0: làm gì, và vì sao không tự chọn một số?
