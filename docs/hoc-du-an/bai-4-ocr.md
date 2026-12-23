# Bài 4/7 — OCR biển số: PARSeq-Ti, CC-DBSCAN repack, bảng M0/M2/F/T4

> Tài liệu học (nội bộ, không phải văn bản báo cáo). Soạn 22/11/2026. Mọi số lấy từ file nguồn ghi ở từng mục; **V** = validation (646 ảnh / 5.254 ký tự), **T** = test (654 crop / 5.317 ký tự, chỉ mở một lần ngày 10/11/2026, nhãn nguồn chưa duyệt). Không chạy lại test, không train, không mở app.

## 0. Ba nhãn phải đọc kèm mọi con số

- **ĐO ĐƯỢC**: có file kết quả (nhật ký, `artifacts/`).
- **ĐỀ XUẤT**: ý tưởng chưa chạy.
- **CHƯA XÁC MINH**: có nguồn nhưng chưa kiểm lại / mâu thuẫn.

## 1. OCR cảnh và PARSeq-Ti

- **Scene text recognition (STR)**: ảnh cắt → chuỗi ký tự. Ở đây ảnh cắt = crop biển số từ detector (bài 3). Đọc cả chuỗi một lần, không cắt từng ký tự trước (chương 1, mục 1.4.1).
- **Transformer/attention đủ dùng**: attention = mỗi vị trí hỏi "tôi nên nhìn vào đâu" bằng query–key–value. Encoder (ViT) chia ảnh 64×192 thành mảnh 4×8 → 384 vector đặc trưng. Decoder dùng cross-attention nhìn các vector ảnh để đoán từng ký tự.
- **PARSeq**: huấn luyện bằng *permutation language modeling* (PLM) — thấy nhiều thứ tự đọc (trái→phải, phải→trái, ngẫu nhiên; M = 6 hoán vị/lô), nên cùng một mô hình giải mã được 3 cách: tự hồi quy (AR, từng ký tự trái→phải), không tự hồi quy (NAR, song song), tinh chỉnh lặp (refinement, nhìn cả hai phía để sửa).
- **Ti** (tiny): chiều nhúng 192, encoder 12 lớp 3 đầu, decoder 1 lớp 6 đầu, tối đa 25 ký tự; ≈ 6,04 triệu tham số. App dùng AR + 1 vòng tinh chỉnh.
- **Bộ ký tự 34**: `0-9` + `A-H, J-N, P-V, X-Z, Đ` (không I, O, W; **Đ ≠ D**) + token `[E] [B] [P]` = 37 token.
- Nguồn: `chuong-1.md` §1.4; `chuong-3.md` §3.3.1.

## 2. Chỉ số: exact match và CER (tính tay)

- **Exact match (độ chính xác cả biển)** = số biển chuỗi trùng 100% nhãn / tổng biển.
- **CER** = Σ khoảng cách Levenshtein / Σ số ký tự nhãn (tính trên cả tập, không phải trung bình CER từng biển). Levenshtein = số thêm/xóa/thay tối thiểu.
- Ví dụ tay (số tự dựng để học, **không phải số đo**): 3 biển nhãn `30F26449`, `29A81473`, `51F12345` (24 ký tự). Dự đoán `30F26449` (đúng), `29A8173` (thiếu 1 ký tự: d = 1), `51F12349` (thay 1: d = 1). Exact = 1/3 = 33,3 %; CER = 2/24 = 8,33 %. → hai chỉ số bổ sung nhau: exact khắt khe, CER cho biết "sai gần hay sai xa".
- Code tham chiếu: `edit_counts` trong `notebooks/ocr_char/evaluation.py` (DP Levenshtein, so sánh từng code point nên D ≠ Đ, không chuẩn hóa).
- Xem thêm `chuong-1.md` §1.8.4; McNemar §1.8.5 (so sánh cặp mô hình trên cùng tập; chỉ các biển bất đồng mới mang thông tin).

## 3. Biển HAI HÀNG và CC-DBSCAN repack

**Vấn đề**: biển vuông có hai hàng; PARSeq-Ti đọc một dòng ngang, ảnh vào bị nén về 64×192 nên hai hàng chồng nhau → sót ký tự / đọc sai thứ tự. M0 có 28 dự đoán ngắn hơn nhãn và 10 dài hơn (V; `chuong-4.md` §4.3.1).

**Sơ đồ** (mã thật: `D:\app\vendor\ocr_dbscan_repack_runtime.py`, hàm `repack_plate_cc_dbscan`, dòng 435–700; hàm ghép `_compose_horizontal_repack` dòng 399):

```
crop RGB → xám → Gauss 3×3
   → 4 mặt nạ nhị phân (Otsu, adaptive Gauss C=6 / −6; mỗi cái 2 phân cực)
   → connected components 8-liên thông, lọc hình học (h/H, w/h, diện tích, độ lấp đầy, chạm biên, lồng nhau)
   → chọn tập ứng viên có điểm cao nhất  (n = số "ký tự ứng viên")
n < 4 ──────────────► FALLBACK too_few_components (giữ ảnh gốc)
   → ước lượng độ dốc hàng s (trung vị dy/dx), nếu góc ≤ 14° bù nghiêng:  y' = y − s·(x − 0,5)
   → DBSCAN 1-D trên y' (ε = 0,105, minPts = 2)  ← gom ký tự cùng hàng theo cao độ
   số cụm = 1 → single_row_layout | 0 → no_valid_clusters | >2 → more_than_two_clusters
   2 cụm: tổng phần tử < 5 → insufficient_clustered_chars; tách dọc < 0,20 → insufficient_row_separation
   khung 2 dải bất hợp lệ → invalid_strip_geometry
   hợp lệ → cắt 2 dải, chuẩn hóa cao 48 px, GHÉP:  [ HÀNG TRÊN | ngăn cách 10 px | HÀNG DƯỚI ]
→ (mọi ảnh, kể cả fallback) JPEG q95 → fit-pad 64×192 → [−1,1] → PARSeq-Ti
```

Điểm cốt lõi: **DBSCAN chạy trên một chiều (cao độ y' của tâm ký tự)**. Ký tự cùng hàng có y' gần nhau → cùng cụm; hai hàng → hai cụm. Repack biến bài toán "đọc 2 hàng" thành bài toán quen thuộc "đọc 1 dòng dài".
- Ngưỡng (ε, 0,20, 14°…) đặt **kinh nghiệm**, chưa dò lưới/độ nhạy (`chuong-3.md` §3.3.2).
- Lưu ý: M2 **phải huấn luyện lại**; chạy M0 trên ảnh repack (zero-shot) tụt 514 → 478 biển (V).
- **Cảnh báo nhầm lẫn**: `notebooks/ocr_char/` là nhánh **OCR theo từng ký tự (detector ký tự + `order_detections` với arm C0/C1/C2)** — một hướng thử đã dừng (thiếu nhãn bbox ký tự, `CLAUDE.md` §7). **Không phải** đường repack đang chạy trong app. Hai chỗ giống nhau về ý tưởng (DBSCAN trên cao độ ký tự; ở đó ε = 0,06, τ_gap = 0,10, τ_span = 0,25), khác về mã và số.

## 4. Các biến thể (V, 646 ảnh / 5.254 ký tự) — ĐO ĐƯỢC

| Mô hình | Khác gì | Biển đúng | Exact | Edit | CER |
|---|---|---|---|---|---|
| M0 | PARSeq-Ti, chỉ ảnh thật (5.211), crop gốc | 514 | 79,57 % | 343 | 6,53 % |
| M2 zero-shot | M0 + repack, chưa train lại | 478 | 73,99 % | — | ≈ 8,03 % |
| M2 | train lại với repack + JPEG95 | 526 | 81,42 % | 345 | 6,57 % |
| F | "focused": train lại nhánh A (aug nhẹ), 8 epoch, tiêu chí CER thấp nhất | 523 | 80,96 % | 333 | 6,34 % |
| T4 | tinh chỉnh từ F + 939 ảnh bổ sung + phối cảnh 3D + thu nhỏ 16–48 px | 530 | 82,04 % | 310 | 5,90 % |

Nguồn: `chuong-4.md` Bảng 4.6; sổ `artifacts/train-ledger-20261117/runs.csv`; nhật ký thực nghiệm (OCR-FOCUSED-20261103-001; OCR-HARD-FT-20261118-001).

**Cách đọc đúng**:
1. M2 so với M0: sửa 19 / làm sai 7, McNemar p = 0,029 (V). Nhưng CER **không giảm** (6,53 → 6,57). Chưa tách được tác động riêng của repack khỏi huấn luyện lại + JPEG95 (chưa có lượt đối chứng).
2. F chọn vì **CER thấp nhất**, đổi tiêu chí so với M2 (exact), chấp nhận kém 3 biển đúng. F vs M0 trên V: 16/7, p = 0,093 (chưa ý nghĩa).
3. T4 vs F: sửa 15 / sai 8, **p = 0,210 → chưa có ý nghĩa thống kê**. Số của T4 còn chịu **thiên lệch chọn mô hình** (chọn bằng validation + val_tilt, có thể lạc quan); T4 **chưa có số test, chưa đánh giá lại trong app**; 913/939 ảnh bổ sung mang nhãn đề xuất chưa kiểm thủ công.
4. **Test (T), mở một lần 10/11/2026, F là mô hình chính**: F 509/654 (77,83 %), CER 7,49 %; M2 506 (CER 7,65–8,07 %); M0 494 (75,54 %), CER 7,67 %. F vs M0 p = 0,032 chưa hiệu chỉnh; Holm 4 cặp → 0,126 (không còn < 0,05). KTC CER của hiệu F − M0 chứa 0. Test thấp hơn V 3,1–4,1 điểm %. **T4 không có số test** (không được mở lại).
5. Phân rã test F vs M0: 196 biển ghép hai hàng (M0 174 → F 178), 458 biển fallback (320 → 331) → 11/15 biển tăng nằm ở nhóm **không** repack, nên không quy cho repack.
6. Theo nhóm repack ở V (M0 / M2 / F đúng): ghép hai hàng 235 ảnh (213/219/219); "nhận là một hàng" 211 (184/190/188); "quá ít thành phần" 152 (81/80/80); khác 48 (36/37/36).

**TILT3D (T1, T3) — chưa có ý nghĩa thống kê**: T1/T3 là biến thể augmentation phối cảnh 3D (yaw ±45°, pitch ±35°, roll ±30°, xác suất 0,5; code `notebooks/ocr_tilt3d/augment3d.py`). Trên `val_real` 646 ảnh: F 523 vs T1 530 vs T3 529; McNemar T1 vs F 12/5 p = 0,144; T3 vs F 13/7 p = 0,263; T3 vs T1 3/4 p = 1,0. Chưa đưa vào app (T4 là nhánh dẫn xuất từ nhánh T1 + dữ liệu thêm). Nguồn: nhật ký dòng ~1650–1659. Lưu ý: chạy lại cùng seed không tái lập chính xác (T1: 530/319 vs 528/316 ở hai phiên) → nhiễu seed lớn hơn chênh lệch T3 − T1.

**Vì sao crop nhỏ là điểm nghẽn (ĐO ĐƯỢC, V, mô hình F)**: crop rộng < 30 px: 91 ảnh, 59 sai, **172/333 edit = 52 %** tổng lỗi ký tự, CER 0,244; 30–45 px: 207 ảnh, 87 edit (26 %); ≥ 120 px: 24 ảnh, 0 lỗi. T4 chỉ đọc đúng 33/91 vs F 32/91 ở nhóm < 30 px → cải tiến T4 **không** chạm được điểm nghẽn. Trung vị ảnh sai ở nhóm "quá ít thành phần" ≈ 24×19 px (nhật ký OCR-CER-IMPROVE-20261102-002).
→ Hệ quả thực tế: lỗi chủ yếu do **độ phân giải đầu vào**, nên cải thiện bước detector/độ phân giải (bài 3) có thể quan trọng hơn chỉnh OCR (**ĐỀ XUẤT, chưa chạy**).

## 5. Dữ liệu OCR

- archive8, `20261005-v001-rd`: 5.211 ảnh thật + 4.252 ảnh **sinh** (train), 646 V, 654 T (V và T chỉ ảnh thật).
- Ảnh sinh: font/nền lặp lại, không phải cảnh chụp độc lập; **các thí nghiệm ở Ch4 chỉ train trên 5.211 ảnh thật, không dùng 4.252 ảnh sinh** (`chuong-2.md` ~dòng 163).
- Bộ ký tự 34 (mục 1). Không có nhãn bố cục một/hai hàng cho V → nhóm "hai hàng/một hàng" trong bảng là do **bước repack tự phân loại**, không phải nhãn người.

## 6. Lỗi thường gặp và nhãn đáng ngờ

- Sót/thừa ký tự khi hai hàng bị ép thành một dòng (động cơ của repack).
- Nhầm cặp giống nhau (D/Đ, 0/D, 8/B, 1/7, 5/S…) và crop quá nhỏ (< 30 px) — mục lớn nhất. *(Danh sách cặp nhầm cụ thể: CHƯA XÁC MINH trong bài này; tra `artifacts/ocr-error-review-20261113/wrong_causes.csv` nếu cần.)*
- Biển nghiêng > 14° → bước bù nghiêng tắt (s = 0) → dễ fallback; T4 được thiết kế nhắm vào trường hợp này.
- **3 nhãn validation đáng ngờ**: `72070KB`, `34267KF`, `72105H3` (nhãn gốc dạng "72 070KB"… — định dạng khác thông thường 2 số + sê-ri + 4–5 số). Đã báo, **chưa sửa, chưa mở ảnh xác minh** (≤ 3/646 = 0,46 điểm % ảnh hưởng tối đa). `72070KB`, `72105H3` nằm trong danh sách sai của F.
- **Quyết định C-05 còn treo**: 646 nhãn V được "xác nhận giữ nguyên" bằng lời trong chat, nhưng `manifest.csv` ghi `source_unreviewed` — nên V chưa phải ground truth đã duyệt từng ảnh. Test càng là nhãn nguồn chưa duyệt.

## 6b. Ví dụ cụ thể cho từng khái niệm (bổ sung 22/11/2026)

Ghi chú nguồn: các ví dụ "thật" lấy từ **validation** (không đụng test): `artifacts/ocr-m0-m2-local-20261102/ocr-m0-vs-m2-validation-20261102-003/paired_predictions.csv` (M0 vs M2) và `artifacts/ocr-error-review-20261113/wrong_causes.csv` (123 dòng = 646 − 523, tức danh sách biển F đọc sai; "F" là suy từ con số này, file không ghi tên mô hình). Ảnh chưa mở xem; kích thước/ký tự là từ CSV. Ý nghĩa các mã `cause` (S, T, D, M, L, B, C) **chưa xác minh** — không dùng để kết luận.

**Exact match + CER — ca thật (V, M0 vs M2)**
Nhãn `60Y7182` (7 ký tự). M0 đọc `60Y27482`; M2 đọc `60Y7182`.
M0: chèn `2` sau `Y`, thay `1`→`4` → edit 2, biển sai. M2: edit 0, biển đúng. CER riêng biển này của M0 = 2/7 = 28,6 %.
Ca thứ hai: `30F45865` → M0 `30F05868` (thay `4`→`0`, `5`→`8`: edit 2). Hai biển (15 ký tự): M0 edit 4/15 = 26,7 %, exact 0/2 = 0 %; M2 edit 0, exact 2/2. (Chỉ minh họa phép tính trên hai dòng thật, **không phải** CER của tập.)

**Biển hai hàng và CC-DBSCAN — từng bước (MINH HỌA tự dựng; nhãn `59C149684` có thật ở V, đã được bước repack ghép hai hàng, nhưng cách chia hàng và các giá trị y' dưới đây là giả định để học)**
```
Bước 0  crop (hai hàng)            Bước 1-2  CC lọc → 9 hộp ứng viên, đo cao độ tâm
 ┌───────────────┐                   hàng trên : 5 9 C 1       y' ≈ 0,28 0,27 0,29 0,28
 │  5 9 C 1      │                   hàng dưới : 4 9 6 8 4     y' ≈ 0,72 0,73 0,71 0,72 0,73
 │  4 9 6 8 4    │
 └───────────────┘
Bước 3  DBSCAN 1-D (ε = 0,105, minPts = 2) trên y'
   0,27 0,28 0,28 0,29 | …khoảng trống 0,44… | 0,71 0,72 0,72 0,73 0,73
   └── cụm 0 (4 phần tử)                      └── cụm 1 (5 phần tử)
   kiểm: 2 cụm ✔, tổng 9 ≥ 5 ✔, tách dọc 0,72−0,28 = 0,44 ≥ 0,20 ✔
Bước 4  repack: cắt 2 dải, mỗi dải chuẩn hóa cao 48 px, ghép ngang
   [ 5 9 C 1 ][ngăn 10px][ 4 9 6 8 4 ]  →  JPEG95 → 64×192 → PARSeq → "59C149684"
```
Hai hàng nằm sát nhau (tách dọc < 0,20) hoặc chỉ ra 1 cụm → fallback, giữ nguyên ảnh.

**Repack và M0→M2 — ca thật ở V (cả hai đều từ `paired_predictions.csv`, `repack_status = repacked_two_row`)**
| Nhãn | M0 | M2 |
|---|---|---|
| `60Y7182` | `60Y27482` | `60Y7182` |
| `30F45865` | `30F05868` | `30F45865` |
| `66K152764` | `66X152764` | `66K152764` |
Ngược lại M2 cũng làm hỏng ca khác, ví dụ nhãn `36B525167`: M0 đúng, M2 đọc `36B315167` (cũng `repacked_two_row`). Đó là lý do M2 chỉ hơn M0 12 biển ròng (sửa 19 / hỏng 7).

**F và T4 — nhìn qua số edit trên cùng 646 ảnh (V)**: F 333 edit → T4 310 edit (−23). Nghĩa là trung bình bớt khoảng 0,036 lỗi ký tự/biển; T4 sửa 15 biển, làm sai 8 (p = 0,21). Ví dụ chưa tìm được ca đối chiếu F vs T4 trong artifacts đã đọc (**chưa xác minh**, cần mở `artifacts/val-real-t4-20261118/`).

**Lỗi crop nhỏ — ca thật ở V (`wrong_causes.csv`, mọi dòng `fallback_original`)**
| Nhãn | Đọc ra | Edit | Kích thước crop (rộng×cao px) |
|---|---|---|---|
| `29KT00430` (9 ký tự) | `87E4766` | 9 | 26 × 11 |
| `51C15984` | `63HC0003` | 8 | 20 × 22 |
| `51B19230` | `61A09233` | 4 | 19 × 19 |
| `60K02645` | `29A02645` | 3 | 24 × 24 |
Ca đầu: edit 9 / 9 ký tự → CER riêng 100 %. Crop cao 11 px, một ký tự chỉ vài pixel → không cải được bằng OCR mạnh hơn. Đây là hình ảnh cụ thể của "52 % lỗi nằm ở crop < 30 px".

## 7. Câu hỏi kiểm tra (đáp án ở cuối, đọc sau khi đã trả lời)

1. OCR cảnh khác "cắt từng ký tự rồi phân loại" ở điểm nào? Vì sao PARSeq-Ti đọc cả chuỗi?
2. PLM giúp một mô hình giải mã được những cách nào? Cách nào đang dùng trong app?
3. Tính tay: nhãn `29A81473`, `51F12345`, `30F26449`; dự đoán `29A8173`, `51F12349`, `30F26449`. Exact và CER?
4. Vì sao CER tính "tổng edit / tổng ký tự" mà không phải trung bình CER từng biển?
5. Vì sao PARSeq một dòng đọc sai biển hai hàng?
6. Kể các bước CC-DBSCAN từ crop đến ảnh ghép. DBSCAN chạy trên đại lượng gì, mấy chiều?
7. Khi nào repack **không** ghép và giữ ảnh gốc? Kể ≥ 4 lý do fallback.
8. Đọc bảng: M2 hơn M0 bao nhiêu biển ở V, và vì sao vẫn chưa kết luận "repack giúp"?
9. T4 hơn F 7 biển (530 vs 523). Có được viết "T4 tốt hơn F một cách có ý nghĩa" không? Vì sao? Số test của T4 là bao nhiêu?
10. 52 % lỗi nằm ở đâu và nói lên điều gì về hướng cải tiến?

### Đáp án gợi ý
1. Đọc cả chuỗi, không phụ thuộc cắt ký tự (dính/đứt nét làm hỏng); PARSeq-Ti nhỏ, chạy CPU. 2. AR / NAR / refinement; app dùng AR + 1 vòng refinement. 3. Exact 1/3 = 33,3 %; edit 0+1+1 = 2 / 24 ký tự = 8,33 %. 4. Biển dài có trọng số lớn hơn; tránh biển ngắn làm lệch; khớp mẫu số 5.254. 5. Ảnh bị nén về 64×192, hai hàng chồng/chiếm ít pixel, thứ tự đọc sai. 6. Xám → 4 mặt nạ → CC lọc → ứng viên → bù nghiêng → DBSCAN 1-D trên y' → 2 cụm → cắt, chuẩn hóa 48 px, ghép ngang → JPEG95 → PARSeq. 7. too_few_components, single_row_layout, no_valid_clusters, more_than_two_clusters, insufficient_clustered_chars, insufficient_row_separation, invalid_strip_geometry. 8. +12 biển (526 vs 514, p = 0,029), CER gần như đổi 6,53→6,57; chưa có đối chứng tách repack khỏi huấn luyện lại + JPEG95; trong nhóm không đổi ảnh M2 cũng tăng 6 biển. 9. Không: p = 0,210, thiên lệch chọn mô hình, nhãn bổ sung chưa kiểm; test của T4: **không có** (test đã mở một lần, F là mô hình test). 10. Crop < 30 px; chất lượng/độ phân giải đầu vào, T4 không cải thiện nhóm này.

## 8. Kết quả buổi học

*(Cập nhật sau khi sinh viên trả lời — hiện đang chờ.)*
