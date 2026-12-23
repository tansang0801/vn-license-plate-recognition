# Báo cáo đối chứng: Đơn lẻ vs Kết hợp đôi một các mô hình (2026-12-14)

Tài liệu tổng hợp 3 thí nghiệm thực nghiệm trên CPU (chỉ suy luận, không huấn luyện lại, không sửa dữ liệu gốc, không chạm tập test đã khóa) nhằm trả lời câu hỏi: **khi đứng đơn lẻ và khi kết hợp đôi một (`M0`, `M1`, `M2`, và đối chiếu thêm `F`, `T4`), chất lượng và độ trễ của hệ thống thay đổi thế nào?**

---

## 1. Checkpoint và dữ liệu sử dụng

- **Detection:**
  - `Det_M0`: `C:\Users\PC\Downloads\model detection best\best (det-M0-bg544-20261023).pt` (YOLO11n trước street fine-tune)
  - `Det_M1`: `D:\app\models\detection\best.pt` (YOLO11n sau street fine-tune ×3, bản đang gắn trong app)
- **OCR:**
  - `OCR_M0`: `C:\Users\PC\Downloads\model detection best\best (ocr-01-baseline-20261008).pt` (PARSeq-Ti baseline, không repack)
  - `OCR_M2`: `C:\Users\PC\Downloads\model detection best\best_m2_dbscan_parseq.pt` (PARSeq-Ti + CC-DBSCAN repack)
  - `OCR_F`: `C:\Users\PC\Downloads\model detection best\best (ocr-03-focused-20261103).pt`
  - `OCR_T4`: `D:\app\models\ocr\best.pt` (bản mới nhất đang gắn trong app, trùng `best_tilt_candidate_T4.pt`)
- **Dữ liệu (chỉ dùng validation/eval):**
  1. **VNLP validation** (`600` ảnh toàn cảnh lấy mẫu theo `seed=20261126` từ 3.723 ảnh validation, có GT bbox + `normalized_plate`).
  2. **Street-eval** (`162` ảnh đường phố hoàn chỉnh nhãn, `361` GT bbox tại `D:\TLCN\street-eval-20261106-v001`).
  3. **OCR validation** (`646` ảnh crop chuẩn hóa tại `D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd`).

---

## 2. Thí nghiệm 1 — Ghép cặp Pipeline End-to-End (Detection × OCR) trên 600 ảnh VNLP validation

Script: [exp1_pairwise_e2e_vnlp.py](file:///d:/ChatGPT/TLCN-KLTN/scripts/exp1_pairwise_e2e_vnlp.py) | Artifact: [summary.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp1_e2e_vnlp/summary.csv) (`standard640`, `conf=0.25`, `nms_iou=0.7`, `match_iou=0.5`).

| Tổ hợp Pipeline | TP | FP | FN | Precision | Recall | E2E Đúng / 600 | E2E Acc | E2E CER | Det (ms) | OCR (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Det_M0 + OCR_M0` | 600 | 8 | 0 | 0,9868 | 1,0000 | 564 | 94,00% | 0,0101 | 46,1 | 58,0 |
| `Det_M0 + OCR_M2` | 600 | 8 | 0 | 0,9868 | 1,0000 | 573 | 95,50% | 0,0073 | 46,1 | 57,7 |
| `Det_M0 + OCR_F` | 600 | 8 | 0 | 0,9868 | 1,0000 | 578 | 96,33% | 0,0060 | 46,1 | 58,3 |
| `Det_M0 + OCR_T4` | 600 | 8 | 0 | 0,9868 | 1,0000 | **582** | **97,00%** | **0,0054** | 46,1 | 64,7 |
| `Det_M0 + Cascade(M2->M0_fb)` | 600 | 8 | 0 | 0,9868 | 1,0000 | 579 | 96,50% | 0,0062 | 46,1 | 96,7 |
| `Det_M0 + ScoreMax(M2,M0)` | 600 | 8 | 0 | 0,9868 | 1,0000 | 581 | 96,83% | 0,0058 | 46,1 | 115,6 |
| `Det_M1 + OCR_M0` | 600 | 13 | 0 | 0,9788 | 1,0000 | 557 | 92,83% | 0,0111 | 45,4 | 57,1 |
| `Det_M1 + OCR_M2` | 600 | 13 | 0 | 0,9788 | 1,0000 | 575 | 95,83% | 0,0073 | 45,4 | 57,1 |
| `Det_M1 + OCR_F` | 600 | 13 | 0 | 0,9788 | 1,0000 | 575 | 95,83% | 0,0071 | 45,4 | 74,1 |
| `Det_M1 + OCR_T4` | 600 | 13 | 0 | 0,9788 | 1,0000 | **582** | **97,00%** | **0,0056** | 45,4 | 58,2 |
| `Det_M1 + Cascade(M2->M0_fb)` | 600 | 13 | 0 | 0,9788 | 1,0000 | 579 | 96,50% | 0,0064 | 45,4 | 95,4 |
| `Det_M1 + ScoreMax(M2,M0)` | 600 | 13 | 0 | 0,9788 | 1,0000 | 579 | 96,50% | 0,0065 | 45,4 | 114,2 |

**Nhận xét chính:**
- Trên ảnh VNLP validation (chụp chính diện, đã bão hòa về Detection với Recall 100% ở cả `Det_M0` và `Det_M1`), chất lượng End-to-End phụ thuộc chủ yếu vào khâu **OCR**: nâng từ `OCR_M0` → `OCR_M2` tăng từ `94,00%` → `95,50%` (trên `Det_M0`) và `92,83%` → `95,83%` (trên `Det_M1`); lên `OCR_T4` đạt **97,00% (582/600)**.
- Khi ghép đôi `Cascade(M2->M0_fb)` (chỉ dùng `M0` bổ trợ khi `M2` rơi vào `fallback_original`, chọn chuỗi có score cao hơn) trên pipeline VNLP, tỷ lệ đọc đúng tăng lên **96,50% (579/600)** so với `M0` và `M2` đứng riêng, nhưng độ trễ OCR tăng từ ~57–58 ms lên ~95–97 ms/biển (và `ScoreMax` tốn ~115 ms/biển).

---

## 3. Thí nghiệm 2 — Kết hợp đôi một trong Detection (`Det_M0` + `Det_M1`) trên 162 ảnh đường phố

Script: [exp2_pairwise_det_street.py](file:///d:/ChatGPT/TLCN-KLTN/scripts/exp2_pairwise_det_street.py) | Artifact: [summary.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp2_det_street/summary.csv) (`361` GT boxes).

| `imgsz` | Phương án | TP | FP | FN | Precision | Recall | F1 | FP/ảnh | Độ trễ (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | `Single Det_M0 (conf>=0.25)` | 111 | 428 | 250 | 0,2059 | 0,3075 | 0,2467 | 2,642 | 46,8 |
| 640 | `Single Det_M1 (conf>=0.25)` | 103 | 107 | 258 | 0,4905 | 0,2853 | 0,3608 | 0,660 | 42,7 |
| 640 | `Union+NMS (M0@0.25 + M1@0.25)` | 123 | 414 | 238 | 0,2291 | **0,3407** | 0,2739 | 2,556 | 89,6 |
| 640 | `WBF Equal w=[0.5,0.5]` | 115 | 199 | 246 | 0,3662 | 0,3186 | 0,3407 | 1,228 | 89,6 |
| 640 | `WBF Weighted w=[0.35,0.65]` | 114 | 131 | 247 | 0,4653 | 0,3158 | **0,3762** | 0,809 | 89,6 |
| 640 | `Consensus (M0@0.25 & M1@0.25)` | 89 | 74 | 272 | **0,5460** | 0,2465 | 0,3397 | **0,457** | 89,6 |
| 640 | `M1@0.25 + M0@0.50 Rescue+NMS` | 108 | 124 | 253 | 0,4655 | 0,2992 | 0,3642 | 0,765 | 89,6 |
| 1280 | `Single Det_M0 (conf>=0.25)` | 259 | 381 | 102 | 0,4047 | 0,7175 | 0,5175 | 2,352 | 95,5 |
| 1280 | `Single Det_M1 (conf>=0.25)` | 256 | 111 | 105 | 0,6975 | 0,7091 | 0,7033 | 0,685 | 100,6 |
| 1280 | `Union+NMS (M0@0.25 + M1@0.25)` | **282** | 387 | **79** | 0,4215 | **0,7812** | 0,5476 | 2,389 | 196,1 |
| 1280 | `WBF Equal w=[0.5,0.5]` | 262 | 182 | 99 | 0,5901 | 0,7258 | 0,6509 | 1,123 | 196,1 |
| 1280 | `WBF Weighted w=[0.35,0.65]` | 260 | 132 | 101 | 0,6633 | 0,7202 | 0,6906 | 0,815 | 196,1 |
| 1280 | `Consensus (M0@0.25 & M1@0.25)` | 232 | **61** | 129 | **0,7918** | 0,6427 | **0,7095** | **0,377** | 196,1 |
| 1280 | `M1@0.25 + M0@0.50 Rescue+NMS` | 260 | 136 | 101 | 0,6566 | 0,7202 | 0,6869 | 0,840 | 196,1 |

**Nhận xét chính:**
- Trên ảnh đường phố (`imgsz 1280`), kết hợp `Det_M0 + Det_M1` tạo ra **đánh đổi rõ rệt giữa Precision, Recall và độ trễ**:
  - **Union+NMS** kéo Recall lên cao nhất (**0,7812**, bắt thêm 26 biển) nhưng kéo theo báo nhầm của `M0` (FP tăng từ 111 lên **387**, Precision tụt từ 0,6975 xuống 0,4215).
  - **Consensus (đồng thuận cả 2 model)** cắt giảm gần một nửa số báo nhầm còn **61 FP** (`0,377 FP/ảnh`), đẩy Precision lên **0,7918** và F1 lên **0,7095**, nhưng đánh mất 24 biển đúng (Recall giảm từ 0,7091 xuống 0,6427).
  - **WBF có trọng số** cân bằng hơn nhưng ở `imgsz 1280` vẫn có F1 (`0,6906`) thấp hơn **`Single Det_M1` (`0,7033`)** và **tốn gấp đôi thời gian xử lý** (196,1 ms so với 100,6 ms). Do đó `Single Det_M1` vẫn là điểm vận hành hợp lý nhất cho ứng dụng thời gian thực.

---

## 4. Thí nghiệm 3 — Đơn lẻ vs Kết hợp đôi một trong OCR trên 646 ảnh OCR validation

Script: [exp3_pairwise_ocr_val.py](file:///d:/ChatGPT/TLCN-KLTN/scripts/exp3_pairwise_ocr_val.py) | Artifact: [summary.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp3_ocr_val/summary.csv).

| Cấu hình | Đúng / 646 | Exact Acc | Edit | CER | Tỷ lệ gọi model 2 | W/L so với chính (McNemar p) | Độ trễ TB (ms) |
|---|---:|---:|---:|---:|---:|---|---:|
| `OCR_M0` (đơn lẻ) | 514 | 79,57% | 343 | 6,53% | — | — | 96,75 |
| `OCR_M2` (đơn lẻ) | 526 | 81,42% | 345 | 6,57% | — | — | 92,46 |
| `OCR_F` (đơn lẻ) | 523 | 80,96% | 333 | 6,34% | — | — | 93,78 |
| `OCR_T4` (đơn lẻ) | **530** | **82,04%** | **310** | **5,90%** | — | — | 93,53 |
| `ScoreMax(OCR_M0, OCR_M2)` | 526 | 81,42% | 326 | 6,20% | 100,0% | 4/4 (p=1,0000) | 189,21 |
| `Oracle(OCR_M0, OCR_M2)` *(trần lý thuyết)* | 533 | 82,51% | 322 | 6,13% | 100,0% | 7/0 (p=0,0156) | 189,21 |
| `ScoreMax(OCR_M0, OCR_T4)` | 531 | 82,20% | 305 | 5,81% | 100,0% | 10/9 (p=1,0000) | 190,28 |
| `Oracle(OCR_M0, OCR_T4)` *(trần lý thuyết)* | 542 | 83,90% | 311 | 5,92% | 100,0% | 12/0 (p=0,0005) | 190,28 |
| `ScoreMax(OCR_M2, OCR_F)` | 524 | 81,11% | 339 | 6,45% | 100,0% | 2/4 (p=0,6875) | 186,24 |
| `ScoreMax(OCR_M2, OCR_T4)` | 524 | 81,11% | 332 | 6,32% | 100,0% | 5/11 (p=0,2101) | 185,99 |
| `ScoreMax(OCR_F, OCR_T4)` | 523 | 80,96% | 330 | 6,28% | 100,0% | 5/12 (p=0,1435) | 187,31 |
| `Cascade(OCR_M2->OCR_M0 \| fallback_only)` | 524 | 81,11% | 335 | 6,38% | 63,6% | 2/4 (p=0,6875) | 154,02 |
| `Cascade(OCR_M2->OCR_M0 \| score<0.90)` | 525 | 81,27% | 334 | 6,36% | 7,6% | 1/2 (p=1,0000) | 99,80 |
| `Cascade(OCR_T4->OCR_M0 \| score<0.90)` | **532** | **82,35%** | **304** | **5,79%** | 10,2% | 4/2 (p=0,6875) | 103,41 |

**Nhận xét chính:**
- **Có tính bù trừ tiềm năng (Oracle):** Các cặp model có sai khác thực sự — ví dụ `Oracle(M0, M2)` đạt **533/646**, `Oracle(M0, T4)` đạt **542/646** (`+12` ca so với `T4` đơn, `p=0,0005`).
- **Nhưng chọn theo điểm tin cậy softmax (`ScoreMax`) không khai thác được hết trần Oracle:** Phần lớn cặp `ScoreMax` chỉ ngang hoặc thấp hơn model đơn mạnh hơn (vì model đọc sai vẫn có thể tự tin với `score` cao hơn). Với cặp `M0 + M2` trên 646 crop OCR validation, `ScoreMax(M0, M2)` giữ nguyên `526/646` (chỉ giảm được CER từ `6,57%` → `6,20%`, tức 345 → 326 edit).
- **Cascade theo ngưỡng `score < 0.90` (`T4 -> M0`):** Chỉ gọi `M0` trên `10,2%` số ảnh (độ trễ tăng nhẹ `93,5 → 103,4 ms`), nhích nhẹ từ `530` lên `532/646` (CER `5,90% → 5,79%`), nhưng chênh lệch `4 thắng / 2 thua` (`p = 0,6875`) chưa đủ ý nghĩa thống kê để khẳng định vượt trội model đơn `T4`.

---

## 5. Kết luận tổng hợp cho khóa luận

1. **Kết hợp hữu ích nhất trong hệ thống là ghép chéo khâu (Detection × OCR):** Nâng cấp từ cặp baseline `Det_M0 + OCR_M0` lên `Det_M1 + OCR_T4` (hoặc `Det_M1 + OCR_M2` ở mốc trung gian) tạo bước nhảy rõ rệt ở cả độ chính xác nhận dạng trên VNLP (`94,00% → 97,00%`) lẫn giảm 71% báo nhầm ngoài đường phố (`381 → 111 FP`), mà vẫn giữ nguyên kiến trúc 1 detector + 1 OCR.
2. **Kết hợp hai model cùng khâu (`Det_M0 + Det_M1` hoặc `OCR_M0 + OCR_M2/F/T4`) là phép đánh đổi, không phải cải thiện miễn phí:**
   - Ở **Detection**, chỉ có ích khi muốn đổi hướng ưu tiên (dùng *Consensus* để ép Precision lên `0,7918`, hoặc *Union* để kéo Recall lên `0,7812`), nhưng phải trả giá gấp đôi thời gian suy luận.
   - Ở **OCR**, dùng *ScoreMax* hay *Cascade* chỉ giúp giảm nhẹ CER hoặc tăng 1–2 ca trên validation chứ chưa vượt có ý nghĩa thống kê so với model đơn tốt nhất (`T4`), do điểm softmax của PARSeq chưa phản ánh hoàn hảo độ đúng thực tế.

> **Đính chính & bổ sung kiểm định thống kê (2026-12-15, `artifacts/thesis-stats-20261215/`):**
> - **Detection `Two-Zone Gate (D6 + D5)` trên 162 ảnh đường phố (`18` video, `1280`):** Kiểm định cụm bootstrap (`2.000` lần, `seed = 20261110`) và Wilcoxon 18 video xác nhận `Two-Zone (0,45)` giảm có ý nghĩa thống kê `30,6%` số khung nhận nhầm mỗi ảnh (`ΔFP/ảnh = -0,210 [-0,335; -0,102]`, giảm `10/0/8` video, Wilcoxon `p = 0,0020`) và tăng Precision (`p = 0,0068`), nhưng đổi lại giảm nhẹ Recall (`ΔR = -0,028`, `p = 0,0312`) và **hiệu F1 (`+0,016 [-0,003; +0,038]`, Wilcoxon `G = 17: p = 0,1294`) chưa đạt ý nghĩa thống kê**; biến thể `Two-Zone (0,35)` có mọi KTC chứa 0 (`FP/ảnh p = 0,6973`, `F1 p = 0,8926`).
> - **Cổng đồng thuận OCR (`M0 + T4` ở Mục 6.1) — so sánh ngang độ phủ `78,2%` (`505/646`):** Khi giữ đúng cùng độ phủ `505/646`, chỉ cần nâng ngưỡng `T4` đơn lẻ lên `score >= 0,9810` (`0` tie) đạt `489/505` (**`96,83%`**, lọt lỗi `3,17%`), tương đương đồng thuận `M0 + T4` (`488/505 = 96,63%`, lọt lỗi `3,37%`; hiệu tỉ lệ lọt lỗi `+0,20% [-1,00; +1,49]%`, McNemar lọt lỗi `5/6, p = 1,0000`) với một nửa chi phí tính toán. Ở mức `80,0%` (`517/646`), `M0 + M2` (`95,16%`) so với `M2 >= 0,9803` (`94,20%`) cũng chưa có ý nghĩa thống kê (`11/6, p = 0,3323`). Đồng thời, không dùng kiểm định McNemar cho trần lý thuyết `Oracle` ở Mục 4.
> - **Mục 6.3 (`84` khung đường phố khó):** Đã rút khỏi Chương 4 v12 (xem ghi chú đính chính tại Mục 6.3 bên dưới).

---

## 6. Thí nghiệm 4 — Các cơ chế kết hợp thực tiễn cho báo cáo khóa luận

Script: [exp4_practical_combinations.py](file:///d:/ChatGPT/TLCN-KLTN/scripts/exp4_practical_combinations.py) | Thư mục kết quả: `artifacts/pairwise-model-combination-20261214/exp4_practical/`.

### 6.1. Cổng đồng thuận tin cậy kép trong OCR (646 ảnh OCR validation)
So sánh hệ thống **tự động cho qua (`score >= 0,95`)** khi dùng 1 model đơn lẻ vs khi yêu cầu **2 model đồng thuận + cùng `score >= 0,95`** ([ocr_single_gates.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp4_practical/ocr_single_gates.csv), [ocr_pair_consensus_gates.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp4_practical/ocr_pair_consensus_gates.csv)):

| Cơ chế kiểm duyệt tự động | Độ phủ tự động | Đúng / Tổng tự động | Độ chính xác tự động | Tỷ lệ lọt lỗi |
|---|---:|---:|---:|---:|
| `Single OCR_M0 (score >= 0,95)` | 83,9% (542/646) | 499 / 542 | 92,07% | 7,93% |
| `Single OCR_M2 (score >= 0,95)` | 86,7% (560/646) | 511 / 560 | 91,25% | 8,75% |
| `Single OCR_F (score >= 0,95)` | 87,3% (564/646) | 515 / 564 | 91,31% | 8,69% |
| `Single OCR_T4 (score >= 0,95)` | 83,7% (541/646) | 513 / 541 | 94,82% | 5,18% |
| `Pair Agree(M0, M2) & score >= 0,95` | 80,0% (517/646) | 492 / 517 | **95,16%** | **4,84%** |
| `Pair Agree(M2, T4) & score >= 0,95` | 80,8% (522/646) | 501 / 522 | **95,98%** | **4,02%** |
| `Pair Agree(F, T4) & score >= 0,95` | 81,3% (525/646) | 504 / 525 | **96,00%** | **4,00%** |
| `Pair Agree(M0, T4) & score >= 0,95` | 78,2% (505/646) | 488 / 505 | **96,63%** | **3,37%** |

- **Kết hợp hậu kiểm cú pháp biển số VN (`Format+ScoreMax`)** ([ocr_format_scoremax.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp4_practical/ocr_format_scoremax.csv)): cặp `OCR_M0 + OCR_M2` tăng từ `514/646` (`M0`) và `526/646` (`M2`) lên **527/646 (81,58%)**, giảm tổng lỗi ký tự từ `343–345` xuống **325**; cặp `OCR_M0 + OCR_T4` đạt **531/646 (82,20%)**.

### 6.2. Chiến lược phát hiện hai vùng (`Two-Zone Detection Gate`) trên 162 ảnh đường phố (`imgsz 1280`)
Artifact: [det_street_two_zone.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp4_practical/det_street_two_zone.csv).

| Chiến lược | TP | FP | FN | Precision | Recall | F1 | FP/ảnh | Độ trễ (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Single Det_M1 (conf>=0,25)` | 256 | 111 | 105 | 0,6975 | 0,7091 | 0,7033 | 0,685 | 95,0 |
| `Consensus (M1>=0,25 & M0>=0,25)` | 232 | **63** | 129 | **0,7864** | 0,6427 | 0,7073 | **0,389** | 190,0 |
| `Two-Zone (M1>=0,45; 0,25..0,45 & M0>=0,25)` | 246 | 77 | 115 | 0,7616 | 0,6814 | **0,7193** | 0,475 | 190,0 |
| `Two-Zone (M1>=0,40; 0,20..0,40 & M0>=0,25)` | 251 | 93 | 110 | 0,7297 | 0,6953 | 0,7121 | 0,574 | 190,0 |
| `Two-Zone (M1>=0,35; 0,15..0,35 & M0>=0,25)` | **261** | 115 | **100** | 0,6941 | **0,7230** | 0,7083 | 0,710 | 190,0 |

- **Ý nghĩa:** Thay vì bắt đồng thuận cứng toàn bộ (làm tụt Recall xuống 0,6427), giữ thẳng khung `M1 >= 0,45` và chỉ dùng `M0` xác nhận vùng nghi ngờ (`0,25–0,45`) giúp nâng **F1 từ 0,7033 → 0,7193** và cắt giảm **30,6% số khung báo nhầm (111 → 77 FP)**.
- **Lưu ý đối chiếu kỹ thuật:** Ở Mục 3 (`exp2_pairwise_det_street.py`), phép `Consensus` dùng ghép cặp 1–1 tham lam (`61` FP, `P = 0,7918`, `F1 = 0,7095`), còn ở Mục 6.2 (`exp4_practical_combinations.py`), hàm lọc `two_zone_filter` kiểm tra tồn tại khung chồng lấn `any(IoU >= 0,5)` (`63` FP, `P = 0,7864`, `F1 = 0,7073`). Chênh lệch `2` khung FP này do có `2` cặp khung `M1` gần nhau cùng khớp với `1` khung `M0`. Khi đưa vào khóa luận, cần ghi rõ nguồn nhãn của `street-eval` (`110/162` ảnh là nhãn đề xuất, chưa kiểm thủ công) và `ai-hard-find-20261116` (nhãn đề xuất từ đọc trực tiếp/khung tham chiếu, chưa kiểm thủ công toàn bộ).

### 6.3. Đánh giá End-to-End trên 84 khung hình đường phố khó thực tế (`ai-hard-find-20261116/frames/`)
Artifact: [hard_street_frames_e2e.csv](file:///d:/ChatGPT/TLCN-KLTN/artifacts/pairwise-model-combination-20261214/exp4_practical/hard_street_frames_e2e.csv). *(Ghi chú: mỗi khung hình chỉ có nhãn chuỗi cho 1 biển mục tiêu sạch không chứa `?`, nên `hit` đo tỷ lệ phát hiện và đọc đúng chính xác biển mục tiêu trong khung hình).*

> **Đính chính (2026-12-15 — đã rút khỏi Chương 4 v12):** Kiểm toán nguồn `artifacts/ai-hard-find-20261116/plate_presence.csv` xác nhận bảng dưới đây đọc trực tiếp `labels.csv` mà chưa lọc trạng thái duyệt ảnh: trong `84` dòng chỉ có `32/84` (`38,1%`) mẫu `Y` (biển nguyên đã xác nhận), còn lại lẫn **`52/84` (`61,9%`) mẫu chưa xác nhận** (`27/84` mẫu `P` biển bị cắt và `25/84` mẫu `N` crop không có biển). Ngoài ra `84` dòng chỉ nằm trên `74` khung hình duy nhất (**`10` lượt lặp khung hình** từ `8` ảnh lặp `2–4` lần) và tiêu chí `any(p == gt)` thiên vị detector sinh nhiều khung dự đoán hơn. Toàn bộ số liệu gốc dưới đây chỉ giữ lại để lưu vết nội bộ và đã rút khỏi khóa luận (Chương 4 v12).

| Cấu hình ảnh | Tổ hợp | Số khung phát hiện / ảnh | Đọc đúng biển mục tiêu / 84 | Tỷ lệ Hit | Sai ≤ 1 ký tự |
|---|---|---:|---:|---:|---:|
| `standard640` | `Det_M0 + OCR_M0` | 3,68 | 32 | 38,10% | 39 |
| `standard640` | `Det_M0 + OCR_M2` | 3,68 | 30 | 35,71% | 40 |
| `standard640` | `Det_M0 + OCR_T4` | 3,68 | 35 | 41,67% | 40 |
| `standard640` | `Det_M1 + OCR_M0` | **2,38** | 34 | 40,48% | 44 |
| `standard640` | `Det_M1 + OCR_M2` | **2,38** | 31 | 36,90% | 42 |
| `standard640` | `Det_M1 + OCR_T4` | **2,38** | **36** | **42,86%** | 44 |
| `standard640` | `Det_M1 + Format+ScoreMax(M0,T4)` | **2,38** | **36** | **42,86%** | **45** |
| `standard1280` | `Det_M0 + OCR_M0` | 4,19 | 41 | 48,81% | 52 |
| `standard1280` | `Det_M0 + OCR_M2` | 4,19 | 39 | 46,43% | 54 |
| `standard1280` | `Det_M0 + OCR_T4` | 4,19 | 41 | 48,81% | 52 |
| `standard1280` | `Det_M0 + Format+ScoreMax(M0,T4)` | 4,19 | **43** | **51,19%** | 53 |
| `standard1280` | `Det_M1 + OCR_M0` | **3,07** | 38 | 45,24% | 52 |
| `standard1280` | `Det_M1 + OCR_M2` | **3,07** | 38 | 45,24% | **55** |
| `standard1280` | `Det_M1 + OCR_T4` | **3,07** | 42 | 50,00% | 54 |
| `standard1280` | `Det_M1 + Format+ScoreMax(M2,T4)` | **3,07** | 40 | 47,62% | **55** |
