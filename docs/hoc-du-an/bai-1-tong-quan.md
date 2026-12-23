# Bài 1 — Bản đồ tổng thể + ML nền tảng (tóm tắt bài giảng, có ví dụ)

> Tài liệu học, không phải nội dung báo cáo. Số liệu trích từ `CLAUDE.md`, `docs/tieu-luan/noi-dung/chuong-1.md`, `chuong-3.md` (kiểm 22/11/2026), ghi rõ validation hay test. Mục "VÍ DỤ MINH HỌA" là ví dụ tự dựng để hiểu khái niệm, **không phải kết quả chạy thật**.

## 1. Bài toán ALPR và độ khó với biển Việt Nam
- ALPR = ảnh có xe → chuỗi ký tự biển số (chuong-1 §1.1.1).
- Bộ ký tự 34: `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ` (không I, O, W).

| Khó khăn | Ví dụ cụ thể |
|---|---|
| Biển 1 hàng vs 2 hàng | 1 hàng: `31F5724` một dòng. 2 hàng: `59C149684` (nguồn chuong-1 §1.1.2) in thành `59C1` / `49684`. Đọc sai thứ tự hàng → `4968459C1`, sai hoàn toàn dù từng ký tự đúng |
| Đ ≠ D | `60MĐ102150` (chuong-1 §1.1.2) khác `60MD102150`; chỉ khác nét gạch, ảnh nhỏ thì nét mất |
| Nghiêng | tấm biển xoay 15° thì hàng chữ chéo, tách hàng theo "y" sẽ lẫn |
| Nhỏ/xa | trung vị crop ~24×19 px ở 72 ảnh nhóm "quá ít thành phần", validation OCR (chuong-1 Bảng 1.1): mỗi ký tự chỉ vài pixel |
| Chữ khác trong cảnh | biển hiệu cửa hàng bị khoanh nhầm là biển số |

## 2. Pipeline
```
Ảnh toàn cảnh ► DETECTOR (YOLO11n, D6) ► khung ► CROP ► CC-DBSCAN REPACK ► OCR (PARSeq-Ti, T4) ► chuỗi
```
Lý do chia 2 giai đoạn: đo/thay từng mô hình riêng; hai nhiệm vụ khác nhau; hợp CPU. Lỗi bước 1 lan sang bước 2 → **không nhân hai độ chính xác**.

**VÍ DỤ MINH HỌA — một ảnh đi qua pipeline** (con số kích thước crop là giả định; 1280, đệm 114, 64×192 lấy từ chuong-3 §3.1 sơ đồ 3.1):
1. Ảnh đường phố 1280×720, một xe máy, biển 2 hàng `59C1`/`49684`.
2. Tiền xử lý detection: letterbox về 1280×1280, phần thừa đệm giá trị 114.
3. D6 trả khung biển + confidence (giữ nếu ≥ 0,25 ở cấu hình app).
4. Crop từ ảnh RGB gốc, giả sử 90×70 px.
5. CC-DBSCAN: tìm các "đốm" ký tự (thành phần liên thông), gom theo toạ độ y → 2 cụm = 2 hàng → ghép thành 1 dòng `59C1`+`49684`. Nếu không tách được 2 cụm → fallback giữ crop nguyên.
6. Resize fit-pad về 64×192 (đệm 114), chuẩn hoá.
7. PARSeq-Ti (T4) đọc từng ký tự → `59C149684`.
8. Đầu ra: khung, confidence, chuỗi, OCR score, trạng thái gom hàng.

## 3. ML nền tảng — mỗi khái niệm một ví dụ
- **Model/trọng số**: như bộ núm điều chỉnh âm thanh dàn loa; train = vặn núm cho tới khi nghe đúng.
- **Loss** — ví dụ số (toy, cross-entropy = −ln p): ký tự thật là `Đ`. Model cho p(Đ)=0,9 → loss = −ln 0,9 ≈ 0,105 (phạt nhẹ). Model cho p(Đ)=0,1 → loss = −ln 0,1 ≈ 2,303 (phạt nặng). Train = làm tổng phạt giảm.
- **Epoch** — ví dụ: tập train detection VNLP gốc có 29.784 ảnh (CLAUDE.md §4); 1 epoch = model đi qua 29.784 ảnh đúng một lần; "epoch 12" = đã đọc hết sách 12 lượt.
- **Checkpoint** — như điểm lưu trong game: `best.pt` (điểm lưu tốt nhất), `last.pt` (lưu cuối), `resume-last.pt` (để chơi tiếp khi Colab ngắt). SHA-256 như số seri chống đổi file nhầm.
- **Train/val/test** — ví dụ OCR archive8: train 5.211 ảnh thật + 4.252 ảnh sinh; **validation 646**; **test 654 (khóa)** (CLAUDE.md §4). Tương tự: bài tập về nhà / đề thi thử / đề thi thật.
- **Vì sao test phải khóa** — số thật: OCR mô hình F đúng cả biển **523/646 = 80,96% (validation)** nhưng **509/654 = 77,83% (test)**, giảm ~3,1 điểm; cả bốn mô hình OCR giảm 3,1–4,1 điểm (chuong-1 §1.7.4). Mô hình đã được chọn theo validation nên validation "lạc quan". Nếu dùng test để chọn thì test cũng thành lạc quan và không còn thước đo trung thực.
- **Overfit + early stopping** — số thật: D1 (validation) mAP50–95 tốt nhất ở epoch 12, train dừng ở epoch 27; train loss vẫn giảm nhưng box loss validation tăng nhẹ (chuong-1 §1.7.4). Như học sinh học thuộc đề cũ, điểm bài tập tăng, điểm đề mới không tăng. Lấy trọng số epoch 12.
- **Độ chính xác cả biển vs CER** — ví dụ tay (minh hoạ): thật `31F5724`, đọc `31F5Z24` → sai 1 ký tự trên 7: cả biển = sai; CER = 1/7 ≈ 14,3%. Số thật: OCR test, F: 509/654 biển đúng (77,83%), CER 7,49% trên 5.317 ký tự (CLAUDE.md §5; nguồn gốc `artifacts/test-holdout-results/`). Học kỹ ở Bài 5.
- **Colab vs local** — Colab = xưởng có máy ép mạnh (A100/L4/T4) để train; local = bàn làm việc, GPU AMD không CUDA, chỉ suy luận bằng CPU. Số thật (CLAUDE.md §5, 162 ảnh đường phố, nhãn đa số chưa kiểm thủ công): app CPU ở profile 1280 mất ~251 ms/ảnh cho phần detection; ở 640 là 79 ms nhưng P/R thấp hơn nhiều.

## 4. Bản đồ thư mục
| Nơi | Để làm gì |
|---|---|
| `CLAUDE.md` / `AGENTS.md` | luật + tóm tắt dự án |
| `docs/` | báo cáo kết quả, bàn giao; `nhat-ky-thuc-nghiem-colab.md` = nhật ký mọi lượt chạy |
| `docs/tieu-luan/` | báo cáo: `noi-dung/chuong-N.md`, quy tắc, hình |
| `scripts/` | script xử lý dữ liệu, đánh giá, dựng báo cáo |
| `notebooks/` | notebook Colab + runtime để train |
| `tests/` | pytest |
| `data/` | dữ liệu thô, chỉ đọc |
| `artifacts/` | đầu ra từng lượt chạy; `test-holdout-results/` = số test đã khóa |
| `D:\app` (ngoài dự án) | app demo Streamlit, không sửa/không tự mở |
| `D:\TLCN` (ngoài dự án) | VNLP gốc, công cụ Colab, hàng đợi duyệt ảnh |

Ví dụ "câu hỏi → nơi tìm": "lượt train D6 ra sao?" → `docs/nhat-ky-thuc-nghiem-colab.md`; "số test đã khóa?" → `artifacts/test-holdout-results/`; "chương 3 viết gì?" → `docs/tieu-luan/noi-dung/chuong-3.md`.

## 5. Thuật ngữ & tên mô hình dễ nhầm
- Detector: **D1** YOLO11s baseline → **D2–D6** YOLO11n. **D5** = tinh chỉnh với ảnh nền BDD100K (nhật ký gọi "M0" ở mục test). **D6** = D5 + ảnh đường phố (nhật ký gọi "M1").
- OCR: **M0** baseline PARSeq-Ti → **M2** (CC-DBSCAN repack) → **F** (focused) → **T1/T4** (tinh chỉnh từ F; T4 ở app).
- Ví dụ số cho D5: trên 109 ảnh nền holdout BDD100K (nhãn đề xuất, chưa kiểm thủ công), khung nhận nhầm giảm 78 → 3 (chuong-1 §1.7.5). Nghĩa: dạy thêm "ảnh nền không có biển" giúp model bớt khoanh bậy.
- **M0/M1 của detector ≠ M0/M2/F của OCR.** App chạy **D6 + OCR T4** (xác nhận 19/11/2026, chưa đánh giá lại trong app); Ch4/tài liệu cũ còn ghi F.

## 6. Lộ trình 7 bài
1 Tổng quan · 2 Dữ liệu · 3 Detector · 4 OCR · 5 Đánh giá & thống kê · 6 Code/hệ thống/app · 7 Báo cáo & bảo vệ.

## 7. Chỗ hay hiểu nhầm
1. Test cao ≠ tốt; không dùng test để chọn. 2. mAP50 99,50% của D1 (validation) không có nghĩa chạy tốt ở ảnh đường phố (lệch miền). 3. Không nhân hai độ chính xác. 4. M0 detector ≠ M0 OCR. 5. Nhãn AI đề xuất ≠ ground truth. 6. Đ ≠ D. 7. App chạy T4, không phải F.

## 8. Câu hỏi kiểm tra (đáp án thêm sau khi sinh viên làm xong)
1. Kể đúng thứ tự 4 bước pipeline và vai trò mỗi bước; đi một biển `59C149684` qua các bước.
2. Biển 1 hàng và 2 hàng khác nhau thế nào? Vì sao 2 hàng khó hơn cho OCR?
3. Vì sao Đ phải là ký tự riêng khác D?
4. Train/val/test dùng để làm gì? Vì sao test phải khóa?
5. Số nào của dự án cho thấy test thấp hơn validation? Nêu số và tập.
6. Overfit là gì, nhìn vào đâu? Lấy ví dụ D1.
7. Loss, epoch, checkpoint khác nhau thế nào? Tính loss −ln p khi p = 0,5 (≈ 0,693).
8. Vì sao train ở Colab còn local chỉ suy luận?
9. D5, D6, M0 (OCR), F, T4 là gì? App chạy gì?
10. Vì sao không được nhân độ chính xác detector với OCR?
