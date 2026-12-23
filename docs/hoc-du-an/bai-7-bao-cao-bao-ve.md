# Bài 7 — Báo cáo & luyện bảo vệ (tóm tắt bài giảng + bộ câu hỏi phản biện)

> Tài liệu học, **không phải nội dung báo cáo**. Soạn 22/11/2026 từ: `docs/tieu-luan/khung-bao-cao.md`, `quy-tac-viet-bao-cao.md`, `nhat-ky-viet-bao-cao.md` (đến mục 21/11), `noi-dung/chuong-4.md` (bản dựng `chuong-4-v7`), `noi-dung/mo-dau.md`, `ket-luan.md`, mục lục Ch1–Ch3.
> Mọi số liệu dưới đây lấy từ `noi-dung/chuong-4.md` (nguồn gốc nằm trong các khối `NGUON 4.x` của file đó, đã có `artifacts/` và `docs/nhat-ky-thuc-nghiem-colab.md`). Số **validation** và **test** luôn ghi rõ. Không chạy lại gì để viết bài này.
> Ba loại thông tin: **[ĐO]** đo được, có nguồn · **[ĐX]** đề xuất, chưa chạy · **[CHƯA XM]** chưa xác minh.

---

## 1. Cấu trúc báo cáo và liên hệ với bài 1–6

Quy mô: TLCN, nội dung chính ~60–70 trang (Mẫu 5 cho phép 50–100). Viết theo **việc đã làm thực tế**, không theo kế hoạch 13 tuần tháng 9.

| Phần | Nói gì (một câu) | Bài học tương ứng |
|---|---|---|
| Mở đầu | Vì sao cần; mục tiêu; phạm vi; công trình liên quan; **3 đóng góp**; bố cục | Bài 1 |
| Ch1 Cơ sở lý thuyết (9 mục: bài toán 2 giai đoạn, CNN/Transformer, YOLO11, PARSeq, xử lý ảnh/CC, DBSCAN vs K-Means, huấn luyện, chất lượng dữ liệu & đánh giá) | Mỗi khái niệm có dòng "dùng ở đâu" (bảng 1.9 ánh xạ khái niệm → mục) | Bài 1, 3, 4, 5 |
| Ch2 Dữ liệu — **đóng góp 1** | VNLP/archive8/archive9; kiểm trùng bằng hash; chia theo nhóm; khóa test; duyệt nhãn; ảnh khó/nền/đường phố; bảng phiên bản dữ liệu 2.5 | Bài 2 |
| Ch3 Phương pháp & thiết kế hệ thống | Pipeline; chọn YOLO11n; **CC-DBSCAN repack** + fallback; cấu hình train; môi trường Colab; UML app (use case, kiến trúc, tuần tự, hoạt động, giao diện) | Bài 3, 4, 6 |
| Ch4 Thực nghiệm — **đóng góp 2 và 3** | 4.1 thiết lập · 4.2 D1→D6 · 4.3 OCR M0→T4 · 4.4 kiểm chứng app, 162 ảnh đường phố, thời gian, kiểm thử · 4.5 thảo luận + 10 hạn chế | Bài 3, 4, 5 |
| Kết luận, TLTK, Phụ lục A–C | Tóm 3 đóng góp; hạn chế; hướng phát triển; bảng tra nguồn; cấu hình; hướng dẫn cài app | Bài 5, 6 |

Cách đọc nhanh khi bảo vệ: **Ch2 = "dữ liệu của tôi sạch vì sao"**, **Ch4.2 = "detector tốt lên bằng gì"**, **Ch4.3 = "OCR hai hàng tốt lên bao nhiêu và bao nhiêu là chưa chắc"**, **Ch4.5 = "tôi biết giới hạn của mình"**. Hội đồng kỹ tính thường đi thẳng vào 4.5.

## 2. Ba đóng góp — mỗi đóng góp nói trong 1 phút

Công thức 1 phút: **vấn đề (10 s) → việc tôi làm (20 s) → một con số (15 s) → giới hạn thật (15 s)**.

**ĐG1 — Quy trình dữ liệu có kiểm chứng (Ch2).**
"Dữ liệu biển số công khai có ảnh trùng và gần trùng, nên số đo dễ bị thổi phồng. Tôi kiểm định dạng, nhãn hỏng, trùng bằng SHA-256 và pHash, chia tập theo nhóm, khóa tập test (3.722 ảnh detector, 654 crop OCR) cho đến khi chốt mô hình, và tách nhãn đã kiểm khỏi nhãn đề xuất chưa kiểm thủ công. Mỗi con số trong báo cáo truy được về file nguồn và mã băm. Giới hạn: kiểm trùng test chỉ bắt được ảnh trùng y hệt, chưa kiểm gần trùng; phần lớn nhãn nội dung vẫn chưa kiểm."

**ĐG2 — Chuỗi detector D1→D6 (mục 4.2).**
"Trên validation VNLP mAP50 đã ~99,5% nên không phân biệt được mô hình; vấn đề thật là khoanh nhầm ngoài ảnh đăng kiểm. Tôi tinh chỉnh D5 (+208 ảnh khó, +435 ảnh nền BDD100K): khung nhận nhầm trên 109 ảnh nền holdout giảm 78 → 3 ở ngưỡng 0,25. Rồi D6 (+ảnh đường phố): trên 162 ảnh đường phố ở 1280, nhận nhầm 381 → 111, Recall 0,717 → 0,709. Giới hạn: 78→3 là tác động gộp của ảnh khó và ảnh nền; 162 ảnh là tập phát triển (đã dùng để chọn D6), 110/162 ảnh nhãn chưa kiểm thủ công."

**ĐG3 — OCR biển hai hàng bằng CC-DBSCAN repack (mục 4.3).**
"Biển hai hàng dạng vuông làm PARSeq sót ký tự. Tôi tách thành phần liên thông, gom hàng bằng DBSCAN, ghép hai hàng thành một dòng; không tách được thì fallback giữ ảnh gốc. Trên validation 646 biển, M0 đúng 514 → M2 đúng 526 (McNemar p = 0,029), chi phí ~2,5 ms/ảnh. Giới hạn: CER gần như không đổi (6,53% → 6,57%); 6/12 biển tăng nằm ở nhóm không repack; chưa có đối chứng 'M0 + JPEG 95 không repack'; trên test (một lần) F hơn M0 509 so với 494 nhưng Holm p = 0,126."

## 3. Hạn chế phải nêu thẳng (Ch4.5 liệt kê 10; Kết luận tóm tắt)

1. Test mở **đúng một lần** (detector 09/11, OCR 10/11/2026); phần lớn cấu hình **một seed** (chỉ T1, T4 chạy ba seed trên validation).
2. **Lệch miền**: VNLP/archive8 chủ yếu ảnh đăng kiểm; test cùng miền với validation → test không chứng minh khái quát hóa ra đường phố.
3. **Chưa đánh giá toàn quy trình** trên ảnh toàn cảnh có nhãn chuỗi; **không** nhân độ chính xác hai mô hình; chưa đo thời gian D6 + T4.
4. **Nhãn chưa kiểm thủ công**: 109 ảnh nền (nhãn rỗng đề xuất), 110/162 ảnh đường phố, nhãn test (nhãn nguồn), 913/939 ảnh bổ sung của T4.
5. **Chưa tách riêng tác động repack** (thiếu đối chứng M0 + JPEG 95).
6. Không có **nhãn bố cục một/hai hàng** cho validation/test.
7. **T4**: chọn sau khi mở test, trên chính validation (kèm validation biến dạng phối cảnh) → thiên lệch chọn; p = 0,210 vs F; không có số test; chưa đánh giá lại trong app; ảnh <30 px gần như không cải thiện (33/91 vs 32/91).
8. 3 nhãn validation OCR đáng ngờ (`72070KB`, `34267KF`, `72105H3`) chưa sửa (để bảo toàn dữ liệu gốc).
9. Chưa đánh giá chéo bộ dữ liệu; giấy phép Kaggle/ảnh đường phố chưa xác minh đầy đủ.
10. Ảnh nền BDD100K là cảnh nước ngoài, chọn theo lỗi của D3 nên chưa đại diện giao thông Việt Nam.

## 3A. Ví dụ cụ thể cho từng đóng góp và từng hạn chế (số thật, nguồn `chuong-4.md` / `chuong-2.md`)

**Ba đóng góp — mỗi cái một ví dụ**

| Đóng góp | Ví dụ cụ thể | Tập / nguồn |
|---|---|---|
| ĐG1 Quy trình dữ liệu | Khi gộp archive9 (158 ảnh) vào VNLP, có **1 ảnh trùng byte** bị loại trước huấn luyện; test VNLP 3.722 ảnh khớp mã băm, 0 trùng ID/SHA-256 với train. Nghĩa là: nếu không kiểm, ảnh y hệt nằm ở cả train lẫn test sẽ làm số test đẹp giả. | Ch4 4.2.4; Ch2 2.3.2 |
| ĐG2 Chuỗi detector | Trên 109 ảnh nền (không có biển), D3 khoanh nhầm 78 khung ở conf 0,25 (61 ảnh có nhầm); D5 còn 3 khung (2 ảnh). Ở conf 0,50: 40 → 2. Ví dụ đời thường: chữ "LUXURY" trên nóc xe khách bị khoanh thành biển. | validation/holdout nền, Bảng 4.4, 23/10/2026 |
| ĐG3 OCR hai hàng | Trong 646 biển validation, 235 ảnh được repack nhận là hai hàng và ghép thành một dòng: M0 đúng 213, M2 đúng 219 (+6). Chi phí repack ~2,55 ms/ảnh so với ~110 ms/ảnh của PARSeq-Ti. | validation, Bảng 4.7, 4.13 |

**Mười hạn chế — mỗi cái một ví dụ**

| # | Hạn chế | Ví dụ cụ thể bằng số | Tập / nguồn |
|---|---|---|---|
| 1 | Test mở một lần, một seed | OCR F: validation 523/646 = 80,96%; test 509/654 = 77,83%, KTC 95% 74,62–80,89 (rộng ±3 điểm). Chỉ có **một** lần đo test cho mỗi mô hình, nên không biết dao động giữa các seed. | val + test, Bảng 4.6, 4.9 |
| 2 | Lệch miền | D6 mAP50 validation VNLP 99,45%, nhưng trên 162 ảnh đường phố ở 1280 chỉ P 0,698 / R 0,709; D6 mất biển < 20 px (R 0,530 so với D5 0,627). | val VNLP; tập phát triển đường phố, Bảng 4.3, 4.11 |
| 3 | Chưa đánh giá toàn quy trình | D6 ở 1280 bỏ sót 105/361 biển (FN) và sinh 111 FP trước khi OCR thấy gì; còn 77,83% của OCR đo trên crop sạch của archive8. Hai số khác tập, **không nhân** được. | street dev + test OCR |
| 4 | Nhãn chưa kiểm thủ công | P của D6 là 0,624 trên 52 ảnh đã kiểm nhưng 0,739 trên 110 ảnh nhãn đề xuất: nhãn chưa kiểm làm số trông tốt hơn. | street dev, mục 4.4.2 |
| 5 | Chưa tách tác động repack | Test: F hơn M0 15 biển (509 so với 494), nhưng chỉ +4 ở 196 biển ghép hai hàng; +11 ở 458 biển fallback (không repack). | test OCR, mục 4.3.4 |
| 6 | Không có nhãn bố cục một/hai hàng | Bảng 4.7 buộc phải chia nhóm theo **bước repack tự phân loại** (235 ghép hai hàng, 211 nhận là một hàng, 152 quá ít thành phần, 48 lý do khác), không phải nhãn thật của biển. | validation, Bảng 4.7 |
| 7 | T4 chưa chắc hơn F | T4 530/646 so với F 523; sửa 15, làm sai 8; McNemar p = 0,210. Ảnh rộng < 30 px: 33/91 so với 32/91. Không có số test. | validation, mục 4.3.3 |
| 8 | Nhãn validation OCR đáng ngờ | 3 nhãn lạ (`72070KB`, `34267KF`, `72105H3`) chưa sửa; ảnh hưởng tối đa 3/646 = 0,46 điểm %. | validation, mục 4.5 |
| 9 | Chưa đánh giá chéo bộ dữ liệu; giấy phép | Mọi số của Ch4 đến từ VNLP, archive8, BDD100K, ảnh YouTube; chưa số nào từ bộ công khai độc lập. 88 ảnh thu thập riêng mang nhiều loại giấy phép, có CC BY-SA. | Ch4 4.5, Ch2 2.7 |
| 10 | Ảnh nền là cảnh nước ngoài | 109 ảnh holdout BDD100K chọn theo lỗi D3 nên mức giảm 78 → 3 chưa đại diện đường Việt Nam; D6 chưa đo trên tập này. | holdout nền, mục 4.2.3 |

## 3B. Câu trả lời yếu và câu trả lời tốt (4 câu khó)

**Câu 5 — "Nhãn 646 ảnh validation OCR em đã kiểm từng ảnh chưa?"**
- *Yếu (điểm 0):* "Dạ rồi ạ, em kiểm hết toàn bộ 646 ảnh." → Hồ sơ không chứng minh; Ch3/Ch4 viết khác Ch2. Hội đồng chỉ cần mở Ch4 là bắt được.
- *Tốt (điểm 2):* "Em xác nhận giữ nguyên nhãn nguồn của 646 ảnh, nhưng bảng kê không lưu quyết định từng ảnh nên em không nói là kiểm từng crop. Em còn 3 nhãn đáng ngờ (`72070KB`, `34267KF`, `72105H3`) chưa sửa để bảo toàn dữ liệu gốc, ảnh hưởng tối đa 0,46 điểm %." → nêu việc đã làm, ranh giới, con số, và không phô trương.

**Câu 14 — "78 xuống 3 là nhờ ảnh nền đúng không?"**
- *Yếu (điểm 0–1):* "Đúng ạ, thêm ảnh nền nên giảm 96%." → Nhận công cho một yếu tố khi có hai.
- *Tốt (điểm 2):* "D5 thêm cùng lúc 208 ảnh khó và 435 ảnh nền, nên 78 → 3 (conf 0,25; ảnh có nhầm 61 → 2) là tác động gộp, em không tách riêng được. Tập 109 ảnh là BDD100K nước ngoài, nhãn rỗng đề xuất, nên em chỉ dùng nó để chọn D5, rồi kiểm lại trên 162 ảnh đường phố Việt Nam."

**Câu 16 — "Repack có thật sự giúp không?"**
- *Yếu (điểm 1):* "Có ạ, từ 514 lên 526 biển đúng, p = 0,029." → Số đúng nhưng bỏ qua nhóm không repack cũng tăng +6 và CER không giảm.
- *Tốt (điểm 2):* "Trên validation M2 sửa 19, làm sai 7 (p = 0,029), nhưng nhóm 'nhận là một hàng', vốn không đổi ảnh, cũng tăng 6; CER 6,53% → 6,57%. Trên test, 11/15 biển F hơn M0 thuộc nhóm fallback. Em chưa có đối chứng 'M0 + JPEG 95, không repack', nên chỉ kết luận được chi phí ~2,5 ms và xu hướng, chưa quy hết cho repack."

**Câu 18 — "T4 tốt nhất, sao không báo là mô hình chính?"**
- *Yếu (điểm 0):* "Vì T4 cao nhất, 530 biển, và em đã chạy thử trên test rồi." → Sai nặng: vi phạm khóa test; nói 530 là validation.
- *Tốt (điểm 2):* "T4 là số validation, chọn sau khi test đã mở, qua 5 nhánh T0–T4 và tổ hợp 6 mô hình trên cùng validation, nên có thiên lệch chọn. So với F: sửa 15, sai 8, p = 0,210, chưa có ý nghĩa. Không có số test và test không chạy lại. App dùng T4 vì CER ổn định qua ba seed (310–311 lỗi), đó là lựa chọn kỹ thuật chứ chưa phải kết luận."

Mẹo chung: câu tốt luôn có **việc đã làm → số kèm tập (val/test) → giới hạn → điều chưa làm**. Câu yếu thường thiếu một trong bốn.

## 4. Trạng thái hiện tại và việc còn mở (kiểm lại nguồn 22/11/2026)

**Lưu ý — `CLAUDE.md` đã cũ ở một số điểm; nguồn đã kiểm:**
- `noi-dung/chuong-4.md` **không còn** ô `[CHƯA CHẠY]` (đếm = 0); đã có D6, bảng test (Bảng 4.5, 4.9), 162 ảnh đường phố (Bảng 4.11–4.12), thời gian (4.13). Bản dựng mới nhất: `chuong-4-v7` (20 trang, 20/11/2026), đã qua Swarm kiểm kỹ 21/11 (nhật ký ghi 4,67/5,00; **0** lỗi nghiêm trọng/trung bình).
- Bản dựng hiện có: Ch1 `v7` (18/11), Ch2 `v7` (.docx 20/11, **chưa xuất PDF**), Ch3 `v6` (22 trang, 21/11), Ch4 `v7`.

**Còn mở — [ĐO từ nguồn]:**
- **Mở đầu và Kết luận mới là khung** (`mo-dau.md`, `ket-luan.md`): ghi "D1→D5", "kết quả tái lập 523/646", "chưa chạy tập test" — đều **lỗi thời** (đã có D6, T4, test đã chạy). `quy-tac-viet-bao-cao.md` mục 4 cũng còn ghi D1→D5.
- **C-05 chưa đóng**: Ch2 (hàng "OCR validation… Đã kiểm toàn bộ", mục 2.7) vẫn nói 646 crop validation "được kiểm toàn bộ từng ảnh", trong khi Ch3/Ch4 đã viết "xác nhận giữ nguyên nhãn; bảng kê nguồn không lưu quyết định duyệt từng ảnh". Hai chương **mâu thuẫn** → đây là câu hỏi bẫy khi bảo vệ.
- Ch4: CH4-D1 (giữ `smith2018` bản arXiv hay SPIE 2019), CH4-D2, CH4-D3 chờ quyết định; kiểm thử phần mềm chưa chạy lại sau khi nạp T4 (18/11).
- Ch3 CH3-04 (đồng bộ tài liệu tham khảo) hoãn sang bước đồng bộ toàn cuốn.
- Chưa ghép cuốn: bìa, nhận xét, đề cương Mẫu 4, mục lục, tóm tắt, phụ lục A–C — **[CHƯA XM]** việc đã làm chưa (không thấy trong nhật ký).
- Đề xuất (chưa chạy): detector 6 lớp; đối chứng không-repack; đánh giá toàn quy trình trên ảnh toàn cảnh có nhãn người.

## 5. Quy tắc viết báo cáo (tóm từ `quy-tac-viet-bao-cao.md`)

- **Không nhắc AI** trong nội dung báo cáo (không "AI hỗ trợ/duyệt", không tên công cụ). Nhãn chưa kiểm viết: **"nhãn đề xuất, chưa kiểm thủ công"**. Không dùng "người dùng/chủ dữ liệu/xác nhận trong chat". *(Chỉ áp dụng cho văn bản báo cáo; nhật ký nội bộ vẫn ghi đúng.)*
- Ngôi xưng **"tôi"** hoặc bỏ chủ ngữ; "đề tài" cho mô tả công việc; "tác giả" chỉ cho tác giả bộ dữ liệu/bài báo.
- Trích dẫn `[@khóa]` → `[n]`, danh mục xếp ABC, chỉ chứa tài liệu **đã kiểm có thật**; không bịa.
- Mỗi số truy được về nguồn (`<!-- NGUON -->`); ghi rõ **validation hay test**; không làm tròn khác nguồn; không suy độ chính xác toàn quy trình bằng phép nhân; không đưa kích thước biển số theo quy định (chưa kiểm nguồn pháp lý).
- Một chat = một chương; viết → Word → PDF → xem từng trang → mới gửi. Hình có ảnh biển thật chỉ lấy từ **validation**.
- Word: A4, lề 2/2/2 cm và trái 3 cm, Times New Roman 13, giãn 1,5, thụt đầu dòng 1 cm; bảng thường **không tô màu**, tên bảng trên, tên hình dưới; công thức OMML thật.

---

## 6. LUYỆN BẢO VỆ — 25 câu hỏi phản biện + đáp án mẫu

Thang chấm mỗi câu (0–2): **2** = đúng ý chính, có số + tập (val/test) + nêu giới hạn · **1** = đúng hướng nhưng thiếu số/thiếu giới hạn/lẫn val–test · **0** = sai hoặc khẳng định quá mức. Đạt khi ≥ 70% câu (≥ 35/50) và không dính câu "bẫy" (🪤).

### Nhóm A — Lý thuyết & chỉ số (Ch1)

**Câu 1.** mAP50 của em là 99,5% trên validation, vậy detector đã "xong" rồi chứ?
*Đáp án mẫu:* Không. mAP50 bão hòa (99,45–99,50% ở D1–D6, P/R > 99,7%) vì ảnh VNLP chụp gần, rõ, một xe; nên không phân biệt được mô hình. Chỉ số phân biệt hơn là mAP50–95 (D3 85,40%, D6 85,04% [val]) và đặc biệt là hành vi ngoài miền: D3 khoanh nhầm biển hiệu/chữ trên xe; trên 109 ảnh nền D3 78 khung nhầm → D5 còn 3 (conf 0,25); trên 162 ảnh đường phố 1280, D5 381 FP → D6 111 FP. [ĐO]

**Câu 2.** Vì sao em dùng McNemar mà không so thẳng 523 với 530?
*Đáp án mẫu:* Hai mô hình chấm trên **cùng 646 biển**, nên cần xét cặp: chỉ những biển hai mô hình **bất đồng** mới mang thông tin (T4 vs F: sửa 15 / làm sai 8, p = 0,210 → chưa có ý nghĩa thống kê [val]). Chênh 7 biển trông lớn nhưng có thể chỉ là dao động mẫu. Với test còn phải hiệu chỉnh đa kiểm định: F vs M0 p = 0,032 chưa hiệu chỉnh, Holm 4 cặp = 0,126. [ĐO]

**Câu 3.** Vì sao M2 đúng thêm 12 biển mà CER lại tăng nhẹ?
*Đáp án mẫu:* Hai chỉ số khác bản chất: độ chính xác cả biển (đúng/sai nguyên chuỗi) và CER (tổng khoảng cách Levenshtein / số ký tự, 5.254 ký tự validation). M2 sửa 19 biển, làm sai 7; nhưng tổng lỗi ký tự 343 → 345 (6,53% → 6,57%), tức các biển sai còn lại sai nặng hơn. Do đó em không tuyên bố "repack giảm CER". [ĐO val]

### Nhóm B — Dữ liệu (Ch2) — đóng góp 1

**Câu 4.** Em nói test "sạch". Làm sao biết không có ảnh trùng với train?
*Đáp án mẫu:* Em kiểm SHA-256 và ID: test VNLP 3.722 ảnh, 0 trùng ID/SHA-256 với train; test OCR 0 trùng SHA-256/nhóm/chuỗi. **Giới hạn thẳng:** SHA-256 chỉ bắt ảnh trùng **y hệt**; chưa kiểm ảnh gần trùng (cùng xe, khung hình liền kề) trên test detector. Chia tập theo nhóm giảm rủi ro nhưng không chứng minh mọi cảnh độc lập. [ĐO + hạn chế]

**Câu 5. 🪤** Nhãn 646 ảnh validation OCR có phải em đã kiểm từng ảnh không?
*Đáp án mẫu:* **Không được khẳng định "kiểm từng ảnh".** Hiện hai chương lệch nhau: Ch3/Ch4 viết "xác nhận giữ nguyên nhãn; bảng kê nguồn không lưu quyết định duyệt từng ảnh", còn Ch2 (mục 2.7, bảng 2.4) vẫn còn câu "kiểm toàn bộ" — mâu thuẫn C-05 **chưa đóng**. Câu trả lời trung thực: nhãn validation là nhãn nguồn đã được tôi xác nhận giữ nguyên, kèm 3 nhãn đáng ngờ chưa sửa; hồ sơ không chứng minh duyệt từng crop. Nên sửa Ch2 trước khi bảo vệ. [ĐO từ nguồn]

**Câu 6.** Nhãn "không có biển" của 109 ảnh nền và 110/162 ảnh đường phố do đâu? Có tin được không?
*Đáp án mẫu:* Đó là **nhãn đề xuất, chưa kiểm thủ công** (nội bộ ghi `AI_visual_review`, `human_confirmed=false`; trong báo cáo không nhắc công cụ). Chỉ 52/162 ảnh (113 biển) đã kiểm; trên phần đã kiểm P của D6 là 0,624, thấp hơn 0,739 trên phần nhãn đề xuất → số trên toàn bộ 162 ảnh có thể lạc quan. Vì vậy các số này chỉ dùng để chọn và minh họa, không phải kết luận cuối. [ĐO]

**Câu 7.** Dữ liệu em lấy từ Kaggle/YouTube — giấy phép thế nào?
*Đáp án mẫu:* **Chưa xác minh đầy đủ** giấy phép/tác giả của hai bộ Kaggle và ảnh đường phố; 88 ảnh thu thập riêng mang nhiều loại giấy phép (có CC BY-SA). Báo cáo ghi thẳng là hạn chế; chưa dùng làm kết quả cho phần `extra-train-20261115`. [CHƯA XM]

**Câu 8.** Dữ liệu VNLP chụp ở trung tâm đăng kiểm — mô hình có dùng được ngoài đường không?
*Đáp án mẫu:* Chính vì lệch miền nên em bổ sung ảnh khó, ảnh nền BDD100K, ảnh đường phố (167 ảnh train → 1.453 ô; 162 ảnh đánh giá từ 18 video). Nhưng 162 ảnh là **tập phát triển** (dùng chọn D6 và mức 1280) nên chưa phải bằng chứng độc lập; D6 còn mất biển < 20 px (Recall 0,530 vs D5 0,627 ở 1280) và ban đêm kém ban ngày (P 0,596 vs 0,773). Cần tập đường phố độc lập — [ĐX]. 

### Nhóm C — Phương pháp (Ch3)

**Câu 9.** Sao không nói "độ chính xác toàn hệ thống = 99% × 78%"?
*Đáp án mẫu:* Vì hai lỗi không độc lập, hai tập đo khác nhau (detector trên VNLP, OCR trên crop archive8), và detector còn có FP làm sinh chuỗi vô nghĩa. Chưa có tập ảnh toàn cảnh có nhãn chuỗi nên **chưa có số toàn quy trình** — nói thẳng là hạn chế. [CHƯA XM]

**Câu 10.** Vì sao DBSCAN mà không K-Means để tách hàng? Fallback là gì?
*Đáp án mẫu:* K-Means cần biết trước số cụm (biển có 1 hay 2 hàng — chưa biết) và nhạy ngoại lai; DBSCAN không cần k và loại nhiễu. Lưu ý: **chưa so K-Means trên dữ liệu thật** (so sánh ở mức lý thuyết, Ch1.6). Fallback: khi không đủ thành phần/không tách rõ hai hàng thì giữ ảnh gốc; trên validation 152 ảnh "quá ít thành phần" + 48 lý do khác, điểm nghẽn chính (72/120 biển sai của M2, crop trung vị ~24×19 px). [ĐO val]

**Câu 11.** Sao phải ghi ảnh ra JPEG 95 rồi đọc lại — nghe vô lý?
*Đáp án mẫu:* Vì mô hình được huấn luyện trên ảnh đã qua bước đó; suy luận phải **khớp tiền xử lý**. Đo thật: bỏ bước JPEG 95 làm M2 tụt 526 → 518 biển đúng; thêm lại thì app khớp Colab (526/345). [ĐO val]

**Câu 12.** Sao đổi YOLO11s sang YOLO11n? So D1 và D2 được không?
*Đáp án mẫu:* Để chạy CPU trong app. **Không so trực tiếp D1 với D2** vì đổi cùng lúc kiến trúc (s→n), dữ liệu (+158 ảnh archive9) và bộ tối ưu (AdamW→SGD); chỉ kết luận YOLO11n đạt mức tương đương (mAP50–95 val 84,83% vs 84,74%) với ít tham số hơn. D3 hơn D2 0,57 điểm trên cùng kiến trúc/dữ liệu/bộ tối ưu nhưng chỉ một seed. [ĐO val]

**Câu 13.** Kế hoạch tháng 9 là PaddleOCR + K-Means + demo Vào/Ra. Sao khác?
*Đáp án mẫu:* Đề tài viết theo việc đã làm thực tế: PARSeq-Ti cho phép huấn luyện/tinh chỉnh với bộ ký tự 34 ký tự (Đ khác D); DBSCAN thay K-Means vì không biết trước số hàng; demo Vào/Ra không bắt buộc. Cần nói được *vì sao* chứ không chỉ "đã đổi". Phần K-Means chưa thử trên dữ liệu thật. [ĐX/hạn chế]

### Nhóm D — Thực nghiệm (Ch4)

**Câu 14.** "78 → 3" là do ảnh nền đúng không?
*Đáp án mẫu:* Không tách riêng được. D5 chứa **đồng thời** 208 ảnh khó (từ D4) và 435 ảnh nền (≈1,42% tập train), nên 78 → 3 (giảm 96,15%; ảnh có nhầm 61 → 2; conf 0,25) là **tác động gộp**. Thêm: 109 ảnh holdout là BDD100K nước ngoài, chọn theo lỗi của D3, nhãn rỗng đề xuất; D6 chưa đo trên tập này. [ĐO]

**Câu 15.** Test VNLP: D6 mAP50–95 83,96% thấp hơn D5 84,14%, vì sao chọn D6?
*Đáp án mẫu:* Chênh −0,18 điểm, Recall cùng 99,89%, một seed, không KTC → không khác biệt rõ **trên miền VNLP**. Lý do chọn D6 là ngoài miền: trên 162 ảnh đường phố ở 1280 nhận nhầm 381 → 111 (−70,87%; bootstrap theo cụm 18 video: FP/ảnh −1,67 [−2,358; −0,947], 16/18 video giảm). Chọn D6 **trước khi** mở test; test không dùng để chọn. [ĐO val/street + test]

**Câu 16.** Repack có thực sự là đóng góp, hay chỉ là huấn luyện lại?
*Đáp án mẫu:* Chưa chứng minh được riêng repack. Validation: nhóm ghép hai hàng 213 → 219 đúng (+6) nhưng nhóm "nhận là một hàng" (không đổi ảnh) cũng +6; test: trong 15 biển F hơn M0, 11 thuộc nhóm fallback (không repack), chỉ +4 ở 196 biển ghép hai hàng. Thiếu lượt đối chứng "M0 + JPEG 95, huấn luyện lại, không repack" — [ĐX, chưa chạy]. Điều chắc chắn: repack chỉ tốn ~2,5 ms/ảnh. [ĐO]

**Câu 17.** F đạt 80,96% validation nhưng 77,83% test — mô hình overfit validation à?
*Đáp án mẫu:* Cả bốn mô hình giảm 3,13–4,05 điểm (F −3,13; M0 −4,03; M2 −4,05), CER tăng 1,08–1,60 điểm → giảm đồng đều, hợp với "test khó hơn/nhãn nguồn chưa duyệt" hơn là overfit riêng F; nhưng em không chứng minh được nguyên nhân (nhãn test chưa duyệt, một seed). KTC bootstrap F 74,62–80,89%, rộng ±3 điểm. [ĐO test]

**Câu 18.** T4 tốt nhất (530/646, CER 5,90%). Sao không báo cáo T4 là mô hình chính?
*Đáp án mẫu:* Vì T4 chọn **sau khi test đã mở**, qua 5 nhánh T0–T4 và tổ hợp 6 mô hình, bằng cổng trên chính validation (+ validation biến dạng phối cảnh) → thiên lệch chọn; p = 0,210 vs F; không số test; ảnh < 30 px gần như không cải thiện (33/91 vs 32/91); 913/939 ảnh bổ sung nhãn đề xuất; chưa đánh giá lại trong app. Dùng T4 trong app là lựa chọn kỹ thuật (CER ổn định qua ba seed: 310–311 lỗi), **không phải kết quả đã khẳng định**. Và test không được chạy lại. [ĐO val]

**Câu 19.** 🪤 Em chạy một seed — số liệu có đáng tin?
*Đáp án mẫu:* Với D1–D6, M0–F chỉ một seed nên không đo được dao động; vì vậy em tránh kết luận từ chênh nhỏ (≤ 1 điểm), dùng KTC bootstrap và McNemar ở chỗ có thể, và nói "xu hướng". Ngoại lệ: T1/T4 ba seed trên validation (T4 530/531/533). Hạn chế thật, không giấu. [ĐO + hạn chế]

**Câu 20.** App chạy bao lâu một ảnh? Có thời gian thực không?
*Đáp án mẫu:* Detector D6 qua app trên CPU, 162 ảnh đường phố: 640 → 79,3 ms; 960 → 134,8 ms; 1280 (mặc định) → 250,7 ms TB (p95 273,1). OCR F ~115,6 ms/crop (batch 16). Các số đo khác điều kiện nên **không cộng**; chưa đo toàn quy trình D6 + T4 và chưa đo riêng T4. Phạm vi đề tài là ảnh tĩnh, không video/real-time. [ĐO]

**Câu 21.** Em kiểm thử phần mềm thế nào? App đúng mô hình đã train?
*Đáp án mẫu:* App kiểm SHA-256 checkpoint (D6 `cdc80f9f…`, T4 `873e62db…`); đối chiếu local–Colab: M2 526/345 và F 523/333 khớp; 66/66 test tự động đạt (15/11, bỏ qua test giao diện do thiếu thư viện). **Sau khi nạp T4 (18/11) chưa chạy lại pytest và chưa đánh giá T4 trong app.** [ĐO + hạn chế]

**Câu 22.** Ngưỡng 0,25 và mức 1280: chọn kiểu gì? Có thiên lệch không?
*Đáp án mẫu:* Chọn trên chính 162 ảnh đường phố → thiên lệch chọn có thể lạc quan (đã ghi ở 4.1.1). Số bảng 4.12 (app) lệch nhẹ bảng 4.11 (Ultralytics) vì app dùng letterbox vuông riêng (P 0,671/R 0,701 vs 0,698/0,709 ở 1280). `tiled640` chưa đo với D6. [ĐO]

### Nhóm E — Tổng hợp, định hướng

**Câu 23.** Đề tài chỉ ghép YOLO có sẵn và PARSeq có sẵn — đóng góp mới ở đâu?
*Đáp án mẫu:* Không chủ trương phát minh kiến trúc. Đóng góp ở (1) **quy trình dữ liệu có kiểm chứng** (trùng, chia nhóm, khóa test, tách nhãn kiểm/đề xuất); (2) **chuỗi detector** có bằng chứng định lượng ngoài miền; (3) **xử lý biển hai hàng** bằng CC-DBSCAN repack, có chi phí và giới hạn đo được. Tiêu chí: số liệu truy được và khai báo trung thực. Nói *ba* đóng góp ngang hàng, không nâng quá mức. 

**Câu 24.** Có thêm 2 tháng, em làm gì trước?
*Đáp án mẫu [ĐX, chưa chạy]:* (1) tập ảnh toàn cảnh có **nhãn người** để đo toàn quy trình; (2) đối chứng "không repack" để tách tác động; (3) kiểm gần trùng trên test và nhãn bố cục một/hai hàng; (4) detector 6 lớp (plate, car, motorcycle, truck, bus, traffic_sign) giảm nhận nhầm; (5) cải thiện crop < 30 px (52% lỗi). Phải nói rõ đây là kế hoạch, chưa phải kết quả.

**Câu 25.** Hạn chế lớn nhất của đề tài theo em?
*Đáp án mẫu:* Thiếu đánh giá độc lập, đầu–cuối trên ảnh thực tế có nhãn người: mọi số mạnh nhất nằm ở miền đăng kiểm hoặc ở tập phát triển. Kèm hai điều tôi biết rõ: test chỉ một lần và T4/tập đường phố chịu thiên lệch chọn. Trả lời kiểu "đề tài không có hạn chế" bị 0 điểm.

---

## 7. Tự kiểm — những câu KHÔNG nên khẳng định

| Không nói | Vì sao | Nói thay bằng |
|---|---|---|
| "Hệ thống đạt X% toàn quy trình" (nhân 2 số, hoặc số bất kỳ) | Chưa đo đầu–cuối | "Chưa có đánh giá toàn quy trình; đo riêng từng khâu" |
| "Repack làm tăng độ chính xác" | Chưa tách khỏi huấn luyện lại/JPEG 95; 6/12 (val), 11/15 (test) biển tăng ở nhóm không repack | "Có xu hướng tăng; chưa tách riêng được tác động" |
| "F/T4 tốt hơn M0/F có ý nghĩa thống kê" | Test Holm p = 0,126; T4 vs F p = 0,210 | "Xu hướng tích cực, chưa có ý nghĩa" |
| "Nhãn 646 validation OCR đã kiểm từng ảnh" | C-05; hồ sơ không lưu quyết định từng ảnh | "Đã xác nhận giữ nguyên nhãn nguồn; 3 nhãn đáng ngờ chưa sửa" |
| "Nhận nhầm giảm 96% nhờ ảnh nền" | Tác động gộp 208 ảnh khó + 435 ảnh nền | "Giảm 78 → 3 là tác động gộp" |
| "D6 tổng quát hóa ra đường phố" | 162 ảnh là tập phát triển; 110 ảnh nhãn đề xuất; mất biển <20 px | "Giảm nhận nhầm trên tập phát triển; cần tập độc lập" |
| "Test chứng minh mô hình tốt ngoài thực tế" | Test cùng miền đăng kiểm; OCR nhãn test chưa duyệt | "Test xác nhận hiệu năng trong miền" |
| "T4 là mô hình tốt nhất đã kiểm chứng" | Không số test; chọn sau mở test; thiên lệch chọn | "T4 là lựa chọn kỹ thuật dựa trên validation" |
| "App chạy T4 đã kiểm thử đầy đủ" | pytest chưa chạy lại sau 18/11; T4 chưa đánh giá trong app | "Đã khớp SHA và số ở kịch bản độc lập" |
| "Em chạy lại test để kiểm tra" | Test chỉ mở một lần; không dùng để chọn | "Test đã khóa, không chạy lại" |
| Nhắc AI trong nội dung báo cáo; "kích thước biển theo quy định"; trích tài liệu chưa kiểm | Quy tắc báo cáo; chưa kiểm nguồn pháp lý/tài liệu | Theo mục 5 |
| "Dữ liệu sạch hoàn toàn / không trùng gần" | Chỉ bắt trùng y hệt trên test | "0 trùng SHA-256/ID; gần trùng chưa kiểm" |

---

## 8. Nhật ký luyện tập (cập nhật khi sinh viên trả lời)

| Câu | Điểm (0–2) | Chỗ yếu | Ghi chú |
|---|---|---|---|
| — | — | — | Chưa bắt đầu (soạn 22/11/2026) |

Tổng: — / 50. Kết luận phiên: chưa có.

## 9. Điều chưa kiểm khi soạn bài này

- Chưa mở lại từng khối `NGUON` về `artifacts/`/nhật ký thực nghiệm; số lấy từ `chuong-4.md` (đã qua kiểm 21/11 theo nhật ký). Trước khi trích vào báo cáo hay slide, mở nguồn đối chiếu.
- Chưa đọc toàn văn Ch1–Ch3 (chỉ mục lục, bảng 1.9, bảng 2.5, kết luận Ch2) và chưa đọc bài 3–6 (chưa có trong `docs/hoc-du-an/` lúc soạn; chỉ có bài 1 và 2).
- Chưa xem số trang PDF Ch1 v7 và Ch2 v7.
