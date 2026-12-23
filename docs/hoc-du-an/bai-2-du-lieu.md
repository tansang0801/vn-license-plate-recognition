# Bài 2 — Dữ liệu (tóm tắt buổi học)

> Tài liệu học, không phải nội dung báo cáo. Số liệu lấy từ `docs/tieu-luan/noi-dung/chuong-2.md` (đã đối chiếu nguồn ở đó), `CLAUDE.md`, `graphify-out/mau-thuan-nguon.md`, `char_yolo_to_text/README.md` và đọc code trong `scripts/`. Không chạy script nào, không chạm dữ liệu. Nhãn: **[đo được]** = có file nguồn; **[đề xuất]** = chưa chạy; **[chưa xác minh]**.

## 0. Ý chính một câu
Đề tài có **hai bài toán, hai bộ dữ liệu chính** (detection = VNLP; OCR = archive8), cộng các bộ bổ sung. Điều làm nên giá trị không phải số ảnh mà là **quy trình**: nguồn chỉ đọc → kiểm → gom nhóm chống rò rỉ → chia theo nhóm → khóa test → mở test đúng một lần.

## 1. Detection: VNLP + archive9
- VNLP: 37.297 ảnh JPG (19.086 `one_row`, 12.618 `two_rows`, 5.593 `two_rows_label_xe_may`; tên thư mục KHÔNG phải nhãn bố cục đã xác minh). Sau xử lý 37.229 ảnh xuất = 37.297 − 39 loại − 29 cách ly. Chia **29.784 train / 3.723 val / 3.722 test** [đo được].
- Bẫy đọc tài liệu: tài liệu VNLP ghi bbox là (x, y, w, h) nhưng kiểm bằng ảnh phủ khung → đúng là (x1, y1, x2, y2) cho 37.297/37.297 ảnh.
- archive9 (Kaggle): 5.076 ảnh, chỉ có khung, không có chuỗi. Gộp thận trọng chỉ thêm **158 ảnh** vào train (29.942) vì 3.808 ảnh bị giữ ngoài (nhóm nguồn có ảnh gần val/test VNLP). Chưa có bằng chứng 158 ảnh này giúp detector.
- **Lệch miền**: tiền tố 36 chiếm 74,24% chuỗi hợp lệ (dấu hiệu thiên về bối cảnh đăng kiểm — chỉ là dấu hiệu, không xác minh nơi chụp). Ảnh VNLP đa số một xe, biển lớn, giữa ảnh.
- **Vì sao mAP50 99,5% đánh lừa**: val cùng miền, cùng kiểu ảnh với train nên điểm cao chỉ nói "giỏi ở miền đăng kiểm". Đo ngoài miền: ảnh đường phố 162 ảnh, D6 @1280: P 0,70 / R 0,71 (nhãn đa số chưa kiểm thủ công); app CPU conf 0,25 ở 640: P 0,42 / R 0,35 [đo được, CLAUDE.md]. D1 val: mAP50 99,50%, mAP50–95 84,74%.

## 2. OCR: archive8
- Nguồn 12.190 ảnh = 6.643 crop thật + 5.547 ảnh sinh. Sau xử lý và duyệt 06/10: **5.211 thật + 4.252 sinh (train), 646 validation, 654 test (khóa)**; val/test chỉ có ảnh thật; ảnh sinh không bao giờ vào val/test. Các lượt OCR ở Chương 4 chỉ huấn luyện trên 5.211 ảnh thật.
- Nhãn = chuỗi cả biển, không có khung từng ký tự, không có nhãn bố cục một/hai hàng.
- Bộ **34 ký tự** `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`: nguồn có 36 ký tự khác nhau; I và O chỉ xuất hiện ở nhãn của hai ca nghi ngờ bị cách ly (`type2_372`, `car_390`) nên không vào bản xuất. W cũng không xuất. Nhật ký quyết định: không tự thêm I/O/W vào target dù ảnh sinh vẽ được. Lý do pháp lý "biển VN không dùng I/O/W" **[chưa xác minh trong dự án]** — bằng chứng của dự án là thực nghiệm (dữ liệu không có), không phải văn bản luật.
- **Đ ≠ D**: Unicode U+0110, ký hiệu series riêng; 199 nhãn `cropped` + 199 nhãn `generated` có Đ. Chuẩn hóa NFC, không gộp Đ vào D (gộp là mất thông tin và sai nhãn).

## 3. Dữ liệu bổ sung
| Bộ | Số liệu [đo được] | Mức kiểm nhãn | Cảnh báo |
|---|---|---|---|
| Ảnh nền BDD100K | quét 5.000 ảnh train → pool 602 → 544 = 435 train + 109 holdout | nhãn rỗng "không có biển" là **đề xuất, chưa kiểm thủ công** | holdout 109 không phải test độc lập (ảnh được chọn bằng D3); giấy phép chưa xác minh |
| Ảnh khó | gói 209 = 74 (đã kiểm) + 135 (đề xuất); 639 khung | 135 ảnh chưa kiểm từng khung | không dùng để đánh giá; 1 ảnh trùng byte với test VNLP bị loại khỏi train |
| Đường phố – đánh giá (YouTube) | 18 video (19 đoạn) → 162 ảnh, 361 biển | 52 ảnh người vẽ, 110 ảnh đề xuất | không bao giờ vào train; quyền dùng khung hình chưa xác minh |
| Đường phố – train (Wikimedia) | 294 ảnh duyệt → 167 dùng (253 khung) → 1.453 ô 640 (817 có biển + 636 nền) | tác giả kiểm | giấy phép 167 ảnh chưa xác minh |
| OCR bổ sung `extra-train` | bản cuối 939 ảnh (851 Roboflow + 88 thu thập); chỉ 26/939 kiểm từng ảnh | 913 là nhãn đề xuất | bản đầu 207 ảnh có 94 ảnh Kaggle `maitam` **giấy phép chưa xác minh** → bỏ hẳn (95 ứng viên loại); T4 dùng bản 939 |

Lưu ý mâu thuẫn nguồn (nêu cả hai, không chọn): CLAUDE.md ghi "207 ảnh, 131 chưa kiểm" (bản 15/11); Chương 2 ghi bản cuối 939 ảnh. Đây là hai phiên bản khác nhau của cùng bộ, không phải lỗi, nhưng phải ghi rõ phiên bản khi trích.

## 4. Khái niệm
- **Split**: train học, validation chọn mô hình/siêu tham số, test chỉ để báo cáo cuối.
- **Data leakage (rò rỉ)**: thông tin của val/test lọt vào train (ảnh trùng, gần trùng, cùng xe, cùng chuỗi biển) → điểm lạc quan. Ví dụ đo được: archive9 có 47 nhóm trùng byte, 16 nhóm nằm ở cả train và valid của nguồn; VNLP 31 nhóm trùng byte.
- **Chia theo nhóm**: mỗi ảnh là nút, nối bằng cạnh (cùng byte / cùng chuỗi biển / gần trùng pHash ≤ 12 đã rà). Thành phần liên thông = 1 nhóm, nguyên nhóm vào 1 tập. VNLP: 37.297 nút, 20.923 nhóm, 31 + 436 + 16.359 cạnh. Cạnh "cùng chuỗi" là bảo thủ (cùng chuỗi chưa chắc cùng xe).
- **Nhãn người vs nhãn đề xuất**: `AI_visual_review`, `human_confirmed=false` là đề xuất; dự đoán model không phải ground truth. Hàng đợi duyệt chỉ có ảnh có cờ rủi ro, nên ảnh không cờ chưa ai xem từng ảnh.
- **Không sửa dữ liệu gốc**: sửa nhãn sẽ làm số liệu không truy được và có thể vô tình đổi tập test. Mọi thay đổi = phiên bản dẫn xuất mới có SHA-256 + hồ sơ.
- **3 nhãn validation OCR đáng ngờ**: `72070KB`, `34267KF`, `72105H3` — đã báo, chưa sửa. Ngoài ra có ca nghi `type3_845.jpg`. Mâu thuẫn C-05: Ch2 ghi "tác giả kiểm toàn bộ 646", nhưng manifest ghi `label_status = source_unreviewed` cho 646/646 và quyết định dựa trên xác nhận trong chat → quyết định chờ sinh viên.
- **Vì sao test bị khóa**: nếu dùng test để chọn mô hình, test thành validation thứ hai và số cuối là lạc quan. Detector VNLP test mở 09/11/2026 (3.722 ảnh), OCR test 10/11/2026 (654 crop), mỗi mô hình một lần, có nhật ký truy cập. Nhãn test OCR là nhãn nguồn, chưa người duyệt. Một ngoại lệ đã ghi: ảnh xe tải trong gói ảnh khó trùng byte với một ảnh test VNLP, từng được xem trong app.

## 5. Quy trình dữ liệu có kiểm chứng (đóng góp 1) — đọc code
Chín bước 05/10: kiểm nguồn+băm 2 lượt → giải mã/kích thước → xử lý nhãn theo bằng chứng → gom nhóm trùng, loại/cách ly → khóa chia tập → xuất phiên bản mới + SHA → tiền xử lý toàn bộ (43.650 đầu vào) → tăng cường chỉ train → kiểm độc lập.
- `scripts/vnlp_build_leakage_graph.py`: nạp metadata đã đóng băng, kiểm `snapshot_id`/SHA khớp (fail-closed); dựng cạnh `same_bytes` (SHA-256), `same_plate`, `near_variant` (pHash ≤ 12 **và** cùng chuỗi, có đối chiếu bằng chứng audit); gom bằng union-find (`Components`, gộp theo kích thước); `group_id` = SHA-256 của danh sách thành viên đã sắp + phiên bản chính sách (xác định, tái lập); cảnh báo "cầu nối" khi một cạnh gộp thành nhóm ≥ 8.
- `scripts/vnlp_split_dataset.py::assign_groups`: sắp nhóm theo băm `seed+group_id` (xáo trộn xác định, không dùng random), rồi tham lam gán nhóm vào tập đang thiếu nhiều nhất so với mục tiêu 80/10/10 (tính tỉ lệ để loại tie phụ thuộc float). Sau đó có gói train/val tách khỏi `holdout/` (read-only, `seal.json`), quét ZIP thực tế: 0 ID test.
- `scripts/archive8_ocr_prepare.py`: `normalize_text` (NFC, bỏ khoảng trắng/dấu, chỉ cho phép 0–9, A–Z, Đ, rỗng thì lỗi), kiểm ổn định file nguồn (`SOURCE_DRIFT`/`HASH_DRIFT`), dấu vân tay ảnh (dHash 9×8, thumbnail 64×32), cạnh theo tên tệp/chuỗi/byte/điểm ảnh/gần trùng, chia theo nhóm seed 20261003, ảnh sinh bám nhóm của crop thật.
- `scripts/data6_ocr_graph_split.py`: bản nhóm/chia cho OCR có thêm `bridge_edges` (Tarjan lặp tìm cạnh cầu — cạnh mà bỏ đi thì nhóm tách đôi, dấu hiệu gộp nhầm) và từ chối cạnh `rejected` mà vẫn `union`.
- Điểm chung: **fail-closed** (thiếu bằng chứng thì dừng, không đoán), mọi đầu ra có SHA, tất cả tất định theo seed.

## 6. Bẫy `char_yolo_to_text` (Roboflow plate-ocr, CC BY 4.0, 3.054/688/77)
1. Tên class chỉ là số thứ tự; `.txt` lưu **id = chỉ số trong `names`**: id → tên → ký tự (id 12 → '2' → '3'; id 22 → '29' → '0'; id 29 → '9' → 'A').
2. ~22% là biển nước ngoài (Czech, Croatia) → `foreign`.
3. Nhãn nhiễu (series R không có class; `59-S2` bị ghi `5S2`); sửa tự động theo vị trí có thể cho đáp án sai → GT chỉ dùng `strict`.
4. Trùng chuỗi giữa split gốc (train∩valid 197/447 chuỗi valid) → phải chia lại theo nhóm xe (2.196/491/163).
5. Ảnh xám kéo giãn 640×640 → phải khôi phục tỉ lệ; giữ Đ ≠ D (114 ảnh Đ/2.850 biển VN).
Chưa làm/chưa kiểm: accuracy end-to-end của thuật toán; danh sách mã tỉnh viết từ kiến thức chung.

## 7. Giới hạn nên nhớ
Một lượt test, miền đăng kiểm, nhãn test OCR chưa duyệt, chưa đánh giá chéo bộ dữ liệu, giấy phép nhiều bộ chưa xác minh, chưa có nhãn bố cục.

## 8. Ví dụ cho từng khái niệm
Quy ước: **[THẬT]** = lấy từ nguồn dự án (ghi nguồn, tập); **[MINH HỌA]** = số nhỏ tự dựng để hiểu, KHÔNG phải dữ liệu dự án.

**Split (train/val/test)**
- [MINH HỌA] 20 ảnh, chia 80/10/10 → mục tiêu 16 / 2 / 2. Train như "học bài ở sách giáo khoa", val như "đề thi thử để chỉnh cách học", test như "đề thi thật, chỉ làm một lần".
- [THẬT] VNLP 29.784 / 3.723 / 3.722; OCR archive8 5.211 thật (+4.252 sinh) / 646 / 654 (Ch2 Bảng 2.3).

**Data leakage**
- [MINH HỌA] Học sinh ôn đúng đề thi, rồi thi lại chính đề đó → điểm cao nhưng không chứng minh hiểu bài.
- [THẬT] archive9: cùng một xe, biển 51F-687.84, hai khung hình khác nhau, một ảnh ở train và một ảnh ở valid của nguồn, dù không trùng byte (Ch2 Hình 2.2c). Cũng [THẬT]: 16 nhóm trùng byte nằm ở cả train và valid của archive9 (báo cáo QA 07/10).

**Chia theo nhóm (union-find)**
- [MINH HỌA] 6 ảnh: A–B cùng chuỗi biển, B–C pHash gần nhau, D–E trùng byte, F đứng riêng. Nhóm = {A,B,C}, {D,E}, {F}. Dù A và C chưa nối trực tiếp, B là "cầu" nên cả ba vào cùng một tập. Chia ngẫu nhiên từng ảnh có thể đặt A ở train, C ở test → rò rỉ.
- [THẬT] VNLP: 37.297 nút → 20.923 nhóm; archive8: 6.142 thành phần, lớn nhất 13 ảnh (Ch2 mục 2.3.2).

**Chia tham lam tất định theo seed**
- [MINH HỌA] Mục tiêu 16/2/2, nhóm đã xáo bằng băm seed: nhóm 3 ảnh → train (đang thiếu nhiều nhất); lặp lại tới hết. Chạy lại cùng seed ra đúng kết quả cũ, nên truy được (`assign_groups`, `vnlp_split_dataset.py`).

**Lệch miền và mAP50 99,5%**
- [MINH HỌA] Học sinh luyện toàn đề chương 1, thi đề chương 1 được 99 điểm; thi đề tổng hợp thì kém.
- [THẬT] D1 val mAP50 99,50%, nhưng detector bản D6 trên 162 ảnh đường phố @1280: P 0,70 / R 0,71; app ở 640: P 0,42 / R 0,35 (CLAUDE.md, nhật ký; nhãn ảnh đường phố đa số chưa kiểm thủ công, nên đây là số tham khảo).

**Nhãn đề xuất vs nhãn người kiểm**
- [THẬT, người kiểm] VNLP hàng đợi 979: 27 quyết định sửa, ví dụ chuỗi `33H522` được sửa thành `33H5242`, `29A814` → `29A81473` (Ch2 mục 2.4.2; `review_decisions.csv`).
- [THẬT, đề xuất] 544 ảnh nền BDD100K mang nhãn rỗng "không có biển", chưa ai kiểm từng ảnh (`human_confirmed=false`). Cùng một ảnh có thể là "nền thật" hoặc "có biển nhỏ bị bỏ sót", nên không được ghi là ground truth.
- [THẬT, đang tranh chấp] 646 nhãn val OCR: Ch2 ghi "kiểm toàn bộ" nhưng manifest ghi `source_unreviewed` (mục C-05).

**Lỗi nhãn nguồn**
- [THẬT] archive8: nhãn nguồn `BOE90955` trong khi ảnh đọc 30E-909.55 (Ch2 Hình 2.3b; ba chuỗi sai rõ trong mẫu là `car_352`, `car_390`, `car_522`, Bảng 2.2). Ảnh 9×6 px không đọc nổi ký tự (Hình 2.3c).

**Bộ 34 ký tự**
- Bảng chữ gồm 10 chữ số + 24 chữ cái: `ABCDEFGHJKLMNPQRSTUVXYZĐ` (thiếu I, O, W; có J). 10 + 24 = 34.
- [THẬT] Nguồn có 36 ký tự; I và O chỉ xuất hiện ở nhãn của hai ca bị cách ly `type2_372` và `car_390` (Ch2 mục 2.1.2). [MINH HỌA] nếu thêm I vào bộ, model phải phân biệt thêm `I` với `1`, trong khi dữ liệu thật hầu như không có ví dụ.

**Đ khác D**
- [THẬT] 199 nhãn `cropped` + 199 nhãn `generated` chứa Đ; trong bộ Roboflow, 114 trong 2.850 biển VN có Đ (Ch2 2.1.2, 2.6.4).
- [MINH HỌA] Nếu quy mọi Đ về D, một nhãn có Đ thành chuỗi khác; model học sai và đo độ chính xác trên nhãn đã bị đổi. Chuẩn hóa NFC giữ Đ là một ký tự (U+0110) duy nhất.

**Chuyển bbox sang YOLO**
- [MINH HỌA] Ảnh W=640, H=480, bbox nguồn (x1,y1,x2,y2) = (100,50,300,150) → xc = (100+300)/(2·640) = 0,3125; yc = (50+150)/(2·480) ≈ 0,2083; w = 200/640 = 0,3125; h = 100/480 ≈ 0,2083. Nếu hiểu nhầm bốn số là (x,y,rộng,cao) thì khung sẽ là x=100..200, sai hẳn.
- [THẬT] hiểu theo (x,y,w,h) làm 32.990/37.297 khung vượt giới hạn ảnh → đó là bằng chứng bbox thật là xyxy (Ch2 mục 2.1.1).

**Trùng byte và pHash**
- [MINH HỌA] Hai ảnh cùng một xe chụp hai giây khác nhau: SHA-256 khác hoàn toàn, nhưng pHash chỉ lệch vài bit (khoảng Hamming ≤ 12 trên 64 bit thì thành "ứng viên gần trùng"). Vì thế loại trùng byte là chưa đủ.

**Fail-closed**
- [MINH HỌA] Quy trình thấy hai ảnh cùng nội dung nhưng khác chuỗi nhãn thì dừng và báo, không tự chọn. [THẬT] hai cặp archive8 cùng byte nhưng nhãn mâu thuẫn: `car_338`/`car_352` và `car_522`/`car_553` (Ch2 2.2.3).

**Test khóa**
- [MINH HỌA] Thử 5 mô hình trên test, chọn cái cao nhất, rồi báo điểm đó: số này thiên cao vì ta đã "chọn theo đáp án". Với val thì không sao, vì val sinh ra để chọn.
- [THẬT] test VNLP mở 09/11/2026, OCR 10/11/2026, mỗi mô hình một lần. Ngoại lệ [THẬT]: ảnh xe tải trong gói ảnh khó trùng byte với một ảnh test VNLP, từng được xem trong app, nên phải ghi hạn chế đó khi báo điểm test (Ch2 2.3.2).

**Bẫy Roboflow id → tên → ký tự**
- [THẬT] file `.txt` ghi id 22 → `names[22]` = '29' → ký tự '0'. Id 29 → '9' → 'A'. Đọc id thẳng thành ký tự sẽ ra '2' hay '9' là sai (`char_yolo_to_text/README.md`).
- [THẬT] cùng bộ này, train∩valid trùng chuỗi 197/447 chuỗi valid, nên phải chia lại theo nhóm xe.
