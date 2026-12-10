# Đặc tả thiết kế: Tín hiệu cần kiểm tra, màu khung cảnh báo và độ tự tin từng ký tự cho ứng dụng `D:\app`

- **Ngày lập:** 11/12/2026 (Asia/Saigon)
- **Trạng thái:** Đặc tả thiết kế đề xuất chờ duyệt — chưa sửa mã nguồn `D:\app`, chưa chạy huấn luyện, không thay đổi checkpoint hay dữ liệu gốc.
- **Phạm vi mã nguồn mục tiêu:** Ứng dụng thử nghiệm local tại `D:\app` (Streamlit UI + worker Detection/OCR cô lập).

---

## 1. Bối cảnh và vấn đề cần giải quyết

Giao diện hiện tại của `D:\app` (`D:\app\app.py`, `D:\app\pipeline\service.py`, `D:\app\workers\ocr_worker.py`) đang hiển thị hai con số nội bộ của mô hình là `Detection confidence` và `OCR score` (trung bình xác suất softmax lớn nhất trên các ký tự dự đoán) cùng một màu khung duy nhất (`#059669`) cho mọi biển phát hiện được.

Cách hiển thị này chưa thuyết phục khi kiểm thử hoặc trình bày trước giảng viên vì ba lý do đã kiểm chứng trong dự án:

1. **Confidence / score của mô hình không đồng nghĩa với độ chính xác thực tế.**
   - *(Số đo thực tế)* Trong lượt chạy E2E trên 600 ảnh VNLP validation bằng chính hai checkpoint đang nạp trong `D:\app` (`artifacts/app-profile-vnlp-val-e2e-20261126-v002/per-plate-20261126T151444Z.csv`, cấu hình `standard640`), cả **18/18 ca đọc sai** đều có `det_conf` nằm trong khoảng `0,79 – 0,92`, trong đó **13/18 ca có `det_conf ≥ 0,85`** (ví dụ `det_conf = 0,9238`, `IoU = 0,9474` nhưng OCR đọc `18Z78692 → 18ZZ8692`; hay `det_conf = 0,9143` nhưng đọc thừa thành `29B1407352`).
   - Do đó, chỉ tô màu xanh/vàng/đỏ theo `confidence` thô sẽ khiến người xem hiểu nhầm xanh = đúng và củng cố niềm tin sai vào `score`.
2. **Độ rộng ảnh crop (`w`) là tín hiệu rủi ro mạnh đã đo được trên validation.**
   - *(Số đo thực tế)* Trong `artifacts/val-real-t4-20261118/results.json` (646 ảnh crop validation của chính checkpoint OCR `T4` đang chạy trong `D:\app`):
     - `w < 30 px`: **33/91 đúng (36,3%)**
     - `w = 30–44 px`: **172/207 đúng (83,1%)**
     - `w = 45–59 px`: **134/150 đúng (89,3%)**
     - `w = 60–99 px`: **157/164 đúng (95,7%)**
     - `w ≥ 100 px`: **34/34 đúng (100,0%)**
3. **Điểm OCR trung bình che khuất ký tự yếu.**
   - Một biển 8–9 ký tự có 7–8 ký tự `0,99` và 1 ký tự `0,45` vẫn cho điểm trung bình `> 0,92`. `ocr_worker.py` đã tính sẵn vector xác suất lớn nhất `best[:len(transcript)]` ở mỗi vị trí ký tự nhưng hiện chỉ trả ra trung bình `score`, chưa trả từng ký tự.

---

## 2. Mục tiêu và ràng buộc

### 2.1 Mục tiêu
- Chuyển trọng tâm trình bày từ **"điểm của mô hình"** sang **"mức độ cần người kiểm tra (Review Signal)"** dựa trên đa tín hiệu có giải thích cụ thể.
- Tô màu khung trên ảnh kết quả theo mức cần kiểm tra (`standard`, `warning`, `high_risk`), kèm ký hiệu nhận diện không phụ thuộc màu (`[?]`, `[!]`).
- Hiển thị **xác suất từng ký tự** của OCR để làm lộ rõ ký tự mô hình phân vân.
- Bật **cảnh báo overconfident** riêng khi điểm trung bình mô hình cao nhưng vẫn kích hoạt cờ rủi ro — chứng minh trực tiếp ngay trên giao diện rằng `score` cao không đảm bảo kết quả đúng.
- Đổi nhãn hiển thị của `Detection confidence` và `OCR score` cho trung thực (độ tự tin nội bộ, không phải accuracy).

### 2.2 Ràng buộc bắt buộc
- **Không sửa dữ liệu gốc**, không đụng tập test đã khóa, không chạy lại huấn luyện.
- **Không sửa** `D:\app\vendor\`, trọng số checkpoint hay logic tiền xử lý/hậu xử lý suy luận (`letterbox`, `NMS`, `DBSCAN repack`, `PARSeq decode`). Kết quả dự đoán thô `box_xyxy`, `detection_conf`, `ocr_transcript`, `ocr_score` phải giữ nguyên tuyệt đối.
- **Không tự ý "sửa chữ"** của `ocr_transcript` dù chuỗi vi phạm định dạng biển số Việt Nam.
- **Giữ tương thích ngược** với các test hợp đồng hiện có (`test_source_pin.py`, `test_ocr_m2_checkpoint.py`, `test_pipeline_service.py`, `test_ui.py`), bao gồm giữ nguyên tên cột `Biển số` trong bảng Streamlit.
- **Sao lưu trước khi sửa** `D:\app\app.py` và `D:\app\pipeline\service.py` (tạo bản `.bak-20261211`) để bảo toàn đối chiếu với ảnh chụp Hình 3.7–3.9 trong cuốn khóa luận `cuon-hoan-chinh-v3`.

---

## 3. Thiết kế quy tắc tín hiệu rủi ro (`core/review_signals.py`)

### 3.1 Phân mức màu khung và ý nghĩa

| `review_level` | `review_label` | Màu khung (Hex) | Độ dày viền | Ký hiệu trên nhãn khung | Ý nghĩa hiển thị với người dùng |
|---|---|---|---:|---|---|
| `high_risk` | `Rủi ro cao` | `#DC2626` (Đỏ) | `max(3, W // 300)` | `[!]` | Có tín hiệu rủi ro mạnh — **không nên tin score**, bắt buộc kiểm tra mắt thường |
| `warning` | `Cần kiểm kỹ` | `#D97706` (Cam) | `max(2, W // 360)` | `[?]` | Có dấu hiệu bất thường hoặc điều kiện ảnh hạn chế — cần xem kỹ ảnh crop |
| `standard` | `Chưa thấy cờ rủi ro` | `#0284C7` (Xanh lam) | `max(2, W // 400)` | *(không có)* | Không kích hoạt cờ rủi ro nào bên dưới *(vẫn cần đối chiếu mắt thường; cố tình không dùng xanh lá "Đúng/PASSED")* |

Mức tổng hợp của một biển số được quyết định theo nguyên tắc lấy mức nặng nhất (`high_risk` > `warning` > `standard`) trong tất cả các cờ được kích hoạt ở chế độ đang chạy.

### 3.2 Bảng đầy đủ các tín hiệu và ngưỡng

Mọi quy tắc phải gắn rõ phân loại nguồn gốc (**số liệu validation** hay **ngưỡng cảnh báo đề xuất cho giao diện**):

| Mã cờ (`code`) | Áp dụng cho mode | Điều kiện kích hoạt | Mức | Nguồn cơ sở | Mô tả tiếng Việt hiển thị |
|---|---|---|---|---|---|
| `ocr_not_success` | `ocr`, `pipeline` | `ocr_status != "success"` | `high_risk` | Trạng thái hệ thống | `OCR chưa hoàn tất ({ocr_status})` |
| `ocr_empty` | `ocr`, `pipeline` | `ocr_status == "success"` và `not ocr_transcript` | `high_risk` | Trạng thái đầu ra | `OCR trả về chuỗi rỗng` |
| `crop_very_small` | `detection`, `ocr`, `pipeline` | `crop_w < 30` px | `high_risk` | Đo validation `T4` (33/91 = 36,3% đúng) | `Ảnh crop rất nhỏ ({w}×{h} px; trên validation OCR T4 nhóm <30 px chỉ đúng 36,3%)` |
| `crop_medium_small` | `detection`, `ocr`, `pipeline` | `30 <= crop_w < 60` px | `warning` | Đo validation `T4` (83,1% ở 30–44 px; 89,3% ở 45–59 px) | `Ảnh crop nhỏ ({w}×{h} px; vùng 30–59 px trên validation OCR T4 dễ sai hơn vùng ≥60 px)` |
| `det_conf_very_low` | `detection`, `pipeline` | `detection_conf is not None` và `detection_conf < 0.40` | `high_risk` | Heuristic đề xuất (gần ngưỡng lọc 0,25) | `Độ tự tin Detection thấp ({det_conf:.2f} < 0,40)` |
| `det_conf_moderate` | `detection`, `pipeline` | `detection_conf is not None` và `0.40 <= detection_conf < 0.65` | `warning` | Heuristic đề xuất (trên 600 ảnh VNLP val, toàn bộ ca khớp đều ≥0,70) | `Độ tự tin Detection trung bình ({det_conf:.2f} < 0,65)` |
| `ocr_no_eos` | `ocr`, `pipeline` | `ocr_status == "success"` và `eos_found is False` | `high_risk` | Cơ chế giải mã PARSeq | `OCR chưa gặp ký tự kết thúc (EOS), có nguy cơ cắt cụt chuỗi` |
| `ocr_char_very_weak` | `ocr`, `pipeline` | `ocr_min_char_score is not None` và `ocr_min_char_score < 0.60` | `high_risk` | Heuristic đề xuất (phát hiện ký tự mờ bị điểm TB che khuất) | `Có ký tự rất yếu ({weak_char}: {min_p:.2f} < 0,60)` |
| `ocr_char_moderate` | `ocr`, `pipeline` | `ocr_min_char_score is not None` và `0.60 <= ocr_min_char_score < 0.85` | `warning` | Heuristic đề xuất | `Có ký tự model còn phân vân ({weak_char}: {min_p:.2f} < 0,85)` |
| `format_invalid_length` | `ocr`, `pipeline` | `ocr_status == "success"` và `ocr_transcript` khác rỗng và (`len < 6` hoặc `len > 10`) | `high_risk` | Phân bố 646 biển validation (100% dài 6–10 ký tự) | `Độ dài chuỗi bất thường ({n} ký tự; biển VN phổ biến dài 6–10 ký tự)` |
| `format_uncommon` | `ocr`, `pipeline` | `ocr_status == "success"`, độ dài `6–10`, không khớp 3 mẫu VN phổ biến bên dưới | `warning` | Kiểm 646 biển validation `archive8-ocr` (643/646 khớp mẫu phổ biến) | `Định dạng ngoài mẫu biển VN phổ biến (cần kiểm tra, chưa kết luận sai)` |
| `repack_fallback_two_row` | `ocr`, `pipeline` | `crop_w > 0`, `ocr_repack_status == "fallback_original"` và (`(reason != "single_row_layout" và h/w >= 0.45)` hoặc `(reason == "single_row_layout" và h/w >= 0.55)`) | `warning` | Cơ chế DBSCAN trong `vendor/ocr_dbscan_repack_runtime.py` | `Crop dáng 2 hàng ({w}×{h} px) nhưng DBSCAN không tách được hàng ({reason})` |
| `ocr_worker_stale` | `ocr`, `pipeline` | `ocr_status == "success"` và `ocr_char_scores is None` (worker cũ chưa nạp lại) | `warning` | An toàn tương thích IPC | `Worker OCR bản cũ chưa trả xác suất từng ký tự — bấm "Kiểm tra / nạp lại model"` |

**Ba mẫu định dạng biển số Việt Nam phổ biến dùng cho `format_status` (tham chiếu không sửa chuỗi):**
1. Dân sự / công vụ (hỗ trợ cả chữ `Đ`, ví dụ `60MĐ102150`, `30Đ12345`): `^[0-9]{2}[A-ZĐ]{1,2}[0-9]{4,6}$`
2. Quân đội (ví dụ `KT6389`): `^[A-Z]{2}[0-9]{4}$`
3. Ngoại giao / nước ngoài (ví dụ `15636NN401`): `^[0-9]{5}(NG|NN|QT|CV)[0-9]{2,3}$`

Các giá trị của `format_status`:
- `"not_applicable"`: chế độ `detection` hoặc `ocr_status != "success"`.
- `"empty"`: `ocr_transcript == ""`.
- `"invalid_length"`: độ dài `< 6` hoặc `> 10`.
- `"common_vn"`: khớp 1 trong 3 regex trên.
- `"uncommon_format"`: độ dài `6–10` nhưng không khớp 3 regex trên.

### 3.3 Quy tắc cờ cảnh báo *overconfident* (`overconfident_alert`)

Định nghĩa tập cờ hệ thống `SYSTEM_ONLY_FLAGS = {"ocr_worker_stale", "ocr_not_success"}` và tập cờ rủi ro thực chất `substantive_flags = [f for f in review_flags if f not in SYSTEM_ONLY_FLAGS]`.

Cờ `overconfident_alert = True` được bật khi **đồng thời** thỏa mãn hai điều kiện:
1. `len(substantive_flags) >= 1` (có ít nhất một cờ rủi ro thực chất ở mức `warning` hoặc `high_risk`), **VÀ**
2. Mô hình báo điểm tự tin trung bình cao:
   - Với chế độ `ocr` hoặc `pipeline` (khi `ocr_status == "success"`): `ocr_score is not None and ocr_score >= 0.90`, **hoặc** `detection_conf is not None and detection_conf >= 0.80` (ở `pipeline`, nếu `ocr_score >= 0.90` thì ưu tiên nêu `OCR TB`; nếu `ocr_score < 0.90` nhưng `detection_conf >= 0.80` thì nêu `Detection conf`).
   - Với chế độ `detection`: `detection_conf is not None and detection_conf >= 0.80` (ví dụ `det_conf = 0,88` nhưng `crop_w = 24 px`).

Khi bật, trường `overconfident_message` ghi rõ con số và chỉ liệt kê các lý do thuộc `substantive_flags`, ví dụ:
> `Điểm nội bộ cao (OCR TB 0,97) nhưng vẫn có cờ rủi ro: Ảnh crop rất nhỏ (27×19 px; trên validation OCR T4 nhóm <30 px chỉ đúng 36,3%).`

*(Ghi rõ trong đặc tả: các mốc `0,90` và `0,80` cho cờ overconfident là ngưỡng cảnh báo đề xuất cho giao diện, không phải ngưỡng hiệu chuẩn từ tập test).*

---

## 4. Kiến trúc dữ liệu và luồng xử lý

### 4.1 Luồng dữ liệu tổng quát

```text
[Ảnh đầu vào]
   │
   ├─► DetectionWorker (giữ nguyên inference)
   │        └─► box_xyxy, box_clipped_xyxy, crop_xyxy, detection_conf
   │
   ├─► OCRWorker (mở rộng output từ tensor `best` có sẵn)
   │        └─► transcript, score (giữ nguyên), char_scores[], min_char_score, eos_found, repack_*
   │
   └─► core/review_signals.py :: assess_plate_review(record, mode)
            └─► crop_wh, format_status, review_level, review_label,
                review_flags[], review_reasons[], overconfident_alert, overconfident_message
                    │
                    ├─► pipeline/service.py :: overlay_image()  (vẽ khung màu + nhãn pill)
                    ├─► result.json / results.json / results.csv (core/artifacts.py)
                    └─► app.py (Legend + Banner overconfident + Bảng kết quả + Thẻ từng crop & dải ký tự)
```

### 4.2 Thay đổi cụ thể theo từng tệp

1. **`D:\app\workers\ocr_worker.py`**
   - Tại `handle_predict` (dòng 89–95):
     - Tính `char_probs = [round(float(p), 4) for p in best[:len(transcript)].tolist()]` khi `transcript` khác rỗng, ngược lại `[]`.
     - Tính `min_char_score = min(char_probs) if char_probs else None`.
     - Giữ nguyên `score = float(best[:len(transcript)].mean()) if transcript else None`.
     - Trả thêm `"char_scores": char_probs` và `"min_char_score": min_char_score` trong mỗi phần tử `items`.
   - Không thay đổi bước tiền xử lý, `model(...)`, `softmax(-1)` hay `tokenizer.decode(...)`.

2. **`D:\app\core\review_signals.py`** *(mô-đun mới)*
   - Chứa hằng số màu khung (`REVIEW_STYLES`), 3 regex định dạng biển VN, các ngưỡng có chú thích nguồn gốc, và hàm thuần (pure function):
     - `classify_vn_plate_format(transcript: str | None) -> str`
     - `assess_plate_review(record: dict, mode: str) -> dict`
   - Khi có nhiều ký tự cùng đạt `min_char_score`, chọn vị trí xuất hiện đầu tiên (từ trái sang phải) và trả thêm `ocr_weakest_char: str | None`, `ocr_weakest_index: int | None` để bảng và lý do cảnh báo luôn nhất quán.
   - Đầu vào không sửa trực tiếp `record` tại chỗ (trả dict mới để caller `record.update(...)`), dễ viết unit test độc lập không cần torch/streamlit.

3. **`D:\app\pipeline\service.py`**
   - Sau khi lấy kết quả OCR (nếu có):
     - Đọc `char_scores = reading.get("char_scores")` và `min_char_score = reading.get("min_char_score")`.
     - Nếu `char_scores is not None` mà `min_char_score is None` và `char_scores` không rỗng, tự tính `min(char_scores)`.
     - Gán vào `record`: `ocr_char_scores`, `ocr_min_char_score`.
   - Trước khi gọi `overlay_image(rgb, records)`, chạy `record.update(assess_plate_review(record, mode))` cho mọi `record` trong `records`.
   - Cập nhật `overlay_image(rgb, plates)`:
     - Giữ nguyên quy tắc bỏ qua vẽ khung khi cả `box_clipped_xyxy` và `box_xyxy` đều là `None` (tức chế độ `OCR ảnh crop`, tránh vẽ đè lên ký tự ở ảnh crop sát viền).
     - Lấy màu và độ dày viền từ `REVIEW_STYLES[item.get("review_level", "standard")]`.
     - Nhãn trên khung có nền màu tương ứng (chữ trắng `#FFFFFF` để tương phản tốt trên mọi nền đường phố), ghép theo thứ tự chỉ gồm các phần khác `None`/khác rỗng:
       prefix `[!]` (nếu `high_risk`) hoặc `[?]` (nếu `warning`) + `#ID` + (`f"{det_conf:.2f}"` nếu có) + (`ocr_transcript` nếu có) + `[OC!]` (nếu `overconfident_alert=True`, giữ ngắn để tránh tràn chiều ngang ảnh).
     - Tính vị trí hộp nhãn an toàn trong biên ảnh (nếu sát mép trên `y1 < label_h`, đặt hộp nhãn ngay bên trong phía dưới `y1` thay vì bị cắt mất).

4. **`D:\app\core\artifacts.py`**
   - Mở rộng danh sách cột trong `csv_bytes(results)` để xuất thêm:
     `crop_wh`, `ocr_min_char_score`, `ocr_char_scores`, `format_status`, `review_level`, `review_label`, `overconfident_alert`, `review_reasons`.
   - Serialize `crop_wh`, `ocr_char_scores`, `review_reasons` dạng JSON ngắn gọn (giống `box_xyxy`) để không vỡ cột CSV; giữ nguyên mọi cột cũ để không gãy script đọc CSV trước đây.
   - Bổ sung `core/review_signals.py` tự động được hash trong `source_hashes()` (đã tự động vì `source_hashes()` quét `core/*.py`).

---

## 5. Thiết kế giao diện kết quả trong `D:\app\app.py`

1. **Thanh chú giải màu khung (Legend) trên đầu khu vực kết quả:**
   - Hiển thị 3 thẻ màu rõ ràng ngay trên ảnh:
     - `■ Xanh lam · Chưa thấy cờ rủi ro`
     - `■ Cam [?] · Cần kiểm kỹ`
     - `■ Đỏ [!] · Rủi ro cao — không nên tin score`
   - Kèm dòng giải thích ngắn: *"Màu khung biểu thị mức cần kiểm tra theo đa tín hiệu (kích thước crop, ký tự yếu nhất, định dạng biển VN, độ tự tin Detection), không phải kết luận đúng/sai. Confidence của mô hình vẫn có thể cao khi đọc sai."*
2. **Banner cảnh báo *overconfident* theo từng ảnh:**
   - Nếu ảnh có ít nhất một biển với `overconfident_alert == True`, hiển thị một khối `st.warning(...)` liệt kê ngay ID biển và `overconfident_message` phía trên bảng kết quả.
3. **Bảng kết quả trung thực hơn:**
   - Các cột hiển thị (tối ưu chiều rộng gọn gàng, tránh cắt cột ở màn hình laptop):
     - `ID`
     - `Mức cần kiểm` (vd: `🔴 Rủi ro cao`, `🟠 Cần kiểm kỹ`, `🔵 Chưa thấy cờ`)
     - `Biển số` *(giữ nguyên tên cột để tương thích `test_ui.py`)*
     - `Độ tự tin Det (nội bộ)` (làm tròn 3–4 chữ số hoặc `—`)
     - `Độ tự tin OCR TB (nội bộ)` (làm tròn 3–4 chữ số hoặc `—`)
     - `Ký tự yếu nhất` (vd: `N (0.54)` hoặc `—`)
     - `Kích thước crop` (vd: `40×23 px`)
     - `Gom hàng`
     - `Lý do cảnh báo` (ghép ngắn các lý do; `Không có cờ` nếu `standard`)
   - *Lưu ý:* Các cột kỹ thuật chi tiết như `BBox XYXY` và `Trạng thái OCR` vẫn có đầy đủ trong nút tải JSON/CSV (và hiện lý do lỗi OCR ngay trong cột `Lý do cảnh báo` nếu OCR lỗi), giúp bảng trên màn hình tập trung vào thông tin dễ hiểu và không bị tràn ngang.
4. **Thẻ từng ảnh crop và dải xác suất từng ký tự:**
   - Dưới mỗi ảnh crop, hiển thị chuỗi kết quả dưới dạng các ô ký tự nhỏ (HTML inline sạch, thoát ký tự an toàn bằng `html.escape`) tô nền theo xác suất riêng từng ký tự:
     - `< 0,60`: nền đỏ nhạt, chữ đỏ đậm
     - `0,60 – < 0,85`: nền cam nhạt, chữ cam đậm
     - `≥ 0,85`: nền xám/xanh rất nhạt, chữ đậm
     - Dưới mỗi ký tự hiện xác suất 2 chữ số (vd `0.99`, `0.54`) để người xem nhận ra ngay vị trí mô hình phân vân.
   - Ngay bên dưới dải ký tự là dòng chú thích nhỏ tóm tắt lý do rủi ro (nếu có) và kích thước crop.
5. **Tương thích khi mở lại `batch` cũ trong session state:**
   - Trong `app.py`, dùng `.get(...)` có giá trị mặc định cho mọi trường mới (`review_level`, `ocr_char_scores`, `overconfident_alert`...) để không bao giờ lỗi giao diện nếu session state còn giữ `last_batch` từ phiên cũ.

---

## 6. Kế hoạch kiểm thử và tiêu chí hoàn thành

1. **Unit test mới (`D:\app\tests\test_review_signals.py`):**
   - Kiểm tra 3 mức `standard` / `warning` / `high_risk` cho từng tín hiệu độc lập và khi kết hợp nhiều tín hiệu.
   - Kiểm tra phạm vi theo 3 chế độ `detection`, `ocr`, `pipeline` (đảm bảo chế độ `detection` không báo lỗi thiếu OCR; chế độ `ocr` không đòi `detection_conf`).
   - Kiểm tra nhận diện định dạng biển VN trên đủ các mẫu thực tế: ô tô 8 ký tự (`37D02799`), xe máy 9 ký tự (`59C149684`), 2 chữ seri có `Đ` (`60MĐ102150`, `30Đ12345`), quân đội (`KT6389`), ngoại giao (`15636NN401`), chuỗi sai độ dài (`29B1407352` 10 ký tự `DDLDDDDDDD` → `uncommon_format`, chuỗi 5 hoặc 11 ký tự → `invalid_length`), chuỗi rỗng.
   - Kiểm tra cờ `overconfident_alert`: bật khi `ocr_score = 0.97` + `crop_w = 26`, bật khi `ocr_score = 0.94` + `min_char_score = 0.52`, KHÔNG bật khi chỉ có `ocr_worker_stale` hoặc khi `review_level == "standard"`.
   - Kiểm tra trường hợp `repack_status == "fallback_original"` trên biển 1 hàng (`h/w = 0.25`, không báo động giả) vs biển dáng 2 hàng (`h/w = 0.60`, kích hoạt `warning`).
2. **Mở rộng test dịch vụ & giao diện hiện có (`test_pipeline_service.py`, `test_ui.py`):**
   - Xác minh `overlay_image` dùng đúng 3 màu theo `review_level` và không vẽ đè lên crop ở chế độ `ocr`.
   - Xác minh `results.json` và `results.csv` xuất đủ cột mới kèm Unicode (`Đ`).
   - Xác minh `AppTest` render không lỗi với cả 3 chế độ, có bảng kết quả giữ cột `Biển số`, hiển thị banner overconfident khi có cờ, và không lỗi với `FixtureService` thiếu `char_scores`.
3. **Kiểm tra thực tế với checkpoint local thật:**
   - Chạy toàn bộ `pytest` bằng môi trường `.venv-ui` / `.venv-ocr` / `.venv-detection` tương ứng trong `D:\app`.
   - Chạy thử inference thật trên vài ảnh **validation** (tuyệt đối không dùng tập test đã khóa) gồm cả ca crop rõ và ca crop nhỏ/khó để xác nhận `ocr_worker.py` trả đúng `char_scores`, màu khung đổi đúng mức rủi ro và ghi nhật ký chạy vào `D:\app\docs\nhat-ky-chay-app.md`.
