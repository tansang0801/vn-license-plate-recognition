# Chuyển nhãn ký tự (YOLO) của `plate-ocr.v1i.yolov11` thành chuỗi biển số

Nguồn: `C:\Users\PC\Downloads\plate-ocr.v1i.yolov11` (Roboflow `licenseplate-vejey/plate-ocr-wpm3t` v1, CC BY 4.0; 3054 train / 688 valid / 77 test; ảnh 640×640 stretch, grayscale). Dữ liệu gốc **không bị sửa**.

## 1. Nhãn ký tự thực chất là gì (đo được)
`data.yaml` có 30 class tên `'0','1','10','11',…,'9'` (sắp theo chuỗi). Tên class chỉ là **số thứ tự**, không phải ký tự. Mapping suy ra bằng cách cắt 14 mẫu mỗi class và đọc bằng mắt, rồi kiểm lại bằng cách vẽ chuỗi giải mã lên ảnh:

| tên class | 0–8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ký tự | 1–9 | A | B | C | D | E | F | G | H | K | L | M | N | P | S | T | U | V | X | Y | Z | **0** |

Bẫy: file `.txt` lưu **class-id = chỉ số trong danh sách `names`** (id 12 → tên '2' → ký tự '3'; id 22 → tên '29' → '0'; id 29 → tên '9' → 'A'). Phải đi id → tên → ký tự (`ID_TO_CHAR` trong code). Không có `O`, `I`, `J`, `Q`, `R`, `W` — khớp bộ chữ series biển VN, trừ `R` (xem nhiễu nhãn bên dưới).

## 2. Thuật toán (`plate_chars.py`, hàm `decode`)
1. Dedupe: NMS không phân biệt class (IoU > 0.5), bỏ box cao < 0.5 × trung vị.
2. Tách dòng: khe hở lớn nhất giữa các `cy` > 0.6 × chiều cao ký tự → 2 dòng (tinh chỉnh bằng đường thẳng giữa hai cụm cho biển hơi nghiêng); mỗi dòng sắp theo `cx`.
3. Ghép chuỗi thô, kiểm cú pháp VN: 2 dòng `\d{2}[A-Z]{1,2}\d?` + `\d{4,5}`; 1 dòng `\d{2}[A-Z]{1,2}\d?\d{4,5}`.
4. Sửa nhầm chữ↔số theo vị trí (D↔0, B↔8, S↔5, Z↔2, G↔6, T↔7, A↔4); tối đa 2 sửa (2 dòng) / 1 sửa (1 dòng); không sửa nếu sau sửa vẫn không hợp lệ.
5. Phân loại `kind`: `vn_2line`, `vn_1line`, `vn_fixed` (chỉ hợp lệ nhờ sửa), `foreign`, `unknown`, `reject`. Kiểm mềm mã tỉnh (`province_ok`).
6. Xuất `text` (liền), `pretty` (vd `59-S2 352.05`, `51A-691.72`).

Dùng với model: `decode(dets_from_ultralytics(model.predict(img)[0]))`.
Chạy chuyển nhãn: `python convert_dataset.py <dataset_dir> <out_dir>`.

## 3. Kết quả đo (chạy 2026-11-16, output `out_20261116/`)
| split | n | vn_2line | vn_1line | vn_fixed | foreign | unknown | reject | strict |
|---|---|---|---|---|---|---|---|---|
| train | 3054 | 1764 | 433 | 33 | 672 | 149 | 3 | 2197 |
| valid | 688 | 412 | 84 | 5 | 145 | 42 | 0 | 496 |
| test | 77 | 52 | 12 | 0 | 9 | 4 | 0 | 64 |

`out_20261116/ocr_gt_vn.tsv` (ảnh ⇥ chuỗi): 2754 dòng = các mẫu `strict` + hợp lệ + mã tỉnh trong danh sách.

## 4. Phát hiện về dữ liệu (cần biết trước khi dùng)
- **Dataset trộn biển nước ngoài**: ~22% là biển Czech (`7B1 4095`) và Croatia (`ZG 1778-B`) một dòng → gán `foreign`, không đưa vào GT biển VN. Có 1 ảnh là bảng mẫu font (30 ký tự) → `reject`.
- **Nhiễu nhãn** ở biển VN 2 dòng: ký tự series bị gán nhầm/thiếu (vd ảnh thật `59-S2` nhưng nhãn `5S2`; series `R` không có class, bị gán sang `6`/`B`). Sửa theo vị trí cho đáp án **sai** (`5S2|35205` → `55Z…`), nên với nhãn GT chỉ dùng mẫu `strict`; 38 ca `vn_fixed` (train+valid) cần duyệt tay.
- **Trùng biển giữa các split** (cùng chuỗi, đếm trên mẫu strict): train∩valid 197/447 chuỗi valid, train∩test 30/62, valid∩test 16/62 → kết quả đánh giá trên valid/test của bộ này có thể bị lạc quan. Chưa kiểm xem là cùng ảnh gốc hay ảnh khác của cùng xe.
- Biển 1 dòng trong tập strict có 5 số cuối (`51A-691.72`); danh sách mã tỉnh (`PROVINCES`) viết từ kiến thức chung, chưa đối chiếu văn bản.

## 5. Chưa làm / chưa kiểm
- Chưa chạy model detector ký tự nào; thuật toán mới kiểm trên nhãn GT và vài detection tổng hợp, chưa đo accuracy end-to-end.
- Chưa thử biển nghiêng mạnh, biển 2 dòng có ký tự dính nhau; 149+42+4 ca `unknown` chưa duyệt (phần lớn trông là nhãn thiếu hoặc biển lạ).
