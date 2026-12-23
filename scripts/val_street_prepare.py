"""val_street: OCR crops from the human-confirmed plate boxes of the street evaluation frames (real YouTube street video).
Read-only on data (frames are the DETECTOR eval set; used here only to cut crops for OCR diagnosis, never for training).
Writes: artifacts/val-street-20261115/ (private: crops, key.csv with box/video/size) and
        artifacts/val-street-20261115-for-labelling/ (blind sheets + PROMPT.md; no key inside).
  python scripts/val_street_prepare.py
"""
import csv, glob, json, random, sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"D:\TLCN\street-eval-20261106-v001")
PRIV = ROOT / "artifacts" / "val-street-20261115"
LAB = ROOT / "artifacts" / "val-street-20261115-for-labelling"
SEED, PER_PAGE, MIN_W, MIN_H = 20261115, 10, 12, 8
(PRIV / "crops").mkdir(parents=True, exist_ok=True); LAB.mkdir(parents=True, exist_ok=True)
items, skipped = [], {"frame_not_complete": 0, "not_human_confirmed": 0, "too_small": 0, "bad_box": 0}
for f in sorted(glob.glob(str(SRC / "records" / "*.json"))):
    r = json.load(open(f, encoding="utf-8"))
    for o in r["objects"]:
        if o["class_name"] != "plate":
            continue
        if r["annotation_status"] != "complete":
            skipped["frame_not_complete"] += 1; continue
        if not o.get("human_confirmed"):
            skipped["not_human_confirmed"] += 1; continue
        x1, y1, x2, y2 = o["bbox_xyxy"]
        X1, Y1, X2, Y2 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1))), min(r["width"], int(np.ceil(x2))), min(r["height"], int(np.ceil(y2)))
        if X2 <= X1 or Y2 <= Y1:
            skipped["bad_box"] += 1; continue
        if X2 - X1 < MIN_W or Y2 - Y1 < MIN_H:
            skipped["too_small"] += 1; continue
        items.append({"image_id": r["image_id"], "object_id": o["object_id"], "group": r["group_id"], "frame": str(SRC / "frames" / (r["image_id"] + ".jpg")),
                      "box": [X1, Y1, X2, Y2], "w": X2 - X1, "h": Y2 - Y1})
random.Random(SEED).shuffle(items)
tiles = []
for k, it in enumerate(items, 1):
    it["k"] = k
    bgr = cv2.imread(it["frame"], cv2.IMREAD_COLOR); x1, y1, x2, y2 = it["box"]
    crop = bgr[y1:y2, x1:x2]
    cv2.imwrite(str(PRIV / "crops" / f"{k:03d}.png"), crop)
    s = max(1.0, min(130 / crop.shape[0], 310 / crop.shape[1]))
    big = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)  # display only
    cell = np.full((160, 330, 3), 255, np.uint8)
    h2, w2 = min(big.shape[0], 140), min(big.shape[1], 310)
    cell[10:10 + h2, 10:10 + w2] = big[:h2, :w2]
    cv2.putText(cell, f"#{k}", (2, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    tiles.append(cell)
pages = (len(tiles) + PER_PAGE - 1) // PER_PAGE
for pg in range(pages):
    cells = tiles[pg * PER_PAGE:(pg + 1) * PER_PAGE]
    while len(cells) % 2: cells.append(np.full((160, 330, 3), 255, np.uint8))
    cv2.imwrite(str(LAB / f"sheet_{pg + 1:02d}.png"), np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]))
with (PRIV / "key.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["k", "image_id", "object_id", "group", "w", "h", "box", "frame"], extrasaction="ignore"); w.writeheader(); w.writerows(items)
print("crops", len(items), "pages", pages, "skipped", skipped)
import collections
ws = [i["w"] for i in items]
print({t: sum(x < t for x in ws) for t in (20, 30, 45, 70, 100)}, "videos", len({i["group"] for i in items}))
n = len(items)
P = f"""# Nhiệm vụ: đọc chuỗi biển số xe Việt Nam từ ảnh crop (ảnh đường phố, nhiều ảnh nhỏ/mờ/nghiêng)

Thư mục làm việc DUY NHẤT của bạn: `{LAB}`
Không đọc/mở file hay thư mục nào khác ngoài thư mục này (kể cả thư mục cha hoặc cùng cấp). Không tìm đáp án ở nơi khác.

## Dữ liệu
- {pages} ảnh `sheet_01.png` ... `sheet_{pages:02d}.png`, mỗi ảnh 10 ô (2 cột x 5 hàng), nhãn `#k` ở góc dưới trái ô. Tổng {n} ô, k = 1..{n} liên tục (ô trắng ở cuối trang cuối bỏ qua).
- Ảnh phóng to chỉ để hiển thị. Biển có thể một hoặc hai hàng, xe máy hoặc ô tô. Ô có thể chứa vật không phải biển rõ ràng, hoặc biển quá mờ.

## Việc cần làm
Đọc chuỗi biển từng ô, ghi vào `{LAB}\answers.csv` (xử lý đủ {n} ô, theo thứ tự).

## Định dạng (bắt buộc)
CSV UTF-8, 3 cột, dòng đầu đúng: `k,doc_duoc,khong_doc_duoc`
- `doc_duoc`: CHỮ HOA, không dấu cách/chấm/gạch ngang. Ví dụ "36C 285.38" -> 36C28538.
- Ký tự không chắc: ghi `?` đúng vị trí. KHÔNG đoán bừa.
- `khong_doc_duoc`: ghi 1 nếu ô quá mờ/nhỏ không đọc nổi hoặc không phải biển (để trống doc_duoc); ngược lại để trống.
- Đủ {n} dòng.

## Quy tắc
1. Chỉ dựa vào điều nhìn thấy; thà ghi `?` hoặc 1 còn hơn đoán. Kết quả dùng làm nhãn đánh giá.
2. Biển Việt Nam: 2 chữ số tỉnh, 1 chữ cái (đôi khi thêm chữ cái/chữ số, ví dụ 29B1, 59X3, 29MĐ), rồi 4-5 chữ số. Cẩn thận 0/O/D, 1/I, 5/S, 6/G, 8/B, 2/Z.
3. Không dùng OCR bên ngoài hay tra cứu mạng.
4. QUAN TRỌNG: phải xử lý TẤT CẢ các trang từ sheet_01 đến sheet_{pages:02d}; đừng bỏ cuộc hàng loạt khi chưa xem ảnh. Xong thì báo: số ô đọc đầy đủ, số ô có `?`, số ô bỏ cuộc, và các k kém chắc nhất.
"""
(LAB / "PROMPT.md").write_text(P, encoding="utf-8")
