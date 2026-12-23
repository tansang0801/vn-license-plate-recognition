"""Chuyển toàn bộ nhãn YOLO của plate-ocr.v1i.yolov11 thành (ảnh, chuỗi biển số).
Không sửa dữ liệu gốc; chỉ ghi vào thư mục out.
Dùng:  python convert_dataset.py <dataset_dir> <out_dir>
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plate_chars import decode, read_yolo_label  # noqa: E402

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
stats, rows_all = {}, []


def dump(path, rows):
    with open(path, 'w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


for split in ('train', 'valid', 'test'):
    ld = os.path.join(root, split, 'labels')
    rows, c = [], collections.Counter()
    for fn in sorted(os.listdir(ld)):
        if not fn.endswith('.txt'):
            continue
        dets = read_yolo_label(os.path.join(ld, fn))
        r = decode(dets)
        rows.append(dict(split=split, image=f"{split}/images/{fn[:-4]}.jpg", n_det=len(dets), n_lines=r.n_lines,
                         kind=r.kind, raw=r.raw, text=r.text, pretty=r.pretty, valid=int(r.valid),
                         strict=int(r.strict), province_ok=int(r.province_ok), corrections=';'.join(r.corrections)))
        c['n'] += 1
        c['strict'] += r.strict
        c['valid'] += r.valid
        c['prov'] += r.province_ok
        c['corrected'] += bool(r.corrections)
        c[r.kind] += 1
    stats[split] = c
    rows_all += rows
    dump(os.path.join(out, f'{split}.tsv'), rows)
dump(os.path.join(out, 'all.tsv'), rows_all)
# "ảnh<TAB>nhãn" cho OCR biển VN: chỉ mẫu hợp lệ cú pháp VN + mã tỉnh nằm trong danh sách
with open(os.path.join(out, 'ocr_gt_vn.tsv'), 'w', encoding='utf8') as f:
    for r in rows_all:
        if r['strict'] and r['valid'] and r['province_ok']:
            f.write(f"{r['image']}\t{r['text']}\n")
for s, c in stats.items():
    print(f"{s}: n={c['n']} vn_2line={c['vn_2line']} vn_1line={c['vn_1line']} vn_fixed={c['vn_fixed']} foreign={c['foreign']} "
          f"unknown={c['unknown']} reject={c['reject']} | strict={c['strict']} valid={c['valid']} "
          f"valid+tinh={c['prov']} co_sua={c['corrected']}")
