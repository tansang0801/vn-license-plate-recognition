"""Vẽ các hình Chương 2 (PNG 300 dpi, rộng <= 16 cm, chữ ~9 pt).

Chạy: D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_ch2.py <thu-muc-ra>
Lưu ý: Hình 2.5 (h2-5-review-app.png) chụp riêng từ ứng dụng duyệt ảnh (bản sao tiến độ), không do script này sinh đè.
Ảnh lấy từ dữ liệu nguồn/phiên bản dẫn xuất (chỉ đọc), KHÔNG dùng ảnh test:
- Hình 2.2 (h2-2-near-duplicates.png): cặp near_variant trong VNLP (cả hai ảnh thuộc train) và cặp carlong_0018 (train) / carlong_0019 (valid) của archive9.
- Hình 2.3 (h2-3-source-errors.png): nguồn VNLP D:/TLCN/detection, archive8 và archive9 trong Downloads (ảnh thuộc train hoặc mẫu đã loại/cách ly trong mẫu QA 04/10 và 07/10/2026).
- Hình 2.6 (h2-6-background-crops.png): 8 crop nền BDD100K thuộc phân tập train (nhãn đề xuất, chưa kiểm thủ công; D:/TLCN/hard-cases/bdd100k-background-20261022-v002).
Số liệu của Hình 2.4 chép từ docs/ket-qua-xu-ly-du-lieu-2026-10-05.md, docs/ket-qua-loai-anh-ocr-sau-duyet-2026-10-06.md,
docs/xu-ly-du-lieu-archive9-2026-10-07.md, docs/gop-vnlp-archive9-2026-10-07.md.
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
CM = 1 / 2.54
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8a85"
BBOX_CORE = "#0B5D3F"
INK, INK2, EDGE = "#0b0b0b", "#52514e", "#1F3864"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "text.color": INK,
    "axes.edgecolor": INK2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def vn(n):
    return f"{n:,}".replace(",", ".")


def save(fig, name, tight=True):
    p = OUT / name
    if tight:
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    else:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", p)


def read_rgb(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def box(ax, x, y, w, h, text, fc="#FFFFFF", fs=8.5, bold=False, ec=EDGE, ls="-", lw=0.9):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls,
    ))
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.12,
    )


def arrow(ax, p, q, color=EDGE):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=8, linewidth=0.95, color=color,
        shrinkA=0, shrinkB=0,
    ))


def ortho_arrow(ax, pts, color=EDGE):
    """Vẽ mũi tên gấp khúc trực giao theo chuỗi điểm pts (ít nhất 2 điểm)."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, linewidth=0.95, solid_capstyle="butt", solid_joinstyle="miter")
    arrow(ax, pts[-2], pts[-1], color=color)


def draw_contrast_bbox(ax, x, y, w, h):
    """Vẽ khung viền kép (trắng ngoài + xanh lục đậm trong) bảo toàn tương phản trên cả nền sáng và xám."""
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#FFFFFF", lw=3.0, zorder=4))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=BBOX_CORE, lw=1.5, zorder=5))


# ------------------------------------------------------------------ Hình 2.1: quy trình xử lý dữ liệu (minh họa ảnh thật train/validation)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_fig_ch2_pipeline import draw_fig_2_1  # noqa: E402

draw_fig_2_1(OUT / "h2-1-data-pipeline.png")

# ------------------------------------------------------------------ Hình 2.2: ảnh gần trùng
ID = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
R = Path("D:/TLCN/derived/vnlp-yolo/" + ID)
ms = {r["image_id"]: r for r in csv.DictReader(open(R.parent / (ID + "-split-v1/master_split.csv"), encoding="utf-8"))}


def find(prefix):
    for k in ms:
        if k.startswith(prefix):
            return k
    raise KeyError(prefix)


pairs = [("001f985be0d7", "0d469c883dd9"), ("074289d63ea1", "a1f5cd5f6486")]
rows = []
for a, b in pairs:
    ia, ib = find(a), find(b)
    assert ms[ia]["partition"] == "train" and ms[ib]["partition"] == "train"
    rows.append([read_rgb(R.parent / (ID + "-split-v1/" + ms[i]["image"])) for i in (ia, ib)])
base9 = Path(r"C:/Users/PC/Downloads/archive (9)/vn_license_plate")
rows.append([read_rgb(base9 / "train/images/carlong_0018.png"), read_rgb(base9 / "valid/images/carlong_0019.png")])
labels = [
    "(a) VNLP: hai ảnh cùng một biển (cùng tập train)",
    "(b) VNLP: hai ảnh khác giờ, cùng biển (cùng tập train)",
    "(c) archive9 nguồn: ảnh trái thuộc train, ảnh phải thuộc valid",
]
# Tính tỉ lệ chiều cao chuẩn theo từng cặp ảnh để cả 3 hàng có bề rộng ảnh bằng nhau và tiêu đề thẳng lề trái
h_ratios = [row[0].shape[0] / row[0].shape[1] for row in rows]
fig, axes = plt.subplots(3, 2, figsize=(14 * CM, 12.6 * CM), gridspec_kw={"height_ratios": h_ratios})
for r, (row, lab) in enumerate(zip(rows, labels)):
    for c in range(2):
        a = axes[r, c]
        a.imshow(row[c])
        a.set_xticks([])
        a.set_yticks([])
        a.set_anchor("W")
        for s in a.spines.values():
            s.set_color(INK2)
            s.set_linewidth(0.6)
    axes[r, 0].set_title(lab, loc="left", fontsize=8.5, pad=3)
fig.tight_layout(h_pad=0.8, w_pad=0.4)
save(fig, "h2-2-near-duplicates.png")

# ------------------------------------------------------------------ Hình 2.3: bốn kiểu lỗi nguồn
fig, axes = plt.subplots(1, 4, figsize=(16 * CM, 5.2 * CM), gridspec_kw={"width_ratios": [0.9, 1.45, 0.9, 1.5]})
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.22, wspace=0.08)

im = read_rgb(Path(r"D:/TLCN/detection/one_row/6_3353_1_36C14506_9_134_480_221.jpg"))
ax = axes[0]
ax.imshow(im)
draw_contrast_bbox(ax, 9, 134, 480 - 9, 221 - 134)
ax.set_xticks([]); ax.set_yticks([])

im = read_rgb(Path(r"C:/Users/PC/Downloads/archive (8)/cropped/car_390.jpg"))
ax = axes[1]
ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])

im = read_rgb(Path(r"C:/Users/PC/Downloads/archive (8)/cropped/type3_241.jpg"))
ax = axes[2]
ax.imshow(im, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])

im = read_rgb(Path(r"C:/Users/PC/Downloads/archive (9)/vn_license_plate/valid/images/greenpack_1464.png"))
H, W = im.shape[:2]
cx, cy, bw_n, bh_n = [
    float(v) for v in open(r"C:/Users/PC/Downloads/archive (9)/vn_license_plate/valid/labels/greenpack_1464.txt").read().split()[1:5]
]
x1, y1, x2, y2 = (cx - bw_n / 2) * W, (cy - bh_n / 2) * H, (cx + bw_n / 2) * W, (cy + bh_n / 2) * H
ax = axes[3]
ax.imshow(im)
draw_contrast_bbox(ax, x1, y1, x2 - x1, y2 - y1)
ax.set_xlim(0, W); ax.set_ylim(max(H, y2 + 4), 0); ax.set_xticks([]); ax.set_yticks([])

caps_23 = [
    "(a) VNLP: khung nguồn\ncắt ngang biển đứng dọc",
    "(b) archive8: ảnh đọc 30E-909.55,\nnhãn nguồn BOE90955",
    "(c) archive8: ảnh 9×6 px,\nkhông đọc được ký tự",
    f"(d) archive9: khung vượt đáy ảnh\n($y_2$ = {y2:.0f} px, ảnh cao {H} px)",
]
# Căn thẳng hàng ngang cả 4 nhãn chú thích ở cùng cao độ đáy hình
fig.canvas.draw()
for a, cap in zip(axes, caps_23):
    pos = a.get_position()
    fig.text(pos.x0 + pos.width / 2, 0.17, cap, ha="center", va="top", fontsize=8.4, linespacing=1.15)
save(fig, "h2-3-source-errors.png", tight=False)
print("A063:", W, H, round(y2, 1))

# ------------------------------------------------------------------ Hình 2.4: số ảnh qua các bước (3 bộ nguồn chính)
panels = [
    ("VNLP (phát hiện)", [("Nguồn", 37297), ("Xuất hợp lệ", 37229), ("Train", 29784), ("Validation", 3723), ("Test (khóa)", 3722)]),
    ("archive8 (nhận dạng)", [("Nguồn", 12190), ("Xuất hợp lệ", 10797), ("Sau duyệt, giữ", 10763), ("Train thật", 5211),
                              ("Sinh (không train)", 4252), ("Validation", 646), ("Test (khóa)", 654)]),
    ("archive9 (bổ sung)", [("Nguồn", 5068), ("Kiểm nội dung", 5017), ("Xuất hợp lệ", 4958), ("Train mới", 3966),
                            ("Giữ ngoài", 3808), ("Vào VNLP", 158)]),
]
fig, axes = plt.subplots(1, 3, figsize=(16 * CM, 5.6 * CM))
for ax, (title, data) in zip(axes, panels):
    names = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    cols = [BLUE if n not in ("Test (khóa)", "Giữ ngoài", "Sinh (không train)") else (GRAY if n != "Sinh (không train)" else ORANGE) for n in names]
    bars = ax.barh(names, vals, color=cols, height=0.62)
    for bar, n in zip(bars, names):
        if n == "Sinh (không train)":
            bar.set_hatch("///")
            bar.set_edgecolor("#3B1505")
            bar.set_linewidth(0.6)
    mx = max(vals)
    for i, v in enumerate(vals):
        ax.text(v + mx * 0.02, i, vn(v), va="center", fontsize=8)
    ax.set_xlim(0, mx * 1.32)
    ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
fig.tight_layout(w_pad=1.5)
save(fig, "h2-4-counts.png")

# ------------------------------------------------------------------ Hình 2.6: crop nền BDD100K (8/8 thuộc train, nhãn đề xuất chưa kiểm thủ công)
B = Path("D:/TLCN/hard-cases/bdd100k-background-20261022-v002")
ms_bdd = Path("D:/TLCN/derived/vnlp-bdd-background/20261023-v001/master_split.csv")
bdd_train_ids = set()
for r in csv.DictReader(open(ms_bdd, encoding="utf-8")):
    if r.get("partition") == "train":
        for v in r.values():
            if v and "bdd_extra_" in v:
                bdd_train_ids.add(Path(v).stem)

rows_csv = {r["candidate_id"]: r for r in csv.DictReader(open(B / "DANH-SACH-300.csv", encoding="utf-8-sig"))}
selected_ids = [
    ("bdd_extra_003", "Lưới thông gió táp-lô"),
    ("bdd_extra_008", "Tường lưới và đèn"),
    ("bdd_extra_009", "Tán cây và nhà"),
    ("bdd_extra_200", "Biển chỉ dẫn sân bay"),
    ("bdd_extra_228", "Biển chỉ đường cao tốc"),
    ("bdd_extra_345", "Cây và bầu trời"),
    ("bdd_extra_392", "Mặt tiền nhà và biển báo"),
    ("bdd_extra_409", "Táp-lô và vệt đường"),
]
for cid, _ in selected_ids:
    assert cid in bdd_train_ids, f"{cid} không thuộc phân tập train của BDD100K!"

fig, axes = plt.subplots(2, 4, figsize=(16 * CM, 6.8 * CM))
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.09, hspace=0.28, wspace=0.08)
for a, (cid, _) in zip(axes.ravel(), selected_ids):
    a.imshow(read_rgb(B / "ai-background-300/images" / f"{cid}.png"))
    a.set_xticks([]); a.set_yticks([])

# Căn thẳng hàng ngang chú thích từng hàng
fig.canvas.draw()
for row_i in range(2):
    row_axes = axes[row_i]
    y_base = min(a.get_position().y0 for a in row_axes) - 0.015
    for col_i in range(4):
        idx = row_i * 4 + col_i
        pos = row_axes[col_i].get_position()
        fig.text(pos.x0 + pos.width / 2, y_base, selected_ids[idx][1], ha="center", va="top", fontsize=8.4)
save(fig, "h2-6-background-crops.png", tight=False)
print([(cid, rows_csv[cid]["proposal_kind"]) for cid, _ in selected_ids])
