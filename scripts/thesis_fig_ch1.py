"""Vẽ các hình Chương 1 (PNG 300 dpi, rộng <= 16 cm, chữ ~9 pt).

Chạy (venv có matplotlib + opencv):
  D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_ch1.py <thu-muc-ra> <cluster.json>
cluster.json do scripts/thesis_fig_ch1_clusterdata.py (venv OCR) sinh ra.
Ảnh biển số lấy từ TẬP VALIDATION OCR (archive8), không dùng tập test. Hình 1.3/1.4/1.6/1.8/1.9 là sơ đồ hoặc dữ liệu
tổng hợp, ghi rõ trong chú thích hình. Hình 1.7 chạy đúng mã repack của ứng dụng (D:\\app\\vendor) trên một ảnh thật.
"""
import json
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
CL = json.load(open(sys.argv[2], encoding="utf-8"))
VAL = Path(r"D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd/images/validation")
CM = 1 / 2.54
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
INK, INK2, FILL, FILL2 = "#0b0b0b", "#52514e", "#DCE6F2", "#FBE3D6"
EDGE = "#1F3864"
EDGE2 = "#B84A1B"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "mathtext.fontset": "stix", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": INK, "axes.edgecolor": INK2})


def vn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("saved", p)


def rgb(name):
    im = cv2.imread(str(VAL / name))
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def box(ax, x, y, w, h, text, fc=FILL, fs=9, bold=False, ec=EDGE, lw=0.9, ls="-", style="round,pad=0,rounding_size=0.06"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.1)


def arrow(ax, p, q, color=EDGE, lw=0.9, rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- Hình 1.2: bố cục và độ khó
ONE, TWO = "d227fbb13bb2f462bf17c8d2751adba59ce574bef3959a6260adfc39aba40239.jpg", \
    "ea0f1987d2424346e020f67591f6b41e58505060d302cdb639e5dfd0aa058051.jpg"
SMALL = "6d5c67fc37fe6110ebb5fb045acf32a3ba8d5eec58dc9dd6aababbb6db226bb8.jpg"  # validation 36x19 px (66A12367, too_few_components)
imgs = [(rgb(ONE), "(a) Một hàng"), (rgb(TWO), "(b) Hai hàng"), (rgb(SMALL), "(c) Ảnh cắt nhỏ, ít điểm ảnh")]
fig = plt.figure(figsize=(16 * CM, 3.7 * CM))
gs = fig.add_gridspec(1, 3, width_ratios=[2.05, 0.95, 1.15], wspace=0.10)
for k, (im, t) in enumerate(imgs):
    ax = fig.add_subplot(gs[k])
    ax.imshow(im, interpolation="nearest" if k == 2 else "antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK2); s.set_linewidth(0.6)
    ax.set_xlabel(f"{t}\n{im.shape[1]} × {im.shape[0]} điểm ảnh", fontsize=8.5)
save(fig, "h1-2-plate-layouts.png")

# ---------------------------------------------------------------- Hình 1.3: chia patch 4×8 trên ảnh 64×192
src = rgb(ONE)
H, W = 64, 192
r = min(W / src.shape[1], H / src.shape[0])
nw, nh = round(src.shape[1] * r), round(src.shape[0] * r)
canvas = np.full((H, W, 3), 114, np.uint8)
y0, x0 = (H - nh) // 2, (W - nw) // 2
canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
fig, ax = plt.subplots(figsize=(14 * CM, 5.3 * CM))
ax.imshow(canvas, extent=(0, W, H, 0), interpolation="nearest")
for xx in range(0, W + 1, 8):
    ax.plot([xx, xx], [0, H], color="white", lw=0.35, alpha=0.85)
for yy in range(0, H + 1, 4):
    ax.plot([0, W], [yy, yy], color="white", lw=0.35, alpha=0.85)
# Viền kép đậm (navy ngoài + cam trong) để nổi rõ cả trên bản màu và bản in đen trắng
ax.add_patch(Rectangle((8 * 6, 4 * 7), 8, 4, fill=False, edgecolor=INK, lw=2.3, zorder=5))
ax.add_patch(Rectangle((8 * 6, 4 * 7), 8, 4, fill=False, edgecolor=ORANGE, lw=1.1, zorder=6))
ax.annotate("một mảnh (patch) 4 × 8 điểm ảnh\n→ vectơ 192 chiều", xy=(8 * 6 + 8, 4 * 7 + 2), xytext=(106, 4),
            fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.25), va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=INK, lw=0.9), zorder=7)
ax.set_xlim(0, W); ax.set_ylim(H, 0)
ax.set_xticks([0, 64, 128, 192]); ax.set_yticks([0, 16, 32, 48, 64])
ax.set_xlabel("Chiều rộng 192 điểm ảnh = 24 cột mảnh"); ax.set_ylabel("Chiều cao 64 điểm ảnh\n= 16 hàng mảnh")
save(fig, "h1-3-patch-grid.png")

# ---------------------------------------------------------------- Hình 1.4: sơ đồ YOLO11 (theo yolo11.yaml)
fig, ax = plt.subplots(figsize=(16 * CM, 9.6 * CM))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.6); ax.axis("off")
BH, PITCH, TOP = 0.95, 1.15, 8.4


def ry(r):  # đáy ô ở hàng r
    return TOP - PITCH * r - BH


bb = [("Conv ×2\n(P1/2, P2/4)", 0), ("C3k2", 0), ("Conv + C3k2\n(P3/8)", 1), ("Conv + C3k2\n(P4/16)", 1),
      ("Conv + C3k2\n(P5/32)", 0), ("SPPF", 0), ("C2PSA\n(P5/32)", 1)]
ax.text(1.55, 9.35, "Backbone", ha="center", fontweight="bold")
ax.text(5.75, 9.35, "Neck (top-down)", ha="center", fontweight="bold")
ax.text(9.95, 9.35, "Neck (bottom-up)", ha="center", fontweight="bold")
ax.text(14.1, 9.35, "Head", ha="center", fontweight="bold")
ax.text(1.55, 8.9, "Ảnh vào 640×640×3", ha="center", fontsize=8.5, style="italic", color=INK2)
bx, bw = 0.08, 2.95
for r, (t, tap) in enumerate(bb):
    box(ax, bx, ry(r), bw, BH, t, fc=FILL2 if tap else FILL, fs=8.5,
        ec=EDGE2 if tap else EDGE, lw=1.05 if tap else 0.9, ls="--" if tap else "-")
    if r < 6:
        arrow(ax, (bx + bw / 2, ry(r)), (bx + bw / 2, ry(r + 1) + BH), lw=0.8)
tx, tw = 3.85, 3.85
box(ax, tx, ry(3), tw, BH, "Upsample + Concat(P4)\n+ C3k2", fs=7.8)
box(ax, tx, ry(2), tw, BH, "Upsample + Concat(P3)\n+ C3k2 → P3/8", fs=7.8, fc=FILL2, ec=EDGE2, lw=1.05, ls="--")
arrow(ax, (tx + tw / 2, ry(3) + BH), (tx + tw / 2, ry(2)), lw=0.8)
arrow(ax, (bx + bw, ry(2) + BH / 2), (tx, ry(2) + BH / 2), lw=0.8)
arrow(ax, (bx + bw, ry(3) + BH / 2), (tx, ry(3) + BH / 2), lw=0.8)
arrow(ax, (bx + bw, ry(6) + BH * 0.68), (tx + 0.45, ry(3)), rad=0.18, lw=0.8)
ux, uw = 8.25, 3.55
box(ax, ux, ry(3), uw, BH, "Conv + Concat\n+ C3k2 → P4/16", fs=7.8, fc=FILL2, ec=EDGE2, lw=1.05, ls="--")
box(ax, ux, ry(5), uw, BH, "Conv + Concat(P5)\n+ C3k2 → P5/32", fs=7.8, fc=FILL2, ec=EDGE2, lw=1.05, ls="--")
arrow(ax, (tx + tw, ry(2) + 0.15), (ux + 0.5, ry(3) + BH), lw=0.8)
arrow(ax, (tx + tw, ry(3) + BH / 2), (ux, ry(3) + BH / 2), lw=0.8)
arrow(ax, (ux + uw / 2, ry(3)), (ux + uw / 2, ry(5) + BH), lw=0.8)
arrow(ax, (bx + bw, ry(6) + BH * 0.3), (ux, ry(5) + 0.2), lw=0.8)
hx, hw = 12.3, 3.65
ax.add_patch(FancyBboxPatch((hx, ry(5)), hw, ry(2) + BH - ry(5), boxstyle="round,pad=0,rounding_size=0.06", linewidth=0.9,
                            edgecolor=EDGE, facecolor="#F4F4F2"))
ax.text(hx + hw / 2, ry(2) + BH - 0.35, "Detect", ha="center", fontweight="bold")
ax.text(hx + hw / 2, ry(3) - 0.05, "trên P3, P4, P5;\nmỗi điểm lưới dự đoán\n4 phân phối khoảng\ncách tới cạnh khung\n(DFL) và điểm lớp\n(BCE); không có\nanchor box",
        ha="center", va="center", fontsize=8.0, linespacing=1.12)
for r in (2, 3, 5):
    arrow(ax, ((tx + tw) if r == 2 else (ux + uw), ry(r) + BH / 2), (hx, ry(r) + BH / 2), lw=0.8)
ax.add_patch(Rectangle((0.08, 0.05), 0.34, 0.22, facecolor=FILL2, edgecolor=EDGE2, lw=1.0, linestyle="--"))
ax.text(0.55, 0.16, "= đặc trưng lấy ra hoặc đầu ra gửi vào Detect (viền nét đứt)", fontsize=8.5, va="center", color=INK2)
save(fig, "h1-4-yolo11.png")

# ---------------------------------------------------------------- Hình 1.5: IoU và NMS
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


A, B = (0, 0, 6, 4), (2.2, 1.2, 8.2, 5.2)
fig, axes = plt.subplots(1, 3, figsize=(16 * CM, 4.9 * CM), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
ax = axes[0]
ax.add_patch(Rectangle(A[:2], A[2], A[3], fill=False, edgecolor=BLUE, lw=1.4))
ax.add_patch(Rectangle(B[:2], B[2] - B[0], B[3] - B[1], fill=False, edgecolor=ORANGE, lw=1.4, linestyle="--"))
ax.add_patch(Rectangle((B[0], B[1]), A[2] - B[0], A[3] - B[1], facecolor=GRAY, alpha=0.45, lw=0))
ax.text(0.3, 0.7, "A", color=BLUE, fontweight="bold"); ax.text(7.6, 4.8, "B", color=ORANGE, fontweight="bold")
ax.text(4.1, 2.6, r"$A\cap B$", ha="center", fontsize=9)
ax.set_xlim(-0.3, 8.6); ax.set_ylim(5.6, -0.4); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) IoU\n" + r"$|A\cap B|\,/\,|A\cup B|$ = " + vn(iou(A, B)), fontsize=9, y=-0.22)
b1, b2, b3 = (0.8, 1.2, 5.2, 3.2), (1.0, 1.3, 5.4, 3.3), (7.6, 1.5, 10.8, 3.1)
v12 = iou(b1, b2)
for ax, keep, t in ((axes[1], (True, True, True), "(b) Trước NMS\nIoU(0,91; 0,78) = " + vn(v12) + " > 0,7"),
                    (axes[2], (True, False, True), "(c) Sau NMS (θ = 0,7)\ngiữ khung điểm cao nhất mỗi nhóm")):
    ax.add_patch(Rectangle((1.0, 1.5), 4.0, 1.5, facecolor="#EFEFEA", edgecolor=INK2, lw=0.8))
    ax.text(3.0, 2.25, "29A-814.73", ha="center", va="center", fontsize=7.5)
    ax.add_patch(Rectangle((7.8, 1.7), 2.8, 1.2, facecolor="#EFEFEA", edgecolor=INK2, lw=0.8))
    ax.text(9.2, 2.3, "30F-264.49", ha="center", va="center", fontsize=7)
    for bb_, sc, col, ls_, k in ((b1, 0.91, BLUE, "-", keep[0]), (b2, 0.78, ORANGE, "--", keep[1]), (b3, 0.64, AQUA, "-", keep[2])):
        if k:
            ax.add_patch(Rectangle(bb_[:2], bb_[2] - bb_[0], bb_[3] - bb_[1], fill=False, edgecolor=col, lw=1.4, linestyle=ls_))
            if sc == 0.78:
                ax.text(bb_[2] + 0.15, bb_[3] - 0.1, vn(sc), color=col, fontsize=8.5, fontweight="bold", ha="left")
            else:
                ax.text(bb_[0], bb_[1] - 0.2, vn(sc), color=col, fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 11.2); ax.set_ylim(4.2, 0.4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(t, fontsize=9, y=-0.3)
fig.tight_layout(w_pad=0.6)
save(fig, "h1-5-iou-nms.png")

# ---------------------------------------------------------------- Hình 1.6: PARSeq
fig, ax = plt.subplots(figsize=(16 * CM, 7.6 * CM))
ax.set_xlim(0, 16); ax.set_ylim(0, 7.6); ax.axis("off")
LX, LW = 0.08, 3.15
box(ax, LX, 6.2, LW, 0.95, "Ảnh 64 × 192", fs=8.2)
box(ax, LX, 4.7, LW, 1.0, "Mảnh (patch) 4 × 8\n+ nhúng vị trí", fs=8.0)
box(ax, LX, 2.6, LW, 1.5, "Encoder ViT\n12 lớp\n(không có [CLS])", fs=8.0)
box(ax, LX, 0.9, LW, 1.1, "Bộ nhớ ảnh z\n(384 vectơ)", fs=8.2, fc="#F4F4F2")
for a_, b_ in ((6.2, 5.7), (4.7, 4.1), (2.6, 2.0)):
    arrow(ax, (LX + LW / 2, a_), (LX + LW / 2, b_))
ax.add_patch(FancyBboxPatch((3.9, 0.5), 8.2, 6.6, boxstyle="round,pad=0,rounding_size=0.1", fill=False, edgecolor=EDGE, lw=0.9, linestyle="--"))
ax.text(8.0, 6.75, "Decoder (1 lớp)", ha="center", fontweight="bold")
box(ax, 4.10, 5.0, 3.85, 1.1, "Ngữ cảnh: [B], $y_1\\ldots y_T$\n+ nhúng vị trí", fs=7.9)
box(ax, 8.35, 5.0, 3.5, 1.1, "Truy vấn vị trí\n$p_1\\ldots p_{T+1}$", fs=8.1)
box(ax, 5.1, 3.65, 5.8, 0.95, "Attention ngữ cảnh–vị trí\n(mặt nạ theo thứ tự đọc)", fs=8.3, fc=FILL2, ec=EDGE2, lw=1.05, ls="--")
box(ax, 5.1, 2.3, 5.8, 0.95, "Attention ảnh–vị trí\n(khóa, giá trị lấy từ z)", fs=8.3, fc=FILL2, ec=EDGE2, lw=1.05, ls="--")
box(ax, 5.1, 1.0, 5.8, 0.8, "MLP", fs=8.3)
arrow(ax, (5.9, 5.0), (7.1, 4.6)); arrow(ax, (10.0, 5.0), (8.9, 4.6))
arrow(ax, (8.0, 3.65), (8.0, 3.25)); arrow(ax, (8.0, 2.3), (8.0, 1.8))
arrow(ax, (LX + LW, 1.45), (5.1, 2.75), rad=-0.15)
box(ax, 13.0, 3.1, 2.9, 1.2, "Linear + softmax\n→ $y_1\\ldots y_T$, [E]", fs=8.5, fc=FILL)
arrow(ax, (10.9, 1.4), (13.0, 3.4), rad=0.25)
ax.text(8.0, 0.1, "Huấn luyện: mặt nạ lấy từ M = 6 hoán vị thứ tự đọc dùng chung cho mỗi lô", ha="center", fontsize=8.3, color=INK2)
ax.text(14.45, 2.35, "Suy luận", ha="center", fontsize=8.5, fontweight="bold")
ax.text(14.45, 1.3, "AR: mặt nạ trái→phải\nNAR: không mặt nạ\nTinh chỉnh: mặt nạ cloze", ha="center", fontsize=8.0,
        linespacing=1.15, va="center")
save(fig, "h1-6-parseq.png")

# ---------------------------------------------------------------- Hình 1.7: nhị phân hóa + thành phần liên thông (mã của ứng dụng)
sys.path.insert(0, r"D:/app/vendor")
import ocr_dbscan_repack_runtime as rt  # noqa: E402

bgr = cv2.imread(str(VAL / TWO))
outimg, res = rt.repack_plate_cc_dbscan(bgr)
gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
flag = cv2.THRESH_BINARY_INV if res.polarity.startswith("dark_on_light") else cv2.THRESH_BINARY
_, otsu = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
cols = {0: BLUE, 1: ORANGE, 2: AQUA}
mks = {0: "o", 1: "s", 2: "^"}
fig, axes = plt.subplots(1, 4, figsize=(16 * CM, 4.6 * CM), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); axes[0].set_xlabel("(a) Ảnh cắt\n", fontsize=9)
axes[1].imshow(otsu, cmap="gray"); axes[1].set_xlabel("(b) Nhị phân\n(nhánh Otsu)", fontsize=9)
axes[2].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
for c in res.candidates:
    col = cols.get(c.cluster_id, GRAY)
    ls_ = "--" if c.cluster_id == 1 else "-"
    axes[2].add_patch(Rectangle((c.x, c.y), c.w, c.h, fill=False, edgecolor=col, lw=1.35, linestyle=ls_))
axes[2].set_xlabel("(c) Thành phần\nliên thông", fontsize=9)
for a in axes[:3]:
    a.set_xticks([]); a.set_yticks([])
ax = axes[3]
Hh = bgr.shape[0]
for c in res.candidates:
    ax.scatter(c.cx_norm, c.cy_norm, s=26, marker=mks.get(c.cluster_id, "o"), color=cols.get(c.cluster_id, GRAY), zorder=3)
ax.set_ylim(1.0, 0.0); ax.set_xlim(0, 1)
for m in res.row_mean_cy:
    ax.axhline(m, color=INK2, lw=0.7, ls="--")
ax.set_xlabel("(d) Tâm thành phần\n(x, y chuẩn hóa)", fontsize=9)
ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0,0", "0,5", "1,0"])
ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0,0", "0,5", "1,0"])
ax.grid(True, color="#d9d9d6", lw=0.4)
fig.tight_layout(w_pad=0.5)
save(fig, "h1-7-connected-components.png")
print("repack:", res.status, res.reason, res.polarity, "cands", res.num_candidates, "rows", res.row_counts)

# ---------------------------------------------------------------- Hình 1.8: khái niệm DBSCAN
c = CL["concept"]
P = np.array(c["points"]); lab = np.array(c["labels"]); core = np.array(c["core"])
fig, ax = plt.subplots(figsize=(11 * CM, 4.3 * CM))
for i, p in enumerate(P):
    if lab[i] < 0:
        ax.scatter(*p, marker="x", color=GRAY, s=28, lw=1.2, zorder=3)
    else:
        col = [BLUE, ORANGE, AQUA][lab[i] % 3]
        mk = ["o", "s", "^"][lab[i] % 3]
        if core[i]:
            ax.scatter(*p, s=34, marker=mk, color=col, zorder=3)
        else:
            ax.scatter(*p, s=34, marker=mk, facecolor="white", edgecolor=col, lw=1.3, zorder=3)
k = int(np.argmax(core & (lab == 0)))
ax.add_patch(plt.Circle(P[k], c["eps"], fill=False, edgecolor=INK2, lw=0.9, ls="--"))
ax.annotate("ε", xy=(P[k][0] + c["eps"] * 0.7, P[k][1] - c["eps"] * 0.7), xytext=(P[k][0] + 0.6, P[k][1] - 1.0), fontsize=8.8,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
ax.scatter([], [], s=34, marker="o", color=BLUE, label="điểm lõi (cụm 1)")
ax.scatter([], [], s=34, marker="s", color=ORANGE, label="điểm lõi (cụm 2)")
ax.scatter([], [], s=34, marker="o", facecolor="white", edgecolor=BLUE, lw=1.3, label="điểm biên")
ax.scatter([], [], marker="x", color=GRAY, s=28, lw=1.2, label="nhiễu")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.3, handletextpad=0.3, borderaxespad=0.2)
ax.set_xlim(0, 6.2); ax.set_ylim(4.0, 0.2); ax.set_aspect("equal"); ax.axis("off")
save(fig, "h1-8-dbscan-concept.png")

# ---------------------------------------------------------------- Hình 1.9: K-Means (K=2) và DBSCAN trên tọa độ y
fig, axes = plt.subplots(2, 2, figsize=(14 * CM, 8.4 * CM), sharex=True, sharey=True)
pal = {0: BLUE, 1: ORANGE, 2: AQUA}
for r_, (name, title) in enumerate((("two_row", "Biển hai hàng + một vết nhiễu"), ("one_row", "Biển một hàng + một vết nhiễu"))):
    d = CL["cases"][name]
    x, y = np.array(d["x"]), np.array(d["y"])
    for c_, (key, t) in enumerate((("kmeans", "K-Means (K = 2)"), ("dbscan", "DBSCAN (ε = 0,105; minPts = 2)"))):
        ax = axes[r_, c_]
        for xi, yi, li in zip(x, y, d[key]):
            if li < 0:
                ax.scatter(xi, yi, marker="x", color=GRAY, s=30, lw=1.3)
            else:
                ax.scatter(xi, yi, s=28, marker=mks[li % 3], color=pal[li % 3])
        if key == "kmeans":
            for cy_ in d["kmeans_centers"]:
                ax.axhline(cy_, color=INK2, lw=0.7, ls=":")
        ax.set_title(title.split(" + ")[0] + ": " + t, fontsize=8.5)
        ax.grid(True, color="#e3e3df", lw=0.4)
axes[0, 0].set_ylim(1.0, 0.0); axes[0, 0].set_xlim(0, 1)
axes[0, 0].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0, 0].set_xticklabels(["0,0", "0,2", "0,4", "0,6", "0,8", "1,0"])
axes[0, 0].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
axes[0, 0].set_yticklabels(["0,00", "0,25", "0,50", "0,75", "1,00"])
for a in axes[1]:
    a.set_xlabel("x (chuẩn hóa)")
for a in axes[:, 0]:
    a.set_ylabel("y (chuẩn hóa)")
from matplotlib.lines import Line2D  # noqa: E402
handles = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=BLUE, markersize=5.5, label="Cụm 1"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=ORANGE, markeredgecolor=ORANGE, markersize=5.5, label="Cụm 2"),
    Line2D([0], [0], marker="x", color=GRAY, linestyle="none", markersize=5.5, markeredgewidth=1.3, label="Điểm nhiễu (DBSCAN)"),
    Line2D([0], [0], color=INK2, lw=0.9, ls=":", label="Tâm K-Means"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.6,
           bbox_to_anchor=(0.5, -0.02), columnspacing=1.0, handletextpad=0.35)
fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=0.6, w_pad=0.8)
save(fig, "h1-9-kmeans-vs-dbscan.png")
