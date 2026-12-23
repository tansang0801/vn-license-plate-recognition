"""Hình 2.1 (bản vẽ lại 21/12/2026): quy trình xử lý dữ liệu, 4 bước chính, chữ ít. 16,0 x 7,75 cm, 300 dpi.
Chạy: D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_ch2_flow.py <out.png>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

CM = 1 / 2.54
INK, NAVY, EDGE2 = "#0b0b0b", "#1F3864", "#B84A1B"
FILL, FILL2, GREY = "#DCE6F2", "#FBE3D6", "#F4F4F2"
plt.rcParams.update({"font.family": "Times New Roman", "text.color": INK})
W, H = 16.0, 7.75
fig = plt.figure(figsize=(W * CM, H * CM), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def rbox(x, y, w, h, fc, ec=NAVY, lw=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", fc=fc, ec=ec, lw=lw, ls=ls))

def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.2, color=NAVY, shrinkA=0, shrinkB=0))

TOP, BOT = 6.55, 2.55
OLD = mpimg.imread(Path(__file__).resolve().parent.parent / "docs/tieu-luan/hinh/h2-1-data-pipeline.png")

def photo(box, x, y, w, border="#555555"):
    """Dán ảnh mẫu (cắt từ ảnh thật của bản Hình 2.1 cũ): box=(x0,y0,x1,y1) px; (x,y)=góc trái-trên (cm); w=rộng (cm)."""
    x0, y0, x1, y1 = box
    im = OLD[y0:y1, x0:x1]
    h = w * (y1 - y0) / (x1 - x0)
    ax.imshow(im, extent=(x, x + w, y - h, y), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((x, y - h), w, h, fill=False, ec=border, lw=0.7, zorder=4))
    return h
ax.text(8.0, 7.42, "Quy trình xử lý ba bộ nguồn chính (mục 2.2–2.5; nguồn bổ sung ở mục 2.6)",
        ha="center", va="center", fontsize=10, fontweight="bold", color=NAVY)

# nguồn
x = 0.25; w0 = 2.75
rbox(x, BOT, w0, TOP - BOT, "white", ec="#555555", lw=1.2, ls=(0, (4, 2)))
ax.text(x + w0 / 2, TOP - 0.30, "Ba bộ nguồn chính", ha="center", va="center", fontsize=8.6, fontweight="bold")
for i, (n, c, d) in enumerate((("VNLP", "37.297 ảnh", "phát hiện"), ("archive8", "12.190 ảnh", "nhận dạng"), ("archive9", "5.076 ảnh", "bổ sung"))):
    y = TOP - 1.05 - i * 0.74
    th = photo(((22,220,148,312),(26,350,144,445),(22,484,148,578))[i], x + 0.15, y + 0.36, 0.95)
    ax.text(x + 1.2, y + 0.08, n, ha="left", va="center", fontsize=9.5, fontweight="bold")
    ax.text(x + 1.2, y - 0.30, c, ha="left", va="center", fontsize=8.5)
ax.text(x + w0 / 2, BOT + 0.42, "Chỉ đọc,\nkhông sửa gốc", ha="center", va="center", fontsize=8.2, linespacing=1.15)

steps = [
    ("1. Kiểm tra nguồn", "mục 2.2", "Kiểm định dạng,\nnhãn và mã băm\nSHA-256"),
    ("2. Làm sạch", "mục 2.3.1", "Chuẩn hóa nhãn;\ngom nhóm ảnh trùng;\nloại ảnh lỗi"),
    ("3. Chia theo nhóm", "mục 2.3.2", None),
    ("4. Xuất phiên bản", "mục 2.3.1, 2.7", "Hồ sơ + SHA-256;\n0 ảnh test trong\ngói huấn luyện"),
]
sw, gap = 2.85, 0.33
xs = []
cx = x + w0 + gap
for k, (t, m, body) in enumerate(steps):
    xs.append(cx)
    rbox(cx, BOT, sw, TOP - BOT, FILL)
    ax.text(cx + sw / 2, TOP - 0.32, t, ha="center", va="center", fontsize=8.9, fontweight="bold")
    ax.text(cx + sw / 2, TOP - 0.74, m, ha="center", va="center", fontsize=8.5, color=NAVY)
    ax.plot([cx + 0.18, cx + sw - 0.18], [TOP - 1.0, TOP - 1.0], color=NAVY, lw=0.6)
    if k == 0:
        photo((355,203,590,380), cx + (sw - 1.4) / 2, TOP - 1.2, 1.4)
    if k == 1:
        photo((985,210,1260,320), cx + (sw - 2.35) / 2, TOP - 1.2, 2.35)
    if body:
        ax.text(cx + sw / 2, (BOT + 0.85) if k != 3 else (BOT + 1.55), body, ha="center", va="center", fontsize=8.6, linespacing=1.25)
    arrow(cx - gap + 0.03, cx - 0.03, (TOP + BOT) / 2)
    cx += sw + gap
# bước 3: ba tập
x3 = xs[2]
for j, (txt, fc, ec, ls, bold) in enumerate((("Train 80%", NAVY, NAVY, "-", True), ("Validation 10%", "white", NAVY, "-", False), ("Test 10% (khóa)", FILL2, EDGE2, (0, (4, 2)), False))):
    yy = TOP - 1.55 - j * 0.68
    ax.add_patch(FancyBboxPatch((x3 + 0.2, yy - 0.26), sw - 0.4, 0.52, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.1, ls=ls))
    ax.text(x3 + sw / 2, yy, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="white" if fc == NAVY else INK)
ax.text(x3 + sw / 2, BOT + 0.38, "Giao nhóm = 0", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)

# hai khối kiểm soát phía dưới
def ctrl(xa, xb, title, body, up_x):
    rbox(xa, 0.18, xb - xa, 1.55, FILL2, ec=EDGE2, lw=1.3, ls=(0, (4, 2)))
    ax.text((xa + xb) / 2, 1.43, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#8C3810")
    ax.text((xa + xb) / 2, 0.80, body, ha="center", va="center", fontsize=8.5, linespacing=1.25)
    for ux in up_x:
        ax.add_patch(FancyArrowPatch((ux, 1.73), (ux, BOT - 0.02), arrowstyle="-|>", mutation_scale=9, lw=1.2, color="#8C3810", shrinkA=0, shrinkB=0))
ctrl(xs[0], xs[1] + sw, "Duyệt nhãn bằng ứng dụng (mục 2.4)",
     "Nhãn đề xuất, chưa kiểm thủ công,\nđược tách riêng khỏi nhãn đã xác nhận", [xs[0] + sw / 2, xs[1] + sw / 2])
ctrl(xs[2], xs[3] + sw, "Tập test khóa từ đầu (mục 2.3.2)",
     "Không đọc khi phát triển; chỉ mở\nđúng một lần sau khi chốt mô hình", [xs[2] + sw / 2, xs[3] + sw / 2])
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300, facecolor="white"); print("saved", out)


