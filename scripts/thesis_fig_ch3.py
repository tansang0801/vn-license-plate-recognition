"""Vẽ 6 sơ đồ Chương 3 (PNG 300 dpi, đúng khổ in, chữ ~8–9 pt, tương thích in đen trắng csGRAY).

Nội dung sơ đồ bám mã D:\\app (chỉ đọc) và vendor/ocr_dbscan_repack_runtime.py; mã PlantUML gốc để đối chiếu nằm
trong các khối <!-- SO-DO --> của docs/tieu-luan/noi-dung/chuong-3.md.
Chạy: D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_ch3.py docs/tieu-luan/hinh
Trục vẽ tính bằng cm và hình chèn đúng bề rộng canvas, nên cỡ chữ trong hình bằng cỡ khi in.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
CM = 1 / 2.54
INK, INK2, EDGE, EDGE2 = "#0b0b0b", "#52514e", "#1F3864", "#B84A1B"
FILL, FILL2, GREY = "#DCE6F2", "#F5D0BC", "#F4F4F2"
plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "text.color": INK,
})


def canvas(w, h):
    fig = plt.figure(figsize=(w * CM, h * CM), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", p)


def box(ax, cx, cy, w, h, text, fc=FILL, fs=8.5, bold=False, ls="-", ha="center", ec=None, lw=0.8, linespacing=1.18):
    if ec is None:
        ec = EDGE2 if fc == FILL2 else EDGE
    if fc == FILL2 and ls == "-":
        ls = (0, (4, 2))
        lw = max(lw, 1.35)
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                lw=lw, ec=ec, fc=fc, ls=ls))
    tx = cx if ha == "center" else cx - w / 2 + 0.15
    ax.text(tx, cy, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=linespacing)


def diamond(ax, cx, cy, w, h, text, fs=8.2):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                         lw=0.8, ec=EDGE, fc="white"))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.12)


def seg(ax, pts, dashed=False, color=EDGE):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=0.8, ls=(0, (4, 2)) if dashed else "-", solid_capstyle="butt")


def arrow(ax, p, q, dashed=False, rad=0.0, color=EDGE):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=color,
                                 linestyle=(0, (4, 2)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def path(ax, pts, dashed=False, color=EDGE):
    """Đường gấp khúc, mũi tên ở đoạn cuối."""
    if len(pts) > 2:
        seg(ax, pts[:-1], dashed, color=color)
    arrow(ax, pts[-2], pts[-1], dashed, color=color)


def label(ax, x, y, text, ha="center", va="bottom", fs=7.8, italic=True, bg=False, pad=0.8):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=INK2, style="italic" if italic else "normal",
            linespacing=1.08, bbox=dict(fc="white", ec="none", pad=pad) if bg else None, zorder=6 if bg else 3)


# ===================================================================== Hình 3.1 — luồng dữ liệu
fig, ax = canvas(16.0, 6.2)
R1, R2 = 4.9, 1.9
box(ax, 1.8, R1, 3.2, 1.25, "Ảnh tĩnh đầu vào\n(JPG / PNG / WebP)", fc=GREY)
box(ax, 5.6, R1, 3.2, 1.25, "Giải mã một lần\nRGB uint8 (H×W×3)")
box(ax, 9.6, R1, 3.6, 1.5, "Tiền xử lý phát hiện\nletterbox 640 / 960 (mức trần)\n(hoặc thêm ô 512, chồng 20%)\nđệm 114, chia 255", fs=7.5)
box(ax, 13.9, R1, 3.6, 1.5, "YOLO11n (D6)\nmột lớp plate, NMS,\nđổi tọa độ về ảnh gốc", fc=FILL2)
box(ax, 13.9, R2, 3.6, 1.3, "Cắt ảnh biển số\ntừ RGB gốc\n(crop_margin = 0)")
box(ax, 9.6, R2, 3.6, 1.3, "CC-DBSCAN repack\n(hoặc giữ ảnh gốc)\n+ ghi/đọc JPEG 95", fc=FILL2)
box(ax, 5.6, R2, 3.2, 1.3, "Tiền xử lý nhận dạng\nfit-pad 64×192, đệm 114\nđưa về [−1; 1]")
box(ax, 1.8, R2, 3.2, 1.3, "PARSeq-Ti (nhánh T4)\nAR + 1 vòng tinh chỉnh\n→ chuỗi biển ≤ 25 ký tự", fc=FILL2)
arrow(ax, (3.4, R1), (4.0, R1)); arrow(ax, (7.2, R1), (7.8, R1)); arrow(ax, (11.4, R1), (12.1, R1))
arrow(ax, (13.9, R1 - 0.75), (13.9, R2 + 0.65)); label(ax, 14.05, 3.15, "khung xyxy", ha="left")
arrow(ax, (12.1, R2), (11.4, R2)); arrow(ax, (7.8, R2), (7.2, R2)); arrow(ax, (4.0, R2), (3.4, R2))
path(ax, [(5.6, R1 - 0.625), (5.6, 3.4), (12.6, 3.4), (12.6, R2 + 0.65)], dashed=True)
label(ax, 9.1, 3.43, "ảnh RGB gốc")
# Chú giải tương phản màu + in đen trắng
LY = 0.42
ax.add_patch(FancyBboxPatch((0.4, LY - 0.16), 0.55, 0.32, boxstyle="round,pad=0,rounding_size=0.06", lw=0.8, ec=EDGE, fc=GREY))
ax.text(1.08, LY, "Dữ liệu vào", ha="left", va="center", fontsize=7.6, color=INK2)
ax.add_patch(FancyBboxPatch((3.0, LY - 0.16), 0.55, 0.32, boxstyle="round,pad=0,rounding_size=0.06", lw=0.8, ec=EDGE, fc=FILL))
ax.text(3.68, LY, "Tiền xử lý / cắt ảnh", ha="left", va="center", fontsize=7.6, color=INK2)
ax.add_patch(FancyBboxPatch((6.6, LY - 0.16), 0.55, 0.32, boxstyle="round,pad=0,rounding_size=0.06", lw=1.35, ec=EDGE2, fc=FILL2, ls=(0, (4, 2))))
ax.text(7.28, LY, "Khâu mô hình / thuật toán chính (viền nét đứt đậm)", ha="left", va="center", fontsize=7.6, color=INK2)
arrow(ax, (13.2, LY), (13.95, LY), dashed=True)
ax.text(14.08, LY, "Ảnh gốc", ha="left", va="center", fontsize=7.6, color=INK2)
save(fig, "h3-1-luong-du-lieu.png")

# ===================================================================== Hình 3.2 — lưu đồ repack / fallback (tinh gọn 12,2 cm)
fig, ax = canvas(16.0, 12.2)
MX, RX = 4.65, 12.65
box(ax, MX, 11.78, 4.6, 0.58, "Ảnh cắt biển số (RGB)", fc=GREY, fs=8.3)
box(ax, MX, 10.76, 8.0, 0.84, "Ảnh xám, làm mờ Gauss 3×3; tạo 4 mặt nạ nhị phân:\nOtsu và ngưỡng thích nghi Gauss, mỗi loại hai phân cực", fs=8.3)
box(ax, MX, 9.60, 8.0, 0.84, "Thành phần 8-liên thông; lọc theo kích thước, biên, lồng nhau;\nchọn tập ứng viên có điểm cao nhất", fs=8.3)
diamond(ax, MX, 8.40, 4.1, 0.92, "Số ứng viên $n < 4$?", fs=8.2)
box(ax, MX, 7.20, 8.0, 0.84, "Bù nghiêng (|góc chuẩn hóa| ≤ 14°); DBSCAN 1-D trên tọa độ $y'$\n($\\varepsilon = 0{,}105$; $\\mathit{minPts} = 2$)", fs=8.2)
diamond(ax, MX, 6.00, 3.7, 0.92, "Đúng 2 cụm?", fs=8.2)
diamond(ax, MX, 4.70, 5.5, 1.14, "$\\geq 5$ thành phần trong 2 cụm\nvà tách dọc $\\geq 0{,}20$?", fs=7.9)
box(ax, MX, 3.55, 8.0, 0.62, "Tạo khung hai dải (lề ngang 4,5%, lề dọc 6,5%)", fs=8.3)
diamond(ax, MX, 2.48, 3.7, 0.92, "Hai dải hợp lệ?", fs=8.2)
box(ax, MX, 1.32, 8.0, 0.78, "Cắt hai dải, đưa về cao 48 px, ghép ngang với\nngăn cách 10 px (repacked_two_row)", fc=FILL2, fs=8.3)
box(ax, 6.4, 0.38, 11.4, 0.60, "Ghi JPEG chất lượng 95 rồi đọc lại → fit-pad 64×192 → PARSeq-Ti", fc=GREY, fs=8.3)
for y0, y1 in ((11.49, 11.18), (10.34, 10.02), (9.18, 8.86), (7.94, 7.62), (6.78, 6.46),
               (5.54, 5.24), (4.16, 3.86), (3.24, 2.94), (2.02, 1.71), (0.93, 0.68)):
    arrow(ax, (MX, y0), (MX, y1))
for (y0, y1), t in (((7.94, 7.62), "Không"), ((5.54, 5.24), "Có"), ((4.16, 3.86), "Có"), ((2.02, 1.71), "Có")):
    label(ax, MX + 0.12, (y0 + y1) / 2, t, ha="left", va="center", fs=7.6)
ax.text(RX, 9.08, "Giữ ảnh gốc (fallback)", ha="center", va="center", fontsize=8.4, fontweight="bold")
outs = [(8.40, 0.62, "too_few_components", MX + 2.05),
        (6.00, 1.12, "1 cụm: single_row_layout\n0 cụm: no_valid_clusters\n> 2 cụm: more_than_two_clusters", MX + 1.85),
        (4.70, 0.88, "insufficient_clustered_chars\ninsufficient_row_separation", MX + 2.75),
        (2.48, 1.12, "invalid_strip_geometry\n(dải cao < 10 px, rộng < 16 px\nhoặc chồng lấn dọc > 25%)", MX + 1.85)]
for (y, h, t, xl), lab in zip(outs, ("Có", "Không", "Không", "Không")):
    box(ax, RX, y, 5.45, h, t, fc="white", fs=8.0, linespacing=1.28)
    arrow(ax, (xl, y), (RX - 2.725, y))
    label(ax, xl + 0.12, y + 0.05, lab, ha="left", fs=7.6)
    seg(ax, [(RX + 2.725, y), (15.72, y)])
seg(ax, [(15.72, 8.40), (15.72, 0.38)])
arrow(ax, (15.72, 0.38), (12.1, 0.38))
save(fig, "h3-2-repack-fallback.png")

# ===================================================================== Hình 3.3 — use case
fig, ax = canvas(15.0, 9.5)
ax.add_patch(Rectangle((3.35, 0.25), 11.35, 9.00, fill=False, lw=0.8, ec=EDGE))
ax.text(3.55, 9.02, "Ứng dụng demo nhận dạng biển số", ha="left", va="top", fontsize=8.5, fontweight="bold")
# tác nhân
ax.add_patch(Circle((1.4, 5.60), 0.28, fill=False, lw=0.9, ec=INK))
seg(ax, [(1.4, 5.32), (1.4, 4.40)]); seg(ax, [(0.95, 5.00), (1.85, 5.00)])
seg(ax, [(1.4, 4.40), (1.0, 3.80)]); seg(ax, [(1.4, 4.40), (1.8, 3.80)])
ax.text(1.4, 3.60, "Người sử dụng", ha="center", va="top", fontsize=8.5)
ucs = ["Chọn chế độ xử lý", "Chọn cách tìm biển và ngưỡng", "Tải ảnh lên (JPG / PNG / WebP)", "Xử lý ảnh",
       "Xem kết quả (ảnh, bảng, crop)", "Tải kết quả (JSON / CSV / PNG)", "Kiểm tra / nạp lại mô hình", "Xem chẩn đoán"]
UX, UW, UH = 6.95, 5.40, 0.78
ys = [8.05 - i * 1.00 for i in range(8)]
for y, t in zip(ys, ucs):
    ax.add_patch(Ellipse((UX, y), UW, UH, lw=0.8, ec=EDGE, fc=FILL))
    ax.text(UX, y, t, ha="center", va="center", fontsize=8.5)
    seg(ax, [(1.95, 4.80), (UX - UW / 2, y)])
yi = dict(zip(range(1, 9), ys))
# Tách hẳn 2 cung «include» từ Xử lý ảnh (UC4): cung ngoài mở rộng vượt qua bên phải nhãn cung trong (0 cắt nét)
for a, b, dy_a, dy_b, t, rad, lx_off, ly_off in (
    (4, 1, -0.14, 0.0, "«include»", 1.45, 2.38, 0.12),
    (4, 3, 0.14, -0.04, "«include»", 0.28, 0.18, 0.22),
    (6, 5, 0.0, 0.0, "«extend»", 0.55, 0.45, -0.04),
):
    p, q = (UX + UW / 2 - (0.05 if dy_a != 0 else 0.0), yi[a] + dy_a), (UX + UW / 2, yi[b] + dy_b)
    arrow(ax, p, q, dashed=True, rad=rad)
    label(ax, UX + UW / 2 + lx_off, (p[1] + q[1]) / 2 + ly_off, t, ha="left", va="center", fs=8.0, bg=False)
save(fig, "h3-3-use-case.png")

# ===================================================================== Hình 3.4 — thành phần (bố cục phẳng, 0 giao cắt, đúng detection_worker -> core/)
fig, ax = canvas(16.0, 10.4)


def package(x0, y0, x1, y1, title, fs=8.0):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ec=EDGE, ls=(0, (4, 2))))
    ax.text(x0 + 0.14, y1 - 0.10, title, ha="left", va="top", fontsize=fs, fontweight="bold")


# Hàng trên: Tiến trình giao diện (.venv-ui)
package(0.2, 7.65, 15.8, 10.25, "Tiến trình giao diện (.venv-ui · không nạp PyTorch)")
box(ax, 2.55, 8.70, 4.35, 1.15, "app.py (Streamlit 1.55.0)\nđọc config.py, app_config.json", fs=8.0, linespacing=1.28)
box(ax, 7.90, 8.70, 5.10, 1.15, "ModelService (pipeline/service.py)\ngiải mã, cắt crop, vẽ kết quả, lưu", fs=8.0, linespacing=1.28)
box(ax, 13.30, 8.70, 4.65, 1.15, "WorkerClient ×2 (pipeline/client.py)\nsubprocess, timeout 180 s", fs=8.0, linespacing=1.28)
arrow(ax, (4.725, 8.70), (5.35, 8.70))
arrow(ax, (10.45, 8.70), (10.975, 8.70))

# Hàng giữa: Detection (trái), models/ (giữa), OCR (phải)
package(1.05, 3.25, 5.75, 6.75, "Tiến trình phát hiện (.venv-detection)", fs=7.6)
box(ax, 3.40, 5.65, 4.30, 0.98, "detection_worker.py\nYOLO11n D6, NMS", fs=8.0, linespacing=1.30)
box(ax, 3.40, 4.10, 4.30, 0.98, "detection_views.py\n640 / 960 / 1280 / chia ảnh", fs=8.0, linespacing=1.30)
arrow(ax, (3.40, 5.16), (3.40, 4.59))

ax.add_patch(Rectangle((6.30, 4.75), 3.40, 1.75, lw=0.8, ec=EDGE, fc=GREY))
ax.text(8.00, 5.625, "models/\ndetection/best.pt (D6)\nocr/best.pt (T4)", ha="center", va="center", fontsize=8.0, linespacing=1.28)

package(10.30, 3.25, 15.80, 6.75, "Tiến trình nhận dạng (.venv-ocr)", fs=7.8)
box(ax, 13.05, 5.65, 5.10, 0.98, "ocr_worker.py\nPARSeq-Ti (nhánh T4), lô 16", fs=8.0, linespacing=1.30)
box(ax, 13.05, 4.10, 5.10, 0.98, "vendor/: repack runtime,\nparseq (commit 1902db04)", fs=8.0, linespacing=1.30)
arrow(ax, (13.05, 5.16), (13.05, 4.59))

# Hàng dưới: core/ và outputs/
package(0.20, 0.20, 11.65, 2.55, "Thư viện lõi (core/)")
for x, t in zip((1.38, 3.65, 5.92, 8.19, 10.46),
                ("checkpoint_\nloader (SHA-256)", "image_ops\n(letterbox, crop)", "ocr_repack\n(JPEG 95)\n(chỉ OCR)",
                 "parseq_model,\ntokenizer\n(chỉ OCR)", "artifacts\n(JSON, CSV)")):
    box(ax, x, 1.12, 2.15, 1.24, t, fs=7.5, linespacing=1.22)

ax.add_patch(Rectangle((12.35, 0.35), 3.45, 2.00, lw=0.8, ec=EDGE, fc=GREY))
ax.text(14.075, 1.35, "outputs/<run_id>/\ndocs/nhat-ky-chay-app.md", ha="center", va="center", fontsize=8.0, linespacing=1.28)

# Kết nối liên tiến trình (0 giao cắt, không đè tiêu đề gói, 100% đúng mã nguồn)
# 1) ModelService -> core/ đi hành lang trái ngoài cùng x=0.40
path(ax, [(6.40, 8.125), (6.40, 7.42), (0.40, 7.42), (0.40, 2.55)])
# 2) WorkerClient x2 -> detection_worker.py (vào cạnh trái, không đè tiêu đề) & ocr_worker.py (x=14.90, sau tiêu đề)
path(ax, [(12.20, 8.125), (12.20, 7.08), (0.76, 7.08), (0.76, 5.65), (1.25, 5.65)])
arrow(ax, (14.90, 8.125), (14.90, 6.14))
label(ax, 7.80, 7.12, "JSON Lines (stdin/stdout)", ha="center", va="bottom", fs=7.6)
label(ax, 14.78, 7.16, "JSON Lines", ha="right", va="center", fs=7.6)
# 3) detection_worker.py -> models/ và ocr_worker.py -> models/ (nét đứt, nạp)
arrow(ax, (5.55, 5.82), (6.30, 5.82), dashed=True)
label(ax, 5.98, 5.88, "nạp", ha="center", va="bottom", fs=7.6, bg=True, pad=0.3)
arrow(ax, (10.50, 5.82), (9.70, 5.82), dashed=True)
label(ax, 10.02, 5.88, "nạp", ha="center", va="bottom", fs=7.6, bg=True, pad=0.3)
# 4) detection_worker.py -> core/ và ocr_worker.py -> core/ (đúng mã nguồn, 0 giao cắt)
path(ax, [(5.55, 5.38), (6.00, 5.38), (6.00, 2.55)])
path(ax, [(10.50, 5.38), (10.00, 5.38), (10.00, 2.55)])
# 5) core/ (artifacts) -> outputs/
arrow(ax, (11.65, 1.12), (12.35, 1.12))
label(ax, 12.00, 1.18, "ghi", ha="center", va="bottom", fs=7.5)
save(fig, "h3-4-component.png")

# ===================================================================== Hình 3.5 — tuần tự
fig, ax = canvas(16.0, 15.0)
LX = {"U": 1.0, "UI": 3.55, "S": 6.40, "D": 9.05, "O": 11.75, "F": 14.70}
heads = {"U": "Người sử dụng", "UI": "app.py\n(giao diện)", "S": "ModelService", "D": "DetectionWorker\n(.venv-detection)",
         "O": "OCRWorker\n(.venv-ocr)", "F": "Hệ thống tệp\n(outputs/, docs/)"}
for k, x in LX.items():
    box(ax, x, 14.42, 2.0 if k not in ("D", "F") else 2.35, 0.94, heads[k], fc=GREY if k == "U" else FILL, fs=7.9)
    seg(ax, [(x, 13.95), (x, 0.30)], dashed=True)


def msg(a, b, y, t, dashed=False):
    xa, xb = LX[a], LX[b]
    arrow(ax, (xa, y), (xb, y), dashed=dashed)
    label(ax, (xa + xb) / 2, y + 0.08, t, italic=False, bg=True, fs=7.7, pad=1.0)


def self_msg(a, y, t):
    x = LX[a]
    seg(ax, [(x, y), (x + 0.42, y), (x + 0.42, y - 0.36)])
    arrow(ax, (x + 0.42, y - 0.36), (x, y - 0.36))
    label(ax, x + 0.50, y - 0.18, t, ha="left", va="center", italic=False, bg=True, fs=7.6, pad=0.8)


msg("U", "UI", 13.22, "chọn chế độ, tải ảnh,\nbấm Xử lý ảnh")
msg("UI", "S", 12.50, "run_images(ảnh,\ntham số)")
msg("S", "F", 11.90, "tạo outputs/<run_id>/; ghi config, environment, source_hashes")
ax.add_patch(Rectangle((4.70, 2.90), 11.15, 8.70, fill=False, lw=0.8, ec=INK2))
ax.add_patch(Rectangle((4.70, 11.20), 0.78, 0.40, lw=0.8, ec=INK2, fc="white"))
ax.text(4.80, 11.40, "loop", ha="left", va="center", fontsize=7.8)
ax.text(4.80, 11.05, "[mỗi ảnh]", ha="left", va="top", fontsize=7.8)
self_msg("S", 11.05, "kiểm tệp,\ngiải mã RGB")
msg("S", "F", 10.10, "lưu source-rgb.npy, original.png")
msg("S", "D", 9.50, "predict (JSON Line)")
self_msg("D", 9.30, "letterbox, D6,\nNMS, đổi tọa độ")
msg("D", "S", 8.32, "khung, crop_xyxy,\nđiểm", dashed=True)
ax.add_patch(Rectangle((4.85, 3.90), 10.85, 4.20, fill=False, lw=0.8, ec=INK2))
ax.add_patch(Rectangle((4.85, 7.70), 0.62, 0.40, lw=0.8, ec=INK2, fc="white"))
ax.text(4.93, 7.90, "alt", ha="left", va="center", fontsize=7.8)
ax.text(4.93, 7.55, "[có khung]", ha="left", va="top", fontsize=7.8)
self_msg("S", 7.55, "cắt crop từ\nRGB gốc")
msg("S", "F", 6.65, "lưu crop-NNN.npy, crop-NNN.png")
msg("S", "O", 6.05, "predict(rgb_paths) (JSON Line)")
self_msg("O", 5.85, "lô 16: repack,\nJPEG 95, T4")
msg("O", "S", 4.95, "chuỗi, điểm, trạng thái gom hàng", dashed=True)
seg(ax, [(4.85, 4.68), (15.70, 4.68)], dashed=True)
ax.text(4.93, 4.60, "[ngược lại]", ha="left", va="top", fontsize=7.8)
self_msg("S", 4.44, "không gọi OCR")
msg("S", "F", 3.35, "lưu overlay.png, result.json; cập nhật results.json")
msg("S", "F", 2.30, "ghi model_status.json, results.csv; nối nhat-ky-chay-app.md")
msg("S", "UI", 1.50, "kết quả lô", dashed=True)
msg("UI", "U", 0.72, "ảnh, bảng, crop,\nnút tải", dashed=True)
save(fig, "h3-5-sequence-pipeline.png")

# ===================================================================== Hình 3.6 — hoạt động (tinh gọn 14,0 cm + nhánh lỗi DetectionWorker)
fig, ax = canvas(15.0, 14.0)
MX = 6.2
ax.add_patch(Circle((MX, 13.71), 0.17, color=INK))
box(ax, MX, 12.92, 6.6, 0.80, "Tạo outputs/<run_id>/;\nghi config, environment, source_hashes", fs=8.3)
diamond(ax, MX, 11.86, 3.4, 0.84, "Còn ảnh?", fs=8.1)
box(ax, MX, 10.84, 5.2, 0.56, "Tạo thư mục image-NNN/", fs=8.3)
diamond(ax, MX, 9.89, 3.8, 0.86, "Ảnh hợp lệ?", fs=8.1)
box(ax, MX, 8.75, 5.2, 0.78, "Giải mã RGB; lưu\nsource-rgb.npy, original.png", fs=8.3)
diamond(ax, MX, 7.67, 4.6, 0.90, "Chế độ OCR ảnh crop?", fs=8.1)
box(ax, MX, 6.62, 5.2, 0.56, "Gọi DetectionWorker theo profile", fs=8.3)
diamond(ax, MX, 5.67, 3.8, 0.86, "Có vùng biển?", fs=8.1)
box(ax, MX, 4.64, 5.2, 0.56, "Cắt crop, lưu crop-NNN.npy/.png", fs=8.3)
diamond(ax, MX, 3.67, 4.6, 0.90, "Chế độ có nhận dạng?", fs=8.1)
box(ax, MX, 2.62, 5.2, 0.56, "Vẽ overlay.png", fs=8.3)
box(ax, MX, 1.84, 5.2, 0.56, "Lưu result.json; cập nhật results.json", fs=8.3)
box(ax, MX, 0.57, 6.6, 0.62, "Ghi model_status.json, results.csv; nối nhật ký", fs=8.3)
for y0, y1 in ((13.54, 13.32), (12.52, 12.28), (11.44, 11.12), (10.56, 10.32), (9.46, 9.14),
               (8.36, 8.12), (7.22, 6.90), (6.34, 6.10), (5.24, 4.92), (4.36, 4.12),
               (3.22, 2.90), (2.34, 2.12)):
    arrow(ax, (MX, y0), (MX, y1))
# Căn giữa theo chiều dọc (va="center") đúng trung điểm từng mũi tên dọc
for (y0, y1), t in (((11.44, 11.12), "Có"), ((9.46, 9.14), "Có"), ((7.22, 6.90), "Không"),
                    ((5.24, 4.92), "Có"), ((3.22, 2.90), "Không")):
    label(ax, MX + 0.14, (y0 + y1) / 2, t, ha="left", va="center", fs=7.8)
# lỗi ảnh hoặc lỗi DetectionWorker -> Ghi trạng thái error -> Lưu result.json
box(ax, 1.60, 6.62, 1.90, 0.72, "Ghi trạng thái\nerror", fc="white", fs=8.0)
path(ax, [(MX - 1.9, 9.89), (1.60, 9.89), (1.60, 6.98)])
label(ax, MX - 2.02, 9.95, "Không", ha="right", fs=7.8)
arrow(ax, (MX - 2.6, 6.62), (2.55, 6.62))
label(ax, 3.075, 6.68, "Lỗi", ha="center", fs=7.8)
path(ax, [(1.60, 6.26), (1.60, 1.84), (MX - 2.6, 1.84)])
# không có khung → bỏ qua
path(ax, [(MX - 1.9, 5.67), (2.50, 5.67), (2.50, 2.62), (MX - 2.6, 2.62)])
label(ax, 2.58, 5.59, "Không: bỏ qua\nnhận dạng", ha="left", va="top", fs=7.6)
# chế độ OCR ảnh crop → một vùng = cả ảnh
box(ax, 11.45, 7.67, 3.30, 0.72, "Một vùng = toàn ảnh", fc="white", fs=8.0)
arrow(ax, (MX + 2.3, 7.67), (9.80, 7.67)); label(ax, 9.15, 7.73, "Có", ha="center", fs=7.8)
path(ax, [(11.45, 7.31), (11.45, 4.64), (MX + 2.6, 4.64)])
# nhận dạng
box(ax, 11.45, 3.67, 3.60, 0.86, "Gọi OCRWorker: chuỗi, điểm\n(lỗi → trạng thái partial)", fc="white", fs=8.0)
arrow(ax, (MX + 2.3, 3.67), (9.65, 3.67)); label(ax, 9.075, 3.73, "Có", ha="center", fs=7.8)
path(ax, [(11.45, 3.24), (11.45, 2.62), (MX + 2.6, 2.62)])
# vòng lặp
path(ax, [(MX, 1.56), (MX, 1.24), (14.05, 1.24), (14.05, 11.86), (MX + 1.7, 11.86)])
# kết thúc
path(ax, [(MX - 1.7, 11.86), (0.35, 11.86), (0.35, 0.57), (MX - 3.3, 0.57)])
label(ax, 0.48, 11.92, "Không", ha="left", fs=7.8)
ax.add_patch(Circle((10.40, 0.57), 0.21, fill=False, lw=0.9, ec=INK)); ax.add_patch(Circle((10.40, 0.57), 0.125, color=INK))
arrow(ax, (MX + 3.3, 0.57), (10.19, 0.57))
save(fig, "h3-6-activity-run.png")
