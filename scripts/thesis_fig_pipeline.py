"""Vẽ Hình 1.1 — quy trình nhận dạng biển số của đề tài minh họa trên ảnh thực tế (PNG 300 dpi).

Chạy (venv có matplotlib + opencv + ultralytics):
  D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_pipeline.py <out.png>

Ảnh minh họa lấy từ TẬP VALIDATION phát hiện biển số (VNLP, partition=validation):
  0cfd91da8a802f7b332ca3918e975bfc228963a9ee0ee363c590c64208fa4baa.jpg (nhãn chuẩn: 30U9727).
Chạy trực tiếp:
  1) YOLO11n (D:\\app\\models\\detection\\best.pt, lượt D6, imgsz=640 khớp bề rộng ảnh gốc 640×480; ứng dụng mặc định standard1280 cho ảnh đường phố, conf=0,25, IoU=0,7) -> khung [331, 234, 419, 309], điểm 0,86.
  2) Cắt vùng biển (88×75 px) -> CC-DBSCAN repack + nén JPEG mức 95 (D:\\app\\vendor\\ocr_dbscan_repack_runtime.py) -> 2 hàng [3, 4] ghép ngang.
  3) Chuẩn hóa letterbox 64×192 (đệm xám 114, lưới mảnh 4×8) -> PARSeq-Ti (D:\\app\\models\\ocr\\best.pt, nhánh T4, SHA 873e62db…, epoch 8, 1 vòng tinh chỉnh) xác minh giải mã "30U9727" [E] (xác suất từng ký tự >= 0,9990; [E] = 0,9987; kiểm 25/11/2026).
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from ultralytics import YOLO

sys.path.insert(0, r"D:/app/vendor")
import ocr_dbscan_repack_runtime as rt  # noqa: E402

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)

VAL_IMG = Path(
    r"D:/TLCN/derived/vnlp-yolo/"
    r"ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-processing-20261005-v001/"
    r"benchmark_dataset/images/validation/"
    r"0cfd91da8a802f7b332ca3918e975bfc228963a9ee0ee363c590c64208fa4baa.jpg"
)
DET_WEIGHTS = Path(r"D:/app/models/detection/best.pt")
PLATE_TEXT = "30U9727"

# 1. Chạy thật YOLO11n và CC-DBSCAN repack trên ảnh validation
bgr_full = cv2.imread(str(VAL_IMG))
if bgr_full is None:
    raise FileNotFoundError(f"Không đọc được ảnh validation: {VAL_IMG}")
rgb_full = cv2.cvtColor(bgr_full, cv2.COLOR_BGR2RGB)

det = YOLO(str(DET_WEIGHTS))
pred = det.predict(source=bgr_full, imgsz=640, conf=0.25, iou=0.7, verbose=False)[0]
x1, y1, x2, y2 = [int(round(v)) for v in pred.boxes.xyxy[0].tolist()]
det_conf = float(pred.boxes.conf[0].item())

crop_bgr = bgr_full[y1:y2, x1:x2].copy()
crop_rgb = rgb_full[y1:y2, x1:x2].copy()
repacked_bgr, rinfo = rt.repack_plate_cc_dbscan(crop_bgr)
ok, enc = cv2.imencode(".jpg", repacked_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
repacked_jpg_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
repacked_rgb = cv2.cvtColor(repacked_jpg_bgr, cv2.COLOR_BGR2RGB)

# Letterbox 64x192 giống hệt core/image_ops.py của ứng dụng
th, tw = 64, 192
rh, rw = repacked_rgb.shape[:2]
ratio = min(th / rh, tw / rw)
nw, nh = round(rw * ratio), round(rh * ratio)
left = round((tw - nw) / 2.0 - 0.1)
right = round((tw - nw) / 2.0 + 0.1)
top = round((th - nh) / 2.0 - 0.1)
bottom = round((th - nh) / 2.0 + 0.1)
lb_rgb = cv2.copyMakeBorder(
    cv2.resize(repacked_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR),
    top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114),
)

# Cửa sổ phóng quanh đuôi xe cho thẻ Phát hiện (tỉ lệ 4:3 để thấy rõ xe + chữ EVEREST + khung biển)
H_full, W_full = rgb_full.shape[:2]
zx1, zy1, zx2, zy2 = 210, 140, 530, 380
zoom_rgb = rgb_full[zy1:zy2, zx1:zx2].copy()

# 2. Thiết lập bố cục khổ in 16,0 x 6,35 cm (300 dpi, Times New Roman)
CM = 1 / 2.54
W_CM, H_CM = 16.0, 6.35
PAD_X = 0.08
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8.5,
    "text.color": "#0b0b0b",
})

INK = "#0b0b0b"
INK2 = "#4f4e4b"
NAVY = "#1F3864"
FILL_MODEL = "#DCE6F2"
FILL_IO = "#FFFFFF"
BORDER_IO = "#7A7974"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
FILL_EOS = "#FBE3D6"
EDGE_EOS = "#B84A1B"

fig = plt.figure(figsize=(W_CM * CM, H_CM * CM), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_CM)
ax.set_ylim(0, H_CM)
ax.axis("off")

# Tọa độ ngang (cm) của 6 thẻ có chừa lề hai bên PAD_X để không cắt nét viền
usable_w = W_CM - 2 * PAD_X  # 15.84 cm
widths = [2.52, 2.56, 1.90, 2.78, 2.70, 1.83]  # tổng 14.29 cm
gap = (usable_w - sum(widths)) / 5.0  # 0.31 cm
xs = []
cur = PAD_X
for w in widths:
    xs.append(cur)
    cur += w + gap

CARD_Y = 0.62
CARD_H = 4.92
HDR_H = 0.94

cards = [
    ("Ảnh toàn cảnh", f"ảnh tĩnh ({W_full}×{H_full})", False),
    ("Phát hiện biển số", "YOLO11n", True),
    ("Cắt vùng biển", f"ảnh cắt ({x2 - x1}×{y2 - y1})", False),
    ("Tách – ghép hàng", "CC-DBSCAN", True),
    ("Nhận dạng ký tự", "PARSeq-Ti", True),
    ("Chuỗi biển số", "đầu ra", False),
]


def add_img_axes(x_cm, y_cm, w_cm, h_cm, img, border_col="#52514e", lw=0.65, extent=None):
    ih, iw = img.shape[:2]
    box_ratio = w_cm / h_cm
    im_ratio = iw / ih
    if im_ratio >= box_ratio:
        rw_cm = w_cm
        rh_cm = w_cm / im_ratio
    else:
        rh_cm = h_cm
        rw_cm = h_cm * im_ratio
    ox = x_cm + (w_cm - rw_cm) / 2
    oy = y_cm + (h_cm - rh_cm) / 2
    iax = fig.add_axes([ox / W_CM, oy / H_CM, rw_cm / W_CM, rh_cm / H_CM])
    iax.imshow(img, extent=extent, interpolation="antialiased" if iw > 120 else "bicubic")
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_color(border_col)
        sp.set_linewidth(lw)
    return iax, (ox, oy, rw_cm, rh_cm)


def draw_bracket(x_start, x_end, y_base, label):
    ym = y_base + 0.13
    ax.plot([x_start + 0.06, x_start + 0.06, x_end - 0.06, x_end - 0.06],
            [y_base, ym, ym, y_base], color=NAVY, lw=0.85)
    ax.text((x_start + x_end) / 2, ym + 0.06, label, ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=NAVY)


top_br = CARD_Y + CARD_H + 0.10
ax.text(xs[0] + widths[0] / 2, top_br + 0.19, "Đầu vào", ha="center", va="bottom",
        fontsize=8.0, style="italic", color=INK2)
draw_bracket(xs[1], xs[1] + widths[1], top_br, "Giai đoạn 1: Phát hiện")
draw_bracket(xs[2], xs[4] + widths[4], top_br, "Giai đoạn 2: Tách – ghép hàng và nhận dạng chuỗi")
ax.text(xs[5] + widths[5] / 2, top_br + 0.19, "Đầu ra", ha="center", va="bottom",
        fontsize=8.0, style="italic", color=INK2)

# Vẽ khung 6 thẻ và mũi tên nối giữa các thẻ
for i, ((title, sub, is_model), x, w) in enumerate(zip(cards, xs, widths)):
    ax.add_patch(FancyBboxPatch(
        (x, CARD_Y), w, CARD_H,
        boxstyle="round,pad=0,rounding_size=0.10",
        linewidth=1.15 if is_model else 0.85,
        edgecolor=NAVY if is_model else BORDER_IO,
        facecolor=FILL_MODEL if is_model else FILL_IO,
        linestyle="-" if is_model else "--",
    ))
    sep_y = CARD_Y + CARD_H - HDR_H
    ax.plot([x + 0.10, x + w - 0.10], [sep_y, sep_y],
            color=NAVY if is_model else "#C5C4BE", lw=0.55, alpha=0.7)
    ax.text(x + w / 2, CARD_Y + CARD_H - 0.32, title,
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
    ax.text(x + w / 2, CARD_Y + CARD_H - 0.71, sub,
            ha="center", va="center", fontsize=7.5, style="italic",
            color=NAVY if is_model else INK2)
    if i < len(cards) - 1:
        y_arr = CARD_Y + (CARD_H - HDR_H) / 2 + 0.12
        ax.add_patch(FancyArrowPatch(
            (x + w + 0.03, y_arr), (xs[i + 1] - 0.03, y_arr),
            arrowstyle="-|>", mutation_scale=8.5, linewidth=1.15, color=NAVY,
            shrinkA=0, shrinkB=0,
        ))

body_top = CARD_Y + CARD_H - HDR_H - 0.12
body_bot = CARD_Y + 0.12
body_h = body_top - body_bot

# --- Thẻ 1: Ảnh toàn cảnh ---
add_img_axes(xs[0] + 0.13, body_bot + 0.78, widths[0] - 0.26, body_h - 0.88, rgb_full)
ax.text(xs[0] + widths[0] / 2, CARD_Y + 0.43, "Ảnh phương tiện\n(tập validation)",
        ha="center", va="center", fontsize=7.3, color=INK2, linespacing=1.15)

# --- Thẻ 2: Phát hiện biển số (YOLO11n) ---
iax2, _ = add_img_axes(xs[1] + 0.13, body_bot + 0.78, widths[1] - 0.26, body_h - 0.88, zoom_rgb, border_col=NAVY, lw=0.75)
bx1, by1, bx2, by2 = x1 - zx1, y1 - zy1, x2 - zx1, y2 - zy1
iax2.add_patch(Rectangle((bx1, by1), bx2 - bx1, by2 - by1, fill=False, edgecolor=ORANGE, lw=1.6))
conf_vn = f"{det_conf:.2f}".replace(".", ",")
iax2.text(bx1, max(18, by1 - 6), f"biển số {conf_vn}", color="white", fontsize=6.8, fontweight="bold",
          va="bottom", ha="left",
          bbox=dict(boxstyle="round,pad=0.15", fc=ORANGE, ec="none"))
ax.text(xs[1] + widths[1] / 2, CARD_Y + 0.43, f"Khung dự đoán\n(điểm tin cậy {conf_vn})",
        ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.15)

# --- Thẻ 3: Cắt vùng biển ---
add_img_axes(xs[2] + 0.15, body_bot + 0.82, widths[2] - 0.30, body_h - 1.00, crop_rgb)
ax.text(xs[2] + widths[2] / 2, CARD_Y + 0.43, "Biển hai hàng\n30U / 9727",
        ha="center", va="center", fontsize=7.3, color=INK2, linespacing=1.15)

# --- Thẻ 4: Tách – ghép hàng (CC-DBSCAN) ---
iax4a, (_, oy4a, _, _) = add_img_axes(xs[3] + 0.24, body_bot + 1.70, widths[3] - 0.48, 1.92, crop_rgb, border_col=NAVY)
for c in rinfo.candidates:
    col = BLUE if c.cluster_id == 0 else ORANGE
    ls_ = "-" if c.cluster_id == 0 else "--"
    iax4a.add_patch(Rectangle((c.x, c.y), c.w, c.h, fill=False, edgecolor=col, lw=1.15, linestyle=ls_))

mid4_x = xs[3] + widths[3] / 2
arr4_x = xs[3] + 0.48
ax.add_patch(FancyArrowPatch(
    (arr4_x, oy4a - 0.06), (arr4_x, oy4a - 0.44),
    arrowstyle="-|>", mutation_scale=6.8, linewidth=0.9, color=NAVY, shrinkA=0, shrinkB=0,
))
ax.text(arr4_x + 0.16, oy4a - 0.25, "ghép 2 cụm hàng", ha="left", va="center", fontsize=7.1, color=NAVY)

add_img_axes(xs[3] + 0.15, body_bot + 0.38, widths[3] - 0.30, 0.86, repacked_rgb, border_col=NAVY)
ax.text(mid4_x, CARD_Y + 0.26, "Ảnh một hàng (JPEG 95)",
        ha="center", va="center", fontsize=7.2, color=INK)

# --- Thẻ 5: Nhận dạng ký tự (PARSeq-Ti) ---
iax5a, (_, oy5a, _, _) = add_img_axes(
    xs[4] + 0.13, body_bot + 2.38, widths[4] - 0.26, 1.10, lb_rgb, border_col=NAVY, extent=(0, tw, th, 0)
)
for xx in range(0, tw + 1, 8):
    iax5a.plot([xx, xx], [0, th], color="white", lw=0.22, alpha=0.65)
for yy in range(0, th + 1, 4):
    iax5a.plot([0, tw], [yy, yy], color="white", lw=0.18, alpha=0.50)
iax5a.set_xlim(0, tw)
iax5a.set_ylim(th, 0)

mid5_x = xs[4] + widths[4] / 2
ax.text(mid5_x, oy5a - 0.19, "Đệm 64×192 (lưới 4×8)",
        ha="center", va="center", fontsize=6.8, color=INK2)

arr5_x = xs[4] + 0.36
ax.add_patch(FancyArrowPatch(
    (arr5_x, oy5a - 0.36), (arr5_x, oy5a - 0.78),
    arrowstyle="-|>", mutation_scale=6.8, linewidth=0.9, color=NAVY, shrinkA=0, shrinkB=0,
))
ax.text(arr5_x + 0.14, oy5a - 0.57, "giải mã + tinh chỉnh",
        ha="left", va="center", fontsize=6.9, color=NAVY)

# Dãy ô token giải mã: 3 0 U 9 7 2 7 [E] (ô [E] rộng hơn để không chật chữ)
char_tokens = list(PLATE_TEXT)
tok_area_w = widths[4] - 0.22
eos_w = 0.42
char_w = (tok_area_w - eos_w) / len(char_tokens)
tx = xs[4] + 0.11
ty0 = body_bot + 0.56
th_i = 0.50
for tk in char_tokens:
    ax.add_patch(FancyBboxPatch(
        (tx + 0.012, ty0), char_w - 0.024, th_i,
        boxstyle="round,pad=0,rounding_size=0.04",
        linewidth=0.75, edgecolor=NAVY, facecolor="#FFFFFF",
    ))
    ax.text(tx + char_w / 2, ty0 + th_i / 2, tk,
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    tx += char_w

ax.add_patch(FancyBboxPatch(
    (tx + 0.015, ty0), eos_w - 0.02, th_i,
    boxstyle="round,pad=0,rounding_size=0.04",
    linewidth=0.8, edgecolor=EDGE_EOS, facecolor=FILL_EOS, linestyle="--",
))
ax.text(tx + eos_w / 2 + 0.005, ty0 + th_i / 2, "[E]",
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=EDGE_EOS)

ax.text(mid5_x, CARD_Y + 0.26, "Chuỗi token ký tự",
        ha="center", va="center", fontsize=7.2, color=INK)

# --- Thẻ 6: Chuỗi biển số đầu ra ---
mid6_x = xs[5] + widths[5] / 2
pl_w = widths[5] - 0.26
pl_h = 1.02
pl_x = xs[5] + 0.13
pl_y = body_bot + 1.56
ax.add_patch(FancyBboxPatch(
    (pl_x, pl_y), pl_w, pl_h,
    boxstyle="round,pad=0,rounding_size=0.08",
    linewidth=1.2, edgecolor=INK, facecolor="#F9F9F6",
))
ax.add_patch(FancyBboxPatch(
    (pl_x + 0.06, pl_y + 0.06), pl_w - 0.12, pl_h - 0.12,
    boxstyle="round,pad=0,rounding_size=0.05",
    linewidth=0.55, edgecolor=INK2, facecolor="#FFFFFF",
))
ax.text(mid6_x, pl_y + pl_h / 2, PLATE_TEXT,
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=INK)
ax.text(mid6_x, CARD_Y + 0.56, "7 ký tự\n(khớp nhãn thật)",
        ha="center", va="center", fontsize=7.2, color=INK2, linespacing=1.15)

# Chú giải đáy hình (phân biệt rõ cả khi in đen trắng)
leg_y = 0.14
ax.add_patch(FancyBboxPatch((0.20, leg_y), 0.42, 0.24, boxstyle="round,pad=0,rounding_size=0.04",
                            linewidth=1.1, edgecolor=NAVY, facecolor=FILL_MODEL))
ax.text(0.72, leg_y + 0.12, "= bước có mô hình / thuật toán do đề tài huấn luyện hoặc cài đặt (viền liền đậm)",
        va="center", fontsize=7.5, color=INK2)

ax.add_patch(FancyBboxPatch((10.05, leg_y), 0.42, 0.24, boxstyle="round,pad=0,rounding_size=0.04",
                            linewidth=0.85, edgecolor=BORDER_IO, facecolor=FILL_IO, linestyle="--"))
ax.text(10.57, leg_y + 0.12, "= dữ liệu vào / trung gian / đầu ra (viền nét đứt)",
        va="center", fontsize=7.5, color=INK2)

fig.savefig(out, dpi=300, facecolor="white")
plt.close(fig)
print("saved", out)
