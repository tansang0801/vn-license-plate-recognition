"""Vẽ các hình Chương 4 (PNG 300 dpi, khổ in <= 16 cm, chữ ~9 pt).

Số liệu chép từ nhật ký thực nghiệm (nguồn ghi cạnh từng khối); D1 đọc CSV gốc.
Chạy: D:\\app\\.venv-detection\\Scripts\\python.exe -I scripts/thesis_fig_ch4.py <thu-muc-ra>
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

# Bảng màu đã kiểm bằng validate_palette.js (light): xanh, cam, xanh ngọc.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d9d6"
CM = 1 / 2.54

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "hatch.linewidth": 0.6,
})


def vn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def save(fig, name):
    from matplotlib.ticker import FuncFormatter
    for a in fig.axes:
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: (f"{v:g}").replace(".", ",")))
    p = OUT / name
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("saved", p)


# H4.1 — chỉ số detection D1–D6 (nhật ký: DET-TRAIN đến STREET-FT-002; runs.csv)
# Tách D1 (YOLO11s, bộ đo riêng) khỏi chuỗi nối D2–D6 (YOLO11n, Ultralytics).
runs = ["D1", "D2", "D3", "D4", "D5", "D6"]
map95 = [84.74, 84.83, 85.40, 85.15, 85.27, 85.04]
map50 = [99.50, 99.50, 99.48, 99.47, 99.50, 99.45]
fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.4 * CM))
for ax, vals, title, lo, hi in [
    (axes[0], map95, "mAP50–95 (%)", 84.4, 85.75),
    (axes[1], map50, "mAP50 (%)", 99.0, 100.0),
]:
    ax.axvline(0.5, color=GRID, linewidth=0.9, linestyle="--", zorder=1)
    ax.plot([0], [vals[0]], color=C2, linestyle="None", marker="D", markersize=6.0,
            markerfacecolor="white", markeredgewidth=1.7, zorder=4,
            label="D1: YOLO11s (bộ đo riêng)")
    ax.plot(range(1, len(runs)), vals[1:], color=C1, linewidth=2.0, marker="o",
            markersize=5.5, zorder=3, label="D2–D6: YOLO11n (Ultralytics)")
    best = max(range(len(runs)), key=lambda i: vals[i]) if ax is axes[0] else None
    for i, v in enumerate(vals):
        if ax is axes[0]:
            off = {0: (0, 8), 1: (0, -13), 2: (0, 7), 3: (0, -13), 4: (0, 7), 5: (0, -13)}[i]
        else:
            off = (0, 8) if i % 2 == 0 else (0, -13)
        ax.annotate(vn(v), (i, v), textcoords="offset points", xytext=off,
                    ha="center", fontsize=8.0, fontweight="bold" if i == best else "normal")
    ax.set_xticks(range(len(runs)), runs)
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.5, 5.5)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
axes[1].text(3.0, 99.14, "bão hòa ≈ 99,5% ở mọi lượt", ha="center", color=INK2, fontsize=8.5, style="italic")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
fig.text(0.5, 0.01, "Trục tung không bắt đầu từ 0; mỗi lượt một seed.",
         ha="center", va="bottom", color=INK2, fontsize=8.0, style="italic")
fig.tight_layout(rect=(0, 0.07, 1, 0.90), w_pad=2.2)
save(fig, "h4-1-detection-map.png")

# H4.2 — lịch sử D1 từ CSV trích notebook
with open(ROOT / "artifacts/colab-experiments/DET-TRAIN-20261007-001/metrics-from-notebook.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
ep = [int(r["epoch"]) for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 5.6 * CM))
ax = axes[0]
ax.plot(ep, [float(r["map50_95"]) * 100 for r in rows], color=C1, linewidth=2)
ax.set_title("mAP50–95 validation (%)", loc="left", fontweight="bold")
ax2 = axes[1]
ax2.plot(ep, [float(r["train_box"]) for r in rows], color=C1, linewidth=2.0, linestyle="-",
         marker="o", markevery=3, markersize=4.0, label="Box loss – train")
ax2.plot(ep, [float(r["val_box"]) for r in rows], color=C2, linewidth=2.0, linestyle="--",
         marker="s", markevery=3, markersize=4.0, markerfacecolor="white", markeredgewidth=1.0,
         label="Box loss – validation")
ax2.set_title("Box loss", loc="left", fontweight="bold")
ax2.legend(frameon=False, loc="upper right")
for a in axes:
    a.axvline(12, color=INK2, linewidth=0.9, linestyle=":")
    a.set_xlabel("Epoch")
    a.set_xlim(0.5, 27.5)
    a.grid(axis="x", visible=False)
ymin, ymax = axes[0].get_ylim()
axes[0].text(12.4, ymin + 0.08 * (ymax - ymin), "epoch tốt nhất: 12", color=INK2, fontsize=8.5)
fig.tight_layout(w_pad=2.5)
save(fig, "h4-2-d1-history.png")

# H4.3 — nhận nhầm trên 109 ảnh nền (đo đồng chuẩn D3/D5/D6: artifacts/thesis-stats-20261215/bdd109_per_image.csv)
th = ["0,25", "0,40", "0,50"]
d3, d5, d6 = [78, 53, 40], [3, 2, 2], [2, 1, 1]
fig, ax = plt.subplots(figsize=(15 * CM, 5.8 * CM))
x = range(3)
w = 0.25
for k, (vals, col, hat, lab) in enumerate([
    (d3, C1, "", "D3 (trước tinh chỉnh)"),
    (d5, C2, "///", "D5 (tinh chỉnh ảnh nền)"),
    (d6, C3, "xxx", "D6 (tinh chỉnh đường phố)"),
]):
    pos = [i + (k - 1) * (w + 0.02) for i in x]
    bars = ax.bar(pos, vals, w, color=col, edgecolor=INK, linewidth=0.5, hatch=hat, label=lab)
    for b in bars:
        ax.annotate(str(int(b.get_height())), (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 2.5), ha="center", fontsize=8.5)
ax.set_xticks(list(x), [f"conf ≥ {t}" for t in th])
ax.set_ylabel("Số khung nhận nhầm")
ax.set_ylim(0, 88)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right")
save(fig, "h4-3-background-fp.png")

# H4.4 — các mô hình OCR (nhật ký 02–03/11)
names = ["M0", "M2\nzero-shot", "M2", "A", "B", "C", "F", "T1", "T4"]
exact = [514, 478, 526, 523, 523, 518, 523, 530, 530]
edit = [343, None, 345, 332, 336, 336, 333, 319, 310]
fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.0 * CM))
ax = axes[0]
ax.scatter(range(9), exact, color=C1, s=36, zorder=3)
for i, v in enumerate(exact):
    ax.annotate(str(v), (i, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5,
                fontweight="bold" if names[i] in ("T1", "T4") else "normal")
ax.set_xticks(range(9), names)
ax.set_ylim(470, 540)
ax.set_title("Số biển đọc đúng / 646", loc="left", fontweight="bold")
ax = axes[1]
idx = [i for i, v in enumerate(edit) if v is not None]
ax.scatter(idx, [edit[i] for i in idx], color=C2, s=36, zorder=3)
for i in idx:
    ax.annotate(str(edit[i]), (i, edit[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5,
                fontweight="bold" if names[i] == "T4" else "normal")
ax.set_xticks(range(9), names)
ax.set_ylim(300, 354)
ax.set_title("Tổng lỗi ký tự / 5.254 (thấp hơn là tốt)", loc="left", fontweight="bold")
ax.text(1, 306, "không ghi", ha="center", color=INK2, fontsize=8, style="italic")
for a in axes:
    a.grid(axis="x", visible=False)
fig.tight_layout(w_pad=2.5)
save(fig, "h4-4-ocr-runs.png")

# H4.5 — độ chính xác theo nhóm repack (paired_predictions 003 + predictions F)
groups = ["Đã ghép hai hàng\n(235 ảnh)", "Nhận là một hàng\n(211 ảnh)", "Quá ít thành phần\n(152 ảnh)", "Lý do fallback khác\n(48 ảnh)"]
n = [235, 211, 152, 48]
m0, m2, f = [213, 184, 81, 36], [219, 190, 80, 37], [219, 188, 80, 36]
fig, ax = plt.subplots(figsize=(16 * CM, 6.6 * CM))
w = 0.26
for k, (vals, col, hat, lab) in enumerate([
    (m0, C1, "", "M0"),
    (m2, C2, "///", "M2"),
    (f, C3, "xxx", "F"),
]):
    pos = [i + (k - 1) * (w + 0.02) for i in range(4)]
    pct = [v / t * 100 for v, t in zip(vals, n)]
    bars = ax.bar(pos, pct, w, color=col, edgecolor=INK, linewidth=0.5, hatch=hat, label=lab)
    for b, p in zip(bars, pct):
        ax.annotate(vn(p, 1), (b.get_x() + b.get_width() / 2, p), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=7.5)
ax.set_xticks(range(4), groups)
ax.set_ylabel("Độ chính xác cả biển (%)")
ax.set_ylim(0, 108)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.1))
save(fig, "h4-5-ocr-by-group.png")

# H4.6 — so sánh D5 và D6 trên 162 ảnh đường phố và 52 ảnh đã kiểm (tính trực tiếp từ TP/FP/FN trong JSON gốc)
def _street_metrics(filename, scope):
    data = json.loads((ROOT / "artifacts/street-eval-results" / filename).read_text(encoding="utf-8"))
    r = data["results"][scope]
    tp, fp, fn, imgs = r["tp"], r["fp"], r["fn"], r["images"]
    return tp / (tp + fp), tp / (tp + fn), fp / imgs

_d5_rows = [
    _street_metrics("m0-imgsz640-conf025-run1.json", "all"),
    _street_metrics("m0-1280-imgsz1280-conf025-20261107T033810Z.json", "all"),
    _street_metrics("m0-1280-imgsz1280-conf025-20261107T033810Z.json", "labels:human"),
]
_d6_rows = [
    _street_metrics("m1-640-imgsz640-conf025-20261107T150316Z.json", "all"),
    _street_metrics("m1-1280-imgsz1280-conf025-20261107T150157Z.json", "all"),
    _street_metrics("m1-1280-imgsz1280-conf025-20261107T150157Z.json", "labels:human"),
]
cats = ["162 ảnh\n(640)", "162 ảnh\n(1280)", "52 ảnh kiểm\n(1280)"]
d5_p, d6_p = [x[0] for x in _d5_rows], [x[0] for x in _d6_rows]
d5_r, d6_r = [x[1] for x in _d5_rows], [x[1] for x in _d6_rows]
d5_fp, d6_fp = [x[2] for x in _d5_rows], [x[2] for x in _d6_rows]

fig, axes = plt.subplots(1, 3, figsize=(16 * CM, 6.0 * CM))
x = list(range(3))
w = 0.35
panels = [
    (axes[0], d5_p, d6_p, "Precision", 3, 0.86),
    (axes[1], d5_r, d6_r, "Recall", 3, 0.92),
    (axes[2], d5_fp, d6_fp, "FP/ảnh (thấp hơn là tốt)", 2, 3.10),
]
for idx_p, (ax, v5, v6, title, dec, ymax) in enumerate(panels):
    b5 = ax.bar([i - w / 2 - 0.02 for i in x], v5, w, color=C1, edgecolor=INK, linewidth=0.5, label="D5 (trước tinh chỉnh)")
    b6 = ax.bar([i + w / 2 + 0.02 for i in x], v6, w, color=C2, edgecolor=INK, linewidth=0.5, hatch="///", label="D6 (tinh chỉnh đường phố)")
    offsets = ((-2.5, b5), (2.5, b6)) if idx_p < 2 else ((0.0, b5), (0.0, b6))
    for dx, bars in offsets:
        for b in bars:
            h = b.get_height()
            ax.annotate(vn(h, dec), (b.get_x() + b.get_width() / 2, h),
                        textcoords="offset points", xytext=(dx, 2.5), ha="center", fontsize=7.0)
    ax.set_xticks(x, cats, fontsize=8.0)
    ax.set_ylim(0, ymax)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9.0)
    ax.grid(axis="x", visible=False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.6)
save(fig, "h4-6-street-d5-vs-d6.png")

# H4.7 — kết quả trên 150 ảnh test đường phố độc lập: (a) đối chứng hậu nghiệm D5 vs D6 ở cỡ 1280;
# (b) toàn quy trình D6 + T4 trên 35 biển đọc rõ đặt cạnh chẩn đoán T4 độc lập trên crop GT.
_conf150 = json.loads(
    (ROOT / "artifacts/test-holdout-results/street-confirmatory-20261216T005119Z/summary.json").read_text(encoding="utf-8")
)
_post150 = json.loads(
    (ROOT / "artifacts/test-holdout-results/street-posthoc-d5-control-20261216T043512Z/d6_vs_d5_summary.json").read_text(encoding="utf-8")
)
for _rk, _grp in [("standard1280", "app_profiles"), ("ultralytics_1280", "ultralytics")]:
    assert abs(
        _post150["models"]["D6"][_rk]["totals"]["fp_per_image"]
        - _conf150["tier_1_confirmatory"][_grp][_rk]["totals"]["fp_per_image"]
    ) < 1e-12

_h47_cats_a = [
    "150 ảnh\n(ứng dụng)",
    "35 nền khó\n(ứng dụng)",
    "150 ảnh\n(Ultralytics)",
    "35 nền khó\n(Ultralytics)",
]
_d5_fp150 = [
    _post150["models"]["D5"]["standard1280"]["totals"]["fp_per_image"],
    _post150["models"]["D5"]["standard1280"]["lookalike_zero_plate"]["fp_per_image"],
    _post150["models"]["D5"]["ultralytics_1280"]["totals"]["fp_per_image"],
    _post150["models"]["D5"]["ultralytics_1280"]["lookalike_zero_plate"]["fp_per_image"],
]
_d6_fp150 = [
    _conf150["tier_1_confirmatory"]["app_profiles"]["standard1280"]["totals"]["fp_per_image"],
    _conf150["tier_1_confirmatory"]["app_profiles"]["standard1280"]["lookalike_zero_plate"]["fp_per_image"],
    _conf150["tier_1_confirmatory"]["ultralytics"]["ultralytics_1280"]["totals"]["fp_per_image"],
    _conf150["tier_1_confirmatory"]["ultralytics"]["ultralytics_1280"]["lookalike_zero_plate"]["fp_per_image"],
]

_profs_b = ["standard640", "standard960", "standard1280", "tiled640"]
_h47_cats_b = [
    "standard\n640",
    "standard\n960",
    "standard\n1280",
    "tiled640\n(chia ảnh)",
    "Crop GT\n(chẩn đoán)",
]
_e2e_cnts = [_conf150["tier_1_confirmatory"]["app_profiles"][k]["totals"]["e2e_exact"] for k in _profs_b]
_e2e_pcts = [_conf150["tier_1_confirmatory"]["app_profiles"][k]["totals"]["e2e_exact_rate"] * 100.0 for k in _profs_b]
_gt_diag = _conf150["tier_3_diagnostic"]["gt_crop_ocr_diagnostic"]["totals"]
_gt_cnt = _gt_diag["exact"]
_gt_elig = _gt_diag["eligible_gt"]
_gt_pct = _gt_diag["exact_rate"] * 100.0

fig, (ax_a, ax_b) = plt.subplots(
    1, 2, figsize=(16.0 * CM, 6.7 * CM), gridspec_kw={"width_ratios": [1.06, 1.10]}
)
xa = list(range(len(_h47_cats_a)))
wa = 0.34
ba5 = ax_a.bar(
    [i - wa / 2 - 0.025 for i in xa], _d5_fp150, wa,
    color=C1, edgecolor=INK, linewidth=0.5, label="D5 (đối chứng hậu nghiệm)"
)
ba6 = ax_a.bar(
    [i + wa / 2 + 0.025 for i in xa], _d6_fp150, wa,
    color=C2, edgecolor=INK, linewidth=0.5, hatch="///", label="D6 / D6 + T4 (xác nhận)"
)
for dx, bars in ((-1.0, ba5), (2.2, ba6)):
    for b in bars:
        h = b.get_height()
        ax_a.annotate(
            vn(h, 3), (b.get_x() + b.get_width() / 2, h),
            textcoords="offset points", xytext=(dx, 3.0), ha="center", fontsize=7.6
        )
ax_a.set_xticks(xa, _h47_cats_a, fontsize=7.6)
ax_a.set_xlim(-0.55, 3.58)
ax_a.set_ylabel("FP/ảnh (thấp hơn là tốt)")
ax_a.set_ylim(0, 2.84)
ax_a.set_title("(a) Nhận nhầm khâu phát hiện cỡ 1280", loc="left", fontweight="bold", fontsize=9.0)
ax_a.grid(axis="x", visible=False)

xb = list(range(len(_h47_cats_b)))
wb = 0.52
bb_e2e = ax_b.bar(
    xb[:4], _e2e_pcts, wb,
    color=C2, edgecolor=INK, linewidth=0.5, hatch="///"
)
bb_gt = ax_b.bar(
    [xb[4]], [_gt_pct], wb,
    color=C3, edgecolor=INK, linewidth=0.5, hatch="xxx", label="Chẩn đoán T4 trên crop GT"
)
ax_b.axvline(3.5, color=INK2, linewidth=0.8, linestyle="--", zorder=1)
for b, pct, cnt in zip(list(bb_e2e) + list(bb_gt), _e2e_pcts + [_gt_pct], _e2e_cnts + [_gt_cnt]):
    ax_b.annotate(
        f"{vn(pct, 2)}%\n({cnt}/{_gt_elig})",
        (b.get_x() + b.get_width() / 2, pct),
        textcoords="offset points", xytext=(0, 3.0),
        ha="center", va="bottom", fontsize=7.4, linespacing=1.12,
        fontweight="bold" if cnt == _gt_elig else "normal"
    )
ax_b.set_xticks(xb, _h47_cats_b, fontsize=7.6)
ax_b.set_xlim(-0.55, 4.55)
ax_b.set_ylabel("Đọc đúng cả biển (%)")
ax_b.set_yticks([0, 20, 40, 60, 80, 100])
ax_b.set_ylim(0, 123)
ax_b.set_title("(b) Toàn quy trình trên 35 biển đọc rõ", loc="left", fontweight="bold", fontsize=9.0)
ax_b.grid(axis="x", visible=False)

h_a, l_a = ax_a.get_legend_handles_labels()
h_b, l_b = ax_b.get_legend_handles_labels()
fig.legend(
    h_a + h_b, l_a + l_b, frameon=False, ncol=3,
    loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=8.3, columnspacing=1.2
)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.8)
save(fig, "h4-7-street-confirmatory.png")
