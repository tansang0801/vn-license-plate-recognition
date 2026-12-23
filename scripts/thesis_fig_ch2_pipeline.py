"""Vẽ Hình 2.1 — quy trình xử lý dữ liệu cho ba bộ nguồn chính (VNLP, archive8, archive9),
minh họa trực quan trên ảnh thực tế thuộc tập train, validation và mẫu đã loại
(TUYỆT ĐỐI KHÔNG dùng ảnh tập test).

Chạy độc lập (venv có matplotlib + opencv):
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 -I scripts/thesis_fig_ch2_pipeline.py <out.png>

Hoặc gọi hàm draw_fig_2_1(out_path) từ scripts/thesis_fig_ch2.py.

Nguồn ảnh thật (đều kiểm tra bằng assert trong mã, 0 ảnh test):
- VNLP train (thẻ nguồn): 8bd5ce9cc072…jpg (36C-276.66, partition=train).
- VNLP validation (kiểm tra nguồn & chuẩn hóa khung): 2372087805ff…jpg (36LD-002.02, 640×480, partition=validation).
- archive8 validation (cropped): car_114.jpg (29C-660.73) & car_83.jpg (30F 83605 -> 30F83605).
- archive9 added_train: train/images/Clip31_new_0.jpg (2 xe máy, status=added_train).
- VNLP train (cặp gần trùng): 074289d63ea1… & a1f5cd5f6486… (29-Y3 230.82, cùng group_id, partition=train).
- archive8 mẫu loại (06/10): cropped/type3_241.jpg (9×6 px, không nằm trong manifest cuối / không thuộc test).
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

CM = 1 / 2.54

# Bảng màu đồng bộ Hình 1.1 (h1-1-pipeline.png), tối giản 2 điểm nhấn, tương phản cao trên thang xám BT.601
INK = "#0b0b0b"
INK2 = "#4f4e4b"
NAVY = "#1F3864"
FILL_PROC = "#DCE6F2"
FILL_DATA = "#FFFFFF"
BORDER_DATA = "#7A7974"
FILL_CTRL = "#FBE3D6"
EDGE_CTRL = "#8C3810"
TRAIN_FILL = "#2B4C7E"
BBOX_CORE = "#0B5D3F"
HAIRLINE_BLUE = "#A8B5C8"
HAIRLINE_GRAY = "#D6D9DF"


def _read_rgb(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _crop_around_aspect(img, cx_frac, cy_frac, span_w_frac, target_ratio):
    """Cắt khung con quanh (cx_frac, cy_frac) giữ đúng tỉ lệ target_ratio (w/h), không méo ảnh."""
    H, W = img.shape[:2]
    cw = min(W, max(40, int(round(W * span_w_frac))))
    ch = int(round(cw / target_ratio))
    if ch > H:
        ch = H
        cw = min(W, int(round(ch * target_ratio)))
    cx = int(round(W * cx_frac))
    cy = int(round(H * cy_frac))
    x1 = max(0, min(W - cw, cx - cw // 2))
    y1 = max(0, min(H - ch, cy - ch // 2))
    return img[y1 : y1 + ch, x1 : x1 + cw].copy(), (x1, y1, cw, ch)


def _load_verified_samples():
    """Đọc và xác minh 100% mẫu ảnh không thuộc tập test."""
    vnlp_base = Path(
        "D:/TLCN/derived/vnlp-yolo/"
        "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1"
    )
    ms_vnlp = {}
    with open(vnlp_base / "master_split.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ms_vnlp[r["image_id"][:12]] = r

    # 1. VNLP train sample for source card (36C-276.66 — tách biệt khỏi mẫu Col 1–2)
    r_src_vnlp = ms_vnlp["8bd5ce9cc072"]
    assert r_src_vnlp["partition"] == "train", "VNLP mẫu thẻ nguồn phải thuộc train!"
    vnlp_src_rgb = _read_rgb(vnlp_base / r_src_vnlp["image"])
    vnlp_src_yolo = [float(v) for v in (vnlp_base / r_src_vnlp["label"]).read_text(encoding="utf-8").strip().split()[1:5]]

    # 2. VNLP validation sample for Step 1 & Step 2 (36LD-002.02, 640x480)
    r_vnlp = ms_vnlp["2372087805ff"]
    assert r_vnlp["partition"] == "validation", "VNLP mẫu kiểm tra/chuẩn hóa phải thuộc validation!"
    vnlp_rgb = _read_rgb(vnlp_base / r_vnlp["image"])
    vnlp_yolo = [float(v) for v in (vnlp_base / r_vnlp["label"]).read_text(encoding="utf-8").strip().split()[1:5]]

    # 3. VNLP near-duplicate train pair (29-Y3 230.82)
    r_nd1, r_nd2 = ms_vnlp["074289d63ea1"], ms_vnlp["a1f5cd5f6486"]
    assert r_nd1["partition"] == "train" and r_nd2["partition"] == "train", "Cặp gần trùng phải thuộc train!"
    assert r_nd1["group_id"] == r_nd2["group_id"], "Cặp gần trùng phải cùng group_id!"
    nd1_rgb = _read_rgb(vnlp_base / r_nd1["image"])
    nd2_rgb = _read_rgb(vnlp_base / r_nd2["image"])

    # 4. archive8 validation cropped plates + excluded 9x6 sample
    a8_base = Path("D:/Plate-Data-derived/archive8-ocr/20261005-v001-rd")
    a8_map = {}
    with open(a8_base / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a8_map[r["source_relative_path"]] = r
    r_a8_2r = a8_map["cropped/car_114.jpg"]
    r_a8_1r = a8_map["cropped/car_83.jpg"]
    assert r_a8_2r["split"] == "validation" and r_a8_2r["source_kind"] == "cropped"
    assert r_a8_1r["split"] == "validation" and r_a8_1r["source_kind"] == "cropped"
    assert "cropped/type3_241.jpg" not in a8_map, "type3_241 phải đã bị loại khỏi manifest cuối!"
    a8_2r_rgb = _read_rgb(a8_base / r_a8_2r["export_relative_path"])
    a8_1r_rgb = _read_rgb(a8_base / r_a8_1r["export_relative_path"])
    a8_bad_rgb = _read_rgb(Path(r"C:/Users/PC/Downloads/archive (8)/cropped/type3_241.jpg"))

    # 5. archive9 added_train image (Clip31_new_0.jpg)
    a9_imp = Path("D:/TLCN/derived/vnlp-archive9-yolo/20261007-v001/archive9-import-decisions.csv")
    a9_ok = False
    with open(a9_imp, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source_image"] == "train/images/Clip31_new_0.jpg":
                assert r["status"] == "added_train", "Ảnh archive9 phải là added_train!"
                a9_ok = True
                break
    assert a9_ok, "Không tìm thấy Clip31_new_0.jpg trong archive9-import-decisions.csv!"
    a9_rgb = _read_rgb(Path(r"C:/Users/PC/Downloads/archive (9)/vn_license_plate/train/images/Clip31_new_0.jpg"))

    return {
        "vnlp_src_rgb": vnlp_src_rgb,
        "vnlp_src_yolo": vnlp_src_yolo,
        "vnlp_rgb": vnlp_rgb,
        "vnlp_yolo": vnlp_yolo,
        "nd1_rgb": nd1_rgb,
        "nd2_rgb": nd2_rgb,
        "a8_2r_rgb": a8_2r_rgb,
        "a8_1r_rgb": a8_1r_rgb,
        "a8_1r_raw": r_a8_1r["raw_label"],
        "a8_1r_txt": r_a8_1r["text"],
        "a8_bad_rgb": a8_bad_rgb,
        "a9_rgb": a9_rgb,
    }


def draw_fig_2_1(out_path: Path):
    """Vẽ và lưu Hình 2.1 ra out_path (16,0 × 7,75 cm, đúng 300 dpi)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = _load_verified_samples()

    W_CM, H_CM = 16.0, 7.75
    PAD_X = 0.08
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "text.color": INK,
        "hatch.linewidth": 0.55,
    })

    fig = plt.figure(figsize=(W_CM * CM, H_CM * CM), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_CM)
    ax.set_ylim(0, H_CM)
    ax.axis("off")

    bound_checks = []
    img_rects = []
    font_sizes = []

    def put_text(x, y, txt, box_rect=None, tag="", **kwargs):
        fs = kwargs.get("fontsize", plt.rcParams["font.size"])
        font_sizes.append((fs, tag or txt.replace("\n", " / ")))
        t = ax.text(x, y, txt, **kwargs)
        if box_rect is not None:
            bound_checks.append((t, box_rect, tag or txt.replace("\n", " / ")))
        return t

    def add_img(x_cm, y_cm, w_cm, h_cm, img, border_col="#52514e", lw=0.65, interp=None, tag="img"):
        ih, iw = img.shape[:2]
        box_r = w_cm / h_cm
        im_r = iw / ih
        if im_r >= box_r:
            rw_cm = w_cm
            rh_cm = w_cm / im_r
        else:
            rh_cm = h_cm
            rw_cm = h_cm * im_r
        ox = x_cm + (w_cm - rw_cm) / 2
        oy = y_cm + (h_cm - rh_cm) / 2
        iax = fig.add_axes([ox / W_CM, oy / H_CM, rw_cm / W_CM, rh_cm / H_CM])
        if interp is None:
            interp = "antialiased" if iw > 120 else "bicubic"
        iax.imshow(img, interpolation=interp)
        iax.set_xticks([])
        iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_color(border_col)
            sp.set_linewidth(lw)
        img_rects.append(((ox, oy, ox + rw_cm, oy + rh_cm), tag))
        return iax, (ox, oy, rw_cm, rh_cm)

    def draw_bracket(x_start, x_end, y_base, label):
        ym = y_base + 0.13
        ax.plot(
            [x_start + 0.05, x_start + 0.05, x_end - 0.05, x_end - 0.05],
            [y_base, ym, ym, y_base],
            color=NAVY,
            lw=0.88,
        )
        put_text(
            (x_start + x_end) / 2,
            ym + 0.06,
            label,
            box_rect=(x_start, ym, x_end, H_CM),
            tag="top_bracket",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=NAVY,
        )

    def draw_double_bbox(iax, x, y, w, h, lw_out=2.1, lw_in=1.15):
        iax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#FFFFFF", lw=lw_out, zorder=4))
        iax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=BBOX_CORE, lw=lw_in, zorder=5))

    # --- Lưới tọa độ 6 thẻ trên (tổng = 16,00 cm, khe ngang 0,25 cm để mũi tên có thân rõ) ---
    widths = [2.56, 2.22, 2.62, 2.54, 2.32, 2.33]
    gap = 0.25
    assert abs(sum(widths) + 5 * gap + 2 * PAD_X - W_CM) < 1e-6
    xs = []
    cur = PAD_X
    for w in widths:
        xs.append(cur)
        cur += w + gap

    CTRL_Y = 0.14
    CTRL_H = 1.24
    CARD_Y = 1.84
    CARD_H = 5.18
    HDR_H = 0.84

    # Nhãn & ngoặc giai đoạn phía trên (đồng bộ Hình 1.1)
    top_br = CARD_Y + CARD_H + 0.10
    put_text(
        xs[0] + widths[0] / 2,
        top_br + 0.19,
        "Đầu vào (chỉ đọc)",
        box_rect=(xs[0], top_br, xs[0] + widths[0], H_CM),
        tag="top_input",
        ha="center",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color=INK2,
    )
    draw_bracket(
        xs[1],
        xs[5] + widths[5],
        top_br,
        "Quy trình xử lý ba bộ nguồn chính (mục 2.2–2.5; nguồn bổ sung: mục 2.6)",
    )

    cards_meta = [
        ("Ba bộ nguồn chính", "dữ liệu gốc, chỉ đọc", False),
        ("1. Kiểm tra nguồn", "mục 2.2", True),
        ("2. Chuẩn hóa nhãn", "mục 2.3.1", True),
        ("3. Gom nhóm & loại", "mục 2.2.2, 2.3.2", True),
        ("4. Chia theo nhóm", "mục 2.3.2", True),
        ("5. Xuất bản & kiểm", "mục 2.3.1, 2.7", True),
    ]

    # Khung 6 thẻ chính và 5 mũi tên ngang trực giao có thân rõ trên một trục tung chung
    y_arr = CARD_Y + (CARD_H - HDR_H) / 2 + 0.12
    for i, ((title, sub, is_proc), x, w) in enumerate(zip(cards_meta, xs, widths)):
        card_rect = (x, CARD_Y, x + w, CARD_Y + CARD_H)
        ax.add_patch(
            FancyBboxPatch(
                (x, CARD_Y),
                w,
                CARD_H,
                boxstyle="round,pad=0,rounding_size=0.10",
                linewidth=1.15 if is_proc else 0.90,
                edgecolor=NAVY if is_proc else BORDER_DATA,
                facecolor=FILL_PROC if is_proc else FILL_DATA,
                linestyle="-" if is_proc else "--",
                zorder=1,
            )
        )
        sep_y = CARD_Y + CARD_H - HDR_H
        ax.plot(
            [x + 0.10, x + w - 0.10],
            [sep_y, sep_y],
            color=NAVY if is_proc else "#C5C4BE",
            lw=0.55,
            alpha=0.75,
            zorder=2,
        )
        put_text(
            x + w / 2,
            CARD_Y + CARD_H - 0.27,
            title,
            box_rect=card_rect,
            tag=f"card{i}_title",
            ha="center",
            va="center",
            fontsize=7.35,
            fontweight="bold",
            color=INK,
            zorder=3,
        )
        put_text(
            x + w / 2,
            CARD_Y + CARD_H - 0.61,
            sub,
            box_rect=card_rect,
            tag=f"card{i}_sub",
            ha="center",
            va="center",
            fontsize=7.2,
            style="italic",
            color=NAVY if is_proc else INK2,
            zorder=3,
        )
        if i < len(cards_meta) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + w + 0.015, y_arr),
                    (xs[i + 1] - 0.015, y_arr),
                    arrowstyle="-|>",
                    mutation_scale=7.0,
                    linewidth=1.10,
                    color=NAVY,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=4,
                )
            )

    cap_y = CARD_Y + 0.36  # 2.20 cm — đường cơ sở chú thích đáy 2 dòng căn đồng đều cả 6 thẻ

    # ==================================================================
    # THẺ 0: BA BỘ NGUỒN CHÍNH (3 ảnh thật đặt thẳng trên nền trắng, chỉ ngăn đường mảnh)
    # ==================================================================
    x0, w0 = xs[0], widths[0]
    r0 = (x0, CARD_Y, x0 + w0, CARD_Y + CARD_H)
    sx, sy, _, _ = s["vnlp_src_yolo"]
    vnlp_src_thumb, _ = _crop_around_aspect(s["vnlp_src_rgb"], sx - 0.02, sy - 0.03, 0.62, 1.38)
    a9_thumb, _ = _crop_around_aspect(s["a9_rgb"], 0.49, 0.57, 0.86, 1.38)
    src_rows = [
        (vnlp_src_thumb, "VNLP", "37.297 ảnh", "phát hiện"),
        (s["a8_2r_rgb"], "archive8", "12.190 ảnh", "nhận dạng"),
        (a9_thumb, "archive9", "5.076 ảnh", "bổ sung"),
    ]
    row_img_w = 1.05
    row_img_h = 0.76
    row_centers = [5.50, 4.38, 3.26]
    for idx, ((thumb, name, cnt, role), cy) in enumerate(zip(src_rows, row_centers)):
        add_img(
            x0 + 0.11,
            cy - row_img_h / 2,
            row_img_w,
            row_img_h,
            thumb,
            border_col="#52514e",
            lw=0.60,
            tag=f"col0_img{idx}",
        )
        tx = x0 + 0.11 + row_img_w + 0.09
        put_text(tx, cy + 0.28, name, box_rect=r0, tag=f"c0_n{idx}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=3)
        put_text(tx, cy + 0.01, cnt, box_rect=r0, tag=f"c0_c{idx}", ha="left", va="center", fontsize=7.05, color=INK, zorder=3)
        put_text(tx, cy - 0.28, role, box_rect=r0, tag=f"c0_r{idx}", ha="left", va="center", fontsize=7.0, style="italic", color=INK2, zorder=3)
        if idx < len(src_rows) - 1:
            hy = (row_centers[idx] + row_centers[idx + 1]) / 2
            ax.plot([x0 + 0.12, x0 + w0 - 0.12], [hy, hy], color=HAIRLINE_GRAY, lw=0.45, zorder=2)

    put_text(x0 + w0 / 2, cap_y, "Nguồn chỉ đọc,\nkhông sửa tệp gốc", box_rect=r0, tag="c0_cap", ha="center", va="center", fontsize=7.15, color=INK2, linespacing=1.15)

    # ==================================================================
    # THẺ 1: 1. KIỂM TRA NGUỒN (ảnh nguyên khung 4:3 VNLP validation, không hộp lồng)
    # ==================================================================
    x1, w1 = xs[1], widths[1]
    r1 = (x1, CARD_Y, x1 + w1, CARD_Y + CARD_H)
    _, (_, oy1, _, _) = add_img(
        x1 + 0.12,
        4.54,
        w1 - 0.24,
        1.48,
        s["vnlp_rgb"],
        border_col=NAVY,
        lw=0.72,
        tag="col1_vnlp_full",
    )
    put_text(x1 + w1 / 2, oy1 - 0.21, "640×480 JPG", box_rect=r1, tag="c1_dim", ha="center", va="center", fontsize=7.1, style="italic", color=INK2)

    arr1_x = x1 + 0.40
    arr1_top = oy1 - 0.44
    arr1_bot = oy1 - 0.96
    ax.add_patch(
        FancyArrowPatch(
            (arr1_x, arr1_top),
            (arr1_x, arr1_bot),
            arrowstyle="-|>",
            mutation_scale=6.8,
            linewidth=0.95,
            color=NAVY,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )
    put_text(
        arr1_x + 0.14,
        (arr1_top + arr1_bot) / 2,
        "giải mã &\nSHA-256",
        box_rect=r1,
        tag="c1_op",
        ha="left",
        va="center",
        fontsize=7.15,
        color=NAVY,
        linespacing=1.18,
    )

    put_text(
        x1 + w1 / 2,
        3.12,
        "Khung xyxy,\nmẫu 120 ảnh/bộ",
        box_rect=r1,
        tag="c1_res",
        ha="center",
        va="center",
        fontsize=7.15,
        color=INK,
        linespacing=1.20,
    )
    put_text(x1 + w1 / 2, cap_y, "Kiểm định dạng\nvà mã băm", box_rect=r1, tag="c1_cap", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.15)

    # ==================================================================
    # THẺ 2: 2. CHUẨN HÓA NHÃN (bbox YOLO + chuỗi NFC trực tiếp trên nền xanh nhạt)
    # ==================================================================
    x2, w2 = xs[2], widths[2]
    r2 = (x2, CARD_Y, x2 + w2, CARD_Y + CARD_H)
    H_v, W_v = s["vnlp_rgb"].shape[:2]
    yc_x, yc_y, yw, yh = s["vnlp_yolo"]
    bx1, by1 = (yc_x - yw / 2) * W_v, (yc_y - yh / 2) * H_v
    bx2, by2 = (yc_x + yw / 2) * W_v, (yc_y + yh / 2) * H_v
    vnlp_zoom, (zx, zy, _, _) = _crop_around_aspect(s["vnlp_rgb"], yc_x, yc_y - 0.03, 0.56, 1.94)
    iax2a, (_, oy2a, _, _) = add_img(
        x2 + 0.14,
        4.90,
        w2 - 0.28,
        1.16,
        vnlp_zoom,
        border_col=NAVY,
        lw=0.72,
        tag="col2_vnlp_bbox",
    )
    draw_double_bbox(iax2a, bx1 - zx, by1 - zy, bx2 - bx1, by2 - by1)

    put_text(x2 + w2 / 2, oy2a - 0.23, "xyxy → YOLO lớp 0", box_rect=r2, tag="c2_y1", ha="center", va="center", fontsize=7.15, fontweight="bold", color=NAVY)
    put_text(
        x2 + w2 / 2,
        oy2a - 0.50,
        f"0  {yc_x:.2f} {yc_y:.2f} {yw:.2f} {yh:.2f}".replace(".", ","),
        box_rect=r2,
        tag="c2_y2",
        ha="center",
        va="center",
        fontsize=7.05,
        color=INK,
    )

    div2_y = 4.16
    ax.plot([x2 + 0.16, x2 + w2 - 0.16], [div2_y, div2_y], color=HAIRLINE_BLUE, lw=0.48, zorder=2)

    _, (_, oy2b, _, _) = add_img(
        x2 + 0.16,
        3.42,
        w2 - 0.32,
        0.62,
        s["a8_1r_rgb"],
        border_col=NAVY,
        lw=0.68,
        tag="col2_a8_nfc",
    )
    put_text(
        x2 + w2 / 2,
        oy2b - 0.23,
        f"{s['a8_1r_raw']} → {s['a8_1r_txt']}",
        box_rect=r2,
        tag="c2_n1",
        ha="center",
        va="center",
        fontsize=7.05,
        color=INK,
    )
    put_text(
        x2 + w2 / 2,
        oy2b - 0.50,
        "NFC (giữ Đ ≠ D)",
        box_rect=r2,
        tag="c2_n2",
        ha="center",
        va="center",
        fontsize=7.05,
        style="italic",
        color=NAVY,
    )
    put_text(x2 + w2 / 2, cap_y, "Đổi khung YOLO\nvà chuỗi NFC", box_rect=r2, tag="c2_cap", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.15)

    # ==================================================================
    # THẺ 3: 3. GOM NHÓM & LOẠI (cặp gần trùng nối cạnh đồ thị + mẫu loại 9×6)
    # ==================================================================
    x3, w3 = xs[3], widths[3]
    r3 = (x3, CARD_Y, x3 + w3, CARD_Y + CARD_H)
    nd1_c, _ = _crop_around_aspect(s["nd1_rgb"], 0.45, 0.56, 0.72, 1.06)
    nd2_c, _ = _crop_around_aspect(s["nd2_rgb"], 0.48, 0.56, 0.72, 1.06)
    iw_nd, ih_nd = 0.94, 0.89
    iy_nd = 5.06
    x_nd1 = x3 + 0.13
    x_nd2 = x3 + w3 - 0.13 - iw_nd
    add_img(x_nd1, iy_nd, iw_nd, ih_nd, nd1_c, border_col=NAVY, lw=0.65, tag="col3_nd1")
    add_img(x_nd2, iy_nd, iw_nd, ih_nd, nd2_c, border_col=NAVY, lw=0.65, tag="col3_nd2")

    # Một cạnh đồ thị rõ nét nối hai ảnh gần trùng (●───●)
    ym_nd = iy_nd + ih_nd / 2
    ex1 = x_nd1 + iw_nd + 0.06
    ex2 = x_nd2 - 0.06
    ax.plot([ex1, ex2], [ym_nd, ym_nd], color=NAVY, lw=1.35, zorder=5)
    ax.add_patch(Circle((ex1, ym_nd), 0.040, facecolor=NAVY, edgecolor="#FFFFFF", lw=0.45, zorder=6))
    ax.add_patch(Circle((ex2, ym_nd), 0.040, facecolor=NAVY, edgecolor="#FFFFFF", lw=0.45, zorder=6))

    put_text(
        x3 + w3 / 2,
        4.60,
        "Trùng byte, pHash ≤ 12\nhoặc cùng biển số",
        box_rect=r3,
        tag="c3_nd_txt",
        ha="center",
        va="center",
        fontsize=7.1,
        color=INK,
        linespacing=1.18,
    )

    div3_y = 4.16
    ax.plot([x3 + 0.16, x3 + w3 - 0.16], [div3_y, div3_y], color=HAIRLINE_BLUE, lw=0.48, zorder=2)

    bad_w, bad_h = 0.66, 0.44
    bad_y = 3.18
    add_img(
        x3 + 0.12,
        bad_y,
        bad_w,
        bad_h,
        s["a8_bad_rgb"],
        border_col=EDGE_CTRL,
        lw=0.85,
        interp="nearest",
        tag="col3_bad",
    )
    tx_bad = x3 + 0.12 + bad_w + 0.10
    put_text(tx_bad, 3.68, "Loại / cách ly", box_rect=r3, tag="c3_bad_t", ha="left", va="center", fontsize=7.2, fontweight="bold", color=EDGE_CTRL)
    put_text(
        tx_bad,
        3.20,
        "Mờ 9×6 px,\ntrùng, lỗi khung",
        box_rect=r3,
        tag="c3_bad_d",
        ha="left",
        va="center",
        fontsize=7.0,
        color=INK,
        linespacing=1.18,
    )
    put_text(x3 + w3 / 2, cap_y, "Gom nhóm trùng\nvà lọc ảnh lỗi", box_rect=r3, tag="c3_cap", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.15)

    # ==================================================================
    # THẺ 4: 4. CHIA THEO NHÓM (3 nhóm đồng nhất -> thanh gom trực giao └──┬──┘ -> 3 thanh tập)
    # ==================================================================
    x4, w4 = xs[4], widths[4]
    r4 = (x4, CARD_Y, x4 + w4, CARD_Y + CARD_H)

    g_w, g_h = 0.56, 0.38
    g_y = 5.62
    g_xs = [x4 + 0.13, x4 + w4 / 2 - g_w / 2, x4 + w4 - 0.13 - g_w]
    g_labels = [r"$\mathbf{G_1}$", r"$\mathbf{G_2}$", r"$\mathbf{G_3}$"]
    y_coll = 5.42
    for idx, (gx, glab) in enumerate(zip(g_xs, g_labels)):
        gr = (gx, g_y, gx + g_w, g_y + g_h)
        ax.add_patch(
            FancyBboxPatch(
                (gx, g_y),
                g_w,
                g_h,
                boxstyle="round,pad=0,rounding_size=0.05",
                linewidth=0.88,
                edgecolor=NAVY,
                facecolor="#FFFFFF",
                linestyle="-",
                zorder=2,
            )
        )
        put_text(gx + g_w / 2, g_y + g_h / 2, glab, box_rect=gr, tag=f"c4_g{idx}", ha="center", va="center", fontsize=7.55, color=INK, zorder=3)
        # Chân dọc nối xuống thanh gom ngang (trực giao 100%)
        ax.plot([gx + g_w / 2, gx + g_w / 2], [g_y, y_coll], color=NAVY, lw=0.92, solid_capstyle="butt", zorder=3)

    # Thanh gom ngang └──┬──┘ và một mũi tên duy nhất xuống cụm 3 tập
    ax.plot(
        [g_xs[0] + g_w / 2, g_xs[2] + g_w / 2],
        [y_coll, y_coll],
        color=NAVY,
        lw=0.92,
        solid_capstyle="projecting",
        zorder=3,
    )
    ax.add_patch(
        FancyArrowPatch(
            (x4 + w4 / 2, y_coll),
            (x4 + w4 / 2, 5.06),
            arrowstyle="-|>",
            mutation_scale=6.8,
            linewidth=0.98,
            color=NAVY,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )

    bar_x = x4 + 0.11
    bar_w = w4 - 0.22
    bar_h = 0.54

    # Train (80%)
    tr_y = 4.48
    r4_tr = (bar_x, tr_y, bar_x + bar_w, tr_y + bar_h)
    ax.add_patch(
        FancyBboxPatch(
            (bar_x, tr_y),
            bar_w,
            bar_h,
            boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=0.90,
            edgecolor=NAVY,
            facecolor=TRAIN_FILL,
            zorder=2,
        )
    )
    put_text(bar_x + bar_w / 2, tr_y + bar_h / 2, "Train (80%)", box_rect=r4_tr, tag="c4_tr", ha="center", va="center", fontsize=7.45, fontweight="bold", color="#FFFFFF", zorder=3)

    # Validation (10%)
    va_y = 3.80
    r4_va = (bar_x, va_y, bar_x + bar_w, va_y + bar_h)
    ax.add_patch(
        FancyBboxPatch(
            (bar_x, va_y),
            bar_w,
            bar_h,
            boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=0.90,
            edgecolor=NAVY,
            facecolor="#FFFFFF",
            zorder=2,
        )
    )
    put_text(bar_x + bar_w / 2, va_y + bar_h / 2, "Validation (10%)", box_rect=r4_va, tag="c4_va", ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY, zorder=3)

    # Test (10%, khóa) — dải gạch chéo chỉ ở biên trái, tuyệt đối không gạch sau chữ
    te_y = 3.12
    stripe_w = 0.12
    r4_te_txt = (bar_x + 0.035 + stripe_w + 0.02, te_y, bar_x + bar_w, te_y + bar_h)
    ax.add_patch(
        FancyBboxPatch(
            (bar_x, te_y),
            bar_w,
            bar_h,
            boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=1.10,
            edgecolor=EDGE_CTRL,
            facecolor=FILL_CTRL,
            linestyle="--",
            zorder=2,
        )
    )
    ax.add_patch(
        Rectangle(
            (bar_x + 0.035, te_y + 0.05),
            stripe_w,
            bar_h - 0.10,
            facecolor=FILL_CTRL,
            edgecolor=EDGE_CTRL,
            linewidth=0.45,
            hatch="////",
            zorder=3,
        )
    )
    put_text(
        (r4_te_txt[0] + r4_te_txt[2]) / 2,
        te_y + bar_h / 2,
        "Test (10%, khóa)",
        box_rect=r4_te_txt,
        tag="c4_te",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=EDGE_CTRL,
        zorder=4,
    )

    put_text(x4 + w4 / 2, 2.80, "Giao nhóm = 0", box_rect=r4, tag="c4_inv", ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY)
    put_text(x4 + w4 / 2, cap_y, "Nguyên nhóm\nvào một tập", box_rect=r4, tag="c4_cap", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.15)

    # ==================================================================
    # THẺ 5: 5. XUẤT BẢN & KIỂM (chữ thuần + mũi tên + hộp đầu ra viền kép)
    # ==================================================================
    x5, w5 = xs[5], widths[5]
    r5 = (x5, CARD_Y, x5 + w5, CARD_Y + CARD_H)
    put_text(
        x5 + w5 / 2,
        5.52,
        "Kiểm khớp ảnh–nhãn\nĐối chiếu SHA-256\n0 mã test trong gói",
        box_rect=r5,
        tag="c5_top",
        ha="center",
        va="center",
        fontsize=7.1,
        color=INK,
        linespacing=1.32,
    )

    ax.add_patch(
        FancyArrowPatch(
            (x5 + w5 / 2, 4.94),
            (x5 + w5 / 2, 4.46),
            arrowstyle="-|>",
            mutation_scale=7.0,
            linewidth=0.98,
            color=NAVY,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )

    # Một hộp đầu ra viền kép kiểu Hình 1.1
    out_x, out_w = x5 + 0.11, w5 - 0.22
    out_y, out_h = 2.74, 1.66
    r5_in = (out_x + 0.055, out_y + 0.055, out_x + out_w - 0.055, out_y + out_h - 0.055)
    ax.add_patch(
        FancyBboxPatch(
            (out_x, out_y),
            out_w,
            out_h,
            boxstyle="round,pad=0,rounding_size=0.08",
            linewidth=1.15,
            edgecolor=NAVY,
            facecolor="#F8F9FB",
            zorder=2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (r5_in[0], r5_in[1]),
            r5_in[2] - r5_in[0],
            r5_in[3] - r5_in[1],
            boxstyle="round,pad=0,rounding_size=0.05",
            linewidth=0.55,
            edgecolor="#6E7F99",
            facecolor="#FFFFFF",
            zorder=3,
        )
    )
    put_text(x5 + w5 / 2, out_y + 1.36, "Phiên bản mới", box_rect=r5_in, tag="c5_o1", ha="center", va="center", fontsize=7.65, fontweight="bold", color=NAVY, zorder=4)
    ax.plot([r5_in[0] + 0.10, r5_in[2] - 0.10], [out_y + 1.13, out_y + 1.13], color=HAIRLINE_BLUE, lw=0.48, zorder=4)
    put_text(x5 + w5 / 2, out_y + 0.76, "Phát hiện &\nnhận dạng", box_rect=r5_in, tag="c5_o2", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.16, zorder=4)
    put_text(x5 + w5 / 2, out_y + 0.28, "Hồ sơ + SHA-256", box_rect=r5_in, tag="c5_o3", ha="center", va="center", fontsize=7.0, style="italic", color=INK2, zorder=4)

    put_text(x5 + w5 / 2, cap_y, "Bất biến,\ntruy vết đầy đủ", box_rect=r5, tag="c5_cap", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.15)

    # ==================================================================
    # HÀNG DƯỚI: CHÚ GIẢI KHÔNG KHUNG (căn thẳng mép trái Thẻ 0) + 2 THANH KIỂM SOÁT
    # ==================================================================
    leg_rect = (xs[0], CTRL_Y, xs[1] + widths[1], CTRL_Y + CTRL_H)
    sw_x = xs[0]
    sw_w, sw_h = 0.42, 0.22
    leg_items = [
        (FILL_PROC, NAVY, "-", 1.15, "= bước xử lý (viền liền đậm)"),
        (FILL_DATA, BORDER_DATA, "--", 0.90, "= nguồn chỉ đọc (viền nét đứt)"),
        (FILL_CTRL, EDGE_CTRL, "--", 1.15, "= kiểm soát / khóa (viền cam đứt)"),
    ]
    leg_ys = [CTRL_Y + 0.96, CTRL_Y + 0.62, CTRL_Y + 0.28]
    for idx, ((lfc, lec, lls, llw, ltxt), ly) in enumerate(zip(leg_items, leg_ys)):
        ax.add_patch(
            FancyBboxPatch(
                (sw_x, ly - sw_h / 2),
                sw_w,
                sw_h,
                boxstyle="round,pad=0,rounding_size=0.04",
                linewidth=llw,
                edgecolor=lec,
                facecolor=lfc,
                linestyle=lls,
                zorder=2,
            )
        )
        put_text(sw_x + sw_w + 0.10, ly, ltxt, box_rect=leg_rect, tag=f"leg{idx}", ha="left", va="center", fontsize=7.3, color=INK2)

    ctrl_bars = [
        (
            xs[2],
            xs[3] + widths[3],
            [2, 3],
            "Duyệt nhãn bằng ứng dụng duyệt ảnh (mục 2.4)",
            "Kiểm thủ công ca rủi ro; tách riêng nhãn đề xuất,\nchưa kiểm thủ công khỏi nhãn đã xác nhận.",
        ),
        (
            xs[4],
            xs[5] + widths[5],
            [4, 5],
            "Tập test: khóa từ đầu (mục 2.3.2)",
            "Không đọc ảnh hay nhãn khi phát triển;\nchỉ mở đúng một lần sau khi chốt mô hình.",
        ),
    ]
    for idx, (cx0, cx1, targets, ctitle, cbody) in enumerate(ctrl_bars):
        crect = (cx0, CTRL_Y, cx1, CTRL_Y + CTRL_H)
        ax.add_patch(
            FancyBboxPatch(
                (cx0, CTRL_Y),
                cx1 - cx0,
                CTRL_H,
                boxstyle="round,pad=0,rounding_size=0.10",
                linewidth=1.15,
                edgecolor=EDGE_CTRL,
                facecolor=FILL_CTRL,
                linestyle="--",
                zorder=1,
            )
        )
        for ti in targets:
            tx_mid = xs[ti] + widths[ti] / 2
            ax.add_patch(
                FancyArrowPatch(
                    (tx_mid, CTRL_Y + CTRL_H + 0.02),
                    (tx_mid, CARD_Y - 0.02),
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    linewidth=1.08,
                    color=EDGE_CTRL,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=4,
                )
            )
        put_text((cx0 + cx1) / 2, CTRL_Y + CTRL_H - 0.30, ctitle, box_rect=crect, tag=f"ctrl{idx}_t", ha="center", va="center", fontsize=7.25, fontweight="bold", color=EDGE_CTRL, zorder=3)
        put_text((cx0 + cx1) / 2, CTRL_Y + 0.42, cbody, box_rect=crect, tag=f"ctrl{idx}_b", ha="center", va="center", fontsize=7.15, color=INK, linespacing=1.24, zorder=3)

    # --- Tự động kiểm tra biên chữ, chồng chéo chữ–chữ và chữ–ảnh (cm) ---
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax.transData.inverted()

    overflows = []
    text_boxes = []
    min_margin = 999.0
    min_margin_tag = ""
    total_words = 0
    for txt_obj, (bx0, by0, bx1, by1), tag in bound_checks:
        raw = txt_obj.get_text().replace(r"$\mathbf{", "").replace("}$", "")
        total_words += len(raw.split())
        bb = txt_obj.get_window_extent(renderer=renderer)
        (tx0, ty0), (tx1, ty1) = inv_t.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        text_boxes.append(((tx0, ty0, tx1, ty1), tag))
        m_l, m_r = tx0 - bx0, bx1 - tx1
        m_b, m_t = ty0 - by0, by1 - ty1
        mm = min(m_l, m_r, m_b, m_t)
        if mm < min_margin:
            min_margin = mm
            min_margin_tag = tag
        if mm < 0.05:
            overflows.append((tag, round(m_l, 3), round(m_r, 3), round(m_b, 3), round(m_t, 3)))

    def _rects_overlap(a, b, pad=0.015):
        return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])

    txt_overlaps = []
    for i in range(len(text_boxes)):
        for j in range(i + 1, len(text_boxes)):
            if _rects_overlap(text_boxes[i][0], text_boxes[j][0], pad=0.015):
                txt_overlaps.append((text_boxes[i][1], text_boxes[j][1]))

    img_overlaps = []
    for tb, ttag in text_boxes:
        for ib, itag in img_rects:
            if _rects_overlap(tb, ib, pad=0.015):
                img_overlaps.append((ttag, itag))

    min_fs, min_fs_tag = min(font_sizes, key=lambda p: p[0])
    print(f"METRICS: size={W_CM:.2f}x{H_CM:.2f} cm | min_fs={min_fs:.2f} pt ({min_fs_tag}) | min_margin={min_margin:.3f} cm ({min_margin_tag}) | words={total_words}")
    if overflows:
        print("BOUND WARNINGS (< 0.05 cm margin) [tag, L, R, B, T]:")
        for item in overflows:
            print(" ", item)
    else:
        print("BOUND CHECK: ALL TEXT STRICTLY INSIDE BOXES (>= 0.05 cm margin)")
    if txt_overlaps:
        print("TEXT-TEXT OVERLAPS:", txt_overlaps)
    else:
        print("TEXT-TEXT OVERLAP CHECK: 0 overlaps")
    if img_overlaps:
        print("TEXT-IMAGE OVERLAPS:", img_overlaps)
    else:
        print("TEXT-IMAGE OVERLAP CHECK: 0 overlaps")

    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Cách chạy: python scripts/thesis_fig_ch2_pipeline.py <out.png>")
    draw_fig_2_1(Path(sys.argv[1]))
