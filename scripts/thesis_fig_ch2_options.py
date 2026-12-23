"""Vẽ 3 phương án giao diện học thuật khác biệt cho Hình 2.1 (HTML/CSS + inline SVG ->
Playwright Chromium headless @ 3x DPR -> Pillow 300 dpi, rộng đúng 16,00 cm = 1890 px).

KHÔNG ghi đè h2-1-data-pipeline.png hay tệp chương; xuất ra:
  docs/tieu-luan/hinh/phuong-an-h2-1/opt-a-editorial.png
  docs/tieu-luan/hinh/phuong-an-h2-1/opt-b-ieee-schematic.png
  docs/tieu-luan/hinh/phuong-an-h2-1/opt-c-prisma-funnel.png
  docs/tieu-luan/hinh/phuong-an-h2-1/so-sanh-3-phuong-an.png

Chạy bằng Python hệ thống (đã cài sẵn playwright, PIL, cv2, numpy):
  python -X utf8 scripts/thesis_fig_ch2_options.py [gray_out_dir]

Tất cả ảnh mẫu thật đều được xác minh bằng assert không thuộc tập test (0 ảnh test).
"""
import base64
import csv
import io
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W_CSS = 630
DPR = 3
TARGET_W_PX = W_CSS * DPR  # 1890 px = 16.00 cm @ 300 dpi

OUT_DIR = Path("docs/tieu-luan/hinh/phuong-an-h2-1")
FORBIDDEN_PATTERNS = [
    (r"\bAI\b", "AI"),
    (r"\btôi\b", "tôi"),
    (r"người dùng", "người dùng"),
    (r"\btác giả\b", "tác giả"),
    (r"tỷ lệ", "tỷ lệ"),
    (r"[A-Za-z]:\\", "internal drive path"),
]


def _read_rgb(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _crop_around_aspect(img: np.ndarray, cx_frac: float, cy_frac: float, span_w_frac: float, target_ratio: float):
    """Cắt khung con quanh (cx_frac, cy_frac) giữ đúng tỉ lệ target_ratio (w/h)."""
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


def _load_verified_samples() -> dict:
    """Đọc và xác minh 100% mẫu ảnh không thuộc tập test (0 ảnh test, 0 siêu dữ liệu test)."""
    vnlp_base = Path(
        "D:/TLCN/derived/vnlp-yolo/"
        "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1"
    )
    ms_vnlp = {}
    with open(vnlp_base / "master_split.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ms_vnlp[r["image_id"][:12]] = r

    # 1. VNLP train sample for source gallery (36C-276.66)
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


def _to_data_uri(rgb: np.ndarray, nearest_scale: int = 1) -> str:
    if nearest_scale > 1:
        h, w = rgb.shape[:2]
        rgb = cv2.resize(rgb, (w * nearest_scale, h * nearest_scale), interpolation=cv2.INTER_NEAREST)
    im = Image.fromarray(rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _prepare_assets(s: dict) -> dict:
    """Chuẩn bị các ảnh mẫu cắt gọn (không méo tỉ lệ) + ảnh zoom có khung GT viền kép sắc nét."""
    sx, sy, _, _ = s["vnlp_src_yolo"]
    vnlp_src_crop, _ = _crop_around_aspect(s["vnlp_src_rgb"], sx - 0.02, sy - 0.03, 0.62, 1.50)
    a9_crop, _ = _crop_around_aspect(s["a9_rgb"], 0.49, 0.57, 0.86, 1.50)

    # Ảnh zoomed 36LD-002.02 với khung GT viền kép (trắng ngoài + xanh lục đậm #0E5A4A trong) ở độ phân giải cao
    H_v, W_v = s["vnlp_rgb"].shape[:2]
    yc_x, yc_y, yw, yh = s["vnlp_yolo"]
    bx1, by1 = (yc_x - yw / 2) * W_v, (yc_y - yh / 2) * H_v
    bx2, by2 = (yc_x + yw / 2) * W_v, (yc_y + yh / 2) * H_v
    vnlp_zoom, (zx, zy, zw, zh) = _crop_around_aspect(s["vnlp_rgb"], yc_x, yc_y - 0.03, 0.56, 1.95)
    scale = 2
    z_hi = cv2.resize(vnlp_zoom, (zw * scale, zh * scale), interpolation=cv2.INTER_CUBIC)
    p1 = (int(round((bx1 - zx) * scale)), int(round((by1 - zy) * scale)))
    p2 = (int(round((bx2 - zx) * scale)), int(round((by2 - zy) * scale)))
    cv2.rectangle(z_hi, p1, p2, (255, 255, 255), thickness=11, lineType=cv2.LINE_AA)
    cv2.rectangle(z_hi, p1, p2, (14, 90, 74), thickness=6, lineType=cv2.LINE_AA)

    nd1_c, _ = _crop_around_aspect(s["nd1_rgb"], 0.45, 0.56, 0.72, 1.06)
    nd2_c, _ = _crop_around_aspect(s["nd2_rgb"], 0.48, 0.56, 0.72, 1.06)

    yolo_vals = f"0 {yc_x:.2f} {yc_y:.2f} {yw:.2f} {yh:.2f}".replace(".", ",")

    return {
        "vnlp_src": _to_data_uri(vnlp_src_crop),
        "vnlp_full": _to_data_uri(s["vnlp_rgb"]),
        "vnlp_bbox": _to_data_uri(z_hi),
        "a8_2r": _to_data_uri(s["a8_2r_rgb"]),
        "a8_1r": _to_data_uri(s["a8_1r_rgb"]),
        "a9": _to_data_uri(a9_crop),
        "nd1": _to_data_uri(nd1_c),
        "nd2": _to_data_uri(nd2_c),
        "bad": _to_data_uri(s["a8_bad_rgb"], nearest_scale=18),
        "yolo_vals": yolo_vals,
        "a8_raw": s["a8_1r_raw"],
        "a8_txt": s["a8_1r_txt"],
    }


# ==============================================================================
# PHƯƠNG ÁN A — Nature / Swiss Editorial Open-Canvas (Không hộp, kẻ chỉ mảnh)
# ==============================================================================
def build_html_option_a(a: dict) -> str:
    # W_CSS = 630, outer pad = 10px -> inner = 610px. Target H_css ~ 374px.
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W_CSS}px;
    background: #FFFFFF;
    color: #141414;
    font-family: "Segoe UI", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: {W_CSS}px;
    padding: 7px 10px 8px 10px;
    background: #FFFFFF;
    position: relative;
  }}
  .mono {{
    font-family: "Consolas", "Cascadia Mono", monospace;
    letter-spacing: -0.35px;
  }}
  /* Masthead */
  .masthead {{
    border-top: 1.8px solid #141414;
    border-bottom: 0.75px solid #D4D4D4;
    padding: 4px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .masthead-title {{
    font-size: 11.2px;
    font-weight: 700;
    letter-spacing: 0.25px;
    color: #141414;
  }}
  .masthead-note {{
    font-size: 10.5px;
    font-style: italic;
    color: #555555;
  }}

  /* Row 1: Open 3-Source Horizontal Gallery */
  .sources {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    padding: 5px 0 2px 0;
  }}
  .src-item {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 0 8px;
  }}
  .src-item:first-child {{ padding-left: 0; }}
  .src-item:last-child {{ padding-right: 0; }}
  .src-item + .src-item {{
    border-left: 0.75px solid #DCDCDC;
  }}
  .src-img {{
    width: 68px;
    height: 45px;
    object-fit: cover;
    border: 0.6px solid #B8B8B8;
    display: block;
    flex-shrink: 0;
  }}
  .src-img-tight {{
    height: 45px;
    width: auto;
    border: 0.6px solid #B8B8B8;
    display: block;
    flex-shrink: 0;
  }}
  .src-meta {{
    display: flex;
    flex-direction: column;
    gap: 1px;
  }}
  .src-name {{
    font-size: 11.4px;
    font-weight: 700;
    color: #141414;
    line-height: 1.14;
  }}
  .src-cnt {{
    font-size: 10.6px;
    color: #222222;
    line-height: 1.15;
  }}
  .src-role {{
    font-size: 10.5px;
    font-style: italic;
    color: #555555;
    line-height: 1.14;
  }}

  /* Collector SVG */
  .collector-svg {{
    display: block;
    width: 610px;
    height: 16px;
  }}

  /* Row 2: 5 Open Unboxed Stages */
  .stages-wrap {{
    position: relative;
    padding-bottom: 4px;
  }}
  .spine-svg {{
    display: block;
    width: 610px;
    height: 17px;
  }}
  .stages-grid {{
    display: grid;
    grid-template-columns: 110px 136px 128px 118px 118px;
    column-gap: 0px;
    align-items: start;
  }}
  .stage {{
    padding: 0 5px;
  }}
  .stage:first-child {{ padding-left: 0; }}
  .stage:last-child {{ padding-right: 0; }}
  .st-title {{
    font-size: 11.2px;
    font-weight: 700;
    color: #141414;
    line-height: 1.16;
    margin-top: 1px;
  }}
  .st-ref {{
    font-size: 10.5px;
    font-style: italic;
    color: #555555;
    line-height: 1.16;
    margin-bottom: 5px;
  }}
  .st-body {{
    font-size: 10.5px;
    color: #262626;
    line-height: 1.25;
  }}
  .ev-photo {{
    display: block;
    border: 0.6px solid #9A9A9A;
  }}
  .hairline {{
    border: none;
    border-top: 0.75px solid #DCDCDC;
    margin: 4px 0;
  }}
  .nd-row {{
    display: flex;
    align-items: center;
    margin-bottom: 4px;
  }}
  .bad-row {{
    display: flex;
    align-items: center;
    gap: 5px;
    margin-top: 2px;
  }}
  .bad-img {{
    width: 27px;
    height: 18px;
    image-rendering: pixelated;
    border: 1px solid #8C2D19;
    display: block;
    flex-shrink: 0;
  }}
  .crimson {{ color: #8C2D19; }}
  .release-band {{
    border-top: 3px double #141414;
    border-bottom: 3px double #141414;
    padding: 4px 2px;
    margin-top: 2px;
  }}
  .release-title {{
    font-size: 11.4px;
    font-weight: 700;
    color: #141414;
    line-height: 1.18;
  }}
  .release-sub {{
    font-size: 10.5px;
    color: #333333;
    line-height: 1.22;
    margin-top: 1px;
  }}

  /* Row 3: Open Governance Footer */
  .footer-leaders {{
    display: block;
    width: 610px;
    height: 19px;
  }}
  .footer-grid {{
    display: grid;
    grid-template-columns: 320px 1fr;
    column-gap: 16px;
    padding-top: 4px;
  }}
  .gov-title {{
    font-size: 11px;
    font-weight: 700;
    color: #141414;
    line-height: 1.2;
    margin-bottom: 2px;
  }}
  .gov-body {{
    font-size: 10.5px;
    color: #333333;
    line-height: 1.24;
  }}
  .gov-right {{
    border-left: 2.5px solid #8C2D19;
    padding-left: 9px;
  }}
</style>
</head>
<body>
<div class="canvas">
  <div class="masthead">
    <div class="masthead-title">QUY TRÌNH XỬ LÝ BA BỘ NGUỒN CHÍNH (MỤC 2.2–2.5)</div>
    <div class="masthead-note">Nguồn bổ sung: mục 2.6</div>
  </div>

  <!-- Row 1: Open 3-Source Horizontal Gallery -->
  <div class="sources">
    <div class="src-item">
      <img class="src-img" src="{a['vnlp_src']}" alt="VNLP">
      <div class="src-meta">
        <div class="src-name">VNLP</div>
        <div class="src-cnt">37.297 ảnh</div>
        <div class="src-role">phát hiện · chỉ đọc</div>
      </div>
    </div>
    <div class="src-item">
      <img class="src-img-tight" src="{a['a8_2r']}" alt="archive8">
      <div class="src-meta">
        <div class="src-name">archive8</div>
        <div class="src-cnt">12.190 ảnh</div>
        <div class="src-role">nhận dạng · chỉ đọc</div>
      </div>
    </div>
    <div class="src-item">
      <img class="src-img" src="{a['a9']}" alt="archive9">
      <div class="src-meta">
        <div class="src-name">archive9</div>
        <div class="src-cnt">5.076 ảnh</div>
        <div class="src-role">bổ sung · chỉ đọc</div>
      </div>
    </div>
  </div>

  <!-- Collector rule converging 3 sources unambiguously down into Step 01 -->
  <svg class="collector-svg" viewBox="0 0 610 16">
    <defs>
      <marker id="arrA" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#222222"/>
      </marker>
    </defs>
    <line x1="95" y1="1" x2="95" y2="5.5" stroke="#777777" stroke-width="0.85"/>
    <line x1="305" y1="1" x2="305" y2="5.5" stroke="#777777" stroke-width="0.85"/>
    <line x1="515" y1="1" x2="515" y2="5.5" stroke="#777777" stroke-width="0.85"/>
    <line x1="8" y1="5.5" x2="515" y2="5.5" stroke="#777777" stroke-width="0.85"/>
    <line x1="8" y1="5.5" x2="8" y2="14.5" stroke="#222222" stroke-width="0.95" marker-end="url(#arrA)"/>
  </svg>

  <!-- Row 2: Continuous Progress Spine 01 -> 02 -> 03 -> 04 -> 05 + 5 Unboxed Stages -->
  <div class="stages-wrap">
    <svg class="spine-svg" viewBox="0 0 610 17">
      <defs>
        <marker id="arrS" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M0,1 L7,4 L0,7 z" fill="#222222"/>
        </marker>
      </defs>
      <!-- Numerals aligned with the 5 column left edges: 0, 115, 251, 379, 497 -->
      <text x="0" y="13" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="#141414">01</text>
      <line x1="21" y1="8.5" x2="110" y2="8.5" stroke="#333333" stroke-width="0.95" marker-end="url(#arrS)"/>

      <text x="115" y="13" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="#141414">02</text>
      <line x1="136" y1="8.5" x2="246" y2="8.5" stroke="#333333" stroke-width="0.95" marker-end="url(#arrS)"/>

      <text x="251" y="13" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="#141414">03</text>
      <line x1="272" y1="8.5" x2="374" y2="8.5" stroke="#333333" stroke-width="0.95" marker-end="url(#arrS)"/>

      <text x="379" y="13" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="#141414">04</text>
      <line x1="400" y1="8.5" x2="492" y2="8.5" stroke="#333333" stroke-width="0.95" marker-end="url(#arrS)"/>

      <text x="497" y="13" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="#141414">05</text>
      <line x1="518" y1="8.5" x2="609" y2="8.5" stroke="#CCCCCC" stroke-width="0.85"/>
    </svg>

    <div class="stages-grid">
      <!-- 01 -->
      <div class="stage">
        <div class="st-title">Kiểm tra nguồn</div>
        <div class="st-ref">mục 2.2</div>
        <img class="ev-photo" src="{a['vnlp_full']}" style="width:94px; height:70.5px; margin-bottom:4px;" alt="VNLP full">
        <div class="st-body">
          <div style="font-style:italic; color:#555555;">640×480 JPG</div>
          <div>Giải mã · SHA-256</div>
          <div>Tọa độ xyxy</div>
          <div>Mẫu 120 ảnh/bộ</div>
        </div>
      </div>

      <!-- 02 -->
      <div class="stage">
        <div class="st-title">Chuẩn hóa nhãn</div>
        <div class="st-ref">mục 2.3.1</div>
        <img class="ev-photo" src="{a['vnlp_bbox']}" style="width:116px; height:57px; margin-bottom:3px;" alt="VNLP GT bbox">
        <div class="st-body">
          <div style="font-weight:600;">xyxy → YOLO lớp 0</div>
          <div class="mono" style="font-size:10.5px;">{a['yolo_vals']}</div>
        </div>
        <hr class="hairline">
        <img class="ev-photo" src="{a['a8_1r']}" style="width:96px; height:auto; margin-bottom:3px;" alt="archive8 crop">
        <div class="st-body">
          <div class="mono" style="font-size:10.5px;">{a['a8_raw']} → {a['a8_txt']}</div>
          <div style="font-style:italic; color:#555555;">NFC (giữ Đ ≠ D)</div>
        </div>
      </div>

      <!-- 03 -->
      <div class="stage">
        <div class="st-title">Gom nhóm &amp; loại bỏ</div>
        <div class="st-ref">mục 2.2.2, 2.3.2</div>
        <div class="nd-row">
          <img class="ev-photo" src="{a['nd1']}" style="width:49px; height:45px; object-fit:cover;" alt="near-dup 1">
          <svg width="20" height="45" viewBox="0 0 20 45" style="display:block; flex-shrink:0;">
            <line x1="3" y1="22.5" x2="17" y2="22.5" stroke="#141414" stroke-width="1.2"/>
            <circle cx="3.5" cy="22.5" r="2.2" fill="#141414"/>
            <circle cx="16.5" cy="22.5" r="2.2" fill="#141414"/>
          </svg>
          <img class="ev-photo" src="{a['nd2']}" style="width:49px; height:45px; object-fit:cover;" alt="near-dup 2">
        </div>
        <div class="st-body">
          <div>Trùng byte, pHash ≤ 12</div>
          <div>hoặc cùng biển số</div>
        </div>
        <hr class="hairline">
        <div class="bad-row">
          <img class="bad-img" src="{a['bad']}" alt="excluded 9x6">
          <div class="st-body">
            <div class="crimson" style="font-weight:700;">Loại / cách ly</div>
            <div>Mờ 9×6 px,<br>trùng, lỗi khung</div>
          </div>
        </div>
      </div>

      <!-- 04 -->
      <div class="stage">
        <div class="st-title">Chia theo nhóm</div>
        <div class="st-ref">mục 2.3.2</div>
        <!-- True proportional 80 / 10 / 10 horizontal bar + clean external callouts -->
        <svg width="108" height="78" viewBox="0 0 108 78" style="display:block; margin-top:3px;">
          <defs>
            <pattern id="hatchA" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="5" stroke="#8C2D19" stroke-width="1.2"/>
            </pattern>
          </defs>
          <!-- 80% = 84px (x=1..85), 10% = 11px (x=85..96), 10% = 11px (x=96..107) -->
          <rect x="1" y="3" width="84" height="23" fill="#222222"/>
          <text x="43" y="18" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.8" font-weight="700" fill="#FFFFFF">Train 80%</text>
          <rect x="85" y="3" width="11" height="23" fill="#FFFFFF" stroke="#222222" stroke-width="1"/>
          <rect x="96" y="3" width="11" height="23" fill="url(#hatchA)" stroke="#8C2D19" stroke-width="1" stroke-dasharray="2.5,1.5"/>

          <polyline points="90.5,27 90.5,42 80,42" fill="none" stroke="#444444" stroke-width="0.8"/>
          <text x="77" y="45.5" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="600" fill="#222222">Val 10%</text>

          <polyline points="101.5,27 101.5,64 93,64" fill="none" stroke="#8C2D19" stroke-width="0.85"/>
          <text x="90" y="67.5" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" fill="#8C2D19">Test 10% (khóa)</text>
        </svg>
        <div class="st-body" style="margin-top:5px;">
          <div>Nguyên nhóm 1 tập</div>
          <div style="font-weight:700; color:#141414;">Giao nhóm = 0</div>
        </div>
      </div>

      <!-- 05 -->
      <div class="stage">
        <div class="st-title">Xuất bản &amp; kiểm tra</div>
        <div class="st-ref">mục 2.3.1, 2.7</div>
        <div class="st-body">
          <div>Khớp ảnh–nhãn</div>
          <div>Đối chiếu SHA-256</div>
          <div>0 mã test trong gói</div>
        </div>
        <svg width="110" height="15" viewBox="0 0 110 15" style="display:block; margin:2px 0;">
          <defs>
            <marker id="arrD5" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
              <path d="M0,1 L7,4 L0,7 z" fill="#222222"/>
            </marker>
          </defs>
          <line x1="18" y1="1" x2="18" y2="13" stroke="#222222" stroke-width="0.95" marker-end="url(#arrD5)"/>
        </svg>
        <div class="release-band">
          <div class="release-title">Phiên bản mới</div>
          <div class="release-sub">Phát hiện &amp; nhận dạng</div>
          <div class="release-sub" style="font-style:italic; color:#555555;">bất biến, truy vết đủ</div>
        </div>
      </div>
    </div>
  </div>

  <!-- Row 3: Open Governance Footer with single dashed rule + crisp upward dashed arrows to 02, 03, 04, 05 -->
  <svg class="footer-leaders" viewBox="0 0 610 19">
    <defs>
      <marker id="arrF" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#555555"/>
      </marker>
      <marker id="arrFC" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#8C2D19"/>
      </marker>
    </defs>
    <line x1="0" y1="17.5" x2="610" y2="17.5" stroke="#888888" stroke-width="0.9" stroke-dasharray="4,3"/>
    <line x1="178" y1="17.5" x2="178" y2="2" stroke="#555555" stroke-width="0.85" stroke-dasharray="2.5,2" marker-end="url(#arrF)"/>
    <line x1="310" y1="17.5" x2="310" y2="2" stroke="#555555" stroke-width="0.85" stroke-dasharray="2.5,2" marker-end="url(#arrF)"/>
    <line x1="433" y1="17.5" x2="433" y2="2" stroke="#8C2D19" stroke-width="0.85" stroke-dasharray="2.5,2" marker-end="url(#arrFC)"/>
    <line x1="551" y1="17.5" x2="551" y2="2" stroke="#8C2D19" stroke-width="0.85" stroke-dasharray="2.5,2" marker-end="url(#arrFC)"/>
  </svg>
  <div class="footer-grid">
    <div>
      <div class="gov-title">Duyệt nhãn bằng ứng dụng duyệt ảnh (mục 2.4)</div>
      <div class="gov-body">Kiểm thủ công ca rủi ro; tách riêng nhãn đề xuất, chưa kiểm thủ công khỏi nhãn đã xác nhận.</div>
    </div>
    <div class="gov-right">
      <div class="gov-title crimson">Tập test: khóa từ đầu (mục 2.3.2)</div>
      <div class="gov-body">Không đọc ảnh, nhãn khi phát triển; chỉ mở đúng một lần sau khi chốt mô hình.</div>
    </div>
  </div>
</div>
</body>
</html>"""


# ==============================================================================
# PHƯƠNG ÁN B — IEEE TPAMI / TikZ Sharp-Corner 2-Swimlane Schematic
# ==============================================================================
def build_html_option_b(a: dict) -> str:
    # Exact 630 x 366 px CSS SVG+HTML engineering schematic, border-radius: 0px EVERYWHERE!
    # Vertical lane labels rendered via SVG rotate(-90) so Vietnamese diacritics (Ể, Ồ, Ữ) are 100% razor-sharp!
    # Outer frame: x=6..624 (w=618), y=6..360 (h=354).
    # Lane header strip: x=6..30 (w=24).
    # Upper swimlane: y=6..270 (h=264, #FFFFFF). Lower swimlane: y=270..360 (h=90, #F4F5F7).
    # Inside upper lane:
    #   Data stores: x=38..134 (w=96). Bus: x=134..148 (14px).
    #   5 process columns: x=148..618 (w=470), widths=[82, 102, 92, 82, 80] (sum=438), 4 gaps=8px (32px).
    #   Centers: c0=189, c1=289, c2=394, c3=489, c4=578.
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; border-radius: 0px !important; }}
  html, body {{
    width: {W_CSS}px;
    background: #FFFFFF;
    color: #111111;
    font-family: Arial, Helvetica, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: {W_CSS}px;
    height: 366px;
    background: #FFFFFF;
    position: relative;
  }}
  .mono {{
    font-family: "Consolas", "Cascadia Mono", monospace;
    letter-spacing: -0.25px;
  }}
  .abs {{ position: absolute; }}

  /* Outer sharp swimlane frame */
  .lane-top {{
    left: 6px; top: 6px; width: 618px; height: 264px;
    background: #FFFFFF;
    border: 1px solid #222222;
  }}
  .lane-bot {{
    left: 6px; top: 270px; width: 618px; height: 90px;
    background: #F4F5F7;
    border-left: 1px solid #222222;
    border-right: 1px solid #222222;
    border-bottom: 1px solid #222222;
  }}
  .lane-hdr-top {{
    left: 6px; top: 6px; width: 24px; height: 264px;
    border-right: 1px solid #888888;
    background: #F8F9FA;
  }}
  .lane-hdr-bot {{
    left: 6px; top: 270px; width: 24px; height: 90px;
    border-right: 1px solid #888888;
    background: #E9ECEF;
  }}

  /* Stacked-sheet read-only data store symbols */
  .store-wrap {{
    position: absolute;
    width: 96px;
    height: 45px;
  }}
  .store-back {{
    position: absolute;
    left: 3px; top: -3px;
    width: 93px; height: 43px;
    background: #F2F3F5;
    border: 0.9px solid #555555;
  }}
  .store-front {{
    position: absolute;
    left: 0; top: 0;
    width: 93px; height: 43px;
    background: #FFFFFF;
    border: 1px solid #111111;
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 3px 4px;
  }}
  .store-img {{
    width: 33px; height: 25px;
    object-fit: cover;
    border: 0.6px solid #777777;
    display: block;
    flex-shrink: 0;
  }}
  .store-img-tight {{
    height: 25px; width: auto;
    border: 0.6px solid #777777;
    display: block;
    flex-shrink: 0;
  }}
  .store-txt {{
    font-size: 10.5px;
    line-height: 1.15;
  }}
  .store-name {{ font-weight: 700; color: #111111; }}
  .store-cnt {{ color: #333333; }}

  /* Top sharp process blocks */
  .proc {{
    position: absolute;
    top: 15px;
    height: 46px;
    background: #FFFFFF;
    border: 1.1px solid #111111;
    border-top: 2.5px solid #2C3E50;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 2px 3px;
  }}
  .proc-t {{
    font-size: 10.6px;
    font-weight: 700;
    color: #111111;
    line-height: 1.14;
  }}
  .proc-s {{
    font-size: 10.5px;
    font-style: italic;
    color: #4A4A4A;
    line-height: 1.12;
    margin-top: 1px;
  }}

  /* Evidence panels below process blocks */
  .ev {{
    position: absolute;
    top: 74px;
    font-size: 10.5px;
    line-height: 1.20;
    color: #222222;
  }}
  .ev-img {{
    display: block;
    border: 0.7px solid #444444;
  }}
  .sink-box {{
    border: 1px dashed #2C3E50;
    background: #FFFFFF;
    padding: 4px 4px;
    margin-top: 14px;
  }}
  .split-bar {{
    width: 82px;
    text-align: center;
    font-size: 10.5px;
    font-weight: 700;
    line-height: 1.14;
    margin-bottom: 5px;
  }}
  .split-tr {{
    background: #2C3E50;
    color: #FFFFFF;
    border: 1px solid #111111;
    height: 27px;
    display: flex; align-items: center; justify-content: center;
  }}
  .split-va {{
    background: #FFFFFF;
    color: #111111;
    border: 1px solid #111111;
    height: 27px;
    display: flex; align-items: center; justify-content: center;
  }}
  .split-te {{
    background: #FFFFFF;
    color: #111111;
    border: 1px dashed #111111;
    height: 32px;
    display: flex; align-items: stretch;
  }}
  .split-te-hatch {{
    width: 10px;
    flex-shrink: 0;
    border-right: 0.7px solid #2C3E50;
    background: repeating-linear-gradient(
      -45deg,
      #FFFFFF,
      #FFFFFF 2.2px,
      #2C3E50 2.2px,
      #2C3E50 3.4px
    );
  }}
  .split-te-txt {{
    flex: 1;
    display: flex; align-items: center; justify-content: center;
  }}
  .double-out {{
    border: 1.5px solid #111111;
    background: #FFFFFF;
    padding: 2px;
  }}
  .double-in {{
    border: 0.75px solid #555555;
    padding: 5px 4px;
    text-align: center;
  }}

  /* Lower swimlane control boxes */
  .ctrl-box {{
    position: absolute;
    top: 282px;
    height: 68px;
    background: #FFFFFF;
    border: 1px dashed #333333;
    padding: 6px 9px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .ctrl-t {{
    font-size: 10.8px;
    font-weight: 700;
    color: #111111;
    line-height: 1.18;
    margin-bottom: 3px;
  }}
  .ctrl-b {{
    font-size: 10.5px;
    color: #333333;
    line-height: 1.22;
  }}
</style>
</head>
<body>
<div class="canvas">
  <div class="abs lane-top"></div>
  <div class="abs lane-bot"></div>
  <div class="abs lane-hdr-top"></div>
  <div class="abs lane-hdr-bot"></div>

  <!-- SVG Layer for vertical lane titles (crisp Vietnamese rotate(-90)), 90-deg orthogonal connectors, bus & dashed arrows -->
  <svg class="abs" style="left:0; top:0; width:{W_CSS}px; height:366px; pointer-events:none; z-index:4;" viewBox="0 0 {W_CSS} 366">
    <defs>
      <marker id="arrB" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#111111"/>
      </marker>
      <marker id="arrB2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#2C3E50"/>
      </marker>
    </defs>

    <!-- Crisp SVG rotated vertical lane titles (zero writing-mode diacritic clipping) -->
    <text transform="translate(21.5, 138) rotate(-90)" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.5" fill="#2C3E50">LUỒNG DỮ LIỆU CHÍNH</text>
    <text transform="translate(21.5, 315) rotate(-90)" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.5" fill="#2C3E50">KIỂM SOÁT</text>

    <!-- Orthogonal collector bus from 3 stacked stores (y=38, 102, 166) to proc 1 left edge (x=148, y=38) -->
    <polyline points="131,38 147,38" fill="none" stroke="#111111" stroke-width="1" marker-end="url(#arrB)"/>
    <polyline points="131,102 139,102 139,38" fill="none" stroke="#111111" stroke-width="1"/>
    <polyline points="131,166 139,166 139,102" fill="none" stroke="#111111" stroke-width="1"/>

    <!-- 4 horizontal 90-deg arrows between top process blocks (y=38) -->
    <line x1="230" y1="38" x2="237" y2="38" stroke="#111111" stroke-width="1" marker-end="url(#arrB)"/>
    <line x1="340" y1="38" x2="347" y2="38" stroke="#111111" stroke-width="1" marker-end="url(#arrB)"/>
    <line x1="440" y1="38" x2="447" y2="38" stroke="#111111" stroke-width="1" marker-end="url(#arrB)"/>
    <line x1="530" y1="38" x2="537" y2="38" stroke="#111111" stroke-width="1" marker-end="url(#arrB)"/>

    <!-- Dotted vertical callout stems from process blocks (y=61) to evidence panels (y=74) -->
    <line x1="189" y1="61" x2="189" y2="74" stroke="#555555" stroke-width="0.9" stroke-dasharray="2,2"/>
    <line x1="289" y1="61" x2="289" y2="74" stroke="#555555" stroke-width="0.9" stroke-dasharray="2,2"/>
    <line x1="394" y1="61" x2="394" y2="74" stroke="#555555" stroke-width="0.9" stroke-dasharray="2,2"/>
    <line x1="489" y1="61" x2="489" y2="74" stroke="#555555" stroke-width="0.9" stroke-dasharray="2,2"/>
    <line x1="578" y1="61" x2="578" y2="74" stroke="#555555" stroke-width="0.9" stroke-dasharray="2,2"/>

    <!-- Explicit downward branch arrow inside Col 3 to Loại/cách ly sink -->
    <line x1="394" y1="152" x2="394" y2="165" stroke="#2C3E50" stroke-width="1" marker-end="url(#arrB2)"/>

    <!-- Dashed 90-deg upward arrows from Lower Swimlane Control 1 (top=282) up to [2] & [3] -->
    <line x1="289" y1="282" x2="289" y2="255" stroke="#333333" stroke-width="0.95" stroke-dasharray="3.5,2.5" marker-end="url(#arrB)"/>
    <line x1="394" y1="282" x2="394" y2="223" stroke="#333333" stroke-width="0.95" stroke-dasharray="3.5,2.5" marker-end="url(#arrB)"/>

    <!-- Dashed 90-deg upward arrows from Lower Swimlane Control 2 (top=282) up to [4] & [5] -->
    <line x1="489" y1="282" x2="489" y2="202" stroke="#2C3E50" stroke-width="0.95" stroke-dasharray="3.5,2.5" marker-end="url(#arrB2)"/>
    <line x1="578" y1="282" x2="578" y2="210" stroke="#2C3E50" stroke-width="0.95" stroke-dasharray="3.5,2.5" marker-end="url(#arrB2)"/>
  </svg>

  <!-- Left Stacked-Sheet Data Stores (x=38) -->
  <div class="store-wrap" style="left:38px; top:17px;">
    <div class="store-back"></div>
    <div class="store-front">
      <img class="store-img" src="{a['vnlp_src']}" alt="VNLP">
      <div class="store-txt"><div class="store-name">VNLP</div><div class="store-cnt">37.297</div></div>
    </div>
  </div>
  <div class="store-wrap" style="left:38px; top:81px;">
    <div class="store-back"></div>
    <div class="store-front">
      <img class="store-img-tight" src="{a['a8_2r']}" alt="archive8">
      <div class="store-txt"><div class="store-name">archive8</div><div class="store-cnt">12.190</div></div>
    </div>
  </div>
  <div class="store-wrap" style="left:38px; top:145px;">
    <div class="store-back"></div>
    <div class="store-front">
      <img class="store-img" src="{a['a9']}" alt="archive9">
      <div class="store-txt"><div class="store-name">archive9</div><div class="store-cnt">5.076</div></div>
    </div>
  </div>
  <div class="abs" style="left:38px; top:200px; width:96px; font-size:10.5px; font-style:italic; color:#4A4A4A; line-height:1.26;">
    Nguồn chỉ đọc.<br>Bổ sung: mục 2.6.
  </div>

  <!-- Top Spine: 5 Sharp Rectangular Process Blocks -->
  <div class="proc" style="left:148px; width:82px;">
    <div class="proc-t">1. Kiểm tra<br>nguồn</div>
    <div class="proc-s">mục 2.2</div>
  </div>
  <div class="proc" style="left:238px; width:102px;">
    <div class="proc-t">2. Chuẩn hóa<br>nhãn</div>
    <div class="proc-s">mục 2.3.1</div>
  </div>
  <div class="proc" style="left:348px; width:92px;">
    <div class="proc-t">3. Gom nhóm<br>&amp; loại</div>
    <div class="proc-s">2.2.2, 2.3.2</div>
  </div>
  <div class="proc" style="left:448px; width:82px;">
    <div class="proc-t">4. Chia theo<br>nhóm</div>
    <div class="proc-s">mục 2.3.2</div>
  </div>
  <div class="proc" style="left:538px; width:80px;">
    <div class="proc-t">5. Xuất bản<br>&amp; kiểm</div>
    <div class="proc-s">2.3.1, 2.7</div>
  </div>

  <!-- Evidence Row directly below each process block -->
  <!-- Below [1] -->
  <div class="ev" style="left:148px; width:82px; text-align:center;">
    <img class="ev-img" src="{a['vnlp_full']}" style="width:82px; height:61.5px; margin-bottom:4px;" alt="VNLP full">
    <div style="font-style:italic; color:#4A4A4A;">640×480 JPG</div>
    <div style="margin-top:2px;">Giải mã ảnh</div>
    <div>SHA-256</div>
    <div>Tọa độ xyxy</div>
    <div>Mẫu 120/bộ</div>
  </div>

  <!-- Below [2] -->
  <div class="ev" style="left:238px; width:102px; text-align:center;">
    <img class="ev-img" src="{a['vnlp_bbox']}" style="width:100px; height:50px; margin:0 auto 3px auto;" alt="VNLP bbox">
    <div style="font-weight:700; color:#2C3E50;">YOLO lớp 0</div>
    <div class="mono" style="font-size:10.5px; line-height:1.16;">0 0,48 0,66<br>0,27 0,20</div>
    <div style="border-top:0.75px solid #CCCCCC; margin:4px 4px;"></div>
    <img class="ev-img" src="{a['a8_1r']}" style="width:90px; height:auto; margin:0 auto 2px auto;" alt="archive8">
    <div class="mono" style="font-size:10.5px; line-height:1.16;">{a['a8_raw']}<br>→ {a['a8_txt']}</div>
    <div style="font-style:italic; color:#4A4A4A;">NFC (Đ ≠ D)</div>
  </div>

  <!-- Below [3] -->
  <div class="ev" style="left:348px; width:92px; text-align:center;">
    <div style="display:flex; align-items:center; justify-content:center; margin-bottom:3px;">
      <img class="ev-img" src="{a['nd1']}" style="width:37px; height:35px; object-fit:cover;" alt="nd1">
      <svg width="16" height="35" viewBox="0 0 16 35" style="display:block; flex-shrink:0;">
        <line x1="2" y1="17.5" x2="14" y2="17.5" stroke="#111111" stroke-width="1.2"/>
        <circle cx="2.5" cy="17.5" r="2" fill="#111111"/>
        <circle cx="13.5" cy="17.5" r="2" fill="#111111"/>
      </svg>
      <img class="ev-img" src="{a['nd2']}" style="width:37px; height:35px; object-fit:cover;" alt="nd2">
    </div>
    <div>Trùng byte,</div>
    <div>pHash ≤ 12,</div>
    <div>cùng biển số</div>
    <div class="sink-box" style="text-align:left;">
      <div style="font-weight:700; color:#2C3E50; margin-bottom:3px; text-align:center;">Loại / cách ly</div>
      <div style="display:flex; align-items:center; gap:4px;">
        <img src="{a['bad']}" style="width:22px; height:15px; image-rendering:pixelated; border:0.8px solid #2C3E50; flex-shrink:0;" alt="9x6">
        <div style="line-height:1.14;">Mờ 9×6 px,<br>trùng, lỗi</div>
      </div>
    </div>
  </div>

  <!-- Below [4] -->
  <div class="ev" style="left:448px; width:82px; text-align:center;">
    <div class="split-bar split-tr">Train 80%</div>
    <div class="split-bar split-va">Val 10%</div>
    <div class="split-bar split-te">
      <div class="split-te-hatch"></div>
      <div class="split-te-txt">Test 10%<br>(khóa)</div>
    </div>
    <div style="font-weight:700; color:#2C3E50; margin-top:6px;">Giao nhóm = 0</div>
  </div>

  <!-- Below [5] -->
  <div class="ev" style="left:538px; width:80px;">
    <div class="double-out">
      <div class="double-in">
        <div style="font-weight:700; color:#111111; line-height:1.16;">Phiên bản<br>mới</div>
        <div style="border-top:0.75px solid #BBBBBB; margin:4px 2px;"></div>
        <div style="line-height:1.20;">Phát hiện &amp;<br>nhận dạng</div>
        <div style="border-top:0.75px solid #DDDDDD; margin:4px 2px;"></div>
        <div style="color:#4A4A4A; line-height:1.20;">Hồ sơ &amp;<br>SHA-256</div>
        <div style="font-weight:700; color:#2C3E50; margin-top:3px;">0 mã test</div>
      </div>
    </div>
  </div>

  <!-- Lower Swimlane: 2 Sharp Dashed Control Rectangles -->
  <div class="ctrl-box" style="left:148px; width:256px;">
    <div class="ctrl-t">Duyệt nhãn — ứng dụng duyệt ảnh (mục 2.4)</div>
    <div class="ctrl-b">Kiểm thủ công ca rủi ro; tách riêng nhãn đề xuất, chưa kiểm thủ công khỏi nhãn đã xác nhận.</div>
  </div>

  <div class="ctrl-box" style="left:414px; width:204px; border-left:3px solid #2C3E50;">
    <div class="ctrl-t" style="color:#2C3E50;">Tập test: khóa từ đầu (mục 2.3.2)</div>
    <div class="ctrl-b">Không đọc khi phát triển; chỉ mở đúng một lần sau khi chốt mô hình.</div>
  </div>
</div>
</body>
</html>"""


# ==============================================================================
# PHƯƠNG ÁN C — PRISMA 2020 / DataComp Vertical Curation Flow + Right Off-Ramps
# ==============================================================================
def build_html_option_c(a: dict) -> str:
    # W_CSS = 630, H_CSS = 486 px (~12.3 cm tall).
    # Uses Times New Roman (100% native Vietnamese precomposed glyphs — zero Georgia diacritic gaps!) + Arial + Consolas.
    # Left Column (Main Vertical Spine): x=8..404 (w=396).
    # Right Column (Governance & Exclusion Off-Ramps): x=426..622 (w=196).
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W_CSS}px;
    background: #FFFFFF;
    color: #1A1A1A;
    font-family: Arial, Helvetica, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: {W_CSS}px;
    height: 486px;
    background: #FFFFFF;
    position: relative;
  }}
  .serif {{
    font-family: "Times New Roman", Cambria, serif;
  }}
  .mono {{
    font-family: "Consolas", "Cascadia Mono", monospace;
    letter-spacing: -0.3px;
  }}
  .abs {{ position: absolute; }}

  .panel {{
    position: absolute;
    left: 8px;
    width: 396px;
    border-radius: 2px;
    border: 0.9px solid #333333;
    background: #F7F5F0;
    padding: 6px 8px;
  }}
  .panel-white {{
    background: #FFFFFF;
  }}
  .panel-hdr {{
    font-family: "Times New Roman", Cambria, serif;
    font-size: 12.2px;
    font-weight: 700;
    color: #1A1A1A;
    line-height: 1.18;
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .panel-ref {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 10.5px;
    font-style: italic;
    font-weight: 400;
    color: #555555;
  }}

  /* Right Off-Ramp Panels */
  .ramp {{
    position: absolute;
    left: 426px;
    width: 196px;
    border-radius: 2px;
    background: #FFFFFF;
    border: 0.95px solid #333333;
    padding: 7px 8px;
  }}
  .ramp-hdr {{
    font-family: "Times New Roman", Cambria, serif;
    font-size: 12px;
    font-weight: 700;
    line-height: 1.18;
    margin-bottom: 4px;
  }}
  .ramp-body {{
    font-size: 10.5px;
    line-height: 1.28;
    color: #2A2A2A;
  }}
  .burgundy {{ color: #7C2424; }}

  /* Source tiles inside top panel */
  .src3 {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 7px;
  }}
  .src-tile {{
    display: flex;
    align-items: center;
    gap: 5px;
  }}
  .src-tile + .src-tile {{
    border-left: 0.75px solid #DCDAD2;
    padding-left: 6px;
  }}
  .s-img {{
    width: 44px; height: 32px;
    object-fit: cover;
    border: 0.6px solid #888888;
    display: block;
    flex-shrink: 0;
  }}
  .s-img-tight {{
    height: 32px; width: auto;
    border: 0.6px solid #888888;
    display: block;
    flex-shrink: 0;
  }}

  /* Double-bordered release panel */
  .rel-out {{
    position: absolute;
    left: 8px;
    width: 396px;
    border: 1.5px solid #222222;
    border-radius: 2px;
    background: #FFFFFF;
    padding: 2px;
  }}
  .rel-in {{
    border: 0.75px solid #666666;
    padding: 5px 8px;
  }}
</style>
</head>
<body>
<div class="canvas">
  <!-- SVG Connectors (vertical spine arrows + horizontal PRISMA off-ramps) -->
  <svg class="abs" style="left:0; top:0; width:{W_CSS}px; height:486px; pointer-events:none; z-index:4;" viewBox="0 0 {W_CSS} 486">
    <defs>
      <marker id="arrC" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#222222"/>
      </marker>
      <marker id="arrBurg" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L7,4 L0,7 z" fill="#7C2424"/>
      </marker>
    </defs>

    <!-- Spine vertical arrows at x=206 -->
    <line x1="206" y1="74" x2="206" y2="87" stroke="#222222" stroke-width="1.1" marker-end="url(#arrC)"/>
    <line x1="206" y1="216" x2="206" y2="229" stroke="#222222" stroke-width="1.1" marker-end="url(#arrC)"/>
    <line x1="206" y1="306" x2="206" y2="324" stroke="#222222" stroke-width="1.1" marker-end="url(#arrC)"/>
    <text x="213" y="318" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-style="italic" fill="#555555">nhóm hợp lệ</text>
    <line x1="206" y1="416" x2="206" y2="429" stroke="#222222" stroke-width="1.1" marker-end="url(#arrC)"/>

    <!-- Internal Step 1 -> Step 2 arrow inside Panel 2 (y=158) -->
    <line x1="172" y1="158" x2="187" y2="158" stroke="#222222" stroke-width="1.05" marker-end="url(#arrC)"/>

    <!-- Right Off-Ramp 1: Bidirectional feedback arrows between Step 1-2 (x=404) & Review App (x=426) -->
    <line x1="405" y1="145" x2="425" y2="145" stroke="#222222" stroke-width="1" marker-end="url(#arrC)"/>
    <line x1="425" y1="161" x2="405" y2="161" stroke="#222222" stroke-width="1" marker-end="url(#arrC)"/>

    <!-- Right Off-Ramp 2: Burgundy exclusion arrow from Step 3 (x=404, y=268) -> Exclusion box (x=426) -->
    <line x1="404" y1="268" x2="425" y2="268" stroke="#7C2424" stroke-width="1.15" marker-end="url(#arrBurg)"/>

    <!-- Right Off-Ramp 3: Dashed burgundy seal connectors from Step 4 Test bar (y=366) & Step 5 (y=454) -> Test Lock box -->
    <line x1="404" y1="366" x2="425" y2="366" stroke="#7C2424" stroke-width="1.1" stroke-dasharray="3.5,2.5"/>
    <polyline points="404,454 415,454 415,408 425,408" fill="none" stroke="#7C2424" stroke-width="1.1" stroke-dasharray="3.5,2.5"/>
  </svg>

  <!-- LEFT COLUMN: MAIN VERTICAL CURATION SPINE -->
  <!-- Stage 0: Three Main Sources (y=8..74, h=66) -->
  <div class="panel panel-white" style="top:8px; height:66px;">
    <div class="panel-hdr">
      <span>Đầu vào — Ba bộ nguồn chính (chỉ đọc)</span>
      <span class="panel-ref">nguồn bổ sung: mục 2.6</span>
    </div>
    <div class="src3">
      <div class="src-tile">
        <img class="s-img" src="{a['vnlp_src']}" alt="VNLP">
        <div style="font-size:10.5px; line-height:1.18;"><b>VNLP</b><br>37.297 ảnh</div>
      </div>
      <div class="src-tile">
        <img class="s-img-tight" src="{a['a8_2r']}" alt="archive8">
        <div style="font-size:10.5px; line-height:1.18;"><b>archive8</b><br>12.190 ảnh</div>
      </div>
      <div class="src-tile">
        <img class="s-img" src="{a['a9']}" alt="archive9">
        <div style="font-size:10.5px; line-height:1.18;"><b>archive9</b><br>5.076 ảnh</div>
      </div>
    </div>
  </div>

  <!-- Stage 1 & 2: Kiểm tra nguồn -> Chuẩn hóa nhãn (y=88..216, h=128) -->
  <div class="panel" style="top:88px; height:128px; padding:6px 8px;">
    <div class="panel-hdr" style="margin-bottom:6px;">
      <span>Bước 1 &amp; 2 — Kiểm tra nguồn → Chuẩn hóa nhãn</span>
      <span class="panel-ref">mục 2.2, 2.3.1</span>
    </div>
    <div style="display:flex; justify-content:space-between; align-items:stretch;">
      <!-- Sub-panel 1: w=160 -->
      <div style="width:160px; background:#FFFFFF; border:0.75px solid #CBC7BC; padding:5px 6px;">
        <div style="font-size:10.5px; font-weight:700; margin-bottom:4px;">1. Kiểm tra nguồn</div>
        <div style="display:flex; gap:6px; align-items:center;">
          <img src="{a['vnlp_full']}" style="width:62px; height:46.5px; border:0.6px solid #777777; flex-shrink:0;" alt="VNLP full">
          <div style="font-size:10.5px; line-height:1.22; color:#2A2A2A;">
            640×480<br>Giải mã<br>SHA-256<br>xyxy · mẫu 120
          </div>
        </div>
      </div>
      <!-- Sub-panel 2: w=198 -->
      <div style="width:198px; background:#FFFFFF; border:0.75px solid #CBC7BC; padding:5px 6px;">
        <div style="font-size:10.5px; font-weight:700; margin-bottom:3px;">2. Chuẩn hóa nhãn</div>
        <div style="display:flex; gap:6px; align-items:center; margin-bottom:4px;">
          <img src="{a['vnlp_bbox']}" style="width:76px; height:39px; border:0.6px solid #777777; flex-shrink:0;" alt="VNLP bbox">
          <div style="font-size:10.5px; line-height:1.18;">
            <div style="font-weight:700;">YOLO lớp 0</div>
            <div class="mono">0 0,48 0,66<br>0,27 0,20</div>
          </div>
        </div>
        <div style="display:flex; gap:6px; align-items:center;">
          <img src="{a['a8_1r']}" style="width:64px; height:auto; border:0.6px solid #777777; flex-shrink:0;" alt="a8">
          <div style="font-size:10.5px; line-height:1.15;">
            <div class="mono">{a['a8_raw']} → {a['a8_txt']}</div>
            <div style="font-style:italic; color:#555555;">NFC (giữ Đ ≠ D)</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Stage 3: Gom nhóm liên thông (y=230..306, h=76) -->
  <div class="panel" style="top:230px; height:76px;">
    <div class="panel-hdr" style="margin-bottom:4px;">
      <span>Bước 3 — Gom nhóm liên thông</span>
      <span class="panel-ref">mục 2.2.2, 2.3.2</span>
    </div>
    <div style="display:flex; align-items:center; gap:10px;">
      <div style="display:flex; align-items:center; flex-shrink:0;">
        <img src="{a['nd1']}" style="width:44px; height:41px; object-fit:cover; border:0.6px solid #666666;" alt="nd1">
        <svg width="20" height="41" viewBox="0 0 20 41" style="display:block;">
          <line x1="3" y1="20.5" x2="17" y2="20.5" stroke="#222222" stroke-width="1.2"/>
          <circle cx="3.5" cy="20.5" r="2.2" fill="#222222"/>
          <circle cx="16.5" cy="20.5" r="2.2" fill="#222222"/>
        </svg>
        <img src="{a['nd2']}" style="width:44px; height:41px; object-fit:cover; border:0.6px solid #666666;" alt="nd2">
      </div>
      <div style="font-size:10.5px; line-height:1.26; color:#262626;">
        Nối cạnh nếu <b>trùng byte</b>, <b>pHash ≤ 12</b> hoặc <b>cùng biển số</b>; giữ cả ảnh loại trong đồ thị để chặn cầu rò rỉ.
      </div>
    </div>
  </div>

  <!-- Stage 4: Chia tập theo nhóm — WIDE true proportional 80/10/10 bar + staggered zero-collision callouts (y=325..416, h=91) -->
  <div class="panel" style="top:325px; height:91px;">
    <div class="panel-hdr" style="margin-bottom:4px;">
      <span>Bước 4 — Chia tập theo nhóm</span>
      <span class="panel-ref">mục 2.3.2</span>
    </div>
    <svg width="378" height="62" viewBox="0 0 378 62" style="display:block;">
      <defs>
        <pattern id="hatchC" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="5" stroke="#7C2424" stroke-width="1.25"/>
        </pattern>
      </defs>
      <!-- True proportional 80 / 10 / 10 on 360px bar (x=1..361): 288px + 36px + 36px -->
      <rect x="1" y="1" width="288" height="22" fill="#2B2B2B"/>
      <text x="145" y="15.5" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" font-weight="700" fill="#FFFFFF">Train (80%)</text>
      <rect x="289" y="1" width="36" height="22" fill="#FFFFFF" stroke="#2B2B2B" stroke-width="1"/>
      <text x="307" y="15.5" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="700" fill="#2B2B2B">10%</text>
      <rect x="325" y="1" width="36" height="22" fill="url(#hatchC)" stroke="#7C2424" stroke-width="1" stroke-dasharray="3,2"/>

      <!-- Left invariant note -->
      <text x="1" y="42" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="700" fill="#222222">Nguyên nhóm vào một tập</text>
      <text x="1" y="57" font-family="Arial, Helvetica, sans-serif" font-size="10.5" fill="#444444">Giao nhóm giữa các tập = 0</text>

      <!-- Staggered crisp leader ticks for Validation 10% (tier 1) and Test 10% khóa (tier 2) — ZERO collision! -->
      <polyline points="307,24 307,38 296,38" fill="none" stroke="#444444" stroke-width="0.85"/>
      <text x="292" y="41.5" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="600" fill="#222222">Validation 10%</text>

      <polyline points="343,24 343,54 332,54" fill="none" stroke="#7C2424" stroke-width="0.9"/>
      <text x="328" y="57.5" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="700" fill="#7C2424">Test 10% (khóa)</text>
    </svg>
  </div>

  <!-- Stage 5: Xuất bản & kiểm tra -> Double-bordered release band (y=430..478, h=48) -->
  <div class="rel-out" style="top:430px;">
    <div class="rel-in">
      <div class="panel-hdr" style="margin-bottom:2px;">
        <span>Bước 5 — Phiên bản dữ liệu mới</span>
        <span class="panel-ref">mục 2.3.1, 2.7</span>
      </div>
      <div style="font-size:10.5px; color:#2A2A2A; line-height:1.22;">
        Phát hiện &amp; nhận dạng · Khớp ảnh–nhãn · Hồ sơ + SHA-256 · <b>0 mã test</b>
      </div>
    </div>
  </div>

  <!-- RIGHT COLUMN: ALIGNED PRISMA GOVERNANCE & EXCLUSION OFF-RAMPS -->
  <!-- Off-ramp 1 opposite Bước 1-2 -->
  <div class="ramp" style="top:96px; height:112px;">
    <div class="ramp-hdr">Vòng duyệt nhãn — ứng dụng duyệt ảnh (mục 2.4)</div>
    <div class="ramp-body">
      Kiểm thủ công hàng đợi rủi ro; tách riêng <i>nhãn đề xuất, chưa kiểm thủ công</i> khỏi nhãn đã xác nhận.
    </div>
  </div>

  <!-- Off-ramp 2 opposite Bước 3: Exclusion -->
  <div class="ramp" style="top:230px; height:76px; border-color:#7C2424; border-width:1.1px;">
    <div class="ramp-hdr burgundy">Loại bỏ / cách ly</div>
    <div style="display:flex; align-items:center; gap:7px;">
      <img src="{a['bad']}" style="width:36px; height:24px; image-rendering:pixelated; border:1px solid #7C2424; flex-shrink:0;" alt="9x6">
      <div class="ramp-body" style="line-height:1.22;">
        Mờ 9×6 px, trùng byte, lỗi khung <i>(không huấn luyện)</i>.
      </div>
    </div>
  </div>

  <!-- Off-ramp 3 opposite Bước 4-5: Test Lock -->
  <div class="ramp" style="top:340px; height:128px; border-style:dashed; border-color:#7C2424; border-width:1.1px; border-left:3.2px solid #7C2424;">
    <div class="ramp-hdr burgundy">Tập test: khóa từ đầu<br>(mục 2.3.2)</div>
    <div class="ramp-body">
      Không đọc ảnh hay nhãn khi phát triển mô hình; chỉ mở đúng một lần sau khi chốt mô hình để đo kết quả cuối cùng.
    </div>
  </div>
</div>
</body>
</html>"""


DOM_AUDIT_JS = r"""
() => {
  const root = document.querySelector('.canvas');
  const rr = root.getBoundingClientRect();
  const minFsList = [];
  const textRects = [];
  const overflows = [];
  const outOfBounds = [];
  const allText = [];

  // 1. HTML text nodes via TreeWalker + Range
  const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = tw.nextNode())) {
    const txt = node.nodeValue.trim();
    if (!txt) continue;
    const parent = node.parentElement;
    if (!parent || parent.closest('svg')) continue;
    const cs = getComputedStyle(parent);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const fs = parseFloat(cs.fontSize);
    minFsList.push({ fs, txt: txt.slice(0, 32) });
    allText.push(txt);

    const range = document.createRange();
    range.selectNodeContents(node);
    const rects = Array.from(range.getClientRects()).filter(r => r.width > 0.5 && r.height > 0.5);
    for (const r of rects) {
      textRects.push({ x0: r.left - rr.left, y0: r.top - rr.top, x1: r.right - rr.left, y1: r.bottom - rr.top, txt: txt.slice(0, 28), el: parent });
      if (r.left < rr.left - 0.5 || r.right > rr.right + 0.5 || r.top < rr.top - 0.5 || r.bottom > rr.bottom + 0.5) {
        outOfBounds.push({ txt: txt.slice(0, 28), l: +(r.left - rr.left).toFixed(1), r: +(r.right - rr.left).toFixed(1), t: +(r.top - rr.top).toFixed(1), b: +(r.bottom - rr.top).toFixed(1), W: rr.width, H: rr.height });
      }
    }
    if (parent.clientWidth > 0 && parent.scrollWidth > parent.clientWidth + 1.5) {
      overflows.push({ kind: 'scrollW', txt: txt.slice(0, 28), sw: parent.scrollWidth, cw: parent.clientWidth });
    }
    if (parent.clientHeight > 0 && parent.scrollHeight > parent.clientHeight + 1.5) {
      overflows.push({ kind: 'scrollH', txt: txt.slice(0, 28), sh: parent.scrollHeight, ch: parent.clientHeight });
    }
  }

  // 2. SVG <text> nodes
  for (const el of root.querySelectorAll('svg text')) {
    const txt = (el.textContent || '').trim();
    if (!txt) continue;
    const cs = getComputedStyle(el);
    const fs = parseFloat(cs.fontSize);
    minFsList.push({ fs, txt: txt.slice(0, 32) });
    allText.push(txt);
    const r = el.getBoundingClientRect();
    if (r.width > 0.5 && r.height > 0.5) {
      textRects.push({ x0: r.left - rr.left, y0: r.top - rr.top, x1: r.right - rr.left, y1: r.bottom - rr.top, txt: txt.slice(0, 28), el });
      if (r.left < rr.left - 0.5 || r.right > rr.right + 0.5 || r.top < rr.top - 0.5 || r.bottom > rr.bottom + 0.5) {
        outOfBounds.push({ txt: txt.slice(0, 28), l: +(r.left - rr.left).toFixed(1), r: +(r.right - rr.left).toFixed(1), t: +(r.top - rr.top).toFixed(1), b: +(r.bottom - rr.top).toFixed(1), W: rr.width, H: rr.height });
      }
    }
  }

  // 3. Images
  const imgRects = [];
  for (const img of root.querySelectorAll('img')) {
    const r = img.getBoundingClientRect();
    imgRects.push({ x0: r.left - rr.left, y0: r.top - rr.top, x1: r.right - rr.left, y1: r.bottom - rr.top, alt: img.alt || 'img' });
    if (r.left < rr.left - 0.5 || r.right > rr.right + 0.5 || r.top < rr.top - 0.5 || r.bottom > rr.bottom + 0.5) {
      outOfBounds.push({ txt: 'IMG:' + img.alt, l: +(r.left - rr.left).toFixed(1), r: +(r.right - rr.left).toFixed(1), t: +(r.top - rr.top).toFixed(1), b: +(r.bottom - rr.top).toFixed(1), W: rr.width, H: rr.height });
    }
  }

  // 4. Pairwise collisions
  const overlaps = (a, b, shrinkY = 1.2) => {
    const ax0 = a.x0, ax1 = a.x1, ay0 = a.y0 + shrinkY, ay1 = a.y1 - shrinkY;
    const bx0 = b.x0, bx1 = b.x1, by0 = b.y0 + shrinkY, by1 = b.y1 - shrinkY;
    if (ay1 <= ay0 || by1 <= by0) return false;
    return !(ax1 <= bx0 + 0.5 || bx1 <= ax0 + 0.5 || ay1 <= by0 + 0.5 || by1 <= ay0 + 0.5);
  };

  const ttCollisions = [];
  for (let i = 0; i < textRects.length; i++) {
    for (let j = i + 1; j < textRects.length; j++) {
      if (textRects[i].el === textRects[j].el) continue;
      if (overlaps(textRects[i], textRects[j], 1.4)) {
        ttCollisions.push([textRects[i].txt, textRects[j].txt]);
      }
    }
  }

  const tiCollisions = [];
  for (const tr of textRects) {
    for (const ir of imgRects) {
      if (overlaps(tr, ir, 1.0)) {
        tiCollisions.push([tr.txt, ir.alt]);
      }
    }
  }

  let minFs = { fs: 999, txt: '' };
  for (const item of minFsList) {
    if (item.fs < minFs.fs) minFs = item;
  }

  return {
    width: Math.round(rr.width),
    height: Math.ceil(rr.height),
    minFs,
    overflows,
    outOfBounds,
    ttCollisions,
    tiCollisions,
    fullText: allText.join(' '),
  };
}
"""


def render_option(page, name: str, html: str, out_png: Path, gray_png: Path | None):
    page.set_content(html, wait_until="load")
    page.evaluate("() => document.fonts.ready")
    page.wait_for_timeout(80)

    audit = page.evaluate(DOM_AUDIT_JS)
    w_css, h_css = audit["width"], audit["height"]
    assert w_css == W_CSS, f"{name}: width={w_css} != {W_CSS}"

    leaks = []
    for pat, label in FORBIDDEN_PATTERNS:
        if re.search(pat, audit["fullText"]):
            leaks.append(label)

    raw_bytes = page.screenshot(clip={"x": 0, "y": 0, "width": w_css, "height": h_css}, type="png")
    im = Image.open(io.BytesIO(raw_bytes))
    assert im.size[0] == TARGET_W_PX, f"{name}: px width={im.size[0]} != {TARGET_W_PX}"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, format="PNG", dpi=(300, 300))

    if gray_png is not None:
        gray_png.parent.mkdir(parents=True, exist_ok=True)
        im.convert("L").save(gray_png, format="PNG", dpi=(300, 300))

    h_cm = im.size[1] / 300.0 * 2.54
    min_pt = audit["minFs"]["fs"] * 0.72
    print(f"[{name}] {im.size[0]}x{im.size[1]} px (16.00x{h_cm:.2f} cm @ 300 dpi, H_css={h_css}px) | min_fs={audit['minFs']['fs']:.1f}px ({min_pt:.2f}pt: '{audit['minFs']['txt']}')")
    print(f"   overflows={len(audit['overflows'])} | oob={len(audit['outOfBounds'])} | tt_col={len(audit['ttCollisions'])} | ti_col={len(audit['tiCollisions'])} | forbidden={leaks}")
    if audit["overflows"]:
        print("   OVERFLOWS:", audit["overflows"])
    if audit["outOfBounds"]:
        print("   OOB:", audit["outOfBounds"])
    if audit["ttCollisions"]:
        print("   TT_COL:", audit["ttCollisions"])
    if audit["tiCollisions"]:
        print("   TI_COL:", audit["tiCollisions"])
    return im


def build_contact_sheet(images: list[tuple[str, str, Image.Image]], out_path: Path):
    """Ghép 3 phương án theo chiều dọc trên nền xám nhạt #EAECEF kèm tiêu đề tiếng Việt rõ nét."""
    pad_x = 70
    pad_top = 60
    header_h = 88
    gap_y = 64
    pad_bot = 60

    max_w = max(im.size[0] for _, _, im in images)
    canvas_w = max_w + 2 * pad_x
    canvas_h = pad_top + sum(header_h + im.size[1] for _, _, im in images) + gap_y * (len(images) - 1) + pad_bot

    sheet = Image.new("RGB", (canvas_w, canvas_h), (234, 236, 239))
    draw = ImageDraw.Draw(sheet)

    try:
        font_title = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 44)
        font_sub = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 30)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    y = pad_top
    for title, subtitle, im in images:
        draw.text((pad_x, y), title, fill=(20, 20, 20), font=font_title)
        draw.text((pad_x, y + 48), subtitle, fill=(85, 85, 85), font=font_sub)
        y += header_h
        x = pad_x + (max_w - im.size[0]) // 2
        draw.rectangle([x - 2, y - 2, x + im.size[0] + 1, y + im.size[1] + 1], outline=(180, 184, 190), width=2)
        sheet.paste(im, (x, y))
        y += im.size[1] + gap_y

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", dpi=(300, 300))
    print(f"[contact-sheet] saved {out_path} ({sheet.size[0]}x{sheet.size[1]} px)")
    return sheet


def main():
    gray_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    samples = _load_verified_samples()
    assets = _prepare_assets(samples)

    specs = [
        (
            "opt-a-editorial",
            "Phương án A — Nature / Swiss Editorial (nền trắng mở, không hộp, kẻ chỉ mảnh)",
            "Dải nguồn ngang → trục 01–05 không khung thẻ, thanh tỉ lệ 80/10/10 thật, chữ Segoe UI + Consolas.",
            build_html_option_a(assets),
            OUT_DIR / "opt-a-editorial.png",
            (gray_dir / "opt-a-gray.png") if gray_dir else None,
        ),
        (
            "opt-b-ieee-schematic",
            "Phương án B — IEEE / TikZ Engineering Schematic (2 làn ngang, góc vuông 0 px)",
            "Bản vẽ kỹ thuật 2 làn (Luồng dữ liệu chính / Kiểm soát), ký hiệu kho chồng tờ, mũi tên 90°, Arial + Consolas.",
            build_html_option_b(assets),
            OUT_DIR / "opt-b-ieee-schematic.png",
            (gray_dir / "opt-b-gray.png") if gray_dir else None,
        ),
        (
            "opt-c-prisma-funnel",
            "Phương án C — PRISMA 2020 / DataComp Curation Flow (trục lọc dọc + nhánh rẽ phải)",
            "Bố cục 2 cột bất đối xứng: trục sàng lọc từ trên xuống + nhánh loại bỏ/duyệt nhãn/khóa test ở phải, Times + Arial.",
            build_html_option_c(assets),
            OUT_DIR / "opt-c-prisma-funnel.png",
            (gray_dir / "opt-c-gray.png") if gray_dir else None,
        ),
    ]

    rendered = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
        context = browser.new_context(viewport={"width": W_CSS, "height": 1000}, device_scale_factor=DPR)
        page = context.new_page()
        for name, title, sub, html, out_png, gray_png in specs:
            im = render_option(page, name, html, out_png, gray_png)
            rendered.append((title, sub, im))
        browser.close()

    sheet_out = OUT_DIR / "so-sanh-3-phuong-an.png"
    build_contact_sheet(rendered, sheet_out)
    if gray_dir:
        shutil.copy2(sheet_out, gray_dir / "so-sanh-3-phuong-an.png")


if __name__ == "__main__":
    main()
