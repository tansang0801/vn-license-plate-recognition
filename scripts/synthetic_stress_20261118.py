"""Build deterministic Synthetic Stress-Test OCR dataset (6 tiers x 100 unique vehicles = 600 images).

Strictly isolated output: D:\\ChatGPT\\TLCN-KLTN\\artifacts\\synthetic-stress-20261118\\
Never modifies source datasets, out_20261116*, data/, or artifacts/ai-hard-find-20261116/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from notebooks.ocr_tilt3d.augment3d import motion_blur, perspective_homography, seed_for_image

SEED = 20261118
DEFAULT_LABELS_TSV = REPO_ROOT / "char_yolo_to_text" / "out_20261118_v3" / "labels_vn_clean.tsv"
DEFAULT_IMG_ROOT = Path(r"C:\Users\PC\Downloads\plate-ocr.v1i.yolov11")
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "synthetic-stress-20261118"

TIERS = (
    "00_clean_ref",
    "01_small_36px",
    "02_small_28px",
    "03_tilt_25deg",
    "04_blur_lowlight",
    "05_weather_dirt",
)

MANIFEST_COLUMNS = [
    "sample_id",
    "tier",
    "rel_path",
    "src_image",
    "split_vehicle",
    "vehicle_group_id",
    "text_vn",
    "text_ascii",
    "n_lines",
    "has_eth",
    "out_of_classmap",
    "width_px",
    "height_px",
    "is_synthetic",
    "degradation_params",
]

FORBIDDEN_ROOTS = (
    REPO_ROOT / "artifacts" / "ai-hard-find-20261116",
    REPO_ROOT / "artifacts" / "test-holdout-results",
    REPO_ROOT / "data",
    REPO_ROOT / "char_yolo_to_text" / "out_20261116",
    REPO_ROOT / "char_yolo_to_text" / "out_20261116_v2",
    REPO_ROOT / "char_yolo_to_text" / "out_20261118_v3",
    DEFAULT_IMG_ROOT,
)


def _flag01(val: object) -> int:
    return 1 if str(val).strip().lower() in ("1", "true", "yes") else 0


def _guard_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for bad in FORBIDDEN_ROOTS:
        bad_res = bad.resolve()
        if resolved == bad_res or resolved.is_relative_to(bad_res) or bad_res.is_relative_to(resolved):
            raise ValueError(f"Refusing to write inside protected path: {bad_res}")


def estimate_baseline_slope_deg(img_root: Path, rel_image: str, n_lines: int) -> float:
    """Estimate existing in-plane plate line slope (degrees) from YOLO character centers."""
    lbl_rel = rel_image.replace("\\", "/").replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    lbl_path = img_root / lbl_rel
    if not lbl_path.is_file():
        return 0.0
    pts = []
    with lbl_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5:
                pts.append((float(parts[1]), float(parts[2])))
    if len(pts) < 2:
        return 0.0
    w, h = (160.0, 118.0) if n_lines == 2 else (240.0, 56.0)
    arr = np.array([[x * w, y * h] for x, y in pts], dtype=np.float64)
    if n_lines == 2:
        med_y = float(np.median(arr[:, 1]))
        bot = arr[arr[:, 1] >= med_y]
        arr = bot if len(bot) >= 2 else arr
    span_x = float(arr[:, 0].max() - arr[:, 0].min())
    if span_x < 18.0:
        return 0.0
    slope = float(np.polyfit(arr[:, 0], arr[:, 1], 1)[0])
    return float(math.degrees(math.atan(slope)))


def select_100_vehicles(labels_tsv: Path, img_root: Path, target_n: int = 100) -> List[Dict[str, object]]:
    """Deterministically select 100 unique vehicle_group_id entries from valid/test."""
    with labels_tsv.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f, delimiter="\t"))

    by_group: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    group_splits: Dict[str, set] = defaultdict(set)
    for r in all_rows:
        vg = r["vehicle_group_id"].strip()
        sp = r["split_vehicle"].strip()
        assert vg, f"Missing vehicle_group_id for {r.get('image')}"
        group_splits[vg].add(sp)
        if sp in ("valid", "test"):
            by_group[vg].append(r)

    for vg, sps in group_splits.items():
        assert len(sps) == 1, f"vehicle_group_id {vg} leaks across splits: {sps}"

    candidates: List[Dict[str, object]] = []
    for vg in sorted(by_group):
        rows = by_group[vg]
        sp = rows[0]["split_vehicle"].strip()
        scored = []
        for r in rows:
            n_lines = int(r["n_lines"])
            slope = estimate_baseline_slope_deg(img_root, r["image"], n_lines)
            scored.append((
                0 if r["split_gốc"].strip() == sp else 1,
                0 if abs(slope) < 8.0 else 1,
                0 if r["source"].strip() != "manual_review" else 1,
                r["image"].strip(),
                slope,
                r,
            ))
        scored.sort(key=lambda x: x[:4])
        _, _, _, _, best_slope, best_row = scored[0]
        candidates.append({
            "vehicle_group_id": vg,
            "split_vehicle": sp,
            "src_image": best_row["image"].strip().replace("\\", "/"),
            "split_orig": best_row["split_gốc"].strip(),
            "text_vn": best_row["text_vn"].strip(),
            "text_ascii": best_row["text_ascii"].strip(),
            "pretty": best_row.get("pretty", "").strip(),
            "n_lines": int(best_row["n_lines"]),
            "has_eth": _flag01(best_row["has_eth"]),
            "out_of_classmap": _flag01(best_row["out_of_classmap"]),
            "source": best_row["source"].strip(),
            "baseline_slope_deg": round(best_slope, 2),
        })

    test_cands = [c for c in candidates if c["split_vehicle"] == "test"]
    valid_cands = [c for c in candidates if c["split_vehicle"] == "valid"]
    py_rng = random.Random(SEED)

    selected: List[Dict[str, object]] = []
    taken_ids: set = set()

    def _add_from(pool: List[Dict[str, object]], k: int) -> None:
        if k <= 0:
            return
        avail = [c for c in pool if c["vehicle_group_id"] not in taken_ids]
        py_rng.shuffle(avail)
        # Prefer upright clean base images when filling from valid
        avail.sort(key=lambda c: 0 if abs(float(c["baseline_slope_deg"])) < 8.0 else 1)
        for c in avail[:k]:
            selected.append(c)
            taken_ids.add(c["vehicle_group_id"])

    if len(test_cands) <= target_n:
        for c in test_cands:
            selected.append(c)
            taken_ids.add(c["vehicle_group_id"])
    else:
        _add_from(test_cands, target_n)

    # Stratified supplement from valid: cover ETH ('Đ'), out_of_classmap ('R'), 1-line, then 2-line
    _add_from([c for c in valid_cands if c["has_eth"] == 1], min(10, target_n - len(selected)))
    _add_from([c for c in valid_cands if c["out_of_classmap"] == 1], min(3, target_n - len(selected)))
    need_1line = max(0, 20 - sum(1 for c in selected if c["n_lines"] == 1))
    _add_from([c for c in valid_cands if c["n_lines"] == 1], min(need_1line, target_n - len(selected)))
    _add_from(valid_cands, target_n - len(selected))

    assert len(selected) == target_n, f"Expected {target_n} vehicles, got {len(selected)}"
    selected.sort(key=lambda c: (0 if c["split_vehicle"] == "test" else 1, str(c["vehicle_group_id"])))
    return selected


def restore_aspect_clean(bgr: np.ndarray, n_lines: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """Restore natural Vietnamese license plate aspect ratio from 640x640 stretched image."""
    if n_lines == 2:
        tw, th, ratio_ref = 160, 118, "190:140"
    else:
        tw, th, ratio_ref = 240, 56, "470:110"
    clean = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    return clean, {"mode": "clean_aspect_restored", "aspect_ref": ratio_ref, "target_w": tw, "target_h": th}


def degrade_small(clean: np.ndarray, target_w: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """True low-resolution downscale (< 45 px width) without upscaling."""
    h, w = clean.shape[:2]
    target_h = max(8, int(math.ceil(h * target_w / w)) if h < 80 else int(round(h * target_w / w)))
    small = cv2.resize(clean, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return small, {"mode": "lowres_no_upscale", "target_w": target_w, "target_h": target_h, "interp": "INTER_AREA"}


def degrade_tilt_3d(clean: np.ndarray, rng: np.random.Generator, base_slope_deg: float, seed_val: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """3D perspective + 22..28 deg tilt keeping 100% of plate corners inside frame."""
    h, w = clean.shape[:2]
    sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
    target_tilt = sign * float(rng.uniform(22.0, 28.0))
    # Compensate baseline slope so physical plate tilt in output is strictly in [22, 28] deg
    roll = float(np.clip(target_tilt - base_slope_deg, -34.0, 34.0))
    eff_tilt = base_slope_deg + roll
    if abs(eff_tilt) < 22.0:
        roll = sign * 23.5 - base_slope_deg
        eff_tilt = base_slope_deg + roll
    yaw = float(rng.uniform(-16.0, 16.0))
    pitch = float(rng.uniform(-12.0, 12.0))
    fscale = float(rng.uniform(1.6, 2.4))
    margin = 0.03
    homography, (out_w, out_h), _ = perspective_homography(w, h, yaw, pitch, roll, fscale, margin=margin)

    # Verify all 4 source corners map strictly inside [0, out_w) x [0, out_h)
    src_corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32)
    warped_corners = cv2.perspectiveTransform(src_corners, homography)[0]
    assert (warped_corners[:, 0] >= 0).all() and (warped_corners[:, 0] <= out_w).all()
    assert (warped_corners[:, 1] >= 0).all() and (warped_corners[:, 1] <= out_h).all()

    ring = np.concatenate([clean[0, :, 0], clean[-1, :, 0], clean[:, 0, 0], clean[:, -1, 0]])
    bg = int(np.clip(np.percentile(ring, 20), 20, 48))
    tilted = cv2.warpPerspective(
        clean, homography, (out_w, out_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(bg, bg, bg),
    )
    params = {
        "mode": "tilt3d_full_frame",
        "seed": seed_val,
        "roll_deg": round(roll, 2),
        "effective_tilt_deg": round(eff_tilt, 2),
        "yaw_deg": round(yaw, 2),
        "pitch_deg": round(pitch, 2),
        "focal_scale": round(fscale, 2),
        "bg_gray": bg,
    }
    return tilted, params


def degrade_blur_lowlight(clean: np.ndarray, rng: np.random.Generator, seed_val: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """Directional motion blur (kernel 7-9 px) + gamma/exposure darkening + mild sensor noise."""
    ksize = int(rng.choice([7, 8, 9]))
    angle = float(rng.uniform(0.0, 180.0))
    blurred = motion_blur(clean, ksize, angle)
    gamma = float(rng.uniform(1.45, 1.85))
    gain = float(rng.uniform(0.52, 0.68))
    bias = float(rng.uniform(2.0, 8.0))
    sigma = float(rng.uniform(4.0, 7.5))

    norm = np.clip(blurred.astype(np.float32) / 255.0, 0.0, 1.0)
    dark = np.power(norm, gamma) * 255.0 * gain + bias
    noisy = dark + rng.normal(0.0, sigma, size=dark.shape).astype(np.float32)
    out = np.clip(noisy, 0, 255).astype(np.uint8)
    params = {
        "mode": "motion_blur_lowlight",
        "seed": seed_val,
        "motion_ksize": ksize,
        "motion_angle_deg": round(angle, 1),
        "gamma": round(gamma, 2),
        "gain": round(gain, 2),
        "noise_sigma": round(sigma, 2),
    }
    return out, params


def degrade_weather_dirt(clean: np.ndarray, rng: np.random.Generator, seed_val: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """Slanted rain streaks + localized mud/dirt blotches + local glare without erasing characters."""
    h, w = clean.shape[:2]
    veil_gain = float(rng.uniform(0.74, 0.84))
    veil_bias = float(rng.uniform(18.0, 30.0))
    out = clean.astype(np.float32) * veil_gain + veil_bias

    # 1. Slanted rain streaks
    rain = np.zeros((h, w), dtype=np.float32)
    rain_ang = float(rng.uniform(64.0, 80.0)) if rng.integers(0, 2) == 0 else float(rng.uniform(100.0, 116.0))
    dx, dy = math.cos(math.radians(rain_ang)), math.sin(math.radians(rain_ang))
    n_streaks = int(rng.integers(22, 35))
    for _ in range(n_streaks):
        x0, y0 = float(rng.uniform(-4.0, w + 4.0)), float(rng.uniform(-12.0, h))
        length = float(rng.uniform(14.0, 32.0))
        cv2.line(
            rain,
            (int(round(x0)), int(round(y0))),
            (int(round(x0 + dx * length)), int(round(y0 + dy * length))),
            float(rng.uniform(190.0, 240.0)),
            1,
            lineType=cv2.LINE_AA,
        )
    rain = cv2.GaussianBlur(rain, (3, 3), 0.65)
    rain_alpha_scale = float(rng.uniform(0.28, 0.40))
    r_alpha = (rain / 255.0) * rain_alpha_scale
    out = out * (1.0 - r_alpha[..., None]) + 228.0 * r_alpha[..., None]

    # 2. Localized mud/dirt blotches (alpha strictly <= 0.50 so strokes remain visible)
    dirt_mask = np.zeros((h, w), dtype=np.float32)
    n_spots = int(rng.integers(3, 6))
    for _ in range(n_spots):
        cx = int(rng.integers(int(0.08 * w), int(0.92 * w)))
        cy = int(rng.integers(int(0.10 * h), int(0.90 * h)))
        rx = int(rng.integers(max(6, w // 12), max(11, w // 5)))
        ry = int(rng.integers(max(5, h // 9), max(10, h // 3)))
        cv2.ellipse(dirt_mask, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.35, 0.52)), -1)
    dirt_cap = float(rng.uniform(0.38, 0.50))
    dirt_mask = np.clip(cv2.GaussianBlur(dirt_mask, (0, 0), sigmaX=max(4.0, w / 18.0)), 0.0, dirt_cap)
    dirt_tone = np.array([38.0, 44.0, 52.0], dtype=np.float32)
    out = out * (1.0 - dirt_mask[..., None]) + dirt_tone * dirt_mask[..., None]

    # 3. Localized specular glare spot (alpha strictly <= 0.52 so characters never clip to pure white)
    glare = np.zeros((h, w), dtype=np.float32)
    gx = int(rng.integers(int(0.15 * w), int(0.85 * w)))
    gy = int(rng.integers(int(0.15 * h), int(0.85 * h)))
    grx = int(rng.integers(max(12, w // 6), max(18, w // 3)))
    gry = int(rng.integers(max(8, h // 4), max(14, max(15, h // 2))))
    glare_cap = float(rng.uniform(0.38, 0.52))
    cv2.ellipse(glare, (gx, gy), (grx, gry), float(rng.uniform(0, 180)), 0, 360, glare_cap, -1)
    glare = np.clip(cv2.GaussianBlur(glare, (0, 0), sigmaX=max(6.0, w / 11.0)), 0.0, glare_cap)
    out = out * (1.0 - glare[..., None]) + 240.0 * glare[..., None]

    params = {
        "mode": "rain_dirt_glare",
        "seed": seed_val,
        "rain_angle_deg": round(rain_ang, 1),
        "rain_streaks": n_streaks,
        "dirt_spots": n_spots,
        "dirt_max_alpha": round(dirt_cap, 2),
        "glare_max_alpha": round(glare_cap, 2),
    }
    return np.clip(out, 0, 255).astype(np.uint8), params


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_preview_grid(out_dir: Path, vehicles: List[Dict[str, object]], by_veh_tier: Dict[Tuple[str, str], Dict[str, object]]) -> Path:
    """Render illustrative grid preview_tiers.jpg (small tiers zoomed nearest-neighbor with true px shown)."""
    picks: List[Dict[str, object]] = []
    used = set()
    predicates = [
        lambda v: v["split_vehicle"] == "test" and v["n_lines"] == 2,
        lambda v: v["split_vehicle"] == "test" and v["n_lines"] == 1,
        lambda v: v["has_eth"] == 1 and v["n_lines"] == 2,
        lambda v: v["has_eth"] == 1,
        lambda v: v["out_of_classmap"] == 1,
        lambda v: v["split_vehicle"] == "valid" and v["n_lines"] == 1,
        lambda v: v["split_vehicle"] == "valid" and v["n_lines"] == 2,
    ]
    for pred in predicates:
        for v in vehicles:
            if v["vehicle_group_id"] not in used and pred(v):
                picks.append(v)
                used.add(v["vehicle_group_id"])
                break
    for v in vehicles:
        if len(picks) >= 8:
            break
        if v["vehicle_group_id"] not in used:
            picks.append(v)
            used.add(v["vehicle_group_id"])

    cell_w, cell_h, left_w, top_h = 236, 148, 210, 44
    canvas = Image.new("RGB", (left_w + len(TIERS) * cell_w, top_h + len(picks) * cell_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _load_font(15)
    font_sub = _load_font(13)

    draw.text((12, 13), "Vehicle / Ground Truth", fill=(235, 235, 240), font=font_hdr)
    for ci, tier in enumerate(TIERS):
        draw.text((left_w + ci * cell_w + 10, 13), tier, fill=(130, 205, 255), font=font_hdr)

    for ri, v in enumerate(picks):
        y_top = top_h + ri * cell_h
        draw.line([(0, y_top), (canvas.width, y_top)], fill=(55, 58, 66), width=1)
        eth_tag = " [Đ]" if v["has_eth"] == 1 else (" [R]" if v["out_of_classmap"] == 1 else "")
        draw.text((12, y_top + 28), f"{v['base_id']} ({v['split_vehicle']})", fill=(200, 205, 215), font=font_sub)
        draw.text((12, y_top + 52), f"{v['text_vn']}{eth_tag}", fill=(255, 225, 130), font=font_hdr)
        draw.text((12, y_top + 78), f"n_lines={v['n_lines']} | {v['vehicle_group_id']}", fill=(160, 165, 175), font=font_sub)

        for ci, tier in enumerate(TIERS):
            rec = by_veh_tier[(str(v["vehicle_group_id"]), tier)]
            im = Image.open(out_dir / str(rec["rel_path"])).convert("RGB")
            iw, ih = im.size
            scale = min((cell_w - 20) / iw, (cell_h - 36) / ih)
            resample = Image.Resampling.NEAREST if iw < 45 else Image.Resampling.BICUBIC
            vw, vh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            vis = im.resize((vw, vh), resample=resample)
            x0 = left_w + ci * cell_w + (cell_w - vw) // 2
            y0 = y_top + 26 + (cell_h - 30 - vh) // 2
            canvas.paste(vis, (x0, y0))
            note = f"{iw}x{ih}px (NN zoom)" if iw < 45 else f"{iw}x{ih}px"
            draw.text((left_w + ci * cell_w + 10, y_top + 6), note, fill=(185, 190, 200), font=font_sub)

    preview_path = out_dir / "preview_tiers.jpg"
    canvas.save(preview_path, quality=93)
    return preview_path


def write_readme(out_dir: Path, labels_tsv: Path, vehicles: List[Dict[str, object]], manifest_rows: List[Dict[str, object]]) -> Path:
    """Write Vietnamese documentation README.md with exact measured counts & isolation rules."""
    sp_counts = Counter(v["split_vehicle"] for v in vehicles)
    line_counts = Counter(v["n_lines"] for v in vehicles)
    eth_count = sum(1 for v in vehicles if v["has_eth"] == 1)
    ocm_count = sum(1 for v in vehicles if v["out_of_classmap"] == 1)
    orig_splits = Counter(v["split_orig"] for v in vehicles)

    tier_dims: Dict[str, str] = {}
    for tier in TIERS:
        sub = [r for r in manifest_rows if r["tier"] == tier]
        ws = [int(r["width_px"]) for r in sub]
        hs = [int(r["height_px"]) for r in sub]
        tier_dims[tier] = f"`{min(ws)}–{max(ws)} × {min(hs)}–{max(hs)} px` (median `{int(np.median(ws))}×{int(np.median(hs))} px`)"

    lbl_res = labels_tsv.resolve()
    lbl_disp = lbl_res.relative_to(REPO_ROOT).as_posix() if lbl_res.is_relative_to(REPO_ROOT) else str(labels_tsv)

    content = f"""# Bộ ảnh biển số khó tổng hợp có kiểm soát (`synthetic-stress-20261118`)

## 1. Mục đích & Nguyên tắc tách biệt tuyệt đối
- Bộ dữ liệu này phục vụ **Stress-Test có kiểm soát** theo từng bậc suy giảm vật lý trên cùng một tập xe đối chứng sạch, giúp tách bạch tác động của độ phân giải thấp (`< 45 px`), góc nghiêng phối cảnh 3D (`22°–28°`), nhòe chuyển động/thiếu sáng, và mưa/bẩn/lóa cục bộ lên mô hình OCR.
- **NGUYÊN TẮC BẮT BUỘC**:
  1. Toàn bộ **600 ảnh** trong thư mục này đều là ảnh dẫn xuất tổng hợp (`is_synthetic = 1`), lưu độc lập hoàn toàn tại `artifacts/synthetic-stress-20261118/`.
  2. **Tuyệt đối không trộn** các ảnh này vào tập ảnh khó thực tế ngoài đường `artifacts/ai-hard-find-20261116/` hay tập test khóa luận (`artifacts/test-holdout-results/`).
  3. Nhãn kế thừa từ `{lbl_disp}` (chưa kiểm thủ công toàn bộ; các ca qua rà soát trực quan mang `source = AI_visual_review`, `human_confirmed = false`).

## 2. Nguồn dữ liệu & Quy tắc chọn mẫu tất định (`seed = {SEED}`)
- **Nguồn ảnh gốc (chỉ đọc)**: `C:\\Users\\PC\\Downloads\\plate-ocr.v1i.yolov11` kết hợp bảng nhãn sạch `out_20261118_v3/labels_vn_clean.tsv`.
- **Tổng số xe duy nhất (`vehicle_group_id`)**: **{len(vehicles)}** xe (`0` xe trùng lặp, `0` chuỗi biển trùng lặp, `0` ảnh lấy từ `train`):
  - Theo `split_vehicle`: `test` = **{sp_counts['test']}** xe, `valid` = **{sp_counts['valid']}** xe (theo thư mục gốc `split_gốc`: `test` = {orig_splits['test']}, `valid` = {orig_splits['valid']}, `train` = {orig_splits['train']}).
  - Theo số dòng (`n_lines`): biển 2 dòng = **{line_counts[2]}** xe, biển 1 dòng = **{line_counts[1]}** xe.
  - Bao phủ ký tự đặc thù: **{eth_count}** xe có chữ `Đ` (`has_eth = 1`) và **{ocm_count}** xe có chữ `R` ngoài 30 lớp YOLO (`out_of_classmap = 1`).
- **Tổng số ảnh xuất**: `6 tiers × {len(vehicles)} xe = {len(manifest_rows)} ảnh` định dạng lossless `.png`.

## 3. Khôi phục tỷ lệ khung hình chuẩn & 6 tầng suy giảm (Tiers)
Ảnh nguồn trong `plate-ocr.v1i.yolov11` vốn bị kéo vuông `640×640` (`grayscale stretch`). Trước mọi phép biến đổi vật lý, script khôi phục tỷ lệ khung hình tự nhiên của biển số Việt Nam (`190:140 ≈ 1.36:1` → `160×118 px` cho biển 2 dòng; `470:110 ≈ 4.27:1` → `240×56 px` cho biển 1 dòng). Các ngưỡng suy giảm được căn theo phân bố đo được trên tập ảnh thật `ai-hard-find-20261116` (`small` `< 45 px` có median `36 px` trên `confirmed55` và `30 px` trên toàn bộ 300 mẫu; `tilt` `20°–28°`).

| Tier | Số ảnh | Kích thước thực trên đĩa (`W × H`) | Cấu hình suy giảm vật lý |
|---|---:|---|---|
| `00_clean_ref` | 100 | {tier_dims['00_clean_ref']} | Nhóm đối chứng sạch đã khôi phục tỷ lệ chuẩn (`160×118` cho 2 dòng, `240×56` cho 1 dòng, `INTER_AREA`). |
| `01_small_36px` | 100 | {tier_dims['01_small_36px']} | Giảm độ phân giải thực về `width = 36 px` (`< 45 px`), **lưu nguyên kích thước nhỏ, không upscale lại**. |
| `02_small_28px` | 100 | {tier_dims['02_small_28px']} | Giảm độ phân giải sâu hơn về `width = 28 px` (`< 45 px`), **lưu nguyên kích thước nhỏ, không upscale lại**. |
| `03_tilt_25deg` | 100 | {tier_dims['03_tilt_25deg']} | Phối cảnh 3D (`perspective_homography`, `yaw ∈ [-16°, 16°]`, `pitch ∈ [-12°, 12°]`) + góc nghiêng thực `22°–28°` (`>= 20°`), mở rộng khung bao giữ trọn vẹn 100% ký tự. |
| `04_blur_lowlight` | 100 | {tier_dims['04_blur_lowlight']} | Motion blur định hướng (`kernel ∈ {{7, 8, 9}} px`, góc `0°–180°`) + giảm sáng/gamma (`γ ∈ [1.45, 1.85]`, `gain ∈ [0.52, 0.68]`) + nhiễu cảm biến Gaussian (`σ ∈ [4.0, 7.5]`). |
| `05_weather_dirt` | 100 | {tier_dims['05_weather_dirt']} | Màn mờ ẩm + `22–34` vệt mưa xiên + `3–5` đốm bùn/bẩn mờ (`alpha <= 0.50`) + đốm lóa cục bộ (`alpha <= 0.52`), giảm tương phản nhưng không xóa trắng ký tự. |

## 4. Cấu trúc tệp xuất
- `manifest.tsv`: bảng 600 dòng đầy đủ metadata và `degradation_params` (JSON tái lập từng mẫu).
- `images/<tier>/syn_001.png` .. `syn_100.png`: 600 tệp ảnh `.png`.
- `preview_tiers.jpg`: ảnh lưới minh họa 8 xe đại diện × 6 tiers (riêng trên ảnh minh họa này, 2 cột `small` được phóng to bằng `NEAREST` kèm ghi chú kích thước thật `36px`/`28px` để quan sát mắt lưới điểm ảnh).
- Script tái lập: `scripts/synthetic_stress_20261118.py`.
"""
    readme_path = out_dir / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    return readme_path


def verify_outputs(out_dir: Path, manifest_path: Path, preview_path: Path, readme_path: Path) -> None:
    """Self-verification assertions on generated dataset."""
    _guard_out_dir(out_dir)
    assert manifest_path.is_file(), "manifest.tsv missing"
    assert preview_path.is_file() and preview_path.stat().st_size > 10_000, "preview_tiers.jpg invalid"
    assert readme_path.is_file() and readme_path.stat().st_size > 500, "README.md invalid"

    with manifest_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        assert reader.fieldnames == MANIFEST_COLUMNS, f"Unexpected columns: {reader.fieldnames}"
        rows = list(reader)
    raw_lines = manifest_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 601 and all(len(ln.split("\t")) == len(MANIFEST_COLUMNS) for ln in raw_lines)

    assert len(rows) == 600, f"Expected 600 rows, got {len(rows)}"
    assert len({r["sample_id"] for r in rows}) == 600, "Duplicate sample_id"
    assert len({r["rel_path"] for r in rows}) == 600, "Duplicate rel_path"
    assert len({r["vehicle_group_id"] for r in rows}) == 100, "Expected 100 unique vehicle_group_id"
    assert len({r["text_ascii"] for r in rows}) == 100, "Expected 100 unique text_ascii"
    assert Counter(r["tier"] for r in rows) == {t: 100 for t in TIERS}, "Tier count mismatch"
    assert all(r["split_vehicle"] in ("valid", "test") for r in rows), "Invalid split_vehicle"
    assert any(r["n_lines"] == "1" for r in rows) and any(r["n_lines"] == "2" for r in rows), "Missing n_lines coverage"
    assert any(r["has_eth"] == "1" for r in rows), "Missing has_eth==1 ('Đ') coverage"
    assert all(r["is_synthetic"] == "1" for r in rows), "All rows must have is_synthetic==1"

    for r in rows:
        img_path = out_dir / r["rel_path"]
        assert img_path.is_file(), f"Missing image file: {img_path}"
        with Image.open(img_path) as im:
            w, h = im.size
        assert w == int(r["width_px"]) and h == int(r["height_px"]), f"Size mismatch for {r['sample_id']}"
        params = json.loads(r["degradation_params"])
        if r["tier"] == "01_small_36px":
            assert w == 36 and w < 45, f"Tier 01 width must be 36 (<45), got {w}"
        elif r["tier"] == "02_small_28px":
            assert w == 28 and w < 45, f"Tier 02 width must be 28 (<45), got {w}"
        elif r["tier"] == "03_tilt_25deg":
            assert 22.0 <= abs(float(params["effective_tilt_deg"])) <= 28.05, f"Tilt out of [22,28]: {params}"


def build_synthetic_stress(labels_tsv: Path, img_root: Path, out_dir: Path) -> None:
    _guard_out_dir(out_dir)
    if not labels_tsv.is_file():
        raise FileNotFoundError(f"Missing v3 clean labels TSV: {labels_tsv}")

    vehicles = select_100_vehicles(labels_tsv, img_root, target_n=100)
    for tier in TIERS:
        (out_dir / "images" / tier).mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, object]] = []
    by_veh_tier: Dict[Tuple[str, str], Dict[str, object]] = {}

    for idx, v in enumerate(vehicles, start=1):
        base_id = f"syn_{idx:03d}"
        v["base_id"] = base_id
        src_path = img_root / str(v["src_image"])
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read source image: {src_path}")

        n_lines = int(v["n_lines"])
        clean, p_clean = restore_aspect_clean(bgr, n_lines)

        s03 = seed_for_image(f"{v['vehicle_group_id']}:03_tilt_25deg", SEED)
        s04 = seed_for_image(f"{v['vehicle_group_id']}:04_blur_lowlight", SEED)
        s05 = seed_for_image(f"{v['vehicle_group_id']}:05_weather_dirt", SEED)

        tier_outputs = [
            ("00_clean_ref", clean, p_clean),
            ("01_small_36px", *degrade_small(clean, 36)),
            ("02_small_28px", *degrade_small(clean, 28)),
            ("03_tilt_25deg", *degrade_tilt_3d(clean, np.random.default_rng(s03), float(v["baseline_slope_deg"]), s03)),
            ("04_blur_lowlight", *degrade_blur_lowlight(clean, np.random.default_rng(s04), s04)),
            ("05_weather_dirt", *degrade_weather_dirt(clean, np.random.default_rng(s05), s05)),
        ]

        for tier, img_arr, params in tier_outputs:
            rel_path = f"images/{tier}/{base_id}.png"
            dst_path = out_dir / rel_path
            ok = cv2.imwrite(str(dst_path), img_arr)
            assert ok, f"Failed writing {dst_path}"
            ih, iw = img_arr.shape[:2]
            rec = {
                "sample_id": f"{base_id}_{tier}",
                "tier": tier,
                "rel_path": rel_path,
                "src_image": v["src_image"],
                "split_vehicle": v["split_vehicle"],
                "vehicle_group_id": v["vehicle_group_id"],
                "text_vn": v["text_vn"],
                "text_ascii": v["text_ascii"],
                "n_lines": n_lines,
                "has_eth": v["has_eth"],
                "out_of_classmap": v["out_of_classmap"],
                "width_px": iw,
                "height_px": ih,
                "is_synthetic": 1,
                "degradation_params": json.dumps(params, ensure_ascii=False, separators=(",", ":")),
            }
            manifest_rows.append(rec)
            by_veh_tier[(str(v["vehicle_group_id"]), tier)] = rec

    manifest_path = out_dir / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(MANIFEST_COLUMNS) + "\n")
        for rec in manifest_rows:
            vals = [str(rec[col]) for col in MANIFEST_COLUMNS]
            assert all("\t" not in val and "\n" not in val and "\r" not in val for val in vals)
            f.write("\t".join(vals) + "\n")

    preview_path = render_preview_grid(out_dir, vehicles, by_veh_tier)
    readme_path = write_readme(out_dir, labels_tsv, vehicles, manifest_rows)
    verify_outputs(out_dir, manifest_path, preview_path, readme_path)

    sp_counts = Counter(v["split_vehicle"] for v in vehicles)
    line_counts = Counter(v["n_lines"] for v in vehicles)
    eth_n = sum(1 for v in vehicles if v["has_eth"] == 1)
    ocm_n = sum(1 for v in vehicles if v["out_of_classmap"] == 1)
    print(
        f"OK: {len(manifest_rows)} images ({len(vehicles)} unique vehicles x {len(TIERS)} tiers) -> {out_dir}\n"
        f"    split_vehicle={dict(sp_counts)} | n_lines={dict(line_counts)} | has_eth={eth_n} | out_of_classmap={ocm_n}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Synthetic Stress-Test OCR dataset.")
    parser.add_argument("--labels-tsv", type=Path, default=DEFAULT_LABELS_TSV)
    parser.add_argument("--img-root", type=Path, default=DEFAULT_IMG_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    build_synthetic_stress(args.labels_tsv, args.img_root, args.out_dir)


if __name__ == "__main__":
    main()
