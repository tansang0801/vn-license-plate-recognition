"""Augmentation phoi canh 3D cho crop bien so (tilt3d fine-tune).

File nay tu chua (chi can cv2, numpy) de nhung nguyen van vao cell 9 cua notebook Colab.
Thu tu bat buoc khi train T1:
    crop goc BGR -> warp_plate_3d -> photometric -> repack -> JPEG q95 -> parseq_transform
Quy uoc goc (anh: x sang phai, y xuong duoi, z ra xa camera):
    yaw   > 0: canh PHAI gan camera hon (canh phai dai hon canh trai).
    pitch > 0: canh TREN gan camera hon (canh tren dai hon canh duoi).
    roll  > 0: xoay trong mat phang anh (Rz).
    R = Rz(roll) @ Ry(yaw) @ Rx(pitch).
"""
import hashlib
import math
from dataclasses import dataclass, asdict
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Aug3DConfig:
    geo_p: float = 0.5
    yaw_deg: float = 45.0
    pitch_deg: float = 35.0
    roll_deg: float = 30.0
    focal_scale: Tuple[float, float] = (1.2, 3.0)
    margin: Tuple[float, float] = (0.02, 0.08)
    min_projected_width_ratio: float = 0.35
    min_projected_height_px: int = 12
    max_resample: int = 8
    min_z_ratio: float = 0.1
    border_mode: str = "replicate"
    motion_blur_p: float = 0.2
    motion_kernel: Tuple[int, int] = (3, 7)
    lowres_p: float = 0.0                      # T2: xac suat thu nho crop (0 = tat, khong dung rng)
    lowres_width: Tuple[int, int] = (16, 48)   # chieu rong dich (px) khi thu nho

    def as_dict(self) -> Dict:
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, tuple):
                out[key] = list(value)
        return out


_BORDER = {"replicate": cv2.BORDER_REPLICATE, "constant": cv2.BORDER_CONSTANT,
           "reflect": cv2.BORDER_REFLECT_101}


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def sample_pose(rng: np.random.Generator, cfg: Aug3DConfig) -> Dict[str, float]:
    """Lay goc va tham so camera. Thu tu rut so co dinh de tai lap theo seed."""
    return {
        "yaw": float(rng.uniform(-cfg.yaw_deg, cfg.yaw_deg)),
        "pitch": float(rng.uniform(-cfg.pitch_deg, cfg.pitch_deg)),
        "roll": float(rng.uniform(-cfg.roll_deg, cfg.roll_deg)),
        "focal_scale": float(rng.uniform(cfg.focal_scale[0], cfg.focal_scale[1])),
        "margin": float(rng.uniform(cfg.margin[0], cfg.margin[1])),
    }


def perspective_homography(w: int, h: int, yaw: float, pitch: float, roll: float,
                           focal_scale: float, margin: float):
    """Tra ve (H_total 3x3 float64, (out_w, out_h), info).

    Mat phang crop w x h, tam o goc toa do, dat cach camera Z0 = f = focal_scale * max(w, h).
    info: f, zc_min, corners (4x2 sau chieu, truoc khi dich), bbox_w, bbox_h, valid.
    """
    f = float(focal_scale) * max(w, h)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    pts = np.stack([src[:, 0] - w / 2.0, src[:, 1] - h / 2.0, np.zeros(4)], axis=0)  # 3x4
    cam = rotation_matrix(yaw, pitch, roll) @ pts
    cam[2] += f
    zc = cam[2]
    info = {"f": f, "zc_min": float(zc.min()), "valid": bool(zc.min() > 1e-6)}
    if not info["valid"]:
        info.update(corners=np.full((4, 2), np.nan), bbox_w=0.0, bbox_h=0.0)
        return np.eye(3), (w, h), info
    dst = np.stack([f * cam[0] / zc + w / 2.0, f * cam[1] / zc + h / 2.0], axis=1)  # 4x2
    min_u, min_v = dst.min(axis=0)
    bbox_w, bbox_h = float(dst[:, 0].max() - min_u), float(dst[:, 1].max() - min_v)
    mx, my = margin * bbox_w, margin * bbox_h
    out_w = max(1, int(math.ceil(bbox_w + 2 * mx - 1e-6)))
    out_h = max(1, int(math.ceil(bbox_h + 2 * my - 1e-6)))
    h0 = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    shift = np.array([[1, 0, -min_u + mx], [0, 1, -min_v + my], [0, 0, 1]], dtype=np.float64)
    h_total = shift @ h0
    h_total = h_total / h_total[2, 2]
    info.update(corners=dst, bbox_w=bbox_w, bbox_h=bbox_h)
    return h_total, (out_w, out_h), info


def _geo_info(**kw) -> Dict:
    base = {"applied": False, "attempted": False, "geo_fallback": False, "yaw": 0.0, "pitch": 0.0,
            "roll": 0.0, "focal_scale": 0.0, "f": 0.0, "margin": 0.0, "resamples": 0,
            "out_w": 0, "out_h": 0}
    base.update(kw)
    return base


def warp_plate_3d(bgr: np.ndarray, rng: np.random.Generator, cfg: Aug3DConfig,
                  force: bool = False):
    """Warp phoi canh 3D. force=True bo qua xac suat geo_p (dung cho val_tilt, p=1).

    Tra ve (anh, info). Neu khong ap dung hoac that bai thi anh tra ve la ban sao cua anh vao.
    info['geo_fallback']=True khi da thu warp nhung het max_resample lan van khong dat.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("BGR_UINT8_REQUIRED")
    h, w = bgr.shape[:2]
    if force is False and rng.random() >= cfg.geo_p:
        return bgr.copy(), _geo_info(out_w=w, out_h=h)
    for attempt in range(max(1, cfg.max_resample)):
        pose = sample_pose(rng, cfg)
        homography, (out_w, out_h), hi = perspective_homography(
            w, h, pose["yaw"], pose["pitch"], pose["roll"], pose["focal_scale"], pose["margin"])
        ok = (hi["valid"] and np.isfinite(hi["corners"]).all() and np.isfinite(homography).all()
              and hi["zc_min"] > cfg.min_z_ratio * hi["f"]
              and hi["bbox_w"] >= cfg.min_projected_width_ratio * w
              and hi["bbox_h"] >= cfg.min_projected_height_px)
        if ok:
            out = cv2.warpPerspective(bgr, homography, (out_w, out_h), flags=cv2.INTER_LINEAR,
                                      borderMode=_BORDER[cfg.border_mode])
            return out, _geo_info(applied=True, attempted=True, yaw=pose["yaw"], pitch=pose["pitch"],
                                  roll=pose["roll"], focal_scale=pose["focal_scale"], f=hi["f"],
                                  margin=pose["margin"], resamples=attempt, out_w=out_w, out_h=out_h)
    return bgr.copy(), _geo_info(attempted=True, geo_fallback=True, resamples=max(1, cfg.max_resample),
                                 out_w=w, out_h=h)


def motion_blur(bgr: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    c = (ksize - 1) / 2.0
    dx, dy = math.cos(math.radians(angle_deg)) * c, math.sin(math.radians(angle_deg)) * c
    cv2.line(kernel, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    if kernel.sum() <= 0:
        kernel[int(c), int(c)] = 1.0
    kernel = kernel / float(kernel.sum())
    return cv2.filter2D(bgr, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def jpeg_roundtrip(bgr: np.ndarray, quality: int = 95) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("JPEG_ENCODE_FAILED")
    out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if out is None:
        raise ValueError("JPEG_DECODE_FAILED")
    return out


def photometric(bgr: np.ndarray, rng: np.random.Generator, cfg: Aug3DConfig):
    """Giong augment_train_bgr cua F (sang/tuong phan, blur Gauss 3x3, down-up, JPEG 75-95)
    them motion blur (xac suat cfg.motion_blur_p, kernel 3-7 px). Tra ve (anh, info)."""
    out = bgr.copy()
    info = {"brightness": False, "gaussian": False, "motion": False, "downscale": False, "jpeg": False}
    if rng.random() < 0.45:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12, 12))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        info["brightness"] = True
    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.1, 0.6)))
        info["gaussian"] = True
    if rng.random() < cfg.motion_blur_p:
        k = int(rng.integers(cfg.motion_kernel[0], cfg.motion_kernel[1] + 1))
        out = motion_blur(out, k, float(rng.uniform(0, 180)))
        info["motion"] = True
    h, w = out.shape[:2]
    if min(h, w) >= 24 and rng.random() < 0.25:
        scale = float(rng.uniform(0.65, 0.90))
        nw, nh = max(12, round(w * scale)), max(12, round(h * scale))
        out = cv2.resize(cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
        info["downscale"] = True
    if rng.random() < 0.20:
        out = jpeg_roundtrip(out, int(rng.integers(75, 96)))
        info["jpeg"] = True
    assert out.shape == bgr.shape and out.dtype == np.uint8
    return out, info


def lowres_downscale(bgr: np.ndarray, rng: np.random.Generator, cfg: Aug3DConfig):
    """T2: gia lap crop nho/do phan giai thap. Chi THU NHO (khong phong lai), giu ti le khung hinh.
    Khi cfg.lowres_p <= 0 khong tieu thu rng, nen T1 giu nguyen ket qua cu."""
    if cfg.lowres_p <= 0:
        return bgr, {"lowres": False, "lowres_w": 0}
    if rng.random() >= cfg.lowres_p:
        return bgr, {"lowres": False, "lowres_w": 0}
    lo, hi = int(cfg.lowres_width[0]), int(cfg.lowres_width[1])
    target_w = int(rng.integers(lo, hi + 1))
    interp = cv2.INTER_AREA if rng.integers(0, 2) == 0 else cv2.INTER_LINEAR
    h, w = bgr.shape[:2]
    new_h = max(8, int(round(h * target_w / w)))
    if w <= target_w or new_h >= h:
        return bgr, {"lowres": False, "lowres_w": 0}
    out = cv2.resize(bgr, (target_w, new_h), interpolation=interp)
    return out, {"lowres": True, "lowres_w": target_w}


def augment_then_repack(bgr: np.ndarray, rng: np.random.Generator, cfg: Aug3DConfig,
                        repack_fn: Callable, jpeg_quality: int = 95):
    """Chuoi T1/T2: warp 3D -> (T2: thu nho) -> photometric -> repack online -> JPEG q95.
    repack_fn(bgr) -> (bgr_repacked, result) voi result.status / result.reason."""
    warped, geo = warp_plate_3d(bgr, rng, cfg)
    reduced, low = lowres_downscale(warped, rng, cfg)
    degraded, photo = photometric(reduced, rng, cfg)
    repacked, result = repack_fn(degraded)
    final = jpeg_roundtrip(repacked, jpeg_quality)
    info = dict(geo)
    info.update(low)
    info.update({"photo_" + k: v for k, v in photo.items()})
    info["repack_status"] = getattr(result, "status", "")
    info["repack_reason"] = getattr(result, "reason", "")
    return final, info


def seed_for_image(image_id: str, base_seed: int) -> int:
    """seed = int(sha256(image_id)[:8], 16) ^ base_seed (8 ky tu hex dau)."""
    return int(hashlib.sha256(str(image_id).encode("utf-8")).hexdigest()[:8], 16) ^ int(base_seed)


def degrade_val_tilt(bgr: np.ndarray, seed: int, cfg: Aug3DConfig):
    """Bien the co dinh theo seed cho val_tilt: luon warp 3D (p=1) roi mot loai blur nhe.
    Chua repack/JPEG (buoc do lam o notebook). Tra ve (anh, info) voi info['blur'] mo ta blur."""
    rng = np.random.default_rng(seed)
    warped, info = warp_plate_3d(bgr, rng, cfg, force=True)
    if rng.integers(0, 2) == 0:
        k = int(rng.choice([3, 5, 7]))
        angle = float(rng.uniform(0, 180))
        out = motion_blur(warped, k, angle)
        info["blur"] = "motion_k%d_a%d" % (k, int(round(angle)))
    else:
        sigma = float(rng.uniform(0.5, 1.0))
        out = cv2.GaussianBlur(warped, (5, 5), sigma)
        info["blur"] = "gaussian_s%.2f" % sigma
    return out, info
