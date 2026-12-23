# -*- coding: utf-8 -*-
"""Build the Colab A100 notebook for hard/tilted/small plate OCR fine-tuning (T0..T4).

Inherits verified environment, bundle, dataset staging, CC-DBSCAN repack cache, PARSeq-Ti
commit-pinned loader, and Drive export contracts from colab_ocr_m2_focused_improvement.ipynb
and notebooks/ocr_tilt3d/augment3d.py, while adding:
  - Fast local SSD staging from Google Drive ZIP archives:
      * ocr_extra_train_clean_20261118.zip (with EXTRA_SUBSET filtering & runtime 0-leak gate)
      * ocr_eval_pack_20261118.zip (optional read-only post-training diagnostic evaluation)
  - Full experimental arms T0, T1, T2, T3, T4 (default RUN_ARMS = ("T1", "T4"))
  - Strict best.pt selection gate using ONLY archive8 val_real + val_tilt

Does not execute Colab, train, install packages, or modify any existing file.
Run with a Python interpreter that has nbformat installed:
  python -B scripts/build_ocr_hard_finetune_notebook.py
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "colab_ocr_m2_focused_improvement.ipynb"
AUG_SOURCE = ROOT / "notebooks" / "ocr_tilt3d" / "augment3d.py"
OUTPUT = ROOT / "notebooks" / "colab_ocr_hard_finetune_20261118.ipynb"

# Updated with exact SHA-256s of artifacts/ocr-finetune-pack-20261118/*.zip from @dataset-v3
EXTRA_TRAIN_SHA256_DEFAULT = "e07248bf812f19f124bbbfe7e917300bef980fa6ced27e75667e7f14570dd9a8"
EVAL_PACK_SHA256_DEFAULT = "2e861190f5dfb0121c86f7fcb30052fe7daad4ee4fcc45fa7e2fca4c7c880279"


def sub(text: str, old: str, new: str, count: int = 1) -> str:
    if text.count(old) != count:
        raise ValueError(f"Source drift: expected {count} x {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbformat.v4.new_code_cell(text.strip("\n"))


TITLE = """
# Fine-tune OCR cho biển số khó, nghiêng phối cảnh 3D và độ phân giải thấp (`T0`–`T4`)

Notebook Google Colab (A100) kế thừa trọn vẹn kiến trúc `PARSeq-Ti + CC-DBSCAN repack` đã kiểm chứng của dự án và tích hợp gói dữ liệu sạch `ocr-finetune-pack-20261118`.

### Thiết kế các nhánh thực nghiệm (`RUN_ARMS`)
| Nhánh | Dữ liệu huấn luyện | Augmentation | Vai trò khoa học |
|---|---|---|---|
| `T0` | `archive8` train (`5.211` crop thật) | Photometric nhẹ trên ảnh repack đã cache | Đối chứng hiệu ứng train thêm bước |
| `T1` | `archive8` train (`5.211` crop thật) | Warp phối cảnh 3D + photometric + repack online | **Đối chứng chuẩn** (cùng phiên, cùng seed) |
| `T2` | `archive8` train (`5.211` crop thật) | `T1` + `lowres_downscale` (`16–48 px`, `p = 0.35`) | Tách riêng hiệu ứng giảm độ phân giải |
| `T3` | `archive8` (`5.211`) + `extra_train` sạch (`939` ảnh = `851` `v3_deleak` + `88` `ai_collected_clean`) | Warp phối cảnh 3D + photometric + repack online | Tách riêng hiệu ứng bổ sung dữ liệu thật sạch |
| **`T4`** | `archive8` (`5.211`) + `extra_train` sạch (`939` ảnh = `851` `v3_deleak` + `88` `ai_collected_clean`) | `T3` + `lowres_downscale` (`16–48 px`, `p = 0.35`) | **Nhánh đề xuất chính**: đánh trúng đồng thời biển nhỏ `< 45 px` và biển nghiêng `>= 20°` |

### Quy tắc bất biến
- Mặc định an toàn: `RUN_SETUP = False`, `RUN_TRAIN = False`, `TEST_LOCKED = True` (`unlock_test_split = False`), `RUN_ARMS = ("T1", "T4")`.
- Tập test chính của khóa luận (`654` crop `archive8`) luôn khóa cứng, tuyệt đối không nạp và không chạm tới.
- `RepackConfig()` giữ nguyên mặc định (`assert` tự động) để ứng dụng demo nạp trực tiếp `best.pt` không bị từ chối.
- **Cổng chọn `best.pt` nghiêm ngặt**: chỉ xét trên `archive8` `val_real` (`exact >= 523` và `edit <= 333`) kết hợp `val_tilt` (`edit < F`). Nếu không nhánh nào đạt đồng thời, ghi `no_eligible_candidate_keep_F` và không tạo `best.pt`.
- **Gói `eval_pack` (`synthetic_stress_600`, `confirmed55`, `v3_valid_deleak`)**: tùy chọn, chỉ đọc để chẩn đoán sau huấn luyện, **tuyệt đối không tham gia chọn `best.pt`**.
"""

CONFIG_TEMPLATE = r"""
from pathlib import Path
import json

RUN_ID = "OCR-HARD-FT-20261118-001"
DRIVE_DATASET_SOURCE = "/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip"
ARCHIVE_SHA256 = "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"
F_CHECKPOINT = "/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/best.pt"
F_SHA256 = "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea"

# Gói dữ liệu train bổ sung sạch (giải nén xuống SSD local để tránh nghẽn I/O Google Drive FUSE)
EXTRA_TRAIN_ARCHIVE = "/content/drive/MyDrive/TLCN/datasets/ocr_extra_train_clean_20261118.zip"
EXTRA_TRAIN_SHA256 = "__EXTRA_TRAIN_SHA256__"
EXTRA_TRAIN_DIR = None        # fallback: trỏ trực tiếp thư mục giải nén nếu không dùng file .zip
EXTRA_SUBSET = "all"          # "all" | "v3_deleak" | "ai_collected_clean"
EXTRA_REPEAT = 1              # số lần lặp extra_train mỗi epoch (1 = không lặp; mỗi lần augment ngẫu nhiên khác nhau)

# Gói đánh giá chẩn đoán sau huấn luyện (tùy chọn, chỉ đọc, KHÔNG dùng để chọn best.pt)
EVAL_PACK_ARCHIVE = "/content/drive/MyDrive/TLCN/datasets/ocr_eval_pack_20261118.zip"
EVAL_PACK_SHA256 = "__EVAL_PACK_SHA256__"
EVAL_PACK_DIR = None          # tùy chọn fallback thư mục nếu đã giải nén sẵn
REAL_TILT_DIR = None          # tùy chọn: thư mục phụ gồm images/ + labels.tsv (chỉ đánh giá)

DRIVE_EXPORT_ROOT = f"/content/drive/MyDrive/TLCN-KLTN/artifacts/{RUN_ID}"
LOCAL_WORK_ROOT = f"/content/work/{RUN_ID}"
LOCAL_DATASET_DIR = f"{LOCAL_WORK_ROOT}/dataset_20261005_v001_rd"
LOCAL_EXTRA_TRAIN_DIR = f"{LOCAL_WORK_ROOT}/extra_train"
LOCAL_EVAL_PACK_DIR = f"{LOCAL_WORK_ROOT}/eval_pack"
LOCAL_CACHE_DIR = f"{LOCAL_WORK_ROOT}/repack_cache"
LOCAL_ARTIFACTS_DIR = f"{LOCAL_WORK_ROOT}/artifacts"

# RepackConfig phải bằng đúng RepackConfig() mặc định (ứng dụng demo từ chối nếu lệch)
DBSCAN_EPS = 0.105
DBSCAN_MIN_SAMPLES = 2
MIN_ROW_SEPARATION = 0.20
TARGET_STRIP_HEIGHT = 48
IMG_HEIGHT, IMG_WIDTH, MAX_LABEL_LEN = 64, 192, 25
BATCH_SIZE = 32
NUM_WORKERS = 0               # tránh treo worker fork trên Colab; tốc độ đo được ~0.13–0.20 s/batch 32
EPOCHS = 8                    # mọi nhánh T0..T4 dùng cùng số epoch
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 20261006               # seed chính; chạy thêm seed: điền EXTRA_SEEDS hoặc đổi SEED + RUN_ID
VAL_TILT_SEED = 20261110      # cố định để val_tilt khớp tuyệt đối các lượt trước

# Cấu hình augmentation phối cảnh 3D và thu nhỏ độ phân giải thấp (lowres_downscale)
GEO_P = 0.5
YAW_DEG = 45.0
PITCH_DEG = 35.0
ROLL_DEG = 30.0
FOCAL_SCALE = (1.2, 3.0)
MARGIN = (0.02, 0.08)
MIN_PROJECTED_WIDTH_RATIO = 0.35
MIN_PROJECTED_HEIGHT_PX = 12
MAX_RESAMPLE = 8
BORDER_MODE = "replicate"
MOTION_BLUR_P = 0.2
MOTION_KERNEL = (3, 7)
LOWRES_P = 0.35               # dùng cho T2 và T4 (T1 và T3 giữ lowres_p = 0.0, không tiêu thụ RNG)
LOWRES_WIDTH = (16, 48)       # chiều rộng đích (px) khi thu nhỏ, chỉ thu nhỏ không phóng lại

# Cờ điều khiển an toàn (mặc định tắt cài đặt và tắt train, khóa cứng tập test)
RUN_SETUP = False             # Lần đầu trên phiên mới: True -> chạy mục 1 & 2 -> Restart session -> đổi lại False
RUN_MOUNT_AND_ENV = True
RUN_STAGE_AND_VALIDATE = True
RUN_BUILD_REPACK_CACHE = True
RUN_TRAIN = False             # Chỉ bật True sau khi đã kiểm xong preflight, anti-leak, smoke và pilot
RUN_ARMS = ("T1", "T4")       # Tập con của ("T0", "T1", "T2", "T3", "T4"); mặc định chạy đối chứng T1 + nhánh chính T4
EXTRA_SEEDS = ()              # Ví dụ: (20261007, 20261008) để chạy đa seed trong cùng phiên (<arm>_seed<seed>)
RUN_DIAGNOSTIC_EVAL = True    # Đánh giá chỉ-đọc trên eval_pack (nếu tìm thấy trên Drive)
RUN_EXPORT_TO_DRIVE = True
TEST_LOCKED = True            # Tập test khóa cứng, không bao giờ mở trong notebook fine-tune

assert TEST_LOCKED is True, "TEST_LOCKED phải luôn bằng True"
assert EXTRA_SUBSET in ("all", "v3_deleak", "ai_collected_clean"), f"EXTRA_SUBSET không hợp lệ: {EXTRA_SUBSET!r}"
Path(LOCAL_WORK_ROOT).mkdir(parents=True, exist_ok=True)
Path(LOCAL_ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
print("RUN_ID:", RUN_ID, "| RUN_ARMS:", RUN_ARMS, "| RUN_TRAIN:", RUN_TRAIN, "| TEST_LOCKED:", TEST_LOCKED)
"""

SELFTEST = r"""

# ---- Cấu hình AUG_CFG cho T1..T4 và tự kiểm tất định ----
import unicodedata
from dataclasses import replace as _dc_replace

PARSEQ_CHARSET_NFC = unicodedata.normalize("NFC", "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ")
assert len(PARSEQ_CHARSET_NFC) == 34
assert unicodedata.normalize("NFC", rt.DEFAULT_CHARSET) == PARSEQ_CHARSET_NFC, "Bảng mã 34 ký tự NFC không khớp"
assert rt.asdict(cfg) == rt.asdict(rt.RepackConfig()), "RepackConfig phải bằng đúng RepackConfig() mặc định"

ALL_ARMS = ("T0", "T1", "T2", "T3", "T4")
EXTRA_ARMS = ("T3", "T4")
LOWRES_ARMS = ("T2", "T4")

AUG_CFG = Aug3DConfig(
    geo_p=GEO_P,
    yaw_deg=YAW_DEG,
    pitch_deg=PITCH_DEG,
    roll_deg=ROLL_DEG,
    focal_scale=tuple(FOCAL_SCALE),
    margin=tuple(MARGIN),
    min_projected_width_ratio=MIN_PROJECTED_WIDTH_RATIO,
    min_projected_height_px=MIN_PROJECTED_HEIGHT_PX,
    max_resample=MAX_RESAMPLE,
    border_mode=BORDER_MODE,
    motion_blur_p=MOTION_BLUR_P,
    motion_kernel=tuple(MOTION_KERNEL),
    lowres_p=0.0,
    lowres_width=tuple(LOWRES_WIDTH),
)
AUG_CFG_LOWRES = _dc_replace(AUG_CFG, lowres_p=LOWRES_P, lowres_width=tuple(LOWRES_WIDTH))
AUG_CFG_T2 = AUG_CFG_LOWRES  # bí danh tương thích ngược

def aug_cfg_for(arm: str) -> Aug3DConfig:
    if arm in ("T1", "T3"):
        return AUG_CFG
    if arm in ("T2", "T4"):
        return AUG_CFG_LOWRES
    raise ValueError(f"Nhánh không dùng cấu hình 3D: {arm!r} (hỗ trợ T1..T4)")

print("AUG_CFG (T1/T3):", json.dumps(AUG_CFG.as_dict()))
print("AUG_CFG_LOWRES (T2/T4):", json.dumps(AUG_CFG_LOWRES.as_dict()))

def REPACK_FN(bgr):
    return rt.repack_plate_cc_dbscan(bgr, cfg=cfg)

_probe = cv2.imread(TRAIN_RECORDS[0]["image_path"], cv2.IMREAD_COLOR)
_h, _w = _probe.shape[:2]
_H0, _size0, _ = perspective_homography(_w, _h, 0.0, 0.0, 0.0, 2.0, 0.0)
assert np.abs(_H0 - np.eye(3)).max() < 1e-6 and _size0 == (_w, _h), "Góc 0 phải cho homography đơn vị"
_same = cv2.warpPerspective(_probe, _H0, _size0, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
assert float(np.abs(_same.astype(np.int16) - _probe.astype(np.int16)).mean()) < 0.5, "Góc 0 phải gần ảnh gốc"
for _arm_chk in ("T1", "T2", "T3", "T4"):
    _c = aug_cfg_for(_arm_chk)
    _o1, _inf1 = augment_then_repack(_probe, np.random.default_rng(123), _c, REPACK_FN)
    _o2, _inf2 = augment_then_repack(_probe, np.random.default_rng(123), _c, REPACK_FN)
    assert _o1.tobytes() == _o2.tobytes() and _inf1 == _inf2, f"{_arm_chk} phải tất định theo seed"
assert aug_cfg_for("T1") == aug_cfg_for("T3") and aug_cfg_for("T1").lowres_p == 0.0
assert aug_cfg_for("T2") == aug_cfg_for("T4") and aug_cfg_for("T4").lowres_p == LOWRES_P
print("[OK] Tự kiểm warp 3D + lowres tất định cho T1..T4")
"""

VAL_TILT = r"""
import csv
import matplotlib.pyplot as plt

VAL_TILT_DIR = Path(LOCAL_CACHE_DIR) / "val_tilt"
(VAL_TILT_DIR / "images").mkdir(parents=True, exist_ok=True)

def build_val_tilt(records):
    out_records, manifest = [], []
    for rec in records:
        raw = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f"Cannot read validation image: {rec['image_id']}")
        degraded, info = degrade_val_tilt(raw, seed_for_image(rec["image_id"], VAL_TILT_SEED), AUG_CFG)
        repacked, res = REPACK_FN(degraded)
        final = jpeg_roundtrip(repacked, 95)
        out_path = VAL_TILT_DIR / "images" / f"{rec['image_id']}.png"
        assert cv2.imwrite(str(out_path), final)
        row = dict(rec)
        row.update(
            repacked_image_path=str(out_path),
            repack_status=res.status,
            repack_reason=res.reason,
            yaw=info["yaw"],
            pitch=info["pitch"],
            roll=info["roll"],
            f=info["f"],
            blur=info["blur"],
            geo_fallback=int(info["geo_fallback"]),
        )
        out_records.append(row)
        manifest.append({
            "image_id": rec["image_id"],
            "yaw": round(info["yaw"], 4),
            "pitch": round(info["pitch"], 4),
            "roll": round(info["roll"], 4),
            "f": round(info["f"], 4),
            "blur": info["blur"],
            "geo_fallback": int(info["geo_fallback"]),
        })
    return out_records, manifest

VAL_TILT_RECORDS, _val_tilt_manifest = build_val_tilt(VAL_RECORDS)
assert len(VAL_TILT_RECORDS) == len(VAL_RECORDS) == 646
with (VAL_TILT_DIR / "val_tilt_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(_val_tilt_manifest[0]))
    writer.writeheader()
    writer.writerows(_val_tilt_manifest)
(Path(LOCAL_ARTIFACTS_DIR) / "val_tilt_manifest.csv").write_bytes((VAL_TILT_DIR / "val_tilt_manifest.csv").read_bytes())
print(
    "val_tilt (TỔNG HỢP, không phải ảnh thật):",
    len(VAL_TILT_RECORDS),
    "ảnh; geo_fallback =",
    sum(r["geo_fallback"] for r in VAL_TILT_RECORDS),
)
print("repack_status:", dict(Counter(r["repack_status"] for r in VAL_TILT_RECORDS)))

order = sorted(range(len(VAL_TILT_RECORDS)), key=lambda i: -abs(VAL_TILT_RECORDS[i]["yaw"]))
picks = [order[int(i)] for i in np.linspace(0, len(order) - 1, 6)]
fig, axes = plt.subplots(6, 4, figsize=(16, 14))
for row_axes, idx in zip(axes, picks):
    rec = VAL_TILT_RECORDS[idx]
    raw = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
    warped, _ = degrade_val_tilt(raw, seed_for_image(rec["image_id"], VAL_TILT_SEED), AUG_CFG)
    final = cv2.imread(rec["repacked_image_path"], cv2.IMREAD_COLOR)
    net_in = ((PARSEQ_TRANSFORM(Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))).numpy() + 1) / 2).transpose(1, 2, 0)
    titles = [
        "Gốc | " + rec["text"],
        f"Warp+blur | yaw {rec['yaw']:.0f} pitch {rec['pitch']:.0f} roll {rec['roll']:.0f}",
        f"Sau repack | {rec['repack_status']}",
        "Đầu vào mạng 64x192",
    ]
    images = [
        cv2.cvtColor(raw, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(warped, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(final, cv2.COLOR_BGR2RGB),
        net_in,
    ]
    for ax, img, title in zip(row_axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
fig.suptitle("val_tilt: tổng hợp, không phải ảnh thật")
fig.tight_layout()
fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "val_tilt_preview.png", dpi=160)
plt.show()
"""

STAGE_PACKS_AND_BASELINE_F = r"""
import shutil
import unicodedata
import zipfile
from collections import Counter

PARSEQ_CHARSET_SET = set(unicodedata.normalize("NFC", "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"))
VALID_EXTRA_SUBSETS = ("all", "v3_deleak", "ai_collected_clean")

def normalize_plate_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text).strip())

def normalize_plate_ascii(text: str) -> str:
    return normalize_plate_nfc(text).replace("Đ", "D").replace("đ", "D")

def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (target_dir / member.filename).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Đường dẫn trong ZIP vượt ra ngoài thư mục đích: {member.filename!r}")
        zf.extractall(target_dir)

def resolve_optional_drive_zip(configured_path, expected_sha256="", drive_root="/content/drive/MyDrive"):
    if not configured_path:
        return None
    cfg_path = Path(configured_path)
    if cfg_path.is_file():
        return cfg_path
    root = Path(drive_root)
    if not root.is_dir():
        return None
    target_name = cfg_path.name.lower()
    matches = sorted(p for p in root.rglob("*") if p.is_file() and p.name.lower() == target_name)
    for cand in matches:
        if not expected_sha256.strip() or _sha256_path(cand).lower() == expected_sha256.strip().lower():
            print(f"[OK] Tìm thấy {cand.name} trên Drive tại: {cand}")
            return cand
    return None

def stage_zip_to_local_ssd(
    archive_path,
    target_dir,
    expected_sha256: str = "",
    local_work_root=None,
    required: bool = True,
    label: str = "archive",
):
    resolved = resolve_optional_drive_zip(archive_path, expected_sha256)
    if resolved is None:
        if required:
            raise FileNotFoundError(
                f"Không tìm thấy {label} tại {archive_path}. "
                f"Hãy upload file ZIP lên Google Drive đúng đường dẫn hoặc đặt biến thư mục fallback."
            )
        return None, None

    actual_sha = _sha256_path(resolved)
    if expected_sha256 and expected_sha256.strip():
        assert actual_sha.lower() == expected_sha256.strip().lower(), (
            f"SHA256 của {label} ({resolved.name}) không khớp! "
            f"Thực tế: {actual_sha} != Kỳ vọng: {expected_sha256.strip()}"
        )

    target = Path(target_dir)
    stamp = target / ".staged_sha256"
    if target.is_dir() and stamp.is_file() and stamp.read_text(encoding="utf-8").strip().lower() == actual_sha.lower():
        print(f"[OK] Tái sử dụng {label} đã giải nén trên SSD local: {target} (sha256={actual_sha[:12]}...)")
        return target, actual_sha

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    zip_to_extract = resolved
    if local_work_root is not None:
        work_dir = Path(local_work_root)
        work_dir.mkdir(parents=True, exist_ok=True)
        local_zip = work_dir / resolved.name
        if resolved.resolve() != local_zip.resolve():
            if not local_zip.is_file() or _sha256_path(local_zip).lower() != actual_sha.lower():
                print(f"Đang copy nhanh {resolved} -> SSD local {local_zip} ...")
                shutil.copy2(resolved, local_zip)
            zip_to_extract = local_zip

    print(f"Đang giải nén {zip_to_extract.name} -> {target} ...")
    _safe_extract_zip(zip_to_extract, target)
    stamp.write_text(actual_sha + "\n", encoding="utf-8")
    return target, actual_sha

def _locate_pack_root(root_dir: Path, marker_file: str) -> Path:
    direct = root_dir / marker_file
    if direct.is_file():
        return root_dir
    found = sorted(p.parent for p in root_dir.rglob(marker_file) if p.is_file())
    if not found:
        raise FileNotFoundError(f"Không tìm thấy {marker_file} trong {root_dir}")
    return found[0]

def verify_zero_leak_against_val_real(extra_records, val_records) -> dict:
    assert len(val_records) == 646, f"val_real chuẩn archive8 phải có 646 ảnh, thực tế: {len(val_records)}"
    val_nfc = {normalize_plate_nfc(r["text"]) for r in val_records}
    val_ascii = {normalize_plate_ascii(r["text"]) for r in val_records}
    extra_nfc = {normalize_plate_nfc(r["text"]) for r in extra_records}
    extra_ascii = {normalize_plate_ascii(r["text"]) for r in extra_records}

    overlap_nfc = sorted(extra_nfc & val_nfc)
    assert len(overlap_nfc) == 0, (
        f"VI PHẠM CHỐNG RÒ RỈ: {len(overlap_nfc)} chuỗi NFC trùng giữa extra_train và val_real: {overlap_nfc[:10]}"
    )
    overlap_ascii = sorted(extra_ascii & val_ascii)
    assert len(overlap_ascii) == 0, (
        f"VI PHẠM CHỐNG RÒ RỈ: {len(overlap_ascii)} chuỗi ASCII (Đ->D) trùng giữa extra_train và val_real: {overlap_ascii[:10]}"
    )

    val_paths = {str(Path(r["image_path"]).resolve()) for r in val_records if r.get("image_path")}
    extra_paths = {str(Path(r["image_path"]).resolve()) for r in extra_records}
    assert len(val_paths & extra_paths) == 0, "Ảnh extra_train trùng đường dẫn vật lý với val_real"

    val_shas = set()
    for r in val_records:
        if r.get("image_sha256"):
            val_shas.add(str(r["image_sha256"]).lower())
        elif r.get("image_path") and Path(r["image_path"]).is_file():
            val_shas.add(_sha256_path(Path(r["image_path"])).lower())
    extra_shas = {str(r["image_sha256"]).lower() for r in extra_records if r.get("image_sha256")}
    overlap_sha = sorted(extra_shas & val_shas)
    assert len(overlap_sha) == 0, (
        f"VI PHẠM CHỐNG RÒ RỈ: {len(overlap_sha)} ảnh trùng SHA-256 với val_real: {overlap_sha[:5]}"
    )
    return {
        "val_real_count": len(val_records),
        "extra_count": len(extra_records),
        "nfc_overlap": 0,
        "ascii_overlap": 0,
        "sha256_overlap": 0,
    }

def load_extra_train_records(
    root,
    subset_filter: str = "all",
    val_records=None,
    archive_sha256: str | None = None,
    origin: str = "archive",
    charset_set=PARSEQ_CHARSET_SET,
    max_label_len: int = 25,
):
    assert subset_filter in VALID_EXTRA_SUBSETS, f"EXTRA_SUBSET không hợp lệ: {subset_filter!r}"
    pack_root = _locate_pack_root(Path(root), "labels.tsv")
    labels_tsv = pack_root / "labels.tsv"
    labels_tsv_sha256 = _sha256_path(labels_tsv)

    meta_by_key = {}
    meta_tsv = pack_root / "labels_meta.tsv"
    if meta_tsv.is_file():
        with meta_tsv.open("r", encoding="utf-8-sig", newline="") as fh:
            for mrow in csv.DictReader(fh, delimiter="\t"):
                k = (mrow.get("path") or mrow.get("rel_path") or mrow.get("image") or mrow.get("file") or "").strip()
                if k:
                    meta_by_key[k] = mrow
                    meta_by_key[Path(k).name] = mrow
    elif subset_filter != "all":
        raise FileNotFoundError(f"Cần labels_meta.tsv trong {pack_root} khi lọc EXTRA_SUBSET={subset_filter!r}")

    manifest_path = pack_root / "manifest.json"
    manifest_sha256 = _sha256_path(manifest_path) if manifest_path.is_file() else None

    records, seen_paths = [], set()
    n_total_rows = 0
    for line_idx, raw_line in enumerate(labels_tsv.read_text(encoding="utf-8-sig").splitlines()):
        if not raw_line.strip():
            continue
        if line_idx == 0 and raw_line.lower().startswith("path\t"):
            continue
        n_total_rows += 1
        parts = raw_line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"Dòng labels.tsv thiếu cột tại dòng {line_idx + 1}: {raw_line!r}")
        rel = parts[0].strip()
        text_nfc = normalize_plate_nfc(parts[1])
        status = parts[2].strip() if len(parts) > 2 and parts[2].strip() else "chua_kiem_thu_cong"

        assert 1 <= len(text_nfc) <= max_label_len, f"Độ dài nhãn không hợp lệ ({len(text_nfc)}): {rel!r} -> {text_nfc!r}"
        assert "?" not in text_nfc, f"Nhãn chứa '?' không được phép train: {rel!r} -> {text_nfc!r}"
        bad_chars = sorted(set(text_nfc) - set(charset_set))
        assert not bad_chars, f"Nhãn {rel!r}={text_nfc!r} chứa ký tự ngoài 34 class PARSeq NFC: {bad_chars}"

        img_path = pack_root / rel if (pack_root / rel).is_file() else pack_root / "images" / Path(rel).name
        assert img_path.is_file(), f"Không tìm thấy ảnh extra_train: {img_path}"
        resolved_str = str(img_path.resolve())
        assert resolved_str not in seen_paths, f"Trùng đường dẫn ảnh trong extra_train: {img_path}"
        seen_paths.add(resolved_str)

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.ndim == 3 and bgr.shape[0] > 0 and bgr.shape[1] > 0, (
            f"Không giải mã được ảnh extra_train: {img_path}"
        )
        img_sha = _sha256_path(img_path)

        mrow = meta_by_key.get(rel) or meta_by_key.get(Path(rel).name) or {}
        subset_val = str(mrow.get("subset", "unknown")).strip() or "unknown"
        source_val = str(mrow.get("source", "unknown")).strip() or "unknown"
        license_val = str(mrow.get("license", "unknown")).strip() or "unknown"
        hc_val = str(mrow.get("human_confirmed", "false")).strip().lower()

        for forbidden_src in (source_val, license_val, str(mrow.get("source_url", ""))):
            assert "maitam" not in forbidden_src.lower(), f"Nguồn chưa rõ giấy phép (maitam) bị cấm: {rel!r}"

        if subset_filter != "all" and subset_val != subset_filter:
            continue

        records.append({
            "image_id": f"extra_{len(records):04d}_{img_path.stem}",
            "rel_path": rel,
            "text": text_nfc,
            "image_path": str(img_path),
            "image_sha256": img_sha,
            "label_status": status,
            "subset": subset_val,
            "source": source_val,
            "license": license_val,
            "human_confirmed": hc_val,
        })

    assert len(records) > 0, f"Không còn mẫu extra_train nào sau khi lọc EXTRA_SUBSET={subset_filter!r}"
    leak_report = verify_zero_leak_against_val_real(records, val_records) if val_records is not None else None

    meta_summary = {
        "origin": str(origin),
        "pack_root": str(pack_root),
        "n_total_in_labels_tsv": int(n_total_rows),
        "n_selected": int(len(records)),
        "subset_filter": str(subset_filter),
        "subset_counts": {str(k): int(v) for k, v in sorted(Counter(r["subset"] for r in records).items())},
        "label_status": {str(k): int(v) for k, v in sorted(Counter(r["label_status"] for r in records).items())},
        "source_counts": {str(k): int(v) for k, v in sorted(Counter(r["source"] for r in records).items())},
        "license_counts": {str(k): int(v) for k, v in sorted(Counter(r["license"] for r in records).items())},
        "human_confirmed_counts": {str(k): int(v) for k, v in sorted(Counter(r["human_confirmed"] for r in records).items())},
        "has_eth_count": int(sum(1 for r in records if "Đ" in r["text"])),
        "archive_sha256": str(archive_sha256) if archive_sha256 else None,
        "labels_tsv_sha256": str(labels_tsv_sha256),
        "manifest_sha256": str(manifest_sha256) if manifest_sha256 else None,
        "val_real_leak_gate": leak_report,
    }
    return records, meta_summary

def build_extra_train_checkpoint_meta(extra_records, extra_meta: dict | None, repeat: int = 1) -> dict:
    # Chỉ chứa kiểu nguyên thủy Python để torch.load(..., weights_only=True) của ứng dụng luôn chấp nhận
    em = extra_meta or {}
    return {
        "n": int(len(extra_records)),
        "repeat": int(repeat),
        "effective_samples_per_epoch": int(len(extra_records) * int(repeat)),
        "subset_filter": str(em.get("subset_filter", "all")),
        "subset_counts": {str(k): int(v) for k, v in sorted((em.get("subset_counts") or {}).items())},
        "label_status": {
            str(k): int(v) for k, v in sorted(Counter(r["label_status"] for r in extra_records).items())
        },
        "source_counts": {
            str(k): int(v) for k, v in sorted(Counter(r.get("source", "unknown") for r in extra_records).items())
        },
        "license_counts": {
            str(k): int(v) for k, v in sorted(Counter(r.get("license", "unknown") for r in extra_records).items())
        },
        "human_confirmed_counts": {
            str(k): int(v) for k, v in sorted(Counter(str(r.get("human_confirmed", "false")) for r in extra_records).items())
        },
        "has_eth_count": int(sum(1 for r in extra_records if "Đ" in r["text"])),
        "archive_sha256": str(em["archive_sha256"]) if em.get("archive_sha256") else None,
        "labels_tsv_sha256": str(em["labels_tsv_sha256"]) if em.get("labels_tsv_sha256") else None,
        "manifest_sha256": str(em["manifest_sha256"]) if em.get("manifest_sha256") else None,
        "val_real_nfc_overlap": 0,
    }

def stage_and_load_extra_train(
    archive_path,
    expected_sha256: str,
    fallback_dir,
    local_target_dir,
    local_work_root,
    subset_filter: str,
    val_records,
    strict_if_missing: bool = False,
):
    staged_dir, actual_sha = stage_zip_to_local_ssd(
        archive_path,
        local_target_dir,
        expected_sha256=expected_sha256,
        local_work_root=local_work_root,
        required=False,
        label="ocr_extra_train_clean_20261118.zip",
    )
    if staged_dir is not None:
        return load_extra_train_records(
            staged_dir,
            subset_filter=subset_filter,
            val_records=val_records,
            archive_sha256=actual_sha,
            origin="archive",
        )
    if fallback_dir and Path(fallback_dir).is_dir():
        print(f"[Fallback] Đọc extra_train từ thư mục EXTRA_TRAIN_DIR: {fallback_dir}")
        return load_extra_train_records(
            Path(fallback_dir),
            subset_filter=subset_filter,
            val_records=val_records,
            archive_sha256=None,
            origin="dir",
        )
    if strict_if_missing:
        raise FileNotFoundError(
            f"Cần dữ liệu extra_train cho nhánh T3/T4 nhưng không tìm thấy {archive_path} "
            f"và EXTRA_TRAIN_DIR={fallback_dir!r} đang trống."
        )
    print(
        f"[Lưu ý] Chưa tìm thấy {archive_path} trên Drive (và EXTRA_TRAIN_DIR=None). "
        f"Các nhánh T0/T1/T2 vẫn chạy bình thường; nếu muốn train T3/T4 hãy upload file ZIP lên Drive."
    )
    return [], None

def _read_table_auto(sub_dir: Path) -> tuple[Path, list[dict]]:
    for cand_name, delim in (
        ("labels.tsv", "\t"),
        ("manifest.tsv", "\t"),
        ("labels_vn_clean.tsv", "\t"),
        ("labels.csv", ","),
        ("manifest.csv", ","),
    ):
        p = sub_dir / cand_name
        if p.is_file():
            with p.open("r", encoding="utf-8-sig", newline="") as fh:
                return p, list(csv.DictReader(fh, delimiter=delim))
    raise FileNotFoundError(f"Không tìm thấy bảng nhãn (manifest/labels .tsv/.csv) trong {sub_dir}")

def _resolve_sub_image(sub_dir: Path, row: dict) -> Path:
    rel = (
        row.get("rel_path")
        or row.get("path")
        or row.get("image")
        or row.get("file")
        or ""
    ).strip()
    if not rel:
        raise ValueError(f"Thiếu cột đường dẫn ảnh trong dòng: {row}")
    for cand in (sub_dir / rel, sub_dir / "images" / rel, sub_dir / "images" / Path(rel).name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Không tìm thấy ảnh đánh giá {rel!r} trong {sub_dir}")

def load_eval_pack_datasets(
    eval_root,
    cache_dir=None,
    repack_fn=None,
    val_records=None,
    archive_sha256: str | None = None,
    build_repack_cache: bool = True,
):
    root = Path(eval_root)
    if (root / "synthetic_stress_600").is_dir():
        pack_root = root
    else:
        matches = sorted(p.parent for p in root.rglob("synthetic_stress_600") if p.is_dir())
        if not matches:
            raise FileNotFoundError(f"Không tìm thấy thư mục con synthetic_stress_600 trong {root}")
        pack_root = matches[0]

    out = {"pack_root": str(pack_root), "archive_sha256": archive_sha256, "sets": {}}
    val_nfc = {normalize_plate_nfc(r["text"]) for r in val_records} if val_records is not None else None

    for set_name in ("synthetic_stress_600", "confirmed55", "v3_valid_deleak"):
        sub_dir = pack_root / set_name
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Thiếu bộ đánh giá bắt buộc {set_name!r} trong {pack_root}")
        table_path, raw_rows = _read_table_auto(sub_dir)
        out_img_dir = (Path(cache_dir) / "eval_pack" / set_name) if (cache_dir and build_repack_cache) else None
        if out_img_dir is not None:
            out_img_dir.mkdir(parents=True, exist_ok=True)

        parsed = []
        for idx, r in enumerate(raw_rows):
            img_path = _resolve_sub_image(sub_dir, r)
            raw_gt = (r.get("text_vn") or r.get("text") or r.get("gt_vn") or r.get("gt") or "").strip()
            gt_nfc = normalize_plate_nfc(raw_gt)
            assert len(gt_nfc) >= 1, f"Nhãn rỗng trong {set_name}: {img_path}"
            gt_ascii = normalize_plate_ascii(r.get("text_ascii") or gt_nfc)

            has_q = "?" in gt_nfc
            if set_name != "confirmed55":
                assert not has_q, f"Bộ {set_name} không được chứa '?': {gt_nfc!r}"
                assert set(gt_nfc) <= PARSEQ_CHARSET_SET, f"Ký tự ngoài 34 class trong {set_name}: {gt_nfc!r}"
            else:
                clean_chars = set(gt_nfc.replace("?", ""))
                assert clean_chars <= PARSEQ_CHARSET_SET, f"Ký tự ngoài 34 class trong confirmed55: {gt_nfc!r}"

            flag_raw = str(r.get("is_full_gt", r.get("full_gt", ""))).strip().lower()
            is_full_gt = (not has_q) if flag_raw == "" else (flag_raw in ("1", "true", "yes") and not has_q)
            assert is_full_gt == (not has_q), f"Mâu thuẫn cờ full_gt cho {img_path.name}: {gt_nfc!r}"

            rec = {
                "image_id": str(r.get("sample_id") or r.get("image_id") or f"{set_name}_{idx:04d}_{img_path.stem}"),
                "set_name": set_name,
                "tier": str(r.get("tier") or img_path.parent.name).strip(),
                "text": gt_nfc,
                "text_ascii": gt_ascii,
                "is_full_gt": int(is_full_gt),
                "n_lines": int(r["n_lines"]) if str(r.get("n_lines", "")).strip().isdigit() else None,
                "has_eth": int("Đ" in gt_nfc),
                "image_path": str(img_path),
            }
            if build_repack_cache and repack_fn is not None and out_img_dir is not None:
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Không đọc được ảnh {img_path}")
                rec["width_px"] = int(bgr.shape[1])
                rec["height_px"] = int(bgr.shape[0])
                cached_png = out_img_dir / f"{idx:04d}_{img_path.stem}.png"
                repacked, res = repack_fn(bgr)
                assert cv2.imwrite(str(cached_png), jpeg_roundtrip(repacked, 95))
                rec["repacked_image_path"] = str(cached_png)
                rec["repack_status"] = res.status
                rec["repack_reason"] = res.reason
            else:
                rec["width_px"] = int(r["width_px"]) if str(r.get("width_px", "")).strip().isdigit() else None
                rec["height_px"] = int(r["height_px"]) if str(r.get("height_px", "")).strip().isdigit() else None
                rec["repacked_image_path"] = str(img_path)
                rec["repack_status"] = "not_cached"
                rec["repack_reason"] = "not_cached"
            parsed.append(rec)

        if set_name == "synthetic_stress_600":
            assert len(parsed) == 600, f"synthetic_stress_600 phải có 600 ảnh, thực tế {len(parsed)}"
        elif set_name == "confirmed55":
            assert len(parsed) == 55, f"confirmed55 phải có 55 ảnh, thực tế {len(parsed)}"
            assert sum(x["is_full_gt"] for x in parsed) == 32, "confirmed55 phải có đúng 32 ảnh đủ nhãn (full GT)"
        elif set_name == "v3_valid_deleak" and val_nfc is not None:
            v3_nfc = {x["text"] for x in parsed}
            assert len(v3_nfc & val_nfc) == 0, "v3_valid_deleak còn trùng chuỗi NFC với archive8 val_real!"

        out["sets"][set_name] = {
            "table_path": str(table_path),
            "table_sha256": _sha256_path(table_path),
            "count": len(parsed),
            "records": parsed,
        }
    return out

def stage_and_load_eval_pack(
    archive_path,
    expected_sha256: str,
    fallback_dir,
    local_target_dir,
    local_work_root,
    cache_dir,
    repack_fn,
    val_records=None,
):
    staged_dir, actual_sha = stage_zip_to_local_ssd(
        archive_path,
        local_target_dir,
        expected_sha256=expected_sha256,
        local_work_root=local_work_root,
        required=False,
        label="ocr_eval_pack_20261118.zip",
    )
    if staged_dir is not None:
        return load_eval_pack_datasets(
            staged_dir,
            cache_dir=cache_dir,
            repack_fn=repack_fn,
            val_records=val_records,
            archive_sha256=actual_sha,
            build_repack_cache=True,
        )
    if fallback_dir and Path(fallback_dir).is_dir():
        print(f"[Fallback] Đọc eval_pack từ thư mục EVAL_PACK_DIR: {fallback_dir}")
        return load_eval_pack_datasets(
            Path(fallback_dir),
            cache_dir=cache_dir,
            repack_fn=repack_fn,
            val_records=val_records,
            archive_sha256=None,
            build_repack_cache=True,
        )
    print(
        f"[Thông báo] Chưa upload {archive_path} lên Google Drive — "
        f"bỏ qua êm ái phần đánh giá chẩn đoán mở rộng (không ảnh hưởng huấn luyện và chọn best.pt)."
    )
    return None

# ---- Nạp extra_train + kiểm chống rò rỉ val_real == 0, nạp eval_pack tùy chọn, và đo mốc F ----
PRED_FIELDS = [
    "image_id", "set", "gt_text", "pred_text", "exact_match", "edit_distance",
    "confidence", "repack_status", "repack_reason",
]

def save_set_predictions(rows, set_name, path, with_pose=False):
    fields = PRED_FIELDS + (["yaw", "pitch", "roll"] if with_pose else [])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            row = {
                "image_id": r["image_id"],
                "set": set_name,
                "gt_text": r["text"],
                "pred_text": r["pred_text"],
                "exact_match": int(r["text"] == r["pred_text"]),
                "edit_distance": rt.levenshtein_distance(r["text"], r["pred_text"]),
                "confidence": r["confidence"],
                "repack_status": r["repack_status"],
                "repack_reason": r["repack_reason"],
            }
            if with_pose:
                row.update(yaw=round(r["yaw"], 4), pitch=round(r["pitch"], 4), roll=round(r["roll"], 4))
            writer.writerow(row)

def yaw_bin(yaw):
    a = abs(yaw)
    return "0-15" if a < 15 else "15-30" if a < 30 else "30-45"

def _group_stats(rows, key_fn):
    groups = {}
    for r in rows:
        g = groups.setdefault(key_fn(r), {"count": 0, "exact": 0, "edits": 0, "gt_chars": 0})
        g["count"] += 1
        g["exact"] += int(r["text"] == r["pred_text"])
        g["edits"] += rt.levenshtein_distance(r["text"], r["pred_text"])
        g["gt_chars"] += max(len(r["text"]), 1)
    return {
        k: {
            "count": v["count"],
            "exact_accuracy": v["exact"] / v["count"],
            "exact": v["exact"],
            "edits": v["edits"],
            "cer": v["edits"] / v["gt_chars"],
        }
        for k, v in sorted(groups.items())
    }

def summarize(rows, with_yaw=False):
    out = {
        "metrics": rt.compute_ocr_metrics(rows),
        "by_repack_reason": _group_stats(rows, lambda r: r["repack_reason"]),
    }
    if with_yaw:
        out["by_abs_yaw_bin"] = _group_stats(rows, lambda r: yaw_bin(r["yaw"]))
    return out

def load_real_tilt_records(root):
    root = Path(root)
    out_dir = Path(LOCAL_CACHE_DIR) / "val_real_tilt" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, line in enumerate((root / "labels.tsv").read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip() or (i == 0 and line.lower().startswith("path\t")):
            continue
        rel, text = line.split("\t", 1)
        path = root / rel if (root / rel).is_file() else root / "images" / rel
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read real tilt image: {path}")
        repacked, res = REPACK_FN(bgr)
        out_path = out_dir / f"real_{len(records):04d}.png"
        assert cv2.imwrite(str(out_path), jpeg_roundtrip(repacked, 95))
        records.append({
            "image_id": f"real_{len(records):04d}_{path.stem}",
            "text": normalize_plate_nfc(text.split("\t")[0]),
            "image_path": str(path),
            "repacked_image_path": str(out_path),
            "repack_status": res.status,
            "repack_reason": res.reason,
        })
    return records

_configured_arms = (RUN_ARMS,) if isinstance(RUN_ARMS, str) else tuple(RUN_ARMS)
_need_extra_strict = bool(RUN_TRAIN and any(a in EXTRA_ARMS for a in _configured_arms))
EXTRA_TRAIN_RECORDS, EXTRA_TRAIN_META = stage_and_load_extra_train(
    EXTRA_TRAIN_ARCHIVE,
    EXTRA_TRAIN_SHA256,
    EXTRA_TRAIN_DIR,
    LOCAL_EXTRA_TRAIN_DIR,
    LOCAL_WORK_ROOT,
    EXTRA_SUBSET,
    VAL_RECORDS,
    strict_if_missing=_need_extra_strict,
)
if EXTRA_TRAIN_META is not None:
    (Path(LOCAL_ARTIFACTS_DIR) / "extra_train_audit.json").write_text(
        json.dumps(EXTRA_TRAIN_META, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[OK] EXTRA_TRAIN đã qua cổng chống rò rỉ val_real == 0:")
    print(json.dumps({k: v for k, v in EXTRA_TRAIN_META.items() if k != "pack_root"}, ensure_ascii=False, indent=2))

EVAL_PACK_DATA = (
    stage_and_load_eval_pack(
        EVAL_PACK_ARCHIVE,
        EVAL_PACK_SHA256,
        EVAL_PACK_DIR,
        LOCAL_EVAL_PACK_DIR,
        LOCAL_WORK_ROOT,
        LOCAL_CACHE_DIR,
        REPACK_FN,
        val_records=VAL_RECORDS,
    )
    if RUN_DIAGNOSTIC_EVAL
    else None
)
if EVAL_PACK_DATA is not None:
    print(
        "[OK] EVAL_PACK chỉ-đọc đã sẵn sàng:",
        {k: v["count"] for k, v in EVAL_PACK_DATA["sets"].items()},
    )

F_MODEL = baseline_model
F_TILT_PREDS = evaluate_validation_records(F_MODEL, VAL_TILT_RECORDS, use_repacked_path=True)
F_TILT_METRICS = rt.compute_ocr_metrics(F_TILT_PREDS)
REAL_TILT_RECORDS = load_real_tilt_records(REAL_TILT_DIR) if REAL_TILT_DIR else []
F_REAL_TILT_PREDS = (
    evaluate_validation_records(F_MODEL, REAL_TILT_RECORDS, use_repacked_path=True) if REAL_TILT_RECORDS else []
)
F_REAL_TILT_METRICS = rt.compute_ocr_metrics(F_REAL_TILT_PREDS) if F_REAL_TILT_PREDS else None

F_SUMMARY = {
    "val_real": summarize(BASE_PREDS),
    "val_tilt (tổng hợp, không phải ảnh thật)": summarize(F_TILT_PREDS, with_yaw=True),
}
if F_REAL_TILT_METRICS:
    F_SUMMARY["val_real_tilt"] = summarize(F_REAL_TILT_PREDS)
out_dir = Path(LOCAL_ARTIFACTS_DIR)
save_set_predictions(BASE_PREDS, "val_real", out_dir / "F_val_real_predictions.csv")
save_set_predictions(F_TILT_PREDS, "val_tilt", out_dir / "F_val_tilt_predictions.csv", with_pose=True)
if F_REAL_TILT_PREDS:
    save_set_predictions(F_REAL_TILT_PREDS, "val_real_tilt", out_dir / "F_val_real_tilt_predictions.csv")
(out_dir / "F_baseline_summary.json").write_text(json.dumps(F_SUMMARY, ensure_ascii=False, indent=2), encoding="utf-8")
print("F val_real:", BASE_METRICS["exact_matches"], "/646, edit", BASE_METRICS["total_edit_distance"], "CER", BASE_METRICS["cer"])
print("F val_tilt (tổng hợp):", F_TILT_METRICS["exact_matches"], "/646, edit", F_TILT_METRICS["total_edit_distance"], "CER", F_TILT_METRICS["cer"])
"""

ARM_DATASETS_AND_PREVIEW = r"""

def _worker_init(_worker_id):
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def make_cuda_grad_scaler(enabled: bool = True):
    # Dùng torch.amp.GradScaler('cuda', ...) cho PyTorch >= 2.4 / 2.11 (không sinh FutureWarning),
    # tự động fallback về torch.cuda.amp.GradScaler(...) trên PyTorch 2.2.1 cũ.
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=bool(enabled))
    return torch.cuda.amp.GradScaler(enabled=bool(enabled))


def cuda_autocast(enabled: bool = True):
    # Dùng torch.amp.autocast('cuda', ...) chuẩn PyTorch 2.x, có fallback cho môi trường cũ.
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=bool(enabled))
    return torch.cuda.amp.autocast(enabled=bool(enabled))


class Tilt3DPlateDataset(Dataset):
    # Chuỗi T1..T4: crop gốc BGR -> warp 3D -> (T2/T4: lowres_downscale) -> photometric -> repack online -> JPEG q95 -> transform
    def __init__(self, records, transform, seed, aug_cfg, repack_fn):
        self.records, self.transform, self.seed = records, transform, seed
        self.aug_cfg, self.repack_fn = aug_cfg, repack_fn
        self._rng = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read train image: {rec['image_id']}")
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed ^ torch.initial_seed())
        final, info = augment_then_repack(bgr, self._rng, self.aug_cfg, self.repack_fn)
        rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
        flags = torch.tensor(
            [int(info["attempted"]), int(info["geo_fallback"]), int(info.get("lowres", False))],
            dtype=torch.long,
        )
        return self.transform(Image.fromarray(rgb)), rec["text"], flags


def build_arm_train_records(arm_name: str):
    assert arm_name in ALL_ARMS, f"Nhánh không hợp lệ: {arm_name!r}"
    if arm_name in EXTRA_ARMS:
        assert EXTRA_TRAIN_RECORDS, (
            f"Nhánh {arm_name} cần dữ liệu extra_train! Hãy kiểm tra EXTRA_TRAIN_ARCHIVE ở Mục 1 rồi chạy lại Mục 11."
        )
        return list(TRAIN_RECORDS) + list(EXTRA_TRAIN_RECORDS) * int(EXTRA_REPEAT)
    return list(TRAIN_RECORDS)


import time as _time

_stats_t1 = Counter()
_t0 = _time.perf_counter()
for _i in range(500):
    _bgr = cv2.imread(TRAIN_RECORDS[_i % len(TRAIN_RECORDS)]["image_path"], cv2.IMREAD_COLOR)
    _, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 1000 + _i), aug_cfg_for("T1"), REPACK_FN)
    _stats_t1["attempted"] += int(_info["attempted"])
    _stats_t1["applied"] += int(_info["applied"])
    _stats_t1["geo_fallback"] += int(_info["geo_fallback"])
    _stats_t1["status_" + _info["repack_status"]] += 1
PREVIEW_STATS = {
    "samples": 500,
    **dict(_stats_t1),
    "geo_fallback_rate_of_attempted": _stats_t1["geo_fallback"] / max(_stats_t1["attempted"], 1),
    "seconds_per_sample": (_time.perf_counter() - _t0) / 500,
}
print("Preview T1 trên 500 mẫu:", json.dumps(PREVIEW_STATS, ensure_ascii=False))
(Path(LOCAL_ARTIFACTS_DIR) / "t1_preview_stats.json").write_text(json.dumps(PREVIEW_STATS, indent=2), encoding="utf-8")

_pool_t4 = (list(TRAIN_RECORDS) + list(EXTRA_TRAIN_RECORDS) * int(EXTRA_REPEAT)) if EXTRA_TRAIN_RECORDS else list(TRAIN_RECORDS)
_stats_t4 = {"samples": 0, "lowres": 0, "widths": [], "applied_3d": 0}
for _i in range(500):
    _rec = _pool_t4[(_i * 13) % len(_pool_t4)]
    _bgr = cv2.imread(_rec["image_path"], cv2.IMREAD_COLOR)
    _, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 5000 + _i), aug_cfg_for("T4"), REPACK_FN)
    _stats_t4["samples"] += 1
    _stats_t4["applied_3d"] += int(_info["applied"])
    _stats_t4["lowres"] += int(_info["lowres"])
    if _info["lowres"]:
        _stats_t4["widths"].append(int(_info["lowres_w"]))
T4_PREVIEW_STATS = {
    "pool_size": len(_pool_t4),
    "extra_train_included": len(EXTRA_TRAIN_RECORDS),
    "samples": _stats_t4["samples"],
    "applied_3d": _stats_t4["applied_3d"],
    "lowres_applied": _stats_t4["lowres"],
    "lowres_width_min_med_max": (
        [min(_stats_t4["widths"]), int(np.median(_stats_t4["widths"])), max(_stats_t4["widths"])]
        if _stats_t4["widths"]
        else None
    ),
}
print("Preview T4 (3D + lowres + extra_train) trên 500 mẫu:", json.dumps(T4_PREVIEW_STATS, ensure_ascii=False))
(Path(LOCAL_ARTIFACTS_DIR) / "t4_preview_stats.json").write_text(json.dumps(T4_PREVIEW_STATS, indent=2), encoding="utf-8")

_preview_items = (EXTRA_TRAIN_RECORDS[:6] + TRAIN_RECORDS[:6]) if len(EXTRA_TRAIN_RECORDS) >= 6 else TRAIN_RECORDS[:12]
fig, axes = plt.subplots(3, 4, figsize=(15, 8))
for _ax, (_i, _rec) in zip(axes.flat, enumerate(_preview_items)):
    _bgr = cv2.imread(_rec["image_path"], cv2.IMREAD_COLOR)
    _img, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 7000 + _i), aug_cfg_for("T4"), REPACK_FN)
    _tag = "extra" if str(_rec["image_id"]).startswith("extra_") else "arch8"
    _pose = f"y{_info['yaw']:.0f}/p{_info['pitch']:.0f}/r{_info['roll']:.0f}" if _info["applied"] else "no-warp"
    _lr = f"lr={_info['lowres_w']}px" if _info["lowres"] else f"w={_bgr.shape[1]}px"
    _ax.imshow(cv2.cvtColor(_img, cv2.COLOR_BGR2RGB))
    _ax.set_title(f"[{_tag}] {_rec['text']} | {_info['repack_status']}\n{_pose} | {_lr}", fontsize=8)
    _ax.axis("off")
fig.suptitle("Preview nhánh đề xuất T4 (archive8 + extra_train + 3D warp + lowres_downscale)")
fig.tight_layout()
fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "t4_train_preview.png", dpi=160)
plt.show()
"""

SMOKE = r"""
_smoke_arm = "T4" if EXTRA_TRAIN_RECORDS else "T1"
_smoke_records = build_arm_train_records(_smoke_arm)
smoke_ds = Tilt3DPlateDataset(_smoke_records, PARSEQ_TRANSFORM, SEED, aug_cfg_for(_smoke_arm), REPACK_FN)
smoke_loader = DataLoader(
    smoke_ds,
    batch_size=8,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
    num_workers=0,
)
smoke_images, smoke_labels, smoke_flags = next(iter(smoke_loader))
assert tuple(smoke_images.shape) == (8, 3, IMG_HEIGHT, IMG_WIDTH)
assert torch.isfinite(smoke_images).all() and smoke_images.min() >= -1 and smoke_images.max() <= 1
smoke_model = load_parseq_tiny_model(F_CHECKPOINT)
smoke_model.rng = np.random.default_rng(SEED)
smoke_model.train()
smoke_loss = parseq_training_loss(smoke_model, smoke_images.to(DEVICE), list(smoke_labels))
smoke_loss.backward()
grad_sq = [p.grad.float().pow(2).sum() for p in smoke_model.parameters() if p.grad is not None]
grad_norm = float(torch.stack(grad_sq).sum().sqrt().detach().item())
smoke_loss_val = float(smoke_loss.detach().item())
assert np.isfinite(smoke_loss_val) and np.isfinite(grad_norm) and grad_norm > 0
print(
    f"[OK] Smoke {_smoke_arm} ({len(_smoke_records)} mẫu): "
    f"loss={smoke_loss_val:.4f}, grad_norm={grad_norm:.4f} (không lưu checkpoint)"
)
del smoke_model, smoke_loss
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
"""

PILOT = r"""
import math

if DEVICE.type == "cuda":
    _pilot_arm = "T4" if EXTRA_TRAIN_RECORDS else "T1"
    _pilot_records = build_arm_train_records(_pilot_arm)
    pilot_loader = DataLoader(
        Tilt3DPlateDataset(_pilot_records, PARSEQ_TRANSFORM, SEED, aug_cfg_for(_pilot_arm), REPACK_FN),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    pilot_model = load_parseq_tiny_model(F_CHECKPOINT)
    pilot_model.rng = np.random.default_rng(SEED)
    pilot_model.train()
    pilot_opt = torch.optim.AdamW(pilot_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pilot_scaler = make_cuda_grad_scaler(enabled=True)
    torch.cuda.reset_peak_memory_stats()
    data_wait = compute = 0.0
    it = iter(pilot_loader)
    for _step in range(100):
        t0 = time.perf_counter()
        images, labels, _flags = next(it)
        data_wait += time.perf_counter() - t0
        t1 = time.perf_counter()
        images = images.to(DEVICE, non_blocking=True)
        pilot_opt.zero_grad(set_to_none=True)
        with cuda_autocast(enabled=True):
            loss = parseq_training_loss(pilot_model, images, list(labels))
        pilot_scaler.scale(loss).backward()
        pilot_scaler.step(pilot_opt)
        pilot_scaler.update()
        torch.cuda.synchronize()
        compute += time.perf_counter() - t1
    sec_per_step = (data_wait + compute) / 100
    steps_t1_t2 = math.ceil(len(TRAIN_RECORDS) / BATCH_SIZE)
    steps_t3_t4 = (
        math.ceil((len(TRAIN_RECORDS) + len(EXTRA_TRAIN_RECORDS) * int(EXTRA_REPEAT)) / BATCH_SIZE)
        if EXTRA_TRAIN_RECORDS
        else None
    )
    PILOT_STATS = {
        "pilot_arm": _pilot_arm,
        "steps": 100,
        "sec_per_step": sec_per_step,
        "data_wait_percent": 100 * data_wait / (data_wait + compute),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "steps_per_epoch_t1_t2": steps_t1_t2,
        "steps_per_epoch_t3_t4": steps_t3_t4,
        "est_epoch_seconds_t1_t2": steps_t1_t2 * sec_per_step,
        "est_epoch_seconds_t3_t4": (steps_t3_t4 * sec_per_step) if steps_t3_t4 else None,
        "note": "Pilot dùng model tạm rồi giải phóng ngay, không lưu trọng số",
    }
    (Path(LOCAL_ARTIFACTS_DIR) / "pilot_stats.json").write_text(json.dumps(PILOT_STATS, indent=2), encoding="utf-8")
    print(json.dumps(PILOT_STATS, indent=2))
    del pilot_model, pilot_opt, pilot_loader
    torch.cuda.empty_cache()
else:
    print("SKIP pilot: cần GPU (Runtime > Change runtime type > A100 GPU)")
"""

TRAIN = r"""
import random
import shutil

def make_export_state(model, epoch, met_real, met_tilt, arm):
    if arm == "T0":
        augmentation = {"type": "legacy_photometric_on_cached_repack"}
    elif arm in ("T1", "T2", "T3", "T4"):
        aug_type = "warp3d_photometric_online_repack" + ("_lowres" if arm in LOWRES_ARMS else "")
        augmentation = {"type": aug_type, **aug_cfg_for(arm).as_dict()}
        if arm in EXTRA_ARMS:
            augmentation["extra_train"] = build_extra_train_checkpoint_meta(
                EXTRA_TRAIN_RECORDS, EXTRA_TRAIN_META, repeat=int(EXTRA_REPEAT)
            )
    else:
        raise ValueError(f"Nhánh không hợp lệ: {arm!r}")
    return {
        "schema": "parseq-repack-checkpoint/1",
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "epoch": int(epoch),
        "repack_config": rt.asdict(cfg),
        "inference_config": {
            "decode_ar": True,
            "refine_iters": 1,
            "jpeg_cache_quality": 95,
            "img_size": [64, 192],
        },
        "val_metrics": met_real,
        "val_tilt_metrics": met_tilt,
        "parent_sha256": F_SHA256,
        "run_id": RUN_ID,
        "arm": arm,
        "augmentation": augmentation,
        "selection_rule": "val_real_not_worse_than_F_and_val_tilt_better",
    }

def meets_gate(met_real, met_tilt):
    # Cổng chọn best.pt giữ nguyên nghiêm ngặt: val_real (exact >= 523 và edit <= 333) + val_tilt (edit < F)
    return (
        met_real["exact_matches"] >= BASE_METRICS["exact_matches"]
        and met_real["total_edit_distance"] <= BASE_METRICS["total_edit_distance"]
        and met_tilt["total_edit_distance"] < F_TILT_METRICS["total_edit_distance"]
    )

def capture_rng(generator, model):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "loader_generator": generator.get_state(),
        "model_rng": model.rng.bit_generator.state,
    }

def restore_rng(state, generator, model):
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    generator.set_state(state["loader_generator"])
    model.rng.bit_generator.state = state["model_rng"]

def sync_to_drive(arm_dir, names):
    drive_arm = Path(DRIVE_EXPORT_ROOT) / arm_dir.name
    if not (RUN_EXPORT_TO_DRIVE and Path("/content/drive/MyDrive").is_dir()):
        return
    try:
        drive_arm.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (arm_dir / name).is_file():
                shutil.copy2(arm_dir / name, drive_arm / name)
    except Exception as exc:
        print("[Lưu ý] chưa đồng bộ được lên Drive:", exc)

def train_arm(arm_name, seed=None):
    seed = SEED if seed is None else int(seed)
    tag = arm_name if seed == SEED else f"{arm_name}_seed{seed}"
    arm_dir = Path(LOCAL_ARTIFACTS_DIR) / tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    drive_arm = Path(DRIVE_EXPORT_ROOT) / tag
    if not (arm_dir / "last.pt").is_file() and (drive_arm / "last.pt").is_file():
        for item in drive_arm.glob("*"):
            if item.is_file():
                shutil.copy2(item, arm_dir / item.name)
        print(tag, "khôi phục từ Drive để resume")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_records = build_arm_train_records(arm_name)
    if arm_name in EXTRA_ARMS:
        verify_zero_leak_against_val_real(EXTRA_TRAIN_RECORDS, VAL_RECORDS)
    ds = (
        AugmentedPlateDataset(TRAIN_RECORDS, PARSEQ_TRANSFORM, seed)
        if arm_name == "T0"
        else Tilt3DPlateDataset(train_records, PARSEQ_TRANSFORM, seed, aug_cfg_for(arm_name), REPACK_FN)
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    model = load_parseq_tiny_model(F_CHECKPOINT)
    model.rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = make_cuda_grad_scaler(enabled=DEVICE.type == "cuda")

    history, best_tilt_key, best_elig_key, start_epoch = [], None, None, 1
    last_path = arm_dir / "last.pt"
    if last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        restore_rng(ck["rng"], generator, model)
        history, best_tilt_key, best_elig_key = ck["history"], ck["best_tilt_key"], ck["best_elig_key"]
        start_epoch = ck["epoch"] + 1
        print(tag, "resume từ epoch", ck["epoch"])

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        start = time.perf_counter()
        total_loss, steps, attempted, fallback, lowres_cnt = 0.0, 0, 0, 0, 0
        for batch in loader:
            images, labels = batch[0].to(DEVICE, non_blocking=True), list(batch[1])
            if len(batch) > 2:
                attempted += int(batch[2][:, 0].sum())
                fallback += int(batch[2][:, 1].sum())
                if batch[2].shape[1] > 2:
                    lowres_cnt += int(batch[2][:, 2].sum())
            optimizer.zero_grad(set_to_none=True)
            with cuda_autocast(enabled=DEVICE.type == "cuda"):
                loss = parseq_training_loss(model, images, labels, label_smoothing=0.0)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            steps += 1
        scheduler.step()

        preds_real = evaluate_validation_records(model, VAL_RECORDS, use_repacked_path=True)
        met_real = rt.compute_ocr_metrics(preds_real)
        preds_tilt = evaluate_validation_records(model, VAL_TILT_RECORDS, use_repacked_path=True)
        met_tilt = rt.compute_ocr_metrics(preds_tilt)
        eligible = meets_gate(met_real, met_tilt)
        record = {
            "arm": arm_name,
            "tag": tag,
            "seed": seed,
            "epoch": epoch,
            "train_samples": len(train_records),
            "train_loss": total_loss / max(steps, 1),
            "steps": steps,
            "val_real_exact": met_real["exact_matches"],
            "val_real_edit": met_real["total_edit_distance"],
            "val_real_cer": met_real["cer"],
            "val_tilt_exact": met_tilt["exact_matches"],
            "val_tilt_edit": met_tilt["total_edit_distance"],
            "val_tilt_cer": met_tilt["cer"],
            "geo_attempted": attempted,
            "geo_fallback": fallback,
            "geo_fallback_rate": (fallback / attempted) if attempted else None,
            "lowres_applied": lowres_cnt,
            "eligible": eligible,
            "epoch_seconds": time.perf_counter() - start,
        }
        history.append(record)
        (arm_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"{tag} epoch {epoch}: loss={record['train_loss']:.4f} "
            f"real {met_real['exact_matches']}/646 edit {met_real['total_edit_distance']} | "
            f"tilt {met_tilt['exact_matches']}/646 edit {met_tilt['total_edit_distance']} "
            f"eligible={eligible} lowres={lowres_cnt} time={record['epoch_seconds']:.0f}s",
            flush=True,
        )
        state = make_export_state(model, epoch, met_real, met_tilt, arm_name)
        tilt_key = (met_tilt["cer"], met_real["cer"])
        if best_tilt_key is None or tilt_key < tuple(best_tilt_key):
            best_tilt_key = list(tilt_key)
            torch.save(state, arm_dir / "best_tilt_candidate.pt")
            save_set_predictions(preds_real, "val_real", arm_dir / "best_tilt_candidate_val_real_predictions.csv")
            save_set_predictions(preds_tilt, "val_tilt", arm_dir / "best_tilt_candidate_val_tilt_predictions.csv", with_pose=True)
        elig_key = (met_tilt["total_edit_distance"], met_real["total_edit_distance"])
        if eligible and (best_elig_key is None or elig_key < tuple(best_elig_key)):
            best_elig_key = list(elig_key)
            torch.save(state, arm_dir / "best_eligible.pt")
        torch.save(
            {
                **state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": capture_rng(generator, model),
                "history": history,
                "best_tilt_key": best_tilt_key,
                "best_elig_key": best_elig_key,
            },
            last_path,
        )
        sync_to_drive(arm_dir, ["last.pt", "history.json", "best_tilt_candidate.pt", "best_eligible.pt"])
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "arm": arm_name,
        "tag": tag,
        "seed": seed,
        "dir": str(arm_dir),
        "history_path": str(arm_dir / "history.json"),
        "best_tilt_key": best_tilt_key,
        "best_eligible_key": best_elig_key,
    }

if RUN_TRAIN:
    assert DEVICE.type == "cuda", "Chọn GPU (A100) trong Runtime trước khi bật RUN_TRAIN=True"
    assert TEST_LOCKED is True, "Tập test phải luôn khóa"
    assert rt.asdict(cfg) == rt.asdict(rt.RepackConfig()), "RepackConfig không được lệch mặc định"
    _arms = (RUN_ARMS,) if isinstance(RUN_ARMS, str) else tuple(RUN_ARMS)
    assert _arms and set(_arms) <= set(ALL_ARMS), f"RUN_ARMS phải là tập con của {ALL_ARMS}, hiện tại: {RUN_ARMS!r}"
    if any(a in EXTRA_ARMS for a in _arms):
        assert EXTRA_TRAIN_RECORDS, "Nhánh T3/T4 yêu cầu nạp thành công ocr_extra_train_clean_20261118.zip ở Mục 11"
    ARM_RESULTS = [train_arm(arm) for arm in _arms]
    for _extra in EXTRA_SEEDS:
        if int(_extra) != SEED:
            ARM_RESULTS += [train_arm(arm, _extra) for arm in _arms]
    (Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json").write_text(
        json.dumps(ARM_RESULTS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if RUN_EXPORT_TO_DRIVE and Path("/content/drive/MyDrive").is_dir():
        Path(DRIVE_EXPORT_ROOT).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json", Path(DRIVE_EXPORT_ROOT) / "arm_results.json")
else:
    print("Đang ở chế độ an toàn RUN_TRAIN=False. Kiểm tra xong preflight, smoke và pilot rồi bật RUN_TRAIN=True ở Mục 1.")
"""

COMPARE = r"""
def eval_checkpoint_file(path):
    model = load_parseq_tiny_model(str(path))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.model.refine_iters = ck["inference_config"]["refine_iters"]
    p_real = evaluate_validation_records(model, VAL_RECORDS, use_repacked_path=True)
    p_tilt = evaluate_validation_records(model, VAL_TILT_RECORDS, use_repacked_path=True)
    p_rt = evaluate_validation_records(model, REAL_TILT_RECORDS, use_repacked_path=True) if REAL_TILT_RECORDS else []
    del model
    return ck, p_real, p_tilt, p_rt

DECISION = {"decision": "not_trained", "selected": None, "gate_inputs": ["archive8_val_real", "archive8_val_tilt"]}
COMPARISON = []
CANDIDATES = []

_arm_results_path = Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json"
_active_results = globals().get("ARM_RESULTS") or (
    json.loads(_arm_results_path.read_text(encoding="utf-8")) if _arm_results_path.is_file() else None
)

if _active_results:
    # Xét các nhánh seed chính cho cổng best.pt (tránh thiên lệch chọn cherry-pick qua nhiều seed);
    # các thư mục seed phụ từ EXTRA_SEEDS vẫn được chấm và ghi đầy đủ vào bảng COMPARISON & seed_stability.
    _tags_in_order = []
    for _r in _active_results:
        _t = _r.get("tag") or _r["arm"]
        if _t not in _tags_in_order:
            _tags_in_order.append(_t)
    for _base_arm in ALL_ARMS:
        if _base_arm not in _tags_in_order and (Path(LOCAL_ARTIFACTS_DIR) / _base_arm).is_dir():
            _tags_in_order.append(_base_arm)

    for tag in _tags_in_order:
        base_arm = tag.split("_seed")[0]
        is_primary_seed = "_seed" not in tag
        for fname in ("best_tilt_candidate.pt", "best_eligible.pt"):
            path = Path(LOCAL_ARTIFACTS_DIR) / tag / fname
            if not path.is_file():
                continue
            ck, p_real, p_tilt, p_rt = eval_checkpoint_file(path)
            m_real, m_tilt = rt.compute_ocr_metrics(p_real), rt.compute_ocr_metrics(p_tilt)
            assert m_real["exact_matches"] == ck["val_metrics"]["exact_matches"]
            assert m_real["total_edit_distance"] == ck["val_metrics"]["total_edit_distance"]
            assert m_tilt["total_edit_distance"] == ck["val_tilt_metrics"]["total_edit_distance"]
            entry = {
                "arm": base_arm,
                "tag": tag,
                "is_primary_seed": is_primary_seed,
                "file": fname,
                "epoch": ck["epoch"],
                "path": str(path),
                "eligible": meets_gate(m_real, m_tilt),
                "val_real": m_real,
                "val_tilt": m_tilt,
                "val_real_tilt": rt.compute_ocr_metrics(p_rt) if p_rt else None,
                "preds_tilt": p_tilt,
                "preds_real": p_real,
            }
            CANDIDATES.append(entry)
            save_set_predictions(
                p_real, "val_real", Path(LOCAL_ARTIFACTS_DIR) / f"{tag}_{fname[:-3]}_val_real_predictions.csv"
            )
            save_set_predictions(
                p_tilt, "val_tilt", Path(LOCAL_ARTIFACTS_DIR) / f"{tag}_{fname[:-3]}_val_tilt_predictions.csv", with_pose=True
            )

    eligible_list = sorted(
        [c for c in CANDIDATES if c["is_primary_seed"] and c["eligible"]],
        key=lambda c: (c["val_tilt"]["total_edit_distance"], c["val_real"]["total_edit_distance"]),
    )
    best_pt_path = Path(LOCAL_ARTIFACTS_DIR) / "best.pt"
    if eligible_list:
        chosen = eligible_list[0]
        state = torch.load(chosen["path"], map_location="cpu", weights_only=True)
        state["source_checkpoint"] = f"{chosen['tag']}/{chosen['file']}"
        assert state["repack_config"] == rt.asdict(rt.RepackConfig())
        torch.save(state, best_pt_path)
        ck, p_real, p_tilt, _ = eval_checkpoint_file(best_pt_path)
        assert rt.compute_ocr_metrics(p_real)["total_edit_distance"] == chosen["val_real"]["total_edit_distance"]
        assert rt.compute_ocr_metrics(p_tilt)["total_edit_distance"] == chosen["val_tilt"]["total_edit_distance"]
        DECISION = {
            "decision": "best_pt_created",
            "selected": state["source_checkpoint"],
            "epoch": state["epoch"],
            "gate_inputs": ["archive8_val_real", "archive8_val_tilt"],
        }
    else:
        if best_pt_path.is_file():
            best_pt_path.unlink()
        DECISION = {
            "decision": "no_eligible_candidate_keep_F",
            "selected": None,
            "gate_inputs": ["archive8_val_real", "archive8_val_tilt"],
        }

    COMPARISON = [
        {
            "model": "F",
            "arm": "F",
            "tag": "F",
            "epoch": 8,
            "eligible": None,
            "val_real": BASE_METRICS,
            "val_tilt": F_TILT_METRICS,
            "val_real_tilt": F_REAL_TILT_METRICS,
        }
    ]
    COMPARISON += [
        {k: c[k] for k in ("arm", "tag", "file", "epoch", "eligible", "val_real", "val_tilt", "val_real_tilt")}
        | {"model": f"{c['tag']}/{c['file']}"}
        for c in CANDIDATES
    ]
    print("Quyết định best.pt (CHỈ dựa trên val_real + val_tilt):", json.dumps(DECISION, ensure_ascii=False))
    for row in COMPARISON:
        print(
            f"{row['model']:<36} val_real {row['val_real']['exact_matches']}/646 edit {row['val_real']['total_edit_distance']} "
            f"| val_tilt {row['val_tilt']['exact_matches']}/646 edit {row['val_tilt']['total_edit_distance']} "
            f"| eligible={row['eligible']}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for arm, style in (("T0", "o--"), ("T1", "s-"), ("T2", "^-."), ("T3", "d-"), ("T4", "*-")):
        hist_path = Path(LOCAL_ARTIFACTS_DIR) / arm / "history.json"
        if not hist_path.is_file():
            continue
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        axes[0].plot([h["epoch"] for h in hist], [h["val_real_edit"] for h in hist], style, label=arm)
        axes[1].plot([h["epoch"] for h in hist], [h["val_tilt_edit"] for h in hist], style, label=arm)
    axes[0].axhline(BASE_METRICS["total_edit_distance"], color="gray", linestyle=":", label="F")
    axes[1].axhline(F_TILT_METRICS["total_edit_distance"], color="gray", linestyle=":", label="F")
    axes[0].set_title("val_real: tổng edit distance")
    axes[1].set_title("val_tilt (tổng hợp): tổng edit distance")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "history_edit_by_epoch.png", dpi=160)
    plt.show()

    focus = (
        next((c for c in CANDIDATES if c["tag"] == "T4" and c["file"] == "best_tilt_candidate.pt"), None)
        or next((c for c in CANDIDATES if c["tag"] == "T1" and c["file"] == "best_tilt_candidate.pt"), None)
    )
    if focus:
        f_by_id = {r["image_id"]: r for r in F_TILT_PREDS}
        def _gap(r):
            return rt.levenshtein_distance(r["text"], f_by_id[r["image_id"]]["pred_text"]) - rt.levenshtein_distance(r["text"], r["pred_text"])
        good_cases = sorted(
            [r for r in focus["preds_tilt"] if r["text"] == r["pred_text"] != f_by_id[r["image_id"]]["pred_text"]],
            key=lambda r: -_gap(r),
        )[:12]
        bad_cases = sorted(
            [r for r in focus["preds_tilt"] if r["text"] == f_by_id[r["image_id"]]["pred_text"] != r["pred_text"]],
            key=_gap,
        )[:12]
        fig, axes = plt.subplots(6, 4, figsize=(16, 14))
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(list(axes.flat)[:12], good_cases):
            ax.imshow(cv2.cvtColor(cv2.imread(r["repacked_image_path"]), cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{focus['tag']} đúng, F sai | GT {r['text']}\nF {f_by_id[r['image_id']]['pred_text']} | {focus['tag']} {r['pred_text']}",
                fontsize=7,
            )
        for ax, r in zip(list(axes.flat)[12:], bad_cases):
            ax.imshow(cv2.cvtColor(cv2.imread(r["repacked_image_path"]), cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"F đúng, {focus['tag']} sai | GT {r['text']}\nF {f_by_id[r['image_id']]['pred_text']} | {focus['tag']} {r['pred_text']}",
                fontsize=7,
            )
        fig.suptitle(f"val_tilt (tổng hợp): 12 ca {focus['tag']} đúng F sai (trên) và 12 ca ngược lại (dưới)")
        fig.tight_layout()
        fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / f"{focus['tag'].lower()}_vs_f_cases.png", dpi=160)
        plt.show()
else:
    print("Chưa có lượt train nào trong phiên này (RUN_TRAIN=False).")
"""

DIAGNOSTIC_EVAL = r"""
# Đánh giá chẩn đoán sau huấn luyện trên eval_pack (CHỈ ĐỌC — tuyệt đối KHÔNG tham gia chọn best.pt)
import csv as _diag_csv
import shutil as _diag_shutil

def _compat_wildcard_match(gt: str, pred: str) -> bool:
    return gt == pred or (len(gt) == len(pred) and all(g == "?" or g == p for g, p in zip(gt, pred)))

def score_diagnostic_predictions(rows: list[dict], wildcard_mode: bool = False) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "exact_matches": 0, "accuracy": 0.0, "total_edit_distance": None, "total_gt_chars": 0, "cer": None}
    if wildcard_mode:
        compat_ok = sum(int(_compat_wildcard_match(r["text"], r["pred_text"])) for r in rows)
        return {
            "n": n,
            "compat_matches": compat_ok,
            "compat_accuracy": compat_ok / n,
            "exact_matches": compat_ok,
            "accuracy": compat_ok / n,
            "total_edit_distance": None,
            "total_gt_chars": sum(len(r["text"]) for r in rows),
            "cer": None,
        }
    exact_vn = sum(int(r["text"] == r["pred_text"]) for r in rows)
    edit_vn = sum(rt.levenshtein_distance(r["text"], r["pred_text"]) for r in rows)
    chars_vn = sum(max(len(r["text"]), 1) for r in rows)
    exact_asc = sum(int(normalize_plate_ascii(r["text"]) == normalize_plate_ascii(r["pred_text"])) for r in rows)
    edit_asc = sum(
        rt.levenshtein_distance(normalize_plate_ascii(r["text"]), normalize_plate_ascii(r["pred_text"])) for r in rows
    )
    return {
        "n": n,
        "exact_matches": exact_vn,
        "accuracy": exact_vn / n,
        "total_edit_distance": edit_vn,
        "total_gt_chars": chars_vn,
        "cer": edit_vn / chars_vn,
        "exact_matches_ascii": exact_asc,
        "accuracy_ascii": exact_asc / n,
        "total_edit_distance_ascii": edit_asc,
        "cer_ascii": edit_asc / chars_vn,
    }

DIAGNOSTIC_SUMMARY = None
if EVAL_PACK_DATA is not None and RUN_DIAGNOSTIC_EVAL:
    _best_pt_file = Path(LOCAL_ARTIFACTS_DIR) / "best.pt"
    _best_pt_sha_before = _sha256_path(_best_pt_file) if _best_pt_file.is_file() else None

    _models_to_eval = [{"label": "F", "path": F_CHECKPOINT, "refine_iters": 1}]
    for _c in CANDIDATES:
        _models_to_eval.append({
            "label": f"{_c['tag']}/{_c['file'][:-3]}",
            "path": _c["path"],
            "refine_iters": 1,
        })
    if _best_pt_file.is_file():
        _models_to_eval.append({"label": "selected/best", "path": str(_best_pt_file), "refine_iters": 1})

    _pred_cache_by_sha = {}
    _per_model_preds = {}
    for _mspec in _models_to_eval:
        _msha = _sha256_path(Path(_mspec["path"]))
        if _msha not in _pred_cache_by_sha:
            _m = load_parseq_tiny_model(str(_mspec["path"]))
            _m.model.refine_iters = int(_mspec["refine_iters"])
            _pred_cache_by_sha[_msha] = {
                sname: [
                    {**r, "pred_text": normalize_plate_nfc(r["pred_text"])}
                    for r in evaluate_validation_records(_m, sinfo["records"], use_repacked_path=True)
                ]
                for sname, sinfo in EVAL_PACK_DATA["sets"].items()
            }
            del _m
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        _per_model_preds[_mspec["label"]] = _pred_cache_by_sha[_msha]

    _diag_dir = Path(LOCAL_ARTIFACTS_DIR) / "diagnostic_predictions"
    _diag_dir.mkdir(parents=True, exist_ok=True)
    for _sname, _sinfo in EVAL_PACK_DATA["sets"].items():
        _base_recs = _sinfo["records"]
        _wide_rows = []
        for _idx, _br in enumerate(_base_recs):
            _wrow = {
                "image_id": _br["image_id"],
                "set_name": _sname,
                "tier": _br["tier"],
                "gt_text": _br["text"],
                "is_full_gt": _br["is_full_gt"],
                "width_px": _br["width_px"],
                "height_px": _br["height_px"],
                "repack_status": _br["repack_status"],
            }
            for _mspec in _models_to_eval:
                _mlab = _mspec["label"]
                _pr = _per_model_preds[_mlab][_sname][_idx]["pred_text"]
                _wrow[f"{_mlab}_pred"] = _pr
                if _sname == "confirmed55" and not _br["is_full_gt"]:
                    _wrow[f"{_mlab}_ok"] = int(_compat_wildcard_match(_br["text"], _pr))
                    _wrow[f"{_mlab}_edit"] = ""
                else:
                    _wrow[f"{_mlab}_ok"] = int(_br["text"] == _pr)
                    _wrow[f"{_mlab}_edit"] = rt.levenshtein_distance(_br["text"], _pr)
            _wide_rows.append(_wrow)
        with (_diag_dir / f"{_sname}_predictions.csv").open("w", encoding="utf-8-sig", newline="") as _fh:
            _w = _diag_csv.DictWriter(_fh, fieldnames=list(_wide_rows[0]))
            _w.writeheader()
            _w.writerows(_wide_rows)

    _csv_rows = []
    _structured = {
        "note": "Read-only diagnostic evaluation after best.pt gate; NEVER used to select best.pt.",
        "eval_pack_sha256": EVAL_PACK_DATA.get("archive_sha256"),
        "models": [m["label"] for m in _models_to_eval],
        "synthetic_stress_600": {},
        "confirmed55": {},
        "v3_valid_deleak": {},
    }

    def _append_diag_row(benchmark: str, subset_name: str, model_label: str, met: dict):
        _csv_rows.append({
            "benchmark": benchmark,
            "subset": subset_name,
            "model": model_label,
            "n": met["n"],
            "matches": met["exact_matches"],
            "accuracy_pct": round(met["accuracy"] * 100.0, 2),
            "total_edit_distance": "" if met["total_edit_distance"] is None else met["total_edit_distance"],
            "total_gt_chars": met["total_gt_chars"],
            "cer_pct": "" if met["cer"] is None else round(met["cer"] * 100.0, 2),
        })

    # 1. synthetic_stress_600 theo từng tier + all_600
    _tiers = sorted({r["tier"] for r in EVAL_PACK_DATA["sets"]["synthetic_stress_600"]["records"]})
    for _tier in _tiers + ["all_600"]:
        _structured["synthetic_stress_600"][_tier] = {}
        for _mspec in _models_to_eval:
            _mlab = _mspec["label"]
            _srows = _per_model_preds[_mlab]["synthetic_stress_600"]
            _sub = _srows if _tier == "all_600" else [r for r in _srows if r["tier"] == _tier]
            _met = score_diagnostic_predictions(_sub, wildcard_mode=False)
            _structured["synthetic_stress_600"][_tier][_mlab] = _met
            _append_diag_row("synthetic_stress_600", _tier, _mlab, _met)

    # 2. confirmed55: cả 55 ảnh khớp '?' và 32 ảnh đủ nhãn tính CER
    for _sub_key, _wc in (("all_55_wildcard", True), ("full_32_cer", False)):
        _structured["confirmed55"][_sub_key] = {}
        for _mspec in _models_to_eval:
            _mlab = _mspec["label"]
            _crows = _per_model_preds[_mlab]["confirmed55"]
            _sub = _crows if _wc else [r for r in _crows if r["is_full_gt"] == 1]
            _met = score_diagnostic_predictions(_sub, wildcard_mode=_wc)
            _structured["confirmed55"][_sub_key][_mlab] = _met
            _append_diag_row("confirmed55", _sub_key, _mlab, _met)

    # 3. v3_valid_deleak
    for _sub_key, _pred_filter in (
        ("all", lambda r: True),
        ("n_lines=1", lambda r: r.get("n_lines") == 1),
        ("n_lines=2", lambda r: r.get("n_lines") == 2),
        ("has_eth=1", lambda r: r.get("has_eth") == 1),
    ):
        _sample_check = [r for r in EVAL_PACK_DATA["sets"]["v3_valid_deleak"]["records"] if _pred_filter(r)]
        if not _sample_check:
            continue
        _structured["v3_valid_deleak"][_sub_key] = {}
        for _mspec in _models_to_eval:
            _mlab = _mspec["label"]
            _vrows = [r for r in _per_model_preds[_mlab]["v3_valid_deleak"] if _pred_filter(r)]
            _met = score_diagnostic_predictions(_vrows, wildcard_mode=False)
            _structured["v3_valid_deleak"][_sub_key][_mlab] = _met
            _append_diag_row("v3_valid_deleak", _sub_key, _mlab, _met)

    DIAGNOSTIC_SUMMARY = _structured
    _out_root = Path(LOCAL_ARTIFACTS_DIR)
    with (_out_root / "diagnostic_eval_metrics.csv").open("w", encoding="utf-8-sig", newline="") as _fh:
        _w = _diag_csv.DictWriter(_fh, fieldnames=list(_csv_rows[0]))
        _w.writeheader()
        _w.writerows(_csv_rows)
    (_out_root / "diagnostic_eval_summary.json").write_text(
        json.dumps(_structured, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _md = [
        f"# Báo cáo chẩn đoán mở rộng sau huấn luyện — `{RUN_ID}`",
        "",
        "> **Nguyên tắc khoa học**: Bộ `eval_pack` chỉ đọc để chẩn đoán sau huấn luyện, **tuyệt đối không dùng để chọn `best.pt`**. "
        "Các tập chưa được người kiểm tra toàn bộ giữ nguyên ghi chú *chưa kiểm thủ công*.",
        "",
        "## 1. Đường cong suy giảm trên `synthetic_stress_600` (6 tiers × 100 xe)",
        "",
        "| Tier | Mô hình | Đúng / Tổng | Accuracy (%) | Tổng Edit | CER (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _r in _csv_rows:
        if _r["benchmark"] == "synthetic_stress_600":
            _md.append(
                f"| `{_r['subset']}` | `{_r['model']}` | {_r['matches']}/{_r['n']} | {_r['accuracy_pct']:.2f}% | {_r['total_edit_distance']} | {_r['cer_pct']:.2f}% |"
            )
    _md += [
        "",
        "## 2. Tập ảnh khó thật `confirmed55` (55 ảnh khớp `?` và 32 ảnh đủ nhãn tính CER)",
        "",
        "| Tập con | Mô hình | Khớp / Tổng | Tỷ lệ (%) | Tổng Edit | CER (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _r in _csv_rows:
        if _r["benchmark"] == "confirmed55":
            _ed = "—" if _r["total_edit_distance"] == "" else str(_r["total_edit_distance"])
            _ce = "—" if _r["cer_pct"] == "" else f"{_r['cer_pct']:.2f}%"
            _md.append(
                f"| `{_r['subset']}` | `{_r['model']}` | {_r['matches']}/{_r['n']} | {_r['accuracy_pct']:.2f}% | {_ed} | {_ce} |"
            )
    _md += [
        "",
        "## 3. Tập `v3_valid_deleak` (`out_20261118_v3` valid đã khôi phục tỷ lệ & lọc trùng `archive8`)",
        "",
        "| Nhóm | Mô hình | Đúng / Tổng | Accuracy (%) | Tổng Edit | CER (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _r in _csv_rows:
        if _r["benchmark"] == "v3_valid_deleak":
            _md.append(
                f"| `{_r['subset']}` | `{_r['model']}` | {_r['matches']}/{_r['n']} | {_r['accuracy_pct']:.2f}% | {_r['total_edit_distance']} | {_r['cer_pct']:.2f}% |"
            )
    (_out_root / "diagnostic_eval_report.md").write_text("\n".join(_md) + "\n", encoding="utf-8")
    print("\n".join(_md))

    # Đảm bảo cơ học 100%: best.pt hoàn toàn không bị tạo mới hay thay đổi bởi bước chẩn đoán
    _best_pt_sha_after = _sha256_path(_best_pt_file) if _best_pt_file.is_file() else None
    assert _best_pt_sha_after == _best_pt_sha_before, "VI PHẠM: best.pt bị thay đổi trong bước chẩn đoán!"

    if RUN_EXPORT_TO_DRIVE and Path("/content/drive/MyDrive").is_dir():
        _dst_root = Path(DRIVE_EXPORT_ROOT)
        _dst_root.mkdir(parents=True, exist_ok=True)
        for _fname in ("diagnostic_eval_metrics.csv", "diagnostic_eval_summary.json", "diagnostic_eval_report.md"):
            _diag_shutil.copy2(_out_root / _fname, _dst_root / _fname)
        _dst_pred = _dst_root / "diagnostic_predictions"
        _dst_pred.mkdir(parents=True, exist_ok=True)
        for _pf in _diag_dir.glob("*.csv"):
            _diag_shutil.copy2(_pf, _dst_pred / _pf.name)
        print("[OK] Đã đồng bộ bảng CSV/JSON/Markdown chẩn đoán về:", _dst_root)
else:
    print("[Bỏ qua êm ái] Không có eval_pack hoặc RUN_DIAGNOSTIC_EVAL=False.")
"""

REPORT = r"""
import csv as _csv

def _row(model, set_name, m):
    return {
        "model": model,
        "set": set_name,
        "exact_matches": m["exact_matches"],
        "total": m["total_samples"],
        "total_edit_distance": m["total_edit_distance"],
        "total_gt_chars": m["total_gt_chars"],
        "cer": round(m["cer"], 6),
        "d_stroke_to_d_errors": m["d_stroke_to_d_errors"],
        "d_to_d_stroke_errors": m["d_to_d_stroke_errors"],
    }

metric_rows = [_row("F", "val_real", BASE_METRICS), _row("F", "val_tilt (tổng hợp)", F_TILT_METRICS)]
if F_REAL_TILT_METRICS:
    metric_rows.append(_row("F", "val_real_tilt", F_REAL_TILT_METRICS))
for item in COMPARISON[1:]:
    metric_rows.append(_row(item["model"], "val_real", item["val_real"]))
    metric_rows.append(_row(item["model"], "val_tilt (tổng hợp)", item["val_tilt"]))
    if item["val_real_tilt"]:
        metric_rows.append(_row(item["model"], "val_real_tilt", item["val_real_tilt"]))

out_dir = Path(LOCAL_ARTIFACTS_DIR)
with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = _csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
    writer.writeheader()
    writer.writerows(metric_rows)

SUMMARY = {
    "run_id": RUN_ID,
    "parent_f_sha256": F_SHA256,
    "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"],
    "extra_train_meta": EXTRA_TRAIN_META,
    "eval_pack_sha256": EVAL_PACK_DATA.get("archive_sha256") if EVAL_PACK_DATA else None,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "extra_seeds": list(EXTRA_SEEDS),
    "run_arms": list((RUN_ARMS,) if isinstance(RUN_ARMS, str) else RUN_ARMS),
    "val_tilt_seed": VAL_TILT_SEED,
    "augmentation_t1_t3": AUG_CFG.as_dict(),
    "augmentation_t2_t4": AUG_CFG_LOWRES.as_dict(),
    "decision": DECISION,
    "test_split_used": False,
    "test_locked": TEST_LOCKED,
    "val_tilt_is_synthetic": True,
    "diagnostic_eval_used_for_selection": False,
    "trained": bool(COMPARISON),
    "f_baseline": {"val_real": BASE_METRICS, "val_tilt": F_TILT_METRICS},
    "t1_preview_stats": PREVIEW_STATS,
    "t4_preview_stats": T4_PREVIEW_STATS,
    "pilot_stats": globals().get("PILOT_STATS"),
    "checkpoint_sha256": {
        str(p.relative_to(out_dir)): rt.compute_file_sha256(p) for p in sorted(out_dir.rglob("*.pt"))
    },
}
(out_dir / "summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=2), encoding="utf-8")

def _fmt(item):
    r, t = item["val_real"], item["val_tilt"]
    return (
        f"| `{item['model']}` | {r['exact_matches']}/646 | {r['total_edit_distance']} | {r['cer']:.3%} "
        f"| {t['exact_matches']}/646 | {t['total_edit_distance']} | {t['cer']:.3%} |"
    )

lines = [
    f"# Kết quả thực nghiệm `{RUN_ID}`",
    "",
    "Chỉ gồm số đo thực tế trong phiên Colab này. Tập test chính (`654` crop `archive8`) khóa cứng (`TEST_LOCKED = True`).",
    "",
    "- `val_real`: 646 ảnh validation thật của `archive8`.",
    "- `val_tilt`: **tập tổng hợp (warp 3D + blur cố định theo seed), không phải ảnh thật.**",
    "- `extra_train`: "
    + (
        f"{EXTRA_TRAIN_META['n_selected']} ảnh sạch (`subset={EXTRA_SUBSET}`, `repeat={EXTRA_REPEAT}`, giao `val_real` = `0`)."
        if EXTRA_TRAIN_META
        else "không nạp trong phiên này."
    ),
    "",
    "## Cấu hình huấn luyện",
    "",
    f"- Khởi tạo từ F (`SHA-256 = {F_SHA256}`).",
    f"- AdamW `lr={LEARNING_RATE}`, `weight_decay={WEIGHT_DECAY}`, `batch_size={BATCH_SIZE}`, `{EPOCHS}` epoch, `seed={SEED}`, `extra_seeds={list(EXTRA_SEEDS)}`.",
    f"- `AUG_CFG` (`T1`/`T3`): `{json.dumps(AUG_CFG.as_dict())}`.",
    f"- `AUG_CFG_LOWRES` (`T2`/`T4`): `{json.dumps(AUG_CFG_LOWRES.as_dict())}`.",
    "",
    "## Mốc F đo lại trong phiên",
    "",
    f"- `val_real`: {BASE_METRICS['exact_matches']}/646 đúng, edit {BASE_METRICS['total_edit_distance']}, CER {BASE_METRICS['cer']:.3%}.",
    f"- `val_tilt` (tổng hợp): {F_TILT_METRICS['exact_matches']}/646 đúng, edit {F_TILT_METRICS['total_edit_distance']}, CER {F_TILT_METRICS['cer']:.3%}.",
    "",
]
if COMPARISON:
    lines += [
        "## Bảng so sánh cổng chọn `best.pt` (`val_real` + `val_tilt`)",
        "",
        "| Mô hình | val_real đúng | val_real edit | val_real CER | val_tilt đúng | val_tilt edit | val_tilt CER |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[_fmt(i) for i in COMPARISON],
        "",
        "## Quyết định cổng `best.pt`",
        "",
        f"- `{DECISION['decision']}`" + (f" (chọn `{DECISION['selected']}`)" if DECISION["selected"] else ""),
        "- `T1` là đối chứng chuẩn cùng phiên/seed; `T4` kết hợp `extra_train` + 3D warp + `lowres_downscale` (`16–48 px`).",
        "- Nếu có chạy `eval_pack`, xem chi tiết đường cong chẩn đoán trong `diagnostic_eval_report.md` (độc lập với quyết định trên).",
        "",
    ]
else:
    lines += ["## Huấn luyện", "", "Chưa chạy train trong phiên này (`RUN_TRAIN = False`).", ""]

(out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
"""

SEEDS = r"""
# Độ ổn định đa seed: gộp mọi run OCR-HARD-FT-* và OCR-TILT3D-* trên Drive (dùng epoch cuối mỗi nhánh để tránh thiên lệch chọn theo val)
import csv as _csv2
import statistics
from pathlib import Path

_root = Path("/content/drive/MyDrive/TLCN-KLTN/artifacts")
rows = []
if _root.is_dir():
    _summary_files = sorted(list(_root.glob("OCR-HARD-FT-*/summary.json")) + list(_root.glob("OCR-TILT3D-*/summary.json")))
    for summary_path in _summary_files:
        run_dir = summary_path.parent
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        for hist_path in sorted(run_dir.glob("T[01234]*/history.json")):
            arm = hist_path.parent.name.split("_seed")[0]
            if arm not in ALL_ARMS:
                continue
            hist_data = json.loads(hist_path.read_text(encoding="utf-8"))
            if not hist_data:
                continue
            last = hist_data[-1]
            rows.append({
                "run_id": run_dir.name,
                "seed": last.get("seed", meta.get("seed")),
                "arm": arm,
                "tag": hist_path.parent.name,
                "epoch": last["epoch"],
                "val_real_exact": last["val_real_exact"],
                "val_real_edit": last["val_real_edit"],
                "val_tilt_exact": last["val_tilt_exact"],
                "val_tilt_edit": last["val_tilt_edit"],
            })

print(
    f"F: val_real {BASE_METRICS['exact_matches']}/646 edit {BASE_METRICS['total_edit_distance']} | "
    f"val_tilt {F_TILT_METRICS['exact_matches']}/646 edit {F_TILT_METRICS['total_edit_distance']}"
)
for r in rows:
    print(
        f"{r['run_id']} seed={r['seed']} {r['arm']} ({r['tag']}) ep {r['epoch']}: "
        f"real {r['val_real_exact']}/646 edit {r['val_real_edit']} | "
        f"tilt {r['val_tilt_exact']}/646 edit {r['val_tilt_edit']}"
    )
for arm in ALL_ARMS:
    sel = [r for r in rows if r["arm"] == arm]
    if not sel:
        continue
    for key in ("val_real_exact", "val_real_edit", "val_tilt_exact", "val_tilt_edit"):
        vals = [r[key] for r in sel]
        sd = f" std={statistics.stdev(vals):.2f}" if len(vals) >= 2 else ""
        print(f"{arm} {key}: n={len(vals)} mean={statistics.mean(vals):.1f}{sd} min={min(vals)} max={max(vals)}")
if rows and RUN_EXPORT_TO_DRIVE and _root.is_dir():
    out = _root / "OCR-HARD-FT-seed-stability"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "seed_stability.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _csv2.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Đã ghi", out / "seed_stability.csv")
elif not rows:
    print("Chưa có run nào lưu summary.json + history.json trên Drive.")
"""

ENSEMBLE = r"""
# Ensemble trung bình softmax các checkpoint T1..T4 có sẵn trong phiên/Drive — CHỈ SUY LUẬN, không train, không dùng test
_ens_ckpts = {}
for _c in globals().get("CANDIDATES", []):
    if _c["file"] == "best_tilt_candidate.pt" and Path(_c["path"]).is_file():
        _ens_ckpts[_c["tag"]] = _c["path"]

if len(_ens_ckpts) >= 2:
    def _val_tensors(records):
        return torch.stack([
            PARSEQ_TRANSFORM(Image.fromarray(cv2.cvtColor(cv2.imread(r["repacked_image_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)))
            for r in records
        ])

    _val_x = _val_tensors(VAL_RECORDS)
    _gt = [r["text"] for r in VAL_RECORDS]
    _widths = [cv2.imread(r["image_path"], cv2.IMREAD_COLOR).shape[1] for r in VAL_RECORDS]
    _probs = {}
    for _name, _path in _ens_ckpts.items():
        _m = load_parseq_tiny_model(_path)
        _chunks = []
        with torch.inference_mode():
            for _i in range(0, len(_val_x), 64):
                _chunks.append(_m(_val_x[_i:_i + 64].to(DEVICE)).softmax(-1).float().cpu())
        _probs[_name] = torch.cat(_chunks)
        del _m
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    _tok = baseline_model.tokenizer
    def _score_combo(names):
        _mean = torch.stack([_probs[n] for n in names]).mean(0)
        _preds = []
        for _i in range(0, len(_mean), 64):
            _preds += _tok.decode(_mean[_i:_i + 64])[0]
        _ex = sum(p == g for p, g in zip(_preds, _gt))
        _ed = sum(rt.levenshtein_distance(g, p) for p, g in zip(_preds, _gt))
        _sm = sum(rt.levenshtein_distance(g, p) for p, g, w in zip(_preds, _gt, _widths) if w < 45)
        return _ex, _ed, _sm

    _names = list(_ens_ckpts)
    _combos = [(n,) for n in _names] + ([tuple(_names)] if len(_names) > 1 else [])
    print(f"{'Tổ hợp':32} đúng/646  edit  edit(<45px)")
    for _cb in _combos:
        _e, _d, _s = _score_combo(list(_cb))
        print(f"{'+'.join(_cb):32} {_e:4d}  {_d:5d}  {_s:5d}")
else:
    print("[Thông báo] Cần ít nhất 2 checkpoint đã train trong phiên để thử ensemble softmax (bỏ qua êm ái).")
"""


def build(
    extra_train_sha256: str = EXTRA_TRAIN_SHA256_DEFAULT,
    eval_pack_sha256: str = EVAL_PACK_SHA256_DEFAULT,
    output_path: Path = OUTPUT,
) -> Path:
    src = nbformat.read(SOURCE, as_version=4)
    if len(src.cells) != 27:
        raise ValueError(f"Source notebook drift: expected 27 cells, got {len(src.cells)}")

    nb = nbformat.v4.new_notebook()
    nb.metadata = deepcopy(src.metadata)
    nb.metadata.pop("ocr_cer_improvement", None)
    nb.metadata["ocr_hard_finetune_20261118"] = {
        "created": "2026-11-18",
        "source_notebook": SOURCE.name,
        "status": "unexecuted",
        "test_split_locked": True,
        "default_arms": ["T1", "T4"],
        "extra_train_sha256": extra_train_sha256,
        "eval_pack_sha256": eval_pack_sha256,
    }
    c = [deepcopy(cell) for cell in src.cells]

    stage = sub(c[10].source, "unlock_test_split=RUN_UNLOCK_FINAL_TEST,", "unlock_test_split=False,")
    audit = c[16].source
    for old, new in [
        (
            'assert RUN_UNLOCK_FINAL_TEST is False, "TEST_SPLIT_MUST_REMAIN_LOCKED"\n',
            'assert TEST_LOCKED is True, "TEST_SPLIT_MUST_REMAIN_LOCKED"\n'
            'if not Path(F_CHECKPOINT).is_file() and Path("/content/drive/MyDrive").is_dir():\n'
            '    for _cand in sorted(Path("/content/drive/MyDrive").rglob("*.pt")):\n'
            '        if _cand.is_file() and rt.compute_file_sha256(_cand) == F_SHA256:\n'
            '            F_CHECKPOINT = str(_cand); break\n',
        ),
        ("checkpoint_path = Path(DRIVE_M2_CHECKPOINT)", "checkpoint_path = Path(F_CHECKPOINT)"),
        (
            'f"Không thấy M2: {checkpoint_path}; sửa DRIVE_M2_CHECKPOINT"',
            'f"Không thấy F: {checkpoint_path}; sửa F_CHECKPOINT"',
        ),
        (
            'assert actual_m2_sha == M2_SHA256, f"M2 SHA mismatch: {actual_m2_sha}"',
            'assert actual_f_sha == F_SHA256, f"F SHA mismatch: {actual_f_sha}"',
        ),
        ("actual_m2_sha = rt.compute_file_sha256", "actual_f_sha = rt.compute_file_sha256"),
        ('"m2_checkpoint_sha256": actual_m2_sha', '"f_checkpoint_sha256": actual_f_sha'),
        (
            'assert BASE_METRICS["exact_matches"] == 526, "M2 exact chưa tái lập"',
            'assert BASE_METRICS["exact_matches"] == 523, "F exact chưa tái lập (kỳ vọng 523)"',
        ),
        (
            'assert BASE_METRICS["total_edit_distance"] == 345, "M2 CER chưa tái lập"',
            'assert BASE_METRICS["total_edit_distance"] == 333, "F edit chưa tái lập (kỳ vọng 333)"',
        ),
        ('print("M2 BASELINE:"', 'print("F BASELINE:"'),
    ]:
        audit = sub(audit, old, new)

    f_aug = c[20].source
    marker = "preview_records = TRAIN_RECORDS[:8]"
    if f_aug.count(marker) != 1:
        raise ValueError("Source drift in F augmentation cell")
    f_aug_defs = f_aug.split(marker)[0].rstrip()

    config_code = (
        CONFIG_TEMPLATE.replace("__EXTRA_TRAIN_SHA256__", extra_train_sha256)
        .replace("__EVAL_PACK_SHA256__", eval_pack_sha256)
    )
    aug_module = AUG_SOURCE.read_text(encoding="utf-8")

    nb.cells = [
        md(TITLE),
        md("## 1. Cấu hình và cờ chạy"),
        code(config_code),
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9],
        code(stage),
        c[11],
        c[12],
        c[13],
        c[14],
        md(
            "## 8. Kiểm F gốc; dừng ngay nếu không tái lập đúng `523/646`, `333` edit, `5.254` ký tự\n\n"
            "F là mô hình khởi tạo (`best.pt` của `OCR-FOCUSED-20261103-001`). Gate này khóa môi trường trước mọi phép đo."
        ),
        code(audit),
        md(
            "## 9. Hàm warp phối cảnh 3D + `lowres_downscale` (nhúng từ `notebooks/ocr_tilt3d/augment3d.py`) và cấu hình `T1..T4`\n\n"
            "Thứ tự train `T1..T4`: crop gốc BGR → warp 3D → (`T2`/`T4`: `lowres_downscale` `16–48 px`) → photometric → repack online → JPEG q95 → `parseq_transform`."
        ),
        code(aug_module + SELFTEST),
        md("## 10. Tạo cache `val_tilt` (tổng hợp, 646 ảnh) và ảnh minh họa"),
        code(VAL_TILT),
        md(
            "## 11. Giải nén nhanh `extra_train` & `eval_pack` ra SSD local, cổng chống rò rỉ `val_real == 0` và mốc `F`\n\n"
            "- Copy tuần tự file `.zip` từ Google Drive xuống `/content/work/<RUN_ID>/` rồi giải nén trên SSD local (tránh nghẽn I/O Google Drive FUSE).\n"
            "- Kiểm cứng `SHA-256`, lọc theo `EXTRA_SUBSET`, kiểm 100% ký tự thuộc 34 class PARSeq NFC và `assert` giao tập chuỗi NFC/ASCII/SHA-256 với `val_real` (`646` ảnh `archive8`) bằng `0`.\n"
            "- Nếu `ocr_eval_pack_20261118.zip` chưa được upload lên Drive thì in thông báo bỏ qua êm ái, không báo lỗi."
        ),
        code(STAGE_PACKS_AND_BASELINE_F),
        md("## 12. Dataset `T0..T4` và preview trực quan nhánh đối chứng `T1` + nhánh đề xuất `T4`"),
        code(f_aug_defs + ARM_DATASETS_AND_PREVIEW),
        md("## 13. Smoke test: 1 batch forward/backward (không lưu checkpoint)"),
        code(SMOKE),
        md("## 14. Pilot 100 step trên GPU: giây/step, VRAM, % chờ DataLoader và ước lượng thời gian epoch"),
        code(PILOT),
        md(
            "## 15. Huấn luyện các nhánh theo `RUN_ARMS` (mặc định `('T1', 'T4')`) và `EXTRA_SEEDS`\n\n"
            "Đặt `RUN_TRAIN = True` ở Mục 1 sau khi đã xem preview, smoke và pilot. Tự động lưu `last.pt` và đồng bộ lên Drive sau mỗi epoch để hỗ trợ resume khi rớt phiên."
        ),
        code(TRAIN),
        md(
            "## 16. So sánh `F` và `T0..T4` — Cổng chọn `best.pt` (CHỈ dùng `val_real` + `val_tilt`)\n\n"
            "Điều kiện tạo `best.pt`: `val_real` đạt `exact >= 523` và `edit <= 333` ĐỒNG THỜI `val_tilt` có `edit < F`."
        ),
        code(COMPARE),
        md(
            "## 17. Đánh giá chẩn đoán sau huấn luyện trên `eval_pack` (chỉ đọc, KHÔNG dùng để chọn `best.pt`)\n\n"
            "So sánh `F` và các nhánh vừa train trên `synthetic_stress_600` (6 tiers), `confirmed55` (55 khớp `?` + 32 đủ nhãn CER) và `v3_valid_deleak`. "
            "Tự động xuất CSV/JSON/Markdown đồng bộ thẳng về `DRIVE_EXPORT_ROOT`."
        ),
        code(DIAGNOSTIC_EVAL),
        md("## 18. Xuất `metrics.csv`, `summary.json`, `results.md` và đồng bộ kiểm hash lên Drive"),
        code(REPORT),
        deepcopy(src.cells[-1]),
        md(
            "## 19. Độ ổn định đa seed (`seed_stability.csv`)\n\n"
            "Quét các lượt chạy `OCR-HARD-FT-*` và `OCR-TILT3D-*` trên Drive (bao gồm các thư mục `<arm>_seed<seed>`), lấy epoch cuối mỗi nhánh để tổng hợp trung bình / độ lệch chuẩn."
        ),
        code(SEEDS),
        md("## 20. Ensemble trung bình softmax các checkpoint trong phiên (chỉ suy luận, tùy chọn)"),
        code(ENSEMBLE),
    ]

    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    text = "\n".join(cell.source for cell in nb.cells)
    for forbidden in ("RUN_UNLOCK_FINAL_TEST", "RUN_AUDIT", "DRIVE_M2_CHECKPOINT", "D:\\", "C:\\"):
        if forbidden in text:
            raise ValueError(f"Forbidden text in notebook: {forbidden!r}")

    nbformat.validate(nb)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output_path)
    print(output_path, len(nb.cells), "cells")
    return output_path


if __name__ == "__main__":
    build()
