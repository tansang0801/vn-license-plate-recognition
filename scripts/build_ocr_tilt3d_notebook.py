"""Build the Colab notebook for the OCR tilt3d fine-tune from the focused (F) notebook.

Copies sections 1-8 and 13 of colab_ocr_m2_focused_improvement.ipynb, adds the 3D
perspective augmentation (embedded from notebooks/ocr_tilt3d/augment3d.py as source text)
and the T0/T1 comparison. Does not execute Colab, train, or change any existing file.
Requires nbformat (run with a Python that has it; the OCR venv does not).
"""
from copy import deepcopy
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/colab_ocr_m2_focused_improvement.ipynb"
AUG_SOURCE = ROOT / "notebooks/ocr_tilt3d/augment3d.py"
OUTPUT = ROOT / "notebooks/colab_ocr_tilt3d_finetune.ipynb"
ENSEMBLE_SOURCE = ROOT / "notebooks/ocr_tilt3d/colab_cell_ensemble.py"


def sub(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Source drift: expected {count} x {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    return nbformat.v4.new_code_cell(text.strip("\n"))


TITLE = """
# Fine-tune OCR cho biển chụp chéo 3D và mờ (T0 / T1)

Câu hỏi: fine-tune tiếp từ F với augmentation phối cảnh 3D (T1) có tốt hơn fine-tune
cùng số bước với augmentation cũ (T0) không? T0 tách hiệu ứng "train thêm" khỏi
hiệu ứng "augmentation 3D"; không so T1 với F rồi quy hết chênh lệch cho augmentation 3D.

Chạy theo thứ tự mục 1–17 (mục 18 gộp kết quả nhiều seed). Mặc định `RUN_SETUP=False`, `RUN_TRAIN=False`.
Tập test luôn khóa (`unlock_test_split=False`), notebook này không đọc test.

- `val_real`: 646 ảnh validation thật (đã repack cache như F, không augmentation).
- `val_tilt`: cùng 646 ảnh sau warp 3D + blur cố định theo seed. **Bộ tổng hợp, không phải ảnh thật.**
- `val_real_tilt` (tùy chọn): ảnh thật nghiêng/mờ do bạn cung cấp qua `REAL_TILT_DIR`, chỉ đánh giá.

`best.pt` của cả lượt chỉ tạo khi có checkpoint thỏa đồng thời: `val_real` không kém F
(exact ≥ 523 và edit ≤ 333) và `val_tilt` có edit thấp hơn F. Nếu không có, quyết định là
`no_eligible_candidate_keep_F` và không tạo `best.pt`. Mọi số chỉ có sau khi bạn chạy notebook.
"""

CONFIG = r"""
from pathlib import Path
import json

RUN_ID = "OCR-TILT3D-20261110-001"
DRIVE_DATASET_SOURCE = "/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip"
ARCHIVE_SHA256 = "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"
F_CHECKPOINT = "/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/best.pt"
F_SHA256 = "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea"
DRIVE_EXPORT_ROOT = f"/content/drive/MyDrive/TLCN-KLTN/artifacts/{RUN_ID}"
LOCAL_WORK_ROOT = f"/content/work/{RUN_ID}"
LOCAL_DATASET_DIR = f"{LOCAL_WORK_ROOT}/dataset_20261005_v001_rd"
LOCAL_CACHE_DIR = f"{LOCAL_WORK_ROOT}/repack_cache"
LOCAL_ARTIFACTS_DIR = f"{LOCAL_WORK_ROOT}/artifacts"

# RepackConfig phải bằng đúng RepackConfig() mặc định (app từ chối nếu khác)
DBSCAN_EPS = 0.105
DBSCAN_MIN_SAMPLES = 2
MIN_ROW_SEPARATION = 0.20
TARGET_STRIP_HEIGHT = 48
IMG_HEIGHT, IMG_WIDTH, MAX_LABEL_LEN = 64, 192, 25
BATCH_SIZE = 32
NUM_WORKERS = 0                # worker fork bi treo tren Colab (da thu: timeout 60s); 0 = ~0.13 s/batch 32 do duoc
EPOCHS = 8                    # T0 và T1 phải dùng cùng giá trị
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 20261006               # chay lai seed khac: doi SEED va RUN_ID (vd -002), val_tilt giu nguyen (VAL_TILT_SEED)
VAL_TILT_SEED = 20261110
REAL_TILT_DIR = None          # tùy chọn: thư mục gồm images/ + labels.tsv (path<TAB>text), chỉ đánh giá
EXTRA_REPEAT = 1              # T3: so lan lap anh bo sung moi epoch (1 = khong lap; moi lan co augmentation ngau nhien khac nhau)
EXTRA_TRAIN_DIR = None        # nhánh T3: thư mục images/ + labels.tsv (path<TAB>text<TAB>label_status), CHỈ để train; xem artifacts/extra-train-20261115

# Augmentation phối cảnh 3D (đề xuất, chỉnh ở đây)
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

RUN_SETUP = False              # Lần đầu: True, chạy setup, restart, rồi False
RUN_MOUNT_AND_ENV = True
RUN_STAGE_AND_VALIDATE = True
RUN_BUILD_REPACK_CACHE = True
RUN_TRAIN = False              # Bật sau khi xem preview, smoke và pilot
RUN_ARMS = ("T0", "T1")        # chay mot nhanh: RUN_ARMS = ("T1",) hoac ("T2",) hoac ("T3",)  (luu y dau phay); T3 can EXTRA_TRAIN_DIR
EXTRA_SEEDS = ()              # seed phu chay CUNG PHIEN, vd (20261007, 20261008); luu vao T2_seed20261007/...
LOWRES_P = 0.35                # T2 = T1 + thu nho crop; chi dung cho nhanh T2
LOWRES_WIDTH = (16, 48)        # chieu rong dich (px) khi thu nho, chi thu nho khong phong lai
RUN_EXPORT_TO_DRIVE = True

Path(LOCAL_WORK_ROOT).mkdir(parents=True, exist_ok=True)
Path(LOCAL_ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
print("RUN_ID", RUN_ID, "TRAIN", RUN_TRAIN, "TEST_LOCKED", True)
"""

SELFTEST = r"""

# ---- Tự kiểm nhanh ----
assert rt.asdict(cfg) == rt.asdict(rt.RepackConfig()), "RepackConfig phải là mặc định"
AUG_CFG = Aug3DConfig(
    geo_p=GEO_P, yaw_deg=YAW_DEG, pitch_deg=PITCH_DEG, roll_deg=ROLL_DEG,
    focal_scale=tuple(FOCAL_SCALE), margin=tuple(MARGIN),
    min_projected_width_ratio=MIN_PROJECTED_WIDTH_RATIO,
    min_projected_height_px=MIN_PROJECTED_HEIGHT_PX, max_resample=MAX_RESAMPLE,
    border_mode=BORDER_MODE, motion_blur_p=MOTION_BLUR_P, motion_kernel=tuple(MOTION_KERNEL))
print("AUG_CFG", json.dumps(AUG_CFG.as_dict()))
from dataclasses import replace as _dc_replace
AUG_CFG_T2 = _dc_replace(AUG_CFG, lowres_p=LOWRES_P, lowres_width=tuple(LOWRES_WIDTH))
print("AUG_CFG_T2", json.dumps(AUG_CFG_T2.as_dict()))
def aug_cfg_for(arm):
    return AUG_CFG_T2 if arm == "T2" else AUG_CFG

_probe = cv2.imread(TRAIN_RECORDS[0]["image_path"], cv2.IMREAD_COLOR)
_h, _w = _probe.shape[:2]
_H0, _size0, _ = perspective_homography(_w, _h, 0.0, 0.0, 0.0, 2.0, 0.0)
assert np.abs(_H0 - np.eye(3)).max() < 1e-6 and _size0 == (_w, _h), "góc 0 phải cho homography đơn vị"
_same = cv2.warpPerspective(_probe, _H0, _size0, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
assert float(np.abs(_same.astype(np.int16) - _probe.astype(np.int16)).mean()) < 0.5, "góc 0 phải gần ảnh gốc"
_a1, _i1 = warp_plate_3d(_probe, np.random.default_rng(123), AUG_CFG, force=True)
_a2, _i2 = warp_plate_3d(_probe, np.random.default_rng(123), AUG_CFG, force=True)
assert _a1.tobytes() == _a2.tobytes() and _i1 == _i2, "cùng seed phải cho kết quả giống hệt"
print("[OK] tự kiểm warp 3D:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in _i1.items()})

def REPACK_FN(bgr):
    return rt.repack_plate_cc_dbscan(bgr, cfg=cfg)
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
        row.update(repacked_image_path=str(out_path), repack_status=res.status, repack_reason=res.reason,
                   yaw=info["yaw"], pitch=info["pitch"], roll=info["roll"], f=info["f"],
                   blur=info["blur"], geo_fallback=int(info["geo_fallback"]))
        out_records.append(row)
        manifest.append({"image_id": rec["image_id"], "yaw": round(info["yaw"], 4),
                         "pitch": round(info["pitch"], 4), "roll": round(info["roll"], 4),
                         "f": round(info["f"], 4), "blur": info["blur"],
                         "geo_fallback": int(info["geo_fallback"])})
    return out_records, manifest

VAL_TILT_RECORDS, _val_tilt_manifest = build_val_tilt(VAL_RECORDS)
assert len(VAL_TILT_RECORDS) == len(VAL_RECORDS) == 646
with (VAL_TILT_DIR / "val_tilt_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(_val_tilt_manifest[0]))
    writer.writeheader(); writer.writerows(_val_tilt_manifest)
(Path(LOCAL_ARTIFACTS_DIR) / "val_tilt_manifest.csv").write_bytes((VAL_TILT_DIR / "val_tilt_manifest.csv").read_bytes())
print("val_tilt (TỔNG HỢP, không phải ảnh thật):", len(VAL_TILT_RECORDS), "ảnh;",
      "geo_fallback =", sum(r["geo_fallback"] for r in VAL_TILT_RECORDS))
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
    titles = ["Gốc | " + rec["text"], f"Warp+blur | yaw {rec['yaw']:.0f} pitch {rec['pitch']:.0f} roll {rec['roll']:.0f}",
              f"Sau repack | {rec['repack_status']}", "Đầu vào mạng 64x192"]
    images = [cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), cv2.cvtColor(warped, cv2.COLOR_BGR2RGB),
              cv2.cvtColor(final, cv2.COLOR_BGR2RGB), net_in]
    for ax, img, title in zip(row_axes, images, titles):
        ax.imshow(img); ax.set_title(title, fontsize=8); ax.axis("off")
fig.suptitle("val_tilt: tổng hợp, không phải ảnh thật")
fig.tight_layout()
fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "val_tilt_preview.png", dpi=160)
plt.show()
"""

BASELINE_F = r"""
PRED_FIELDS = ["image_id", "set", "gt_text", "pred_text", "exact_match", "edit_distance",
               "confidence", "repack_status", "repack_reason"]

def save_set_predictions(rows, set_name, path, with_pose=False):
    fields = PRED_FIELDS + (["yaw", "pitch", "roll"] if with_pose else [])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for r in rows:
            row = {"image_id": r["image_id"], "set": set_name, "gt_text": r["text"],
                   "pred_text": r["pred_text"], "exact_match": int(r["text"] == r["pred_text"]),
                   "edit_distance": rt.levenshtein_distance(r["text"], r["pred_text"]),
                   "confidence": r["confidence"], "repack_status": r["repack_status"],
                   "repack_reason": r["repack_reason"]}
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
    return {k: {"count": v["count"], "exact_accuracy": v["exact"] / v["count"], "exact": v["exact"],
                "edits": v["edits"], "cer": v["edits"] / v["gt_chars"]} for k, v in sorted(groups.items())}

def summarize(rows, with_yaw=False):
    out = {"metrics": rt.compute_ocr_metrics(rows),
           "by_repack_reason": _group_stats(rows, lambda r: r["repack_reason"])}
    if with_yaw:
        out["by_abs_yaw_bin"] = _group_stats(rows, lambda r: yaw_bin(r["yaw"]))
    return out

def load_real_tilt_records(root):
    root = Path(root)
    out_dir = Path(LOCAL_CACHE_DIR) / "val_real_tilt" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, line in enumerate((root / "labels.tsv").read_text(encoding="utf-8").splitlines()):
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
        records.append({"image_id": f"real_{len(records):04d}_{path.stem}", "text": text.strip(),
                        "image_path": str(path), "repacked_image_path": str(out_path),
                        "repack_status": res.status, "repack_reason": res.reason})
    return records

F_MODEL = baseline_model
F_TILT_PREDS = evaluate_validation_records(F_MODEL, VAL_TILT_RECORDS, use_repacked_path=True)
F_TILT_METRICS = rt.compute_ocr_metrics(F_TILT_PREDS)
def load_extra_train_records(root):
    # Ảnh train bổ sung cho T3 (nhãn do công cụ gán, chỉ một phần được người xác nhận). Chỉ train, không đánh giá.
    root = Path(root)
    records, seen = [], set()
    for i, line in enumerate((root / "labels.tsv").read_text(encoding="utf-8").splitlines()):
        if not line.strip() or (i == 0 and line.lower().startswith("path\t")):
            continue
        parts = line.split("\t")
        rel, text = parts[0], parts[1].strip()
        status = parts[2].strip() if len(parts) > 2 else "unknown"
        assert text and text.isascii() and text.isalnum() and text == text.upper(), f"Nhãn không hợp lệ cho train: {rel!r} {text!r}"
        path = root / rel if (root / rel).is_file() else root / "images" / rel
        assert cv2.imread(str(path), cv2.IMREAD_COLOR) is not None, f"Không đọc được ảnh train bổ sung: {path}"
        assert str(path) not in seen, f"Trùng ảnh: {path}"
        seen.add(str(path))
        records.append({"image_id": f"extra_{len(records):04d}_{path.stem}", "text": text,
                        "image_path": str(path), "label_status": status})
    return records

EXTRA_TRAIN_RECORDS = load_extra_train_records(EXTRA_TRAIN_DIR) if EXTRA_TRAIN_DIR else []
if EXTRA_TRAIN_RECORDS:
    # không được trùng ảnh hay văn bản-và-ảnh với val/test: kiểm đường dẫn; trùng nội dung đã kiểm riêng bằng dHash ở bước đóng gói
    _val_paths = {r["image_path"] for r in list(VAL_RECORDS)}
    assert not (_val_paths & {r["image_path"] for r in EXTRA_TRAIN_RECORDS}), "Ảnh bổ sung trùng đường dẫn với val"
    from collections import Counter as _C
    print("EXTRA_TRAIN:", len(EXTRA_TRAIN_RECORDS), dict(_C(r["label_status"] for r in EXTRA_TRAIN_RECORDS)))
REAL_TILT_RECORDS = load_real_tilt_records(REAL_TILT_DIR) if REAL_TILT_DIR else []
F_REAL_TILT_PREDS = evaluate_validation_records(F_MODEL, REAL_TILT_RECORDS, use_repacked_path=True) if REAL_TILT_RECORDS else []
F_REAL_TILT_METRICS = rt.compute_ocr_metrics(F_REAL_TILT_PREDS) if F_REAL_TILT_PREDS else None

F_SUMMARY = {"val_real": summarize(BASE_PREDS),
             "val_tilt (tổng hợp, không phải ảnh thật)": summarize(F_TILT_PREDS, with_yaw=True)}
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
print(json.dumps(F_SUMMARY["val_tilt (tổng hợp, không phải ảnh thật)"]["by_abs_yaw_bin"], ensure_ascii=False, indent=2))
"""

T1_DATASET = r"""

def _worker_init(_worker_id):
    # tranh deadlock/oversubscribe: OpenCV/torch da luong trong worker fork
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


class Tilt3DPlateDataset(Dataset):
    # T1: crop gốc -> warp 3D -> photometric -> repack online -> JPEG q95 -> transform
    def __init__(self, records, transform, seed, aug_cfg, repack_fn):
        self.records, self.transform, self.seed = records, transform, seed
        self.aug_cfg, self.repack_fn = aug_cfg, repack_fn
        self._rng = None
    def __len__(self): return len(self.records)
    def __getitem__(self, idx):
        rec = self.records[idx]
        bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError(f"Cannot read train image: {rec['image_id']}")
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed ^ torch.initial_seed())
        final, info = augment_then_repack(bgr, self._rng, self.aug_cfg, self.repack_fn)
        rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
        flags = torch.tensor([int(info["attempted"]), int(info["geo_fallback"])], dtype=torch.long)
        return self.transform(Image.fromarray(rgb)), rec["text"], flags

import time as _time
_stats = Counter()
_t0 = _time.perf_counter()
for i in range(500):
    _bgr = cv2.imread(TRAIN_RECORDS[i % len(TRAIN_RECORDS)]["image_path"], cv2.IMREAD_COLOR)
    _, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 1000 + i), AUG_CFG, REPACK_FN)
    _stats["attempted"] += int(_info["attempted"]); _stats["applied"] += int(_info["applied"])
    _stats["geo_fallback"] += int(_info["geo_fallback"]); _stats["status_" + _info["repack_status"]] += 1
PREVIEW_STATS = {"samples": 500, **dict(_stats),
                 "geo_fallback_rate_of_attempted": _stats["geo_fallback"] / max(_stats["attempted"], 1),
                 "seconds_per_sample": (_time.perf_counter() - _t0) / 500}
print("T1 trên 500 mẫu:", json.dumps(PREVIEW_STATS, ensure_ascii=False))
(Path(LOCAL_ARTIFACTS_DIR) / "t1_preview_stats.json").write_text(json.dumps(PREVIEW_STATS, indent=2), encoding="utf-8")

fig, axes = plt.subplots(6, 4, figsize=(16, 14))
for i, ax in enumerate(axes.flat):
    rec = TRAIN_RECORDS[i]
    _bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
    img, info = augment_then_repack(_bgr, np.random.default_rng(SEED + i), AUG_CFG, REPACK_FN)
    pose = (f"yaw {info['yaw']:.0f} pitch {info['pitch']:.0f} roll {info['roll']:.0f}" if info["applied"]
            else "geo fallback" if info["geo_fallback"] else "không warp")
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{rec['text']} | {info['repack_status']}\n{pose}", fontsize=8); ax.axis("off")
fig.tight_layout()
fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "t1_train_preview.png", dpi=160)
plt.show()
"""

SMOKE = r"""
smoke_ds = Tilt3DPlateDataset(TRAIN_RECORDS, PARSEQ_TRANSFORM, SEED, AUG_CFG, REPACK_FN)
smoke_loader = DataLoader(smoke_ds, batch_size=8, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED), num_workers=0)
smoke_images, smoke_labels, smoke_flags = next(iter(smoke_loader))
assert tuple(smoke_images.shape) == (8, 3, IMG_HEIGHT, IMG_WIDTH)
assert torch.isfinite(smoke_images).all() and smoke_images.min() >= -1 and smoke_images.max() <= 1
smoke_model = load_parseq_tiny_model(F_CHECKPOINT)
smoke_model.rng = np.random.default_rng(SEED)
smoke_model.train()
smoke_loss = parseq_training_loss(smoke_model, smoke_images.to(DEVICE), list(smoke_labels))
smoke_loss.backward()
grad_sq = [p.grad.float().pow(2).sum() for p in smoke_model.parameters() if p.grad is not None]
grad_norm = float(torch.stack(grad_sq).sum().sqrt())
assert torch.isfinite(smoke_loss) and np.isfinite(grad_norm) and grad_norm > 0
print(f"[OK] smoke T1: loss={float(smoke_loss):.4f}, grad_norm={grad_norm:.4f} (không lưu checkpoint)")
del smoke_model, smoke_loss
if DEVICE.type == "cuda": torch.cuda.empty_cache()
"""

LOWRES_PREVIEW = r"""
# Xem trước nhánh T2: thu nhỏ crop (chỉ thu nhỏ). Thống kê + 12 ảnh sau toàn bộ chuỗi augmentation T2.
_stats = {"samples": 0, "lowres": 0, "widths": []}
for _i in range(500):
    _bgr = cv2.imread(TRAIN_RECORDS[_i % len(TRAIN_RECORDS)]["image_path"], cv2.IMREAD_COLOR)
    _, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 5000 + _i), AUG_CFG_T2, REPACK_FN)
    _stats["samples"] += 1; _stats["lowres"] += int(_info["lowres"])
    if _info["lowres"]: _stats["widths"].append(_info["lowres_w"])
print("T2 lowres_p =", AUG_CFG_T2.lowres_p, "| áp dụng:", _stats["lowres"], "/", _stats["samples"],
      "| rộng đích (px) min/median/max:", (min(_stats["widths"]), int(np.median(_stats["widths"])), max(_stats["widths"])) if _stats["widths"] else None)
fig, axes = plt.subplots(3, 4, figsize=(14, 7))
for _ax, _i in zip(axes.flat, range(12)):
    _rec = TRAIN_RECORDS[_i]
    _bgr = cv2.imread(_rec["image_path"], cv2.IMREAD_COLOR)
    _cfg_force = _dc_replace(AUG_CFG_T2, lowres_p=1.0)
    _img, _info = augment_then_repack(_bgr, np.random.default_rng(SEED + 7000 + _i), _cfg_force, REPACK_FN)
    _ax.imshow(cv2.cvtColor(_img, cv2.COLOR_BGR2RGB)); _ax.axis("off")
    _ax.set_title(f"{_rec['text']} | gốc {_bgr.shape[1]}px -> {_info['lowres_w'] or 'không thu nhỏ'}", fontsize=8)
fig.suptitle("T2: ép lowres_p = 1 để xem (khi train dùng LOWRES_P)")
fig.tight_layout(); plt.show()
"""

PILOT = r"""
import math

if DEVICE.type == "cuda":
    pilot_loader = DataLoader(Tilt3DPlateDataset(TRAIN_RECORDS, PARSEQ_TRANSFORM, SEED, AUG_CFG, REPACK_FN),
                              batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED),
                              num_workers=NUM_WORKERS, pin_memory=True)
    pilot_model = load_parseq_tiny_model(F_CHECKPOINT)
    pilot_model.rng = np.random.default_rng(SEED)
    pilot_model.train()
    pilot_opt = torch.optim.AdamW(pilot_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pilot_scaler = torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    data_wait = compute = 0.0
    it = iter(pilot_loader)
    for step in range(100):
        t0 = time.perf_counter()
        images, labels, _flags = next(it)
        data_wait += time.perf_counter() - t0
        t1 = time.perf_counter()
        images = images.to(DEVICE, non_blocking=True)
        pilot_opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            loss = parseq_training_loss(pilot_model, images, list(labels))
        pilot_scaler.scale(loss).backward(); pilot_scaler.step(pilot_opt); pilot_scaler.update()
        torch.cuda.synchronize()
        compute += time.perf_counter() - t1
    sec_per_step = (data_wait + compute) / 100
    steps_per_epoch = math.ceil(len(TRAIN_RECORDS) / BATCH_SIZE)   # T1/T2; T3 them ceil(extra/BATCH_SIZE)
    steps_per_epoch_t3 = math.ceil((len(TRAIN_RECORDS) + len(EXTRA_TRAIN_RECORDS) * int(EXTRA_REPEAT)) / BATCH_SIZE) if EXTRA_TRAIN_RECORDS else None
    PILOT_STATS = {"steps": 100, "sec_per_step": sec_per_step,
                   "data_wait_percent": 100 * data_wait / (data_wait + compute),
                   "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "steps_per_epoch": steps_per_epoch, "steps_per_epoch_t3": steps_per_epoch_t3,
                   "est_train_seconds_per_epoch_excluding_eval": steps_per_epoch * sec_per_step,
                   "note": "100 step đầu gồm khởi động worker; pilot dùng model bỏ đi, không lưu"}
    (Path(LOCAL_ARTIFACTS_DIR) / "pilot_stats.json").write_text(json.dumps(PILOT_STATS, indent=2), encoding="utf-8")
    print(json.dumps(PILOT_STATS, indent=2))
    del pilot_model, pilot_opt, pilot_loader
    torch.cuda.empty_cache()
else:
    print("SKIP pilot: cần GPU (Runtime > Change runtime type > GPU)")
"""

TRAIN = r"""
import random
import shutil

def make_export_state(model, epoch, met_real, met_tilt, arm):
    augmentation = ({"type": "warp3d_photometric_online_repack" + ("_lowres" if arm == "T2" else ""),
                     **aug_cfg_for(arm).as_dict()} if arm in ("T1", "T2", "T3")
                    else {"type": "legacy_photometric_on_cached_repack"})
    if arm == "T3":
        augmentation["extra_train"] = {"n": len(EXTRA_TRAIN_RECORDS),
                                       "label_status": dict(Counter(r["label_status"] for r in EXTRA_TRAIN_RECORDS)),
                                       "repeat": int(EXTRA_REPEAT), "dir": str(EXTRA_TRAIN_DIR)}
    return {"schema": "parseq-repack-checkpoint/1",
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "epoch": int(epoch),
            "repack_config": rt.asdict(cfg),
            "inference_config": {"decode_ar": True, "refine_iters": 1,
                                 "jpeg_cache_quality": 95, "img_size": [64, 192]},
            "val_metrics": met_real, "val_tilt_metrics": met_tilt,
            "parent_sha256": F_SHA256, "run_id": RUN_ID, "arm": arm,
            "augmentation": augmentation,
            "selection_rule": "val_real_not_worse_than_F_and_val_tilt_better"}

def meets_gate(met_real, met_tilt):
    return (met_real["exact_matches"] >= BASE_METRICS["exact_matches"]
            and met_real["total_edit_distance"] <= BASE_METRICS["total_edit_distance"]
            and met_tilt["total_edit_distance"] < F_TILT_METRICS["total_edit_distance"])

def capture_rng(generator, model):
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate(),
            "loader_generator": generator.get_state(), "model_rng": model.rng.bit_generator.state}

def restore_rng(state, generator, model):
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None: torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"]); random.setstate(state["python"])
    generator.set_state(state["loader_generator"]); model.rng.bit_generator.state = state["model_rng"]

def sync_to_drive(arm_dir, names):
    drive_arm = Path(DRIVE_EXPORT_ROOT) / arm_dir.name
    if not (RUN_EXPORT_TO_DRIVE and Path("/content/drive/MyDrive").is_dir()):
        return
    try:
        drive_arm.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (arm_dir / name).is_file(): shutil.copy2(arm_dir / name, drive_arm / name)
    except Exception as exc:
        print("[Lưu ý] chưa đồng bộ được lên Drive:", exc)

def train_arm(arm_name, seed=None):
    seed = SEED if seed is None else int(seed)
    tag = arm_name if seed == SEED else f"{arm_name}_seed{seed}"   # seed chinh giu ten thu muc cu
    arm_dir = Path(LOCAL_ARTIFACTS_DIR) / tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    drive_arm = Path(DRIVE_EXPORT_ROOT) / tag
    if not (arm_dir / "last.pt").is_file() and (drive_arm / "last.pt").is_file():
        for item in drive_arm.glob("*"):
            if item.is_file(): shutil.copy2(item, arm_dir / item.name)
        print(tag, "khôi phục từ Drive để resume")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if arm_name == "T3":
        assert EXTRA_TRAIN_RECORDS, "T3 can EXTRA_TRAIN_DIR (thu muc images/ + labels.tsv) o muc 1"
    train_records = TRAIN_RECORDS + EXTRA_TRAIN_RECORDS * int(EXTRA_REPEAT) if arm_name == "T3" else TRAIN_RECORDS
    ds = (AugmentedPlateDataset(TRAIN_RECORDS, PARSEQ_TRANSFORM, seed) if arm_name == "T0"
          else Tilt3DPlateDataset(train_records, PARSEQ_TRANSFORM, seed, aug_cfg_for(arm_name), REPACK_FN))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
                        num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
    model = load_parseq_tiny_model(F_CHECKPOINT)
    model.rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    history, best_tilt_key, best_elig_key, start_epoch = [], None, None, 1
    last_path = arm_dir / "last.pt"
    if last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"]); restore_rng(ck["rng"], generator, model)
        history, best_tilt_key, best_elig_key = ck["history"], ck["best_tilt_key"], ck["best_elig_key"]
        start_epoch = ck["epoch"] + 1
        print(tag, "resume từ epoch", ck["epoch"])
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        start = time.perf_counter()
        total_loss, steps, attempted, fallback = 0.0, 0, 0, 0
        for batch in loader:
            images, labels = batch[0].to(DEVICE, non_blocking=True), list(batch[1])
            if len(batch) > 2:
                attempted += int(batch[2][:, 0].sum()); fallback += int(batch[2][:, 1].sum())
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
                loss = parseq_training_loss(model, images, labels, label_smoothing=0.0)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            total_loss += float(loss.item()); steps += 1
        scheduler.step()
        preds_real = evaluate_validation_records(model, VAL_RECORDS, use_repacked_path=True)
        met_real = rt.compute_ocr_metrics(preds_real)
        preds_tilt = evaluate_validation_records(model, VAL_TILT_RECORDS, use_repacked_path=True)
        met_tilt = rt.compute_ocr_metrics(preds_tilt)
        eligible = meets_gate(met_real, met_tilt)
        record = {"arm": arm_name, "seed": seed, "epoch": epoch, "train_loss": total_loss / max(steps, 1), "steps": steps,
                  "val_real_exact": met_real["exact_matches"], "val_real_edit": met_real["total_edit_distance"],
                  "val_real_cer": met_real["cer"], "val_tilt_exact": met_tilt["exact_matches"],
                  "val_tilt_edit": met_tilt["total_edit_distance"], "val_tilt_cer": met_tilt["cer"],
                  "geo_attempted": attempted, "geo_fallback": fallback,
                  "geo_fallback_rate": (fallback / attempted) if attempted else None,
                  "eligible": eligible, "epoch_seconds": time.perf_counter() - start}
        history.append(record)
        (arm_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{tag} epoch {epoch}: loss={record['train_loss']:.4f} "
              f"real {met_real['exact_matches']}/646 edit {met_real['total_edit_distance']} | "
              f"tilt {met_tilt['exact_matches']}/646 edit {met_tilt['total_edit_distance']} "
              f"eligible={eligible} geo_fb={record['geo_fallback_rate']} time={record['epoch_seconds']:.0f}s", flush=True)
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
        torch.save({**state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "rng": capture_rng(generator, model), "history": history,
                    "best_tilt_key": best_tilt_key, "best_elig_key": best_elig_key}, last_path)
        sync_to_drive(arm_dir, ["last.pt", "history.json", "best_tilt_candidate.pt", "best_eligible.pt"])
    del model
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return {"arm": arm_name, "seed": seed, "dir": str(arm_dir), "history_path": str(arm_dir / "history.json"),
            "best_tilt_key": best_tilt_key, "best_eligible_key": best_elig_key}

if RUN_TRAIN:
    assert DEVICE.type == "cuda", "Chọn GPU trong Runtime trước khi train"
    assert rt.asdict(cfg) == rt.asdict(rt.RepackConfig())
    _arms = (RUN_ARMS,) if isinstance(RUN_ARMS, str) else tuple(RUN_ARMS)   # ("T1") la chuoi, khong phai tuple
    assert _arms and set(_arms) <= {"T0", "T1", "T2", "T3"}, f"RUN_ARMS phai la tuple con cua (T0, T1, T2, T3), dang la {RUN_ARMS!r}"
    assert "T3" not in _arms or EXTRA_TRAIN_RECORDS, "T3 can EXTRA_TRAIN_DIR khac None o muc 1 (roi chay lai cell nap du lieu)"
    ARM_RESULTS = [train_arm(arm) for arm in _arms]
    for _extra in EXTRA_SEEDS:
        if int(_extra) != SEED:
            ARM_RESULTS += [train_arm(arm, _extra) for arm in _arms]
    (Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json").write_text(
        json.dumps(ARM_RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    print("Xem preview, smoke, pilot rồi bật RUN_TRAIN ở mục 1 và chạy lại cell cấu hình")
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

DECISION = {"decision": "not_trained", "selected": None}
COMPARISON = []
if "ARM_RESULTS" in globals():
    candidates = []
    for arm in ("T0", "T1", "T2", "T3"):
        for fname in ("best_tilt_candidate.pt", "best_eligible.pt"):
            path = Path(LOCAL_ARTIFACTS_DIR) / arm / fname
            if not path.is_file(): continue
            ck, p_real, p_tilt, p_rt = eval_checkpoint_file(path)
            m_real, m_tilt = rt.compute_ocr_metrics(p_real), rt.compute_ocr_metrics(p_tilt)
            assert m_real["exact_matches"] == ck["val_metrics"]["exact_matches"]
            assert m_real["total_edit_distance"] == ck["val_metrics"]["total_edit_distance"]
            assert m_tilt["total_edit_distance"] == ck["val_tilt_metrics"]["total_edit_distance"]
            entry = {"arm": arm, "file": fname, "epoch": ck["epoch"], "path": str(path),
                     "eligible": meets_gate(m_real, m_tilt), "val_real": m_real, "val_tilt": m_tilt,
                     "val_real_tilt": rt.compute_ocr_metrics(p_rt) if p_rt else None,
                     "preds_tilt": p_tilt, "preds_real": p_real}
            candidates.append(entry)
            save_set_predictions(p_real, "val_real", Path(LOCAL_ARTIFACTS_DIR) / f"{arm}_{fname[:-3]}_val_real_predictions.csv")
            save_set_predictions(p_tilt, "val_tilt", Path(LOCAL_ARTIFACTS_DIR) / f"{arm}_{fname[:-3]}_val_tilt_predictions.csv", with_pose=True)
    eligible_list = sorted([c for c in candidates if c["eligible"]],
                           key=lambda c: (c["val_tilt"]["total_edit_distance"], c["val_real"]["total_edit_distance"]))
    if eligible_list:
        chosen = eligible_list[0]
        state = torch.load(chosen["path"], map_location="cpu", weights_only=True)
        state["source_checkpoint"] = f"{chosen['arm']}/{chosen['file']}"
        assert state["repack_config"] == rt.asdict(rt.RepackConfig())
        torch.save(state, Path(LOCAL_ARTIFACTS_DIR) / "best.pt")
        ck, p_real, p_tilt, _ = eval_checkpoint_file(Path(LOCAL_ARTIFACTS_DIR) / "best.pt")
        assert rt.compute_ocr_metrics(p_real)["total_edit_distance"] == chosen["val_real"]["total_edit_distance"]
        assert rt.compute_ocr_metrics(p_tilt)["total_edit_distance"] == chosen["val_tilt"]["total_edit_distance"]
        DECISION = {"decision": "best_pt_created", "selected": state["source_checkpoint"], "epoch": state["epoch"]}
    else:
        DECISION = {"decision": "no_eligible_candidate_keep_F", "selected": None}
    COMPARISON = [{"model": "F", "arm": "F", "epoch": 8, "eligible": None,
                   "val_real": BASE_METRICS, "val_tilt": F_TILT_METRICS, "val_real_tilt": F_REAL_TILT_METRICS}]
    COMPARISON += [{k: c[k] for k in ("arm", "file", "epoch", "eligible", "val_real", "val_tilt", "val_real_tilt")}
                   | {"model": f"{c['arm']}/{c['file']}"} for c in candidates]
    print("Quyết định:", json.dumps(DECISION, ensure_ascii=False))
    for row in COMPARISON:
        print(f"{row['model']:<32} val_real {row['val_real']['exact_matches']}/646 edit {row['val_real']['total_edit_distance']} "
              f"| val_tilt {row['val_tilt']['exact_matches']}/646 edit {row['val_tilt']['total_edit_distance']} "
              f"| eligible={row['eligible']}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for arm, style in (("T0", "o--"), ("T1", "s-"), ("T2", "^-."), ("T3", "d-")):
        hist_path = Path(LOCAL_ARTIFACTS_DIR) / arm / "history.json"
        if not hist_path.is_file(): continue
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        axes[0].plot([h["epoch"] for h in hist], [h["val_real_edit"] for h in hist], style, label=arm)
        axes[1].plot([h["epoch"] for h in hist], [h["val_tilt_edit"] for h in hist], style, label=arm)
    axes[0].axhline(BASE_METRICS["total_edit_distance"], color="gray", linestyle=":", label="F")
    axes[1].axhline(F_TILT_METRICS["total_edit_distance"], color="gray", linestyle=":", label="F")
    axes[0].set_title("val_real: tổng edit distance"); axes[1].set_title("val_tilt (tổng hợp): tổng edit distance")
    for ax in axes: ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "history_edit_by_epoch.png", dpi=160); plt.show()

    t1 = next((c for c in candidates if c["arm"] == "T1" and c["file"] == "best_tilt_candidate.pt"), None)
    if t1:
        f_by_id = {r["image_id"]: r for r in F_TILT_PREDS}
        def gap(r): return rt.levenshtein_distance(r["text"], f_by_id[r["image_id"]]["pred_text"]) - rt.levenshtein_distance(r["text"], r["pred_text"])
        t1_good = sorted([r for r in t1["preds_tilt"] if r["text"] == r["pred_text"] != f_by_id[r["image_id"]]["pred_text"]], key=lambda r: -gap(r))[:12]
        t1_bad = sorted([r for r in t1["preds_tilt"] if r["text"] == f_by_id[r["image_id"]]["pred_text"] != r["pred_text"]], key=lambda r: gap(r))[:12]
        fig, axes = plt.subplots(6, 4, figsize=(16, 14))
        for ax in axes.flat: ax.axis("off")
        for ax, r in zip(list(axes.flat)[:12], t1_good):
            ax.imshow(cv2.cvtColor(cv2.imread(r["repacked_image_path"]), cv2.COLOR_BGR2RGB))
            ax.set_title(f"T1 đúng, F sai | GT {r['text']}\nF {f_by_id[r['image_id']]['pred_text']} | T1 {r['pred_text']}", fontsize=7)
        for ax, r in zip(list(axes.flat)[12:], t1_bad):
            ax.imshow(cv2.cvtColor(cv2.imread(r["repacked_image_path"]), cv2.COLOR_BGR2RGB))
            ax.set_title(f"F đúng, T1 sai | GT {r['text']}\nF {f_by_id[r['image_id']]['pred_text']} | T1 {r['pred_text']}", fontsize=7)
        fig.suptitle("val_tilt (tổng hợp): 12 ca T1 đúng F sai (trên) và 12 ca ngược lại (dưới)")
        fig.tight_layout(); fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "t1_vs_f_cases.png", dpi=160); plt.show()
        print("Số ca val_tilt: T1 đúng F sai =", len(t1_good), "(hiển thị tối đa 12); F đúng T1 sai =", len(t1_bad))
else:
    print("Chưa train: chạy mục 15 với RUN_TRAIN=True trước")
"""

REPORT = r"""
import csv as _csv

def _row(model, set_name, m):
    return {"model": model, "set": set_name, "exact_matches": m["exact_matches"], "total": m["total_samples"],
            "total_edit_distance": m["total_edit_distance"], "total_gt_chars": m["total_gt_chars"],
            "cer": round(m["cer"], 6), "d_stroke_to_d_errors": m["d_stroke_to_d_errors"],
            "d_to_d_stroke_errors": m["d_to_d_stroke_errors"]}

metric_rows = [_row("F", "val_real", BASE_METRICS), _row("F", "val_tilt (tổng hợp)", F_TILT_METRICS)]
if F_REAL_TILT_METRICS: metric_rows.append(_row("F", "val_real_tilt", F_REAL_TILT_METRICS))
for item in COMPARISON[1:]:
    metric_rows.append(_row(item["model"], "val_real", item["val_real"]))
    metric_rows.append(_row(item["model"], "val_tilt (tổng hợp)", item["val_tilt"]))
    if item["val_real_tilt"]: metric_rows.append(_row(item["model"], "val_real_tilt", item["val_real_tilt"]))
out_dir = Path(LOCAL_ARTIFACTS_DIR)
with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = _csv.DictWriter(handle, fieldnames=list(metric_rows[0])); writer.writeheader(); writer.writerows(metric_rows)

SUMMARY = {"run_id": RUN_ID, "parent_f_sha256": F_SHA256, "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"],
           "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED,
           "val_tilt_seed": VAL_TILT_SEED, "augmentation_3d": AUG_CFG.as_dict(), "augmentation_t2": AUG_CFG_T2.as_dict(), "decision": DECISION,
           "test_split_used": False, "val_tilt_is_synthetic": True, "trained": "ARM_RESULTS" in globals(),
           "f_baseline": {"val_real": BASE_METRICS, "val_tilt": F_TILT_METRICS},
           "t1_preview_stats": PREVIEW_STATS, "pilot_stats": globals().get("PILOT_STATS"),
           "checkpoint_sha256": {str(p.relative_to(out_dir)): rt.compute_file_sha256(p) for p in sorted(out_dir.rglob("*.pt"))}}
(out_dir / "summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=2), encoding="utf-8")

def _fmt(item):
    r, t = item["val_real"], item["val_tilt"]
    return (f"| {item['model']} | {r['exact_matches']}/646 | {r['total_edit_distance']} | {r['cer']:.3%} "
            f"| {t['exact_matches']}/646 | {t['total_edit_distance']} | {t['cer']:.3%} |")

lines = [f"# Kết quả {RUN_ID}", "",
         "Chỉ gồm số đo được trong phiên Colab này. Không dùng tập test.", "",
         "- `val_real`: 646 ảnh validation thật.",
         "- `val_tilt`: **tập tổng hợp (warp 3D + blur theo seed), không phải ảnh thật.**", "",
         "## Cấu hình", "",
         f"- Khởi tạo từ F, SHA256 `{F_SHA256}`; dữ liệu train 5.211 crop thật, không dùng ảnh generated.",
         f"- AdamW lr {LEARNING_RATE}, weight decay {WEIGHT_DECAY}, batch {BATCH_SIZE}, {EPOCHS} epoch, seed {SEED}.",
         f"- Augmentation 3D (T1): `{json.dumps(AUG_CFG.as_dict())}`.",
         f"- T2 = T1 + thu nho crop (chi thu nho, khong phong lai): `{json.dumps(AUG_CFG_T2.as_dict())}`.", "",
         "## Mốc F (đo trong phiên này)", "",
         f"- val_real: {BASE_METRICS['exact_matches']}/646 đúng, edit {BASE_METRICS['total_edit_distance']}, CER {BASE_METRICS['cer']:.3%}.",
         f"- val_tilt (tổng hợp): {F_TILT_METRICS['exact_matches']}/646 đúng, edit {F_TILT_METRICS['total_edit_distance']}, CER {F_TILT_METRICS['cer']:.3%}.", ""]
if COMPARISON:
    lines += ["## So sánh F / T0 / T1", "",
              "| Mô hình | val_real đúng | val_real edit | val_real CER | val_tilt đúng | val_tilt edit | val_tilt CER |",
              "|---|---|---|---|---|---|---|"] + [_fmt(i) for i in COMPARISON] + ["",
              "## Quyết định", "",
              f"- `{DECISION['decision']}`" + (f" (chọn `{DECISION['selected']}`)" if DECISION["selected"] else ""),
              "- T0 là đối chứng cùng số bước; chênh lệch T1 so với T0 mới là hiệu ứng của augmentation 3D, "
              "chênh lệch T0 so với F là hiệu ứng của việc train thêm.", ""]
else:
    lines += ["## Huấn luyện", "", "Chưa train trong phiên này (`RUN_TRAIN=False`).", ""]
(out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
"""

SEEDS = r"""
# Độ ổn định theo seed: gộp mọi run OCR-TILT3D-* trên Drive. Chỉ đọc history.json/summary.json đã lưu,
# dùng epoch CUỐI của mỗi nhánh (không chọn checkpoint tốt nhất, tránh thiên lệch chọn theo val).
import csv as _csv2, glob, statistics
from pathlib import Path

_root = Path("/content/drive/MyDrive/TLCN-KLTN/artifacts")
rows = []
for summary_path in sorted(_root.glob("OCR-TILT3D-*/summary.json")):
    run_dir = summary_path.parent
    meta = json.loads(summary_path.read_text(encoding="utf-8"))
    for hist_path in sorted(run_dir.glob("T[0123]*/history.json")):
        arm = hist_path.parent.name.split("_seed")[0]
        if arm not in ("T0", "T1", "T2", "T3"): continue
        last = json.loads(hist_path.read_text(encoding="utf-8"))[-1]
        rows.append({"run_id": run_dir.name, "seed": last.get("seed", meta.get("seed")), "arm": arm, "epoch": last["epoch"],
                     "val_real_exact": last["val_real_exact"], "val_real_edit": last["val_real_edit"],
                     "val_tilt_exact": last["val_tilt_exact"], "val_tilt_edit": last["val_tilt_edit"]})
print(f"F: val_real {BASE_METRICS['exact_matches']}/646 edit {BASE_METRICS['total_edit_distance']} | "
      f"val_tilt {F_TILT_METRICS['exact_matches']}/646 edit {F_TILT_METRICS['total_edit_distance']}")
for r in rows:
    print(f"{r['run_id']} seed={r['seed']} {r['arm']} epoch {r['epoch']}: real {r['val_real_exact']}/646 edit "
          f"{r['val_real_edit']} | tilt {r['val_tilt_exact']}/646 edit {r['val_tilt_edit']}")
for arm in ("T0", "T1", "T2", "T3"):
    sel =[r for r in rows if r["arm"] == arm]
    if not sel: continue
    for key in ("val_real_exact", "val_real_edit", "val_tilt_exact", "val_tilt_edit"):
        vals = [r[key] for r in sel]
        print(f"{arm} {key}: n={len(vals)} mean={statistics.mean(vals):.1f} min={min(vals)} max={max(vals)}")
if rows and RUN_EXPORT_TO_DRIVE:
    out = _root / "OCR-TILT3D-seed-stability"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "seed_stability.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _csv2.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print("Đã ghi", out / "seed_stability.csv")
elif not rows:
    print("Chưa có run nào có summary.json + history.json trên Drive (chạy mục 17 của từng run trước)")
"""


def build():
    src = nbformat.read(SOURCE, as_version=4)
    if len(src.cells) != 27:
        raise ValueError("Source notebook drift: expected 27 cells")
    nb = nbformat.v4.new_notebook()
    nb.metadata = deepcopy(src.metadata)
    nb.metadata.pop("ocr_cer_improvement", None)
    nb.metadata["ocr_tilt3d"] = {"created": "2026-11-10", "source_notebook": SOURCE.name,
                                 "status": "unexecuted", "test_split_locked": True}
    c = [deepcopy(cell) for cell in src.cells]

    stage = sub(c[10].source, "unlock_test_split=RUN_UNLOCK_FINAL_TEST,", "unlock_test_split=False,")
    audit = c[16].source
    for old, new in [
        ('assert RUN_UNLOCK_FINAL_TEST is False, "TEST_SPLIT_MUST_REMAIN_LOCKED"\n',
         "# Tập test luôn khóa: unlock_test_split=False ở mục 5; notebook này không đọc test.\n"),
        ("checkpoint_path = Path(DRIVE_M2_CHECKPOINT)", "checkpoint_path = Path(F_CHECKPOINT)"),
        ('f"Không thấy M2: {checkpoint_path}; sửa DRIVE_M2_CHECKPOINT"', 'f"Không thấy F: {checkpoint_path}; sửa F_CHECKPOINT"'),
        ('assert actual_m2_sha == M2_SHA256, f"M2 SHA mismatch: {actual_m2_sha}"',
         'assert actual_f_sha == F_SHA256, f"F SHA mismatch: {actual_f_sha}"'),
        ("actual_m2_sha = rt.compute_file_sha256", "actual_f_sha = rt.compute_file_sha256"),
        ('"m2_checkpoint_sha256": actual_m2_sha', '"f_checkpoint_sha256": actual_f_sha'),
        ('assert BASE_METRICS["exact_matches"] == 526, "M2 exact chưa tái lập"',
         'assert BASE_METRICS["exact_matches"] == 523, "F exact chưa tái lập (kỳ vọng 523)"'),
        ('assert BASE_METRICS["total_edit_distance"] == 345, "M2 CER chưa tái lập"',
         'assert BASE_METRICS["total_edit_distance"] == 333, "F edit chưa tái lập (kỳ vọng 333)"'),
        ('print("M2 BASELINE:"', 'print("F BASELINE:"'),
    ]:
        audit = sub(audit, old, new)

    f_aug = c[20].source
    marker = "preview_records = TRAIN_RECORDS[:8]"
    if f_aug.count(marker) != 1:
        raise ValueError("Source drift in F augmentation cell")
    f_aug_defs = f_aug.split(marker)[0].rstrip()

    aug_module = AUG_SOURCE.read_text(encoding="utf-8")
    nb.cells = [
        md(TITLE),
        md("## 1. Cấu hình và cờ chạy"), code(CONFIG),
        c[3], c[4], c[5], c[6], c[7], c[8], c[9], code(stage), c[11], c[12], c[13], c[14],
        md("## 8. Kiểm F gốc; dừng nếu không tái lập 523 đúng, 333 edit, 5.254 ký tự\n\n"
           "F là model khởi tạo (`best.pt` của OCR-FOCUSED-20261103-001). Gate này dừng notebook "
           "nếu checkpoint hoặc môi trường lệch số đã đo."),
        code(audit),
        md("## 9. Hàm warp phối cảnh 3D (nhúng từ `notebooks/ocr_tilt3d/augment3d.py`) và tự kiểm\n\n"
           "Thứ tự train T1: crop gốc → warp 3D → photometric → repack online → JPEG q95 → transform."),
        code(aug_module + SELFTEST),
        md("## 10. Tạo cache `val_tilt` (tổng hợp) và ảnh minh họa"),
        code(VAL_TILT),
        md("## 11. Mốc F trên `val_tilt` (và `val_real_tilt` nếu có)"),
        code(BASELINE_F),
        md("## 12. Dataset T0 (augmentation cũ của F) / T1 (3D) và preview augmentation train T1"),
        code(f_aug_defs + T1_DATASET),
        md("## 12b. Preview nhánh T2 (T1 + thu nhỏ crop)\n\nChỉ thu nhỏ, không phóng lại; mô phỏng crop nhỏ/độ phân giải thấp "
           "(nơi F sai nhiều nhất). Nhánh T0/T1 không bị ảnh hưởng (`lowres_p=0`)."),
        code(LOWRES_PREVIEW),
        md("## 13. Smoke test: 1 batch T1 forward/backward (không lưu checkpoint)"),
        code(SMOKE),
        md("## 14. Pilot 100 step T1: giây/step, VRAM, % thời gian chờ DataLoader"),
        code(PILOT),
        md("## 15. Train T0 / T1 / T2 (theo `RUN_ARMS`)\n\nĐặt `RUN_TRAIN=True` ở mục 1, chạy lại cell cấu hình rồi chạy cell này. "
           "T0 và T1 cùng init F, optimizer, LR, epoch, batch, seed, số bước. Có resume từ `last.pt`."),
        code(TRAIN),
        md("## 16. So sánh F / T0 / T1 và quyết định `best.pt`"),
        code(COMPARE),
        md("## 17. Xuất lên Drive: checkpoint, history, metrics, summary, predictions, hình, results.md"),
        code(REPORT),
        deepcopy(src.cells[-1]),
        md("## 18. Độ ổn định theo seed (gộp các run OCR-TILT3D-* trên Drive)\n\n"
           "Chạy thêm seed: đổi `SEED` và `RUN_ID` (ví dụ `-002`) ở mục 1, đặt `RUN_ARMS=(\"T1\",)` nếu chỉ cần T1, "
           "chạy lại mục 1–17. Cell này không train; chỉ gộp số epoch cuối của từng run."),
        code(SEEDS),
        md("## 19. Ensemble T1 + T2 (chỉ suy luận)\n\nCần đã chạy mục 1–12 trong phiên này (nạp `VAL_RECORDS`, hàm nạp mô hình). "
           "Đọc các checkpoint `best_tilt_candidate.pt` từ Drive, gộp softmax, in TẤT CẢ tổ hợp. Không train, không dùng test."),
        code(ENSEMBLE_SOURCE.read_text(encoding="utf-8")),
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
    nbformat.write(nb, OUTPUT)
    print(OUTPUT, len(nb.cells), "cells")


if __name__ == "__main__":
    build()
