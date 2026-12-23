"""Build a self-contained Colab notebook for controlled OCR CER experiments.

The builder copies the already pinned M2 bundle and PARSeq loader from the
repaired notebook. It does not execute Colab, train, or change the app model.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "colab_ocr_parseq_dbscan_repack_fixed.ipynb"
OUTPUT = ROOT / "notebooks" / "colab_ocr_m2_cer_improvement.ipynb"


def md(source: str):
    return nbformat.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbformat.v4.new_code_cell(source.strip())


def reused(source_nb, index: int):
    cell = deepcopy(source_nb.cells[index])
    cell.execution_count = None
    cell.outputs = []
    return cell


def reused_parseq_with_optional_smoothing(source_nb):
    cell = reused(source_nb, 17)
    replacements = [
        ("def parseq_training_loss(model, images: torch.Tensor, labels: List[str]) -> torch.Tensor:",
         "def parseq_training_loss(model, images: torch.Tensor, labels: List[str], label_smoothing: float = 0.0) -> torch.Tensor:"),
        ("F.cross_entropy(logits, target_out.flatten(), ignore_index=model.pad_id)",
         "F.cross_entropy(logits, target_out.flatten(), ignore_index=model.pad_id, "
         "label_smoothing=label_smoothing)"),
    ]
    for old, new in replacements:
        if cell.source.count(old) != 1:
            raise ValueError(f"PARSeq source drift: {old}")
        cell.source = cell.source.replace(old, new)
    return cell


def reused_stage_with_discovery(source_nb):
    cell = reused(source_nb, 11)
    discovery = r'''
def resolve_dataset_source(configured_path, expected_sha256, drive_root="/content/drive/MyDrive"):
    configured = Path(configured_path)
    if configured.exists():
        return str(configured)
    root = Path(drive_root)
    if not root.is_dir():
        raise FileNotFoundError("Chưa thấy MyDrive. Chạy lại Mục 4 để mount đúng tài khoản Drive.")
    tags = ("ocr", "archive8", "20261005", "v001-rd")
    print("Đường dẫn cấu hình chưa có. Tìm ZIP dữ liệu trong", root, flush=True)
    candidates = sorted(p for p in root.rglob("*")
                        if p.suffix.lower() == ".zip"
                        and any(tag in p.name.lower() for tag in tags) and p.is_file())
    for path in candidates:
        print("Kiểm SHA256", path, flush=True)
        if rt.compute_file_sha256(path).lower() == expected_sha256.lower():
            print("Đã tìm đúng ZIP", path)
            return str(path)
    names = "\n".join(str(p) for p in candidates[:30]) or "(không có ZIP khớp tên)"
    raise FileNotFoundError(
        "Chưa tìm được ZIP có SHA256 đúng trong MyDrive. Kiểm tra tài khoản Drive, "
        "đường dẫn và tên file. Nếu file chỉ ở Shared with me, thêm shortcut vào MyDrive. "
        "Sau đó sửa DRIVE_DATASET_SOURCE ở Mục 1.\nCác ứng viên đã kiểm\n" + names)

'''
    trigger = "if RUN_STAGE_AND_VALIDATE:\n"
    if cell.source.count(trigger) != 1:
        raise ValueError("Stage source drift")
    cell.source = discovery + cell.source.replace(
        trigger, trigger + "    DRIVE_DATASET_SOURCE = resolve_dataset_source(DRIVE_DATASET_SOURCE, ARCHIVE_SHA256)\n")
    return cell


def build():
    base = nbformat.read(SOURCE, as_version=4)
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "ocr_cer_improvement": {"created": "2026-11-02", "status": "unexecuted",
                                           "source_notebook": SOURCE.name, "test_split_locked": True}}
    nb.cells = [
        md("""
# Cải thiện OCR M2: kiểm lỗi, augmentation và CER gate

**Dữ liệu:** `20261005-v001-rd`, chỉ dùng 5.211 train và 646 validation; 654 test khóa.
**Điểm xuất phát đã tái lập:** M2 PARSeq-Ti + CC-DBSCAN, 526/646 biển đúng,
345/5254 edit, CER 6,5664%. Checkpoint M2 và ZIP nguồn được khóa SHA256.

Phân tích validation cũ: 120 ảnh sai, 104 trong nhánh fallback; 72 ảnh sai có
lý do `too_few_components`. Crop trong nhóm 72 này có chiều rộng trung vị 24 px.
Đây là tín hiệu để kiểm ảnh/nhãn và thử tăng độ bền với ảnh nhỏ, **không phải**
bằng chứng rằng cứ nới ngưỡng DBSCAN sẽ sửa được. Thử nới ngưỡng trên máy local
chỉ chuyển 2–5 trong 152 ảnh `too_few_components` sang repack hai hàng.

Notebook chạy 3 nhánh từ **cùng checkpoint M2**: A = augmentation nhẹ;
B = augmentation nhẹ + weighted sampling theo lý do fallback trong *train*;
C = như B nhưng thử label smoothing 0,1. Mã PARSeq gốc tại commit đã ghim
không dùng smoothing; C là giả thuyết cần đo, không phải cấu hình gốc.
Validation không augment, không dùng để tạo mẫu train. Chỉ chọn checkpoint mới
nếu `edit_distance <= 343` (CER không cao hơn M0) **và** `exact_matches >= 526`.
Nếu không đạt, giữ M2
cũ và ghi rõ thất bại; không thể bảo đảm trước rằng train sẽ giảm CER.

Nguồn phương pháp: [PARSeq](https://arxiv.org/abs/2207.06966),
[STRAug](https://arxiv.org/abs/2108.06949). Augmentation ở đây là tập con nhẹ,
được viết trực tiếp bằng OpenCV và phải được kiểm bằng preview trước train.
Không cần box/class từng ký tự. Checkpoint mới chưa được app local chấp nhận
cho đến khi được kiểm định và cập nhật SHA pin của app.

**Thứ tự:** chạy Cấu hình → Setup (nếu cần, sau đó restart và đặt False) →
Helper → Drive/môi trường → Stage → Cache → PARSeq → Baseline/audit → Preview →
đổi `RUN_TRAIN=True` tại Cấu hình rồi chạy cell train → Kết quả → Export.
"""),
        md("## 1. Cấu hình và cờ chạy"),
        code(r'''
from pathlib import Path
import json

RUN_ID = "OCR-CER-IMPROVE-20261102-003"
DRIVE_DATASET_SOURCE = "/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip"
ARCHIVE_SHA256 = "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"
DRIVE_M2_CHECKPOINT = "/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-DBSCAN-REPACK-20261102-001/checkpoints/best_m2_dbscan_parseq.pt"
M2_SHA256 = "4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5"
DRIVE_EXPORT_ROOT = f"/content/drive/MyDrive/TLCN-KLTN/artifacts/{RUN_ID}"
LOCAL_WORK_ROOT = f"/content/work/{RUN_ID}"
LOCAL_DATASET_DIR = f"{LOCAL_WORK_ROOT}/dataset_20261005_v001_rd"
LOCAL_CACHE_DIR = f"{LOCAL_WORK_ROOT}/repack_cache"
LOCAL_ARTIFACTS_DIR = f"{LOCAL_WORK_ROOT}/artifacts"

DBSCAN_EPS = 0.105
DBSCAN_MIN_SAMPLES = 2
MIN_ROW_SEPARATION = 0.20
TARGET_STRIP_HEIGHT = 48
IMG_HEIGHT, IMG_WIDTH, MAX_LABEL_LEN = 64, 192, 25
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 20261006
M0_EDIT_DISTANCE = 343       # M0 cũ: 343/5254, xác minh trên cùng validation

RUN_SETUP = False              # Lần đầu: True, chạy setup, restart, rồi False
RUN_MOUNT_AND_ENV = True
RUN_STAGE_AND_VALIDATE = True
RUN_BUILD_REPACK_CACHE = True
RUN_AUDIT = True
RUN_TRAIN = False              # Bật sau khi xem preview và xác minh đường dẫn
RUN_EXPORT_TO_DRIVE = True
RUN_UNLOCK_FINAL_TEST = False

Path(LOCAL_WORK_ROOT).mkdir(parents=True, exist_ok=True)
Path(LOCAL_ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
print("RUN_ID", RUN_ID, "TRAIN", RUN_TRAIN, "TEST_LOCKED", not RUN_UNLOCK_FINAL_TEST)
'''),
        md("## 2. Setup một lần; restart runtime sau khi cài"),
        reused(base, 7),
        md("## 3. Nạp helper CC-DBSCAN đã khóa mã nguồn"),
        reused(base, 5),
        md("## 4. Mount Drive và kiểm tra GPU"),
        reused(base, 9),
        md("## 5. Stage và xác minh đúng ZIP, manifest, split"),
        reused_stage_with_discovery(base),
        md("## 6. Cache M2 gốc train/validation, JPEG chất lượng 95"),
        code(r'''
if RUN_BUILD_REPACK_CACHE:
    CACHE_M2 = rt.build_repacked_dataset_cache(
        LOADED_DATA, cache_root=LOCAL_CACHE_DIR, method="dbscan_repack",
        cfg=cfg, splits_to_process=("train", "validation"))
    assert len(CACHE_M2["splits"]["train"]) == 5211
    assert len(CACHE_M2["splits"]["validation"]) == 646
    print(json.dumps(CACHE_M2["summary"]["summary_by_split"], ensure_ascii=False, indent=2))
'''),
        md("## 7. Nạp PARSeq-Ti đúng commit và preprocessing baseline"),
        reused_parseq_with_optional_smoothing(base),
        md("## 8. Kiểm M2 gốc và lập danh sách lỗi; dừng nếu không tái lập 526/646"),
        code(r'''
import csv
import hashlib
from collections import Counter, defaultdict

assert RUN_UNLOCK_FINAL_TEST is False, "TEST_SPLIT_MUST_REMAIN_LOCKED"
checkpoint_path = Path(DRIVE_M2_CHECKPOINT)
assert checkpoint_path.is_file(), f"Không thấy M2: {checkpoint_path}; sửa DRIVE_M2_CHECKPOINT"
actual_m2_sha = rt.compute_file_sha256(checkpoint_path)
assert actual_m2_sha == M2_SHA256, f"M2 SHA mismatch: {actual_m2_sha}"

baseline_model = load_parseq_tiny_model(str(checkpoint_path))
VAL_RECORDS = CACHE_M2["splits"]["validation"]
TRAIN_RECORDS = CACHE_M2["splits"]["train"]
BASE_PREDS = evaluate_validation_records(baseline_model, VAL_RECORDS, use_repacked_path=True)
BASE_METRICS = rt.compute_ocr_metrics(BASE_PREDS)
assert BASE_METRICS["exact_matches"] == 526, "M2 exact chưa tái lập"
assert BASE_METRICS["total_edit_distance"] == 345, "M2 CER chưa tái lập"
assert BASE_METRICS["total_gt_chars"] == 5254
assert {r["image_id"] for r in BASE_PREDS} == {r["image_id"] for r in VAL_RECORDS}

audit_rows = []
for r in BASE_PREDS:
    im = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Không đọc được ảnh: {r['image_id']}")
    audit_rows.append({
        "image_id": r["image_id"], "gt_text": r["text"], "pred_text": r["pred_text"],
        "exact_match": int(r["text"] == r["pred_text"]),
        "confidence": r["confidence"],
        "edit_distance": rt.levenshtein_distance(r["text"], r["pred_text"]),
        "repack_status": r["repack_status"], "repack_reason": r["repack_reason"],
        "width": im.shape[1], "height": im.shape[0], "image_path": r["image_path"],
        "repacked_image_path": r["repacked_image_path"],
    })

reason_stats = defaultdict(lambda: {"count": 0, "wrong": 0, "edit_distance": 0})
for r in audit_rows:
    d = reason_stats[r["repack_reason"]]
    d["count"] += 1
    d["wrong"] += 1 - r["exact_match"]
    d["edit_distance"] += r["edit_distance"]
audit_summary = {"baseline": BASE_METRICS,
                 "by_reason": dict(sorted(reason_stats.items(), key=lambda item: -item[1]["wrong"])),
                 "test_used": False, "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"],
                 "m2_checkpoint_sha256": actual_m2_sha}
outdir = Path(LOCAL_ARTIFACTS_DIR)
(outdir / "baseline_audit.json").write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8")
with (outdir / "baseline_validation_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(audit_rows[0]))
    writer.writeheader(); writer.writerows(audit_rows)
print("M2 BASELINE:", BASE_METRICS["exact_matches"], "/646, CER", BASE_METRICS["cer"])
print("Lỗi theo lý do repack:", json.dumps(audit_summary["by_reason"], ensure_ascii=False, indent=2))
'''),
        md("""
## 9. Xem ảnh lỗi và kiểm nguyên nhân

Ảnh được hiển thị để **người làm đề tài** kiểm tra crop, nhãn và độ rõ chữ.
Notebook không tự đổi nhãn hay xóa ảnh. Nhóm `too_few_components` có thể do
crop quá nhỏ/mờ, ảnh một hàng hoặc bộ trích thành phần bỏ sót ký tự; cần nhìn ảnh.
"""),
        code(r'''
import matplotlib.pyplot as plt
import statistics
from dataclasses import replace

if RUN_AUDIT:
    wrong = [r for r in audit_rows if not r["exact_match"]]
    too_few = [r for r in wrong if r["repack_reason"] == "too_few_components"]
    too_few.sort(key=lambda r: (r["width"], r["height"], r["image_id"]))
    print("Ảnh sai:", len(wrong), "too_few_components:", len(too_few))
    print("Kích thước trung vị nhóm too_few sai:",
          statistics.median(r["width"] for r in too_few),
          statistics.median(r["height"] for r in too_few))
    selected = too_few[:18] + [r for r in wrong if r["repack_status"] == "repacked_two_row"][:6]
    fig, axes = plt.subplots(6, 4, figsize=(16, 14))
    for ax, rec in zip(axes.flat, selected):
        img = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{rec['width']}x{rec['height']} | {rec['repack_reason']}\nGT {rec['gt_text']} | OCR {rec['pred_text']}", fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(selected):]: ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "validation_error_contact_sheet.png", dpi=160)
    plt.show()

    # Chẩn đoán đúng một cấu hình nới ngưỡng, không chọn nhờ GT và không tự thay pipeline.
    relaxed = replace(cfg, min_rel_height=0.12, min_rel_area=0.0025)
    changed = Counter()
    for rec in [r for r in audit_rows if r["repack_reason"] == "too_few_components"]:
        image = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        _, res = rt.repack_plate_cc_dbscan(image, cfg=relaxed)
        changed[res.status] += 1
    diagnostic = {"candidate_config": rt.asdict(relaxed), "status_on_too_few": dict(changed),
                  "note": "diagnostic only; does not alter train/validation images"}
    (Path(LOCAL_ARTIFACTS_DIR) / "dbscan_threshold_diagnostic.json").write_text(
        json.dumps(diagnostic, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Nới ngưỡng chỉ để chẩn đoán:", diagnostic["status_on_too_few"])
'''),
        md("""
## 10. Augmentation train-only và preview

Ảnh cached sau repack/JPEG95 là đầu vào gốc. Biến đổi nhẹ chỉ áp dụng khi train:
độ sáng/tương phản, blur nhẹ, JPEG và downscale rồi upscale đối với ảnh đủ lớn.
Không crop, xoay, xóa nét hoặc đổi nhãn. Nếu preview khiến chữ không đọc được,
giảm cường độ trong hàm trước khi train.
"""),
        code(r'''
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

def augment_train_bgr(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = image.copy()
    if rng.random() < 0.45:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12, 12))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.1, 0.6)))
    h, w = out.shape[:2]
    if min(h, w) >= 24 and rng.random() < 0.25:
        scale = float(rng.uniform(0.65, 0.90))
        nw, nh = max(12, round(w * scale)), max(12, round(h * scale))
        out = cv2.resize(cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.20:
        q = int(rng.integers(75, 96))
        ok, encoded = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok: raise ValueError("AUGMENT_JPEG_ENCODE_FAILED")
        out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if out is None: raise ValueError("AUGMENT_JPEG_DECODE_FAILED")
    assert out.shape == image.shape and out.dtype == np.uint8
    return out

class AugmentedPlateDataset(Dataset):
    def __init__(self, records, transform, seed):
        self.records, self.transform, self.seed = records, transform, seed
        self._rng = None
    def __len__(self): return len(self.records)
    def __getitem__(self, idx):
        rec = self.records[idx]
        bgr = cv2.imread(rec["repacked_image_path"], cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError(f"Cannot read train image: {rec['image_id']}")
        # DataLoader creates workers each epoch; torch.initial_seed differs per worker.
        # A persistent RNG advances per access, including repeated sampler indices.
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed ^ torch.initial_seed())
        bgr = augment_train_bgr(bgr, self._rng)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb)), rec["text"]

preview_records = TRAIN_RECORDS[:8]
fig, axes = plt.subplots(len(preview_records), 2, figsize=(10, 2 * len(preview_records)))
for i, rec in enumerate(preview_records):
    src = cv2.imread(rec["repacked_image_path"], cv2.IMREAD_COLOR)
    aug = augment_train_bgr(src, np.random.default_rng(SEED + i))
    for j, img in enumerate((src, aug)):
        axes[i, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i, j].set_title(("Gốc" if j == 0 else "Aug") + " | " + rec["text"], fontsize=8)
        axes[i, j].axis("off")
fig.tight_layout()
fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "train_augmentation_preview.png", dpi=160)
plt.show()
'''),
        md("""
## 11. Fine-tune ba nhánh từ checkpoint M2

Đặt `RUN_TRAIN=True` ở cell Cấu hình và chạy lại cell này. A/B dùng cùng
optimizer và augmentation; B tăng lấy mẫu ảnh `too_few_components` 1,6 lần,
`invalid_strip_geometry` 1,3 lần trong train. C giữ sampler của B và thử
`label_smoothing=0.1`. Mã [PARSeq gốc tại commit đã ghim](https://raw.githubusercontent.com/baudm/parseq/1902db043c029a7e03a3818c616c06600af574be/strhub/models/parseq/system.py)
dùng cross entropy không smoothing, nên C là ablation mới. Baseline M2 và
validation giữ nguyên. Mỗi epoch ghi CER và exact. Một checkpoint chỉ hợp lệ
nếu edit distance `<=343` (CER bằng hoặc thấp hơn M0) **và** số biển đúng `>=526`.
Không tự ghi đè checkpoint app.
Mỗi nhánh còn lưu `best_cer_candidate.pt` cùng CSV để phân tích đánh đổi CER/exact,
kể cả khi chưa đạt gate. Trường `meets_selection_gate` cho biết trạng thái tại lúc lưu.
"""),
        code(r'''
import random
import time

def save_predictions(rows, path):
    fields = ["image_id", "gt_text", "pred_text", "exact_match", "edit_distance",
              "confidence", "repack_status", "repack_reason"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            writer.writerow({"image_id": r["image_id"], "gt_text": r["text"],
                             "pred_text": r["pred_text"],
                             "exact_match": int(r["text"] == r["pred_text"]),
                             "edit_distance": rt.levenshtein_distance(r["text"], r["pred_text"]),
                             "confidence": r["confidence"],
                             "repack_status": r["repack_status"],
                             "repack_reason": r["repack_reason"]})

def meets_cer_gate(metrics):
    return (metrics["total_edit_distance"] <= M0_EDIT_DISTANCE and
            metrics["exact_matches"] >= BASE_METRICS["exact_matches"])

def train_arm(arm_name, weighted, label_smoothing):
    arm_dir = Path(LOCAL_ARTIFACTS_DIR) / arm_name
    arm_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ds = AugmentedPlateDataset(TRAIN_RECORDS, PARSEQ_TRANSFORM, SEED)
    generator = torch.Generator().manual_seed(SEED)
    worker_generator = torch.Generator().manual_seed(SEED + 1)
    if weighted:
        weights = [1.6 if r["repack_reason"] == "too_few_components" else
                   1.3 if r["repack_reason"] == "invalid_strip_geometry" else 1.0
                   for r in TRAIN_RECORDS]
        sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                        num_samples=len(TRAIN_RECORDS), replacement=True,
                                        generator=generator)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2,
                            generator=worker_generator, pin_memory=True, drop_last=False)
    else:
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
                            num_workers=2, pin_memory=True, drop_last=False)

    model = load_parseq_tiny_model(DRIVE_M2_CHECKPOINT)
    model.rng = np.random.default_rng(SEED)  # PARSeq samples short-label permutations separately
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    history, best_key, best_path = [], None, None
    best_observed_key = None
    best_cer_path = arm_dir / "best_cer_candidate.pt"
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = time.perf_counter()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
                loss = parseq_training_loss(model, images, list(labels),
                                            label_smoothing=label_smoothing)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            total_loss += float(loss.item()); steps += 1
        scheduler.step()
        preds = evaluate_validation_records(model, VAL_RECORDS, use_repacked_path=True)
        met = rt.compute_ocr_metrics(preds)
        record = {"arm": arm_name, "epoch": epoch, "label_smoothing": label_smoothing,
                  "train_loss": total_loss / max(steps, 1),
                  "val_exact_matches": met["exact_matches"],
                  "val_total_edit_distance": met["total_edit_distance"],
                  "val_cer": met["cer"], "epoch_seconds": time.perf_counter() - start}
        history.append(record)
        (arm_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        eligible = meets_cer_gate(met)
        key = (met["total_edit_distance"], -met["exact_matches"])
        print(f"{arm_name} epoch {epoch}: loss={record['train_loss']:.4f} "
              f"exact={met['exact_matches']}/646 CER={met['cer']:.5%} eligible={eligible} "
              f"time={record['epoch_seconds']:.1f}s", flush=True)
        state = {"schema": "parseq-repack-checkpoint/1", "state_dict": model.state_dict(),
                     "epoch": epoch, "val_metrics": met, "repack_config": rt.asdict(cfg),
                     "parent_m2_sha256": M2_SHA256, "run_id": RUN_ID,
                     "augmentation": "mild_photo_blur_downscale_jpeg", "weighted_sampler": weighted,
                     "label_smoothing": label_smoothing, "m0_edit_distance_gate": M0_EDIT_DISTANCE,
                     "meets_selection_gate": eligible}
        if best_observed_key is None or key < best_observed_key:
            best_observed_key = key
            torch.save(state, best_cer_path)
            save_predictions(preds, arm_dir / "best_cer_candidate_predictions.csv")
        if eligible and (best_key is None or key < best_key):
            best_key = key
            best_path = arm_dir / "best_eligible.pt"
            torch.save(state, best_path)
            save_predictions(preds, arm_dir / "best_eligible_predictions.csv")
    del model
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return {"arm": arm_name, "label_smoothing": label_smoothing,
            "eligible_checkpoint": str(best_path) if best_path else None,
            "best_key": list(best_key) if best_key else None,
            "best_cer_candidate": str(best_cer_path),
            "best_observed_key": list(best_observed_key),
            "history_path": str(arm_dir / "history.json")}

if RUN_TRAIN:
    assert DEVICE.type == "cuda", "Train cần GPU Colab; chọn A100 trong Runtime"
    assert RUN_UNLOCK_FINAL_TEST is False
    if any((Path(LOCAL_ARTIFACTS_DIR) / arm / "history.json").exists()
           for arm in ("A_uniform_aug", "B_fallback_weighted_aug", "C_weighted_aug_smoothing")):
        raise FileExistsError("RUN_ID đã có lịch sử train; dùng RUN_ID mới để tránh ghi đè")
    ARM_RESULTS = [train_arm("A_uniform_aug", weighted=False, label_smoothing=0.0),
                   train_arm("B_fallback_weighted_aug", weighted=True, label_smoothing=0.0),
                   train_arm("C_weighted_aug_smoothing", weighted=True, label_smoothing=0.1)]
    (Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json").write_text(
        json.dumps(ARM_RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    print("SKIP train: xem audit/preview, sau đó đặt RUN_TRAIN=True và chạy lại cell Cấu hình + cell này")
'''),
        md("## 12. Chọn kết quả theo CER gate, biểu đồ và biên bản"),
        code(r'''
if "ARM_RESULTS" in globals():
    eligible = [r for r in ARM_RESULTS if r["eligible_checkpoint"]]
    selected = min(eligible, key=lambda r: tuple(r["best_key"])) if eligible else None
    if selected:
        selected_path = Path(selected["eligible_checkpoint"])
        selected["checkpoint_sha256"] = rt.compute_file_sha256(selected_path)
        reloaded = load_parseq_tiny_model(str(selected_path))
        selected_preds = evaluate_validation_records(reloaded, VAL_RECORDS, use_repacked_path=True)
        selected_metrics = rt.compute_ocr_metrics(selected_preds)
        assert meets_cer_gate(selected_metrics)
        selected["reloaded_validation_metrics"] = selected_metrics
        save_predictions(selected_preds, Path(LOCAL_ARTIFACTS_DIR) / "selected_validation_predictions.csv")
        del reloaded
        if DEVICE.type == "cuda": torch.cuda.empty_cache()
    result = {"run_id": RUN_ID, "m0_reference": {"exact_matches": 514,
               "total_edit_distance": M0_EDIT_DISTANCE, "total_gt_chars": 5254,
               "cer": M0_EDIT_DISTANCE/5254},
              "baseline_m2": {"exact_matches": 526,
               "total_edit_distance": 345, "total_gt_chars": 5254, "cer": 345/5254},
              "arms": ARM_RESULTS, "selected": selected,
              "decision": "validation_cer_at_most_m0_without_m2_exact_loss" if selected else
                          "no_eligible_candidate_keep_original_m2",
              "test_split_used": False, "validation_selected_checkpoint": True,
              "m2_checkpoint_sha256": M2_SHA256,
              "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"]}
    (Path(LOCAL_ARTIFACTS_DIR) / "selection_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for arm in ARM_RESULTS:
        rows = json.loads(Path(arm["history_path"]).read_text(encoding="utf-8"))
        axes[0].plot([r["epoch"] for r in rows], [r["val_cer"]*100 for r in rows], marker="o", label=arm["arm"])
        axes[1].plot([r["epoch"] for r in rows], [r["val_exact_matches"] for r in rows], marker="o", label=arm["arm"])
    axes[0].axhline(345/5254*100, color="black", ls="--", label="M2 gốc")
    axes[0].axhline(M0_EDIT_DISTANCE/5254*100, color="gray", ls=":", label="M0 cũ")
    axes[1].axhline(526, color="black", ls="--", label="M2 gốc")
    axes[0].set(title="CER validation (%)", xlabel="Epoch", ylabel="CER (%)")
    axes[1].set(title="Số biển đúng / 646", xlabel="Epoch", ylabel="Exact matches")
    for ax in axes: ax.grid(True); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(LOCAL_ARTIFACTS_DIR) / "training_comparison.png", dpi=160)
    plt.show()
    print(json.dumps(result, ensure_ascii=False, indent=2))
else:
    print("Chưa train; không có checkpoint mới để chọn")
'''),
        md("""
## 13. Xuất artifacts lên Drive

Nếu không arm nào vượt gate, `selection_report.json` ghi
`no_eligible_candidate_keep_original_m2` và
không có `best_eligible.pt`. Việc chọn theo validation không thay thế test độc
lập. Không nạp checkpoint mới vào app trước khi đánh giá và khóa SHA mới.
"""),
        code(r'''
import shutil
if RUN_EXPORT_TO_DRIVE:
    export_dst = Path(DRIVE_EXPORT_ROOT)
    export_dst.mkdir(parents=True, exist_ok=True)
    for item in Path(LOCAL_ARTIFACTS_DIR).rglob("*"):
        rel = item.relative_to(LOCAL_ARTIFACTS_DIR)
        dst = export_dst / rel
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst)
            assert rt.compute_file_sha256(item) == rt.compute_file_sha256(dst)
    print("Đã xuất và kiểm hash:", export_dst)
else:
    print("SKIP Drive export")
'''),
    ]
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    nbformat.validate(nb)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUTPUT)
    print(OUTPUT, len(nb.cells), "cells")


if __name__ == "__main__":
    build()
