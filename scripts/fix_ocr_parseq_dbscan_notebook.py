"""Build a reviewable repaired copy of the user's CC-DBSCAN + PARSeq notebook.

No Colab installation, model download, dataset modification, or GPU training occurs.
"""
from pathlib import Path
import ast
import nbformat

SOURCE = Path(r"C:\Users\PC\Downloads\colab_ocr_parseq_dbscan_repack.ipynb")
OUTPUT = Path(__file__).resolve().parents[1] / "notebooks/colab_ocr_parseq_dbscan_repack_fixed.ipynb"


def replace_once(value, old, new, label):
    if value.count(old) != 1:
        raise ValueError(f"{label}: expected exactly one occurrence, got {value.count(old)}")
    return value.replace(old, new)


def build():
    nb = nbformat.read(SOURCE, as_version=4)
    cfg = nb.cells[2].source
    substitutions = {
        'DRIVE_DATASET_SOURCE = "/content/drive/MyDrive/TLCN-KLTN/datasets/archive8-ocr-20261005-v001-rd.zip"':
        'DRIVE_DATASET_SOURCE = "/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip"',
        'ARCHIVE_SHA256 = ""':
        'ARCHIVE_SHA256 = "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"',
        'DRIVE_M0_CHECKPOINT = "/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-TRAIN-20261008-001/checkpoints/best.pt"':
        'DRIVE_M0_CHECKPOINT = "/content/drive/MyDrive/TLCN/models/ocr/best.pt"',
        'MAX_LABEL_LEN = 12': 'MAX_LABEL_LEN = 25',
        'BATCH_SIZE = 128': 'BATCH_SIZE = 32',
        'EPOCHS = 30': 'EPOCHS = 20',
        'LEARNING_RATE = 7e-4': 'LEARNING_RATE = 1e-4',
        'SEED = 42': 'SEED = 20261006',
    }
    for old, new in substitutions.items():
        cfg = replace_once(cfg, old, new, "config")
    nb.cells[2].source = cfg

    nb.cells[6].source = replace_once(
        nb.cells[6].source,
        'git+https://github.com/baudm/parseq.git@main#egg=strhub',
        'git+https://github.com/baudm/parseq.git@1902db043c029a7e03a3818c616c06600af574be#egg=strhub',
        "pinned PARSeq source",
    )
    nb.cells[6].source = replace_once(nb.cells[6].source, '"timm>=0.9.16"', '"timm==0.9.16"', "pinned timm")
    nb.cells[6].source = replace_once(nb.cells[6].source, '"pytorch-lightning>=2.1.0"',
                                      '"pytorch-lightning==2.2.0.post0"', "pinned Lightning")

    nb.cells[16].source = '''from PIL import Image
from typing import Tuple, List, Dict
import importlib
import subprocess
import sys
import time
import torch
import torch.nn.functional as F
import numpy as np
import cv2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PARSEQ_COMMIT = "1902db043c029a7e03a3818c616c06600af574be"
PARSEQ_SOURCE_ROOT = Path("/content/parseq-pinned-1902db043c")

def ensure_pinned_parseq_source() -> None:
    """Use the original training commit with its Hydra config files."""
    root = PARSEQ_SOURCE_ROOT
    if not (root / ".git").is_dir():
        if root.exists() and any(root.iterdir()):
            raise RuntimeError(f"PARSeq source directory is not a Git checkout: {root}")
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "remote", "add", "origin",
                        "https://github.com/baudm/parseq.git"], check=True)
    current = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
    if current.returncode != 0 or current.stdout.strip() != PARSEQ_COMMIT:
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1",
                        "origin", PARSEQ_COMMIT], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "--detach",
                        PARSEQ_COMMIT], check=True)
    required = root / "configs" / "experiment" / "parseq-tiny.yaml"
    if not required.is_file():
        raise FileNotFoundError(f"Missing PARSeq model configuration: {required}")
    for name in tuple(sys.modules):
        if name == "strhub" or name.startswith("strhub."):
            del sys.modules[name]
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    from strhub.models import utils as parseq_utils
    if not Path(parseq_utils.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"Loaded wrong PARSeq source: {parseq_utils.__file__}")
    print(f"[OK] PARSeq source: {root} @ {PARSEQ_COMMIT[:12]}")

ensure_pinned_parseq_source()

def parseq_transform(pil_img: Image.Image) -> torch.Tensor:
    """Original baseline RGB fit-pad bilinear 64×192, 114 pad, [-1,1]."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty OCR image")
    ratio = min(IMG_HEIGHT / h, IMG_WIDTH / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    left = round((IMG_WIDTH - new_w) / 2 - .1)
    right = round((IMG_WIDTH - new_w) / 2 + .1)
    top = round((IMG_HEIGHT - new_h) / 2 - .1)
    bottom = round((IMG_HEIGHT - new_h) / 2 + .1)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (w, h) != (new_w, new_h) else rgb.copy()
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if canvas.shape != (IMG_HEIGHT, IMG_WIDTH, 3):
        raise ValueError(f"OCR input geometry changed: {canvas.shape}")
    array = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / np.float32(255)
    array = array * np.float32(2) - np.float32(1)
    return torch.from_numpy(array)

PARSEQ_TRANSFORM = parseq_transform

def load_parseq_tiny_model(checkpoint_path: str, charset: str = rt.DEFAULT_CHARSET, device: torch.device = DEVICE):
    """Load the selected evaluation state from the original PARSeq baseline."""
    from strhub.models.utils import create_model
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cần checkpoint PARSeq baseline đã train: {path}")
    model = create_model("parseq-tiny", pretrained=False, img_size=[64, 192],
                         max_label_length=25, charset_train=charset, charset_test=charset,
                         batch_size=32, decode_ar=True, refine_iters=1)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("schema") == "plate-training-state/1" and state.get("task") == "ocr":
        weights = state["eval_state"]  # Selected EMA, same state evaluated on 08/10.
    elif state.get("schema") == "parseq-repack-checkpoint/1":
        weights = state["state_dict"]
    else:
        raise ValueError("Checkpoint không thuộc baseline OCR hoặc run repack đã xác minh")
    model.load_state_dict(weights, strict=True)
    model = model.to(device).float().eval()
    return model

def parseq_training_loss(model, images: torch.Tensor, labels: List[str]) -> torch.Tensor:
    """Use the original baseline permutation loss without a Lightning Trainer."""
    targets = model.tokenizer.encode(labels, images.device)
    memory = model.model.encode(images)
    permutations = model.gen_tgt_perms(targets)
    target_in, target_out = targets[:, :-1], targets[:, 1:]
    padding = (target_in == model.pad_id) | (target_in == model.eos_id)
    total = memory.sum() * 0
    count = 0
    valid = (target_out != model.pad_id).sum().item()
    for index, permutation in enumerate(permutations):
        content_mask, query_mask = model.generate_attn_masks(permutation)
        features = model.model.decode(target_in, memory, content_mask, padding, tgt_query_mask=query_mask)
        logits = model.model.head(features).flatten(end_dim=1)
        total = total + valid * F.cross_entropy(logits, target_out.flatten(), ignore_index=model.pad_id)
        count += valid
        if index == 1:
            target_out = torch.where(target_out == model.eos_id, model.pad_id, target_out)
            valid = (target_out != model.pad_id).sum().item()
    if count <= 0:
        raise ValueError("Empty OCR training target")
    return total / count

@torch.inference_mode()
def infer_single_bgr_image(model, img_bgr: np.ndarray, device: torch.device = DEVICE) -> Tuple[str, float]:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = PARSEQ_TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = logits.softmax(-1)
    preds, probs_out = model.tokenizer.decode(probs)
    return preds[0], float(probs_out[0].mean().item()) if len(probs_out[0]) else 0.0

@torch.inference_mode()
def evaluate_validation_records(model, records, use_repacked_path: bool = True, batch_size: int = 64) -> List[Dict]:
    model.eval()
    output_rows = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        tensors = []
        for rec in batch:
            p = rec["repacked_image_path"] if use_repacked_path and "repacked_image_path" in rec else rec["image_path"]
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot read OCR image: {p}")
            tensors.append(PARSEQ_TRANSFORM(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        logits = model(torch.stack(tensors).to(DEVICE))
        preds, probs_out = model.tokenizer.decode(logits.softmax(-1))
        if len(preds) != len(batch):
            raise RuntimeError("OCR prediction count mismatch")
        for rec, pred, confidence in zip(batch, preds, probs_out):
            row = dict(rec)
            row["gt_text"] = rec["text"]
            row["pred_text"] = pred
            row["confidence"] = round(float(confidence.mean().item()) if len(confidence) else 0.0, 4)
            output_rows.append(row)
    return output_rows'''

    stage = nb.cells[10].source
    stage = replace_once(stage,
        '    # Nếu target đã có sẵn manifest.csv từ lần chạy trước trong cùng phiên',
        '    source_zip_sha256 = rt.compute_file_sha256(src) if src.is_file() else None\n'
        '    if source_zip_sha256 and expected_sha256.strip():\n'
        '        assert source_zip_sha256.lower() == expected_sha256.strip().lower(), (\n'
        '            f"SHA256 ZIP không khớp! Thực tế: {source_zip_sha256} != Kỳ vọng: {expected_sha256}"\n'
        '        )\n\n'
        '    # Nếu target đã có sẵn manifest.csv từ lần chạy trước trong cùng phiên',
        "verify archive identity before using staged data")
    stage = replace_once(stage,
        '        print(f"[OK] Sử dụng dữ liệu đã stage sẵn tại: {found_root}")\n        return found_root',
        '        if source_zip_sha256:\n'
        '            with zipfile.ZipFile(src, "r") as zf:\n'
        '                members = [name for name in zf.namelist() if name.endswith("manifest.csv")]\n'
        '                assert len(members) == 1, "ZIP phải chứa đúng một manifest.csv"\n'
        '                expected_manifest_sha = hashlib.sha256(zf.read(members[0])).hexdigest()\n'
        '            assert rt.compute_file_sha256(found_root / "manifest.csv") == expected_manifest_sha, (\n'
        '                "Dữ liệu đã stage không khớp manifest trong ZIP nguồn; dùng RUN_ID mới để stage lại"\n'
        '            )\n'
        '        print(f"[OK] Sử dụng dữ liệu đã stage sẵn tại: {found_root}")\n'
        '        return found_root, source_zip_sha256',
        "reuse only a matching staged manifest")
    stage = replace_once(stage,
        '        return dataset_root',
        '        return dataset_root, None',
        "directory source")
    stage = replace_once(stage,
        '    actual_zip_sha = rt.compute_file_sha256(src)\n    print(f"[SHA256 ZIP] {actual_zip_sha}")\n'
        '    if expected_sha256.strip():\n'
        '        assert actual_zip_sha.lower() == expected_sha256.strip().lower(), (\n'
        '            f"SHA256 ZIP không khớp! Thực tế: {actual_zip_sha} != Kỳ vọng: {expected_sha256}"\n'
        '        )',
        '    actual_zip_sha = source_zip_sha256\n    print(f"[SHA256 ZIP] {actual_zip_sha}")',
        "avoid second archive hash")
    stage = replace_once(stage,
        '    return manifests[0].parent',
        '    return manifests[0].parent, actual_zip_sha',
        "return ZIP provenance")
    stage = replace_once(stage,
        '    DATASET_ROOT = stage_or_locate_archive8(DRIVE_DATASET_SOURCE, LOCAL_DATASET_DIR, ARCHIVE_SHA256)',
        '    DATASET_ROOT, SOURCE_ZIP_SHA256 = stage_or_locate_archive8(DRIVE_DATASET_SOURCE, LOCAL_DATASET_DIR, ARCHIVE_SHA256)',
        "capture ZIP provenance")
    stage = replace_once(stage,
        '    print(json.dumps({\n        "dataset_root":',
        '    assert (\n'
        '        LOADED_DATA["manifest_sha256"] == "b386faefc3073a201a95501ee07cfdd5b3a0cfbe5c6467ad4ad36fe082c40a44"\n'
        '        or SOURCE_ZIP_SHA256 == "9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d"\n'
        '    ), "Nguồn dữ liệu không phải thư mục archive8 chuẩn hoặc ZIP đã dùng train PARSeq cũ"\n'
        '    assert LOADED_DATA["counts"]["train"] == 5211 and LOADED_DATA["counts"]["validation"] == 646, "Cohort OCR không khớp baseline"\n'
        '    assert LOADED_DATA["charset"] == rt.DEFAULT_CHARSET, "Alphabet OCR không khớp baseline"\n'
        '    print(json.dumps({\n        "dataset_root":', "dataset identity")
    nb.cells[10].source = stage
    nb.cells[9].source += ("\n\n**Gói ZIP PARSeq cũ:** `ocr_train_validation.zip` có SHA256 "
                           "`9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d`. "
                           "Manifest trong gói đóng riêng cho train/validation có thể khác checksum của "
                           "manifest ở thư mục archive8 gốc; notebook chấp nhận đúng ZIP đã khóa này.")

    zero = nb.cells[18].source
    zero = replace_once(zero, '    val_m2_records = CACHE_M2["splits"]["validation"]',
        '    val_m2_records = CACHE_M2["splits"]["validation"]\n'
        '    if len(val_m2_records) != 646 or len({r["image_id"] for r in val_m2_records}) != 646:\n'
        '        raise ValueError("M2 validation cohort phải đúng 646 ảnh duy nhất")', "M2 cohort")
    zero = replace_once(zero,
        '    for r in preds_m0:\n',
        '    m0_metrics = rt.compute_ocr_metrics(preds_m0)\n'
        '    if m0_metrics["exact_matches"] != 514 or abs(m0_metrics["cer"] - 0.0653) > 0.0002:\n'
        '        raise RuntimeError(f"M0 chưa tái lập baseline 514/646, CER≈6.53%: {m0_metrics}. Kiểm checkpoint/preprocessing trước khi so DBSCAN.")\n'
        '    print("[PASS] M0 tái lập baseline:", m0_metrics["exact_matches"], "/", m0_metrics["total_samples"], "CER", m0_metrics["cer"])\n'
        '    for r in preds_m0:\n', "M0 reproducibility gate")
    zero = replace_once(zero, 'Lỗi đảo dòng =', 'Nghi đảo dòng (heuristic) =', "row-pattern wording")
    nb.cells[18].source = zero

    train = nb.cells[20].source
    train = replace_once(train, 'from torch.utils.data import Dataset, DataLoader',
        'from torch.utils.data import Dataset, DataLoader\nimport time', "train time import")
    train = replace_once(train, 'loss = m2_model.training_step((images, list(labels)), steps)',
        'loss = parseq_training_loss(m2_model, images, list(labels))', "baseline loss")
    train = replace_once(train, '    history_rows = []',
        '    if best_ckpt_path.exists() or last_ckpt_path.exists():\n'
        '        raise FileExistsError("RUN_ID đã có checkpoint M2; chọn RUN_ID mới để tránh ghi đè")\n'
        '    history_rows = []', "checkpoint overwrite gate")
    train = replace_once(train, '        pct_start=min(0.15, WARMUP_EPOCHS / float(max(EPOCHS, 1))),',
        '        pct_start=min(0.15, WARMUP_EPOCHS / float(max(EPOCHS, 1))),\n        cycle_momentum=False,',
        "baseline scheduler")
    train = replace_once(train, '"state_dict": m2_model.state_dict(),',
        '"schema": "parseq-repack-checkpoint/1",\n            "state_dict": m2_model.state_dict(),', "new checkpoint schema")
    nb.cells[20].source = train
    nb.cells[0].source += ("\n\n**Lưu ý kiểm chứng:** trường `row_swap_errors` là mẫu chuỗi nghi đảo hàng "
                          "theo heuristic, không phải số lỗi đảo hàng có nhãn bố cục đã xác nhận. "
                          "M0 phải tái lập514/646 trước khi so sánh. Checkpoint M2 hiện lưu local trong phiên "
                          "và chỉ được đồng bộ Drive ở mục13; hãy chạy export sau train.")

    note = nbformat.v4.new_markdown_cell(
        "**Bản sửa 02/11/2026:** nạp checkpoint baseline qua `eval_state` và `strict=True`; "
        "dùng lại hình học RGB fit-pad64×192 của baseline; mã PARSeq pin theo commit đã train; "
        "dừng trước ablation nếu M0 không khớp514/646 và CER6,53%. "
        "Đã kiểm tĩnh/CPU, chưa chạy A100 hoặc nạp checkpoint Drive. "
        "Đường dẫn Drive trong mục1 phải được kiểm tra ở phiên Colab của bạn."
    )
    nb.cells.insert(1, note)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            cell.execution_count = None
            cell.outputs = []
    nb.metadata["ocr_repair"] = {"source": SOURCE.name, "date": "2026-11-02", "gpu_runs": 0}
    nbformat.validate(nb)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
