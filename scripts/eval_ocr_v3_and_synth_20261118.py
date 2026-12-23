# -*- coding: utf-8 -*-
"""Evaluate existing OCR checkpoints (F, M2, T1, T3) on out_20261118_v3 and synthetic-stress-20261118.

Strict compliance with AGENTS.md:
- Inference only; never touches locked main thesis test set (654 archive8 crops).
- Preprocessing comparison (raw_640x640 vs blind_ar_restore) runs ONLY on v3 split_vehicle == 'valid';
  one winner is locked before running split_vehicle == 'test' strictly ONCE.
- Writes ONLY to scripts/eval_ocr_v3_and_synth_20261118.py and artifacts/ocr-eval-20261118/.

Usage:
  D:\app\.venv-ocr\Scripts\python.exe -B scripts/eval_ocr_v3_and_synth_20261118.py --mode check
  D:\app\.venv-ocr\Scripts\python.exe -B scripts/eval_ocr_v3_and_synth_20261118.py --mode all
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import unicodedata

sys.dont_write_bytecode = True

APP_ROOT = Path(r"D:\app")
sys.path.insert(0, str(APP_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state  # noqa: E402
from core.image_ops import prepare_ocr_tensor  # noqa: E402
from core.ocr_repack import config_from_checkpoint, repack_rgb  # noqa: E402
from core.parseq_model import build_parseq_model  # noqa: E402
from core.tokenizer import PlateTokenizer  # noqa: E402
from vendor import ocr_dbscan_repack_runtime as rt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PLATE_OCR_IMG_ROOT = Path(r"C:\Users\PC\Downloads\plate-ocr.v1i.yolov11")
V3_DIR = REPO_ROOT / "char_yolo_to_text" / "out_20261118_v3"
V3_CLEAN_TSV = V3_DIR / "labels_vn_clean.tsv"
SYNTH_DIR = REPO_ROOT / "artifacts" / "synthetic-stress-20261118"
SYNTH_MANIFEST_TSV = SYNTH_DIR / "manifest.tsv"
HARD55_DIR = REPO_ROOT / "artifacts" / "ai-hard-find-20261116"
OUT_DIR = REPO_ROOT / "artifacts" / "ocr-eval-20261118"

DL_DIR = Path(r"C:\Users\PC\Downloads")
MODEL_SPECS = [
    {
        "name": "F",
        "role": "PARSeq-Ti + CC-DBSCAN repack (mô hình chính khóa luận / app)",
        "path": APP_ROOT / "models" / "ocr" / "best.pt",
        "sha256": "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea",
        "loader": "app",
    },
    {
        "name": "M2",
        "role": "PARSeq-Ti + CC-DBSCAN repack (baseline gom cụm M2)",
        "path": DL_DIR / "model detection best" / "best_m2_dbscan_parseq.pt",
        "sha256": "4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5",
        "loader": "app",
    },
    {
        "name": "T1",
        "role": "PARSeq-Ti fine-tune tilt3D T1 (seed 20261006, epoch 6)",
        "path": DL_DIR / "T1_best_tilt_candidate.pt",
        "sha256": "8ae9c3ff4bac17a592a1ce2ba42e22dd9ac39f18d393b6f4d84b070720ac3025",
        "loader": "tilt_ckpt",
    },
    {
        "name": "T3",
        "role": "PARSeq-Ti fine-tune tilt3D + extra T3 (seed 20261006, epoch 7)",
        "path": DL_DIR / "T3_best_tilt_candidate.pt",
        "sha256": "e11683268ef2502f820b3ffb6b9234a041c5d6b9b1d25eaa38fc9c45bee5e73e",
        "loader": "tilt_ckpt",
    },
]
MODEL_NAMES = [s["name"] for s in MODEL_SPECS]
BATCH_SIZE = 32


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_vn(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def norm_ascii(text: str) -> str:
    return norm_vn(text).replace("Đ", "D").replace("đ", "D")


def parse_flag(val: str | int | bool) -> int:
    s = str(val).strip().lower()
    if s in ("1", "true", "yes"):
        return 1
    if s in ("0", "false", "no", ""):
        return 0
    raise ValueError(f"Unexpected boolean/flag value: {val!r}")


def levenshtein_dp(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def edit_dist(gt: str, pred: str) -> int:
    d = rt.levenshtein_distance(gt, pred)
    assert d == levenshtein_dp(gt, pred), f"Levenshtein mismatch: {gt!r} vs {pred!r}"
    return int(d)


def detect_single_line_blind(bgr_640: np.ndarray, cfg: rt.RepackConfig) -> bool:
    """Blind (0-GT) 1-line vs 2-line detector for 640x640 stretched plate crops.

    Uses only image pixels: if either raw 640x640 or neutral 2:1 (320x160) CC-DBSCAN
    finds two valid rows, classify as 2-line; otherwise classify as 1-line iff the
    2:1 probe finds a single-row layout or tall characters (median h_norm >= 0.45).
    """
    _, r0 = rt.repack_plate_cc_dbscan(bgr_640, cfg)
    if r0.status == "repacked_two_row":
        return False
    probe = cv2.resize(bgr_640, (320, 160), interpolation=cv2.INTER_AREA)
    _, rp = rt.repack_plate_cc_dbscan(probe, cfg)
    if rp.status == "repacked_two_row":
        return False
    med_h = float(np.median([c.h_norm for c in rp.candidates])) if rp.candidates else 0.0
    return bool(rp.detected_layout == "single_row" or med_h >= 0.45)


def preprocess_plate(bgr: np.ndarray, preproc: str, cfg: rt.RepackConfig):
    """Apply optional blind aspect-ratio restoration followed by standard repack_rgb + prepare_ocr_tensor."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if preproc in ("raw_640x640", "native"):
        pass
    elif preproc == "blind_ar_restore":
        is_1line = detect_single_line_blind(bgr, cfg)
        target_wh = (240, 56) if is_1line else (190, 140)
        rgb = cv2.resize(rgb, target_wh, interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(f"Unknown preproc: {preproc!r}")
    in_h, in_w = rgb.shape[:2]
    proc_rgb, repack_res = repack_rgb(rgb, cfg)
    tensor = prepare_ocr_tensor(proc_rgb)
    return tensor, in_w, in_h, repack_res.status, repack_res.reason


def load_models_and_cfg():
    torch.set_num_threads(4)
    tokenizer = PlateTokenizer()
    meta_f, _ = inspect_checkpoint_state(MODEL_SPECS[0]["path"], "ocr")
    cfg = config_from_checkpoint(meta_f["repack_config"])
    inf = meta_f.get("inference_config", {"decode_ar": True, "refine_iters": 1})

    models = {}
    for spec in MODEL_SPECS:
        p = spec["path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        got_sha = sha256_file(p)
        if got_sha != spec["sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {spec['name']}: got {got_sha}, expected {spec['sha256']}")
        if spec["loader"] == "app":
            meta, state = inspect_checkpoint_state(p, "ocr")
            assert config_from_checkpoint(meta["repack_config"]) == cfg
            sd = unwrap_ocr_state(state)
        else:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            assert ck["arm"] == spec["name"]
            assert config_from_checkpoint(ck["repack_config"]) == cfg
            sd = unwrap_ocr_state(ck["state_dict"])
        m = build_parseq_model()
        m.load_state_dict(sd, strict=True)
        m.decode_ar = bool(inf["decode_ar"])
        m.refine_iters = int(inf["refine_iters"])
        models[spec["name"]] = m.float().eval()
    return models, tokenizer, cfg


def infer_dataset(items: list[dict], preproc: str, models: dict, tokenizer: PlateTokenizer, cfg: rt.RepackConfig, label: str) -> list[dict]:
    out_rows = []
    t0 = time.perf_counter()
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        tensors, metas = [], []
        for it in batch:
            bgr = cv2.imread(str(it["img_path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to decode image: {it['img_path']}")
            tensor, in_w, in_h, st, why = preprocess_plate(bgr, preproc, cfg)
            tensors.append(tensor)
            metas.append((in_w, in_h, st, why))
        batch_tensor = torch.from_numpy(np.stack(tensors))
        model_preds = {}
        with torch.inference_mode():
            for mname, model in models.items():
                preds, _ = tokenizer.decode(model(tokenizer, batch_tensor).softmax(-1))
                assert len(preds) == len(batch)
                model_preds[mname] = preds

        for idx, it in enumerate(batch):
            in_w, in_h, st, why = metas[idx]
            gt_vn = norm_vn(it["gt_vn"])
            gt_ascii = norm_ascii(it["gt_ascii"])
            assert gt_ascii == norm_ascii(gt_vn), f"GT vn/ascii mismatch: {gt_vn!r} vs {gt_ascii!r}"
            rec = dict(it["base_fields"])
            rec.update({
                "gt_vn": gt_vn,
                "gt_ascii": gt_ascii,
                "gt_len_vn": len(gt_vn),
                "gt_len_ascii": len(gt_ascii),
                "preproc": preproc,
                "input_w": in_w,
                "input_h": in_h,
                "repack_status": st,
                "repack_reason": why,
            })
            for mname in MODEL_NAMES:
                p_vn = norm_vn(model_preds[mname][idx])
                p_ascii = norm_ascii(p_vn)
                rec[f"{mname}_pred_vn"] = p_vn
                rec[f"{mname}_pred_ascii"] = p_ascii
                rec[f"{mname}_exact_vn"] = int(p_vn == gt_vn)
                rec[f"{mname}_edit_vn"] = edit_dist(gt_vn, p_vn)
                rec[f"{mname}_exact_ascii"] = int(p_ascii == gt_ascii)
                rec[f"{mname}_edit_ascii"] = edit_dist(gt_ascii, p_ascii)
            out_rows.append(rec)

        done = start + len(batch)
        if done % 128 == 0 or done == len(items):
            elapsed = time.perf_counter() - t0
            print(f"  [{label}] {done}/{len(items)} ({elapsed:.1f}s)", flush=True)
    return out_rows


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fieldnames:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_tsv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def compute_subset_metrics(rows: list[dict], model_name: str) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n_samples": 0,
            "exact_vn": 0,
            "acc_vn": "",
            "acc_vn_pct": "",
            "edit_vn": 0,
            "gt_chars_vn": 0,
            "cer_vn": "",
            "cer_vn_pct": "",
            "exact_ascii": 0,
            "acc_ascii": "",
            "acc_ascii_pct": "",
            "edit_ascii": 0,
            "gt_chars_ascii": 0,
            "cer_ascii": "",
            "cer_ascii_pct": "",
        }
    exact_vn = 0
    edit_vn = 0
    chars_vn = 0
    exact_ascii = 0
    edit_ascii = 0
    chars_ascii = 0
    for r in rows:
        gt_vn = r["gt_vn"]
        gt_ascii = r["gt_ascii"]
        p_vn = r[f"{model_name}_pred_vn"]
        p_ascii = r[f"{model_name}_pred_ascii"]
        ex_v = int(p_vn == gt_vn)
        ed_v = edit_dist(gt_vn, p_vn)
        ex_a = int(p_ascii == gt_ascii)
        ed_a = edit_dist(gt_ascii, p_ascii)
        assert ex_v == int(r[f"{model_name}_exact_vn"])
        assert ed_v == int(r[f"{model_name}_edit_vn"])
        assert ex_a == int(r[f"{model_name}_exact_ascii"])
        assert ed_a == int(r[f"{model_name}_edit_ascii"])
        assert len(gt_vn) == int(r["gt_len_vn"])
        assert len(gt_ascii) == int(r["gt_len_ascii"])
        exact_vn += ex_v
        edit_vn += ed_v
        chars_vn += len(gt_vn)
        exact_ascii += ex_a
        edit_ascii += ed_a
        chars_ascii += len(gt_ascii)

    acc_vn = exact_vn / n
    cer_vn = edit_vn / chars_vn
    acc_ascii = exact_ascii / n
    cer_ascii = edit_ascii / chars_ascii
    return {
        "n_samples": n,
        "exact_vn": exact_vn,
        "acc_vn": f"{acc_vn:.6f}",
        "acc_vn_pct": f"{acc_vn * 100.0:.2f}",
        "edit_vn": edit_vn,
        "gt_chars_vn": chars_vn,
        "cer_vn": f"{cer_vn:.6f}",
        "cer_vn_pct": f"{cer_vn * 100.0:.2f}",
        "exact_ascii": exact_ascii,
        "acc_ascii": f"{acc_ascii:.6f}",
        "acc_ascii_pct": f"{acc_ascii * 100.0:.2f}",
        "edit_ascii": edit_ascii,
        "gt_chars_ascii": chars_ascii,
        "cer_ascii": f"{cer_ascii:.6f}",
        "cer_ascii_pct": f"{cer_ascii * 100.0:.2f}",
    }


def load_v3_split_items(split_name: str) -> list[dict]:
    if not V3_CLEAN_TSV.is_file():
        raise FileNotFoundError(f"Missing {V3_CLEAN_TSV}")
    rows = read_tsv(V3_CLEAN_TSV)
    split_goc_col = "split_gốc" if (rows and "split_gốc" in rows[0]) else "split_goc"
    items = []
    for r in rows:
        if r["split_vehicle"].strip() != split_name:
            continue
        rel_img = r["image"].strip()
        img_path = PLATE_OCR_IMG_ROOT / rel_img
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing plate-ocr image: {img_path}")
        items.append({
            "img_path": img_path,
            "gt_vn": r["text_vn"],
            "gt_ascii": r["text_ascii"],
            "base_fields": {
                "image": rel_img,
                "split_goc": r[split_goc_col].strip(),
                "split_vehicle": r["split_vehicle"].strip(),
                "vehicle_group_id": r["vehicle_group_id"].strip(),
                "n_lines": int(r["n_lines"]),
                "has_eth": parse_flag(r["has_eth"]),
                "out_of_classmap": parse_flag(r["out_of_classmap"]),
                "source": r["source"].strip(),
                "human_confirmed": r["human_confirmed"].strip(),
            },
        })
    return items


def run_v3_eval(models: dict, tokenizer: PlateTokenizer, cfg: rt.RepackConfig) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid_items = load_v3_split_items("valid")
    test_items = load_v3_split_items("test")
    print(f"Loaded out_20261118_v3: valid={len(valid_items)}, test={len(test_items)}", flush=True)

    val_raw_path = OUT_DIR / "predictions_v3_valid_raw640.tsv"
    val_ar_path = OUT_DIR / "predictions_v3_valid_ar_restore.tsv"

    print("1) Evaluating v3 split_vehicle=='valid' with raw_640x640...", flush=True)
    rows_raw = infer_dataset(valid_items, "raw_640x640", models, tokenizer, cfg, "v3-valid-raw640")
    write_tsv(val_raw_path, rows_raw)

    print("2) Evaluating v3 split_vehicle=='valid' with blind_ar_restore...", flush=True)
    rows_ar = infer_dataset(valid_items, "blind_ar_restore", models, tokenizer, cfg, "v3-valid-ar")
    write_tsv(val_ar_path, rows_ar)

    m_raw = compute_subset_metrics(rows_raw, "F")
    m_ar = compute_subset_metrics(rows_ar, "F")
    key_raw = (float(m_raw["cer_vn"]), -int(m_raw["exact_vn"]))
    key_ar = (float(m_ar["cer_vn"]), -int(m_ar["exact_vn"]))
    chosen_preproc = "blind_ar_restore" if key_ar < key_raw else "raw_640x640"
    print(
        f"Validation F comparison -> raw_640x640: exact={m_raw['exact_vn']}/{m_raw['n_samples']} CER={m_raw['cer_vn_pct']}% | "
        f"blind_ar_restore: exact={m_ar['exact_vn']}/{m_ar['n_samples']} CER={m_ar['cer_vn_pct']}% => CHOSEN: {chosen_preproc}",
        flush=True,
    )

    lock_receipt_path = OUT_DIR / "v3_test_lock_receipt.json"
    test_pred_path = OUT_DIR / "predictions_v3_test_locked.tsv"
    v3_sha = sha256_file(V3_CLEAN_TSV)

    if test_pred_path.is_file():
        receipt = json.loads(lock_receipt_path.read_text(encoding="utf-8"))
        if receipt.get("v3_labels_sha256") == v3_sha and receipt.get("chosen_preproc") == chosen_preproc:
            print("3) v3 split_vehicle=='test' already evaluated ONCE and locked; skipping re-run.", flush=True)
            return
        raise RuntimeError(
            "TEST_ALREADY_LOCKED_WITH_DIFFERENT_STATE: Refusing to re-run test split automatically."
        )

    receipt = {
        "locked_at": utc_now(),
        "v3_labels_path": str(V3_CLEAN_TSV),
        "v3_labels_sha256": v3_sha,
        "valid_samples": len(valid_items),
        "test_samples": len(test_items),
        "selection_rule": "Lowest CER_vn of primary model F on split_vehicle=='valid' (tie-break: highest exact_vn)",
        "valid_F_raw_640x640": m_raw,
        "valid_F_blind_ar_restore": m_ar,
        "chosen_preproc": chosen_preproc,
    }
    lock_receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"3) Running v3 split_vehicle=='test' ONCE with locked preproc={chosen_preproc}...", flush=True)
    rows_test = infer_dataset(test_items, chosen_preproc, models, tokenizer, cfg, "v3-test-locked")
    write_tsv(test_pred_path, rows_test)


def resolve_synth_image(rel_path: str) -> Path:
    p1 = SYNTH_DIR / rel_path
    if p1.is_file():
        return p1
    p2 = SYNTH_DIR / "images" / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Missing synthetic image for rel_path={rel_path!r}")


def run_synth_eval(models: dict, tokenizer: PlateTokenizer, cfg: rt.RepackConfig) -> None:
    if not SYNTH_MANIFEST_TSV.is_file():
        raise FileNotFoundError(f"Missing {SYNTH_MANIFEST_TSV}")
    rows = read_tsv(SYNTH_MANIFEST_TSV)
    assert len(rows) == 600, f"Expected 600 synthetic rows, got {len(rows)}"
    items = []
    for r in rows:
        img_path = resolve_synth_image(r["rel_path"].strip())
        items.append({
            "img_path": img_path,
            "gt_vn": r["text_vn"],
            "gt_ascii": r["text_ascii"],
            "base_fields": {
                "sample_id": r["sample_id"].strip(),
                "tier": r["tier"].strip(),
                "rel_path": r["rel_path"].strip(),
                "src_image": r["src_image"].strip(),
                "split_vehicle": r["split_vehicle"].strip(),
                "vehicle_group_id": r["vehicle_group_id"].strip(),
                "n_lines": int(r["n_lines"]),
                "has_eth": parse_flag(r["has_eth"]),
                "out_of_classmap": parse_flag(r["out_of_classmap"]),
                "width_px": int(r["width_px"]),
                "height_px": int(r["height_px"]),
            },
        })
    print(f"Evaluating synthetic-stress-20261118 ({len(items)} images)...", flush=True)
    pred_rows = infer_dataset(items, "native", models, tokenizer, cfg, "synthetic-stress")
    for r in pred_rows:
        assert int(r["input_w"]) == int(r["width_px"]), f"Width mismatch on {r['sample_id']}: {r['input_w']} != {r['width_px']}"
        assert int(r["input_h"]) == int(r["height_px"]), f"Height mismatch on {r['sample_id']}: {r['input_h']} != {r['height_px']}"
    write_tsv(OUT_DIR / "predictions_synthetic_stress.tsv", pred_rows)


def compute_confirmed55_reference() -> dict:
    """Read-only summary of 16/11 results on 55 human-confirmed hard crops for side-by-side comparison."""
    vis_rows = {
        r["file"].strip(): r
        for r in csv.DictReader((HARD55_DIR / "labels_plate_visible.csv").open("r", encoding="utf-8-sig"))
    }
    pred_rows = list(
        csv.DictReader((HARD55_DIR / "F_T1_T3_on_confirmed55.csv").open("r", encoding="utf-8-sig"))
    )
    assert len(pred_rows) == 55

    def compat(gt: str, pred: str) -> bool:
        return len(gt) == len(pred) and all(c == "?" or c == d for c, d in zip(gt, pred))

    merged = []
    for r in pred_rows:
        meta = vis_rows[r["file"].strip()]
        tags = {t.strip() for t in meta["hard_type"].split(";") if t.strip()}
        gt = r["gt"].strip()
        item = {
            "file": r["file"].strip(),
            "gt": gt,
            "has_q": "?" in gt,
            "w": int(r["w"]),
            "rows": int(meta["rows"]),
            "status": r["status"].strip(),
            "tags": tags,
        }
        for m in ("F", "T1", "T3"):
            p = r[m].strip()
            ok = int(p == gt or compat(gt, p))
            assert ok == int(r[f"{m}_ok"])
            item[m] = p
            item[f"{m}_compat_ok"] = ok
            item[f"{m}_exact_ok"] = int((not item["has_q"]) and p == gt)
            item[f"{m}_edit"] = edit_dist(gt, p) if not item["has_q"] else None
        merged.append(item)

    full32 = [x for x in merged if not x["has_q"]]
    assert len(full32) == 32
    summary = {"all55": {}, "full32": {}, "by_hard_type_all55": {}, "by_hard_type_full32": {}, "by_width_all55": {}}
    for m in ("F", "T1", "T3"):
        c_ok = sum(x[f"{m}_compat_ok"] for x in merged)
        f_ok = sum(x[f"{m}_exact_ok"] for x in full32)
        f_ed = sum(x[f"{m}_edit"] for x in full32)
        f_ch = sum(len(x["gt"]) for x in full32)
        summary["all55"][m] = {
            "n": 55,
            "compat_ok": c_ok,
            "compat_acc_pct": round(c_ok / 55 * 100.0, 2),
        }
        summary["full32"][m] = {
            "n": 32,
            "exact_ok": f_ok,
            "exact_acc_pct": round(f_ok / 32 * 100.0, 2),
            "edit": f_ed,
            "gt_chars": f_ch,
            "cer_pct": round(f_ed / f_ch * 100.0, 2),
        }

    for tag in ("small", "tilt", "blur_lowlight", "weather_dirt"):
        sub55 = [x for x in merged if tag in x["tags"]]
        sub32 = [x for x in full32 if tag in x["tags"]]
        summary["by_hard_type_all55"][tag] = {
            "n": len(sub55),
            **{
                m: {
                    "compat_ok": sum(x[f"{m}_compat_ok"] for x in sub55),
                    "compat_acc_pct": round(sum(x[f"{m}_compat_ok"] for x in sub55) / len(sub55) * 100.0, 2) if sub55 else 0.0,
                }
                for m in ("F", "T1", "T3")
            },
        }
        ch32 = sum(len(x["gt"]) for x in sub32)
        summary["by_hard_type_full32"][tag] = {
            "n": len(sub32),
            "gt_chars": ch32,
            **{
                m: {
                    "exact_ok": sum(x[f"{m}_exact_ok"] for x in sub32),
                    "exact_acc_pct": round(sum(x[f"{m}_exact_ok"] for x in sub32) / len(sub32) * 100.0, 2) if sub32 else 0.0,
                    "edit": sum(x[f"{m}_edit"] for x in sub32),
                    "cer_pct": round(sum(x[f"{m}_edit"] for x in sub32) / ch32 * 100.0, 2) if ch32 else 0.0,
                }
                for m in ("F", "T1", "T3")
            },
        }

    for wtag, lo, hi in (("w<30", 0, 30), ("w30-44", 30, 45), ("w>=45", 45, 9999)):
        sub = [x for x in merged if lo <= x["w"] < hi]
        summary["by_width_all55"][wtag] = {
            "n": len(sub),
            **{
                m: {
                    "compat_ok": sum(x[f"{m}_compat_ok"] for x in sub),
                    "compat_acc_pct": round(sum(x[f"{m}_compat_ok"] for x in sub) / len(sub) * 100.0, 2) if sub else 0.0,
                }
                for m in ("F", "T1", "T3")
            },
        }
    return summary


def build_metrics_summary() -> tuple[list[dict], dict]:
    summary_rows: list[dict] = []

    def add_group(source_file: str, dataset: str, split_or_tier: str, preproc: str, subgroup: str, rows: list[dict]):
        for mname in MODEL_NAMES:
            met = compute_subset_metrics(rows, mname)
            summary_rows.append({
                "source_file": source_file,
                "dataset": dataset,
                "split_or_tier": split_or_tier,
                "preproc": preproc,
                "subgroup": subgroup,
                "model": mname,
                **met,
            })

    v3_files = [
        ("predictions_v3_valid_raw640.tsv", "out_20261118_v3", "valid", "raw_640x640"),
        ("predictions_v3_valid_ar_restore.tsv", "out_20261118_v3", "valid", "blind_ar_restore"),
        ("predictions_v3_test_locked.tsv", "out_20261118_v3", "test", None),
    ]
    for fname, ds, sp, pp in v3_files:
        fpath = OUT_DIR / fname
        if not fpath.is_file():
            continue
        rows = read_tsv(fpath)
        actual_pp = pp or (rows[0]["preproc"] if rows else "")
        subgroups = [
            ("all", rows),
            ("n_lines=1", [r for r in rows if int(r["n_lines"]) == 1]),
            ("n_lines=2", [r for r in rows if int(r["n_lines"]) == 2]),
            ("has_eth=1", [r for r in rows if int(r["has_eth"]) == 1]),
            ("has_eth=0", [r for r in rows if int(r["has_eth"]) == 0]),
            ("out_of_classmap=1", [r for r in rows if int(r["out_of_classmap"]) == 1]),
            ("out_of_classmap=0", [r for r in rows if int(r["out_of_classmap"]) == 0]),
            ("repack=repacked_two_row", [r for r in rows if r["repack_status"] == "repacked_two_row"]),
            ("repack=fallback_original", [r for r in rows if r["repack_status"] == "fallback_original"]),
        ]
        for sg_name, sg_rows in subgroups:
            add_group(fname, ds, sp, actual_pp, sg_name, sg_rows)

    synth_path = OUT_DIR / "predictions_synthetic_stress.tsv"
    if synth_path.is_file():
        srows = read_tsv(synth_path)
        add_group("predictions_synthetic_stress.tsv", "synthetic-stress-20261118", "all_600", "native", "all", srows)
        tiers = sorted({r["tier"] for r in srows})
        for tier in tiers:
            trows = [r for r in srows if r["tier"] == tier]
            for sg_name, sg_rows in [
                ("all", trows),
                ("n_lines=1", [r for r in trows if int(r["n_lines"]) == 1]),
                ("n_lines=2", [r for r in trows if int(r["n_lines"]) == 2]),
                ("has_eth=1", [r for r in trows if int(r["has_eth"]) == 1]),
                ("out_of_classmap=1", [r for r in trows if int(r["out_of_classmap"]) == 1]),
                ("repack=repacked_two_row", [r for r in trows if r["repack_status"] == "repacked_two_row"]),
                ("repack=fallback_original", [r for r in trows if r["repack_status"] == "fallback_original"]),
            ]:
                add_group("predictions_synthetic_stress.tsv", "synthetic-stress-20261118", tier, "native", sg_name, sg_rows)

    out_summary_path = OUT_DIR / "metrics_summary.tsv"
    write_tsv(out_summary_path, summary_rows)

    # Independent read-back verification against prediction TSVs on disk
    reloaded = read_tsv(out_summary_path)
    assert len(reloaded) == len(summary_rows)
    for orig, disk in zip(summary_rows, reloaded):
        for k, v in orig.items():
            assert str(v) == disk[k], f"Summary serialization drift on {k}: {v!r} vs {disk[k]!r}"

    ref55 = compute_confirmed55_reference()
    meta_out = {
        "verified_at": utc_now(),
        "models": [{k: str(v) for k, v in s.items()} for s in MODEL_SPECS],
        "summary_rows_count": len(summary_rows),
        "confirmed55_reference": ref55,
    }
    (OUT_DIR / "confirmed55_reference.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_rows, ref55


def run_self_checks() -> None:
    assert edit_dist("29MĐ112345", "29MD112345") == 1
    assert edit_dist(norm_ascii("29MĐ112345"), norm_ascii("29MD112345")) == 0
    assert edit_dist("51F81506", "51F81506") == 0
    assert edit_dist("60R816455", "60B816455") == 1
    for spec in MODEL_SPECS:
        assert spec["path"].is_file(), f"Missing checkpoint {spec['path']}"
        assert sha256_file(spec["path"]) == spec["sha256"], f"SHA mismatch {spec['name']}"
    ref55 = compute_confirmed55_reference()
    assert ref55["all55"]["F"]["compat_ok"] == 17
    assert ref55["all55"]["T1"]["compat_ok"] == 18
    assert ref55["all55"]["T3"]["compat_ok"] == 17
    assert ref55["full32"]["F"]["exact_ok"] == 12 and ref55["full32"]["F"]["edit"] == 61
    assert ref55["full32"]["T1"]["exact_ok"] == 13 and ref55["full32"]["T1"]["edit"] == 54
    assert ref55["full32"]["T3"]["exact_ok"] == 13 and ref55["full32"]["T3"]["edit"] == 52
    print("SELF-CHECK PASSED: Levenshtein, Đ/D normalization, 4 checkpoints SHA256, and confirmed55 reference verified.", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("check", "v3", "synth", "summarize", "all"), default="all")
    args = ap.parse_args(argv)

    if args.mode == "check":
        run_self_checks()
        return 0

    run_self_checks()
    if args.mode in ("v3", "synth", "all"):
        models, tokenizer, cfg = load_models_and_cfg()
        if args.mode in ("v3", "all"):
            run_v3_eval(models, tokenizer, cfg)
        if args.mode in ("synth", "all"):
            run_synth_eval(models, tokenizer, cfg)

    if args.mode in ("summarize", "v3", "synth", "all"):
        rows, _ = build_metrics_summary()
        print(f"Wrote and verified metrics_summary.tsv ({len(rows)} rows).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
