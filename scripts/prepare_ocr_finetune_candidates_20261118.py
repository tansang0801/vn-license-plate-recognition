# -*- coding: utf-8 -*-
"""Step 1 (2026-11-18): De-leak OCR fine-tune train candidates, filter licenses, restore aspect ratio,
and run F + M2 inference ONLY to surface candidate Roboflow box-label typos & D/Đ checks for @visual-auditor.

Strict compliance with AGENTS.md:
- Read-only on archive8 (manifest + image bytes for hashes ONLY; NO model inference on archive8 test!),
  out_20261118_v3, ai-collected-filtered-20261115, ai-hard-find-20261116, val-hard-20261115,
  val-street-20261115, synthetic-stress-20261118.
- Never auto-replaces GT with model predictions and never drops hard samples just because models miss them.
- Writes ONLY to scripts/prepare_ocr_finetune_candidates_20261118.py and artifacts/ocr-finetune-candidates-20261118/
  (excluding visual_audit/, which belongs to @visual-auditor).

Usage:
  D:\app\.venv-ocr\Scripts\python.exe -B scripts/prepare_ocr_finetune_candidates_20261118.py
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import unicodedata

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(r"D:\app")
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(REPO_ROOT / "char_yolo_to_text" / "work_v3" / "build"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import torch  # noqa: E402

from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state  # noqa: E402
from core.image_ops import prepare_ocr_tensor  # noqa: E402
from core.ocr_repack import config_from_checkpoint, repack_rgb  # noqa: E402
from core.parseq_model import build_parseq_model  # noqa: E402
from core.tokenizer import PlateTokenizer  # noqa: E402
from plate_text_norm import (  # noqa: E402
    PARSEQ_ARCHIVE8_CHARSET,
    has_eth_char,
    is_in_parseq_charset,
    is_out_of_yolo30_classmap,
    normalize_plate,
)

ARCHIVE8_ROOT = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
PLATE_OCR_ROOT = Path(r"C:\Users\PC\Downloads\plate-ocr.v1i.yolov11")
V3_DIR = REPO_ROOT / "char_yolo_to_text" / "out_20261118_v3"
AI_COLLECTED_DIR = REPO_ROOT / "artifacts" / "ai-collected-filtered-20261115"
AI_HARD_DIR = REPO_ROOT / "artifacts" / "ai-hard-find-20261116"
VAL_HARD_DIR = REPO_ROOT / "artifacts" / "val-hard-20261115"
VAL_STREET_DIR = REPO_ROOT / "artifacts" / "val-street-20261115"
SYNTH_DIR = REPO_ROOT / "artifacts" / "synthetic-stress-20261118"

OUT_DIR = REPO_ROOT / "artifacts" / "ocr-finetune-candidates-20261118"
STAGED_IMG_DIR = OUT_DIR / "staged_images"
GRIDS_DIR = OUT_DIR / "grids"
CROPS_DIR = OUT_DIR / "crops"

DL_DIR = Path(r"C:\Users\PC\Downloads")
MODEL_SPECS = [
    {
        "name": "F",
        "path": APP_ROOT / "models" / "ocr" / "best.pt",
        "sha256": "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea",
    },
    {
        "name": "M2",
        "path": DL_DIR / "model detection best" / "best_m2_dbscan_parseq.pt",
        "sha256": "4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5",
    },
]
BATCH_SIZE = 32
DHASH_THRESHOLD = 6

ALLOWED_OPEN_LICENSES = {
    "MIT",
    "Apache-2.0",
    "Apache 2.0",
    "CC0: Public Domain",
    "Public domain",
    "CC BY 2.0",
    "CC BY 3.0",
    "CC BY 4.0",
    "CC BY-SA 2.0",
    "CC BY-SA 3.0",
    "CC BY-SA 4.0",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_sha256_rgb(rgb: np.ndarray) -> str:
    h, w = rgb.shape[:2]
    header = f"{w}x{h}:RGB:".encode("ascii")
    return hashlib.sha256(header + np.ascontiguousarray(rgb).tobytes()).hexdigest()


def compute_dhashes_gray(gray: np.ndarray) -> dict[str, int]:
    """Compute 8x8 64-bit dHash across 4 common resize kernels so no verifier kernel disagrees."""
    s_area = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    s_lin = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_LINEAR)
    pil_g = Image.fromarray(gray)
    s_lanc = np.asarray(pil_g.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.uint8)
    s_bil = np.asarray(pil_g.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)

    def _pack(arr9x8: np.ndarray) -> int:
        bits = (arr9x8[:, 1:] > arr9x8[:, :-1]).ravel()
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return val

    return {
        "cv2_area": _pack(s_area),
        "cv2_linear": _pack(s_lin),
        "pil_lanczos": _pack(s_lanc),
        "pil_bilinear": _pack(s_bil),
    }


def fingerprint_image_file(path: Path) -> dict:
    raw_bytes = path.read_bytes()
    f_sha = sha256_bytes(raw_bytes)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot decode image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        "file_sha256": f_sha,
        "pixel_sha256": pixel_sha256_rgb(rgb),
        "dhashes": compute_dhashes_gray(gray),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }


def fingerprint_bgr(bgr: np.ndarray, png_bytes: bytes | None = None) -> dict:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        "file_sha256": sha256_bytes(png_bytes) if png_bytes is not None else "",
        "pixel_sha256": pixel_sha256_rgb(rgb),
        "dhashes": compute_dhashes_gray(gray),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }


def clean_loose_text(raw: str) -> tuple[str, str]:
    """Return (norm_vn, norm_ascii) keeping [0-9A-ZĐ], or ('', '') if empty/wildcard."""
    if not raw or "?" in raw:
        return "", ""
    s = unicodedata.normalize("NFC", raw).strip().upper()
    s = s.replace("\u00d0", "Đ").replace("đ", "Đ")
    vn = "".join(ch for ch in s if ("0" <= ch <= "9") or ("A" <= ch <= "Z") or ch == "Đ")
    if not vn:
        return "", ""
    return vn, vn.replace("Đ", "D")


class ForbiddenRegistry:
    """Holds all strings, wildcard patterns, SHA-256s, and 64-bit dHash arrays for fast vectorized checks."""

    def __init__(self) -> None:
        self.text_vn_to_sources: dict[str, set[str]] = defaultdict(set)
        self.text_ascii_to_sources: dict[str, set[str]] = defaultdict(set)
        self.wildcard_patterns: list[tuple[re.Pattern, str, str]] = []
        self.file_sha_to_sources: dict[str, set[str]] = defaultdict(set)
        self.pixel_sha_to_sources: dict[str, set[str]] = defaultdict(set)
        self._dhash_lists: dict[str, list[int]] = defaultdict(list)
        self._dhash_tags: list[str] = []
        self.dhash_arrays: dict[str, np.ndarray] = {}
        self.source_counts: Counter = Counter()

    def add_text(self, raw_text: str, source_tag: str) -> None:
        if not raw_text:
            return
        s = unicodedata.normalize("NFC", raw_text).strip().upper().replace("\u00d0", "Đ")
        cleaned = "".join(ch for ch in s if ch.isalnum() or ch in ("Đ", "?"))
        if not cleaned:
            return
        if "?" in cleaned:
            known = sum(1 for ch in cleaned if ch != "?")
            if known >= 5:
                pat_ascii = "^" + "".join("." if ch == "?" else re.escape(ch.replace("Đ", "D")) for ch in cleaned) + "$"
                self.wildcard_patterns.append((re.compile(pat_ascii), cleaned, source_tag))
            return
        vn, asc = clean_loose_text(cleaned)
        if vn:
            self.text_vn_to_sources[vn].add(source_tag)
            self.text_ascii_to_sources[asc].add(source_tag)

    def add_fingerprint(self, fp: dict, source_tag: str) -> None:
        if fp.get("file_sha256"):
            self.file_sha_to_sources[fp["file_sha256"]].add(source_tag)
        if fp.get("pixel_sha256"):
            self.pixel_sha_to_sources[fp["pixel_sha256"]].add(source_tag)
        for k, v in fp["dhashes"].items():
            self._dhash_lists[k].append(v)
        self._dhash_tags.append(source_tag)
        self.source_counts[source_tag] += 1

    def finalize(self) -> None:
        for k, lst in self._dhash_lists.items():
            self.dhash_arrays[k] = np.asarray(lst, dtype=np.uint64)

    def check_candidate(
        self,
        text_vn: str,
        text_ascii: str,
        fps: list[dict],
        *,
        allowed_source_prefixes: tuple[str, ...] = (),
    ) -> list[str]:
        """Return list of leak reasons (empty list == 100% clean)."""
        reasons: list[str] = []

        def _filter_tags(tags: set[str]) -> list[str]:
            if not allowed_source_prefixes:
                return sorted(tags)
            return sorted(t for t in tags if not t.startswith(allowed_source_prefixes))

        ov_vn = _filter_tags(self.text_vn_to_sources.get(text_vn, set()))
        if ov_vn:
            reasons.append(f"text_vn_overlap:{','.join(ov_vn)}")

        ov_asc = _filter_tags(self.text_ascii_to_sources.get(text_ascii, set()))
        if ov_asc and not ov_vn:
            reasons.append(f"text_ascii_overlap:{','.join(ov_asc)}")

        for pat, raw_pat, stag in self.wildcard_patterns:
            if allowed_source_prefixes and stag.startswith(allowed_source_prefixes):
                continue
            if pat.match(text_ascii):
                reasons.append(f"wildcard_text_overlap:{stag}:{raw_pat}")

        for fp_idx, fp in enumerate(fps):
            f_sha = fp.get("file_sha256", "")
            if f_sha:
                ov_f = _filter_tags(self.file_sha_to_sources.get(f_sha, set()))
                if ov_f:
                    reasons.append(f"file_sha256_overlap(fp{fp_idx}):{','.join(ov_f)}")
            p_sha = fp.get("pixel_sha256", "")
            if p_sha:
                ov_p = _filter_tags(self.pixel_sha_to_sources.get(p_sha, set()))
                if ov_p:
                    reasons.append(f"pixel_sha256_overlap(fp{fp_idx}):{','.join(ov_p)}")

            # Vectorized 64-bit Hamming distance across all 4 dHash kernels
            matched_dhash_tags: set[str] = set()
            min_hd_seen = 99
            for k, arr in self.dhash_arrays.items():
                if arr.size == 0:
                    continue
                xor = np.bitwise_xor(arr, np.uint64(fp["dhashes"][k]))
                # Popcount on uint64 via view as uint8 lookup
                bytes_view = xor.view(np.uint8).reshape(-1, 8)
                hd = _POPCOUNT_LUT[bytes_view].sum(axis=1)
                hits = np.where(hd <= DHASH_THRESHOLD)[0]
                for hi in hits.tolist():
                    stag = self._dhash_tags[hi]
                    if allowed_source_prefixes and stag.startswith(allowed_source_prefixes):
                        continue
                    matched_dhash_tags.add(stag)
                    if int(hd[hi]) < min_hd_seen:
                        min_hd_seen = int(hd[hi])
            if matched_dhash_tags:
                reasons.append(f"dhash_le{DHASH_THRESHOLD}(min_hd={min_hd_seen},fp{fp_idx}):{','.join(sorted(matched_dhash_tags))}")

        return reasons


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def build_forbidden_registry() -> ForbiddenRegistry:
    t0 = time.perf_counter()
    reg = ForbiddenRegistry()

    # 1. archive8 (10,763 rows across train + validation + test, cropped + generated)
    print("[1/6] Indexing archive8 (manifest + 10,763 images, read-only)...", flush=True)
    with (ARCHIVE8_ROOT / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        a8_rows = [r for r in csv.DictReader(fh) if r["status"] == "exported"]
    assert len(a8_rows) == 10763, f"Expected 10763 archive8 rows, got {len(a8_rows)}"
    for r in a8_rows:
        tag = f"archive8_{r['split']}"
        reg.add_text(r["text"], tag)
        img_p = ARCHIVE8_ROOT / r["export_relative_path"]
        fp = fingerprint_image_file(img_p)
        # Also register manifest's recorded hashes
        reg.file_sha_to_sources[r["image_sha256"]].add(tag)
        reg.pixel_sha_to_sources[r["pixel_sha256"]].add(tag)
        reg.add_fingerprint(fp, tag)

    # 2. artifacts/ai-hard-find-20261116 (300 images + labels.csv + labels_plate_visible.csv)
    print("[2/6] Indexing ai-hard-find-20261116 (300 images + confirmed55)...", flush=True)
    confirmed55_files: set[str] = set()
    with (AI_HARD_DIR / "labels_plate_visible.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            confirmed55_files.add(r["file"].strip())
            reg.add_text(r["text"], "confirmed55")
    assert len(confirmed55_files) == 55

    with (AI_HARD_DIR / "labels.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        hard_rows = list(csv.DictReader(fh))
    assert len(hard_rows) == 300
    for r in hard_rows:
        fn = r["file"].strip()
        tag = "confirmed55" if fn in confirmed55_files else "ai_hard_300"
        reg.add_text(r["text"], tag)
        fp = fingerprint_image_file(AI_HARD_DIR / "images" / fn)
        reg.add_fingerprint(fp, tag)

    # 3. artifacts/val-hard-20261115 (249 images)
    print("[3/6] Indexing val-hard-20261115 (249 images)...", flush=True)
    with (VAL_HARD_DIR / "key_private.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        vh_rows = list(csv.DictReader(fh))
    assert len(vh_rows) == 249
    for r in vh_rows:
        reg.add_text(r["plate"], "val_hard_249")
        fp = fingerprint_image_file(Path(r["crop"]))
        reg.add_fingerprint(fp, "val_hard_249")

    # 4. artifacts/val-street-20261115 (113 images)
    print("[4/6] Indexing val-street-20261115 (113 images)...", flush=True)
    with (VAL_STREET_DIR / "F_vs_ai.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        vs_rows = list(csv.DictReader(fh))
    assert len(vs_rows) == 113
    for r in vs_rows:
        k = int(r["k"])
        if r.get("ai"):
            reg.add_text(r["ai"], "val_street_113")
        crop_p = VAL_STREET_DIR / "crops" / f"{k:03d}.png"
        fp = fingerprint_image_file(crop_p)
        reg.add_fingerprint(fp, "val_street_113")

    # 5. out_20261118_v3 (valid + test across clean, plus foreign & rejected hashes)
    print("[5/6] Indexing out_20261118_v3 valid & test...", flush=True)
    with (V3_DIR / "labels_vn_clean.tsv").open("r", encoding="utf-8", newline="") as fh:
        v3_clean = list(csv.DictReader(fh, delimiter="\t"))
    for r in v3_clean:
        sp = r["split_vehicle"]
        if sp in ("valid", "test"):
            tag = f"v3_{sp}"
            reg.add_text(r["text_vn"], tag)
            img_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
            fp_raw = fingerprint_image_file(img_p)
            reg.add_fingerprint(fp_raw, tag)
            # Also register aspect-restored fingerprint of v3 valid/test!
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            t_wh = (240, 56) if int(r["n_lines"]) == 1 else (190, 140)
            ar_bgr = cv2.resize(bgr, t_wh, interpolation=cv2.INTER_AREA)
            reg.add_fingerprint(fingerprint_bgr(ar_bgr), tag)

    # 6. synthetic-stress-20261118 (600 images)
    print("[6/6] Indexing synthetic-stress-20261118 (600 images)...", flush=True)
    with (SYNTH_DIR / "manifest.tsv").open("r", encoding="utf-8", newline="") as fh:
        syn_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(syn_rows) == 600
    for r in syn_rows:
        reg.add_text(r["text_vn"], "synthetic_stress_600")
        fp = fingerprint_image_file(SYNTH_DIR / r["rel_path"])
        reg.add_fingerprint(fp, "synthetic_stress_600")

    reg.finalize()
    print(f"Forbidden registry built in {time.perf_counter() - t0:.1f}s: {dict(reg.source_counts)}", flush=True)
    return reg


def restore_v3_aspect_png(src_path: Path, n_lines: int, dst_path: Path) -> tuple[np.ndarray, bytes]:
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read {src_path}")
    target_wh = (240, 56) if int(n_lines) == 1 else (190, 140)
    restored = cv2.resize(bgr, target_wh, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", restored)
    assert ok, f"Failed to encode PNG for {dst_path}"
    png_bytes = buf.tobytes()
    dst_path.write_bytes(png_bytes)
    return restored, png_bytes


def load_f_and_m2():
    torch.set_num_threads(4)
    tokenizer = PlateTokenizer()
    meta_f, _ = inspect_checkpoint_state(MODEL_SPECS[0]["path"], "ocr")
    cfg = config_from_checkpoint(meta_f["repack_config"])
    inf = meta_f.get("inference_config", {"decode_ar": True, "refine_iters": 1})
    models = {}
    for spec in MODEL_SPECS:
        p = spec["path"]
        assert p.is_file(), f"Missing checkpoint: {p}"
        assert sha256_file(p) == spec["sha256"], f"SHA mismatch on {spec['name']}"
        meta, state = inspect_checkpoint_state(p, "ocr")
        assert config_from_checkpoint(meta["repack_config"]) == cfg
        m = build_parseq_model()
        m.load_state_dict(unwrap_ocr_state(state), strict=True)
        m.decode_ar = bool(inf["decode_ar"])
        m.refine_iters = int(inf["refine_iters"])
        models[spec["name"]] = m.float().eval()
    return models, tokenizer, cfg


def run_screening_inference(candidates: list[dict]) -> None:
    models, tokenizer, cfg = load_f_and_m2()
    t0 = time.perf_counter()
    for start in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[start : start + BATCH_SIZE]
        tensors = []
        repack_infos = []
        for c in batch:
            bgr = cv2.imread(c["staged_abs_path"], cv2.IMREAD_COLOR)
            assert bgr is not None, f"Cannot read staged image: {c['staged_abs_path']}"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            proc_rgb, r_res = repack_rgb(rgb, cfg)
            tensors.append(prepare_ocr_tensor(proc_rgb))
            repack_infos.append((r_res.status, r_res.reason))
        bt = torch.from_numpy(np.stack(tensors))
        preds_by_m = {}
        with torch.inference_mode():
            for mname, model in models.items():
                preds, _ = tokenizer.decode(model(tokenizer, bt).softmax(-1))
                preds_by_m[mname] = [unicodedata.normalize("NFC", p.strip()) for p in preds]
        for idx, c in enumerate(batch):
            c["repack_status"], c["repack_reason"] = repack_infos[idx]
            c["F_pred_vn"] = preds_by_m["F"][idx]
            c["M2_pred_vn"] = preds_by_m["M2"][idx]
            c["F_exact_vn"] = int(c["F_pred_vn"] == c["text_vn"])
            c["M2_exact_vn"] = int(c["M2_pred_vn"] == c["text_vn"])
        done = start + len(batch)
        if done % 256 == 0 or done == len(candidates):
            print(f"  [F+M2 screening] {done}/{len(candidates)} ({time.perf_counter() - t0:.1f}s)", flush=True)


def get_font(size: int):
    for fp in [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeui.ttf"]:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_audit_sheets_and_crops(queue_items: list[dict]) -> list[str]:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    font_hdr = get_font(15)
    font_sub = get_font(13)

    # Save individual zoom card for every queue item (original full-res + staged aspect-restored)
    for q_idx, item in enumerate(queue_items, 1):
        orig_im = Image.open(item["orig_abs_path"]).convert("RGB")
        stg_im = Image.open(item["staged_abs_path"]).convert("RGB")

        # Upscale staged image cleanly to width 420 for crisp stroke inspection
        ow, oh = stg_im.size
        scale = max(1.0, 420.0 / max(ow, 1))
        up_w, up_h = int(round(ow * scale)), int(round(oh * scale))
        stg_up = stg_im.resize((up_w, min(up_h, 300)), Image.Resampling.BICUBIC)

        # Resize orig_im (e.g. 640x640 or native) to fit height 300
        o_scale = min(360.0 / max(orig_im.width, 1), 300.0 / max(orig_im.height, 1))
        orig_fit = orig_im.resize(
            (max(1, int(round(orig_im.width * o_scale))), max(1, int(round(orig_im.height * o_scale)))),
            Image.Resampling.BICUBIC,
        )

        card_w = 820
        card_h = 370
        card = Image.new("RGB", (card_w, card_h), (24, 26, 30))
        draw = ImageDraw.Draw(card)
        t1 = f"[Q{q_idx:03d}] {item['cand_id']} ({item['subset']}, n_lines={item['n_lines']}, src={item['source']})"
        t2 = f"GT={item['text_vn']} ({item['pretty']}) | F={item['F_pred_vn']} | M2={item['M2_pred_vn']} | why={item['audit_reason']}"
        draw.text((12, 8), t1, fill=(255, 230, 120), font=font_hdr)
        draw.text((12, 30), t2, fill=(210, 235, 255), font=font_sub)
        draw.text((12, 52), "Left: Staged crop (upscaled) | Right: Source image", fill=(170, 180, 190), font=font_sub)

        card.paste(stg_up, (12, 74))
        card.paste(orig_fit, (445, 74))
        crop_rel = f"crops/Q{q_idx:03d}_{item['cand_id']}.jpg"
        card.save(OUT_DIR / crop_rel, quality=94)
        item["zoom_card_rel"] = crop_rel

    # Build contact sheets of 12 items per page (2 cols x 6 rows, 1640 x 2220 px) — super crisp in read_file!
    per_page = 12
    grid_paths: list[str] = []
    for p_start in range(0, len(queue_items), per_page):
        chunk = queue_items[p_start : p_start + per_page]
        page_num = p_start // per_page + 1
        cols = 2
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 820, rows_n * 370), (16, 18, 22))
        for k, it in enumerate(chunk):
            r_i, c_i = divmod(k, cols)
            card = Image.open(OUT_DIR / it["zoom_card_rel"])
            sheet.paste(card, (c_i * 820, r_i * 370))
            # Draw subtle border
            d = ImageDraw.Draw(sheet)
            d.rectangle([c_i * 820, r_i * 370, (c_i + 1) * 820 - 1, (r_i + 1) * 370 - 1], outline=(70, 80, 95), width=2)
        g_rel = f"grids/grid_{page_num:02d}.jpg"
        sheet.save(OUT_DIR / g_rel, quality=92)
        grid_paths.append(g_rel)
        for it in chunk:
            it["grid_page"] = g_rel

    return grid_paths


def write_tsv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STAGED_IMG_DIR.exists():
        shutil.rmtree(STAGED_IMG_DIR)
    if GRIDS_DIR.exists():
        shutil.rmtree(GRIDS_DIR)
    if CROPS_DIR.exists():
        shutil.rmtree(CROPS_DIR)
    STAGED_IMG_DIR.mkdir(parents=True, exist_ok=True)

    reg = build_forbidden_registry()

    excluded_rows: list[dict] = []
    candidates: list[dict] = []

    # --- Pool 1: out_20261118_v3 train (2,196 rows) ---
    print("Filtering Pool 1: out_20261118_v3 split_vehicle=='train'...", flush=True)
    with (V3_DIR / "labels_vn_clean.tsv").open("r", encoding="utf-8", newline="") as fh:
        v3_all = list(csv.DictReader(fh, delimiter="\t"))
    v3_train = [r for r in v3_all if r["split_vehicle"] == "train"]
    assert len(v3_train) == 2196, f"Expected 2196 v3 train rows, got {len(v3_train)}"

    # First check every v3_train row and propagate leak to its entire vehicle_group_id!
    v3_row_reasons: dict[str, list[str]] = {}
    bad_veh_groups: dict[str, list[str]] = defaultdict(list)

    v3_temp_ar_dir = OUT_DIR / "_tmp_v3_ar"
    v3_temp_ar_dir.mkdir(parents=True, exist_ok=True)

    for idx, r in enumerate(v3_train, 1):
        src_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
        fp_raw = fingerprint_image_file(src_p)
        tmp_png = v3_temp_ar_dir / f"tmp_{idx:04d}.png"
        ar_bgr, png_bytes = restore_v3_aspect_png(src_p, int(r["n_lines"]), tmp_png)
        fp_ar = fingerprint_bgr(ar_bgr, png_bytes)

        reasons = reg.check_candidate(r["text_vn"], r["text_ascii"], [fp_raw, fp_ar])
        if reasons:
            v3_row_reasons[r["image"]] = reasons
            bad_veh_groups[r["vehicle_group_id"]].extend(reasons)

    v3_kept_idx = 0
    for r in v3_train:
        vg = r["vehicle_group_id"]
        if vg in bad_veh_groups:
            own = v3_row_reasons.get(r["image"], [])
            why = "; ".join(own) if own else f"same_vehicle_group_leak({vg}):" + "; ".join(sorted(set(bad_veh_groups[vg]))[:3])
            excluded_rows.append({
                "subset": "v3_deleak",
                "src_file": r["image"],
                "text_vn": r["text_vn"],
                "text_ascii": r["text_ascii"],
                "vehicle_group_id": vg,
                "reason": why,
            })
            continue

        v3_kept_idx += 1
        cand_id = f"v3_{v3_kept_idx:04d}"
        dst_rel = f"staged_images/{cand_id}.png"
        dst_abs = OUT_DIR / dst_rel
        src_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
        ar_bgr, _ = restore_v3_aspect_png(src_p, int(r["n_lines"]), dst_abs)

        candidates.append({
            "cand_id": cand_id,
            "subset": "v3_deleak",
            "staged_rel_path": dst_rel,
            "staged_abs_path": str(dst_abs),
            "orig_src_path": r["image"],
            "orig_abs_path": str(src_p),
            "text_vn": r["text_vn"],
            "text_ascii": r["text_ascii"],
            "pretty": r["pretty"],
            "n_lines": int(r["n_lines"]),
            "has_eth": int(r["has_eth"]),
            "out_of_classmap": int(r["out_of_classmap"]),
            "width_px": int(ar_bgr.shape[1]),
            "height_px": int(ar_bgr.shape[0]),
            "license": "CC BY 4.0",
            "source_url": "https://universe.roboflow.com/licenseplate-vejey/plate-ocr-wpm3t",
            "vehicle_group_id": vg,
            "source": r["source"],
            "human_confirmed": "false",
            "label_status": "chua_kiem_thu_cong",
            "note": r["note"],
        })

    shutil.rmtree(v3_temp_ar_dir, ignore_errors=True)

    # Also check v3_valid_deleak (out_20261118_v3 valid vs archive8) stats right now for verification!
    v3_valid = [r for r in v3_all if r["split_vehicle"] == "valid"]
    v3_valid_clean_cnt = 0
    for r in v3_valid:
        src_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
        fp_raw = fingerprint_image_file(src_p)
        bgr = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
        t_wh = (240, 56) if int(r["n_lines"]) == 1 else (190, 140)
        fp_ar = fingerprint_bgr(cv2.resize(bgr, t_wh, interpolation=cv2.INTER_AREA))
        # Allow self-match against v3_valid & synthetic_stress_600 (which sampled 36 vehicles from v3_valid),
        # check strictly against archive8 + ai_hard + val_hard + val_street + v3_test!
        r_leak = reg.check_candidate(
            r["text_vn"],
            r["text_ascii"],
            [fp_raw, fp_ar],
            allowed_source_prefixes=("v3_valid", "synthetic_stress_600"),
        )
        if not r_leak:
            v3_valid_clean_cnt += 1
    print(f"  [Info] v3_valid_deleak clean count vs archive8 & other eval sets: {v3_valid_clean_cnt}/{len(v3_valid)}", flush=True)

    # --- Pool 2: ai-collected-filtered-20261115/labels_checked.csv (213 rows) ---
    print("Filtering Pool 2: ai-collected-filtered-20261115...", flush=True)
    with (AI_COLLECTED_DIR / "labels_checked.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        ai_rows = list(csv.DictReader(fh))
    assert len(ai_rows) == 213

    # Track already-staged fingerprints in Pool 1 to prevent exact/near image duplicates across Pool 1 & Pool 2
    pool1_fps = [fingerprint_image_file(Path(c["staged_abs_path"])) for c in candidates]
    pool1_dhashes = {
        k: np.asarray([fp["dhashes"][k] for fp in pool1_fps], dtype=np.uint64)
        for k in ("cv2_area", "cv2_linear", "pil_lanczos", "pil_bilinear")
    }
    pool1_shas = {fp["file_sha256"] for fp in pool1_fps} | {fp["pixel_sha256"] for fp in pool1_fps}
    ascii_to_vg = {c["text_ascii"]: c["vehicle_group_id"] for c in candidates}
    next_ai_vg = 1

    ai_kept_idx = 0
    for r in ai_rows:
        fn = r["file"].strip()
        raw_txt = r["text"].strip()
        src_url = r["source_url"].strip()
        lic = r["license"].strip()

        if "maitam" in src_url.lower():
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": raw_txt,
                "text_ascii": "",
                "vehicle_group_id": "",
                "reason": "unverified_license:maitam/vietnamese-traffic-signs",
            })
            continue

        if lic not in ALLOWED_OPEN_LICENSES:
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": raw_txt,
                "text_ascii": "",
                "vehicle_group_id": "",
                "reason": f"disallowed_or_unknown_license:{lic}",
            })
            continue

        if "?" in raw_txt:
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": raw_txt,
                "text_ascii": "",
                "vehicle_group_id": "",
                "reason": "contains_question_mark",
            })
            continue

        try:
            tvn = normalize_plate(raw_txt, keep_eth=True)
            tasc = normalize_plate(raw_txt, keep_eth=False)
        except ValueError as exc:
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": raw_txt,
                "text_ascii": "",
                "vehicle_group_id": "",
                "reason": f"invalid_plate_text:{exc}",
            })
            continue

        if not is_in_parseq_charset(tvn):
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": tvn,
                "text_ascii": tasc,
                "vehicle_group_id": "",
                "reason": f"outside_parseq_34_charset:{tvn}",
            })
            continue

        src_abs = AI_COLLECTED_DIR / fn
        fp = fingerprint_image_file(src_abs)
        leak_reasons = reg.check_candidate(tvn, tasc, [fp])
        if leak_reasons:
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": tvn,
                "text_ascii": tasc,
                "vehicle_group_id": "",
                "reason": "; ".join(leak_reasons),
            })
            continue

        # Check near-duplicate image against Pool 1
        dup_p1 = fp["file_sha256"] in pool1_shas or fp["pixel_sha256"] in pool1_shas
        if not dup_p1 and pool1_fps:
            for k, arr in pool1_dhashes.items():
                xor = np.bitwise_xor(arr, np.uint64(fp["dhashes"][k]))
                hd = _POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
                if int(hd.min()) <= DHASH_THRESHOLD:
                    dup_p1 = True
                    break
        if dup_p1:
            excluded_rows.append({
                "subset": "ai_collected_clean",
                "src_file": fn,
                "text_vn": tvn,
                "text_ascii": tasc,
                "vehicle_group_id": "",
                "reason": "near_dup_image_with_v3_deleak",
            })
            continue

        ai_kept_idx += 1
        stem = Path(fn).stem
        cand_id = f"ai_{stem}"
        dst_rel = f"staged_images/{cand_id}.png"
        dst_abs = OUT_DIR / dst_rel
        shutil.copy2(src_abs, dst_abs)

        if tasc in ascii_to_vg:
            vg = ascii_to_vg[tasc]
        else:
            vg = f"ai_veh_{next_ai_vg:04d}"
            ascii_to_vg[tasc] = vg
            next_ai_vg += 1

        audit_st = r["audit_status"].strip()
        is_human = audit_st == "nguoi_xac_nhan_dung"

        candidates.append({
            "cand_id": cand_id,
            "subset": "ai_collected_clean",
            "staged_rel_path": dst_rel,
            "staged_abs_path": str(dst_abs),
            "orig_src_path": fn,
            "orig_abs_path": str(src_abs),
            "text_vn": tvn,
            "text_ascii": tasc,
            "pretty": tvn,
            "n_lines": int(r["rows"]) if str(r.get("rows", "")).strip() in ("1", "2") else 2,
            "has_eth": has_eth_char(tvn),
            "out_of_classmap": is_out_of_yolo30_classmap(tasc),
            "width_px": fp["width"],
            "height_px": fp["height"],
            "license": lic,
            "source_url": src_url,
            "vehicle_group_id": vg,
            "source": "human_checked" if is_human else "AI_visual_review",
            "human_confirmed": "true" if is_human else "false",
            "label_status": "nguoi_xac_nhan_dung" if is_human else "chua_kiem_thu_cong",
            "note": r.get("notes", "").strip(),
        })

    print(f"Staged candidates ready: total={len(candidates)} (v3_deleak={v3_kept_idx}, ai_collected_clean={ai_kept_idx})", flush=True)

    # Run F and M2 screening inference on all staged candidates
    run_screening_inference(candidates)

    # Build visual audit queue:
    # (a) BOTH F and M2 disagree with text_vn (suspected Roboflow box-label typo OR genuinely hard sample!)
    # (b) ai_collected_clean containing 'D' in text_ascii (verify Đ vs D stroke!)
    queue_items: list[dict] = []
    for c in candidates:
        both_diff = (c["F_exact_vn"] == 0) and (c["M2_exact_vn"] == 0)
        ai_has_d = (c["subset"] == "ai_collected_clean") and ("D" in c["text_ascii"])
        reasons = []
        if both_diff:
            reasons.append("F_and_M2_disagree_with_GT")
        if ai_has_d:
            reasons.append("ai_collected_D_vs_ETH_check")
        if reasons:
            c["needs_visual_audit"] = 1
            c["audit_reason"] = "+".join(reasons)
            queue_items.append(c)
        else:
            c["needs_visual_audit"] = 0
            c["audit_reason"] = ""
            c["zoom_card_rel"] = ""
            c["grid_page"] = ""

    print(f"Flagged for @visual-auditor: {len(queue_items)} items (rendering contact sheets & zoom cards)...", flush=True)
    grid_paths = render_audit_sheets_and_crops(queue_items)

    for q_idx, it in enumerate(queue_items, 1):
        it["q_idx"] = f"Q{q_idx:03d}"

    cand_cols = [
        "cand_id", "subset", "staged_rel_path", "orig_src_path", "text_vn", "text_ascii", "pretty",
        "n_lines", "has_eth", "out_of_classmap", "width_px", "height_px", "license", "source_url",
        "vehicle_group_id", "source", "human_confirmed", "label_status", "repack_status",
        "F_pred_vn", "M2_pred_vn", "F_exact_vn", "M2_exact_vn", "needs_visual_audit", "audit_reason", "note",
    ]
    write_tsv(OUT_DIR / "all_candidates_pre_audit.tsv", candidates, cand_cols)

    queue_cols = [
        "q_idx", "cand_id", "subset", "grid_page", "zoom_card_rel", "staged_rel_path", "orig_src_path",
        "text_vn", "text_ascii", "pretty", "n_lines", "width_px", "height_px", "source", "label_status",
        "F_pred_vn", "M2_pred_vn", "audit_reason", "note",
    ]
    write_tsv(OUT_DIR / "audit_queue.tsv", queue_items, queue_cols)

    excl_cols = ["subset", "src_file", "text_vn", "text_ascii", "vehicle_group_id", "reason"]
    write_tsv(OUT_DIR / "excluded_pre_audit.tsv", excluded_rows, excl_cols)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pool1_v3_train_input": len(v3_train),
        "pool1_v3_deleak_kept": v3_kept_idx,
        "pool1_v3_excluded": len(v3_train) - v3_kept_idx,
        "pool2_ai_collected_input": len(ai_rows),
        "pool2_ai_collected_kept": ai_kept_idx,
        "pool2_ai_collected_excluded": len(ai_rows) - ai_kept_idx,
        "total_candidates_pre_audit": len(candidates),
        "audit_queue_count": len(queue_items),
        "audit_queue_by_subset": dict(Counter(x["subset"] for x in queue_items)),
        "audit_queue_by_reason": dict(Counter(x["audit_reason"] for x in queue_items)),
        "grid_pages": grid_paths,
        "f_exact_on_candidates": sum(c["F_exact_vn"] for c in candidates),
        "m2_exact_on_candidates": sum(c["M2_exact_vn"] for c in candidates),
        "v3_valid_deleak_preview_count": v3_valid_clean_cnt,
        "charset_parseq_len": len(PARSEQ_ARCHIVE8_CHARSET),
    }
    (OUT_DIR / "prep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
