# -*- coding: utf-8 -*-
"""Step 2 (2026-11-18): Apply @visual-auditor decisions on train candidates, re-verify 0% leakage,
and package deterministic archives:
  1) artifacts/ocr-finetune-pack-20261118/ocr_extra_train_clean_20261118.zip (and extra_train_clean/)
  2) artifacts/ocr-finetune-pack-20261118/ocr_eval_pack_20261118.zip (and eval_pack/)

Strict compliance with AGENTS.md:
- Read-only on all source datasets, archive8, out_20261118_v3, ai-hard-find-20261116, synthetic-stress-20261118.
- Writes ONLY to scripts/package_ocr_finetune_20261118.py and artifacts/ocr-finetune-pack-20261118/.

Usage:
  D:\app\.venv-ocr\Scripts\python.exe -B scripts/package_ocr_finetune_20261118.py
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import unicodedata
import zipfile

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "char_yolo_to_text" / "work_v3" / "build"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from plate_text_norm import (  # noqa: E402
    PARSEQ_ARCHIVE8_CHARSET,
    RE_TEXT_ASCII,
    RE_TEXT_VN,
    has_eth_char,
    is_in_parseq_charset,
    is_out_of_yolo30_classmap,
    normalize_plate,
)
from prepare_ocr_finetune_candidates_20261118 import (  # noqa: E402
    AI_HARD_DIR,
    ALLOWED_OPEN_LICENSES,
    DHASH_THRESHOLD,
    PLATE_OCR_ROOT,
    SYNTH_DIR,
    V3_DIR,
    _POPCOUNT_LUT,
    build_forbidden_registry,
    fingerprint_bgr,
    fingerprint_image_file,
    restore_v3_aspect_png,
    sha256_file,
    write_tsv,
)

CAND_DIR = REPO_ROOT / "artifacts" / "ocr-finetune-candidates-20261118"
DECISIONS_PATH = CAND_DIR / "visual_audit" / "decisions_train_candidates.tsv"

PACK_ROOT = REPO_ROOT / "artifacts" / "ocr-finetune-pack-20261118"
EXTRA_DIR = PACK_ROOT / "extra_train_clean"
EVAL_DIR = PACK_ROOT / "eval_pack"
EXTRA_ZIP = PACK_ROOT / "ocr_extra_train_clean_20261118.zip"
EVAL_ZIP = PACK_ROOT / "ocr_eval_pack_20261118.zip"

FIXED_ZIP_DT = (2026, 11, 18, 0, 0, 0)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def build_deterministic_zip(src_dir: Path, zip_path: Path) -> str:
    """Create a byte-deterministic ZIP archive with relative forward-slash paths at root."""
    if zip_path.exists():
        zip_path.unlink()
    files = sorted([p for p in src_dir.rglob("*") if p.is_file()], key=lambda p: p.relative_to(src_dir).as_posix())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel_posix = p.relative_to(src_dir).as_posix()
            zi = zipfile.ZipInfo(filename=rel_posix, date_time=FIXED_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, p.read_bytes())
    return sha256_file(zip_path)


def package_eval_pack(reg) -> dict:
    """Build eval_pack/ containing synthetic_stress_600, confirmed55, and v3_valid_deleak."""
    if EVAL_DIR.exists():
        shutil.rmtree(EVAL_DIR)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. synthetic_stress_600 (600 images across 6 tiers)
    syn_dst = EVAL_DIR / "synthetic_stress_600"
    syn_dst.mkdir(parents=True, exist_ok=True)
    syn_rows = read_tsv(SYNTH_DIR / "manifest.tsv")
    assert len(syn_rows) == 600
    shutil.copy2(SYNTH_DIR / "manifest.tsv", syn_dst / "manifest.tsv")
    syn_lbl_rows = []
    for r in syn_rows:
        rel = r["rel_path"]
        src_p = SYNTH_DIR / rel
        dst_p = syn_dst / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        syn_lbl_rows.append({
            "path": rel,
            "text": r["text_vn"],
            "text_ascii": r["text_ascii"],
            "tier": r["tier"],
            "sample_id": r["sample_id"],
            "n_lines": r["n_lines"],
            "has_eth": r["has_eth"],
            "out_of_classmap": r["out_of_classmap"],
            "width_px": r["width_px"],
            "height_px": r["height_px"],
        })
    write_tsv(
        syn_dst / "labels.tsv",
        syn_lbl_rows,
        ["path", "text", "text_ascii", "tier", "sample_id", "n_lines", "has_eth", "out_of_classmap", "width_px", "height_px"],
    )

    # 2. confirmed55 (55 real hard plates, 32 full GT without '?')
    c55_dst = EVAL_DIR / "confirmed55"
    (c55_dst / "images").mkdir(parents=True, exist_ok=True)
    with (AI_HARD_DIR / "labels_plate_visible.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        c55_src = list(csv.DictReader(fh))
    assert len(c55_src) == 55
    c55_rows = []
    full_gt_cnt = 0
    for r in c55_src:
        fn = r["file"].strip()
        gt = unicodedata.normalize("NFC", r["text"].strip().upper())
        is_full = int(bool(gt) and ("?" not in gt))
        if is_full:
            gt = normalize_plate(gt, keep_eth=True)
            full_gt_cnt += 1
        shutil.copy2(AI_HARD_DIR / "images" / fn, c55_dst / "images" / fn)
        c55_rows.append({
            "path": f"images/{fn}",
            "text": gt,
            "is_full_gt": is_full,
            "hard_type": r["hard_type"],
            "width_px": r["width_px"],
            "height_px": r["height_px"],
            "n_lines": r["rows"],
            "vehicle": r["vehicle"],
            "label_basis": r["label_basis"],
            "license": r["license"],
            "source_url": r["source_url"],
        })
    assert full_gt_cnt == 32, f"Expected 32 full-GT rows in confirmed55, got {full_gt_cnt}"
    write_tsv(
        c55_dst / "labels.tsv",
        c55_rows,
        ["path", "text", "is_full_gt", "hard_type", "width_px", "height_px", "n_lines", "vehicle", "label_basis", "license", "source_url"],
    )

    # 3. v3_valid_deleak (out_20261118_v3 valid aspect-restored & de-leaked 100% against archive8!)
    v3v_dst = EVAL_DIR / "v3_valid_deleak"
    (v3v_dst / "images").mkdir(parents=True, exist_ok=True)
    v3_all = read_tsv(V3_DIR / "labels_vn_clean.tsv")
    v3_valid = [r for r in v3_all if r["split_vehicle"] == "valid"]
    assert len(v3_valid) == 491

    # Propagate archive8 leak across vehicle_group_id in v3_valid
    v3v_bad_vg: dict[str, list[str]] = defaultdict(list)
    v3v_tmp = EVAL_DIR / "_tmp_v3v"
    v3v_tmp.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(v3_valid, 1):
        src_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
        fp_raw = fingerprint_image_file(src_p)
        ar_bgr, png_bytes = restore_v3_aspect_png(src_p, int(r["n_lines"]), v3v_tmp / f"t_{idx:04d}.png")
        fp_ar = fingerprint_bgr(ar_bgr, png_bytes)
        # Disallow ANY overlap with archive8 (train, validation, test)!
        # Allow v3_valid itself and synthetic_stress_600 (which drew 36 vehicles from v3_valid).
        reasons = reg.check_candidate(
            r["text_vn"],
            r["text_ascii"],
            [fp_raw, fp_ar],
            allowed_source_prefixes=("v3_valid", "synthetic_stress_600"),
        )
        if reasons:
            v3v_bad_vg[r["vehicle_group_id"]].extend(reasons)
    shutil.rmtree(v3v_tmp, ignore_errors=True)

    v3v_kept = []
    v3v_excl = []
    for r in v3_valid:
        vg = r["vehicle_group_id"]
        if vg in v3v_bad_vg:
            v3v_excl.append({
                "orig_image": r["image"],
                "text_vn": r["text_vn"],
                "vehicle_group_id": vg,
                "reason": "; ".join(sorted(set(v3v_bad_vg[vg]))),
            })
            continue
        idx_k = len(v3v_kept) + 1
        rel_p = f"images/v3val_{idx_k:04d}.png"
        src_p = PLATE_OCR_ROOT / r["image"].replace("/", "\\")
        ar_bgr, _ = restore_v3_aspect_png(src_p, int(r["n_lines"]), v3v_dst / rel_p)
        v3v_kept.append({
            "path": rel_p,
            "text": r["text_vn"],
            "text_ascii": r["text_ascii"],
            "n_lines": r["n_lines"],
            "has_eth": r["has_eth"],
            "out_of_classmap": r["out_of_classmap"],
            "width_px": int(ar_bgr.shape[1]),
            "height_px": int(ar_bgr.shape[0]),
            "vehicle_group_id": vg,
            "source": r["source"],
            "human_confirmed": r["human_confirmed"],
            "orig_image": r["image"],
        })

    write_tsv(
        v3v_dst / "labels.tsv",
        v3v_kept,
        ["path", "text", "text_ascii", "n_lines", "has_eth", "out_of_classmap", "width_px", "height_px", "vehicle_group_id", "source", "human_confirmed", "orig_image"],
    )
    write_tsv(
        v3v_dst / "excluded_from_v3_valid.tsv",
        v3v_excl,
        ["orig_image", "text_vn", "vehicle_group_id", "reason"],
    )

    eval_manifest = {
        "package_name": "ocr_eval_pack_20261118",
        "role": "diagnostic_eval_only_never_used_for_checkpoint_selection",
        "datasets": {
            "synthetic_stress_600": {
                "n_images": len(syn_lbl_rows),
                "tiers": dict(Counter(r["tier"] for r in syn_lbl_rows)),
                "labels_tsv": "synthetic_stress_600/labels.tsv",
                "manifest_tsv": "synthetic_stress_600/manifest.tsv",
            },
            "confirmed55": {
                "n_images": len(c55_rows),
                "n_full_gt": full_gt_cnt,
                "n_wildcard_gt": len(c55_rows) - full_gt_cnt,
                "labels_tsv": "confirmed55/labels.tsv",
            },
            "v3_valid_deleak": {
                "n_input_v3_valid": len(v3_valid),
                "n_kept": len(v3v_kept),
                "n_excluded_archive8_overlap": len(v3v_excl),
                "labels_tsv": "v3_valid_deleak/labels.tsv",
            },
        },
    }
    (EVAL_DIR / "manifest.json").write_text(json.dumps(eval_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    eval_zip_sha = build_deterministic_zip(EVAL_DIR, EVAL_ZIP)
    eval_manifest["zip_sha256"] = eval_zip_sha
    eval_manifest["zip_size_bytes"] = EVAL_ZIP.stat().st_size
    return eval_manifest


def find_col(row: dict[str, str], candidates: tuple[str, ...], default: str = "") -> str:
    for c in candidates:
        if c in row and row[c] is not None:
            return str(row[c]).strip()
    return default


def main() -> None:
    assert DECISIONS_PATH.is_file(), f"Missing visual audit decisions file: {DECISIONS_PATH}"
    pre_cands = read_tsv(CAND_DIR / "all_candidates_pre_audit.tsv")
    pre_excl = read_tsv(CAND_DIR / "excluded_pre_audit.tsv")
    audit_queue = read_tsv(CAND_DIR / "audit_queue.tsv")
    dec_rows = read_tsv(DECISIONS_PATH)

    expected_q_ids = {r["cand_id"] for r in audit_queue}
    dec_by_id: dict[str, dict[str, str]] = {}
    for r in dec_rows:
        cid = find_col(r, ("cand_id", "id", "sample_id"))
        assert cid, f"Missing cand_id in decision row: {r}"
        assert cid not in dec_by_id, f"Duplicate cand_id {cid} in {DECISIONS_PATH}"
        dec_by_id[cid] = r

    missing_q = expected_q_ids - set(dec_by_id.keys())
    assert not missing_q, f"decisions_train_candidates.tsv missing {len(missing_q)} queued items: {sorted(missing_q)[:10]}"

    reg = build_forbidden_registry()

    PACK_ROOT.mkdir(parents=True, exist_ok=True)
    if EXTRA_DIR.exists():
        shutil.rmtree(EXTRA_DIR)
    (EXTRA_DIR / "images").mkdir(parents=True, exist_ok=True)

    excluded_all = list(pre_excl)
    audit_counts = Counter()
    post_audit_cands: list[dict] = []

    for c in pre_cands:
        cid = c["cand_id"]
        dec = dec_by_id.get(cid)
        tvn = normalize_plate(c["text_vn"], keep_eth=True)
        source = c["source"]
        human_conf = c["human_confirmed"]
        lbl_status = c["label_status"]
        note = c.get("note", "")
        audit_action = "NOT_QUEUED"

        if dec is not None:
            act = find_col(dec, ("action", "decision", "status")).upper()
            assert act in ("KEEP_GT", "FIX_TYPO", "REJECT"), f"Invalid action {act!r} in row {dec}"
            audit_counts[act] += 1
            audit_action = act
            reason_txt = find_col(dec, ("reason", "note", "notes"))

            if act == "REJECT":
                excluded_all.append({
                    "subset": c["subset"],
                    "src_file": c["orig_src_path"],
                    "text_vn": tvn,
                    "text_ascii": normalize_plate(tvn, keep_eth=False),
                    "vehicle_group_id": c["vehicle_group_id"],
                    "reason": f"visual_audit_REJECT:{reason_txt or 'unreadable_or_clipped'}",
                })
                continue

            if act == "FIX_TYPO":
                new_txt = find_col(dec, ("text_vn", "new_text_vn", "fixed_text", "text"))
                assert new_txt, f"FIX_TYPO missing text_vn for {cid}: {dec}"
                tvn = normalize_plate(new_txt, keep_eth=True)
                source = "AI_visual_review"
                human_conf = "false"
                lbl_status = "chua_kiem_thu_cong"
                note = "; ".join(p for p in [note, f"FIX_TYPO({c['text_vn']}->{tvn})", reason_txt] if p)
            else:
                # KEEP_GT: preserve original GT! If @visual-auditor explicitly inspected it, keep existing human_confirmed if true, else false
                if reason_txt:
                    note = "; ".join(p for p in [note, reason_txt] if p)

        tasc = normalize_plate(tvn, keep_eth=False)
        assert is_in_parseq_charset(tvn), f"Post-audit text_vn {tvn!r} outside 34-char PARSeq alphabet ({cid})"

        c_updated = dict(c)
        c_updated.update({
            "text_vn": tvn,
            "text_ascii": tasc,
            "has_eth": has_eth_char(tvn),
            "out_of_classmap": is_out_of_yolo30_classmap(tasc),
            "source": source,
            "human_confirmed": human_conf,
            "label_status": lbl_status,
            "audit_action": audit_action,
            "note": note,
        })
        post_audit_cands.append(c_updated)

    # Re-verify 0% leakage AFTER FIX_TYPO (including vehicle-group propagation!)
    post_bad_vg: dict[str, list[str]] = defaultdict(list)
    post_bad_cid: dict[str, list[str]] = {}
    for c in post_audit_cands:
        stg_p = CAND_DIR / c["staged_rel_path"]
        fp_stg = fingerprint_image_file(stg_p)
        fps = [fp_stg]
        if c["subset"] == "v3_deleak":
            orig_p = PLATE_OCR_ROOT / c["orig_src_path"].replace("/", "\\")
            fps.append(fingerprint_image_file(orig_p))
        leaks = reg.check_candidate(c["text_vn"], c["text_ascii"], fps)
        if leaks:
            post_bad_cid[c["cand_id"]] = leaks
            post_bad_vg[c["vehicle_group_id"]].extend(leaks)

    # Also ensure consistency of text_vn within same text_ascii across post_audit_cands!
    by_asc_kept = defaultdict(list)
    final_cands: list[dict] = []
    for c in post_audit_cands:
        cid = c["cand_id"]
        vg = c["vehicle_group_id"]
        if cid in post_bad_cid or vg in post_bad_vg:
            why = "; ".join(post_bad_cid.get(cid) or sorted(set(post_bad_vg[vg])))
            excluded_all.append({
                "subset": c["subset"],
                "src_file": c["orig_src_path"],
                "text_vn": c["text_vn"],
                "text_ascii": c["text_ascii"],
                "vehicle_group_id": vg,
                "reason": f"post_audit_deleak:{why}",
            })
            continue
        final_cands.append(c)
        by_asc_kept[c["text_ascii"]].append(c)

    # Check if any multi-photo vehicle in final_cands had one angle fixed to Đ and another left as D
    for tasc, grp in by_asc_kept.items():
        vns = {x["text_vn"] for x in grp}
        if len(vns) > 1:
            # Propagate ETH ('Đ') if any angle of the exact same vehicle was confirmed ETH by visual review!
            eth_vns = [v for v in vns if "Đ" in v]
            assert len(eth_vns) == 1, f"Conflicting text_vn in same vehicle {tasc}: {vns}"
            canon_vn = eth_vns[0]
            for x in grp:
                if x["text_vn"] != canon_vn:
                    x["text_vn"] = canon_vn
                    x["has_eth"] = 1
                    x["source"] = "AI_visual_review"
                    x["human_confirmed"] = "false"
                    x["label_status"] = "chua_kiem_thu_cong"
                    x["note"] = "; ".join(p for p in [x["note"], f"unified_same_vehicle_ETH({canon_vn})"] if p)

    # Copy final clean images & write labels.tsv + labels_meta.tsv + excluded.tsv + manifest.json
    labels_tsv_rows: list[dict] = []
    meta_tsv_rows: list[dict] = []

    for c in final_cands:
        cid = c["cand_id"]
        rel_img = f"images/{cid}.png"
        src_img = CAND_DIR / c["staged_rel_path"]
        dst_img = EXTRA_DIR / rel_img
        shutil.copy2(src_img, dst_img)

        tvn = c["text_vn"]
        tasc = c["text_ascii"]
        l_stat = c["label_status"]
        assert l_stat in ("nguoi_xac_nhan_dung", "chua_kiem_thu_cong"), f"Bad label_status: {l_stat}"
        assert "maitam" not in c["source_url"].lower(), f"Forbidden maitam source leaked: {c}"
        assert c["license"] in ALLOWED_OPEN_LICENSES, f"Disallowed license leaked: {c}"
        assert unicodedata.normalize("NFC", tvn) == tvn and RE_TEXT_VN.fullmatch(tvn)
        assert RE_TEXT_ASCII.fullmatch(tasc) and is_in_parseq_charset(tvn)

        labels_tsv_rows.append({
            "path": rel_img,
            "text": tvn,
            "label_status": l_stat,
        })
        meta_tsv_rows.append({
            "path": rel_img,
            "text": tvn,
            "text_ascii": tasc,
            "label_status": l_stat,
            "subset": c["subset"],
            "cand_id": cid,
            "orig_src_path": c["orig_src_path"],
            "license": c["license"],
            "source_url": c["source_url"],
            "vehicle_group_id": c["vehicle_group_id"],
            "n_lines": c["n_lines"],
            "has_eth": c["has_eth"],
            "out_of_classmap": c["out_of_classmap"],
            "width_px": c["width_px"],
            "height_px": c["height_px"],
            "source": c["source"],
            "human_confirmed": c["human_confirmed"],
            "audit_action": c["audit_action"],
            "note": c["note"],
        })

    write_tsv(EXTRA_DIR / "labels.tsv", labels_tsv_rows, ["path", "text", "label_status"])
    write_tsv(
        EXTRA_DIR / "labels_meta.tsv",
        meta_tsv_rows,
        [
            "path", "text", "text_ascii", "label_status", "subset", "cand_id", "orig_src_path",
            "license", "source_url", "vehicle_group_id", "n_lines", "has_eth", "out_of_classmap",
            "width_px", "height_px", "source", "human_confirmed", "audit_action", "note",
        ],
    )
    write_tsv(
        EXTRA_DIR / "excluded.tsv",
        excluded_all,
        ["subset", "src_file", "text_vn", "text_ascii", "vehicle_group_id", "reason"],
    )

    labels_sha = sha256_file(EXTRA_DIR / "labels.tsv")
    meta_sha = sha256_file(EXTRA_DIR / "labels_meta.tsv")

    extra_manifest = {
        "package_name": "ocr_extra_train_clean_20261118",
        "created_date": "2026-11-18",
        "n_kept": len(final_cands),
        "n_excluded_total": len(excluded_all),
        "subset_counts": dict(Counter(r["subset"] for r in meta_tsv_rows)),
        "label_status_counts": dict(Counter(r["label_status"] for r in meta_tsv_rows)),
        "source_counts": dict(Counter(r["source"] for r in meta_tsv_rows)),
        "license_counts": dict(Counter(r["license"] for r in meta_tsv_rows)),
        "n_lines_counts": dict(Counter(int(r["n_lines"]) for r in meta_tsv_rows)),
        "has_eth_count": sum(int(r["has_eth"]) for r in meta_tsv_rows),
        "out_of_classmap_count": sum(int(r["out_of_classmap"]) for r in meta_tsv_rows),
        "unique_vehicles": len({r["vehicle_group_id"] for r in meta_tsv_rows}),
        "visual_audit_summary": dict(audit_counts),
        "charset": PARSEQ_ARCHIVE8_CHARSET,
        "labels_tsv_sha256": labels_sha,
        "labels_meta_tsv_sha256": meta_sha,
        "zero_leakage_verified_against": [
            "archive8 (train + validation + test, 10763 images)",
            "ai-hard-find-20261116 (300 images incl. confirmed55)",
            "val-hard-20261115 (249 images)",
            "val-street-20261115 (113 images)",
            "out_20261118_v3 (valid 491 + test 163)",
            "synthetic-stress-20261118 (600 images)",
        ],
    }
    (EXTRA_DIR / "manifest.json").write_text(json.dumps(extra_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    extra_zip_sha = build_deterministic_zip(EXTRA_DIR, EXTRA_ZIP)
    extra_manifest["zip_sha256"] = extra_zip_sha
    extra_manifest["zip_size_bytes"] = EXTRA_ZIP.stat().st_size

    # Package eval_pack & ocr_eval_pack_20261118.zip
    eval_manifest = package_eval_pack(reg)

    # === FINAL INDEPENDENT ASSERTIONS ON BOTH ZIP ARCHIVES ===
    with zipfile.ZipFile(EXTRA_ZIP, "r") as zf:
        z_names = set(zf.namelist())
        assert "labels.tsv" in z_names and "labels_meta.tsv" in z_names and "excluded.tsv" in z_names and "manifest.json" in z_names
        z_lbl_lines = zf.read("labels.tsv").decode("utf-8").splitlines()
        assert z_lbl_lines[0] == "path\ttext\tlabel_status"
        assert len(z_lbl_lines) - 1 == len(final_cands)
        for ln in z_lbl_lines[1:]:
            p_rel, txt, st = ln.split("\t")
            assert p_rel in z_names, f"Missing image {p_rel} in zip"
            assert unicodedata.normalize("NFC", txt) == txt and is_in_parseq_charset(txt)
            raw_b = zf.read(p_rel)
            arr = np.frombuffer(raw_b, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            assert bgr is not None
            fp_z = fingerprint_bgr(bgr, raw_b)
            leaks_z = reg.check_candidate(txt, normalize_plate(txt, keep_eth=False), [fp_z])
            assert not leaks_z, f"ZIP leak assertion failed on {p_rel} ({txt}): {leaks_z}"

    with zipfile.ZipFile(EVAL_ZIP, "r") as zf:
        ev_names = set(zf.namelist())
        assert "manifest.json" in ev_names
        assert "synthetic_stress_600/labels.tsv" in ev_names
        assert "confirmed55/labels.tsv" in ev_names
        assert "v3_valid_deleak/labels.tsv" in ev_names

    pack_summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "extra_train_zip": str(EXTRA_ZIP),
        "extra_train_zip_sha256": extra_zip_sha,
        "extra_train_zip_size_bytes": EXTRA_ZIP.stat().st_size,
        "extra_train_manifest": extra_manifest,
        "eval_pack_zip": str(EVAL_ZIP),
        "eval_pack_zip_sha256": eval_manifest["zip_sha256"],
        "eval_pack_zip_size_bytes": EVAL_ZIP.stat().st_size,
        "eval_pack_manifest": eval_manifest,
    }
    (PACK_ROOT / "pack_summary.json").write_text(json.dumps(pack_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== PACKAGE & VERIFY COMPLETED 100% ===")
    print(json.dumps(pack_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
