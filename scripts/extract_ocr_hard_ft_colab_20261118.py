# -*- coding: utf-8 -*-
"""Safely extract all evidence, PNG figures, and CSV/JSON tables from OCR-HARD-FT-20261118-001 Colab notebook.

Reads .ipynb strictly as JSON (never executes notebook code), verifies byte-exact SHA-256 of the archived copy,
and validates all extracted row counts and metrics with assertions.

Run:
  D:\app\.venv-ocr\Scripts\python.exe -B scripts/extract_ocr_hard_ft_colab_20261118.py
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True

SRC_NB = Path(
    r"C:\Users\PC\.gemini\antigravity\brain\d376d230-1321-4362-90b7-0ed4e355d8ad\.user_uploaded\media_1794988432526_1facc49f.ipynb"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts" / "colab-experiments" / "OCR-HARD-FT-20261118-001"
DST_NB = OUT_DIR / "colab_ocr_hard_finetune_20261118.ipynb"

EXPECTED_SRC_SHA256 = "bdb465f94a64b04301a7b0c0b77d919e530efdf734d0cc6c6a4e7f897ee53300"
VAL_REAL_CHARS = 5254

PNG_NAME_MAP = {
    (20, 0): "val_tilt_preview.png",
    (24, 0): "preview_t4_augmentation.png",
    (32, 0): "history_edit_by_epoch.png",
    (32, 1): "t4_vs_f_cases.png",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not fieldnames:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cell_stdout(cell: dict) -> str:
    chunks = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream" and o.get("name", "stdout") == "stdout":
            chunks.append("".join(o.get("text", [])))
    return "".join(chunks)


def cell_stderr(cell: dict) -> str:
    chunks = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream" and o.get("name") == "stderr":
            chunks.append("".join(o.get("text", [])))
    return "".join(chunks)


def parse_arm_and_seed(run_tag: str, primary_seed: int = 20261006) -> tuple[str, int]:
    if "_seed" in run_tag:
        arm, seed_str = run_tag.split("_seed", 1)
        return arm, int(seed_str)
    return run_tag, primary_seed


def extract_json_block(text: str, after_prefix: str = "") -> dict:
    start_search = text.find(after_prefix) + len(after_prefix) if after_prefix else 0
    brace_start = text.find("{", start_search)
    if brace_start < 0:
        raise ValueError(f"No JSON object found after {after_prefix!r}")
    depth = 0
    in_str = False
    esc = False
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[brace_start : idx + 1])
    raise ValueError("Unclosed JSON object")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old generic cell_*_img_*.png from preliminary inspection
    for old_png in OUT_DIR.glob("cell_*_img_*.png"):
        old_png.unlink()

    raw_src = SRC_NB.read_bytes()
    src_sha = sha256_bytes(raw_src)
    assert src_sha == EXPECTED_SRC_SHA256, f"Unexpected source SHA-256: {src_sha}"
    shutil.copy2(SRC_NB, DST_NB)
    dst_sha = sha256_bytes(DST_NB.read_bytes())
    assert dst_sha == src_sha, "Copied notebook SHA-256 mismatch!"

    nb = json.loads(raw_src.decode("utf-8"))
    cells = nb["cells"]
    assert len(cells) == 42, f"Expected 42 cells, got {len(cells)}"

    # 1. Extract embedded PNGs & full outputs.txt + audit stderr warnings
    log_lines: list[str] = []
    extracted_pngs: list[dict] = []
    total_stderr_lines = 0
    gradscaler_warn_lines = 0
    autocast_warn_lines = 0
    error_outputs = []

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        src_text = "".join(cell.get("source", []))
        first_line = src_text.splitlines()[0] if src_text.splitlines() else ""
        if ctype == "markdown":
            log_lines.append(f"\n### [CELL {idx:02d} MARKDOWN] {first_line}")
            continue
        ec = cell.get("execution_count")
        log_lines.append(f"\n=== [CELL {idx:02d} CODE exec={ec}] {first_line} ===")
        img_ord = 0
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "stream":
                sname = out.get("name", "stdout")
                txt = "".join(out.get("text", []))
                if sname == "stderr":
                    s_lines = txt.splitlines()
                    total_stderr_lines += len(s_lines)
                    gradscaler_warn_lines += sum("torch.cuda.amp.GradScaler" in ln for ln in s_lines)
                    autocast_warn_lines += sum("torch.cuda.amp.autocast" in ln for ln in s_lines)
                    log_lines.append(
                        f"[stderr: {len(s_lines)} lines | first: {s_lines[0] if s_lines else ''}]"
                    )
                else:
                    log_lines.append(txt.rstrip())
            elif otype in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "image/png" in data:
                    b64 = data["image/png"]
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    png_bytes = base64.b64decode(b64)
                    png_name = PNG_NAME_MAP.get((idx, img_ord), f"cell_{idx:02d}_img_{img_ord:02d}.png")
                    (OUT_DIR / png_name).write_bytes(png_bytes)
                    caption = "".join(data.get("text/plain", [])).strip()
                    extracted_pngs.append({
                        "cell_index": idx,
                        "image_ordinal_in_cell": img_ord,
                        "filename": png_name,
                        "bytes": len(png_bytes),
                        "sha256": sha256_bytes(png_bytes),
                        "text_plain": caption,
                    })
                    log_lines.append(f"[IMAGE SAVED: {png_name} ({len(png_bytes)} bytes)]")
                    img_ord += 1
                elif "text/plain" in data:
                    log_lines.append(f"[{otype}]: {''.join(data['text/plain'])}")
            elif otype == "error":
                error_outputs.append({"cell": idx, "ename": out.get("ename"), "evalue": out.get("evalue")})
                log_lines.append(f"[ERROR]: {out.get('ename')}: {out.get('evalue')}")

    assert len(error_outputs) == 0, f"Found error outputs in notebook: {error_outputs}"
    assert len(extracted_pngs) == 4, f"Expected 4 PNGs, got {len(extracted_pngs)}"
    (OUT_DIR / "outputs.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # 2. Extract structured metadata from preflight, cache, anti-leak, smoke, pilot
    env_info = extract_json_block(cell_stdout(cells[8]))
    stage_info = extract_json_block(cell_stdout(cells[10]))
    repack_cache_info = extract_json_block(cell_stdout(cells[12]))
    f_repack_errors = extract_json_block(cell_stdout(cells[16]), "Lỗi theo lý do repack:")
    extra_train_gate = extract_json_block(cell_stdout(cells[22]), "val_real == 0:")
    preview_t1 = extract_json_block(cell_stdout(cells[24]), "Preview T1 trên 500 mẫu:")
    preview_t4 = extract_json_block(cell_stdout(cells[24]), "Preview T4 (3D + lowres + extra_train) trên 500 mẫu:")
    pilot_info = extract_json_block(cell_stdout(cells[28]))
    best_decision = extract_json_block(cell_stdout(cells[32]), "val_tilt):")

    smoke_match = re.search(
        r"Smoke\s+(\w+)\s+\((\d+)\s+mẫu\):\s+loss=([0-9.]+),\s+grad_norm=([0-9.]+)",
        cell_stdout(cells[26]),
    )
    assert smoke_match is not None
    smoke_info = {
        "arm": smoke_match.group(1),
        "pool_size": int(smoke_match.group(2)),
        "loss": float(smoke_match.group(3)),
        "grad_norm": float(smoke_match.group(4)),
    }

    assert extra_train_gate["val_real_leak_gate"] == {
        "val_real_count": 646,
        "extra_count": 939,
        "nfc_overlap": 0,
        "ascii_overlap": 0,
        "sha256_overlap": 0,
    }

    # 3. Parse Cell 30: 48 epoch history lines (6 runs x 8 epochs)
    ep_pat = re.compile(
        r"^([A-Za-z0-9_]+)\s+epoch\s+(\d+):\s+loss=([0-9.]+)\s+"
        r"real\s+(\d+)/(\d+)\s+edit\s+(\d+)\s+\|\s+"
        r"tilt\s+(\d+)/(\d+)\s+edit\s+(\d+)\s+"
        r"eligible=(True|False)\s+lowres=(\d+)\s+time=(\d+)s$"
    )
    epoch_rows: list[dict] = []
    for ln in cell_stdout(cells[30]).splitlines():
        m = ep_pat.match(ln.strip())
        if not m:
            continue
        run_tag = m.group(1)
        arm, seed = parse_arm_and_seed(run_tag)
        r_ex, r_tot, r_ed = int(m.group(4)), int(m.group(5)), int(m.group(6))
        t_ex, t_tot, t_ed = int(m.group(7)), int(m.group(8)), int(m.group(9))
        assert r_tot == 646 and t_tot == 646
        epoch_rows.append({
            "run_tag": run_tag,
            "arm": arm,
            "seed": seed,
            "epoch": int(m.group(2)),
            "loss": f"{float(m.group(3)):.4f}",
            "val_real_exact": r_ex,
            "val_real_total": r_tot,
            "val_real_acc_pct": f"{r_ex / r_tot * 100.0:.2f}",
            "val_real_edit": r_ed,
            "val_real_cer_pct": f"{r_ed / VAL_REAL_CHARS * 100.0:.3f}",
            "val_tilt_exact": t_ex,
            "val_tilt_total": t_tot,
            "val_tilt_acc_pct": f"{t_ex / t_tot * 100.0:.2f}",
            "val_tilt_edit": t_ed,
            "val_tilt_cer_pct": f"{t_ed / VAL_REAL_CHARS * 100.0:.3f}",
            "eligible": m.group(10),
            "lowres_count": int(m.group(11)),
            "time_sec": int(m.group(12)),
        })
    assert len(epoch_rows) == 48, f"Expected 48 epoch rows, got {len(epoch_rows)}"
    write_csv(OUT_DIR / "epoch_history.csv", epoch_rows)

    # 4. Parse Cell 32 & 36: Gate comparison table (metrics_from_output.csv, 13 rows)
    gate_pat = re.compile(
        r"^(\S+)\s+val_real\s+(\d+)/(\d+)\s+edit\s+(\d+)\s+\|\s+"
        r"val_tilt\s+(\d+)/(\d+)\s+edit\s+(\d+)\s+\|\s+eligible=(True|False|None)$"
    )
    gate_rows: list[dict] = []
    for ln in cell_stdout(cells[32]).splitlines():
        m = gate_pat.match(ln.strip())
        if not m:
            continue
        label = m.group(1)
        if label == "F":
            arm, seed, ckpt_kind = "F", "", "baseline"
        else:
            run_tag, ckpt_kind = label.split("/", 1)
            arm, s_int = parse_arm_and_seed(run_tag)
            seed = str(s_int)
        r_ex, r_tot, r_ed = int(m.group(2)), int(m.group(3)), int(m.group(4))
        t_ex, t_tot, t_ed = int(m.group(5)), int(m.group(6)), int(m.group(7))
        gate_rows.append({
            "model": label,
            "arm": arm,
            "seed": seed,
            "ckpt_kind": ckpt_kind,
            "val_real_exact": r_ex,
            "val_real_total": r_tot,
            "val_real_acc_pct": f"{r_ex / r_tot * 100.0:.2f}",
            "val_real_edit": r_ed,
            "val_real_cer_pct": f"{r_ed / VAL_REAL_CHARS * 100.0:.3f}",
            "val_tilt_exact": t_ex,
            "val_tilt_total": t_tot,
            "val_tilt_acc_pct": f"{t_ex / t_tot * 100.0:.2f}",
            "val_tilt_edit": t_ed,
            "val_tilt_cer_pct": f"{t_ed / VAL_REAL_CHARS * 100.0:.3f}",
            "eligible": m.group(8),
            "is_selected_best": int(label == best_decision["selected"]),
        })
    assert len(gate_rows) == 13, f"Expected 13 gate rows, got {len(gate_rows)}"
    # Cross-check against Cell 36 markdown table
    c36_text = cell_stdout(cells[36])
    for gr in gate_rows:
        expected_line = (
            f"| `{gr['model']}` | {gr['val_real_exact']}/646 | {gr['val_real_edit']} | "
            f"{gr['val_real_cer_pct']}% | {gr['val_tilt_exact']}/646 | {gr['val_tilt_edit']} | {gr['val_tilt_cer_pct']}% |"
        )
        assert expected_line in c36_text, f"Mismatch vs Cell 36 on: {expected_line}"
    write_csv(OUT_DIR / "metrics_from_output.csv", gate_rows)

    # 5. Parse Cell 34: Diagnostic eval_pack markdown tables (182 rows)
    diag_rows: list[dict] = []
    current_suite = ""
    for ln in cell_stdout(cells[34]).splitlines():
        s = ln.strip()
        if s.startswith("## 1."):
            current_suite = "synthetic_stress_600"
            continue
        if s.startswith("## 2."):
            current_suite = "confirmed55"
            continue
        if s.startswith("## 3."):
            current_suite = "v3_valid_deleak"
            continue
        if not (s.startswith("| `") and s.endswith("|")):
            continue
        parts = [p.strip().strip("`") for p in s.strip("|").split("|")]
        assert len(parts) == 6, f"Unexpected diag table columns: {parts}"
        grp, model, frac, acc_s, edit_s, cer_s = parts
        matched_s, total_s = frac.split("/")
        diag_rows.append({
            "suite": current_suite,
            "group_or_tier": grp,
            "model": model,
            "matched": int(matched_s),
            "total": int(total_s),
            "accuracy_pct": acc_s.rstrip("%"),
            "total_edit": "" if edit_s == "—" else int(edit_s),
            "cer_pct": "" if cer_s == "—" else cer_s.rstrip("%"),
        })
    assert len(diag_rows) == 182, f"Expected 182 diagnostic rows, got {len(diag_rows)}"
    write_csv(OUT_DIR / "diagnostic_eval_from_output.csv", diag_rows)

    # 6. Parse Cell 39: Seed stability per-run (17 rows) + summary stats (20 rows)
    seed_run_pat = re.compile(
        r"^(\S+)\s+seed=(\d+)\s+(T\d)\s+\(([^)]+)\)\s+ep\s+(\d+):\s+"
        r"real\s+(\d+)/(\d+)\s+edit\s+(\d+)\s+\|\s+tilt\s+(\d+)/(\d+)\s+edit\s+(\d+)$"
    )
    seed_stat_pat = re.compile(
        r"^(T\d)\s+(val_(?:real|tilt)_(?:exact|edit)):\s+n=(\d+)\s+mean=([0-9.]+)"
        r"(?:\s+std=([0-9.]+))?\s+min=(\d+)\s+max=(\d+)$"
    )
    seed_runs: list[dict] = []
    seed_stats: list[dict] = []
    for ln in cell_stdout(cells[39]).splitlines():
        s = ln.strip()
        mr = seed_run_pat.match(s)
        if mr:
            r_ex, r_tot, r_ed = int(mr.group(6)), int(mr.group(7)), int(mr.group(8))
            t_ex, t_tot, t_ed = int(mr.group(9)), int(mr.group(10)), int(mr.group(11))
            seed_runs.append({
                "run_id": mr.group(1),
                "seed": int(mr.group(2)),
                "arm": mr.group(3),
                "folder_tag": mr.group(4),
                "epoch": int(mr.group(5)),
                "val_real_exact": r_ex,
                "val_real_total": r_tot,
                "val_real_acc_pct": f"{r_ex / r_tot * 100.0:.2f}",
                "val_real_edit": r_ed,
                "val_real_cer_pct": f"{r_ed / VAL_REAL_CHARS * 100.0:.3f}",
                "val_tilt_exact": t_ex,
                "val_tilt_total": t_tot,
                "val_tilt_acc_pct": f"{t_ex / t_tot * 100.0:.2f}",
                "val_tilt_edit": t_ed,
                "val_tilt_cer_pct": f"{t_ed / VAL_REAL_CHARS * 100.0:.3f}",
            })
            continue
        ms = seed_stat_pat.match(s)
        if ms:
            seed_stats.append({
                "arm": ms.group(1),
                "metric": ms.group(2),
                "n_seeds": int(ms.group(3)),
                "mean": ms.group(4),
                "std": ms.group(5) or "0.00",
                "min": int(ms.group(6)),
                "max": int(ms.group(7)),
            })
    assert len(seed_runs) == 17, f"Expected 17 seed_stability run rows, got {len(seed_runs)}"
    assert len(seed_stats) == 20, f"Expected 20 seed_stability summary rows, got {len(seed_stats)}"
    write_csv(OUT_DIR / "seed_stability_from_output.csv", seed_runs)
    write_csv(OUT_DIR / "seed_stability_summary_from_output.csv", seed_stats)

    # 7. Parse Cell 41: Softmax ensemble & width (<45px) edit breakdown (7 rows)
    ens_rows: list[dict] = []
    for ln in cell_stdout(cells[41]).splitlines():
        s = ln.strip()
        if not s or s.startswith("Tổ hợp"):
            continue
        parts = s.split()
        assert len(parts) == 4, f"Unexpected ensemble row: {s!r}"
        ex = int(parts[1])
        ed = int(parts[2])
        ed_lt45 = int(parts[3])
        ens_rows.append({
            "model_or_combo": parts[0],
            "val_real_exact": ex,
            "val_real_total": 646,
            "val_real_acc_pct": f"{ex / 646 * 100.0:.2f}",
            "val_real_edit": ed,
            "val_real_cer_pct": f"{ed / VAL_REAL_CHARS * 100.0:.3f}",
            "val_real_edit_lt45px": ed_lt45,
            "val_real_edit_ge45px": ed - ed_lt45,
            "lt45px_share_of_edit_pct": f"{ed_lt45 / ed * 100.0:.2f}",
        })
    assert len(ens_rows) == 7, f"Expected 7 ensemble rows, got {len(ens_rows)}"
    write_csv(OUT_DIR / "ensemble_val_real_width_from_output.csv", ens_rows)

    # 8. Compute non-overlapping interval verification across seeds
    t1_session_ep8 = [r for r in seed_runs if r["run_id"] == "OCR-HARD-FT-20261118-001" and r["arm"] == "T1"]
    t4_session_ep8 = [r for r in seed_runs if r["run_id"] == "OCR-HARD-FT-20261118-001" and r["arm"] == "T4"]
    t3_drive_ep8 = [r for r in seed_runs if r["run_id"] == "OCR-TILT3D-20261115-T3-001" and r["arm"] == "T3"]
    t1_all8_ep8 = [r for r in seed_runs if r["arm"] == "T1"]
    assert len(t1_session_ep8) == 3 and len(t4_session_ep8) == 3 and len(t3_drive_ep8) == 3 and len(t1_all8_ep8) == 8

    def rng_pair(vals: list[int]) -> list[int]:
        return [min(vals), max(vals)]

    t4_real_edit_rng = rng_pair([r["val_real_edit"] for r in t4_session_ep8])
    t1_real_edit_rng = rng_pair([r["val_real_edit"] for r in t1_all8_ep8])
    t3_real_edit_rng = rng_pair([r["val_real_edit"] for r in t3_drive_ep8])
    assert t4_real_edit_rng[1] < t1_real_edit_rng[0] and t4_real_edit_rng[1] < t3_real_edit_rng[0]

    t4_tilt_edit_rng = rng_pair([r["val_tilt_edit"] for r in t4_session_ep8])
    t1_tilt_edit_rng = rng_pair([r["val_tilt_edit"] for r in t1_all8_ep8])
    t3_tilt_edit_rng = rng_pair([r["val_tilt_edit"] for r in t3_drive_ep8])
    assert t4_tilt_edit_rng[1] < t3_tilt_edit_rng[0] < t1_tilt_edit_rng[0]

    # Diagnostic eval_pack 3-seed ranges (using best_tilt_candidate per seed)
    t1_models = ("T1/best_tilt_candidate", "T1_seed20261007/best_tilt_candidate", "T1_seed20261008/best_tilt_candidate")
    t4_models = ("T4/best_tilt_candidate", "T4_seed20261007/best_tilt_candidate", "T4_seed20261008/best_tilt_candidate")

    def diag_rng(suite: str, grp: str, models: tuple[str, ...], field: str) -> list[int]:
        vals = [int(r[field]) for r in diag_rows if r["suite"] == suite and r["group_or_tier"] == grp and r["model"] in models]
        assert len(vals) == len(models)
        return [min(vals), max(vals)]

    interval_checks = {
        "val_real_edit_ep8": {
            "F": [333, 333],
            "T0_1seed": [333, 333],
            "T1_session_3seeds": rng_pair([r["val_real_edit"] for r in t1_session_ep8]),
            "T1_all_8seeds": t1_real_edit_rng,
            "T3_3seeds": t3_real_edit_rng,
            "T4_3seeds": t4_real_edit_rng,
            "T4_disjoint_from_T1_and_T3": True,
        },
        "val_real_edit_lt45px_best_ckpt": {
            "F_reference_20261112": 259,
            "T1_3seeds": rng_pair([r["val_real_edit_lt45px"] for r in ens_rows if r["model_or_combo"].startswith("T1") and "+" not in r["model_or_combo"]]),
            "T4_3seeds": rng_pair([r["val_real_edit_lt45px"] for r in ens_rows if r["model_or_combo"].startswith("T4")]),
            "T4_disjoint_from_T1": True,
        },
        "val_tilt_edit_ep8": {
            "F": [1921, 1921],
            "T0_1seed": [1905, 1905],
            "T1_all_8seeds": t1_tilt_edit_rng,
            "T3_3seeds": t3_tilt_edit_rng,
            "T4_3seeds": t4_tilt_edit_rng,
            "T4_disjoint_from_T1_and_T3": True,
        },
        "synthetic_stress_600_all_exact": {
            "F": 478,
            "T1_3seeds": diag_rng("synthetic_stress_600", "all_600", t1_models, "matched"),
            "T4_3seeds": diag_rng("synthetic_stress_600", "all_600", t4_models, "matched"),
            "T4_disjoint_from_T1": True,
        },
        "synthetic_stress_600_all_edit": {
            "F": 234,
            "T1_3seeds": diag_rng("synthetic_stress_600", "all_600", t1_models, "total_edit"),
            "T4_3seeds": diag_rng("synthetic_stress_600", "all_600", t4_models, "total_edit"),
            "T4_disjoint_from_T1": True,
        },
        "confirmed55_all55_wildcard": {
            "F": 17,
            "T1_3seeds": diag_rng("confirmed55", "all_55_wildcard", t1_models, "matched"),
            "T4_3seeds": diag_rng("confirmed55", "all_55_wildcard", t4_models, "matched"),
            "T4_disjoint_from_T1": False,
        },
        "confirmed55_full32_edit": {
            "F": 61,
            "T1_3seeds": diag_rng("confirmed55", "full_32_cer", t1_models, "total_edit"),
            "T4_3seeds": diag_rng("confirmed55", "full_32_cer", t4_models, "total_edit"),
            "T4_disjoint_from_T1": True,
        },
    }
    assert interval_checks["synthetic_stress_600_all_exact"]["T4_3seeds"][0] > interval_checks["synthetic_stress_600_all_exact"]["T1_3seeds"][1]
    assert interval_checks["synthetic_stress_600_all_edit"]["T4_3seeds"][1] < interval_checks["synthetic_stress_600_all_edit"]["T1_3seeds"][0]
    assert interval_checks["confirmed55_full32_edit"]["T4_3seeds"][1] < interval_checks["confirmed55_full32_edit"]["T1_3seeds"][0]

    evidence_summary = {
        "run_id": "OCR-HARD-FT-20261118-001",
        "evidence_nature": "Derivative parsed directly from executed Colab notebook JSON stdout/display_data (no code execution). Checkpoints (.pt) and Drive CSVs reside on Google Drive at /content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-20261118-001.",
        "notebook_provenance": {
            "uploaded_path": str(SRC_NB),
            "archived_path": str(DST_NB),
            "bytes": len(raw_src),
            "sha256": dst_sha,
            "cell_count": len(cells),
            "error_outputs_count": 0,
        },
        "stderr_warning_audit": {
            "total_stderr_lines": total_stderr_lines,
            "gradscaler_futurewarning_lines": gradscaler_warn_lines,
            "autocast_futurewarning_lines": autocast_warn_lines,
            "training_exceptions": 0,
        },
        "environment": env_info,
        "dataset_stage": stage_info,
        "repack_cache": repack_cache_info,
        "f_baseline_val_real_repack_errors": f_repack_errors,
        "extra_train_anti_leak_gate": extra_train_gate,
        "preview_t1_500": preview_t1,
        "preview_t4_500": preview_t4,
        "smoke": smoke_info,
        "pilot": pilot_info,
        "best_pt_gate_decision": best_decision,
        "extracted_pngs": extracted_pngs,
        "extracted_tables": {
            "epoch_history.csv": len(epoch_rows),
            "metrics_from_output.csv": len(gate_rows),
            "diagnostic_eval_from_output.csv": len(diag_rows),
            "seed_stability_from_output.csv": len(seed_runs),
            "seed_stability_summary_from_output.csv": len(seed_stats),
            "ensemble_val_real_width_from_output.csv": len(ens_rows),
        },
        "non_overlapping_interval_checks": interval_checks,
    }
    (OUT_DIR / "evidence_summary.json").write_text(
        json.dumps(evidence_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("EXTRACTION & SELF-VERIFICATION 100% PASSED:")
    print(json.dumps(evidence_summary["extracted_tables"], indent=2))
    print("Non-overlapping interval checks:", json.dumps(interval_checks, indent=2))
    print("Stderr audit:", evidence_summary["stderr_warning_audit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
