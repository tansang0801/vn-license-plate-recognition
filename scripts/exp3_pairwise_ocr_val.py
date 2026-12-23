"""Experiment 3: Single vs Pairwise OCR Combination (Cascade & ScoreMax) on 646 OCR validation crops.

Evaluates OCR {M0, M2, F, T4} individually and in pairwise combinations on
D:\\Plate-Data-derived\\archive8-ocr\\20261005-v001-rd (validation split ONLY, NEVER test).
Uses D:\\app\\workers\\ocr_worker.py via WorkerClient for exact app-parity preprocessing and confidence scores.

Run:
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\exp3_pairwise_ocr_val.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np
from PIL import Image

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from pipeline.client import WorkerClient  # noqa: E402

A8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
VAL_IDS_CSV = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\ocr-focused-app-runtime-20261103-001\predictions.csv")
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\pairwise-model-combination-20261214\exp3_ocr_val")

OCR_MODELS = {
    "OCR_M0": Path(r"C:\Users\PC\Downloads\model detection best\best (ocr-01-baseline-20261008).pt"),
    "OCR_M2": Path(r"C:\Users\PC\Downloads\model detection best\best_m2_dbscan_parseq.pt"),
    "OCR_F": Path(r"C:\Users\PC\Downloads\model detection best\best (ocr-03-focused-20261103).pt"),
    "OCR_T4": Path(r"D:\app\models\ocr\best.pt"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s: str) -> str:
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def score_predictions(samples, preds, name, kind, avg_latency_ms, ref_preds=None, trigger_rate=None):
    n = len(samples)
    exact = 0
    total_edit = 0
    total_chars = 0
    wins = losses = 0
    for idx, (s, p) in enumerate(zip(samples, preds)):
        gt = s["gt_text"]
        pred = p["text"]
        ed = lev(pred, gt)
        total_edit += ed
        total_chars += len(gt)
        ok = pred == gt
        exact += int(ok)
        if ref_preds is not None:
            ref_ok = ref_preds[idx]["text"] == gt
            if ok and not ref_ok:
                wins += 1
            elif ref_ok and not ok:
                losses += 1
    row = {
        "name": name,
        "kind": kind,
        "samples": n,
        "exact_matches": exact,
        "exact_acc_pct": round(100.0 * exact / n, 2),
        "total_edit": total_edit,
        "total_chars": total_chars,
        "cer_pct": round(100.0 * total_edit / total_chars, 2),
        "trigger_rate_pct": round(100.0 * trigger_rate, 1) if trigger_rate is not None else 100.0,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "vs_primary_wins": wins if ref_preds is not None else "",
        "vs_primary_losses": losses if ref_preds is not None else "",
        "mcnemar_p": round(mcnemar_exact_p(wins, losses), 4) if ref_preds is not None else "",
    }
    return row


def main() -> int:
    ocr_py = str(APP / ".venv-ocr" / "Scripts" / "python.exe")
    man = {r["image_id"]: r for r in csv.DictReader((A8 / "manifest.csv").open(encoding="utf-8-sig"))}
    ids = [r["image_id"] for r in csv.DictReader(VAL_IDS_CSV.open(encoding="utf-8-sig"))]
    assert len(ids) == 646 and all(man[i]["split"] == "validation" for i in ids)

    samples = []
    for i in ids:
        r = man[i]
        samples.append(
            {
                "image_id": i,
                "path": str(A8 / r["export_relative_path"]),
                "gt_text": norm(r["text"]),
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="exp3-ocr-"))
    try:
        for idx, s in enumerate(samples):
            npy_path = tmp / f"{idx:04d}.npy"
            rgb = np.asarray(Image.open(s["path"]).convert("RGB"))
            np.save(npy_path, rgb, allow_pickle=False)
            s["npy_path"] = str(npy_path)

        model_preds = {}
        model_lats = {}

        for mname, ckpt in OCR_MODELS.items():
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing {mname}: {ckpt}")
            client = WorkerClient(
                APP / "workers" / "ocr_worker.py",
                "ocr",
                ocr_py,
                ["--checkpoint", str(ckpt), "--device", "cpu"],
            )
            init_res = client.start(300)
            print(f"[{mname}] start: {init_res.get('status')}", flush=True)
            # Warmup 1 batch
            wres = client.send_request({"rgb_paths": [s["npy_path"] for s in samples[:16]]}, 300)
            if wres.get("status") != "success":
                raise RuntimeError(f"[{mname}] warmup failed: {wres}")
            preds = []
            lats = []
            for off in range(0, len(samples), 32):
                chunk = [s["npy_path"] for s in samples[off : off + 32]]
                res = client.send_request({"rgb_paths": chunk}, 300)
                if res.get("status") != "success":
                    raise RuntimeError(f"[{mname}] predict failed: {res}")
                per_img_ms = res["latency_ms"] / len(chunk)
                for item in res["items"]:
                    preds.append(
                        {
                            "text": norm(item["transcript"]),
                            "score": float(item["score"] or 0.0),
                            "min_char_score": float(item["min_char_score"] or 0.0),
                            "repack_status": item.get("repack_status", ""),
                            "repack_reason": item.get("repack_reason", ""),
                        }
                    )
                    lats.append(per_img_ms)
            client.shutdown()
            model_preds[mname] = preds
            model_lats[mname] = statistics.mean(lats)
            print(f"[{mname}] finished {len(preds)} crops ({model_lats[mname]:.1f} ms/crop)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Save raw per-image predictions
    raw_rows = []
    for idx, s in enumerate(samples):
        row = {"image_id": s["image_id"], "gt_text": s["gt_text"]}
        for mname in OCR_MODELS:
            p = model_preds[mname][idx]
            row[f"{mname}_text"] = p["text"]
            row[f"{mname}_exact"] = int(p["text"] == s["gt_text"])
            row[f"{mname}_score"] = round(p["score"], 4)
            row[f"{mname}_min_char"] = round(p["min_char_score"], 4)
            if p["repack_status"]:
                row[f"{mname}_repack"] = p["repack_status"]
        raw_rows.append(row)
    with (OUT / "per_crop_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0]))
        w.writeheader()
        w.writerows(raw_rows)

    summary_rows = []
    # 1. Single models
    for mname in OCR_MODELS:
        summary_rows.append(score_predictions(samples, model_preds[mname], mname, "single", model_lats[mname]))

    # 2. All 6 pairwise combinations: ScoreMax + Oracle
    names = list(OCR_MODELS.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pa, pb = model_preds[a], model_preds[b]
            scoremax = [dict(x if x["score"] >= y["score"] else y) for x, y in zip(pa, pb)]
            oracle = [
                dict(x if x["text"] == s["gt_text"] else (y if y["text"] == s["gt_text"] else x))
                for s, x, y in zip(samples, pa, pb)
            ]
            # Reference is stronger single model of the pair
            acc_a = sum(x["text"] == s["gt_text"] for s, x in zip(samples, pa))
            acc_b = sum(y["text"] == s["gt_text"] for s, y in zip(samples, pb))
            ref = pa if acc_a >= acc_b else pb
            lat_pair = model_lats[a] + model_lats[b]
            summary_rows.append(
                score_predictions(samples, scoremax, f"ScoreMax({a}, {b})", "pair_scoremax", lat_pair, ref_preds=ref)
            )
            summary_rows.append(
                score_predictions(samples, oracle, f"Oracle({a}, {b})", "pair_oracle", lat_pair, ref_preds=ref)
            )

    # 3. Conditional Cascades (Primary -> Secondary)
    cascade_specs = [
        ("OCR_M2", "OCR_M0", "fallback_only", lambda p: p["repack_status"] == "fallback_original"),
        ("OCR_M2", "OCR_M0", "score<0.90", lambda p: p["score"] < 0.90),
        ("OCR_M2", "OCR_M0", "fallback_or_score<0.90", lambda p: p["repack_status"] == "fallback_original" or p["score"] < 0.90),
        ("OCR_F", "OCR_M0", "fallback_only", lambda p: p["repack_status"] == "fallback_original"),
        ("OCR_F", "OCR_M0", "score<0.90", lambda p: p["score"] < 0.90),
        ("OCR_T4", "OCR_M0", "fallback_only", lambda p: p["repack_status"] == "fallback_original"),
        ("OCR_T4", "OCR_M0", "score<0.90", lambda p: p["score"] < 0.90),
        ("OCR_M2", "OCR_F", "score<0.92", lambda p: p["score"] < 0.92),
        ("OCR_F", "OCR_T4", "score<0.92", lambda p: p["score"] < 0.92),
        ("OCR_T4", "OCR_F", "score<0.92", lambda p: p["score"] < 0.92),
    ]
    for prim, sec, gate_name, gate_fn in cascade_specs:
        pp, sp = model_preds[prim], model_preds[sec]
        out_preds = []
        triggers = 0
        for x, y in zip(pp, sp):
            if gate_fn(x):
                triggers += 1
                out_preds.append(dict(x if x["score"] >= y["score"] else y))
            else:
                out_preds.append(dict(x))
        trig_rate = triggers / len(samples)
        eff_lat = model_lats[prim] + trig_rate * model_lats[sec]
        summary_rows.append(
            score_predictions(
                samples,
                out_preds,
                f"Cascade({prim}->{sec} | {gate_name})",
                "cascade",
                eff_lat,
                ref_preds=pp,
                trigger_rate=trig_rate,
            )
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "experiment": "Exp3 Pairwise OCR Validation (Single vs ScoreMax vs Cascade)",
        "dataset": str(A8),
        "split": "validation (646 crops, NEVER test)",
        "checkpoints": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in OCR_MODELS.items()},
        "created_at": stamp,
    }
    (OUT / "summary.json").write_text(
        json.dumps({"meta": meta, "results": summary_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)

    print("\n=== EXP 3 SUMMARY ===", flush=True)
    for r in summary_rows:
        print(
            f"{r['name']:42s} | {r['exact_matches']:3d}/646 ({r['exact_acc_pct']:5.2f}%) | "
            f"edit={r['total_edit']:3d} CER={r['cer_pct']:4.2f}% | trig={r['trigger_rate_pct']:5.1f}% | "
            f"W/L={r['vs_primary_wins']}/{r['vs_primary_losses']} (p={r['mcnemar_p']}) | {r['avg_latency_ms']}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
