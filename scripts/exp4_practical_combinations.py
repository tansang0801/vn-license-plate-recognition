"""Experiment 4: Practical Pairwise Model Combinations for Thesis Report.

1. OCR Practical Combinations (computed directly on Exp3 646 OCR validation predictions):
   - VN Plate Syntax Guard + ScoreMax (Format+ScoreMax)
   - Two-Model Auto-Pass Consensus Gate (Agree vs Agree & score>=0.95 vs Disagree review queue)
   - Compare fairly against single-model score>=0.95 gate.
2. Detection Two-Zone Gate on street-eval (162 images, imgsz 1280):
   - High-conf M1 (>=0.45) accepted directly; borderline M1 (0.25..0.45) kept only if M0 agrees (IoU>=0.5).
   - Also check High-conf M1 (>=0.40) + borderline M1 (0.20..0.40) confirmed by M0 (>=0.25).
3. End-to-End Pairwise (Det {M0, M1} x OCR {M0, M2, F, T4} + Format/ScoreMax) on 84 real street frames
   from artifacts/ai-hard-find-20261116/frames/ (labeled target plates, NEVER test).

Run:
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\exp4_practical_combinations.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from core.image_ops import crop_image  # noqa: E402
from pipeline.client import WorkerClient  # noqa: E402

OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\pairwise-model-combination-20261214\exp4_practical")
EXP3_CSV = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\pairwise-model-combination-20261214\exp3_ocr_val\per_crop_predictions.csv")
STREET_ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
HARD_ROOT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\ai-hard-find-20261116")

DET_MODELS = {
    "Det_M0": Path(r"C:\Users\PC\Downloads\model detection best\best (det-M0-bg544-20261023).pt"),
    "Det_M1": Path(r"D:\app\models\detection\best.pt"),
}

OCR_MODELS = {
    "OCR_M0": Path(r"C:\Users\PC\Downloads\model detection best\best (ocr-01-baseline-20261008).pt"),
    "OCR_M2": Path(r"C:\Users\PC\Downloads\model detection best\best_m2_dbscan_parseq.pt"),
    "OCR_F": Path(r"C:\Users\PC\Downloads\model detection best\best (ocr-03-focused-20261103).pt"),
    "OCR_T4": Path(r"D:\app\models\ocr\best.pt"),
}

VN_PLATE_RE = re.compile(r"^(?:\d{2}[A-ZĐ]{1,2}\d{4,5}|\d{2}[A-ZĐ]\d{5,6}|[A-Z]{2}\d{4,6})$")


def norm(s: str) -> str:
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def valid_vn(s: str) -> bool:
    return bool(VN_PLATE_RE.match(s))


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def part_a_ocr_practical():
    rows = list(csv.DictReader(EXP3_CSV.open(encoding="utf-8-sig")))
    total_chars = sum(len(r["gt_text"]) for r in rows)

    # 1. Single model with confidence gate (>= 0.95)
    single_gates = []
    for m in ["OCR_M0", "OCR_M2", "OCR_F", "OCR_T4"]:
        exact_all = sum(int(r[f"{m}_exact"]) for r in rows)
        hi = [r for r in rows if float(r[f"{m}_score"]) >= 0.95]
        hi_ok = sum(int(r[f"{m}_exact"]) for r in hi)
        single_gates.append(
            {
                "config": f"Single {m} (score>=0.95 gate)",
                "overall_exact": exact_all,
                "overall_acc_pct": round(100.0 * exact_all / len(rows), 2),
                "autopass_count": len(hi),
                "autopass_cov_pct": round(100.0 * len(hi) / len(rows), 1),
                "autopass_ok": hi_ok,
                "autopass_acc_pct": round(100.0 * hi_ok / len(hi), 2),
                "autopass_error_rate_pct": round(100.0 * (len(hi) - hi_ok) / len(hi), 2),
                "review_queue_count": len(rows) - len(hi),
            }
        )

    # 2. Pairwise Consensus Gate & Format+ScoreMax
    pair_gates = []
    format_rows = []
    for a, b in [("OCR_M0", "OCR_M2"), ("OCR_M0", "OCR_F"), ("OCR_M0", "OCR_T4"), ("OCR_M2", "OCR_T4"), ("OCR_F", "OCR_T4")]:
        agree = [r for r in rows if r[f"{a}_text"] == r[f"{b}_text"]]
        agree_ok = sum(int(r[f"{a}_exact"]) for r in agree)
        agree_hi = [
            r for r in agree if float(r[f"{a}_score"]) >= 0.95 and float(r[f"{b}_score"]) >= 0.95
        ]
        agree_hi_ok = sum(int(r[f"{a}_exact"]) for r in agree_hi)
        dis = [r for r in rows if r[f"{a}_text"] != r[f"{b}_text"]]
        dis_either_ok = sum(max(int(r[f"{a}_exact"]), int(r[f"{b}_exact"])) for r in dis)

        pair_gates.append(
            {
                "pair": f"{a} + {b}",
                "agree_count": len(agree),
                "agree_cov_pct": round(100.0 * len(agree) / len(rows), 1),
                "agree_ok": agree_ok,
                "agree_acc_pct": round(100.0 * agree_ok / len(agree), 2),
                "agree_hi95_count": len(agree_hi),
                "agree_hi95_cov_pct": round(100.0 * len(agree_hi) / len(rows), 1),
                "agree_hi95_ok": agree_hi_ok,
                "agree_hi95_acc_pct": round(100.0 * agree_hi_ok / len(agree_hi), 2),
                "agree_hi95_error_rate_pct": round(100.0 * (len(agree_hi) - agree_hi_ok) / len(agree_hi), 2),
                "disagree_count": len(dis),
                "disagree_either_correct": dis_either_ok,
            }
        )

        # Format-aware + ScoreMax
        ok_fmt = 0
        ed_fmt = 0
        ok_smax = 0
        ed_smax = 0
        for r in rows:
            ta, tb = r[f"{a}_text"], r[f"{b}_text"]
            sa, sb = float(r[f"{a}_score"]), float(r[f"{b}_score"])
            gt = r["gt_text"]
            pick_smax = ta if sa >= sb else tb
            ok_smax += int(pick_smax == gt)
            ed_smax += lev(pick_smax, gt)

            va, vb = valid_vn(ta), valid_vn(tb)
            if va and not vb:
                pick_fmt = ta
            elif vb and not va:
                pick_fmt = tb
            else:
                pick_fmt = pick_smax
            ok_fmt += int(pick_fmt == gt)
            ed_fmt += lev(pick_fmt, gt)

        format_rows.append(
            {
                "pair": f"{a} + {b}",
                "scoremax_exact": ok_smax,
                "scoremax_acc_pct": round(100.0 * ok_smax / len(rows), 2),
                "scoremax_edit": ed_smax,
                "scoremax_cer_pct": round(100.0 * ed_smax / total_chars, 2),
                "format_scoremax_exact": ok_fmt,
                "format_scoremax_acc_pct": round(100.0 * ok_fmt / len(rows), 2),
                "format_scoremax_edit": ed_fmt,
                "format_scoremax_cer_pct": round(100.0 * ed_fmt / total_chars, 2),
            }
        )

    return single_gates, pair_gates, format_rows


def match_det(preds, gts, thr=0.5):
    used, tp, fp = set(), [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        best, bj = thr, -1
        for gj, g in enumerate(gts):
            if gj in used:
                continue
            v = iou(preds[pi][0], g)
            if v >= best:
                best, bj = v, gj
        if bj >= 0:
            used.add(bj)
            tp.append((pi, bj, best))
        else:
            fp.append(pi)
    fn = [j for j in range(len(gts)) if j not in used]
    return tp, fp, fn


def part_b_det_two_zone():
    from ultralytics import YOLO

    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((STREET_ROOT / "records").glob("*.json"))]
    recs = [r for r in recs if r["annotation_status"] == "complete"]

    raw_preds = {}
    lats = {}
    for imgsz in (1280,):
        for mname, ckpt in DET_MODELS.items():
            model = YOLO(str(ckpt))
            for r in recs[:2]:
                model.predict(r["source_path"], imgsz=imgsz, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu")
            preds_all = []
            t_list = []
            for r in recs:
                t0 = time.perf_counter()
                res = model.predict(r["source_path"], imgsz=imgsz, conf=0.05, iou=0.7, max_det=300, verbose=False, device="cpu")[0]
                t_list.append((time.perf_counter() - t0) * 1000.0)
                preds_all.append([(b, float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())])
            raw_preds[mname] = preds_all
            lats[mname] = statistics.mean(t_list)

    def two_zone_filter(p1, p0, hi_thr, lo_thr, m0_thr, iou_thr=0.5):
        out = []
        for b1, c1 in p1:
            if c1 >= hi_thr:
                out.append((b1, c1))
            elif c1 >= lo_thr:
                if any(iou(b1, b0) >= iou_thr for b0, c0 in p0 if c0 >= m0_thr):
                    out.append((b1, c1))
        return out

    specs = [
        ("Single Det_M1 (conf>=0.25)", lambda p1, p0: [(b, c) for b, c in p1 if c >= 0.25], lats["Det_M1"]),
        ("Consensus (M1>=0.25 & M0>=0.25)", lambda p1, p0: two_zone_filter(p1, p0, 2.0, 0.25, 0.25), lats["Det_M0"] + lats["Det_M1"]),
        ("Two-Zone (M1>=0.45 direct, 0.25..0.45 & M0>=0.25)", lambda p1, p0: two_zone_filter(p1, p0, 0.45, 0.25, 0.25), lats["Det_M0"] + lats["Det_M1"]),
        ("Two-Zone (M1>=0.40 direct, 0.20..0.40 & M0>=0.25)", lambda p1, p0: two_zone_filter(p1, p0, 0.40, 0.20, 0.25), lats["Det_M0"] + lats["Det_M1"]),
        ("Two-Zone (M1>=0.35 direct, 0.15..0.35 & M0>=0.25)", lambda p1, p0: two_zone_filter(p1, p0, 0.35, 0.15, 0.25), lats["Det_M0"] + lats["Det_M1"]),
    ]

    out_rows = []
    for name, fn, lat_ms in specs:
        tp = fp = fn_cnt = gt_cnt = 0
        for r, p1, p0 in zip(recs, raw_preds["Det_M1"], raw_preds["Det_M0"]):
            gts = [o["bbox_xyxy"] for o in r["objects"] if o["class_id"] == 0]
            preds = fn(p1, p0)
            m_tp, m_fp, m_fn = match_det(preds, gts)
            tp += len(m_tp)
            fp += len(m_fp)
            fn_cnt += len(m_fn)
            gt_cnt += len(gts)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn_cnt) if (tp + fn_cnt) else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
        out_rows.append(
            {
                "strategy": name,
                "imgsz": 1280,
                "tp": tp,
                "fp": fp,
                "fn": fn_cnt,
                "precision": round(p, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "fp_per_image": round(fp / len(recs), 3),
                "latency_ms": round(lat_ms, 1),
            }
        )
    return out_rows


def part_c_hard_frames_e2e():
    rows = list(csv.DictReader((HARD_ROOT / "labels.csv").open(encoding="utf-8-sig")))
    samples = []
    for r in rows:
        t = norm(r["text"])
        ff = r["frame_file"]
        fpath = HARD_ROOT / "frames" / ff if ff else None
        if t and "?" not in r["text"] and fpath and fpath.is_file():
            samples.append(
                {
                    "file": r["file"],
                    "frame_file": ff,
                    "path": str(fpath),
                    "gt_text": t,
                    "rows": r["rows"],
                    "hard_type": r["hard_type"],
                }
            )
    print(f"[Part C] Loaded {len(samples)} real street/hard frames with clean target plate GT", flush=True)

    det_py = str(APP / ".venv-detection" / "Scripts" / "python.exe")
    ocr_py = str(APP / ".venv-ocr" / "Scripts" / "python.exe")
    tmp = Path(tempfile.mkdtemp(prefix="exp4-hard-"))
    results = []
    try:
        for profile in ("standard640", "standard1280"):
            det_cache = {}
            crop_paths_by_det = {}
            for dname, dckpt in DET_MODELS.items():
                cli = WorkerClient(
                    APP / "workers" / "detection_worker.py",
                    "detection",
                    det_py,
                    ["--checkpoint", str(dckpt), "--device", "cpu"],
                )
                cli.start(300)
                recs = []
                all_cp = []
                for idx, s in enumerate(samples):
                    res = cli.send_request(
                        {"image_path": s["path"], "conf": 0.25, "iou": 0.7, "max_det": 300, "inference_profile": profile},
                        300,
                    )
                    dets = res["detections"]
                    rgb = np.asarray(Image.open(s["path"]).convert("RGB"))
                    cps = []
                    for di, d in enumerate(dets):
                        cp = str(tmp / f"{profile}-{dname}-{idx}-{di}.npy")
                        np.save(cp, crop_image(rgb, d["crop_xyxy"]), allow_pickle=False)
                        cps.append(cp)
                        all_cp.append(cp)
                    recs.append({"detections": dets, "latency_ms": res["latency_ms"], "crop_paths": cps})
                cli.shutdown()
                det_cache[dname] = recs
                crop_paths_by_det[dname] = all_cp
                print(f"[{profile}] {dname}: total crops={len(all_cp)}", flush=True)

            ocr_res = {}
            for oname, ockpt in OCR_MODELS.items():
                cli = WorkerClient(
                    APP / "workers" / "ocr_worker.py",
                    "ocr",
                    ocr_py,
                    ["--checkpoint", str(ockpt), "--device", "cpu"],
                )
                cli.start(300)
                for dname, cpaths in crop_paths_by_det.items():
                    mapping = {}
                    for off in range(0, len(cpaths), 32):
                        chunk = cpaths[off : off + 32]
                        res = cli.send_request({"rgb_paths": chunk}, 300)
                        per_ms = res["latency_ms"] / len(chunk)
                        for cp, it in zip(chunk, res["items"]):
                            it["per_crop_ms"] = per_ms
                            mapping[cp] = it
                    ocr_res[(dname, oname)] = mapping
                cli.shutdown()

            for dname in DET_MODELS:
                recs = det_cache[dname]
                total_dets = sum(len(r["detections"]) for r in recs)
                frames_with_det = sum(1 for r in recs if r["detections"])
                det_lat = statistics.mean(r["latency_ms"] for r in recs)

                # Single OCR models + Pairwise Format+ScoreMax(M0, M2) and (M0, T4)
                eval_modes = [(oname, ocr_res[(dname, oname)]) for oname in OCR_MODELS]
                for a, b, label in [
                    ("OCR_M0", "OCR_M2", "Format+ScoreMax(M0,M2)"),
                    ("OCR_M0", "OCR_T4", "Format+ScoreMax(M0,T4)"),
                    ("OCR_M2", "OCR_T4", "Format+ScoreMax(M2,T4)"),
                ]:
                    comb_map = {}
                    ma, mb = ocr_res[(dname, a)], ocr_res[(dname, b)]
                    for cp in crop_paths_by_det[dname]:
                        ia, ib = ma[cp], mb[cp]
                        ta, tb = norm(ia["transcript"]), norm(ib["transcript"])
                        sa, sb = float(ia["score"] or 0.0), float(ib["score"] or 0.0)
                        va, vb = valid_vn(ta), valid_vn(tb)
                        if va and not vb:
                            chosen = dict(ia)
                        elif vb and not va:
                            chosen = dict(ib)
                        else:
                            chosen = dict(ia if sa >= sb else ib)
                        chosen["per_crop_ms"] = ia["per_crop_ms"] + ib["per_crop_ms"]
                        comb_map[cp] = chosen
                    eval_modes.append((label, comb_map))

                for oname, omap in eval_modes:
                    hits = 0
                    near1 = 0
                    ocr_lats = []
                    for s, r in zip(samples, recs):
                        preds = []
                        for cp in r["crop_paths"]:
                            it = omap[cp]
                            preds.append(norm(it["transcript"]))
                            ocr_lats.append(it["per_crop_ms"])
                        gt = s["gt_text"]
                        if any(p == gt for p in preds):
                            hits += 1
                        if preds and min(lev(p, gt) for p in preds) <= 1:
                            near1 += 1
                    results.append(
                        {
                            "profile": profile,
                            "combo": f"{dname} + {oname}",
                            "det": dname,
                            "ocr": oname,
                            "frames": len(samples),
                            "frames_with_det": frames_with_det,
                            "total_dets": total_dets,
                            "dets_per_frame": round(total_dets / len(samples), 2),
                            "target_exact_hits": hits,
                            "target_hit_rate_pct": round(100.0 * hits / len(samples), 2),
                            "target_within_1_edit": near1,
                            "det_latency_ms": round(det_lat, 1),
                            "ocr_latency_ms_per_crop": round(statistics.mean(ocr_lats), 1) if ocr_lats else 0.0,
                        }
                    )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    single_gates, pair_gates, format_rows = part_a_ocr_practical()
    write_csv(OUT / "ocr_single_gates.csv", single_gates)
    write_csv(OUT / "ocr_pair_consensus_gates.csv", pair_gates)
    write_csv(OUT / "ocr_format_scoremax.csv", format_rows)

    print("\n=== PART A1: OCR SINGLE GATE vs PAIRWISE CONSENSUS GATE (646 val) ===")
    for r in single_gates:
        print(f"{r['config']:32s} | autopass={r['autopass_ok']}/{r['autopass_count']} ({r['autopass_acc_pct']}%, cov={r['autopass_cov_pct']}%) | err_rate={r['autopass_error_rate_pct']}%")
    for r in pair_gates:
        print(f"{r['pair']:18s} | Agree={r['agree_ok']}/{r['agree_count']} ({r['agree_acc_pct']}%, cov={r['agree_cov_pct']}%) | Agree&>=0.95={r['agree_hi95_ok']}/{r['agree_hi95_count']} ({r['agree_hi95_acc_pct']}%, cov={r['agree_hi95_cov_pct']}%, err={r['agree_hi95_error_rate_pct']}%)")

    print("\n=== PART A2: FORMAT+SCOREMAX (646 val) ===")
    for r in format_rows:
        print(f"{r['pair']:18s} | ScoreMax={r['scoremax_exact']}/646 ({r['scoremax_acc_pct']}%, edit={r['scoremax_edit']}) | Format+ScoreMax={r['format_scoremax_exact']}/646 ({r['format_scoremax_acc_pct']}%, edit={r['format_scoremax_edit']})")

    det_twozone = part_b_det_two_zone()
    write_csv(OUT / "det_street_two_zone.csv", det_twozone)
    print("\n=== PART B: DETECTION TWO-ZONE GATE (162 street-eval, imgsz 1280) ===")
    for r in det_twozone:
        print(f"{r['strategy']:52s} | TP={r['tp']} FP={r['fp']:3d} FN={r['fn']} | P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} | {r['latency_ms']}ms")

    hard_e2e = part_c_hard_frames_e2e()
    write_csv(OUT / "hard_street_frames_e2e.csv", hard_e2e)
    print("\n=== PART C: REAL STREET FRAMES E2E (84 labeled target plates) ===")
    for r in hard_e2e:
        print(f"{r['profile']:12s} | {r['combo']:34s} | dets/img={r['dets_per_frame']:4.2f} | hit={r['target_exact_hits']:2d}/84 ({r['target_hit_rate_pct']:5.2f}%) | <=1edit={r['target_within_1_edit']:2d}")

    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "ocr_single_gates": single_gates,
        "ocr_pair_consensus_gates": pair_gates,
        "ocr_format_scoremax": format_rows,
        "det_street_two_zone": det_twozone,
        "hard_street_frames_e2e": hard_e2e,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
