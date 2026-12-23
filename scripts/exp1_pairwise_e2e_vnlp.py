"""Experiment 1: Pairwise End-to-End Pipeline Evaluation (Detection x OCR) on VNLP validation.

Runs Det {M0, M1} x OCR {M0, M2, F, T4} (plus OCR Cascade M2->M0 on fallback and ScoreMax)
on the exact same seeded 600-image VNLP validation sample (seed=20261126, NEVER test)
via D:\\app's detection_worker.py and ocr_worker.py without modifying D:\\app or original data.

Run:
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\exp1_pairwise_e2e_vnlp.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from core.image_ops import crop_image  # noqa: E402
from pipeline.client import WorkerClient  # noqa: E402

PROC = Path(
    r"D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-processing-20261005-v001"
)
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\pairwise-model-combination-20261214\exp1_e2e_vnlp")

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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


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


def load_samples(n: int, seed: int):
    meta = {}
    with open(PROC / "normalized_metadata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["image_id"]] = r
    rows = []
    with open(PROC / "master_split.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "validation":
                rows.append(r)
    rows.sort(key=lambda r: r["image_id"])
    random.Random(seed).shuffle(rows)
    rows = rows[:n] if n else rows
    out = []
    for r in rows:
        m = meta[r["image_id"]]
        img = PROC / r["image"]
        with Image.open(img) as im:
            w, h = im.size
        boxes = []
        for line in (PROC / r["label"]).read_text(encoding="utf-8").split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(x) for x in p[1:])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        out.append(
            {
                "image_id": r["image_id"],
                "path": str(img),
                "w": w,
                "h": h,
                "gt_text": norm(m["normalized_plate"]),
                "layout": m["relative_path"].split("/")[0],
                "gt_boxes": boxes,
            }
        )
    return out


def match_detections(gt_boxes, dets):
    """Greedy matching by GT order (matching benchmark_app_profiles_vnlp_val_e2e.py)."""
    used = set()
    matches = []
    for g in gt_boxes:
        best, bi = 0.0, -1
        for i, d in enumerate(dets):
            if i in used:
                continue
            v = iou(g, d["box_clipped_xyxy"])
            if v > best:
                best, bi = v, i
        if best >= 0.5:
            used.add(bi)
            matches.append((bi, best))
        else:
            matches.append((-1, best))
    fp = len(dets) - len(used)
    return matches, fp


def evaluate_combo(samples, det_records, ocr_items_by_crop, combo_name, det_name, ocr_name):
    tp = fp = fn = 0
    ious, cers, det_lats, ocr_lats = [], [], [], []
    e2e_ok = 0
    per_plate = []

    for s, drec in zip(samples, det_records):
        det_lats.append(drec["latency_ms"])
        dets = drec["detections"]
        matches, img_fp = match_detections(s["gt_boxes"], dets)
        fp += img_fp
        for bi, best_iou in matches:
            if bi >= 0:
                tp += 1
                ious.append(best_iou)
                crop_path = drec["crop_paths"][bi]
                item = ocr_items_by_crop[crop_path]
                text = norm(item["transcript"])
                c = lev(text, s["gt_text"]) / max(1, len(s["gt_text"]))
                cers.append(c)
                ok = int(text == s["gt_text"])
                e2e_ok += ok
                if item.get("per_crop_ms") is not None:
                    ocr_lats.append(item["per_crop_ms"])
                d = dets[bi]
                per_plate.append(
                    {
                        "combo": combo_name,
                        "det": det_name,
                        "ocr": ocr_name,
                        "image_id": s["image_id"],
                        "layout": s["layout"],
                        "gt": s["gt_text"],
                        "pred": text,
                        "ok": ok,
                        "iou": round(best_iou, 4),
                        "det_conf": round(d["confidence"], 4),
                        "ocr_score": round(item["score"], 4) if item.get("score") is not None else "",
                        "repack_status": item.get("repack_status", ""),
                    }
                )
            else:
                fn += 1
                cers.append(1.0)
                per_plate.append(
                    {
                        "combo": combo_name,
                        "det": det_name,
                        "ocr": ocr_name,
                        "image_id": s["image_id"],
                        "layout": s["layout"],
                        "gt": s["gt_text"],
                        "pred": "",
                        "ok": 0,
                        "iou": round(best_iou, 4),
                        "det_conf": "",
                        "ocr_score": "",
                        "repack_status": "",
                    }
                )

    gt = tp + fn
    summary = {
        "combo": combo_name,
        "det": det_name,
        "ocr": ocr_name,
        "images": len(samples),
        "gt": gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": round(tp / gt, 4) if gt else None,
        "precision": round(tp / max(1, tp + fp), 4),
        "fp_per_image": round(fp / len(samples), 4),
        "mean_iou_matched": round(statistics.mean(ious), 4) if ious else None,
        "e2e_exact": e2e_ok,
        "e2e_exact_rate": round(e2e_ok / gt, 4) if gt else None,
        "e2e_cer_mean": round(statistics.mean(cers), 4) if cers else None,
        "det_latency_ms_mean": round(statistics.mean(det_lats), 1) if det_lats else None,
        "ocr_latency_ms_mean": round(statistics.mean(ocr_lats), 1) if ocr_lats else None,
    }
    return summary, per_plate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--profile", default="standard640")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args(argv)

    det_py = str(APP / ".venv-detection" / "Scripts" / "python.exe")
    ocr_py = str(APP / ".venv-ocr" / "Scripts" / "python.exe")

    for name, p in {**DET_MODELS, **OCR_MODELS}.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint {name}: {p}")

    samples = load_samples(args.n, args.seed)
    print(f"Loaded {len(samples)} VNLP validation samples (seed={args.seed})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="exp1-e2e-"))
    try:
        det_cache = {}
        all_crop_paths_by_det = {}

        # Step 1: Run each Detection model once and save crops
        for det_name, det_ckpt in DET_MODELS.items():
            client = WorkerClient(
                APP / "workers" / "detection_worker.py",
                "detection",
                det_py,
                ["--checkpoint", str(det_ckpt), "--device", "cpu"],
            )
            init_res = client.start(300)
            print(f"[{det_name}] start: {init_res.get('status')}", flush=True)
            records = []
            crop_paths = []
            for idx, s in enumerate(samples):
                res = client.send_request(
                    {
                        "image_path": s["path"],
                        "conf": args.conf,
                        "iou": 0.7,
                        "max_det": 300,
                        "inference_profile": args.profile,
                    },
                    300,
                )
                dets = res["detections"]
                rgb = np.asarray(Image.open(s["path"]).convert("RGB"))
                cpaths = []
                for di, d in enumerate(dets):
                    cp = str(tmp / f"{det_name}-{idx}-{di}.npy")
                    np.save(cp, crop_image(rgb, d["crop_xyxy"]), allow_pickle=False)
                    cpaths.append(cp)
                    crop_paths.append(cp)
                records.append({"detections": dets, "latency_ms": res["latency_ms"], "crop_paths": cpaths})
                if (idx + 1) % 200 == 0:
                    print(f"[{det_name}] {idx + 1}/{len(samples)} images", flush=True)
            client.shutdown()
            det_cache[det_name] = records
            all_crop_paths_by_det[det_name] = crop_paths

        # Step 2: Run each OCR model on each Det model's crops (batched per 64 crops)
        ocr_results = {}  # (det_name, ocr_name) -> {crop_path: item}
        for ocr_name, ocr_ckpt in OCR_MODELS.items():
            client = WorkerClient(
                APP / "workers" / "ocr_worker.py",
                "ocr",
                ocr_py,
                ["--checkpoint", str(ocr_ckpt), "--device", "cpu"],
            )
            init_res = client.start(300)
            print(f"[{ocr_name}] start: {init_res.get('status')}", flush=True)
            for det_name, cpaths in all_crop_paths_by_det.items():
                mapping = {}
                for off in range(0, len(cpaths), 64):
                    chunk = cpaths[off : off + 64]
                    res = client.send_request({"rgb_paths": chunk}, 300)
                    per_crop_ms = res["latency_ms"] / len(chunk)
                    for cp, item in zip(chunk, res["items"]):
                        item["per_crop_ms"] = per_crop_ms
                        mapping[cp] = item
                ocr_results[(det_name, ocr_name)] = mapping
                print(f"[{ocr_name}] finished {len(cpaths)} crops from {det_name}", flush=True)
            client.shutdown()

        # Step 3: Evaluate all 2x4 combos + pairwise OCR Cascade/ScoreMax on E2E crops
        summaries = []
        all_per_plate = []
        for det_name in DET_MODELS:
            for ocr_name in OCR_MODELS:
                combo = f"{det_name} + {ocr_name}"
                s_row, rows = evaluate_combo(
                    samples,
                    det_cache[det_name],
                    ocr_results[(det_name, ocr_name)],
                    combo,
                    det_name,
                    ocr_name,
                )
                summaries.append(s_row)
                all_per_plate.extend(rows)

            # Pairwise OCR Cascade (M2 -> M0 on fallback_original, score-pick) & ScoreMax (M2, M0)
            m2_map = ocr_results[(det_name, "OCR_M2")]
            m0_map = ocr_results[(det_name, "OCR_M0")]
            cascade_map = {}
            scoremax_map = {}
            for cp in all_crop_paths_by_det[det_name]:
                it2 = m2_map[cp]
                it0 = m0_map[cp]
                s2 = it2.get("score") or 0.0
                s0 = it0.get("score") or 0.0
                # Cascade on fallback_original: only call M0 when repack fell back
                if it2.get("repack_status") == "fallback_original":
                    chosen_c = dict(it0 if s0 > s2 else it2)
                    chosen_c["per_crop_ms"] = it2["per_crop_ms"] + it0["per_crop_ms"]
                else:
                    chosen_c = dict(it2)
                cascade_map[cp] = chosen_c

                chosen_s = dict(it0 if s0 > s2 else it2)
                chosen_s["per_crop_ms"] = it2["per_crop_ms"] + it0["per_crop_ms"]
                scoremax_map[cp] = chosen_s

            s_cas, r_cas = evaluate_combo(
                samples,
                det_cache[det_name],
                cascade_map,
                f"{det_name} + Cascade(M2->M0_fb)",
                det_name,
                "Cascade(M2->M0_fb)",
            )
            s_max, r_max = evaluate_combo(
                samples,
                det_cache[det_name],
                scoremax_map,
                f"{det_name} + ScoreMax(M2,M0)",
                det_name,
                "ScoreMax(M2,M0)",
            )
            summaries.extend([s_cas, s_max])
            all_per_plate.extend(r_cas)
            all_per_plate.extend(r_max)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        meta = {
            "experiment": "Exp1 Pairwise End-to-End VNLP Validation",
            "split": "VNLP validation (seeded sample)",
            "seed": args.seed,
            "n": len(samples),
            "profile": args.profile,
            "conf": args.conf,
            "nms_iou": 0.7,
            "match_iou": 0.5,
            "checkpoints": {
                k: {"path": str(p), "sha256": sha256_file(p)}
                for k, p in {**DET_MODELS, **OCR_MODELS}.items()
            },
            "created_at": stamp,
        }
        (OUT / "summary.json").write_text(
            json.dumps({"meta": meta, "results": summaries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]))
            w.writeheader()
            w.writerows(summaries)
        with (OUT / "per_plate.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(all_per_plate[0]))
            w.writeheader()
            w.writerows(all_per_plate)

        print("\n=== EXP 1 SUMMARY ===", flush=True)
        for row in summaries:
            print(
                f"{row['combo']:32s} | TP={row['tp']} FP={row['fp']:2d} FN={row['fn']} | "
                f"P={row['precision']:.4f} R={row['recall']:.4f} | "
                f"E2E={row['e2e_exact']}/{row['gt']} ({row['e2e_exact_rate']*100:.2f}%) | "
                f"CER={row['e2e_cer_mean']:.4f} | det={row['det_latency_ms_mean']}ms ocr={row['ocr_latency_ms_mean']}ms",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
