"""Validation-only experiments with fixed M2 weights and image-only processing."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, r"D:\app")
sys.path.insert(0, r"D:\app\scripts")
import compare_ocr_m0_m2 as reference
from core.ocr_repack import config_from_checkpoint, repack_rgb
from core.image_ops import prepare_ocr_tensor
from core.tokenizer import PlateTokenizer
from vendor import ocr_dbscan_repack_runtime as rt

OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/ocr-m2-inference-20261103-v001"
BASELINE_CSV = Path(r"D:\app\outputs\ocr-m0-vs-m2-validation-20261102-003\paired_predictions.csv")


def jpeg95_rgb(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise ValueError("JPEG_ENCODE_FAILED")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def make_inputs(rows, cfg):
    baseline, rescued, changes = [], [], []
    for row in rows:
        bgr = cv2.imread(str(reference.DATA_ROOT / row["export_relative_path"]))
        rgb, result = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
        alternate = rgb
        changed = False
        if result.reason == "too_few_components" and min(bgr.shape[:2]) < 32:
            scale = 64 / min(bgr.shape[:2])
            enlarged = cv2.resize(bgr, (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale)),
                                  interpolation=cv2.INTER_CUBIC)
            repacked, retry = rt.repack_plate_cc_dbscan(enlarged, cfg)
            if retry.status == "repacked_two_row":
                alternate = jpeg95_rgb(repacked)
                changed = True
        baseline.append(prepare_ocr_tensor(rgb))
        rescued.append(prepare_ocr_tensor(alternate))
        changes.append(changed)
    return np.stack(baseline), np.stack(rescued), changes


def evaluate(model, tokenizer, inputs, rows, baseline_by_id, name):
    results = []
    started = time.perf_counter()
    for offset in range(0, len(rows), 16):
        images = torch.from_numpy(inputs[offset:offset + 16])
        with torch.inference_mode():
            pred, confidence = tokenizer.decode(model(tokenizer, images).softmax(-1))
        for row, text, probs in zip(rows[offset:offset + 16], pred, confidence):
            truth = row["text"]
            results.append({"image_id": row["image_id"], "gt_text": truth, "pred_text": text,
                            "exact_match": int(text == truth),
                            "edit_distance": rt.levenshtein_distance(truth, text),
                            "confidence": float(probs.mean()) if len(probs) else 0.0})
        if (offset + len(pred)) % 160 == 0 or offset + len(pred) == len(rows):
            print(name, len(results), "/646", flush=True)
    exact = sum(r["exact_match"] for r in results)
    edits = sum(r["edit_distance"] for r in results)
    summary = {"name": name, "exact_matches": exact, "total_edit_distance": edits,
               "cer": edits / sum(len(r["text"]) for r in rows),
               "eligible": exact >= 526 and edits <= 343,
               "seconds": time.perf_counter() - started,
               "wins_over_m2": sum(r["exact_match"] == 1 and int(baseline_by_id[r["image_id"]]["exact_m2"]) == 0 for r in results),
               "losses_to_m2": sum(r["exact_match"] == 0 and int(baseline_by_id[r["image_id"]]["exact_m2"]) == 1 for r in results)}
    with (OUTPUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    torch.set_num_threads(4)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = reference.validation_rows()
    if reference.compute_sha256(reference.OCR_CHECKPOINT_PATH) != reference.OCR_M2_CHECKPOINT_SHA256:
        raise ValueError("CHECKPOINT_DRIFT")
    model, metadata = reference.load_model(reference.OCR_CHECKPOINT_PATH)
    cfg = config_from_checkpoint(metadata["repack_config"])
    baseline, rescued, changes = make_inputs(rows, cfg)
    baseline_by_id = {r["image_id"]: r for r in csv.DictReader(BASELINE_CSV.open(encoding="utf-8-sig"))}
    if set(baseline_by_id) != {r["image_id"] for r in rows}:
        raise ValueError("BASELINE_COHORT_DRIFT")
    OUTPUT.mkdir(parents=True)
    print("Small crops newly repacked", sum(changes), flush=True)
    tokenizer = PlateTokenizer()
    summaries = []
    for name, ar, refine, inputs in [
        ("baseline_ar1", True, 1, baseline),
        ("ar_refine2", True, 2, baseline),
        ("nar_refine1", False, 1, baseline),
        ("small_crop_cc_upscale", True, 1, rescued),
    ]:
        model.decode_ar, model.refine_iters = ar, refine
        summary = evaluate(model, tokenizer, inputs, rows, baseline_by_id, name)
        if name == "baseline_ar1" and (summary["exact_matches"], summary["total_edit_distance"]) != (526, 345):
            raise ValueError("BASELINE_NOT_REPRODUCED")
        summaries.append(summary)
        report = {"dataset_manifest_sha256": reference.MANIFEST_SHA256,
                  "checkpoint_sha256": reference.OCR_M2_CHECKPOINT_SHA256,
                  "test_split_used": False, "small_crops_newly_repacked": sum(changes),
                  "experiments": summaries}
        (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
