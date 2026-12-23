"""Run the OCR models ONCE on the locked archive8 test split (654 real crops).

Steps (for the thesis report):
  1. Check dataset manifest SHA, the 654 test rows, image SHA per file and that no
     test image / group / transcript also appears in train or validation.
  2. Write a pre-registration file BEFORE any test image is decoded: primary model
     (F, the app model chosen on validation), the other reported rows, metrics.
  3. Validation gate: every model must reproduce its recorded validation result
     (exact matches and total edit distance on the 646 crops). Otherwise stop.
  4. Run all models on test with the same preprocessing as the app
     (CC-DBSCAN repack -> JPEG q95 roundtrip -> fit-pad 64x192 for M2/F).
  5. Save metrics, paired McNemar tests vs M0, bootstrap 95% CI, per-image CSV,
     and append one line to the access log.
Nothing in the dataset folder is modified. Test labels are source labels
(not human-reviewed) and must not be edited after seeing these results.

  D:\\app\\.venv-ocr\\Scripts\\python.exe -X utf8 scripts\\evaluate_ocr_test_holdout.py --i-understand-test-is-final
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.checkpoint_loader import compute_sha256, inspect_checkpoint_state, unwrap_ocr_state  # noqa: E402
from core.image_ops import prepare_ocr_tensor  # noqa: E402
from core.ocr_repack import config_from_checkpoint, repack_rgb  # noqa: E402
from core.parseq_model import build_parseq_model  # noqa: E402
from core.tokenizer import PlateTokenizer  # noqa: E402
from vendor.ocr_dbscan_repack_runtime import levenshtein_distance, normalize_plate_transcript  # noqa: E402

DATA_ROOT = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
MANIFEST_SHA256 = "b386faefc3073a201a95501ee07cfdd5b3a0cfbe5c6467ad4ad36fe082c40a44"
CKPT_DIR = Path(r"C:\Users\PC\Downloads\model detection best")
OUT_ROOT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\test-holdout-results")
ACCESS_LOG = OUT_ROOT / "ocr_holdout_access.jsonl"
BATCH_SIZE = 16
BOOTSTRAP = 2000
SEED = 20261110

# name, file, sha256, refine_iters, uses repack, recorded validation (exact, edit)
MODELS = [
    dict(name="F", role="primary (app model, chosen on validation by lowest CER)",
         path=APP / "models" / "ocr" / "best.pt",
         sha256="6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea",
         refine_iters=1, repack=True, val_exact=523, val_edit=333),
    dict(name="M2_refine2", role="second candidate (best_balanced on validation)",
         path=CKPT_DIR / "best_m2_dbscan_parseq.pt",
         sha256="4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5",
         refine_iters=2, repack=True, val_exact=526, val_edit=340),
    dict(name="M2", role="CC-DBSCAN repack, default decoder (clustering effect vs M0)",
         path=CKPT_DIR / "best_m2_dbscan_parseq.pt",
         sha256="4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5",
         refine_iters=1, repack=True, val_exact=526, val_edit=345),
    dict(name="M0", role="baseline PARSeq-Ti, whole crop, no clustering",
         path=CKPT_DIR / "best (ocr-01-baseline-20261008).pt",
         sha256="e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a",
         refine_iters=1, repack=False, val_exact=514, val_edit=343),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_rows():
    manifest = DATA_ROOT / "manifest.csv"
    if compute_sha256(manifest) != MANIFEST_SHA256:
        raise SystemExit("MANIFEST_DRIFT")
    with manifest.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "exported"]
    by = {s: sorted([r for r in rows if r["split"] == s and r["source_kind"] == "cropped"],
                    key=lambda r: r["image_id"]) for s in ("train", "validation", "test")}
    train_all = [r for r in rows if r["split"] == "train"]
    if len(by["validation"]) != 646 or len(by["test"]) != 654:
        raise SystemExit("COHORT_DRIFT")
    seen = train_all + by["validation"]
    leak = {
        "test_sha_in_train_val": sum(r["image_sha256"] in {o["image_sha256"] for o in seen} for r in by["test"]),
        "test_group_in_train_val": sum(r["group_id"] in {o["group_id"] for o in seen} for r in by["test"]),
        "test_text_in_train_val": sum(r["text"] in {o["text"] for o in seen} for r in by["test"]),
    }
    if any(leak.values()):
        raise SystemExit(f"LEAK_CHECK_FAILED {leak}")
    return by["validation"], by["test"], leak


def verify_images(rows, split):
    for r in rows:
        p = DATA_ROOT / r["export_relative_path"]
        if not p.is_file() or compute_sha256(p) != r["image_sha256"]:
            raise SystemExit(f"{split.upper()}_IMAGE_DRIFT {r['image_id']}")
        if normalize_plate_transcript(r["text"]) != r["text"]:
            raise SystemExit(f"{split.upper()}_TEXT_DRIFT {r['image_id']}")


def load_model(spec):
    if compute_sha256(spec["path"]) != spec["sha256"]:
        raise SystemExit(f"CHECKPOINT_DRIFT {spec['name']}")
    meta, state = inspect_checkpoint_state(spec["path"], "ocr")
    model = build_parseq_model()
    model.load_state_dict(unwrap_ocr_state(state), strict=True)
    model.decode_ar = True
    model.refine_iters = spec["refine_iters"]
    model.float().eval()
    repack = config_from_checkpoint(meta["repack_config"]) if spec["repack"] else None
    if spec["repack"] != (meta.get("repack_method") == "dbscan_repack"):
        raise SystemExit(f"REPACK_MISMATCH {spec['name']}")
    return model, repack, meta


def run(model, repack, rows, tokenizer, label):
    out, prep_s, fwd_s = [], 0.0, 0.0
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        tensors, status = [], []
        for r in batch:
            t0 = time.perf_counter()
            bgr = cv2.imread(str(DATA_ROOT / r["export_relative_path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit("DECODE_FAILED " + r["image_id"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if repack is None:
                st = ("original", "no_repack_model")
            else:
                rgb, res = repack_rgb(rgb, repack)
                st = (res.status, res.reason)
            tensors.append(prepare_ocr_tensor(rgb))
            status.append(st)
            prep_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        with torch.inference_mode():
            preds, _ = tokenizer.decode(model(tokenizer, torch.from_numpy(np.stack(tensors))).softmax(-1))
        fwd_s += time.perf_counter() - t0
        if len(preds) != len(batch):
            raise SystemExit("PREDICTION_COUNT_DRIFT")
        for r, p, (s, why) in zip(batch, preds, status):
            out.append(dict(image_id=r["image_id"], gt_text=r["text"], pred_text=p,
                            exact=int(p == r["text"]), edit_distance=levenshtein_distance(r["text"], p),
                            gt_len=len(r["text"]), width=int(r["width"]), height=int(r["height"]),
                            repack_status=s, repack_reason=why))
        done = start + len(batch)
        if done % 160 == 0 or done == len(rows):
            print(f"  {label}: {done}/{len(rows)}", flush=True)
    n = len(rows)
    return out, dict(preprocess_ms_per_image=prep_s / n * 1000,
                     forward_ms_per_image_batch16=fwd_s / n * 1000,
                     total_ms_per_image=(prep_s + fwd_s) / n * 1000)


def metrics(rows):
    exact = sum(r["exact"] for r in rows)
    edit = sum(r["edit_distance"] for r in rows)
    chars = sum(r["gt_len"] for r in rows)
    return dict(samples=len(rows), exact_matches=exact, exact_accuracy=exact / len(rows),
                edit_distance=edit, total_gt_chars=chars, cer=edit / chars)


def bootstrap_ci(rows, rng):
    n = len(rows)
    ex = np.array([r["exact"] for r in rows], dtype=float)
    ed = np.array([r["edit_distance"] for r in rows], dtype=float)
    ln = np.array([r["gt_len"] for r in rows], dtype=float)
    accs, cers = [], []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        accs.append(ex[idx].mean())
        cers.append(ed[idx].sum() / ln[idx].sum())
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return dict(exact_accuracy_ci95=q(accs), cer_ci95=q(cers), resamples=BOOTSTRAP)


def paired(a_rows, b_rows, rng):
    """b vs a on the same images: McNemar exact test and bootstrap CI of the CER difference."""
    wins = sum(b["exact"] and not a["exact"] for a, b in zip(a_rows, b_rows))
    losses = sum(a["exact"] and not b["exact"] for a, b in zip(a_rows, b_rows))
    d = wins + losses
    p = min(1.0, 2 * sum(math.comb(d, k) for k in range(min(wins, losses) + 1)) / 2 ** d) if d else 1.0
    n = len(a_rows)
    ea = np.array([r["edit_distance"] for r in a_rows], float)
    eb = np.array([r["edit_distance"] for r in b_rows], float)
    ln = np.array([r["gt_len"] for r in a_rows], float)
    diffs = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs.append((eb[idx].sum() - ea[idx].sum()) / ln[idx].sum())
    return dict(fixed_by_b=wins, broken_by_b=losses, discordant=d, mcnemar_exact_p=p,
                edit_distance_diff=int(eb.sum() - ea.sum()),
                cer_diff_b_minus_a=float((eb.sum() - ea.sum()) / ln.sum()),
                cer_diff_ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])


def by_status(rows):
    keys = sorted({r["repack_status"] for r in rows})
    return {k: metrics([r for r in rows if r["repack_status"] == k]) for k in keys}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args(argv)
    if not a.i_understand_test_is_final:
        print("Thiếu --i-understand-test-is-final. Test chỉ chạy để báo cáo cuối, không để chọn model.")
        return 1
    torch.set_num_threads(4)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUT_ROOT / f"ocr-test-{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    print("1) Kiểm manifest, cohort, leakage, ảnh validation", flush=True)
    val_rows, test_rows, leak = load_rows()
    verify_images(val_rows, "validation")

    prereg = dict(schema="ocr-test-preregistration/1", written_at=now(),
                  primary_model="F", selection_basis="validation only; test not used to choose",
                  models=[{k: str(v) for k, v in m.items()} for m in MODELS],
                  metrics="exact plate accuracy; CER = total edit distance / total GT chars",
                  test_labels="archive8 source labels, not human-reviewed; must not be edited after this run",
                  dataset=dict(root=str(DATA_ROOT), manifest_sha256=MANIFEST_SHA256,
                               test_images=len(test_rows), leak_check=leak))
    (out / "preregistration.json").write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")

    tokenizer = PlateTokenizer()
    loaded = {}
    print("2) Gate validation: mỗi model phải tái lập đúng số đã ghi", flush=True)
    val_check = {}
    for spec in MODELS:
        model, repack, meta = load_model(spec)
        loaded[spec["name"]] = (model, repack, meta)
        rows, _ = run(model, repack, val_rows, tokenizer, f"val {spec['name']}")
        m = metrics(rows)
        ok = m["exact_matches"] == spec["val_exact"] and m["edit_distance"] == spec["val_edit"]
        val_check[spec["name"]] = dict(expected=[spec["val_exact"], spec["val_edit"]],
                                       got=[m["exact_matches"], m["edit_distance"]], ok=ok)
        print(f"  {spec['name']}: {m['exact_matches']}/646, edit {m['edit_distance']} -> {'OK' if ok else 'LỆCH'}", flush=True)
    (out / "validation-gate.json").write_text(json.dumps(val_check, indent=2), encoding="utf-8")
    if not all(v["ok"] for v in val_check.values()):
        print("Gate validation không đạt. Dừng, chưa mở ảnh test.")
        return 2

    print("3) Mở tập test (một lần)", flush=True)
    verify_images(test_rows, "test")
    with ACCESS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(at=now(), event="ocr_test_opened", run=out.name,
                                 models=[m["name"] for m in MODELS], images=len(test_rows),
                                 manifest_sha256=MANIFEST_SHA256), ensure_ascii=False) + "\n")

    rng = np.random.default_rng(SEED)
    results, preds = {}, {}
    for spec in MODELS:
        model, repack, meta = loaded[spec["name"]]
        rows, timing = run(model, repack, test_rows, tokenizer, f"test {spec['name']}")
        preds[spec["name"]] = rows
        results[spec["name"]] = dict(role=spec["role"], sha256=spec["sha256"], refine_iters=spec["refine_iters"],
                                     repack=spec["repack"], epoch=meta.get("human_epoch"),
                                     metrics=metrics(rows), ci=bootstrap_ci(rows, rng),
                                     by_repack_status=by_status(rows), timing_cpu=timing)
    comparisons = {f"{b}_vs_M0": paired(preds["M0"], preds[b], rng) for b in ("F", "M2", "M2_refine2")}
    comparisons["F_vs_M2_refine2"] = paired(preds["M2_refine2"], preds["F"], rng)

    summary = dict(schema="ocr-test-results/1", finished_at=now(), run=out.name,
                   dataset=prereg["dataset"], test_labels=prereg["test_labels"],
                   device="cpu", torch_threads=4, batch_size=BATCH_SIZE, bootstrap_seed=SEED,
                   validation_gate=val_check, results=results, paired=comparisons)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    names = [m["name"] for m in MODELS]
    with (out / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt_text", "width", "height"] +
                   [f"{n}_{c}" for n in names for c in ("pred", "exact", "edit", "repack_status", "repack_reason")])
        for i, base in enumerate(preds["M0"]):
            row = [base["image_id"], base["gt_text"], base["width"], base["height"]]
            for n in names:
                r = preds[n][i]
                assert r["image_id"] == base["image_id"]
                row += [r["pred_text"], r["exact"], r["edit_distance"], r["repack_status"], r["repack_reason"]]
            w.writerow(row)
    with ACCESS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(at=now(), event="ocr_test_finished", run=out.name), ensure_ascii=False) + "\n")
    for n in names:
        m = results[n]["metrics"]
        print(f"{n}: {m['exact_matches']}/{m['samples']} ({m['exact_accuracy']:.2%}), "
              f"edit {m['edit_distance']}/{m['total_gt_chars']}, CER {m['cer']:.2%}", flush=True)
    print("OUTPUT", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
