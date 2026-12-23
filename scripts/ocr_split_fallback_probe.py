"""Inference-only probe: when CC-DBSCAN repack falls back on a squarish crop (likely two-row plate),
cut the crop at the middle and join the halves into one line. No training, no test split, no data change.
Validation is used both to build and compare variants, so any gain is optimistic.
Run: D:\\app\\.venv-ocr\\Scripts\\python.exe scripts/ocr_split_fallback_probe.py
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(r"D:\app")
sys.path.insert(0, str(APP))

import cv2
import numpy as np

ARCHIVE8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
OUT = Path(__file__).resolve().parents[1] / "artifacts" / "ocr-split-fallback-probe-20261113"


def fit_tensor(rgb, shape=(64, 192), pad=114):
    h, w = rgb.shape[:2]
    oh, ow = shape
    ratio = min(oh / h, ow / w)
    rw, rh = round(w * ratio), round(h * ratio)
    left = round((ow - rw) / 2.0 - 0.1); right = round((ow - rw) / 2.0 + 0.1)
    top = round((oh - rh) / 2.0 - 0.1); bottom = round((oh - rh) / 2.0 + 0.1)
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR) if (w, h) != (rw, rh) else rgb.copy()
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad, pad, pad))
    t = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return t * 2.0 - 1.0


def split_join(rgb, overlap=0.0, valley=False):
    h, w = rgb.shape[:2]
    mid = h // 2
    if valley:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        profile = np.abs(gray - np.median(gray)).mean(axis=1)          # "ink" per row
        lo, hi = int(h * 0.35), int(h * 0.65)
        if hi > lo:
            mid = lo + int(np.argmin(profile[lo:hi]))
    k = int(round(h * overlap))
    top = rgb[: min(h, mid + k)]
    bot = rgb[max(0, mid - k):]
    height = min(top.shape[0], bot.shape[0])
    if height < 4:
        return rgb
    top = cv2.resize(top, (w, height), interpolation=cv2.INTER_LINEAR)
    bot = cv2.resize(bot, (w, height), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([top, bot], axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state
    from core.ocr_repack import config_from_checkpoint, repack_rgb
    from core.parseq_model import build_parseq_model
    from core.tokenizer import PlateTokenizer
    from vendor import ocr_dbscan_repack_runtime as rt

    metadata, state = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
    cfg = config_from_checkpoint(metadata["repack_config"])
    tok = PlateTokenizer()
    model = build_parseq_model()
    model.load_state_dict(unwrap_ocr_state(state), strict=True)
    inf = metadata.get("inference_config", {"decode_ar": True, "refine_iters": 1})
    model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
    model = model.float().eval()

    manifest = [r for r in csv.DictReader(open(ARCHIVE8 / "manifest.csv", encoding="utf-8-sig")) if r["split"] == "validation"]
    items = []
    for r in manifest:
        bgr = cv2.imread(str(ARCHIVE8 / r["export_relative_path"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = "".join(c for c in r["text"].upper() if not c.isspace())
        items.append((r["image_id"], gt, rgb))

    def read(tensor):
        with torch.inference_mode():
            p = model(tok, torch.from_numpy(np.stack([tensor]))).softmax(-1)
            t, _ = tok.decode(p)
        return t[0]

    variants = {"A_baseline": None, "S0_split_mid": dict(overlap=0.0), "S1_split_mid_overlap6": dict(overlap=0.06),
                "S2_split_valley": dict(overlap=0.0, valley=True), "S3_split_valley_overlap6": dict(overlap=0.06, valley=True)}
    preds = {k: [] for k in variants}
    meta = []
    started = time.perf_counter()
    for iid, gt, rgb in items:
        processed, res = repack_rgb(rgb, cfg)
        h, w = rgb.shape[:2]
        fallback = res.status == "fallback_original"
        squarish = (w / h) < 2.0
        target = fallback and squarish
        base = read(fit_tensor(processed))
        meta.append({"image_id": iid, "gt": gt, "width": w, "aspect": round(w / h, 3), "fallback": int(fallback), "target": int(target)})
        preds["A_baseline"].append(base)
        for name, kw in variants.items():
            if kw is None:
                continue
            preds[name].append(read(fit_tensor(split_join(rgb, **kw))) if target else base)
    print(f"done in {time.perf_counter() - started:.0f}s")

    def score(name, mask=None):
        sel = [i for i, m in enumerate(meta) if mask is None or m[mask]]
        exact = sum(preds[name][i] == meta[i]["gt"] for i in sel)
        edit = sum(rt.levenshtein_distance(meta[i]["gt"], preds[name][i]) for i in sel)
        return {"n": len(sel), "exact": exact, "edit": edit}

    summary = {name: {"all": score(name), "target_subset": score(name, "target")} for name in variants}
    summary["n_target"] = sum(m["target"] for m in meta)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt", "width", "aspect", "fallback", "target"] + list(variants))
        for i, m in enumerate(meta):
            w.writerow([m["image_id"], m["gt"], m["width"], m["aspect"], m["fallback"], m["target"]] + [preds[k][i] for k in variants])
    for name in variants:
        s = summary[name]
        print(f"{name:26} toàn bộ: đúng {s['all']['exact']}/646 edit {s['all']['edit']:3} | tập đích ({s['target_subset']['n']}): đúng {s['target_subset']['exact']} edit {s['target_subset']['edit']}")


if __name__ == "__main__":
    main()
