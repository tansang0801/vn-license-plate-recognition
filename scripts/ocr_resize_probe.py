"""Inference-only probe: does upscaling small crops / a different resize help F on validation?

No training, no test split, no data modification. Uses the existing F checkpoint through the app code
(read-only). Variants change only the pixel pipeline before the model. Validation is also used to
compare variants, so any gain is optimistic (selection on validation).
Run: D:\\app\\.venv-ocr\\Scripts\\python.exe scripts/ocr_resize_probe.py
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
OUT = Path(__file__).resolve().parents[1] / "artifacts" / "ocr-resize-probe-20261112"


def letterbox_interp(rgb, interp, shape=(64, 192), pad=114):
    """Same geometry as core.image_ops.letterbox, with a selectable interpolation."""
    h, w = rgb.shape[:2]
    oh, ow = shape
    ratio = min(oh / h, ow / w)
    rw, rh = round(w * ratio), round(h * ratio)
    left = round((ow - rw) / 2.0 - 0.1); right = round((ow - rw) / 2.0 + 0.1)
    top = round((oh - rh) / 2.0 - 0.1); bottom = round((oh - rh) / 2.0 + 0.1)
    resized = cv2.resize(rgb, (rw, rh), interpolation=interp) if (w, h) != (rw, rh) else rgb.copy()
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad, pad, pad))
    t = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return t * 2.0 - 1.0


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
    print("validation images", len(manifest))
    images = []
    for r in manifest:
        bgr = cv2.imread(str(ARCHIVE8 / r["export_relative_path"]), cv2.IMREAD_COLOR)
        images.append((r["image_id"], "".join(c for c in r["text"].upper() if not c.isspace()), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    # variant: (name, upscale_factor_fn(width)->factor, upscale_interp, final_interp)
    L, C, LZ, A = cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4, cv2.INTER_AREA
    variants = {
        "A_baseline": (lambda w: 1, L, L),
        "B_up2_cubic": (lambda w: 2, C, L),
        "C_up3_cubic": (lambda w: 3, C, L),
        "D_up2_lanczos": (lambda w: 2, LZ, L),
        "E_up2_cubic_if_w<45": (lambda w: 2 if w < 45 else 1, C, L),
        "F_final_cubic": (lambda w: 1, L, C),
        "G_final_lanczos": (lambda w: 1, L, LZ),
        "H_up2_cubic_final_cubic": (lambda w: 2, C, C),
    }
    results, probs_store = {}, {}
    for name, (fac, up_interp, fin_interp) in variants.items():
        started = time.perf_counter()
        preds, probs_list = [], []
        for _, gt, rgb in images:
            f = fac(rgb.shape[1])
            src = cv2.resize(rgb, None, fx=f, fy=f, interpolation=up_interp) if f != 1 else rgb
            processed, _ = repack_rgb(src, cfg)
            tensor = torch.from_numpy(np.stack([letterbox_interp(processed, fin_interp)]))
            with torch.inference_mode():
                p = model(tok, tensor).softmax(-1)
                text, _ = tok.decode(p)
            preds.append(text[0]); probs_list.append(p[0].numpy())
        probs_store[name] = np.stack(probs_list)
        results[name] = preds
        exact = sum(p == g for p, (_, g, _) in zip(preds, images))
        edit = sum(rt.levenshtein_distance(g, p) for p, (_, g, _) in zip(preds, images))
        print(f"{name:26} exact {exact}/646 edit {edit} ({time.perf_counter() - started:.0f}s)", flush=True)

    # simple TTA: mean softmax of selected variants (same shapes), then decode
    def tta(names):
        mean = np.mean([probs_store[n] for n in names], axis=0)
        texts = []
        for i in range(len(images)):
            t, _ = tok.decode(torch.from_numpy(mean[i:i + 1]))
            texts.append(t[0])
        return texts
    results["T_tta_A+B+F"] = tta(["A_baseline", "B_up2_cubic", "F_final_cubic"])
    results["T_tta_A+E"] = tta(["A_baseline", "E_up2_cubic_if_w<45"])

    def bucket(w):
        return "<30" if w < 30 else "30-45" if w < 45 else "45-70" if w < 70 else ">=70"
    summary = {}
    for name, preds in results.items():
        per = {}
        for p, (_, g, rgb) in zip(preds, images):
            b = per.setdefault(bucket(rgb.shape[1]), {"n": 0, "exact": 0, "edit": 0})
            b["n"] += 1; b["exact"] += int(p == g); b["edit"] += rt.levenshtein_distance(g, p)
        total_chars = sum(len(g) for _, g, _ in images)
        edit = sum(v["edit"] for v in per.values()); exact = sum(v["exact"] for v in per.values())
        summary[name] = {"exact": exact, "edit": edit, "cer": round(edit / total_chars, 5), "by_width": per}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt", "width"] + list(results))
        for i, (iid, g, rgb) in enumerate(images):
            w.writerow([iid, g, rgb.shape[1]] + [results[n][i] for n in results])
    print(json.dumps({k: {"exact": v["exact"], "edit": v["edit"], "cer": v["cer"]} for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
