"""McNemar (exact) + width bins on val_real (646 archive8 validation crops): F vs T1 vs T3, inference only, no test split.
Run: D:\app\.venv-ocr\Scripts\python.exe scripts/val_real_mcnemar.py
"""
import csv, sys, os, json, hashlib
from math import comb
from pathlib import Path
sys.dont_write_bytecode = True
APP = Path(r"D:\app"); sys.path.insert(0, str(APP))
import cv2, numpy as np, torch
from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state
from core.image_ops import prepare_ocr_tensor
from core.ocr_repack import config_from_checkpoint, repack_rgb
from core.parseq_model import build_parseq_model
from core.tokenizer import PlateTokenizer
from vendor import ocr_dbscan_repack_runtime as rt
ROOT = Path(__file__).resolve().parents[1]; A8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
OUT = ROOT / "artifacts" / "val-real-mcnemar-20261116"; OUT.mkdir(exist_ok=True)
DL = Path(r"C:\Users\PC\Downloads")
man = {r["image_id"]: r for r in csv.DictReader(open(A8 / "manifest.csv", encoding="utf-8-sig"))}
ids = [r["image_id"] for r in csv.DictReader(open(ROOT / "artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv", encoding="utf-8-sig"))]
assert len(ids) == 646 and all(man[i]["split"] == "validation" for i in ids)
meta, fstate = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
cfg = config_from_checkpoint(meta["repack_config"]); tok = PlateTokenizer(); inf = meta.get("inference_config", {"decode_ar": True, "refine_iters": 1})
def load(state):
    m = build_parseq_model(); m.load_state_dict(state, strict=True); m.decode_ar, m.refine_iters = inf["decode_ar"], inf["refine_iters"]; return m.float().eval()
models = {"F": load(unwrap_ocr_state(fstate))}
for n in ("T1", "T3"):
    models[n] = load(unwrap_ocr_state(torch.load(DL / f"{n}_best_tilt_candidate.pt", map_location="cpu", weights_only=True)["state_dict"]))
rows = []
for i in ids:
    bgr = cv2.imread(str(A8 / man[i]["export_relative_path"]), cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    t = torch.from_numpy(np.stack([prepare_ocr_tensor(proc)])); r = {"image_id": i, "gt": man[i]["text"], "w": int(man[i]["width"]), "status": res.status}
    for n, m in models.items():
        with torch.inference_mode(): r[n] = tok.decode(m(tok, t).softmax(-1))[0][0]
        r[n + "_ok"] = int(r[n] == r["gt"]); r[n + "_edit"] = rt.levenshtein_distance(r["gt"], r[n])
    rows.append(r)
with (OUT / "val_real_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def mcnemar(a, b, sel):
    b_ = sum(r[a + "_ok"] and not r[b + "_ok"] for r in sel); c_ = sum(r[b + "_ok"] and not r[a + "_ok"] for r in sel); n = b_ + c_
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b_, c_) + 1)) / 2 ** n)
    return b_, c_, p
bins = [("<30", 0, 30), ("30-44", 30, 45), ("45-59", 45, 60), ("60-99", 60, 100), (">=100", 100, 10**6)]
res = {"checkpoint_sha256": {n: hashlib.sha256((DL / f"{n}_best_tilt_candidate.pt").read_bytes()).hexdigest() for n in ("T1", "T3")}}
for n in models:
    print(n, "exact", sum(r[n + "_ok"] for r in rows), "/", len(rows), "edit", sum(r[n + "_edit"] for r in rows))
    for name, lo, hi in bins:
        s = [r for r in rows if lo <= r["w"] < hi]; print(f"   {name:6s} n={len(s):3d} exact={sum(r[n+'_ok'] for r in s):3d} edit={sum(r[n+'_edit'] for r in s)}")
for a, b in (("T1", "F"), ("T3", "F"), ("T3", "T1")):
    x, y, p = mcnemar(a, b, rows); print(f"McNemar {a} vs {b}: only {a} right {x}, only {b} right {y}, exact two-sided p={p:.4f}")
    res[f"{a}_vs_{b}"] = {"all": [x, y, p]}
    for name, lo, hi in bins:
        x, y, p = mcnemar(a, b, [r for r in rows if lo <= r["w"] < hi]); print(f"    {name:6s} {x} / {y} p={p:.3f}"); res[f"{a}_vs_{b}"][name] = [x, y, p]
(OUT / "mcnemar.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
