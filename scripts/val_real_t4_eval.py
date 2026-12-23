"""F vs T1 vs T3 vs T4 on val_real (646 archive8 validation crops). Inference only, NO test split.
Checkpoints are loaded directly from state_dict (not via the app trust list); D:\\app is only imported, never modified.
Run: D:\\app\\.venv-ocr\\Scripts\\python.exe -I scripts/val_real_t4_eval.py
"""
import csv, sys, json, hashlib
from math import comb
from pathlib import Path
sys.dont_write_bytecode = True
APP = Path(r"D:\app"); sys.path.insert(0, str(APP))
import cv2, numpy as np, torch
from core.checkpoint_loader import unwrap_ocr_state
from core.image_ops import prepare_ocr_tensor
from core.ocr_repack import config_from_checkpoint, repack_rgb
from core.parseq_model import build_parseq_model
from core.tokenizer import PlateTokenizer
from vendor import ocr_dbscan_repack_runtime as rt

ROOT = Path(__file__).resolve().parents[1]
A8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
OUT = ROOT / "artifacts" / "val-real-t4-20261118"; OUT.mkdir(exist_ok=True)
DL = Path(r"C:\Users\PC\Downloads")
CK = {"F": DL / "model detection best" / "best (ocr-03-focused-20261103).pt",
      "T1": DL / "T1_best_tilt_candidate.pt", "T3": DL / "T3_best_tilt_candidate.pt",
      "T4": DL / "best_tilt_candidate_T4.pt"}
EXPECT_F = "6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea"

man = {r["image_id"]: r for r in csv.DictReader(open(A8 / "manifest.csv", encoding="utf-8-sig"))}
ids = [r["image_id"] for r in csv.DictReader(open(ROOT / "artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv", encoding="utf-8-sig"))]
assert len(ids) == 646 and all(man[i]["split"] == "validation" for i in ids)

tok = PlateTokenizer(); models = {}; shas = {}; cfg = None; inf = None
for n, p in CK.items():
    shas[n] = hashlib.sha256(p.read_bytes()).hexdigest()
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if n == "F": assert shas[n] == EXPECT_F
    if cfg is None:
        cfg = config_from_checkpoint(ck["repack_config"]); inf = ck.get("inference_config", {"decode_ar": True, "refine_iters": 1})
    else:
        assert ck["repack_config"] == json.loads(json.dumps(ck["repack_config"]))
    m = build_parseq_model(); m.load_state_dict(unwrap_ocr_state(ck["state_dict"]), strict=True)
    m.decode_ar, m.refine_iters = inf["decode_ar"], inf["refine_iters"]; models[n] = m.float().eval()

rows = []
for i in ids:
    bgr = cv2.imread(str(A8 / man[i]["export_relative_path"]), cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    t = torch.from_numpy(np.stack([prepare_ocr_tensor(proc)]))
    r = {"image_id": i, "gt": man[i]["text"], "w": int(man[i]["width"]), "status": res.status}
    for n, m in models.items():
        with torch.inference_mode(): r[n] = tok.decode(m(tok, t).softmax(-1))[0][0]
        r[n + "_ok"] = int(r[n] == r["gt"]); r[n + "_edit"] = rt.levenshtein_distance(r["gt"], r[n])
    rows.append(r)
with (OUT / "val_real_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def mcnemar(a, b, sel):
    x = sum(r[a + "_ok"] and not r[b + "_ok"] for r in sel); y = sum(r[b + "_ok"] and not r[a + "_ok"] for r in sel); n = x + y
    return x, y, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n))
bins = [("<30", 0, 30), ("30-44", 30, 45), ("45-59", 45, 60), ("60-99", 60, 100), (">=100", 100, 10**6)]
gt_chars = sum(len(r["gt"]) for r in rows)
res = {"split": "validation (val_real)", "n": len(rows), "gt_chars": gt_chars, "sha256": shas, "models": {}, "mcnemar": {}}
for n in models:
    ex = sum(r[n + "_ok"] for r in rows); ed = sum(r[n + "_edit"] for r in rows)
    res["models"][n] = {"exact": ex, "acc": ex / len(rows), "edit": ed, "cer": ed / gt_chars,
                        "bins": {nm: [len(s := [r for r in rows if lo <= r["w"] < hi]), sum(r[n + "_ok"] for r in s)] for nm, lo, hi in bins}}
    print(n, f"exact {ex}/{len(rows)} ({ex/len(rows):.2%}) edit {ed} CER {ed/gt_chars:.2%}", res["models"][n]["bins"])
for a, b in (("T4", "F"), ("T4", "T1"), ("T4", "T3")):
    x, y, p = mcnemar(a, b, rows); res["mcnemar"][f"{a}_vs_{b}"] = [x, y, p]
    print(f"McNemar {a} vs {b}: only {a} right {x}, only {b} right {y}, p={p:.4f}")
(OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
