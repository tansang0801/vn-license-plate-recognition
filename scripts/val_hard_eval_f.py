"""Run F (app OCR best.pt, inference only) on the val_hard crops whose AI label is complete and equals the VNLP filename string.
Not a test-set use; labels are AI-assisted (not human-confirmed). Usage: D:\app\.venv-ocr\Scripts\python.exe scripts/val_hard_eval_f.py
"""
import csv, sys, json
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
D = Path(__file__).resolve().parents[1] / "artifacts" / "val-hard-20261115"
meta, state = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
cfg = config_from_checkpoint(meta["repack_config"]); tok = PlateTokenizer(); model = build_parseq_model()
model.load_state_dict(unwrap_ocr_state(state), strict=True)
inf = meta.get("inference_config", {"decode_ar": True, "refine_iters": 1}); model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
model = model.float().eval()
key = {int(r["k"]): r for r in csv.DictReader(open(D / "key_private.csv", encoding="utf-8-sig"))}
cmp_ = [r for r in csv.DictReader(open(D / "compare_ai_vs_filename.csv", encoding="utf-8-sig")) if r["nhom"] == "khop"]
rows = []
for r in cmp_:
    k = int(r["k"]); bgr = cv2.imread(key[k]["crop"], cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    with torch.inference_mode():
        txt, _ = tok.decode(model(tok, torch.from_numpy(np.stack([prepare_ocr_tensor(proc)]))).softmax(-1))
    gt = r["ai"]; p = txt[0]
    rows.append({"k": k, "gt": gt, "pred": p, "exact": int(p == gt), "edit": rt.levenshtein_distance(gt, p), "w": int(r["w"]), "h": int(r["h"]),
                 "stratum": r["stratum"], "status": res.status, "tilt": round(float(res.tilt_deg), 2)})
with (D / "F_on_val_hard.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def summ(sel): return {"n": len(sel), "exact": sum(x["exact"] for x in sel), "edit": sum(x["edit"] for x in sel)}
out = {"all": summ(rows)}
for name, f in {"w<45": lambda x: x["w"] < 45, "45<=w<70": lambda x: 45 <= x["w"] < 70, "w>=70": lambda x: x["w"] >= 70,
                "tilt>=6": lambda x: abs(x["tilt"]) >= 6, "status_repacked": lambda x: x["status"] == "repacked_two_row",
                "status_fallback": lambda x: x["status"] == "fallback_original"}.items():
    out[name] = summ([x for x in rows if f(x)])
print(json.dumps(out, ensure_ascii=False, indent=1))
for x in rows:
    if not x["exact"]: print(x["k"], x["gt"], x["pred"], x["w"], x["status"])
