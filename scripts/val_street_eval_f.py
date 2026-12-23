"""F (app OCR best.pt) on val-street crops (inference only) + comparison with AI labels (Antigravity, not human confirmed).
Run: D:\app\.venv-ocr\Scripts\python.exe scripts/val_street_eval_f.py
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
R = Path(__file__).resolve().parents[1] / "artifacts"
P = R / "val-street-20261115"; L = R / "val-street-20261115-for-labelling"
meta, state = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
cfg = config_from_checkpoint(meta["repack_config"]); tok = PlateTokenizer(); model = build_parseq_model()
model.load_state_dict(unwrap_ocr_state(state), strict=True)
inf = meta.get("inference_config", {"decode_ar": True, "refine_iters": 1}); model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
model = model.float().eval()
ans = {}
for r in csv.reader(open(L / "answers.csv", encoding="utf-8-sig")):
    if r and r[0].isdigit(): ans[int(r[0])] = ((r[1] if len(r) > 1 else "").strip().upper(), len(r) > 2 and r[2].strip() == "1")
key = {int(r["k"]): r for r in csv.DictReader(open(P / "key.csv", encoding="utf-8-sig"))}
rows = []
for k in sorted(key):
    bgr = cv2.imread(str(P / "crops" / f"{k:03d}.png"), cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    with torch.inference_mode():
        txt, conf = tok.decode(model(tok, torch.from_numpy(np.stack([prepare_ocr_tensor(proc)]))).softmax(-1))
    a, gu = ans[k]
    rows.append({"k": k, "ai": a, "ai_gave_up": int(gu or not a), "F": txt[0], "w": int(key[k]["w"]), "h": int(key[k]["h"]), "status": res.status,
                 "tilt": round(float(res.tilt_deg), 2), "group": key[k]["group"]})
with (P / "F_vs_ai.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
full = [x for x in rows if x["ai"] and "?" not in x["ai"] and not x["ai_gave_up"]]
part = [x for x in rows if x["ai"] and "?" in x["ai"]]
def compat(a, f):  # '?' matches any single char
    return len(a) == len(f) and all(c == "?" or c == d for c, d in zip(a, f))
print("full AI labels", len(full), "F agrees", sum(x["F"] == x["ai"] for x in full), "edit", sum(rt.levenshtein_distance(x["ai"], x["F"]) for x in full))
print("AI with ?", len(part), "F compatible (same length, ? any)", sum(compat(x["ai"], x["F"]) for x in part))
print("AI gave up", sum(x["ai_gave_up"] for x in rows))
for x in full:
    if x["F"] != x["ai"]: print("DIFF", x["k"], "ai", x["ai"], "F", x["F"], x["w"], x["status"])
for x in part:
    print("Q", x["k"], "ai", x["ai"], "F", x["F"], x["w"], compat(x["ai"], x["F"]))
