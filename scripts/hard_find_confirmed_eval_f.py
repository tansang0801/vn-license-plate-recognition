"""F (app OCR best.pt) on the 55 human-confirmed crops of ai-hard-find-20261116 (inference only; no training, no test split).
Run: D:\app\.venv-ocr\Scripts\python.exe scripts/hard_find_confirmed_eval_f.py
Writes review.csv column 3 = 'dung' (user reported all 55 labels correct), confirmed set and F results.
"""
import csv, sys, os, json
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
H = Path(__file__).resolve().parents[1] / "artifacts" / "ai-hard-find-20261116"
src = list(csv.DictReader(open(H / "labels_plate_visible.csv", encoding="utf-8-sig")))
# user confirmation (chat 2026-11-16): all 55 labels correct
with (H / "review_plate_visible" / "review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "ai_text", "dung_hay_sai"])
    for x in src: w.writerow([x["file"], x["text"], "dung"])
meta, state = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
cfg = config_from_checkpoint(meta["repack_config"]); tok = PlateTokenizer(); model = build_parseq_model()
model.load_state_dict(unwrap_ocr_state(state), strict=True)
inf = meta.get("inference_config", {"decode_ar": True, "refine_iters": 1}); model.decode_ar, model.refine_iters = inf["decode_ar"], inf["refine_iters"]
model = model.float().eval()
rows = []
for x in src:
    bgr = cv2.imread(str(H / "images" / os.path.basename(x["file"])), cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    with torch.inference_mode():
        txt, conf = tok.decode(model(tok, torch.from_numpy(np.stack([prepare_ocr_tensor(proc)]))).softmax(-1))
    rows.append({"file": x["file"], "gt": x["text"], "F": txt[0], "w": int(x["width_px"]), "h": int(x["height_px"]),
                 "status": res.status, "hard_type": x["hard_type"], "basis": x["label_basis"], "exact": int(txt[0] == x["text"]),
                 "edit": rt.levenshtein_distance(x["text"], txt[0]), "gt_has_q": int("?" in x["text"])})
with (H / "F_on_confirmed55.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def rep(name, sel):
    n = len(sel); print(f"{name}: n={n} exact={sum(r['exact'] for r in sel)} edit={sum(r['edit'] for r in sel)}")
rep("all", rows); rep("gt no ?", [r for r in rows if not r["gt_has_q"]]); rep("gt with ?", [r for r in rows if r["gt_has_q"]])
rep("w<30", [r for r in rows if r["w"] < 30]); rep("w30-44", [r for r in rows if 30 <= r["w"] < 45]); rep("w>=45", [r for r in rows if r["w"] >= 45])
rep("direct_read", [r for r in rows if r["basis"] == "direct_read"]); rep("ref_frame", [r for r in rows if r["basis"] == "ref_frame"])
for r in rows:
    if not r["exact"]: print("WRONG", r["file"][-8:-4], "gt", r["gt"], "F", r["F"], r["w"], r["status"])
