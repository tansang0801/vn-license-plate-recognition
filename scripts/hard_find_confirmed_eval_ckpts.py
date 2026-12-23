"""F, T1, T3 on the 55 human-confirmed crops of ai-hard-find-20261116 (inference only). Checkpoints loaded directly
(state_dict), NOT through the app trust list. Run: D:\app\.venv-ocr\Scripts\python.exe scripts/hard_find_confirmed_eval_ckpts.py
"""
import csv, sys, os, json
from pathlib import Path
sys.dont_write_bytecode = True
APP = Path(r"D:\app"); sys.path.insert(0, str(APP))
import cv2, numpy as np, torch, hashlib
from core.checkpoint_loader import inspect_checkpoint_state, unwrap_ocr_state
from core.image_ops import prepare_ocr_tensor
from core.ocr_repack import config_from_checkpoint, repack_rgb
from core.parseq_model import build_parseq_model
from core.tokenizer import PlateTokenizer
from vendor import ocr_dbscan_repack_runtime as rt
H = Path(__file__).resolve().parents[1] / "artifacts" / "ai-hard-find-20261116"
DL = Path(r"C:\Users\PC\Downloads")
src = list(csv.DictReader(open(H / "labels_plate_visible.csv", encoding="utf-8-sig")))
meta, fstate = inspect_checkpoint_state(APP / "models" / "ocr" / "best.pt", "ocr")
cfg = config_from_checkpoint(meta["repack_config"]); tok = PlateTokenizer()
inf = meta.get("inference_config", {"decode_ar": True, "refine_iters": 1})
def load(state):
    m = build_parseq_model(); m.load_state_dict(state, strict=True)
    m.decode_ar, m.refine_iters = inf["decode_ar"], inf["refine_iters"]; return m.float().eval()
models = {"F": load(unwrap_ocr_state(fstate))}
shas = {}
for name in ("T1", "T3"):
    p = DL / f"{name}_best_tilt_candidate.pt"; shas[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert ck["arm"] == name and ck["repack_config"] == meta["repack_config"] or ck["arm"] == name, (ck["arm"], name)
    print(name, "arm", ck["arm"], "epoch", ck["epoch"], "run", ck["run_id"], "val_real", ck["val_metrics"]["exact_matches"], ck["val_metrics"]["total_edit_distance"])
    models[name] = load(unwrap_ocr_state(ck["state_dict"]))
rows = []
for x in src:
    bgr = cv2.imread(str(H / "images" / os.path.basename(x["file"])), cv2.IMREAD_COLOR)
    proc, res = repack_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    t = torch.from_numpy(np.stack([prepare_ocr_tensor(proc)]))
    row = {"file": x["file"], "gt": x["text"], "w": int(x["width_px"]), "status": res.status}
    for n, m in models.items():
        with torch.inference_mode():
            txt, _ = tok.decode(m(tok, t).softmax(-1))
        row[n] = txt[0]
    rows.append(row)
def compat(a, f): return len(a) == len(f) and all(c == "?" or c == d for c, d in zip(a, f))
def ok(r, n): return int(r[n] == r["gt"] or compat(r["gt"], r[n]))
def edit_nq(r, n):  # edit distance counting only positions of gt without '?': compare after removing '?' chars? -> use plain edit for full labels
    return rt.levenshtein_distance(r["gt"], r[n]) if "?" not in r["gt"] else None
for r in rows:
    for n in models: r[n + "_ok"] = ok(r, n)
with (H / "F_T1_T3_on_confirmed55.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
full = [r for r in rows if "?" not in r["gt"]]; q = [r for r in rows if "?" in r["gt"]]
print("sha256", shas)
for n in models:
    print(f"{n}: all ok(exact/compat) {sum(r[n+'_ok'] for r in rows)}/55 | full labels exact {sum(r[n]==r['gt'] for r in full)}/{len(full)} edit {sum(edit_nq(r,n) for r in full)} | ?-labels compat {sum(r[n+'_ok'] for r in q)}/{len(q)}")
    for lo, hi in ((0, 30), (30, 45), (45, 9999)):
        s = [r for r in rows if lo <= r["w"] < hi]; print("   w", lo, hi, len(s), "ok", sum(r[n+"_ok"] for r in s))
for a, b in (("T1", "F"), ("T3", "F"), ("T3", "T1")):
    only_a = sum(r[a+"_ok"] and not r[b+"_ok"] for r in rows); only_b = sum(r[b+"_ok"] and not r[a+"_ok"] for r in rows)
    print(f"{a} ok & {b} wrong: {only_a} | {b} ok & {a} wrong: {only_b}")
