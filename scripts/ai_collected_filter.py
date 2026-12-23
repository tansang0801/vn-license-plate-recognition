"""Filter the AI-collected set (copy, original untouched) and check near-duplicates against our other image sets by dHash.
Outputs: artifacts/ai-collected-filtered-20261115/ (images/, labels.csv, dropped.csv, hash_matches.csv, manual_check.csv)
Read-only on all sources. No training.
"""
import csv, glob, random, shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "ai-collected-1000-20261115"
OUT = ROOT / "artifacts" / "ai-collected-filtered-20261115"
A8 = Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd")
REMOVE = {24,25,26,33,44,80,114,115,116,120,121,123,140,141,146,147,162,165,167,192,207,217,235,188}
SUSPECT = {54,79,86,181,185,191,198,179,161,215,149,151,156,171,180,209,233,174,136,131,206,212,223,221,184,2,190,67}
(OUT / "images").mkdir(parents=True, exist_ok=True)

def dh(im, n=8):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).flatten()

def pack(b): return int("".join("1" if v else "0" for v in b), 2)

rows = list(csv.DictReader(open(SRC / "labels.csv", encoding="utf-8-sig")))
keep, dropped = [], []
for r in rows:
    k = int(r["file"][-8:-4])
    (dropped if k in REMOVE else keep).append(r)
for r in keep:
    shutil.copy2(SRC / r["file"], OUT / r["file"])
fn = list(rows[0].keys()) + ["audit_status"]
with (OUT / "labels.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fn); w.writeheader()
    for r in keep:
        k = int(r["file"][-8:-4])
        w.writerow({**r, "audit_status": "nghi_sai_can_kiem_tay" if k in SUSPECT else "chua_kiem_thu_cong"})
with (OUT / "dropped.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(dropped)
print("kept", len(keep), "dropped", len(dropped))

# reference hashes
refs = []   # (name, packed hash)
def add(name, path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is not None: refs.append((name, pack(dh(im))))
man = list(csv.DictReader(open(A8 / "manifest.csv", encoding="utf-8-sig")))
for m in man:
    if m.get("export_relative_path"): add("archive8/" + m["split"] + "/" + m["image_id"][:10], A8 / m["export_relative_path"])
for p in glob.glob(str(ROOT / "artifacts" / "val-hard-pool-20261115" / "yolo_crops" / "*.png")): add("vnlp_pool/" + Path(p).name, p)
for p in glob.glob(str(ROOT / "artifacts" / "val-hard-pool-20261115" / "gt_crops" / "*.png")): add("vnlp_pool_gt/" + Path(p).name, p)
for p in glob.glob(str(ROOT / "artifacts" / "ocr-pipeline-probe-20261113" / "yolo_crops" / "*.png")): add("vnlp_probe/" + Path(p).name, p)
for p in glob.glob(str(ROOT / "artifacts" / "val-street-20261115" / "crops" / "*.png")): add("val-street/" + Path(p).name, p)
print("reference images", len(refs), {k: sum(n.startswith(k) for n, _ in refs) for k in ("archive8", "vnlp_pool/", "vnlp_pool_gt", "vnlp_probe", "val-street")})
names = [n for n, _ in refs]; hv = np.array([h for _, h in refs], dtype=np.uint64)
pc = np.vectorize(lambda x: bin(int(x)).count("1"))
matches = []
for r in keep:
    h = np.uint64(pack(dh(cv2.imread(str(SRC / r["file"]), cv2.IMREAD_COLOR))))
    d = pc(hv ^ h)
    for i in np.where(d <= 8)[0]:
        matches.append({"file": r["file"], "text": r["text"], "ref": names[i], "hamming": int(d[i])})
with (OUT / "hash_matches.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "text", "ref", "hamming"]); w.writeheader(); w.writerows(matches)
print("hash matches (<=8 of 64):", len(matches), "files:", len({m['file'] for m in matches}))
# manual check list: all suspects + 50 random 'high' not suspect
high = [r for r in keep if r["confidence"] == "high" and int(r["file"][-8:-4]) not in SUSPECT]
sample = random.Random(20261115).sample(high, 50)
with (OUT / "manual_check.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "text_hien_tai", "nhom", "text_dung (điền nếu sai)", "loai (1 nếu loại)"])
    for r in keep:
        k = int(r["file"][-8:-4])
        if k in SUSPECT: w.writerow([r["file"], r["text"], "nghi_sai", "", ""])
    for r in sample: w.writerow([r["file"], r["text"], "high_ngau_nhien", "", ""])
print("manual check rows", len(SUSPECT & {int(r['file'][-8:-4]) for r in keep}) + len(sample))
