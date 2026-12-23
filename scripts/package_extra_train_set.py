"""Package the filtered AI-collected crops as an EXTRA TRAIN set for the T3 fine-tune arm.

Reads artifacts/ai-collected-filtered-20261115/labels_checked.csv (read-only), writes a NEW folder
artifacts/extra-train-20261115/{images/, labels.tsv, excluded.csv, manifest.json}. Originals untouched.
Rows whose text contains '?' (unreadable character) are excluded: a '?' is not a trainable character.
labels.tsv columns: path<TAB>text<TAB>label_status (label_status: nguoi_xac_nhan_dung | chua_kiem_thu_cong)
  python scripts/package_extra_train_set.py
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "ai-collected-filtered-20261115"
OUT = ROOT / "artifacts" / "extra-train-20261115"


def main():
    rows = list(csv.DictReader(open(SRC / "labels_checked.csv", encoding="utf-8-sig")))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    kept, excluded = [], []
    for r in rows:
        if "?" in r["text"]:
            excluded.append({"file": r["file"], "text": r["text"], "reason": "contains_?"})
            continue
        name = Path(r["file"]).name
        shutil.copy2(SRC / r["file"], OUT / "images" / name)
        kept.append({"path": f"images/{name}", "text": r["text"], "label_status": r["audit_status"],
                     "source_url": r["source_url"], "width_px": r["width_px"], "confidence": r["confidence"]})
    with (OUT / "labels.tsv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path\ttext\tlabel_status\n")
        for k in kept:
            fh.write(f"{k['path']}\t{k['text']}\t{k['label_status']}\n")
    with (OUT / "excluded.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "text", "reason"]); w.writeheader(); w.writerows(excluded)
    with (OUT / "labels_meta.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(kept[0])); w.writeheader(); w.writerows(kept)
    status = {}
    for k in kept:
        status[k["label_status"]] = status.get(k["label_status"], 0) + 1
    manifest = {"source": str(SRC), "n_input": len(rows), "n_kept": len(kept), "n_excluded": len(excluded),
                "label_status_counts": status,
                "labels_tsv_sha256": hashlib.sha256((OUT / "labels.tsv").read_bytes()).hexdigest(),
                "note": "AI-assigned labels; only 'nguoi_xac_nhan_dung' rows were checked by a person"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
