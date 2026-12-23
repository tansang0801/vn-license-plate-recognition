"""Build a plate-only review queue for the downloaded street TRAIN images.

  python -X utf8 scripts/prepare_street_train_queue.py

Reads <root>/downloads.csv (from download_resolved_street_images.py) and writes one record per
image under <root>/records plus queue.json with "required_classes": [0]. These images are for
TRAIN only (allowed_splits ["train"]); they must never be used for evaluation.
Near-duplicate pairs from overlap-screen.json share one group. Refuses to overwrite records.
"""
from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from notebooks.multiclass_detection.contract import validate_record  # noqa: E402
from scripts.prepare_multiclass_detection_review import new_record  # noqa: E402

ROOT = Path(r"D:\TLCN\street-train-google-20261106-v001")


def main() -> int:
    rec_dir = ROOT / "records"
    if rec_dir.exists() and any(rec_dir.iterdir()):
        raise FileExistsError(f"{rec_dir} already has records; refusing to overwrite review work")
    rows = [r for r in csv.DictReader(open(ROOT / "downloads.csv", encoding="utf-8-sig")) if r["status"] == "ok"]
    group = {r["file"]: "wm_" + Path(r["file"]).stem for r in rows}
    ov = ROOT / "overlap-screen.json"
    if ov.is_file():
        for a, hits in json.loads(ov.read_text(encoding="utf-8"))["flagged"].items():
            for h in hits:
                if h["set"] == "new" and a in group and h["with"] in group:
                    g = min(group[a], group[h["with"]])
                    group[a] = group[h["with"]] = g
    recs = []
    for r in rows:
        iid = "wm_" + Path(r["file"]).stem
        rec = new_record(iid, ROOT / "images" / r["file"], int(r["width"]), int(r["height"]),
                         "vn_street_train_wikimedia", group[r["file"]], ["train"], [], [], {},
                         {"page_url": r["page_url"], "download_url": r["download_url"], "license": r["license"],
                          "author": r["author"], "city": r["city"], "timeofday": r["day_night"],
                          "weather": r["weather"], "image_sha256": r["sha256"],
                          "history_note": "Web image (Gemini list, 2026-11-06). TRAIN only."})
        validate_record(rec, check_files=True)
        recs.append(rec)
    rec_dir.mkdir(parents=True, exist_ok=True)
    for rec in recs:
        tmp = rec_dir / f"{rec['image_id']}.json.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, rec_dir / f"{rec['image_id']}.json")
    (ROOT / "queue.json").write_text(json.dumps({
        "schema": "multiclass-review-queue/1", "purpose": "plate-only street TRAIN set",
        "created_at": datetime.now(timezone.utc).isoformat(), "required_classes": [0],
        "records": len(recs), "order": [r["image_id"] for r in recs],
        "rules": ["Label every physical licence plate you can place; skip plates too far/blurred.",
                  "Text on vehicles, ads, shop signs and road markings are not plates.",
                  "Exclude images whose plates are blurred/masked by the source."]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "history.jsonl").touch()
    print("records", len(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
