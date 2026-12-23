"""Build a plate-only review queue from extracted street frames.

  python -X utf8 scripts/prepare_street_eval_queue.py --root D:\\TLCN\\street-eval-20261106-v001

Reads <root>/frames-manifest.json (from extract_street_eval_frames.py) and writes one
record per frame under <root>/records plus queue.json with "required_classes": [0], so the
review app asks only for plates. Frames are evaluation data: allowed splits are
validation/test, never train. Refuses to overwrite existing records.

Then add model suggestions (reference only):
  D:\\app\\.venv-detection\\Scripts\\python.exe scripts\\suggest_multiclass_boxes.py ^
      --queue <root> --out-name ai-review-suggestions-v001 --plate-all --no-views
and open the app:
  python -X utf8 scripts/multiclass_detection_review.py --root <root>
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.multiclass_detection.contract import validate_record  # noqa: E402
from scripts.prepare_multiclass_detection_review import new_record  # noqa: E402


def build(root: Path, source_name: str) -> Path:
    manifest = json.loads((root / "frames-manifest.json").read_text(encoding="utf-8"))
    rec_dir = root / "records"
    if rec_dir.exists() and any(rec_dir.iterdir()):
        raise FileExistsError(f"{rec_dir} already has records; refusing to overwrite review work")
    records = []
    for v in manifest["videos"]:
        for f in v["frames"]:
            r = new_record(
                f["image_id"], root / f["file"], f["width"], f["height"], source_name,
                v["group_id"], ["validation", "test"], [], [], {},
                {"video": v["video"], "video_sha256": v["video_sha256"], "time_s": f["time_s"],
                 "frame_index": f["frame_index"], "image_sha256": f["sha256"], "sharpness": f["sharpness"],
                 "history_note": "New street frame; never used for training or debugging."})
            validate_record(r, check_files=True)
            records.append(r)
    if not records:
        raise ValueError("manifest has no frames")
    rec_dir.mkdir(parents=True, exist_ok=True)
    for r in records:
        tmp = rec_dir / f"{r['image_id']}.json.tmp"
        tmp.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, rec_dir / f"{r['image_id']}.json")
    queue = {
        "schema": "multiclass-review-queue/1",
        "purpose": "plate-only street evaluation set",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "required_classes": [0],
        "records": len(records),
        "videos": len(manifest["videos"]),
        "order": [r["image_id"] for r in records],
        "rules": ["Label every physical licence plate you can distinguish; skip plates too far/blurred to place.",
                  "Text on vehicles, ads, shop signs and road markings are not plates.",
                  "All frames of one video stay in the same split."],
    }
    (root / "queue.json").write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "history.jsonl").touch()
    return root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--source-name", default="vn_street_eval")
    a = ap.parse_args(argv)
    out = build(Path(a.root), a.source_name)
    q = json.loads((out / "queue.json").read_text(encoding="utf-8"))
    print(f"queue: {q['records']} frames from {q['videos']} videos -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
