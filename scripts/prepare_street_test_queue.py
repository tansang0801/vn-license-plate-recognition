"""Initialize the 150-image street confirmatory test review queue (15 pages x 10 images).

  python -X utf8 scripts/prepare_street_test_queue.py --root D:\\TLCN\\street-test-independent-202612-v001

Reads <root>/frames-manifest.json (and optional <root>/youtube-video-list.json), creates one
street-test-record/1 file per frame under <root>/records, writes <root>/queue.json, touches
<root>/history.jsonl, and writes the convenience launcher <root>/MO-TRANG-DUYET-15-TRANG.cmd.
Refuses to overwrite existing records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.street_test.schema import (  # noqa: E402
    PLATE_CLASS_ID,
    SCHEMA,
    parse_time_of_day,
    validate_street_test_record,
)

DEFAULT_ROOT = Path(r"D:\TLCN\street-test-independent-202612-v001")
DEFAULT_SOURCE_DATASET = "vn_street_confirmatory_test_202612"
DEFAULT_PAGE_SIZE = 10


def _load_video_meta_by_group(root: Path) -> dict[str, dict]:
    yt_path = root / "youtube-video-list.json"
    if not yt_path.is_file():
        return {}
    doc = json.loads(yt_path.read_text(encoding="utf-8"))
    by_group: dict[str, dict] = {}
    for v in doc.get("videos", []):
        if not isinstance(v, dict):
            continue
        vid = str(v.get("video_id") or "").strip()
        if vid:
            by_group[f"street_yt_{vid}"] = v
            by_group[vid] = v
        gid = str(v.get("group_id") or "").strip()
        if gid:
            by_group[gid] = v
    return by_group


def _launcher_cmd_contents(tool_script: Path) -> str:
    return (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "echo Dang mo cong cu duyet cuon 15 trang Street Test tai http://127.0.0.1:8775 ...\r\n"
        'start "" "http://127.0.0.1:8775"\r\n'
        f'python -X utf8 "{tool_script}" --root "%~dp0." --port 8775\r\n'
        "pause\r\n"
    )


def build_street_test_queue(
    root: Path,
    source_dataset: str = DEFAULT_SOURCE_DATASET,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> Path:
    """Create <root>/records/*.json, queue.json, history.jsonl, and MO-TRANG-DUYET-15-TRANG.cmd."""
    root = Path(root)
    manifest_path = root / "frames-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"frames-manifest.json not found in {root}")

    rec_dir = root / "records"
    if rec_dir.exists() and any(rec_dir.glob("*.json")):
        raise FileExistsError(f"{rec_dir} already has records; refusing to overwrite review work")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    video_meta = _load_video_meta_by_group(root)
    created_at = datetime.now(timezone.utc).isoformat()

    records: list[dict] = []
    groups: set[str] = set()
    for v in manifest.get("videos", []):
        group_id = str(v["group_id"])
        vmeta = video_meta.get(group_id) or video_meta.get(str(v.get("video_id") or "")) or {}
        raw_tod = v.get("time_of_day") or vmeta.get("time_of_day")
        default_tod = parse_time_of_day(raw_tod, default="day")
        for f in v.get("frames", []):
            src_path = (root / f["file"]).resolve()
            img_sha = str(f.get("sha256") or f.get("image_sha256") or "")
            frame_tod = parse_time_of_day(f.get("time_of_day") or raw_tod, default=default_tod)
            rec = {
                "schema": SCHEMA,
                "image_id": str(f["image_id"]),
                "source_path": str(src_path),
                "image_sha256": img_sha,
                "width": int(f["width"]),
                "height": int(f["height"]),
                "source_dataset": source_dataset,
                "group_id": group_id,
                "split": "test",
                "time_of_day": frame_tod,
                "has_lookalike_distractors": bool(f.get("has_lookalike_distractors", False)),
                "annotation_status": "pending",
                "labels_complete_for_classes": [],
                "class_checks": {},
                "objects": [],
                "revision": 0,
                "history": [
                    {
                        "revision": 0,
                        "at": created_at,
                        "event": "created",
                        "note": "Initialized model-blind street confirmatory test frame.",
                    }
                ],
                "note": "",
                "source_meta": {
                    "video": v.get("video", ""),
                    "video_sha256": v.get("video_sha256", ""),
                    "video_id": vmeta.get("video_id") or v.get("video_id", ""),
                    "location": vmeta.get("location") or v.get("location", ""),
                    "channel": vmeta.get("channel") or v.get("channel", ""),
                    "title": vmeta.get("title") or v.get("title", ""),
                    "time_s": f.get("time_s", 0.0),
                    "frame_index": f.get("frame_index", 0),
                    "sharpness": f.get("sharpness", 0.0),
                },
            }
            validate_street_test_record(rec, check_files=True)
            records.append(rec)
            groups.add(group_id)

    if not records:
        raise ValueError("frames-manifest.json contains 0 frames")

    rec_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        dst = rec_dir / f"{rec['image_id']}.json"
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, dst)

    queue = {
        "schema": "street-test-queue/1",
        "purpose": "150-image model-blind independent Vietnamese street confirmatory test set",
        "created_at": created_at,
        "required_classes": [PLATE_CLASS_ID],
        "page_size": page_size,
        "total_pages": math.ceil(len(records) / page_size),
        "records": len(records),
        "videos": len(groups),
        "order": [r["image_id"] for r in records],
        "rules": [
            "100% model-blind: never run D6/T4 or any detector/OCR model to suggest boxes or transcripts.",
            "Label every distinguishable physical license plate; mark unreadable when characters are not 100% certain on this frame alone.",
            "For 0-plate frames containing look-alike signs/phone numbers/house numbers/LED boxes, tick has_lookalike_distractors and describe them in note.",
        ],
    }
    q_tmp = (root / "queue.json").with_suffix(".json.tmp")
    q_tmp.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(q_tmp, root / "queue.json")

    (root / "history.jsonl").touch()

    tool_script = (ROOT / "scripts" / "street_test_label_tool.py").resolve()
    (root / "MO-TRANG-DUYET-15-TRANG.cmd").write_text(_launcher_cmd_contents(tool_script), encoding="utf-8")
    return root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--source-dataset", default=DEFAULT_SOURCE_DATASET)
    ap.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    args = ap.parse_args(argv)
    out = build_street_test_queue(Path(args.root), source_dataset=args.source_dataset, page_size=args.page_size)
    q = json.loads((out / "queue.json").read_text(encoding="utf-8"))
    print(f"street-test queue: {q['records']} frames ({q['total_pages']} pages) across {q['videos']} videos -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
