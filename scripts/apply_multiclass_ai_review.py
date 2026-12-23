"""Apply AI review decisions to the 6-class queue through the review server API.

Decision file (JSON list), one entry per image:
  {"image_id": "...", "keep": [suggestion indices], "drop": [existing object ids],
   "checked": [class ids the AI verified as fully labelled], "status": "in_review|complete|uncertain|excluded",
   "note": "..."}

Kept suggestions become new boxes saved with reviewer_kind="ai" (origin AI_visual_review,
human_confirmed=false). Optional "add": [[class_id, x1, y1, x2, y2], ...] are free-hand boxes, used only for
large, clearly visible objects the models missed; each is checked on a zoomed crop and the
note says so. Classes the AI could not verify stay unchecked.

  python -X utf8 scripts/apply_multiclass_ai_review.py decisions.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

QUEUE = Path(r"D:\TLCN\hard-cases\multiclass-detection-20261104-v001")
BASE = "http://127.0.0.1:8768"
REVIEWER = "Claude AI"
NOTE_PREFIX = "AI visual review; không phải xác nhận của người dùng. "


def get(path):
    return json.loads(urllib.request.urlopen(BASE + urllib.parse.quote(path, safe="/?=&")).read())


def post(body):
    req = urllib.request.Request(BASE + "/api/decision", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    try:
        return 200, json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def build(rec: dict, sugg: list[dict], d: dict) -> dict:
    drop = set(d.get("drop") or [])
    unknown = drop - {o["object_id"] for o in rec["objects"]}
    if unknown:
        raise ValueError(f"{rec['image_id']}: unknown object ids to drop {sorted(unknown)}")
    objs = [{"object_id": o["object_id"], "class_id": o["class_id"], "bbox_xyxy": o["bbox_xyxy"]}
            for o in rec["objects"] if o["object_id"] not in drop]
    for i in d.get("keep") or []:
        s = sugg[i]
        x1, y1, x2, y2 = s["bbox_xyxy"]
        box = [max(0.0, x1), max(0.0, y1), min(float(rec["width"]), x2), min(float(rec["height"]), y2)]
        objs.append({"class_id": s["class_id"], "bbox_xyxy": [round(v, 2) for v in box]})
    # free-hand boxes: only for large, clearly visible objects, each checked on a zoomed crop
    for cls, x1, y1, x2, y2 in d.get("add") or []:
        box = [max(0.0, x1), max(0.0, y1), min(float(rec["width"]), x2), min(float(rec["height"]), y2)]
        objs.append({"class_id": int(cls), "bbox_xyxy": [round(float(v), 2) for v in box]})
    if d.get("add"):
        d = dict(d, note=(d.get("note") or "") + f" [{len(d['add'])} free-hand box(es) drawn by AI, checked on zoomed crop]")
    return {"reviewer": REVIEWER, "reviewer_kind": "ai", "status": d["status"],
            "labels_complete_for_classes": sorted(set(d.get("checked") or [])),
            "objects": objs, "note": NOTE_PREFIX + (d.get("note") or "")}


def main(argv=None) -> int:
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions")
    ap.add_argument("--base", default=BASE, help="review server URL")
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--suggestions", default="ai-review-20261106-v001", help="suggestion folder name in the queue")
    args = ap.parse_args(argv)
    BASE = args.base.rstrip("/")
    queue = Path(args.queue)
    decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    ok = fail = 0
    for d in decisions:
        rec = get("/api/record?id=" + d["image_id"])
        if rec["annotation_status"] != "pending" or rec["revision"] != 0:
            print("SKIP (already reviewed):", d["image_id"], rec["annotation_status"], rec["revision"])
            continue
        sp = queue / args.suggestions / "suggestions" / f"{d['image_id']}.json"
        sugg = json.loads(sp.read_text(encoding="utf-8"))["suggestions"]
        code, body = post({"image_id": d["image_id"], "expected_revision": rec["revision"],
                           "decision": build(rec, sugg, d)})
        if code == 200:
            ok += 1
        else:
            fail += 1
            print("FAIL", d["image_id"], code, body.get("error"))
    print(f"saved {ok}, failed {fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
