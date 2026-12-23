"""Task 2b of the 6-class plan: local review server for 6-class labels.

  python -X utf8 scripts/multiclass_detection_review.py            # http://127.0.0.1:8768
  python -X utf8 scripts/multiclass_detection_review.py --gallery  # write gallery.html

Each save must carry the record's current revision; a stale revision is
refused (HTTP 409) and nothing is written. The server, not the client, decides
annotation_origin and human_confirmed:
  * reviewer_kind "human" -> touched/accepted boxes become human_review, confirmed
  * reviewer_kind "ai"    -> new/edited boxes are AI_visual_review, never confirmed
Source images are only read.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.multiclass_detection.contract import (  # noqa: E402
    ALL_CLASS_IDS, CLASS_NAMES, RECORD_STATUSES, validate_record,
)

DEFAULT_ROOT = Path(r"D:\TLCN\hard-cases\multiclass-detection-20261104-v001")
UI_FILE = Path(__file__).with_name("multiclass_detection_review.html")
PORT = 8768
REVIEWER_KINDS = {"human", "ai"}
SUBMIT_STATUSES = {"in_review", "complete", "uncertain", "excluded"}


class Conflict(Exception):
    def __init__(self, current: int):
        super().__init__(f"stale revision; current revision is {current}")
        self.current = current


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def same_box(a, b, tol=1e-6) -> bool:
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


class ReviewStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.rec_dir = self.root / "records"
        self.lock = threading.Lock()
        if not self.rec_dir.is_dir():
            raise FileNotFoundError(f"no records folder in {self.root}")
        # Classes a reviewer must check before "complete". Default: all six.
        # A plate-only evaluation queue sets "required_classes": [0] in queue.json.
        self.required = list(ALL_CLASS_IDS)
        q = self.root / "queue.json"
        if q.is_file():
            req = json.loads(q.read_text(encoding="utf-8")).get("required_classes")
            if req is not None:
                if not req or any(c not in CLASS_NAMES for c in req):
                    raise ValueError(f"bad required_classes in queue.json: {req!r}")
                self.required = sorted(set(req))

    # -------------------------------------------------------------- read
    def path(self, image_id: str) -> Path:
        if not image_id or any(c in image_id for c in "/\\:") or image_id.startswith("."):
            raise KeyError(image_id)
        p = self.rec_dir / f"{image_id}.json"
        if not p.is_file():
            raise KeyError(image_id)
        return p

    def get(self, image_id: str) -> dict:
        return json.loads(self.path(image_id).read_text(encoding="utf-8"))

    def suggestions(self, image_id: str) -> list[dict]:
        """Model suggestions for an image (reference only), newest ai-review folder first."""
        self.path(image_id)  # raises KeyError for unknown ids
        for d in sorted(self.root.glob("ai-review-*/suggestions"), reverse=True):
            p = d / f"{image_id}.json"
            if p.is_file():
                items = json.loads(p.read_text(encoding="utf-8")).get("suggestions", [])
                return [{"index": i, "class_id": s["class_id"], "conf": s.get("conf"),
                         "bbox_xyxy": s["bbox_xyxy"], "model": s.get("model")} for i, s in enumerate(items)]
        return []

    def order(self) -> list[str]:
        q = self.root / "queue.json"
        if q.is_file():
            ids = json.loads(q.read_text(encoding="utf-8")).get("order", [])
            known = {p.stem for p in self.rec_dir.glob("*.json")}
            return [i for i in ids if i in known] + sorted(known - set(ids))
        return sorted(p.stem for p in self.rec_dir.glob("*.json"))

    def summary(self) -> dict:
        rows, counts = [], {}
        for iid in self.order():
            r = self.get(iid)
            counts[r["annotation_status"]] = counts.get(r["annotation_status"], 0) + 1
            rows.append({
                "image_id": iid, "status": r["annotation_status"], "revision": r["revision"],
                "source_dataset": r["source_dataset"], "n_objects": len(r["objects"]),
                "labels_complete_for_classes": r["labels_complete_for_classes"],
                "timeofday": (r.get("source_meta") or {}).get("timeofday"),
            })
        return {"records": rows, "counts": counts, "class_names": CLASS_NAMES,
                "required_classes": self.required}

    # -------------------------------------------------------------- write
    def submit_review(self, image_id: str, expected_revision: int, decision: dict) -> dict:
        with self.lock:
            rec = self.get(image_id)
            if not isinstance(expected_revision, int) or expected_revision != rec["revision"]:
                raise Conflict(rec["revision"])
            new = self._apply(rec, decision)
            validate_record(new, check_files=False)
            self._append_history(rec)
            tmp = self.path(image_id).with_suffix(".json.tmp")
            tmp.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path(image_id))
            return new

    def _apply(self, rec: dict, d: dict) -> dict:
        reviewer = str(d.get("reviewer") or "").strip()
        kind = d.get("reviewer_kind")
        status = d.get("status")
        if not reviewer:
            raise ValueError("reviewer name is required")
        if kind not in REVIEWER_KINDS:
            raise ValueError(f"reviewer_kind must be one of {sorted(REVIEWER_KINDS)}")
        if status not in SUBMIT_STATUSES:
            raise ValueError(f"status must be one of {sorted(SUBMIT_STATUSES)}")
        checked = d.get("labels_complete_for_classes")
        if not isinstance(checked, list) or any(c not in CLASS_NAMES for c in checked):
            raise ValueError("labels_complete_for_classes must list class ids 0..5")
        checked = sorted(set(checked))
        if status == "complete" and not set(self.required) <= set(checked):
            missing = [CLASS_NAMES[c] for c in self.required if c not in checked]
            raise ValueError("cannot mark complete; classes not checked: " + ", ".join(missing))
        extra = [o.get("class_id") for o in (d.get("objects") or [])
                 if isinstance(o, dict) and o.get("class_id") not in self.required]
        if extra:
            raise ValueError(f"this queue only labels classes {self.required}; got {sorted(set(map(str, extra)))}")

        human = kind == "human"
        accept = human and status == "complete"
        prev = {o["object_id"]: o for o in rec["objects"]}
        objs, used = [], set()
        next_id = 1 + max([int(o["object_id"][1:]) for o in rec["objects"]
                           if o["object_id"][:1] == "r" and o["object_id"][1:].isdigit()] or [0])
        for raw in d.get("objects") or []:
            if not isinstance(raw, dict):
                raise ValueError("objects must be a list of objects")
            if kind == "ai" and raw.get("human_confirmed") is True:
                raise ValueError("an AI reviewer cannot mark boxes human_confirmed")
            cid = raw.get("class_id")
            if isinstance(cid, bool) or not isinstance(cid, int) or cid not in CLASS_NAMES:
                raise ValueError(f"class_id {cid!r} is not one of 0..5")
            if "class_name" in raw and raw["class_name"] != CLASS_NAMES[cid]:
                raise ValueError(f"class_name {raw['class_name']!r} does not match id {cid}")
            box = raw.get("bbox_xyxy")
            if (not isinstance(box, list) or len(box) != 4
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)):
                raise ValueError("bbox_xyxy must be 4 finite numbers")
            box = [round(float(v), 2) for v in box]
            oid = raw.get("object_id")
            old = prev.get(oid) if oid not in used else None
            if old is not None and old["class_id"] == cid and same_box(old["bbox_xyxy"], box, 0.01):
                o = dict(old)
                if accept and o["annotation_origin"] != "human_review":
                    o["source_origin"] = o["annotation_origin"]
                    o.update(annotation_origin="human_review", human_confirmed=True, reviewer=reviewer)
            else:
                if old is None:
                    oid = f"r{next_id}"
                    next_id += 1
                o = {"object_id": oid, "class_id": cid, "class_name": CLASS_NAMES[cid],
                     "bbox_xyxy": box,
                     "annotation_origin": "human_review" if human else "AI_visual_review",
                     "human_confirmed": human, "reviewer": reviewer}
                if old is not None:
                    o["source_origin"] = old.get("source_origin", old["annotation_origin"])
                    o["edited_from"] = {"class_id": old["class_id"], "bbox_xyxy": old["bbox_xyxy"]}
            used.add(o["object_id"])
            objs.append(o)

        at = now()
        checks = dict(rec.get("class_checks") or {})
        for c in ALL_CLASS_IDS:
            key = str(c)
            if c not in checked:
                checks.pop(key, None)
            elif key not in checks or (human and checks[key].get("kind") != "human"):
                # new check, or a person re-confirms a source/AI check
                checks[key] = {"by": reviewer, "kind": kind, "at": at,
                               "source": "multiclass review tool"}

        new = dict(rec)
        new.update(objects=objs, labels_complete_for_classes=checked, class_checks=checks,
                   annotation_status=status, revision=rec["revision"] + 1,
                   note=str(d.get("note") or ""))
        new["history"] = list(rec.get("history") or []) + [{
            "revision": new["revision"], "at": at, "event": "review", "reviewer": reviewer,
            "reviewer_kind": kind, "status": status, "n_objects": len(objs),
            "removed_object_ids": sorted(set(prev) - used),
        }]
        return new

    def _append_history(self, previous: dict) -> None:
        with (self.root / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now(), "previous": previous}, ensure_ascii=False) + "\n")


def export_reviewed_records(root: Path) -> list[dict]:
    """Records complete for the queue's required classes and holding no model suggestions."""
    store = ReviewStore(root)
    out = []
    for iid in store.order():
        r = store.get(iid)
        if (r["annotation_status"] == "complete"
                and set(store.required) <= set(r["labels_complete_for_classes"])
                and not any(o["annotation_origin"] == "model_suggestion" for o in r["objects"])):
            validate_record(r, check_files=False)
            out.append(r)
    return out


# ------------------------------------------------------------------ HTTP

def make_handler(store: ReviewStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def send_json(self, code: int, data) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html", "/gallery"):
                    body = UI_FILE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif u.path == "/api/state":
                    self.send_json(200, store.summary())
                elif u.path == "/api/record":
                    self.send_json(200, store.get(q.get("id", [""])[0]))
                elif u.path == "/api/suggestions":
                    self.send_json(200, {"suggestions": store.suggestions(q.get("id", [""])[0])})
                elif u.path == "/api/image":
                    rec = store.get(q.get("id", [""])[0])
                    p = Path(rec["source_path"])
                    data = p.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_json(404, {"error": "not found"})
            except KeyError:
                self.send_json(404, {"error": "unknown image_id"})
            except FileNotFoundError:
                self.send_json(404, {"error": "image file missing"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/decision":
                return self.send_json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 5_000_000:
                    raise ValueError("bad request size")
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                rec = store.submit_review(body.get("image_id", ""), body.get("expected_revision"),
                                          body.get("decision") or {})
                self.send_json(200, {"ok": True, "record": rec})
            except Conflict as c:
                self.send_json(409, {"ok": False, "conflict": True, "current_revision": c.current,
                                     "error": str(c)})
            except KeyError:
                self.send_json(404, {"ok": False, "error": "unknown image_id"})
            except (ValueError, json.JSONDecodeError) as e:
                self.send_json(400, {"ok": False, "error": str(e)})

    return Handler


def serve(root: Path, port: int = PORT, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(ReviewStore(root)))


# ------------------------------------------------------------------ gallery

def write_gallery(root: Path, out: Path | None = None) -> Path:
    """Static HTML: every record with overlays, per-class status and label origin."""
    store = ReviewStore(root)
    recs = [store.get(i) for i in store.order()]
    for r in recs:
        r["image_uri"] = Path(r["source_path"]).resolve().as_uri()
    out = out or (Path(root) / "gallery.html")
    colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
    html = GALLERY_TEMPLATE.replace("__DATA__", json.dumps(recs, ensure_ascii=False)) \
        .replace("__NAMES__", json.dumps(CLASS_NAMES)).replace("__COLORS__", json.dumps(colors))
    out.write_text(html, encoding="utf-8")
    return out


GALLERY_TEMPLATE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>Gallery nhãn 6 lớp</title><style>
body{font:13px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
.card{display:inline-block;vertical-align:top;margin:6px;background:#fff;border:1px solid #ddd;padding:6px;width:420px}
canvas{width:100%;display:block}.k{color:#666}.st{font-weight:600}
</style></head><body><h1>Gallery nhãn 6 lớp</h1><p id="sum"></p><div id="g"></div><script>
const R=__DATA__,N=__NAMES__,C=__COLORS__;
document.getElementById('sum').textContent=R.length+' ảnh';
for(const r of R){const d=document.createElement('div');d.className='card';
const cv=document.createElement('canvas');d.appendChild(cv);
const chk=Object.keys(N).map(c=>N[c]+(r.labels_complete_for_classes.includes(+c)?' ✓':' …')).join(' · ');
const org={};for(const o of r.objects){org[o.annotation_origin]=(org[o.annotation_origin]||0)+1}
d.insertAdjacentHTML('beforeend','<div><span class=st>'+r.annotation_status+'</span> '+r.image_id+'</div><div class=k>'+r.source_dataset+' · rev '+r.revision+'</div><div>'+chk+'</div><div class=k>'+JSON.stringify(org)+'</div>');
document.getElementById('g').appendChild(d);
const im=new Image();im.onload=()=>{cv.width=im.width;cv.height=im.height;const x=cv.getContext('2d');x.drawImage(im,0,0);
x.lineWidth=Math.max(2,im.width/400);for(const o of r.objects){const b=o.bbox_xyxy;x.strokeStyle=C[o.class_id];x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}};im.src=r.image_uri;}
</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--gallery", action="store_true", help="write gallery.html and exit")
    args = ap.parse_args(argv)
    if args.gallery:
        print("wrote", write_gallery(Path(args.root)))
        return 0
    httpd = serve(Path(args.root), args.port)
    print(f"Review tool: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
