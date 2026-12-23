"""100% model-blind 15-page (10 images/page) fast-scroll label review server & gallery exporter.

  python -X utf8 scripts/street_test_label_tool.py --root D:\\TLCN\\street-test-independent-202612-v001
  python -X utf8 scripts/street_test_label_tool.py --root D:\\TLCN\\street-test-independent-202612-v001 --gallery

Guarantees:
- Model suggestions are strictly disabled: GET /api/suggestions always returns HTTP 404.
- Server-enforced privilege separation:
  * reviewer_kind == "ai"    -> annotation_origin="AI_visual_review", human_confirmed=False;
                                forbidden from setting status="complete".
  * reviewer_kind == "human" -> annotation_origin="human_review", human_confirmed=True
                                (preserving source_origin="AI_visual_review" when confirming/editing AI drafts).
- Optimistic concurrency control (HTTP 409 on stale expected_revision) with all-or-nothing atomic
  two-phase batch commits on POST /api/batch_decision for 10-image page confirmation.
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

from scripts.street_test.schema import (  # noqa: E402
    OCR_ALPHABET,
    PLATE_CLASS_ID,
    PLATE_CLASS_NAME,
    REVIEWER_KINDS,
    normalize_plate_input,
    parse_time_of_day,
    validate_street_test_record,
)

DEFAULT_ROOT = Path(r"D:\TLCN\street-test-independent-202612-v001")
UI_FILE = Path(__file__).with_name("street_test_label_tool.html")
PORT = 8775
DEFAULT_PAGE_SIZE = 10
SUBMIT_STATUSES = {"in_review", "complete", "excluded"}


class Conflict(Exception):
    def __init__(self, current: int, image_id: str = ""):
        prefix = f"{image_id}: " if image_id else ""
        super().__init__(f"{prefix}stale revision; current revision is {current}")
        self.current = current
        self.image_id = image_id


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _same_box(a: list[float], b: list[float], tol: float = 0.01) -> bool:
    return len(a) == 4 and len(b) == 4 and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


class StreetTestLabelStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.rec_dir = self.root / "records"
        self.lock = threading.Lock()
        if not self.rec_dir.is_dir():
            raise FileNotFoundError(f"no records folder in {self.root}")
        self.page_size = DEFAULT_PAGE_SIZE
        q = self.root / "queue.json"
        if q.is_file():
            qdoc = json.loads(q.read_text(encoding="utf-8"))
            ps = qdoc.get("page_size")
            if isinstance(ps, int) and ps > 0:
                self.page_size = ps

    # ------------------------------------------------------------------ read
    def path(self, image_id: str) -> Path:
        if not image_id or any(c in image_id for c in "/\\:") or image_id.startswith("."):
            raise KeyError(image_id)
        p = self.rec_dir / f"{image_id}.json"
        if not p.is_file():
            raise KeyError(image_id)
        return p

    def get(self, image_id: str) -> dict:
        return json.loads(self.path(image_id).read_text(encoding="utf-8"))

    def order(self) -> list[str]:
        q = self.root / "queue.json"
        known = {p.stem for p in self.rec_dir.glob("*.json")}
        if q.is_file():
            ids = json.loads(q.read_text(encoding="utf-8")).get("order", [])
            ordered = [i for i in ids if i in known]
            return ordered + sorted(known - set(ordered))
        return sorted(known)

    def page(self, page: int = 1, page_size: int | None = None) -> dict:
        ps = page_size if (isinstance(page_size, int) and page_size > 0) else self.page_size
        ids = self.order()
        total_records = len(ids)
        total_pages = max(1, math.ceil(total_records / ps)) if total_records > 0 else 1
        page = max(1, min(int(page), total_pages))
        start = (page - 1) * ps
        slice_ids = ids[start : start + ps]
        recs = []
        for offset, iid in enumerate(slice_ids):
            rec = self.get(iid)
            rec["_global_index"] = start + offset + 1
            recs.append(rec)
        return {
            "page": page,
            "page_size": ps,
            "total_pages": total_pages,
            "total_records": total_records,
            "records": recs,
        }

    def summary(self) -> dict:
        ids = self.order()
        ps = self.page_size
        total_pages = max(1, math.ceil(len(ids) / ps)) if ids else 1
        rows: list[dict] = []
        counts: dict[str, int] = {"pending": 0, "in_review": 0, "complete": 0, "excluded": 0}
        lookalike_zero_plate = 0
        total_objects = 0
        readable_objects = 0
        unreadable_objects = 0
        human_confirmed_objects = 0

        for idx, iid in enumerate(ids):
            r = self.get(iid)
            st = r["annotation_status"]
            counts[st] = counts.get(st, 0) + 1
            objs = r.get("objects") or []
            if len(objs) == 0 and r.get("has_lookalike_distractors") and bool(str(r.get("note") or "").strip()):
                lookalike_zero_plate += 1
            for o in objs:
                total_objects += 1
                if o.get("readability") == "readable":
                    readable_objects += 1
                else:
                    unreadable_objects += 1
                if o.get("human_confirmed") is True:
                    human_confirmed_objects += 1
            rows.append(
                {
                    "global_index": idx + 1,
                    "page": (idx // ps) + 1,
                    "image_id": iid,
                    "group_id": r["group_id"],
                    "status": st,
                    "revision": r["revision"],
                    "time_of_day": r["time_of_day"],
                    "has_lookalike_distractors": r["has_lookalike_distractors"],
                    "n_objects": len(objs),
                }
            )

        pages_summary = []
        for p_idx in range(1, total_pages + 1):
            p_rows = [r for r in rows if r["page"] == p_idx]
            p_complete = sum(1 for r in p_rows if r["status"] == "complete")
            p_in_review = sum(1 for r in p_rows if r["status"] == "in_review")
            pages_summary.append(
                {
                    "page": p_idx,
                    "total": len(p_rows),
                    "complete": p_complete,
                    "in_review": p_in_review,
                    "all_complete": (len(p_rows) > 0 and p_complete == len(p_rows)),
                }
            )

        return {
            "page_size": ps,
            "total_pages": total_pages,
            "total_records": len(ids),
            "counts": counts,
            "lookalike_zero_plate_images": lookalike_zero_plate,
            "total_objects": total_objects,
            "readable_objects": readable_objects,
            "unreadable_objects": unreadable_objects,
            "human_confirmed_objects": human_confirmed_objects,
            "ocr_alphabet": OCR_ALPHABET,
            "pages": pages_summary,
            "records": rows,
        }

    # ----------------------------------------------------------------- write
    def submit_review(self, image_id: str, expected_revision: int, decision: dict) -> dict:
        with self.lock:
            rec = self.get(image_id)
            if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision != rec["revision"]:
                raise Conflict(rec["revision"], image_id=image_id)
            new_rec = self._apply(rec, decision)
            validate_street_test_record(new_rec, check_files=False)
            self._append_history([rec])
            self._write_record_atomic(image_id, new_rec)
            return new_rec

    def submit_batch_review(
        self,
        items: list[dict],
        reviewer: str | None = None,
        reviewer_kind: str = "human",
    ) -> list[dict]:
        """Atomically validate and commit a batch of image review decisions (all-or-nothing)."""
        if not isinstance(items, list) or not items:
            raise ValueError("items must be a non-empty list")

        with self.lock:
            seen_ids: set[str] = set()
            previous_recs: list[dict] = []
            staged: list[tuple[str, dict]] = []

            for entry in items:
                if not isinstance(entry, dict):
                    raise ValueError("each batch item must be a dict")
                iid = str(entry.get("image_id") or "")
                if iid in seen_ids:
                    raise ValueError(f"duplicate image_id {iid!r} in batch")
                seen_ids.add(iid)

                exp_rev = entry.get("expected_revision")
                rec = self.get(iid)
                if isinstance(exp_rev, bool) or not isinstance(exp_rev, int) or exp_rev != rec["revision"]:
                    raise Conflict(rec["revision"], image_id=iid)

                raw_dec = dict(entry.get("decision") or {})
                if reviewer and not raw_dec.get("reviewer"):
                    raw_dec["reviewer"] = reviewer
                if reviewer_kind and not raw_dec.get("reviewer_kind"):
                    raw_dec["reviewer_kind"] = reviewer_kind

                new_rec = self._apply(rec, raw_dec)
                validate_street_test_record(new_rec, check_files=False)
                previous_recs.append(rec)
                staged.append((iid, new_rec))

            # Phase 2: all items validated and revision-checked -> commit atomically
            self._append_history(previous_recs)
            committed: list[dict] = []
            for iid, new_rec in staged:
                self._write_record_atomic(iid, new_rec)
                committed.append(new_rec)
            return committed

    def _write_record_atomic(self, image_id: str, record: dict) -> None:
        dst = self.path(image_id)
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, dst)

    def _append_history(self, previous_records: list[dict]) -> None:
        at = _now_iso()
        with (self.root / "history.jsonl").open("a", encoding="utf-8") as f:
            for prev in previous_records:
                f.write(json.dumps({"at": at, "previous": prev}, ensure_ascii=False) + "\n")

    def _apply(self, rec: dict, d: dict) -> dict:
        if not isinstance(d, dict):
            raise ValueError("decision must be a dict")
        reviewer = str(d.get("reviewer") or "").strip()
        if not reviewer:
            raise ValueError("reviewer name is required")
        kind = str(d.get("reviewer_kind") or "human").strip()
        if kind not in REVIEWER_KINDS:
            raise ValueError(f"reviewer_kind must be one of {sorted(REVIEWER_KINDS)}, got {kind!r}")

        status = str(d.get("status") or "").strip()
        if status not in SUBMIT_STATUSES:
            raise ValueError(f"status must be one of {sorted(SUBMIT_STATUSES)}, got {status!r}")

        if kind == "ai" and status == "complete":
            raise ValueError("AI reviewer cannot mark a record complete; human confirmation is required")

        time_of_day = parse_time_of_day(d.get("time_of_day", rec.get("time_of_day")), default=None)

        has_lookalike = d.get("has_lookalike_distractors", rec.get("has_lookalike_distractors", False))
        if not isinstance(has_lookalike, bool):
            raise ValueError("has_lookalike_distractors must be a boolean")

        if "plates_checked" in d:
            plates_checked = bool(d["plates_checked"])
        elif "labels_complete_for_classes" in d:
            lcfc = d["labels_complete_for_classes"]
            if not isinstance(lcfc, list):
                raise ValueError("labels_complete_for_classes must be a list")
            plates_checked = PLATE_CLASS_ID in lcfc
        else:
            plates_checked = status in {"in_review", "complete"}

        if status == "complete" and not plates_checked:
            raise ValueError("cannot mark record complete unless plates_checked is True")

        checked_classes = [PLATE_CLASS_ID] if plates_checked else []

        raw_objects = d.get("objects")
        if raw_objects is None:
            raw_objects = []
        if not isinstance(raw_objects, list):
            raise ValueError("objects must be a list")

        human = kind == "human"
        prev_by_id = {o["object_id"]: o for o in rec.get("objects") or []}
        next_num = 1 + max(
            [
                int(o["object_id"][1:])
                for o in (rec.get("objects") or [])
                if isinstance(o.get("object_id"), str)
                and o["object_id"].startswith("r")
                and o["object_id"][1:].isdigit()
            ]
            or [0]
        )

        objs: list[dict] = []
        used_ids: set[str] = set()
        for raw in raw_objects:
            if not isinstance(raw, dict):
                raise ValueError("each object in objects must be a dict")
            if kind == "ai" and (
                raw.get("human_confirmed") is True or raw.get("annotation_origin") == "human_review"
            ):
                raise ValueError("AI reviewer cannot set human_confirmed=True or annotation_origin='human_review'")

            if "class_id" in raw and (isinstance(raw["class_id"], bool) or raw["class_id"] != PLATE_CLASS_ID):
                raise ValueError(f"class_id must be {PLATE_CLASS_ID}, got {raw['class_id']!r}")
            if "class_name" in raw and raw["class_name"] != PLATE_CLASS_NAME:
                raise ValueError(f"class_name must be {PLATE_CLASS_NAME!r}, got {raw['class_name']!r}")

            box = raw.get("bbox_xyxy")
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in box)
            ):
                raise ValueError("bbox_xyxy must contain 4 finite numbers")
            box_rounded = [round(float(v), 2) for v in box]

            readability = str(raw.get("readability") or "readable").strip()
            raw_text = raw.get("plate_text")
            plate_text = "" if raw_text is None else normalize_plate_input(str(raw_text))
            out_of_alphabet = bool(raw.get("out_of_alphabet", False))
            if readability == "unreadable":
                layout = str(raw.get("layout") or "unknown").strip()
            else:
                layout = str(raw.get("layout") or "1_row").strip()
            ocr_eval_eligible = (readability == "readable") and (not out_of_alphabet)

            req_oid = raw.get("object_id")
            old = prev_by_id.get(req_oid) if (isinstance(req_oid, str) and req_oid not in used_ids) else None
            if old is None and not req_oid:
                for cand in rec.get("objects") or []:
                    if cand["object_id"] not in used_ids and _same_box(cand["bbox_xyxy"], box_rounded, tol=0.01):
                        old = cand
                        break

            same_attrs = (
                old is not None
                and _same_box(old["bbox_xyxy"], box_rounded, tol=0.01)
                and old.get("readability") == readability
                and old.get("plate_text") == plate_text
                and old.get("layout") == layout
                and old.get("out_of_alphabet") == out_of_alphabet
            )

            if same_attrs and old is not None:
                obj = dict(old)
                obj["bbox_xyxy"] = box_rounded
                obj["ocr_eval_eligible"] = ocr_eval_eligible
                if human:
                    if obj.get("annotation_origin") != "human_review":
                        obj["source_origin"] = obj.get("source_origin", obj["annotation_origin"])
                    obj["annotation_origin"] = "human_review"
                    obj["human_confirmed"] = True
                    obj["reviewer"] = reviewer
                else:
                    obj["annotation_origin"] = "AI_visual_review"
                    obj["human_confirmed"] = False
                    obj["reviewer"] = reviewer
            else:
                oid = old["object_id"] if old is not None else f"r{next_num}"
                if old is None:
                    next_num += 1
                obj = {
                    "object_id": oid,
                    "class_id": PLATE_CLASS_ID,
                    "class_name": PLATE_CLASS_NAME,
                    "bbox_xyxy": box_rounded,
                    "annotation_origin": "human_review" if human else "AI_visual_review",
                    "human_confirmed": human,
                    "reviewer": reviewer,
                    "readability": readability,
                    "out_of_alphabet": out_of_alphabet,
                    "ocr_eval_eligible": ocr_eval_eligible,
                    "plate_text": plate_text,
                    "layout": layout,
                }
                if old is not None:
                    obj["source_origin"] = old.get("source_origin", old["annotation_origin"])
                    obj["edited_from"] = {
                        "bbox_xyxy": old["bbox_xyxy"],
                        "readability": old.get("readability"),
                        "plate_text": old.get("plate_text"),
                        "layout": old.get("layout"),
                        "out_of_alphabet": old.get("out_of_alphabet"),
                    }

            used_ids.add(obj["object_id"])
            objs.append(obj)

        at = _now_iso()
        checks = dict(rec.get("class_checks") or {})
        if not plates_checked:
            checks.pop("0", None)
        elif "0" not in checks or human or checks["0"].get("kind") != "human":
            checks["0"] = {
                "by": reviewer,
                "kind": kind,
                "at": at,
                "source": "street-test 15-page review tool",
            }

        note = str(d.get("note") if d.get("note") is not None else rec.get("note") or "").strip()

        new_rec = dict(rec)
        new_rec.update(
            time_of_day=time_of_day,
            has_lookalike_distractors=has_lookalike,
            annotation_status=status,
            labels_complete_for_classes=checked_classes,
            class_checks=checks,
            objects=objs,
            revision=rec["revision"] + 1,
            note=note,
        )
        new_rec["history"] = list(rec.get("history") or []) + [
            {
                "revision": new_rec["revision"],
                "at": at,
                "event": "review",
                "reviewer": reviewer,
                "reviewer_kind": kind,
                "status": status,
                "time_of_day": time_of_day,
                "has_lookalike_distractors": has_lookalike,
                "n_objects": len(objs),
                "removed_object_ids": sorted(set(prev_by_id) - used_ids),
            }
        ]
        return new_rec


# ------------------------------------------------------------------ HTTP Server

def make_handler(store: StreetTestLabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def send_json(self, code: int, data: dict) -> None:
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
                if u.path in ("/", "/index.html"):
                    body = UI_FILE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                elif u.path == "/api/suggestions":
                    # Strictly 100% model-blind: suggestions endpoint must always return HTTP 404
                    self.send_json(
                        404,
                        {"error": "model suggestions are disabled in 100% model-blind street confirmatory mode"},
                    )
                elif u.path == "/api/state":
                    self.send_json(200, store.summary())
                elif u.path == "/api/page":
                    p_num = int(q.get("page", ["1"])[0])
                    p_size = int(q.get("page_size", [str(store.page_size)])[0])
                    self.send_json(200, store.page(page=p_num, page_size=p_size))
                elif u.path == "/api/record":
                    self.send_json(200, store.get(q.get("id", [""])[0]))
                elif u.path == "/api/image":
                    rec = store.get(q.get("id", [""])[0])
                    img_path = Path(rec["source_path"])
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        mimetypes.guess_type(img_path.name)[0] or "image/jpeg",
                    )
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
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/decision", "/api/batch_decision"):
                return self.send_json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 10_000_000:
                    raise ValueError("bad request size")
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if path == "/api/decision":
                    rec = store.submit_review(
                        body.get("image_id", ""),
                        body.get("expected_revision"),
                        body.get("decision") or {},
                    )
                    self.send_json(200, {"ok": True, "record": rec})
                else:
                    recs = store.submit_batch_review(
                        items=body.get("items") or [],
                        reviewer=body.get("reviewer"),
                        reviewer_kind=body.get("reviewer_kind") or "human",
                    )
                    self.send_json(200, {"ok": True, "records": recs})
            except Conflict as c:
                self.send_json(
                    409,
                    {
                        "ok": False,
                        "conflict": True,
                        "image_id": c.image_id,
                        "current_revision": c.current,
                        "error": str(c),
                    },
                )
            except KeyError:
                self.send_json(404, {"ok": False, "error": "unknown image_id"})
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json(400, {"ok": False, "error": str(exc)})

    return Handler


def serve(root: Path, port: int = PORT, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(StreetTestLabelStore(root)))


# ------------------------------------------------------------------ Static Gallery

GALLERY_TEMPLATE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Gallery Tập Test Đường Phố Độc Lập (150 ảnh)</title>
<style>
  *{box-sizing:border-box}
  body{font:13px/1.45 system-ui,Segoe UI,sans-serif;margin:0;padding:18px;background:#f3f4f6;color:#111827}
  header{background:#fff;border:1px solid #d1d5db;border-radius:10px;padding:14px 18px;margin-bottom:16px}
  h1{margin:0 0 6px;font-size:18px}
  .stats{display:flex;flex-wrap:wrap;gap:10px;margin-top:8px}
  .pill{background:#f9fafb;border:1px solid #e5e7eb;border-radius:999px;padding:4px 11px;font-weight:600}
  .pill.ok{background:#dcfce7;border-color:#86efac;color:#166534}
  .pill.warn{background:#fef3c7;border-color:#fcd34d;color:#92400e}
  .filters{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}
  button{font:inherit;padding:5px 11px;border:1px solid #d1d5db;border-radius:6px;background:#fff;cursor:pointer}
  button.on{background:#1d4ed8;color:#fff;border-color:#1d4ed8}
  #grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:14px}
  .card{background:#fff;border:1px solid #d1d5db;border-radius:10px;padding:10px;display:flex;flex-direction:column;gap:7px}
  .card.lookalike{border:2px solid #f59e0b;background:#fffbeb}
  canvas{width:100%;border-radius:6px;background:#111827;display:block}
  .meta{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
  .badge{padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}
  .st-complete{background:#dcfce7;color:#166534}
  .st-in_review{background:#fef3c7;color:#92400e}
  .st-pending{background:#e5e7eb;color:#374151}
  .hn-banner{background:#f59e0b;color:#fff;font-weight:700;padding:5px 9px;border-radius:6px;font-size:12px}
  .plates{display:flex;flex-wrap:wrap;gap:6px}
  .pchip{border:1px solid #d1d5db;border-radius:6px;padding:3px 8px;font-family:Consolas,monospace;font-size:12px;background:#f9fafb}
  .pchip.elig{border-color:#16a34a;background:#f0fdf4;color:#14532d;font-weight:700}
  .pchip.unrd{border-color:#d97706;background:#fffbeb;color:#92400e}
  .note{color:#4b5563;font-size:12px}
</style>
</head>
<body>
<header>
  <h1>Gallery Tập Test Đường Phố Việt Nam Độc Lập (street-test-record/1)</h1>
  <div class="stats" id="stats"></div>
  <div class="filters">
    <button data-f="all" class="on">Tất cả</button>
    <button data-f="traffic">Ảnh giao thông có biển</button>
    <button data-f="lookalike">Ảnh nền khó 0 biển (vật thể giống biển)</button>
    <button data-f="day">Ban ngày</button>
    <button data-f="night">Ban đêm</button>
  </div>
</header>
<div id="grid"></div>
<script>
const RECORDS = __DATA__;
let curFilter = "all";
function computeStats(){
  let comp=0, inrev=0, traffic=0, look=0, totObj=0, elig=0, ooa=0, unrd=0, hc=0;
  for(const r of RECORDS){
    if(r.annotation_status==="complete") comp++;
    else if(r.annotation_status==="in_review") inrev++;
    if(r.objects.length>0) traffic++;
    else if(r.has_lookalike_distractors) look++;
    for(const o of r.objects){
      totObj++;
      if(o.human_confirmed) hc++;
      if(o.readability==="readable"){ if(o.out_of_alphabet) ooa++; else elig++; }
      else unrd++;
    }
  }
  document.getElementById("stats").innerHTML =
    `<span class="pill">${RECORDS.length} ảnh tổng</span>`+
    `<span class="pill ok">Hoàn thành: ${comp}/${RECORDS.length}</span>`+
    `<span class="pill warn">Đang nháp (in_review): ${inrev}</span>`+
    `<span class="pill">Có biển: ${traffic} ảnh</span>`+
    `<span class="pill warn">Nền khó 0 biển: ${look} ảnh</span>`+
    `<span class="pill">Tổng khung biển: ${totObj} (human_confirmed: ${hc})</span>`+
    `<span class="pill ok">Đọc rõ 34 ký tự (E2E): ${elig}</span>`+
    `<span class="pill">Ngoài bảng 34 ký tự: ${ooa}</span>`+
    `<span class="pill">Mờ/không đọc chắc: ${unrd}</span>`;
}
function matchFilter(r){
  if(curFilter==="traffic") return r.objects.length>0;
  if(curFilter==="lookalike") return r.objects.length===0 && r.has_lookalike_distractors;
  if(curFilter==="day") return r.time_of_day==="day";
  if(curFilter==="night") return r.time_of_day==="night";
  return true;
}
function render(){
  const g=document.getElementById("grid"); g.innerHTML="";
  RECORDS.forEach((r, idx)=>{
    if(!matchFilter(r)) return;
    const isLook = r.objects.length===0 && r.has_lookalike_distractors;
    const card=document.createElement("div");
    card.className="card"+(isLook?" lookalike":"");
    const cv=document.createElement("canvas");
    const meta=document.createElement("div"); meta.className="meta";
    meta.innerHTML=`<b>#${idx+1} · ${r.image_id}</b>`+
      `<span class="badge st-${r.annotation_status}">${r.annotation_status} · ${r.time_of_day==="night"?"🌙 Đêm":"☀️ Ngày"} · rev ${r.revision}</span>`;
    card.appendChild(meta);
    card.appendChild(cv);
    if(isLook){
      const b=document.createElement("div"); b.className="hn-banner";
      b.textContent="ẢNH NỀN KHÓ 0 BIỂN — CÓ VẬT THỂ GIỐNG BIỂN";
      card.appendChild(b);
    }
    if(r.objects.length){
      const pl=document.createElement("div"); pl.className="plates";
      r.objects.forEach((o, k)=>{
        const sp=document.createElement("span");
        sp.className="pchip "+(o.ocr_eval_eligible?"elig":(o.readability==="unreadable"?"unrd":""));
        const txt=o.readability==="readable"?o.plate_text:"[MỜ / UNREADABLE]";
        sp.textContent=`#${k+1} ${txt} (${o.layout}${o.human_confirmed?" ✓":" · nháp AI"})`;
        pl.appendChild(sp);
      });
      card.appendChild(pl);
    }
    if(r.note){
      const nt=document.createElement("div"); nt.className="note";
      nt.textContent="Ghi chú: "+r.note;
      card.appendChild(nt);
    }
    g.appendChild(card);
    const im=new Image();
    im.onload=()=>{
      cv.width=im.width; cv.height=im.height;
      const x=cv.getContext("2d"); x.drawImage(im,0,0);
      const lw=Math.max(2.5, im.width/380);
      x.lineWidth=lw;
      x.font=`bold ${Math.max(14, Math.round(im.width/55))}px Consolas,monospace`;
      r.objects.forEach((o, k)=>{
        const [x1,y1,x2,y2]=o.bbox_xyxy;
        const col=o.ocr_eval_eligible?"#22c55e":(o.readability==="unreadable"?"#f59e0b":"#3b82f6");
        x.strokeStyle=col; x.strokeRect(x1,y1,x2-x1,y2-y1);
        const lbl=`#${k+1}`+(o.plate_text?`:${o.plate_text}`:"");
        const tw=x.measureText(lbl).width+8, th=Math.max(18, Math.round(im.width/48));
        const ty=Math.max(0, y1-th-2);
        x.fillStyle="rgba(17,24,39,0.85)"; x.fillRect(x1,ty,tw,th);
        x.fillStyle=col; x.fillText(lbl, x1+4, ty+th-4);
      });
    };
    im.src=r.image_uri;
  });
}
for(const btn of document.querySelectorAll(".filters button")){
  btn.onclick=()=>{
    for(const b of document.querySelectorAll(".filters button")) b.classList.remove("on");
    btn.classList.add("on"); curFilter=btn.dataset.f; render();
  };
}
computeStats(); render();
</script>
</body>
</html>
"""


def write_gallery(root: Path, out: Path | None = None) -> Path:
    """Export standalone static gallery.html for all records in queue order."""
    store = StreetTestLabelStore(root)
    recs = [store.get(iid) for iid in store.order()]
    for r in recs:
        r["image_uri"] = Path(r["source_path"]).resolve().as_uri()
    out_path = Path(out) if out is not None else (Path(root) / "gallery.html")
    json_safe = json.dumps(recs, ensure_ascii=False).replace("</", "<\\/")
    html = GALLERY_TEMPLATE.replace("__DATA__", json_safe)
    tmp = out_path.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gallery", action="store_true", help="write gallery.html and exit")
    args = ap.parse_args(argv)
    root = Path(args.root)
    if args.gallery:
        out = write_gallery(root)
        print(f"wrote {out}")
        return 0
    httpd = serve(root, port=args.port, host=args.host)
    print(f"Street Test 15-Page Review Tool: http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
