"""Local human-review UI for an immutable VNLP S3 evidence package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from scripts import vnlp_adjudicate as s3


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGES = Path(r"D:\TLCN\derived\vnlp-yolo")
DEFAULT_WORK = ROOT / "artifacts" / "vnlp-s3-review"
IMAGE_KINDS = {"image", "overlay", "crop"}
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def latest_package(root: Path) -> Path:
    options = []
    for folder in root.glob("*-s3-v*"):
        if not folder.is_dir():
            continue
        try:
            checks = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if checks.get("step") == "S3" and checks.get("status") == "PASS":
            version = re.search(r"-s3-v(\d+)$", folder.name)
            if version:
                options.append((int(version.group(1)), folder))
    if not options:
        raise ValueError(f"Không tìm thấy gói S3 PASS trong {root}")
    return max(options)[1]


class ReviewStore:
    def __init__(self, package: Path, work: Path):
        self.package = package.resolve(strict=True)
        self.work = work.resolve(strict=False)
        if self.work.is_relative_to(self.package) or self.package.is_relative_to(self.work):
            raise ValueError("Thư mục lưu quyết định phải nằm ngoài gói S3")
        checks = json.loads((self.package / "checks.json").read_text(encoding="utf-8"))
        if checks.get("step") != "S3" or checks.get("status") != "PASS":
            raise ValueError("Gói S3 chưa đạt PASS")
        for name in ("review_queue.csv", "evidence_manifest.csv"):
            if file_hash(self.package / name) != checks["output_sha256"][name]:
                raise ValueError(f"Gói S3 đã thay đổi: {name}")
        self.rows = csv_rows(self.package / "review_queue.csv")
        if len(self.rows) != checks["queue_images"]:
            raise ValueError("Số ảnh trong queue không khớp checks.json")
        self.by_id = {row["image_id"]: row for row in self.rows}
        if len(self.by_id) != len(self.rows):
            raise ValueError("image_id trùng trong queue")
        self.by_path = {row["relative_path"]: row for row in self.rows}
        self.hashes = {row["relative_path"]: row["sha256"] for row in csv_rows(self.package / "evidence_manifest.csv")}
        for row in self.rows:
            if not HEX64.fullmatch(row["image_id"]) or not HEX64.fullmatch(row["source_sha256"]):
                raise ValueError("ID hoặc SHA của ảnh không hợp lệ")
            for kind in IMAGE_KINDS:
                rel = row[kind]
                if rel not in self.hashes or not rel.startswith("review/") or ".." in Path(rel).parts:
                    raise ValueError(f"Thiếu evidence: {rel}")
                if not (self.package / rel).is_file():
                    raise ValueError(f"Thiếu ảnh: {rel}")
        self.work.mkdir(parents=True, exist_ok=True)
        self.drafts_path = self.work / "review_progress.json"
        self.export_path = self.work / "review_decisions.csv"
        if self.drafts_path.exists():
            state = json.loads(self.drafts_path.read_text(encoding="utf-8"))
            if state.get("package") != self.package.name or state.get("queue_sha256") != checks["output_sha256"]["review_queue.csv"]:
                raise ValueError("Tiến độ cũ thuộc gói S3 khác")
            self.decisions = state.get("decisions", {})
            if not isinstance(self.decisions, dict) or not set(self.decisions) <= set(self.by_id):
                raise ValueError("Tiến độ duyệt không hợp lệ")
        else:
            self.decisions = {}
        self.queue_hash = checks["output_sha256"]["review_queue.csv"]

    def save(self) -> None:
        payload = {"package": self.package.name, "queue_sha256": self.queue_hash,
                   "decisions": self.decisions}
        data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=".review-progress-", dir=self.work)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.drafts_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def media(self, image_id: str, kind: str) -> bytes:
        if image_id not in self.by_id or kind not in IMAGE_KINDS:
            raise KeyError("Ảnh không thuộc queue")
        rel = self.by_id[image_id][kind]
        path = (self.package / rel).resolve(strict=True)
        if not path.is_relative_to(self.package):
            raise ValueError("Đường dẫn evidence không hợp lệ")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.hashes[rel]:
            raise ValueError(f"Evidence đã thay đổi: {rel}")
        return data

    def submit(self, payload: dict) -> dict:
        image_id = payload.get("image_id")
        row = self.by_id.get(image_id)
        if row is None:
            raise ValueError("Ảnh không thuộc queue")
        action = payload.get("action")
        if action == "save":
            reviewer = str(payload.get("reviewer", "")).strip()
            status = payload.get("status")
            plate = str(payload.get("proposed_plate", "")).strip()
            bbox = str(payload.get("proposed_bbox_xyxy", "")).strip()
            if not reviewer or len(reviewer) > 120:
                raise ValueError("Cần tên người duyệt (tối đa 120 ký tự)")
            if status not in s3.STATUSES:
                raise ValueError("Trạng thái quyết định không hợp lệ")
            if len(plate) > 100:
                raise ValueError("Biển số đề xuất quá dài")
            if bbox:
                try:
                    x1, y1, x2, y2 = (int(x.strip()) for x in bbox.split(","))
                except (ValueError, TypeError):
                    raise ValueError("BBox cần có dạng x1,y1,x2,y2") from None
                if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
                    raise ValueError("BBox đề xuất không hợp lệ")
                bbox = f"{x1},{y1},{x2},{y2}"
            if status == "corrected_in_derived" and not (plate or bbox):
                raise ValueError("Trạng thái sửa nhãn cần biển số hoặc bbox đề xuất")
            if status != "corrected_in_derived" and (plate or bbox):
                raise ValueError("Chỉ điền đề xuất khi chọn sửa ở bản dẫn xuất")
            # Rechecking the evidence at signing prevents a decision on changed images.
            for kind in IMAGE_KINDS:
                self.media(image_id, kind)
            self.decisions[image_id] = {"status": status, "reason": "", "reviewer": reviewer,
                                        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
                                        "proposed_plate": plate, "proposed_bbox_xyxy": bbox,
                                        "second_reviewer": "", "second_reviewed_at_utc": ""}
        elif action == "clear":
            self.decisions.pop(image_id, None)
        else:
            raise ValueError("Thao tác không hợp lệ")
        self.save()
        return self.decisions.get(image_id, {})

    def export(self) -> dict:
        rows = []
        for row in self.rows:
            d = self.decisions.get(row["image_id"])
            if not d:
                continue
            record = {"decision_id": "S3-" + row["image_id"], "image_id": row["image_id"],
                      "relative_path": row["relative_path"], "source_sha256": row["source_sha256"],
                      "raw_plate": row["raw_plate"], "raw_bbox_xyxy": row["raw_bbox_xyxy"],
                      "proposed_plate": d["proposed_plate"], "proposed_bbox_xyxy": d["proposed_bbox_xyxy"],
                      "status": d["status"], "reason": d.get("reason", ""),
                      "evidence_image": row["image"], "evidence_crop": row["crop"],
                      "evidence_overlay": row["overlay"], "reviewer": d["reviewer"],
                      "reviewed_at_utc": d["reviewed_at_utc"],
                      "second_reviewer": "", "second_reviewed_at_utc": ""}
            for kind in IMAGE_KINDS:
                self.media(row["image_id"], kind)
            source = {"review_reasons": row["reason_codes"]}
            if s3.decision_state(source, [dict(record, _evidence_ok=True)])[0] == "quarantined" and d["status"] != "uncertain":
                raise ValueError(f"Quyết định không hợp lệ: {row['image_id']}")
            rows.append(record)
        fd, temporary = tempfile.mkstemp(prefix=".review-decisions-", dir=self.work, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=s3.DECISION_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.export_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {"path": str(self.export_path), "exported": len(rows), "total": len(self.rows)}


def handler_for(store: ReviewStore):
    html = (ROOT / "scripts" / "vnlp_s3_review_ui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, value: dict) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _local_request(self) -> bool:
            host = self.headers.get("Host", "").split(":")[0].lower()
            origin = self.headers.get("Origin", "")
            return host in {"127.0.0.1", "localhost"} and (not origin or urlparse(origin).hostname in {"127.0.0.1", "localhost"})

        def do_GET(self) -> None:
            if not self._local_request():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            path = urlparse(self.path).path
            try:
                if path == "/":
                    self._send(200, html, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._json(200, {"package": store.package.name, "rows": store.rows,
                                     "decisions": store.decisions, "work": str(store.work)})
                elif path == "/api/export-file" and store.export_path.is_file():
                    data = store.export_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="review_decisions.csv"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                elif path.startswith("/media/"):
                    parts = path.split("/")
                    if len(parts) != 4:
                        raise KeyError("Ảnh không hợp lệ")
                    self._send(200, store.media(parts[2], parts[3]), "image/jpeg")
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, OSError) as exc:
                self._json(400, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._local_request() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 10000:
                    raise ValueError("Yêu cầu quá dài")
                payload = json.loads(self.rfile.read(length))
                path = urlparse(self.path).path
                if path == "/api/decision":
                    result = store.submit(payload)
                elif path == "/api/export":
                    result = store.export()
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._json(200, result)
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="Thư mục gói S3; mặc định chọn bản PASS mới nhất")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="Nơi lưu tiến độ và CSV")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    package = args.package
    progress_path = args.work / "review_progress.json"
    if package is None and progress_path.is_file():
        saved_name = json.loads(progress_path.read_text(encoding="utf-8"))["package"]
        if Path(saved_name).name != saved_name:
            raise ValueError("Tên gói S3 trong tiến độ không hợp lệ")
        package = DEFAULT_PACKAGES / saved_name
    store = ReviewStore(package or latest_package(DEFAULT_PACKAGES), args.work)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(store))
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"S3 queue: {len(store.rows)} images | {store.package}\nProgress: {store.work}\nOpen: {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
