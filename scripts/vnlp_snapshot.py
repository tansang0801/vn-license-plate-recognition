"""S1 only: verify the VNLP audit inventory and publish a read-only source snapshot.

No source or audit file is written. The CLI deliberately has no default output path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = "vnlp-source-snapshot/1"
SERIALIZATION_VERSION = "canonical-json-utf8-nfc/1"
AUDIT_SERIALIZATION_VERSION = "audit-tab-lines-utf8/1"
LEGACY_AUDIT_DIGEST = "0a57be01b19bfccafb41389465cc755bda8a693031043e9155e1e6951070875d"
CHUNK_SIZE = 1024 * 1024
SHARD_SIZE = 256
FIELDS = ("relative_path", "size_bytes", "mtime_ns", "sha256", "role")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class SnapshotError(RuntimeError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def relative_path(value: str) -> str:
    if not value or "\\" in value or "\x00" in value or ":" in value:
        raise SnapshotError("PATH_INVALID", f"Invalid relative path: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts) or PurePosixPath(value).is_absolute():
        raise SnapshotError("PATH_INVALID", f"Invalid relative path: {value!r}")
    return unicodedata.normalize("NFC", value)


def collision_key(value: str) -> str:
    return relative_path(value).casefold()


def assert_no_reparse_components(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.exists() or current.is_symlink():
            info = current.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                raise SnapshotError("PATH_REPARSE", f"Reparse component: {current}")


def validate_roots(source: Path, inventory: Path, output: Path | None = None) -> tuple[Path, Path, Path | None]:
    for path in (source, inventory, output):
        if path is None:
            continue
        if not path.is_absolute() or ".." in path.parts:
            raise SnapshotError("PATH_INVALID", f"Absolute path without traversal required: {path}")
        assert_no_reparse_components(path)
    raw = source.resolve(strict=True)
    audit = inventory.resolve(strict=True)
    if not raw.is_dir() or not audit.is_file() or not audit.is_relative_to(raw / "audit"):
        raise SnapshotError("PATH_INVALID", "Inventory must be a file inside source/audit")
    if output is None:
        return raw, audit, None
    out = output.resolve(strict=False)
    if out.is_relative_to(raw) or raw.is_relative_to(out):
        raise SnapshotError("OUTPUT_OVERLAP", f"Output overlaps source: {out}")
    return raw, audit, out


def load_inventory(path: Path, expected_count: int, expected_images: int, expected_legacy_digest: str | None) -> tuple[dict[str, dict[str, Any]], str, str]:
    rows: dict[str, dict[str, Any]] = {}
    legacy_lines: list[str] = []
    collisions: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "size_bytes", "mtime_ns", "sha256"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise SnapshotError("AUDIT_SCHEMA", "Inventory columns are missing")
        for row in reader:
            if None in row or any(row.get(name) is None for name in required):
                raise SnapshotError("AUDIT_SCHEMA", "Malformed inventory row")
            original = row["relative_path"]
            rel = relative_path(original)
            if rel.casefold().startswith("audit/") or rel.casefold() == "audit":
                raise SnapshotError("AUDIT_SCHEMA", f"Audit subtree in inventory: {rel}")
            key = collision_key(rel)
            if rel in rows or key in collisions:
                raise SnapshotError("PATH_COLLISION", f"Duplicate/casefold path: {rel}")
            collisions.add(key)
            sha = row["sha256"]
            if not HEX64.fullmatch(sha):
                raise SnapshotError("AUDIT_SCHEMA", f"Invalid SHA-256: {rel}")
            try:
                size = int(row["size_bytes"])
                mtime = int(row["mtime_ns"])
            except ValueError as exc:
                raise SnapshotError("AUDIT_SCHEMA", f"Invalid stat: {rel}") from exc
            if size < 0 or mtime < 0:
                raise SnapshotError("AUDIT_SCHEMA", f"Invalid stat: {rel}")
            rows[rel] = {"relative_path": rel, "size_bytes": size, "mtime_ns": mtime, "sha256": sha,
                         "role": "image" if PurePosixPath(rel).suffix.casefold() == ".jpg" else "non_image"}
            # The audit digest is tied to CSV row order and original integer text.
            legacy_lines.append(f"{original}\t{row['size_bytes']}\t{row['mtime_ns']}\t{sha}")
    if len(rows) != expected_count or sum(r["role"] == "image" for r in rows.values()) != expected_images:
        raise SnapshotError("AUDIT_COUNT", f"Inventory count {len(rows)}; images {sum(r['role'] == 'image' for r in rows.values())}")
    old_digest = hashlib.sha256("\n".join(legacy_lines).encode("utf-8")).hexdigest()
    if expected_legacy_digest is not None and old_digest != expected_legacy_digest:
        raise SnapshotError("AUDIT_DIGEST", f"Legacy audit serialization digest differs: {old_digest}")
    return rows, old_digest, hashlib.sha256(path.read_bytes()).hexdigest()


def scan_paths(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    collisions: set[str] = set()
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as iterator:
                entries = list(iterator)
        except OSError as exc:
            raise SnapshotError("SOURCE_DRIFT", f"Cannot scan source directory: {directory}") from exc
        for entry in entries:
            path = Path(entry.path)
            rel_raw = path.relative_to(root).as_posix()
            if rel_raw.split("/", 1)[0].casefold() == "audit":
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise SnapshotError("SOURCE_DRIFT", f"Source entry disappeared: {rel_raw}") from exc
            if entry.is_symlink() or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                raise SnapshotError("PATH_REPARSE", f"Reparse source entry: {rel_raw}")
            rel = relative_path(rel_raw)
            key = collision_key(rel)
            if key in collisions:
                raise SnapshotError("PATH_COLLISION", f"Casefold path collision: {rel}")
            collisions.add(key)
            if stat.S_ISDIR(info.st_mode):
                stack.append(path)
            elif stat.S_ISREG(info.st_mode):
                found[rel] = path
            else:
                raise SnapshotError("SOURCE_ENTRY", f"Unsupported source entry: {rel}")
    return found


def stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def hash_file(path: Path) -> tuple[int, int, str, int]:
    try:
        before = path.lstat()
    except OSError as exc:
        raise SnapshotError("SOURCE_DRIFT", f"Source entry disappeared: {path}") from exc
    if not stat.S_ISREG(before.st_mode) or getattr(before, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise SnapshotError("SOURCE_DRIFT", f"Source entry changed type: {path}")
    hasher = hashlib.sha256()
    bytes_read = 0
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if stat_identity(opened) != stat_identity(before):
                raise SnapshotError("SOURCE_DRIFT", f"Source changed before read: {path}")
            for block in iter(lambda: handle.read(CHUNK_SIZE), b""):
                hasher.update(block)
                bytes_read += len(block)
            after_handle = os.fstat(handle.fileno())
        after_path = path.lstat()
    except FileNotFoundError as exc:
        raise SnapshotError("SOURCE_DRIFT", f"Source entry disappeared: {path}") from exc
    except OSError as exc:
        raise SnapshotError("READ_ERROR", f"Cannot read source: {path}: {exc}") from exc
    if (stat_identity(before) != stat_identity(after_handle) or
            stat_identity(before) != stat_identity(after_path) or bytes_read != before.st_size):
        raise SnapshotError("SOURCE_DRIFT", f"Source changed during read: {path}")
    return before.st_size, before.st_mtime_ns, hasher.hexdigest(), bytes_read


def compare_listing(found: dict[str, Path], audit: dict[str, dict[str, Any]]) -> None:
    new = sorted(found.keys() - audit.keys())
    missing = sorted(audit.keys() - found.keys())
    if new or missing:
        raise SnapshotError("SOURCE_DRIFT", f"New paths={len(new)} missing paths={len(missing)}; first={new[:1] or missing[:1]}")


def preflight(source: Path, inventory: Path, expected_count: int = 37301, expected_images: int = 37297,
              expected_legacy_digest: str | None = LEGACY_AUDIT_DIGEST) -> dict[str, Any]:
    raw, audit_path, _ = validate_roots(source, inventory)
    audit, old_digest, csv_sha = load_inventory(audit_path, expected_count, expected_images, expected_legacy_digest)
    paths = scan_paths(raw)
    compare_listing(paths, audit)
    for rel, path in paths.items():
        info = path.lstat()
        expected = audit[rel]
        if info.st_size != expected["size_bytes"] or info.st_mtime_ns != expected["mtime_ns"]:
            raise SnapshotError("SOURCE_DRIFT", f"Size/mtime mismatch: {rel}")
    return {"status": "PASS", "file_count": len(paths), "image_count": expected_images,
            "audit_legacy_digest": old_digest, "audit_serialization_version": AUDIT_SERIALIZATION_VERSION,
            "audit_csv_sha256": csv_sha, "content_sha_verified": False,
            "gates": {"G01": "NOT_RUN", "G02": "NOT_RUN", "G03": "NOT_RUN"}}


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_bytes(value) + b"\n")


def write_immutable(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise SnapshotError("RESUME_INVALID", f"Existing artifact differs: {path.name}")
        return
    with path.open("xb") as handle:
        handle.write(payload)


def validate_stage(stage: Path) -> None:
    if not (stage / "shards").is_dir() or not (stage / "config.json").is_file():
        raise SnapshotError("RESUME_INVALID", "Staging layout is incomplete")
    for directory, dirs, files in os.walk(stage, followlinks=False):
        for name in dirs + files:
            assert_no_reparse_components(Path(directory) / name)


def log_event(stage: Path, code: str, severity: str, **extra: Any) -> None:
    with (stage / "run.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "step": "S1",
                                 "reason_code": code, "severity": severity, **extra},
                                ensure_ascii=False, sort_keys=True) + "\n")


def verify_one(rel: str, path: Path, expected: dict[str, Any]) -> tuple[dict[str, Any], int]:
    size, mtime, sha, bytes_read = hash_file(path)
    if (size, mtime, sha) != (expected["size_bytes"], expected["mtime_ns"], expected["sha256"]):
        raise SnapshotError("SOURCE_DRIFT", f"Audit mismatch: {rel}")
    return {key: expected[key] for key in FIELDS}, bytes_read


def run_snapshot(source: Path, inventory: Path, output: Path, *, resume: bool = False,
                 expected_count: int = 37301, expected_images: int = 37297,
                 expected_legacy_digest: str | None = LEGACY_AUDIT_DIGEST) -> dict[str, Any]:
    raw, audit_path, out = validate_roots(source, inventory, output)
    assert out is not None
    audit, old_digest, audit_csv_sha = load_inventory(audit_path, expected_count, expected_images, expected_legacy_digest)
    config = {"schema_version": SCHEMA_VERSION, "serialization_version": SERIALIZATION_VERSION,
              "source": str(raw), "audit_inventory": str(audit_path), "audit_csv_sha256": audit_csv_sha,
              "expected_count": expected_count, "expected_images": expected_images,
              "chunk_size": CHUNK_SIZE, "shard_size": SHARD_SIZE}
    config_hash = digest(config)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stage = out / ".vnlp-s1-staging"
    assert_no_reparse_components(stage)
    expected_manifest = {"schema_version": SCHEMA_VERSION, "serialization_version": SERIALIZATION_VERSION,
                         "records": [audit[name] for name in sorted(audit, key=lambda p: p.encode("utf-8"))]}
    expected_target = out / digest(expected_manifest)
    if expected_target.exists() or expected_target.is_symlink():
        raise SnapshotError("OUTPUT_EXISTS", f"Published snapshot exists: {expected_target}")
    if out.exists() and not out.is_dir():
        raise SnapshotError("OUTPUT_INVALID", "Output root is not a directory")
    if stage.exists() and not resume:
        raise SnapshotError("OUTPUT_EXISTS", f"Staging exists; use --resume: {stage}")
    if resume and not stage.is_dir():
        raise SnapshotError("RESUME_INVALID", "No staging directory to resume")
    if not resume:
        out.mkdir(parents=True, exist_ok=True)
        stage.mkdir(exist_ok=False)
        (stage / "shards").mkdir()
        write_json(stage / "config.json", {"config": config, "config_hash": config_hash,
                                            "code_hash": code_hash, "audit_legacy_digest": old_digest})
    else:
        assert_no_reparse_components(stage)
        validate_stage(stage)
        try:
            prior = json.loads((stage / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SnapshotError("RESUME_INVALID", "Invalid staging config") from exc
        if prior != {"config": config, "config_hash": config_hash, "code_hash": code_hash,
                     "audit_legacy_digest": old_digest}:
            raise SnapshotError("RESUME_INVALID", "Input/config/code hash differs")
    gates = {"G01": "PASS", "G02": "NOT_RUN", "G03": "NOT_RUN"}
    active_gate = "G02"
    bytes_read_first = 0
    bytes_read_second = 0
    started = time.perf_counter()
    try:
        first = scan_paths(raw)
        compare_listing(first, audit)
        ordered = sorted(first, key=lambda p: p.encode("utf-8"))
        records: list[dict[str, Any]] = []
        for offset in range(0, len(ordered), SHARD_SIZE):
            names = ordered[offset:offset + SHARD_SIZE]
            verified = [verify_one(name, first[name], audit[name]) for name in names]
            current = [record for record, _ in verified]
            bytes_read_first += sum(count for _, count in verified)
            shard_path = stage / "shards" / f"{offset // SHARD_SIZE:06d}.json"
            shard = {"schema_version": SCHEMA_VERSION, "config_hash": config_hash,
                     "audit_csv_sha256": audit_csv_sha, "records": current}
            shard["shard_sha256"] = digest(shard)
            if shard_path.exists():
                if not resume:
                    raise SnapshotError("OUTPUT_EXISTS", f"Shard exists: {shard_path}")
                try:
                    existing_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise SnapshotError("RESUME_INVALID", f"Invalid shard: {shard_path.name}") from exc
                if existing_shard != shard:
                    raise SnapshotError("RESUME_INVALID", f"Shard hash/input/output differs: {shard_path.name}")
            else:
                write_json(shard_path, shard)
            records.extend(current)
            log_event(stage, "SHARD_VERIFIED", "INFO", shard=shard_path.name,
                      input_hash=audit_csv_sha, output_hash=shard["shard_sha256"])
        gates["G02"] = "PASS"
        active_gate = "G03"
        # A second byte pass detects changes after an earlier file was read.
        second = scan_paths(raw)
        compare_listing(second, audit)
        for record in records:
            name = record["relative_path"]
            verified, count = verify_one(name, second[name], record)
            bytes_read_second += count
            if verified != record:
                raise SnapshotError("SOURCE_DRIFT", f"Second pass mismatch: {name}")
        manifest = {"schema_version": SCHEMA_VERSION, "serialization_version": SERIALIZATION_VERSION,
                    "records": records}
        snapshot_id = digest(manifest)
        if snapshot_id != expected_target.name:
            raise SnapshotError("SOURCE_DRIFT", "Canonical records differ from audit inventory")
        target = out / snapshot_id
        assert_no_reparse_components(out)
        if target.exists() or target.is_symlink():
            raise SnapshotError("OUTPUT_EXISTS", f"Published snapshot exists: {target}")
        csv_buffer = io.StringIO(newline="")
        writer = csv.DictWriter(csv_buffer, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        write_immutable(stage / "source_files.csv", csv_buffer.getvalue().encode("utf-8"))
        csv_sha = hashlib.sha256((stage / "source_files.csv").read_bytes()).hexdigest()
        snapshot = {"snapshot_id": snapshot_id, "canonical_manifest": manifest,
                    "canonical_manifest_sha256": snapshot_id, "audit_legacy_digest": old_digest,
                    "audit_serialization_version": AUDIT_SERIALIZATION_VERSION,
                    "audit_csv_sha256": audit_csv_sha, "source_files_csv_sha256": csv_sha,
                    "config_hash": config_hash, "code_hash": code_hash}
        write_immutable(stage / "source_snapshot.json", canonical_bytes(snapshot) + b"\n")
        final_paths = scan_paths(raw)
        compare_listing(final_paths, audit)
        for name, path in final_paths.items():
            try:
                info = path.lstat()
            except OSError as exc:
                raise SnapshotError("SOURCE_DRIFT", f"Source entry disappeared: {name}") from exc
            if (info.st_size, info.st_mtime_ns) != (audit[name]["size_bytes"], audit[name]["mtime_ns"]):
                raise SnapshotError("SOURCE_DRIFT", f"Final stat mismatch: {name}")
        gates["G03"] = "PASS"
        source_bytes = sum(record["size_bytes"] for record in records)
        if bytes_read_first != source_bytes or bytes_read_second != source_bytes:
            raise SnapshotError("SOURCE_DRIFT", "Incomplete source byte pass")
        active_gate = None
        checks = {"step": "S1", "status": "PASS", "snapshot_id": snapshot_id,
                  "gates": gates,
                  "file_count": len(records), "image_count": sum(r["role"] == "image" for r in records),
                  "audit_legacy_digest": old_digest, "canonical_manifest_sha256": snapshot_id,
                  "source_bytes": source_bytes, "sha256_passes": 2,
                  "source_bytes_read_first_pass": bytes_read_first,
                  "source_bytes_read_second_pass": bytes_read_second,
                  "source_bytes_read_total": bytes_read_first + bytes_read_second,
                  "elapsed_seconds": round(time.perf_counter() - started, 3)}
        write_json(stage / "checks.json", checks)
        log_event(stage, "SNAPSHOT_VERIFIED", "INFO", input_hash=audit_csv_sha, output_hash=snapshot_id)
        stage.rename(target)
        return {**checks, "output": str(target),
                "output_bytes": sum(path.stat().st_size for path in target.rglob("*") if path.is_file())}
    except (SnapshotError, OSError, ValueError) as exc:
        code = exc.code if isinstance(exc, SnapshotError) else "READ_ERROR"
        if active_gate is not None:
            gates[active_gate] = "FAIL"
        write_json(stage / "checks.json", {"step": "S1", "status": "FAIL", "reason_code": code,
                                             "detail": str(exc), "gates": gates,
                                             "completed_source_bytes_read_lower_bound": bytes_read_first + bytes_read_second})
        log_event(stage, code, "ERROR", detail=str(exc), input_hash=audit_csv_sha,
                  completed_source_bytes_read_lower_bound=bytes_read_first + bytes_read_second)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Read-only path/size/mtime check; no content hash")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.preflight:
            result = preflight(args.source, args.inventory)
        else:
            if args.output_root is None:
                parser.error("--output-root is required for a full snapshot")
            result = run_snapshot(args.source, args.inventory, args.output_root, resume=args.resume)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except (SnapshotError, OSError) as exc:
        code = exc.code if isinstance(exc, SnapshotError) else "IO_ERROR"
        print(json.dumps({"status": "FAIL", "reason_code": code, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
