from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import vnlp_snapshot as s1


class SnapshotFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.audit_dir = self.source / "audit" / "_raw_report"
        self.audit_dir.mkdir(parents=True)
        (self.audit_dir / "ignored.txt").write_text("audit", encoding="utf-8")
        for name, data in (("one_row/ảnh.jpg", b"image-a"), ("two_rows/b.jpg", b"image-b"), ("VNLP_readme", b"readme")):
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        self.inventory = self.audit_dir / "inventory.csv"
        self.rewrite_inventory()
        self.output = self.base / "derived"

    def rewrite_inventory(self) -> None:
        paths = [path for path in self.source.rglob("*") if path.is_file() and "audit" not in path.relative_to(self.source).parts]
        with self.inventory.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["relative_path", "size_bytes", "mtime_ns", "sha256"])
            writer.writeheader()
            for path in reversed(paths):
                info = path.stat()
                writer.writerow({"relative_path": path.relative_to(self.source).as_posix(), "size_bytes": info.st_size,
                                 "mtime_ns": info.st_mtime_ns, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def run_s1(self, **kwargs):
        return s1.run_snapshot(self.source, self.inventory, self.output, expected_count=3, expected_images=2,
                               expected_legacy_digest=None, **kwargs)


class SnapshotTests(SnapshotFixture):
    def test_snapshot_canonical_manifest_and_audit_digest_are_distinct(self) -> None:
        result = self.run_s1()
        target = Path(result["output"])
        document = json.loads((target / "source_snapshot.json").read_text(encoding="utf-8"))
        records = document["canonical_manifest"]["records"]
        self.assertEqual([r["relative_path"] for r in records], sorted((r["relative_path"] for r in records), key=lambda x: x.encode("utf-8")))
        self.assertEqual(result["snapshot_id"], s1.digest(document["canonical_manifest"]))
        self.assertNotEqual(document["audit_legacy_digest"], result["snapshot_id"])
        self.assertEqual(len(records), 3)
        self.assertTrue((target / "checks.json").is_file())
        self.assertTrue((target / "run.jsonl").is_file())
        self.assertEqual(result["gates"], {"G01": "PASS", "G02": "PASS", "G03": "PASS"})
        self.assertEqual(result["source_bytes_read_first_pass"], result["source_bytes"])
        self.assertEqual(result["source_bytes_read_second_pass"], result["source_bytes"])
        self.assertEqual(result["source_bytes_read_total"], 2 * result["source_bytes"])
        self.assertGreater(result["output_bytes"], 0)
        with self.assertRaises(s1.SnapshotError) as context:
            self.run_s1()
        self.assertEqual(context.exception.code, "OUTPUT_EXISTS")

    def test_preflight_is_read_only_and_excludes_audit(self) -> None:
        result = s1.preflight(self.source, self.inventory, 3, 2, None)
        self.assertEqual(result["file_count"], 3)
        self.assertFalse(result["content_sha_verified"])
        self.assertEqual(result["gates"]["G03"], "NOT_RUN")
        self.assertFalse(self.output.exists())

    def test_canonical_digest_replays_independent_of_audit_csv_order(self) -> None:
        def hashes():
            rows, legacy, _ = s1.load_inventory(self.inventory, 3, 2, None)
            manifest = {"schema_version": s1.SCHEMA_VERSION, "serialization_version": s1.SERIALIZATION_VERSION,
                        "records": [rows[name] for name in sorted(rows, key=lambda p: p.encode("utf-8"))]}
            return s1.digest(manifest), legacy

        canonical_before, legacy_before = hashes()
        with self.inventory.open("r", encoding="utf-8-sig", newline="") as handle:
            source_rows = list(csv.DictReader(handle))
        with self.inventory.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["relative_path", "size_bytes", "mtime_ns", "sha256"])
            writer.writeheader()
            writer.writerows(reversed(source_rows))
        canonical_after, legacy_after = hashes()
        self.assertEqual(canonical_before, canonical_after)
        self.assertNotEqual(legacy_before, legacy_after)

    def test_inventory_nfc_and_casefold_collisions_fail(self) -> None:
        for first, second in (("é.jpg", "e\u0301.jpg"), ("A.jpg", "a.jpg")):
            with self.subTest(paths=(first, second)):
                with self.inventory.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["relative_path", "size_bytes", "mtime_ns", "sha256"])
                    writer.writeheader()
                    for name in (first, second):
                        writer.writerow({"relative_path": name, "size_bytes": 1, "mtime_ns": 1,
                                         "sha256": "a" * 64})
                with self.assertRaises(s1.SnapshotError) as context:
                    s1.load_inventory(self.inventory, 2, 2, None)
                self.assertEqual(context.exception.code, "PATH_COLLISION")

    def test_same_size_same_mtime_byte_change_is_drift(self) -> None:
        path = self.source / "VNLP_readme"
        info = path.stat()
        path.write_bytes(b"README")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(s1.preflight(self.source, self.inventory, 3, 2, None)["status"], "PASS")
        with self.assertRaises(s1.SnapshotError) as context:
            self.run_s1()
        self.assertEqual(context.exception.code, "SOURCE_DRIFT")
        checks = json.loads((self.output / ".vnlp-s1-staging" / "checks.json").read_text())
        self.assertEqual(checks["status"], "FAIL")
        self.assertEqual(checks["gates"], {"G01": "PASS", "G02": "FAIL", "G03": "NOT_RUN"})

    def test_added_and_missing_paths_are_drift(self) -> None:
        extra = self.source / "extra.jpg"
        extra.write_bytes(b"extra")
        with self.assertRaises(s1.SnapshotError) as context:
            s1.preflight(self.source, self.inventory, 3, 2, None)
        self.assertEqual(context.exception.code, "SOURCE_DRIFT")
        extra.unlink()
        (self.source / "VNLP_readme").unlink()
        with self.assertRaises(s1.SnapshotError) as context:
            s1.preflight(self.source, self.inventory, 3, 2, None)
        self.assertEqual(context.exception.code, "SOURCE_DRIFT")

    def test_output_overlap_and_inventory_traversal(self) -> None:
        with self.assertRaises(s1.SnapshotError) as context:
            s1.validate_roots(self.source, self.inventory, self.source / "audit" / "bad")
        self.assertEqual(context.exception.code, "OUTPUT_OVERLAP")
        with self.assertRaises(s1.SnapshotError) as context:
            s1.validate_roots(self.source, self.inventory, self.base / "x" / ".." / "output")
        self.assertEqual(context.exception.code, "PATH_INVALID")
        with self.assertRaises(s1.SnapshotError):
            s1.relative_path("a/../b")

    def test_reparse_source_and_output_are_rejected(self) -> None:
        link = self.source / "linked"
        try:
            link.symlink_to(self.base, target_is_directory=True)
        except OSError:
            self.skipTest("Symlink creation unavailable")
        with self.assertRaises(s1.SnapshotError) as context:
            s1.preflight(self.source, self.inventory, 3, 2, None)
        self.assertEqual(context.exception.code, "PATH_REPARSE")
        link.unlink()
        out_link = self.base / "out_link"
        out_link.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(s1.SnapshotError) as context:
            s1.validate_roots(self.source, self.inventory, out_link / "child")
        self.assertEqual(context.exception.code, "PATH_REPARSE")

    def test_windows_junction_attribute_is_rejected(self) -> None:
        output = self.base / "junction_like"
        output.mkdir()
        original = Path.lstat

        def lstat_with_reparse(path: Path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path == output:
                return SimpleNamespace(st_mode=info.st_mode,
                                       st_file_attributes=getattr(s1.stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
            return info

        with mock.patch.object(Path, "lstat", lstat_with_reparse):
            with self.assertRaises(s1.SnapshotError) as context:
                s1.validate_roots(self.source, self.inventory, output)
        self.assertEqual(context.exception.code, "PATH_REPARSE")

    def test_stream_hash_matches_independent_file_digest(self) -> None:
        path = self.source / "one_row" / "ảnh.jpg"
        with path.open("rb") as handle:
            expected = hashlib.file_digest(handle, "sha256").hexdigest()
        self.assertEqual(s1.hash_file(path)[2], expected)

    def test_second_pass_detects_change_after_first_read(self) -> None:
        original = s1.hash_file
        target = self.source / "VNLP_readme"
        changed = False

        def mutate_after_hash(path: Path):
            nonlocal changed
            result = original(path)
            if path == target and not changed:
                changed = True
                target.write_bytes(b"README")
            return result

        with mock.patch.object(s1, "hash_file", side_effect=mutate_after_hash):
            with self.assertRaises(s1.SnapshotError) as context:
                self.run_s1()
        self.assertEqual(context.exception.code, "SOURCE_DRIFT")
        checks = json.loads((self.output / ".vnlp-s1-staging" / "checks.json").read_text())
        self.assertEqual(checks["gates"], {"G01": "PASS", "G02": "PASS", "G03": "FAIL"})

    def test_resume_verifies_shard_and_rejects_corruption(self) -> None:
        original = s1.hash_file
        calls = 0

        def interrupt(path: Path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise s1.SnapshotError("READ_ERROR", "fixture interruption")
            return original(path)

        with mock.patch.object(s1, "SHARD_SIZE", 1), mock.patch.object(s1, "hash_file", side_effect=interrupt):
            with self.assertRaises(s1.SnapshotError):
                self.run_s1()
        shard = self.output / ".vnlp-s1-staging" / "shards" / "000000.json"
        self.assertTrue(shard.exists())
        with mock.patch.object(s1, "SHARD_SIZE", 1):
            result = self.run_s1(resume=True)
        self.assertEqual(result["status"], "PASS")

    def test_resume_rejects_changed_checkpoint(self) -> None:
        original = s1.hash_file
        calls = 0

        def interrupt(path: Path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise s1.SnapshotError("READ_ERROR", "fixture interruption")
            return original(path)

        with mock.patch.object(s1, "SHARD_SIZE", 1), mock.patch.object(s1, "hash_file", side_effect=interrupt):
            with self.assertRaises(s1.SnapshotError):
                self.run_s1()
        shard = self.output / ".vnlp-s1-staging" / "shards" / "000000.json"
        shard.write_text('{"bad":true}', encoding="utf-8")
        with mock.patch.object(s1, "SHARD_SIZE", 1):
            with self.assertRaises(s1.SnapshotError) as context:
                self.run_s1(resume=True)
        self.assertEqual(context.exception.code, "RESUME_INVALID")


if __name__ == "__main__":
    unittest.main()
