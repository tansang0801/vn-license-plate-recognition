from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.phase1_snapshot import (
    Config,
    SchemaError,
    canonical_hash,
    collision_key,
    pairing_key,
    source_file_id,
    validate_roots,
)


class CanonicalSerializationTests(unittest.TestCase):
    def test_dict_order_does_not_change_hash(self) -> None:
        self.assertEqual(canonical_hash({"b": 2, "a": 1}), canonical_hash({"a": 1, "b": 2}))

    def test_source_file_id_is_deterministic(self) -> None:
        digest = "a" * 64
        first = source_file_id("data1", "data1/train/images/a.jpg", digest)
        second = source_file_id("data1", "data1/train/images/a.jpg", digest)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)


class PathAndPairingTests(unittest.TestCase):
    def test_unicode_case_collision_key(self) -> None:
        self.assertEqual(collision_key("data1/Ảnh.JPG"), collision_key("DATA1/ảnh.jpg"))

    def test_data1_adapter_pairs_valid_and_val(self) -> None:
        image = pairing_key("data1/valid/images/nested/a.jpg", "image")
        label = pairing_key("data1/valid/labels/nested/a.txt", "label")
        self.assertEqual(image, label)
        self.assertEqual(image, ("data1", "val", "nested/a"))

    def test_data3_adapter_pairs(self) -> None:
        image = pairing_key("data3/images/train/a.png", "image")
        label = pairing_key("data3/labels/train/a.txt", "label")
        self.assertEqual(image, label)

    def test_same_stem_different_folder_is_not_same_pair(self) -> None:
        first = pairing_key("data1/train/images/a/x.jpg", "image")
        second = pairing_key("data1/train/labels/b/x.txt", "label")
        self.assertNotEqual(first, second)


class OutputGuardTests(unittest.TestCase):
    def test_output_inside_raw_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            audit = raw / "audit" / "_raw" / "_report"
            output = raw / "derived"
            audit.mkdir(parents=True)
            with self.assertRaises(SchemaError):
                validate_roots(Config(raw_root=raw, audit_root=audit, output_root=output))

    def test_output_outside_raw_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            raw = base / "raw"
            audit = raw / "audit" / "_raw" / "_report"
            output = base / "derived"
            audit.mkdir(parents=True)
            validate_roots(Config(raw_root=raw, audit_root=audit, output_root=output))


if __name__ == "__main__":
    unittest.main()
