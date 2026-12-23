from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts import vnlp_build_manifest as s2


SHA = "a" * 64


class ManifestFixture(unittest.TestCase):
    def test_id_is_order_independent_and_path_specific(self) -> None:
        paths = ["one_row/1_2_3_ABC_1_2_3_4.jpg", "two_rows/1_2_3_ABC_1_2_3_4.jpg"]
        before = {path: s2.image_id(path, SHA) for path in paths}
        after = {path: s2.image_id(path, SHA) for path in reversed(paths)}
        self.assertEqual(before, after)
        self.assertEqual(len(set(before.values())), 2)
        self.assertEqual(s2.image_id("é/1_2_3_ABC_1_2_3_4.jpg", SHA),
                         s2.image_id("e\u0301/1_2_3_ABC_1_2_3_4.jpg", SHA))

    def test_filename_exactly_eight_tokens_and_xyxy(self) -> None:
        self.assertEqual(s2.parse_name("one_row/1_02_003_RAW_10_20_30_40.jpg"),
                         ("1", "02", "003", "RAW", 10, 20, 30, 40))
        for name in ("1_2_3_RAW_1_2_3.jpg", "1_2_3_RAW_1_2_3_4_5.jpg",
                     "1_2_3_RAW_1_2_X_4.jpg"):
            with self.subTest(name=name), self.assertRaises(s2.ManifestError):
                s2.parse_name(name)

    def test_unicode_casefold_collision_and_join_wrong_sha(self) -> None:
        seen: set[str] = set()
        s2.path_key("é/a.jpg", seen, "fixture")
        with self.assertRaises(s2.ManifestError):
            s2.path_key("e\u0301/a.jpg", seen, "fixture")
        source = {"a.jpg": {"role": "image", "sha256": SHA}}
        with self.assertRaises(s2.ManifestError) as error:
            s2.indexed([{"relative_path": "a.jpg", "sha256": "b" * 64}], source,
                       "fixture", sha_field="sha256")
        self.assertEqual(error.exception.code, "AUDIT_SHA")

    def test_csv_bom_boolean_and_duplicate_audit_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.csv"
            path.write_text("\ufeffrelative_path,sha256\na.jpg," + SHA + "\n", encoding="utf-8")
            rows = s2.read_csv(path, {"relative_path", "sha256"})
            self.assertEqual(rows[0]["relative_path"], "a.jpg")
            self.assertTrue(s2.boolean("True", "fixture"))
            self.assertFalse(s2.boolean("False", "fixture"))
            with self.assertRaises(s2.ManifestError):
                s2.boolean("true", "fixture")
            source = {"a.jpg": {"role": "image", "sha256": SHA}}
            with self.assertRaises(s2.ManifestError) as error:
                s2.indexed(rows * 2, source, "fixture", sha_field="sha256")
            self.assertEqual(error.exception.code, "PATH_COLLISION")
            path.write_text("relative_path,signals,matched_keywords,interpretation\n\ufeff\n", encoding="utf-8")
            self.assertEqual(s2.read_csv(path, {"relative_path", "signals"}, allow_bom_empty=True),
                             [{"__empty_bom_line__": "2"}])


if __name__ == "__main__":
    unittest.main()
