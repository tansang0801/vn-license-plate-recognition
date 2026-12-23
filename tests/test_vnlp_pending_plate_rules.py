from __future__ import annotations

import unittest

from scripts.vnlp_pending_plate_rules import apply_plate_rules


class PendingPlateRulesFixture(unittest.TestCase):
    def test_prefix_and_case_are_explicit(self) -> None:
        self.assertEqual(apply_plate_rules("BC36c23990"),
                         ("36C23990", "remove_leading_letters|uppercase_letters"))
        self.assertEqual(apply_plate_rules("80h10469"), ("80H10469", "uppercase_letters"))
        self.assertEqual(apply_plate_rules("36A38587"), ("36A38587", ""))

    def test_all_letters_cannot_become_empty_plate(self) -> None:
        with self.assertRaises(ValueError):
            apply_plate_rules("ABC")


if __name__ == "__main__":
    unittest.main()
