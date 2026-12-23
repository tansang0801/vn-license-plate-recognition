"""G19 approval must preserve unresolved values and never authorize G20."""

import copy
import unittest

from scripts.vnlp_build_manifest import ManifestError
from scripts.vnlp_preregister_benchmark import BASE, SNAPSHOT, load
from scripts.vnlp_record_g19_approval import approved_design


class ApprovalScopeCheck(unittest.TestCase):
    def test_approval_does_not_fill_missing_configuration(self):
        old = load(BASE / f"{SNAPSHOT}-s8-v1/benchmark/protocol.json")
        untouched = copy.deepcopy(old)
        new = approved_design(old, f"{SNAPSHOT}-s8-v2", "2026-01-01T00:00:00Z")
        self.assertEqual(old, untouched)
        self.assertEqual(new["fixed_conditions"], old["fixed_conditions"])
        self.assertEqual(new["decision_policy"], old["decision_policy"])
        self.assertFalse(new["split_policy"]["test_sealed"])
        self.assertIsNone(new["results"])
        self.assertEqual(new["split_policy"]["ratios"], {"train": 0.8, "validation": 0.1, "test": 0.1})
        pending = {d["id"]: d for d in new["pending_decisions"]}
        self.assertNotIn("D07", pending)
        self.assertEqual(pending["D01"]["status"], "pending_owner_decision")
        self.assertEqual(pending["D08"]["status"], "partially_resolved")
        with self.assertRaises(ManifestError):
            approved_design(new, "another-version", "2026-01-01T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
