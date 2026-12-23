"""Small fail-closed check for S8 integrity, truth of state, and output isolation."""

import copy
import tempfile
import unittest
from pathlib import Path

from scripts.vnlp_build_manifest import ManifestError
from scripts.vnlp_preregister_benchmark import (
    DESIGN, check_file, load, no_split_directories, publish, validate_design,
)


class S8DraftChecks(unittest.TestCase):
    def test_draft_and_rejection_paths(self):
        design = load(DESIGN)
        validate_design(design)
        for mutation in ("seed", "sealed_test", "approved", "missing_budget"):
            bad = copy.deepcopy(design)
            if mutation == "seed":
                bad["seed"] = 1
            elif mutation == "sealed_test":
                bad["split_policy"]["test_sealed"] = True
            elif mutation == "approved":
                bad["status"] = "approved"
            else:
                bad["experiments"][0].pop("budget")
            with self.subTest(mutation=mutation), self.assertRaises(ManifestError):
                validate_design(bad)
        with tempfile.TemporaryDirectory(prefix="vnlp-s8-check-") as directory:
            root = Path(directory)
            artifact = root / "evidence.json"
            artifact.write_text('{}', encoding="utf-8")
            original = check_file(artifact)
            artifact.write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaises(ManifestError):
                check_file(artifact, original["sha256"])
            (root / ".ignored-staging").mkdir()
            (root / ".ignored-staging/test").mkdir()
            no_split_directories(root)
            (root / "images").mkdir()
            (root / "images/train").mkdir()
            with self.assertRaises(ManifestError):
                no_split_directories(root)
        with self.assertRaises(ManifestError):
            publish(Path("D:/TLCN/detection/unsafe"))


if __name__ == "__main__":
    unittest.main()
