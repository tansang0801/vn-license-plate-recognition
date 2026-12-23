from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts import vnlp_adjudicate as s3


def source(i: str, plate: str, box: tuple[int, int, int, int], group: str = "EX1") -> dict:
    return {"image_id": i, "relative_path": f"one_row/{i}.jpg", "source_sha256": "a" * 64,
            "raw_plate": plate, "x1": str(box[0]), "y1": str(box[1]), "x2": str(box[2]),
            "y2": str(box[3]), "exact_duplicate_group": group,
            "review_reasons": "exact_duplicate_conflict|unusual_plate_pattern"}


def decision(row: dict, status: str = "approved") -> dict:
    return {"decision_id": "D1", "image_id": row["image_id"], "relative_path": row["relative_path"],
            "source_sha256": row["source_sha256"], "raw_plate": row["raw_plate"],
            "raw_bbox_xyxy": ",".join(row[k] for k in ("x1", "y1", "x2", "y2")),
            "proposed_plate": "", "proposed_bbox_xyxy": "", "status": status, "reason": "visual review",
            "evidence_image": "review/a.jpg", "evidence_crop": "review/b.jpg",
            "evidence_overlay": "review/c.jpg", "reviewer": "reviewer A",
            "reviewed_at_utc": "2026-09-24T00:00:00Z", "second_reviewer": "reviewer B",
            "second_reviewed_at_utc": "2026-09-24T00:01:00Z", "_evidence_ok": True}


class S3Fixture(unittest.TestCase):
    def test_plate_only_bbox_only_and_multiple_reasons(self) -> None:
        a = source("a", "ABC", (1, 2, 3, 4))
        b = source("b", "XYZ", (1, 2, 3, 4))
        c = source("c", "ABC", (1, 2, 3, 4), "EX2")
        d = source("d", "ABC", (2, 2, 3, 4), "EX2")
        groups, kinds = s3.exact_conflicts([a, b, c, d])
        self.assertEqual((len(groups), kinds), (2, {"EX1": "plate_only", "EX2": "bbox_only"}))
        self.assertEqual(len(set(a["review_reasons"].split("|"))), 2)

    def test_incomplete_decision_and_disagreement_quarantine(self) -> None:
        row = source("a", "ABC", (1, 2, 3, 4))
        self.assertEqual(s3.decision_state(row, []), ("pending_review", "no_signed_decision"))
        d = decision(row)
        d["_evidence_ok"] = False
        self.assertEqual(s3.decision_state(row, [d])[0], "quarantined")
        d["_evidence_ok"] = True
        d["reviewer"] = ""
        self.assertEqual(s3.decision_state(row, [d])[0], "quarantined")
        d["reviewer"] = "reviewer A"
        d2 = decision(row, "rejected_for_detection")
        d2["decision_id"] = "D2"
        self.assertEqual(s3.decision_state(row, [d, d2]), ("quarantined", "reviewer_disagreement"))

    def test_one_reviewer_without_reason_is_valid(self) -> None:
        row = source("a", "ABC", (1, 2, 3, 4))
        d = decision(row)
        d["reason"] = ""
        d["second_reviewer"] = ""
        d["second_reviewed_at_utc"] = ""
        self.assertEqual(s3.decision_state(row, [d]), ("approved", "signed_decision"))

    def test_evidence_must_resolve_inside_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            (base / "review").mkdir()
            for name in ("a.jpg", "b.jpg", "c.jpg"):
                (base / "review" / name).write_bytes(b"evidence")
            d = decision(source("a", "ABC", (1, 2, 3, 4)))
            self.assertTrue(s3.evidence_exists(base, d))
            hashes = {f"review/{name}": s3.s2.sha_file(base / "review" / name)
                      for name in ("a.jpg", "b.jpg", "c.jpg")}
            self.assertTrue(s3.evidence_exists(base, d, hashes))
            (base / "review" / "a.jpg").write_bytes(b"changed")
            self.assertFalse(s3.evidence_exists(base, d, hashes))
            d["evidence_image"] = "../other.jpg"
            self.assertFalse(s3.evidence_exists(base, d))

    def test_review_package_has_image_crop_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source_root = base / "source"
            (source_root / "one_row").mkdir(parents=True)
            (base / "output" / "review").mkdir(parents=True)
            path = source_root / "one_row" / "case.jpg"
            Image.new("RGB", (20, 10), "white").save(path)
            row = source("case", "ABC", (2, 1, 12, 8))
            row.update(source_size_bytes=str(path.stat().st_size), source_mtime_ns=str(path.stat().st_mtime_ns),
                       source_sha256=s3.s2.sha_file(path), width="20", height="10")
            names = s3.overlay(source_root, row, base / "output")
            self.assertEqual(len(names), 3)
            self.assertTrue(all((base / "output" / name).is_file() for name in names))


if __name__ == "__main__":
    unittest.main()
