from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.vnlp_s3_review_app import ReviewStore


class ReviewAppTest(unittest.TestCase):
    def make_store(self, root: Path) -> ReviewStore:
        package = root / "frozen-s3-v1"
        (package / "review").mkdir(parents=True)
        image_id = "a" * 64
        row = {"image_id": image_id, "relative_path": "one_row/a.jpg", "source_sha256": "b" * 64,
               "priority": "1", "reason_codes": "exact_duplicate_conflict", "evidence_refs": "audit:fixture",
               "exact_group": "EX1", "exact_peer_paths": "", "exact_conflict_kind": "bbox_only",
               "near_groups": "", "raw_plate": "36A12345", "raw_bbox_xyxy": "1,2,10,12",
               "review_status": "pending_review", "needs_second_reviewer": "yes",
               **{kind: f"review/{image_id}_{kind}.jpg" for kind in ("image", "overlay", "crop")}}
        with (package / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        evidence = []
        for kind in ("image", "overlay", "crop"):
            rel = row[kind]
            data = b"\xff\xd8\xff" + kind.encode()
            (package / rel).write_bytes(data)
            evidence.append({"relative_path": rel, "sha256": hashlib.sha256(data).hexdigest()})
        with (package / "evidence_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("relative_path", "sha256"))
            writer.writeheader()
            writer.writerows(evidence)
        checks = {"step": "S3", "status": "PASS", "queue_images": 1,
                  "output_sha256": {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                                    for name in ("review_queue.csv", "evidence_manifest.csv")}}
        (package / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
        return ReviewStore(package, root / "progress")

    def test_single_reviewer_exports_without_reason_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = self.make_store(Path(temporary))
            image_id = store.rows[0]["image_id"]
            store.submit({"action": "save", "image_id": image_id, "reviewer": "Reviewer", "status": "approved",
                          "proposed_plate": "", "proposed_bbox_xyxy": ""})
            self.assertEqual(store.export()["exported"], 1)
            reopened = ReviewStore(store.package, store.work)
            self.assertEqual(reopened.decisions[image_id]["reviewer"], "Reviewer")
            with reopened.export_path.open(encoding="utf-8", newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(exported[0]["evidence_crop"], store.rows[0]["crop"])
            self.assertEqual(exported[0]["reason"], "")
            self.assertEqual(exported[0]["second_reviewer"], "")
            reopened.submit({"action": "save", "image_id": image_id, "reviewer": "Reviewer", "status": "uncertain",
                             "proposed_plate": "", "proposed_bbox_xyxy": ""})
            self.assertEqual(reopened.decisions[image_id]["status"], "uncertain")

    def test_changed_evidence_blocks_signing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = self.make_store(Path(temporary))
            image_id = store.rows[0]["image_id"]
            (store.package / store.rows[0]["crop"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Evidence đã thay đổi"):
                store.submit({"action": "save", "image_id": image_id, "reviewer": "Reviewer", "status": "approved",
                              "proposed_plate": "", "proposed_bbox_xyxy": ""})


if __name__ == "__main__":
    unittest.main()
