from __future__ import annotations

import unittest

from scripts.vnlp_apply_review_rules import applied_row, bbox


def source(raw: str) -> dict:
    return {"image_id": "1", "snapshot_id": "snapshot", "relative_path": "one_row/a.jpg",
            "source_sha256": "a" * 64, "raw_plate": raw, "x1": "1", "y1": "2",
            "x2": "10", "y2": "12", "width": "20", "height": "20",
            "exact_duplicate_group": "", "near_duplicate_groups": "", "review_reasons": ""}


class AppliedReviewRulesFixture(unittest.TestCase):
    def test_review_correction_then_text_rule_and_bbox(self) -> None:
        decision = {"status": "corrected_in_derived", "proposed_plate": "BC36c23990",
                    "proposed_bbox_xyxy": "2,3,11,13", "decision_id": "D1", "reviewer": "human",
                    "reviewed_at_utc": "2026-09-26T00:00:00Z", "reason": "visual"}
        result = applied_row(source("B36C23990"), decision)
        self.assertEqual(result["plate_before_text_rules"], "BC36c23990")
        self.assertEqual(result["derived_plate"], "36C23990")
        self.assertEqual(result["derived_bbox_xyxy"], "2,3,11,13")
        self.assertEqual(result["include_status"], "accepted_for_next_stage")

    def test_pending_stays_quarantined_and_rejected_stays_excluded(self) -> None:
        self.assertEqual(applied_row(source("80h10469"), None)["include_status"],
                         "quarantined_pending_review")
        decision = {"status": "rejected_for_detection", "proposed_plate": "",
                    "proposed_bbox_xyxy": "", "decision_id": "D2", "reviewer": "human",
                    "reviewed_at_utc": "2026-09-26T00:00:00Z", "reason": "visual"}
        self.assertEqual(applied_row(source("80h10469"), decision)["include_status"],
                         "excluded_reviewer_rejected")

    def test_bad_review_bbox_is_not_clipped(self) -> None:
        with self.assertRaises(ValueError):
            bbox("0,0,21,10", 20, 20)

    def test_bulk_retention_keeps_undecided_without_forging_review(self) -> None:
        queued = applied_row(source("80h10469"), None, retain_undecided=True, queued=True)
        self.assertEqual(queued["review_status"], "retained_by_user_instruction")
        self.assertEqual(queued["include_status"], "accepted_for_next_stage")
        self.assertEqual(queued["acceptance_basis"], "user_bulk_retention_instruction")
        self.assertEqual(queued["derived_plate"], "80H10469")
        self.assertEqual(queued["reviewer"], "")
        self.assertEqual(queued["decision_id"], "")
        ordinary = applied_row(source("80h10469"), None, retain_undecided=True)
        self.assertEqual(ordinary["review_status"], "not_in_review_queue")

    def test_individual_rejection_overrides_bulk_retention(self) -> None:
        decision = {"status": "rejected_for_detection", "proposed_plate": "",
                    "proposed_bbox_xyxy": "", "decision_id": "D2", "reviewer": "human",
                    "reviewed_at_utc": "2026-09-26T00:00:00Z", "reason": "visual"}
        result = applied_row(source("80h10469"), decision, retain_undecided=True, queued=True)
        self.assertEqual(result["include_status"], "excluded_reviewer_rejected")
        self.assertEqual(result["acceptance_basis"], "individual_review_decision")

    def test_group_visual_check_is_recorded_without_inventing_per_image_details(self) -> None:
        row = applied_row(source("80h10469"), None, retain_undecided=True,
                          queued=True, user_reviewed_queue=True)
        self.assertEqual(row["review_status"], "approved_by_user_visual_check")
        self.assertEqual(row["acceptance_basis"], "user_attested_visual_check_all_773")
        self.assertEqual(row["include_status"], "accepted_for_next_stage")
        self.assertEqual(row["reviewer"], "")
        self.assertEqual(row["reviewed_at_utc"], "")
        self.assertEqual(row["review_reason"], "")


if __name__ == "__main__":
    unittest.main()
