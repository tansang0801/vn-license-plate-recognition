"""Metadata amendment regression checks: no test leakage or unbound review edits."""
import copy
import unittest

from scripts.vnlp_version_evaluation_metadata import ACCEPTED, apply_layout_review


class LayoutAmendmentTests(unittest.TestCase):
    def setUp(self):
        self.baseline = [{'image_id':'kept','group_id':'group1','partition':'train',
                          'layout':'hai_hang','small_q25':'True','brightness':'dark'}]
        self.metadata = {'kept':{'source_sha256':'sha1','include_status':ACCEPTED},
                         'rejected':{'source_sha256':'sha2','include_status':'excluded_reviewer_rejected'}}
        self.assignments = {'kept':{'partition':'train','group_id':'group1'}}
        self.review = [{'sample_id':'M1','image_id':'kept','snapshot_id':'S1',
                        'source_sha256':'sha1','include_status':ACCEPTED,
                        'partition':'train','historical_layout':'hai_hang',
                        'observed_layout':'mot_hang','human_signoff':'not_obtained',
                        'reviewer':'AI','review_date_local':'2026-10-03',
                        'assessment_basis':'native frame and crop'}]

    def run_amendment(self):
        return apply_layout_review(self.baseline,self.review,self.metadata,self.assignments,'S1')

    def test_only_layout_changes_in_independent_copy(self):
        before = copy.deepcopy(self.baseline)
        revised,changes,excluded = self.run_amendment()
        self.assertEqual(self.baseline,before)
        self.assertEqual(revised[0],dict(before[0],layout='mot_hang'))
        self.assertEqual(len(changes),1)
        self.assertEqual(excluded,[])
        self.assertIs(changes[0]['human_signoff'],False)

    def test_rejected_review_is_never_reintroduced(self):
        self.review.append(dict(self.review[0],image_id='rejected',sample_id='M2',
            source_sha256='sha2',include_status='excluded_reviewer_rejected',partition='excluded'))
        revised,changes,excluded = self.run_amendment()
        self.assertEqual([r['image_id'] for r in revised],['kept'])
        self.assertEqual(len(changes),1)
        self.assertEqual(excluded[0]['image_id'],'rejected')

    def test_test_assigned_correction_is_blocked(self):
        self.assignments['kept']['partition']='test'
        with self.assertRaisesRegex(ValueError,'Test correction'):
            self.run_amendment()

    def test_test_row_in_output_population_is_blocked(self):
        self.baseline[0]['partition']='test'
        with self.assertRaisesRegex(ValueError,'Test rows'):
            self.run_amendment()

    def test_wrong_source_hash_is_blocked(self):
        self.review[0]['source_sha256']='unbound'
        with self.assertRaisesRegex(ValueError,'SHA mismatch'):
            self.run_amendment()

    def test_wrong_snapshot_is_blocked(self):
        self.review[0]['snapshot_id']='another'
        with self.assertRaisesRegex(ValueError,'snapshot mismatch'):
            self.run_amendment()

    def test_duplicate_corrections_are_blocked(self):
        self.review.append(dict(self.review[0]))
        with self.assertRaisesRegex(ValueError,'Duplicate key'):
            self.run_amendment()

    def test_old_layout_must_match_parent(self):
        self.review[0]['historical_layout']='mot_hang'
        with self.assertRaisesRegex(ValueError,'Baseline layout'):
            self.run_amendment()

    def test_cannot_invent_human_signoff(self):
        self.review[0]['human_signoff']='approved'
        with self.assertRaisesRegex(ValueError,'human signoff'):
            self.run_amendment()

    def test_partition_cannot_be_changed_by_review(self):
        self.review[0]['partition']='validation'
        with self.assertRaisesRegex(ValueError,'partition mismatch'):
            self.run_amendment()


if __name__ == '__main__':
    unittest.main()
