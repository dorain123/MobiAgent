import copy
import unittest

from collect.plot_grounding_results import MATRIX_CONDITIONS, MATRIX_SPLITS, check_matrix_coverage, percent


def complete_report():
    item = {"n": 10, "base_correct": 5, "base_accuracy": 0.5,
            "seeds": {str(seed): {} for seed in [42, 43, 44]}}
    return {"study": "matrix_v2", "conditions": {
        condition: {split: copy.deepcopy(item) for split in MATRIX_SPLITS} for condition in MATRIX_CONDITIONS}}


class MatrixPublicationPlotTests(unittest.TestCase):
    def test_tie_rounding_is_explicit_and_consistent_with_the_original_paper_table(self):
        self.assertEqual(percent(0.65625), "65.63")
        self.assertEqual(percent(0.78125), "78.13")

    def test_incomplete_seed_set_cannot_be_drawn_as_a_complete_matrix(self):
        report = complete_report()
        del report["conditions"]["intent"]["desktop"]["seeds"]["44"]
        with self.assertRaisesRegex(ValueError, "all three"):
            check_matrix_coverage(report)

    def test_mixed_baselines_cannot_be_presented_as_paired_condition_comparisons(self):
        report = complete_report()
        report["conditions"]["osgenesis"]["mobile"]["base_correct"] = 4
        with self.assertRaisesRegex(ValueError, "baseline/cohort"):
            check_matrix_coverage(report)

    def test_complete_registered_coverage_is_accepted(self):
        check_matrix_coverage(complete_report())


if __name__ == "__main__":
    unittest.main()
