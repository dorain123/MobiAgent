import copy
import unittest

from research.acl.scripts.recompute_public_matrix import EXPECTED, recompute_matrix


def public_cells():
    rows = [{"id": str(index), "image_sha256": str(index), "instruction_sha256": str(index),
             "bbox": [0, 0, 1, 1], "coordinate_space": "pixels", "input_size": [28, 28],
             "correct": index == 0, "point": [0.5, 0.5] if index == 0 else None} for index in range(2)]
    return {name: copy.deepcopy(rows) for name in EXPECTED}


class PublicMatrixRecomputationTests(unittest.TestCase):
    def test_a_released_matrix_reproduces_paired_zero_changes_without_tripling_sample_size(self):
        report = recompute_matrix(public_cells())
        item = report["conditions"]["intent"]["desktop"]
        self.assertEqual(item["n"], 2)
        self.assertEqual(item["mean_accuracy"], 0.5)
        self.assertEqual(item["mean_seed_vs_base"]["conditional_screenshot_bootstrap_95_percent_ci"], [0, 0])
        self.assertEqual(report["contrasts"]["intent_minus_target"]["desktop"]["conditional_screenshot_bootstrap_95_ci"], [0, 0])

    def test_missing_condition_cell_cannot_be_presented_as_a_complete_public_matrix(self):
        cells = public_cells()
        del cells["osgenesis_seed_44_web"]
        with self.assertRaisesRegex(ValueError, "all four"):
            recompute_matrix(cells)

    def test_identical_row_counts_do_not_allow_annotations_to_change_across_models(self):
        cells = public_cells()
        cells["base_mobile"][0]["instruction_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "annotations"):
            recompute_matrix(cells)


if __name__ == "__main__":
    unittest.main()
