import copy
import unittest

from research.acl.scripts.summarize_registered_contrasts import compare_models


def models():
    rows = [{"id": str(index), "image_sha256": "image", "instruction_sha256": str(index),
             "bbox": [0, 0, 1, 1], "coordinate_space": "pixels", "input_size": [28, 28], "correct": index == 0}
            for index in range(2)]
    return {seed: copy.deepcopy(rows) for seed in [42, 43, 44]}


class RegisteredConditionContrastTests(unittest.TestCase):
    def test_identical_model_sets_have_zero_paired_uncertainty_without_tripling_the_cohort(self):
        result = compare_models(models(), models())
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["mean_accuracy_difference"], 0)
        self.assertEqual(result["conditional_screenshot_bootstrap_95_ci"], [0, 0])

    def test_missing_seed_cannot_selectively_change_a_registered_comparison(self):
        selected = models()
        del selected[44]
        with self.assertRaisesRegex(ValueError, "all three"):
            compare_models(selected, models())

    def test_equal_screenshot_counts_do_not_hide_a_changed_instruction_cohort(self):
        changed = models()
        changed[43][0]["instruction_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "evaluation evidence"):
            compare_models(models(), changed)


if __name__ == "__main__":
    unittest.main()
