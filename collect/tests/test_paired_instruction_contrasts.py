import unittest

from collect.compare_instruction_contrasts import average_models, compare_cells, paired_difference


class PairedInstructionContrastTests(unittest.TestCase):
    def test_macro_and_micro_can_have_opposite_directions(self):
        baseline = {"few_pairs": (1, 1), "many_pairs": (0, 10)}
        adapted = {"few_pairs": (0, 1), "many_pairs": (2, 10)}
        result = paired_difference(adapted, baseline, draws=200)
        self.assertLess(result["macro_screenshot_difference"], 0)
        self.assertGreater(result["micro_pair_difference"], 0)

    def test_paired_identical_models_have_zero_interval(self):
        model = {"first": (1, 2), "second": (0, 3)}
        result = paired_difference(model, model, draws=200)
        self.assertEqual(result["macro_conditional_paired_bootstrap_95_ci"], [0, 0])
        self.assertEqual(result["micro_conditional_paired_bootstrap_95_ci"], [0, 0])

    def test_models_do_not_multiply_the_screenshot_denominator(self):
        model = {"image": (1, 2)}
        self.assertEqual(average_models([model, model, model]), model)

    def test_missing_seed_is_rejected_instead_of_selecting_available_models(self):
        with self.assertRaisesRegex(ValueError, "Every requested condition"):
            compare_cells({"base": [], "target/42": []}, ["target"], [42, 43, 44])

    def test_different_screenshot_pair_denominators_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "identical eligible"):
            paired_difference({"a": (1, 2)}, {"a": (1, 3)}, draws=200)


if __name__ == "__main__":
    unittest.main()
