import unittest

from collect.summarize_grounding_study import mean_seed_cluster_interval


class StudyStatisticsTests(unittest.TestCase):
    def test_shared_test_examples_are_not_multiplied_by_training_seeds(self):
        before = [{"id": str(index), "image_sha256": "image-a" if index < 2 else "image-b", "correct": value}
                  for index, value in enumerate([False, False, True])]
        first = [{**row, "correct": value} for row, value in zip(before, [True, True, False])]
        second = [dict(row) for row in before]
        result = mean_seed_cluster_interval(before, [first, second], repetitions=100)
        self.assertEqual(result["test_examples"], 3)
        self.assertEqual(result["fixed_training_seeds"], 2)
        self.assertEqual(result["screenshots"], 2)
        self.assertAlmostEqual(result["delta"], 1 / 6)

    def test_uniform_regression_remains_negative_in_every_cluster_resample(self):
        before = [{"id": "a", "image_sha256": "screen", "correct": True}]
        after = [{**before[0], "correct": False}]
        result = mean_seed_cluster_interval(before, [after, after], repetitions=100)
        self.assertEqual(result["delta"], -1)
        self.assertEqual(result["conditional_screenshot_bootstrap_95_percent_ci"], [-1, -1])


if __name__ == "__main__":
    unittest.main()
