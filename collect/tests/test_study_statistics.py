import unittest

from collect.summarize_grounding_study import mean_seed_cluster_interval, paired_seed_cluster_interval


class StudyStatisticsTests(unittest.TestCase):
    def test_two_trained_arms_share_each_screen_draw_across_seeds(self):
        # All gains on one screenshot cancel its losses, including across seeds.
        first = [dict(id="a", image_sha256="p", correct=False),
                 dict(id="b", image_sha256="p", correct=True),
                 dict(id="c", image_sha256="q", correct=True)]
        second = [dict(row, correct=not row["correct"]) for row in first]
        flipped = [dict(first[1], correct=False), dict(first[0], correct=True), first[2]]
        result = paired_seed_cluster_interval({42: first, 43: second}, {43: second, 42: flipped},
                                              repetitions=100)
        self.assertEqual(result["test_examples"], 3)
        self.assertEqual(result["screenshots"], 2)
        self.assertEqual(result["fixed_training_seeds"], 2)
        self.assertEqual(result["conditional_screenshot_bootstrap_95_percent_ci"], [0, 0])

    def test_training_seed_pairs_must_have_identical_evaluation_evidence(self):
        rows = [dict(id="a", image_sha256="first", correct=True)]
        changed = [dict(rows[0], image_sha256="other")]
        for wrong in ({43: rows}, {42: changed}, {42: rows * 2}):
            with self.assertRaises(ValueError):
                paired_seed_cluster_interval({42: rows}, wrong, repetitions=100)
        result = paired_seed_cluster_interval({42: rows}, {42: [dict(rows[0], correct=False)]},
                                              repetitions=100)
        self.assertEqual(result["delta"], -1)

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
