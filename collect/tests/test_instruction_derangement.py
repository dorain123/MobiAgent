from collections import Counter
import unittest

from collect.grounding_variants import create_variant


class InstructionDerangementTests(unittest.TestCase):
    def test_break_pairing_without_changing_visual_clicks_or_app_label_marginals(self):
        rows = [{"id": str(index), "app": app, "instruction": label, "point_pixels": [index, 2], "image": f"{index}.jpg"}
                for index, (app, label) in enumerate([("A", "a"), ("A", "a"), ("A", "b"), ("A", "c"),
                                                     ("B", "x"), ("B", "y"), ("B", "z")])]
        variant, counts = create_variant(rows, "shuffled_target", seed=42)
        self.assertEqual(counts["within_recorded_app_label_derangement"], len(rows))
        self.assertEqual(variant, create_variant(rows, "shuffled_target", seed=42)[0])
        for app in ["A", "B"]:
            self.assertEqual(Counter(row["instruction"] for row in rows if row["app"] == app),
                             Counter(row["instruction"] for row in variant if row["app"] == app))
        for before, after in zip(rows, variant):
            self.assertNotEqual(before["instruction"], after["instruction"])
            for field in ["id", "app", "point_pixels", "image"]:
                self.assertEqual(before[field], after[field])

    def test_infeasible_app_cannot_silently_drop_examples_or_use_another_app(self):
        rows = [{"id": str(i), "app": "A", "instruction": "same"} for i in range(3)]
        with self.assertRaises(ValueError):
            create_variant(rows, "shuffled_target")


if __name__ == "__main__":
    unittest.main()
