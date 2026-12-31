import unittest

from collect.androidworld_model_review_probe import comparison


class ModelReviewTests(unittest.TestCase):
    def test_swaps_require_same_pixels_distinct_labels_and_distinct_points(self):
        cases = {0: dict(image_sha256="frame", instruction="One", point_pixels=[5, 5]),
                 1: dict(image_sha256="frame", instruction="Two", point_pixels=[8, 5]),
                 2: dict(image_sha256="another", instruction="Three", point_pixels=[9, 5])}
        details = {0: dict(boxes=[[0, 0, 8, 8]] * 2, hits=[True, True]),
                   1: dict(boxes=[None, None], hits=[None, None])}
        result = comparison(cases, details)
        self.assertEqual(result["ordered_pairs"], 2)
        self.assertEqual(result["distinct_screens"], 1)
        self.assertEqual(result["doubly_boxed"], 1)
        self.assertEqual(result["lost"], 1)
        cases[1]["instruction"] = " one "
        self.assertEqual(comparison(cases, details)["ordered_pairs"], 0)
        cases[1]["instruction"], cases[1]["point_pixels"] = "Different", [5, 5]
        self.assertEqual(comparison(cases, details)["ordered_pairs"], 0)
