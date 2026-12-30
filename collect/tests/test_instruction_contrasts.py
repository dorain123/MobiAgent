import unittest

from collect.audit_public_instruction_contrasts import separated, summarize_contrasts


class InstructionContrastTests(unittest.TestCase):
    def test_boundary_touching_boxes_cannot_imply_distinct_point_requirements(self):
        self.assertFalse(separated([0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5]))
        self.assertTrue(separated([0, 0, 0.4, 0.5], [0.6, 0, 1, 0.5]))

    def test_same_prediction_cannot_satisfy_both_strictly_separated_targets(self):
        rows = [{"id": "a", "image_sha256": "image", "instruction_sha256": "first",
                 "bbox": [0, 0, 0.4, 0.4], "point": [0.2, 0.2]},
                {"id": "b", "image_sha256": "image", "instruction_sha256": "second",
                 "bbox": [0.6, 0.6, 1, 1], "point": [0.2, 0.2]}]
        summary = summarize_contrasts(rows)
        self.assertEqual(summary["metrics"]["joint_correct"]["macro_screenshot_mean"], 0)
        self.assertEqual(summary["metrics"]["aligned_minus_crossed"]["macro_screenshot_mean"], 0)

    def test_two_invalid_responses_are_not_counted_as_a_shared_valid_location(self):
        rows = [{"id": "a", "image_sha256": "image", "instruction_sha256": "first",
                 "bbox": [0, 0, 0.4, 0.4], "point": None},
                {"id": "b", "image_sha256": "image", "instruction_sha256": "second",
                 "bbox": [0.6, 0.6, 1, 1], "point": None}]
        summary = summarize_contrasts(rows)
        self.assertEqual(summary["metrics"]["same_valid_point"]["macro_screenshot_mean"], 0)
        self.assertEqual(summary["metrics"]["both_invalid"]["macro_screenshot_mean"], 1)


if __name__ == "__main__":
    unittest.main()
