import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.androidcontrol_grounding import human_click
from collect.grounding_dataset import file_hash, write_json
from collect.run_human_reference import verify_human_cohort


class HumanReferenceTests(unittest.TestCase):
    def setUp(self):
        stream = io.BytesIO()
        Image.new("RGB", (100, 200), "white").save(stream, format="PNG")
        self.png = stream.getvalue()

    def test_training_instruction_remains_human_text_without_action_json(self):
        row, reason = human_click("Open settings", {"action_type": "click", "x": 30, "y": 40}, self.png, 5, 2)
        self.assertIsNone(reason)
        self.assertEqual(row["instruction"], "Open settings")
        self.assertEqual(row["point_pixels"], [30, 40])
        self.assertNotIn("bbox", row)

    def test_other_actions_are_not_reinterpreted_as_grounding_clicks(self):
        row, reason = human_click("Enter text", {"action_type": "input_text", "x": 30, "y": 40}, self.png, 5, 2)
        self.assertIsNone(row)
        self.assertEqual(reason, "non_click")

    def test_nonfinite_boolean_and_outside_coordinates_cannot_enter_training(self):
        for value in [float("nan"), True, -1, 100]:
            row, reason = human_click("Open settings", {"action_type": "click", "x": value, "y": 40}, self.png, 5, 2)
            self.assertIsNone(row)
            self.assertIn(reason, {"invalid_coordinates", "outside_image"})

    def test_queue_rejects_changed_source_protocol_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = root / "plan.json"
            write_json(root / "train.json", [])
            write_json(plan, {"study_type": "exploratory_human_demonstration_reference",
                "reuse_completed_pilot_seed_42": False, "train_manifest": str(root / "train.json")})
            write_json(root / "manifest.json", {"status": "completed", "plan_sha256": "another-protocol",
                                               "train_sha256": file_hash(root / "train.json")})
            with self.assertRaisesRegex(ValueError, "registered source"):
                verify_human_cohort(plan)

    def test_queue_does_not_count_repeated_images_as_matched_unique_exposure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = root / "plan.json"
            write_json(root / "train.json", [{"image_sha256": "same-image"}] * 2)
            write_json(plan, {"study_type": "exploratory_human_demonstration_reference",
                "reuse_completed_pilot_seed_42": False, "train_manifest": str(root / "train.json"), "training_examples": 2})
            write_json(root / "manifest.json", {"status": "completed", "plan_sha256": file_hash(plan),
                                               "train_sha256": file_hash(root / "train.json")})
            with self.assertRaisesRegex(ValueError, "unique screenshots"):
                verify_human_cohort(plan)


if __name__ == "__main__":
    unittest.main()
