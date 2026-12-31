from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from collect import androidworld_verified_examples as examples
from collect.grounding_dataset import screenshot_hash, write_json


class VerifiedExamplesTests(unittest.TestCase):
    def test_geometry_requires_one_visible_target_without_overlap(self):
        node = dict(is_visible=True, is_enabled=True, is_clickable=True, text="test",
                    package_name=examples.PACKAGES["clock"], bbox_pixels=dict(x_min=0, y_min=0, x_max=8, y_max=8))
        def resolve(nodes):
            return examples.target_box(nodes, "clock", "test", [4, 4], [8, 8])
        self.assertEqual(resolve([node]), [0, 0, 8, 8])
        self.assertIsNone(resolve([dict(node, is_selected=True)]))
        self.assertIsNone(resolve([node, dict(node, text="other")]))
        self.assertIsNone(resolve([node, dict(node, bbox_pixels=dict(x_min=0, x_max=2, y_min=0, y_max=2))]))

    def test_all_sources_must_pass_audit_before_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "output"
            write_json(root / "local/records.json", [])
            with patch.object(examples, "audit_trials", side_effect=[{"manifest_sha256": "ok"}, ValueError("invalid")]):
                with self.assertRaisesRegex(ValueError, "invalid"):
                    examples.export([(None, root / "local"), (None, root / "transfer")], out)
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                examples.export([(None, root / "calibration")], out)

    def test_pre_action_only_and_repeated_input_has_one_real_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase = root / "local"
            positive = dict(status="returned", initial=0, final=1, physical_attempts=3)
            write_json(phase / "records.json", [positive, dict(positive, final=0)])
            case = phase / "case_001"
            write_json(case / "case.json", dict(app="clock", task="LocalOpen", mode="live", goal="SECRET"))
            image = Image.new("RGB", (8, 8), "green")
            for i in range(1, 4):
                action = case / "observed_actions" / f"action_{i:04d}"
                write_json(action / "action.json", dict(action=dict(x=i, y=4),
                           before=dict(image_size=[8, 8], pixel_sha256=screenshot_hash(image))))
                write_json(action / "before_elements.json", [dict(is_visible=True, is_enabled=True, is_clickable=True,
                           package_name=examples.PACKAGES["clock"], text="Clock",
                           bbox_pixels=dict(x_min=0, y_min=0, x_max=8, y_max=8))])
                image.save(action / "before.png")
            decision = dict(checker="local_open_v1", intent="Open 'Clock'", history=["SECRET"])
            with patch.object(examples, "audit_trials", return_value={"manifest_sha256": "ok"}), \
                    patch.object(examples, "bound_decision", side_effect=[{"checker": "setup"}, decision, decision]):
                report = examples.export([(None, phase)], root / "output")
            rows = examples.read(root / "output/train.json")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["point_pixels"], [2, 4])
            self.assertNotIn("SECRET", str(rows))
            self.assertNotIn(tmp, str(rows))
            self.assertEqual(report["counts"]["excluded_attempts"], 1)
            self.assertEqual(report["counts"]["setup"], 1)
            self.assertEqual(report["counts"]["same_box_different_point"], 1)
            with Image.open(root / "output" / rows[0]["image"]) as saved:
                self.assertEqual(saved.tobytes(), image.tobytes())
