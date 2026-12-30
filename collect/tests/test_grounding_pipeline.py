import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

from collect.grounding_dataset import split_samples, trace_samples, xywh_box
from collect.grounding_experiment import inside, paired_statistics, parse_point, rescore, scale_point


class GroundingDataTests(unittest.TestCase):
    def test_session_split_and_shared_screens_cannot_leak(self):
        rows = [{"session": str(session), "image_sha256": digest}
                for session in range(5) for digest in ["shared", f"unique-{session}"]]
        train, val = split_samples(rows)
        self.assertTrue(train)
        self.assertTrue(val)
        self.assertFalse({r["session"] for r in train} & {r["session"] for r in val})
        self.assertFalse({r["image_sha256"] for r in train} & {r["image_sha256"] for r in val})
        reverse_train, reverse_val = split_samples(list(reversed(rows)))
        self.assertEqual(train, list(reversed(reverse_train)))
        self.assertEqual(val, list(reversed(reverse_val)))

    def test_input_and_synthetic_done_do_not_remove_real_click_supervision(self):
        from collections import Counter
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary)
            actions = [{"type": "click", "position_x": 25, "position_y": 60,
                        "bounds": [10, 40, 40, 80]}, {"type": "input"}, {"type": "done"}]
            reacts = [{"function": {"name": "click", "parameters": {"target_element": "Search"}}},
                      {"function": {"name": "input"}},
                      {"function": {"name": "done", "parameters": {"status": "success"}}}]
            (trace / "actions.json").write_text(json.dumps({"actions": actions}), encoding="utf-8")
            (trace / "react.json").write_text(json.dumps(reacts), encoding="utf-8")
            Image.new("RGB", (100, 200)).save(trace / "1.jpg")
            rows = trace_samples(trace, "session", Counter())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["point"], [250, 300])
            self.assertEqual(rows[0]["bbox"], [0.1, 0.2, 0.4, 0.4])
            self.assertEqual(rows[0]["semantic_completion"], "unverified")

    def test_original_screenspot_boxes_are_xywh(self):
        box = xywh_box([20, 30, 10, 20], 100, 100)
        self.assertEqual(box, [0.2, 0.3, 0.3, 0.5])
        self.assertTrue(inside([0.25, 0.45], box))
        self.assertFalse(inside([0.35, 0.45], box))
        with self.assertRaises(ValueError):
            xywh_box([90, 10, 20, 20], 100, 100)
        self.assertEqual(xywh_box([90, 10, 11, 20], 100, 100), [0.9, 0.1, 1.0, 0.3])

    def test_native_pixel_labels_follow_actual_resized_image(self):
        self.assertEqual(scale_point([360, 1200], [720, 1600], [336, 756]), [168, 567])
        self.assertEqual(scale_point([719, 1599], [720, 1600], [336, 756]), [335, 755])
        with self.assertRaises(ValueError):
            scale_point([720, 0], [720, 1600], [336, 756])

    def test_invalid_predictions_count_as_incorrect(self):
        for output in ['No target', '{"point": [1200, 40]}', '{"point": [true, 20]}']:
            self.assertIsNone(parse_point(output))
        self.assertEqual(parse_point('```json\n{"point": [500, 250]}\n```'), [0.5, 0.25])
        self.assertEqual(parse_point('{"point_2d": [500, 250]}'), [0.5, 0.25])
        self.assertEqual(parse_point('[{"point_2d": [500, 250], "label": "Search"}]'), [0.5, 0.25])
        self.assertIsNone(parse_point('[{"point": [1200, 20]}, {"point": [500, 250]}]'))
        self.assertEqual(parse_point('{"point_2d": [200, 600]}', width=400, height=800), [0.5, 0.75])
        self.assertFalse(inside(None, [0, 0, 1, 1]))

    def test_comparison_pairs_by_id_and_preserves_regressions(self):
        before = [{"id": "a", "correct": True}, {"id": "b", "correct": False}]
        after = [{"id": "b", "correct": True}, {"id": "a", "correct": False}]
        result = paired_statistics(before, after, repetitions=100)
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["regressed_examples"], 1)
        self.assertEqual(result["improved_examples"], 1)
        with self.assertRaises(ValueError):
            paired_statistics(before, [{"id": "x", "correct": True}] * 2)

    def test_comparison_rejects_changed_ground_truth(self):
        row = {"id": "a", "correct": True, "image_sha256": "same", "bbox": [0, 0, 1, 1]}
        changed = {**row, "bbox": [0, 0, 0.5, 0.5]}
        with self.assertRaises(ValueError):
            paired_statistics([row], [changed])

    def test_uncertainty_groups_instructions_on_the_same_screenshot(self):
        before = [{"id": str(i), "image_sha256": "shared", "correct": False} for i in range(3)]
        after = [{**row, "correct": True} for row in before]
        result = paired_statistics(before, after, repetitions=100)
        self.assertEqual(result["screenshot_clusters"], 1)
        self.assertEqual(result["bootstrap_unit"], "screenshot")

    def test_rescore_preserves_raw_answers_and_counts_invalid_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = [{"id": str(i), "instruction": "Search", "image_sha256": f"image-{i}",
                     "bbox": [0.4, 0.6, 0.6, 0.8]} for i in range(2)]
            rows = [{**row, "instruction_sha256": hashlib.sha256(b"Search").hexdigest(),
                     "raw_output": '{"point_2d": [200, 600]}' if i == 0 else "No target",
                     "coordinate_space": "pixels", "input_size": [400, 800], "correct": False}
                    for i, row in enumerate(data)]
            (root / "data.json").write_text(json.dumps(data), encoding="utf-8")
            original = "\n".join(json.dumps(r) for r in rows)
            (root / "raw.jsonl").write_text(original, encoding="utf-8")
            rescore(SimpleNamespace(data=root / "data.json", predictions=root / "raw.jsonl",
                                    output=root / "scores"))
            summary = json.loads((root / "scores/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["count"], 2)
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(summary["invalid_predictions"], 1)
            self.assertEqual((root / "raw.jsonl").read_text(encoding="utf-8"), original)

    def test_rescore_refuses_unmatched_evaluation_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"id": "a", "instruction": "Search", "image_sha256": "original", "bbox": [0, 0, 1, 1]}
            (root / "data.json").write_text(json.dumps([row]), encoding="utf-8")
            (root / "raw.jsonl").write_text(json.dumps({**row, "image_sha256": "different",
                "instruction_sha256": hashlib.sha256(b"Search").hexdigest()}), encoding="utf-8")
            with self.assertRaises(ValueError):
                rescore(SimpleNamespace(data=root / "data.json", predictions=root / "raw.jsonl",
                                        output=root / "scores"))
            self.assertFalse((root / "scores/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
