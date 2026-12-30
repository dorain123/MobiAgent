import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from collect.export_public_grounding_points import coordinate_only_response, export_cell
from collect.grounding_dataset import file_hash
from collect.score_released_points import score_cell


class PublicPointReleaseTests(unittest.TestCase):
    def test_extra_model_text_is_not_treated_as_coordinate_only_json(self):
        self.assertTrue(coordinate_only_response('{"point": [12, 20]}'))
        self.assertFalse(coordinate_only_response('{"point": [12, 20], "label": "test-person"}'))
        self.assertFalse(coordinate_only_response('Look near test-person: {"point": [12, 20]}'))

    def test_numeric_but_out_of_bounds_response_stays_withheld(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = [{"id": "sample", "image_sha256": "screen", "instruction": "target", "bbox": [0, 0, 0.5, 0.5]}]
            row = {"id": "sample", "image_sha256": "screen", "instruction_sha256": hashlib.sha256(b"target").hexdigest(),
                "coordinate_space": "pixels", "input_size": [100, 100], "point": None, "correct": False,
                "bbox": data[0]["bbox"], "platform": "android", "element_type": "text",
                "raw_output": '{"point": [9999999999, 20]}'}
            source = root / "original.jsonl"
            source.write_text(json.dumps(row), encoding="utf-8")
            metadata = export_cell(source, data, root / "released.jsonl")
            released = json.loads((root / "released.jsonl").read_text(encoding="utf-8"))
            self.assertIsNone(released["raw_output"])
            self.assertTrue(released["raw_output_withheld"])
            self.assertEqual(released["raw_output_sha256"], hashlib.sha256(row["raw_output"].encode()).hexdigest())
            rescored = score_cell(root / "released.jsonl", metadata)
            self.assertEqual(rescored["n"], 1)
            self.assertEqual(rescored["correct"], 0)
            self.assertEqual(rescored["raw_parser_unavailable"], 1)

    def test_public_metric_recomputation_rejects_an_incorrect_stored_hit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "points.jsonl"
            row = {"id": "sample", "point": [0.8, 0.8], "bbox": [0, 0, 0.5, 0.5], "correct": True,
                   "raw_output": None, "raw_output_withheld": True}
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hit decision"):
                score_cell(path, {"n": 1, "release_sha256": file_hash(path)})

    def test_public_metric_recomputation_rejects_duplicate_test_examples(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "points.jsonl"
            path.write_text('{"id":"same"}\n{"id":"same"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                score_cell(path, {"n": 2, "release_sha256": file_hash(path)})


if __name__ == "__main__":
    unittest.main()
