import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from collect.grounding_dataset import file_hash
from collect.run_grounding_matrix import assert_complete_matrix, check_reuse, validate_cohorts


class MatrixCohortTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "x", "image_sha256": "train-image", "point_pixels": [2, 3],
                    "image_size": [10, 10], "bbox": [0, 0, 0.5, 0.5], "instruction": "target"}
        self.training = {key: [dict(self.row)] for key in ["target", "template", "intent", "osgenesis"]}
        self.evaluation = {"mobile": [{"image_sha256": "test-image"}]}

    def test_instruction_changes_preserve_the_counterfactual_click_evidence(self):
        self.training["intent"][0]["instruction"] = "Open the target to inspect details"
        validate_cohorts(self.training, self.evaluation, 1)
        self.training["intent"][0]["point_pixels"] = [8, 9]
        with self.assertRaises(ValueError):
            validate_cohorts(self.training, self.evaluation, 1)

    def test_overlap_with_any_transfer_endpoint_blocks_training(self):
        self.evaluation["web"] = [{"image_sha256": "train-image"}]
        with self.assertRaises(ValueError):
            validate_cohorts(self.training, self.evaluation, 1)

    def test_volume_matching_is_required_for_the_reference(self):
        self.training["osgenesis"] = []
        with self.assertRaises(ValueError):
            validate_cohorts(self.training, self.evaluation, 1)

    def test_incomplete_matrix_cannot_be_reported_as_complete(self):
        cells = {key: {"status": "completed"} for key in [
            "base/mobile", "target/seed_42", "target/seed_42/mobile"]}
        assert_complete_matrix({"cells": cells}, ["target"], [42], ["mobile"])
        del cells["target/seed_42/mobile"]
        with self.assertRaises(ValueError):
            assert_complete_matrix({"cells": cells}, ["target"], [42], ["mobile"])

    def test_reuse_rescores_raw_answers_and_rejects_changed_adapter_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"id": "x", "image_sha256": "screen", "instruction": "target", "bbox": [0, 0, 0.5, 0.5]}
            prediction = {"id": "x", "image_sha256": "screen", "bbox": row["bbox"],
                "instruction_sha256": hashlib.sha256(b"target").hexdigest(), "coordinate_space": "pixels",
                "input_size": [100, 100], "raw_output": '{"point": [10, 10]}', "point": [0.1, 0.1], "correct": True}
            (root / "predictions.jsonl").write_text(json.dumps(prediction), encoding="utf-8")
            (root / "raw.jsonl").write_text(json.dumps(prediction), encoding="utf-8")
            (root / "summary.json").write_text(json.dumps({"coordinate_space": "pixels", "adapter": None}), encoding="utf-8")
            evidence = {key: {"path": str(root / name), "sha256": file_hash(root / name)}
                        for key, name in [("summary", "summary.json"), ("raw_predictions", "raw.jsonl"),
                                          ("predictions", "predictions.jsonl")]}
            evidence["adapter_sha256"] = None
            check_reuse(root, [row], evidence, {"coordinate_space": "pixels", "adapter": None}, None)
            with self.assertRaises(ValueError):
                check_reuse(root, [row], evidence, {"coordinate_space": "pixels", "adapter": None}, "other-adapter")
            prediction["correct"] = False
            (root / "predictions.jsonl").write_text(json.dumps(prediction), encoding="utf-8")
            evidence["predictions"]["sha256"] = file_hash(root / "predictions.jsonl")
            with self.assertRaises(ValueError):
                check_reuse(root, [row], evidence, {"coordinate_space": "pixels", "adapter": None}, None)


if __name__ == "__main__":
    unittest.main()
