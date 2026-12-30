import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collect.run_grounding_study import check_completion, check_predictions, git_revision_or_none, logical_cohort_hash
from collect.grounding_dataset import file_hash, write_json
from collect.summarize_grounding_study import summarize_human_reference, verified_study_metadata


class StudyProvenanceTests(unittest.TestCase):
    def test_pending_human_reference_cannot_be_reported_as_complete(self):
        with patch("collect.summarize_grounding_study.verified_study_metadata", side_effect=[
                ({"status": "running"}, {}, None), ({"status": "completed"}, {}, {})]):
            with self.assertRaisesRegex(ValueError, "complete fresh human reference"):
                summarize_human_reference("human", "matrix")

    def test_human_reference_cannot_drop_one_registered_training_seed(self):
        plan = {"study_type": "exploratory_human_demonstration_reference",
                "reuse_completed_pilot_seed_42": False, "seeds": [42, 43, 44]}
        state = {"status": "completed", "cells": {"42": {"status": "completed"}, "43": {"status": "completed"}}}
        with patch("collect.summarize_grounding_study.verified_study_metadata", side_effect=[
                (state, plan, None), ({"status": "completed"}, {}, {})]):
            with self.assertRaisesRegex(ValueError, "seed is missing"):
                summarize_human_reference("human", "matrix")

    def test_post_launch_edits_to_plan_or_cohort_prevent_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = root / "registered_plan.json"
            cohort = root / "train.json"
            write_json(plan, {"study_type": "test"})
            write_json(cohort, [{"instruction": "Search"}])
            write_json(root / "study_state.json", {"plan_sha256": file_hash(plan),
                "dataset_sha256": {"train": file_hash(cohort)}, "code_sha256": {}})
            self.assertEqual(verified_study_metadata(root)[1]["study_type"], "test")
            original = plan.read_bytes()
            write_json(plan, {"study_type": "changed"})
            with self.assertRaisesRegex(ValueError, "plan changed"):
                verified_study_metadata(root)
            plan.write_bytes(original)
            write_json(cohort, [{"instruction": "Pay"}])
            with self.assertRaisesRegex(ValueError, "cohort changed"):
                verified_study_metadata(root)

    def test_frozen_trainer_changes_prevent_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen_code/collect"
            frozen.mkdir(parents=True)
            code = frozen / "trainer.py"
            code.write_text("original", encoding="utf-8")
            write_json(root / "registered_plan.json", {})
            write_json(root / "study_state.json", {"plan_sha256": file_hash(root / "registered_plan.json"),
                "dataset_sha256": {}, "code_sha256": {"trainer.py": file_hash(code)}})
            code.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trainer changed"):
                verified_study_metadata(root)

    def test_history_free_source_archive_does_not_need_or_inherit_git_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(git_revision_or_none(Path(temporary)))

    def test_portable_cohort_identity_ignores_paths_but_preserves_instruction_and_order(self):
        first = {"id": "a", "image": "C:/local/a.jpg", "source": "C:/private/trace", "instruction": "Search"}
        relocated = {**first, "image": "/data/a.jpg", "source": "/data/trace"}
        self.assertEqual(logical_cohort_hash([first]), logical_cohort_hash([relocated]))
        self.assertNotEqual(logical_cohort_hash([first]), logical_cohort_hash([{**first, "instruction": "Pay"}]))
        second = {**first, "id": "b"}
        self.assertNotEqual(logical_cohort_hash([first, second]), logical_cohort_hash([second, first]))

    def test_checkpoint_reuse_requires_matching_data_and_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "completed.json"
            path.write_text(json.dumps({"status": "completed", "steps": 128, "data_sha256": "dataset-a"}))
            self.assertTrue(check_completion(path, {"steps": 128, "data_sha256": "dataset-a"}))
            with self.assertRaises(ValueError):
                check_completion(path, {"steps": 128, "data_sha256": "dataset-b"})

    def test_partial_evaluation_cannot_be_reused_as_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            row = {"id": "a", "image_sha256": "image-a", "bbox": [0, 0, 1, 1]}
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                check_predictions(path, [row, {**row, "id": "b"}])

    def test_different_annotation_cannot_be_reused_under_same_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            row = {"id": "a", "image_sha256": "image-a", "bbox": [0, 0, 1, 1]}
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                check_predictions(path, [{**row, "bbox": [0.2, 0.2, 0.3, 0.3]}])

    def test_same_image_and_id_do_not_allow_a_changed_instruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            row = {"id": "a", "image_sha256": "image-a", "bbox": [0, 0, 1, 1],
                   "instruction_sha256": hashlib.sha256(b"Search").hexdigest()}
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                check_predictions(path, [{**row, "instruction": "Settings"}])


if __name__ == "__main__":
    unittest.main()
