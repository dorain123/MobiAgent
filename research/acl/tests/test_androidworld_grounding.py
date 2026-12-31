"""Ensure repeated DFS prefixes and controller done do not inflate supervision."""

import contextlib
from collections import Counter
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

from collect.androidworld_grounding import file_hash, main, single_step_samples
from collect.grounding_dataset import screenshot_hash


class AndroidWorldGroundingTests(unittest.TestCase):
    def test_executed_step_survives_failed_episode_without_completed_path(self):
        with tempfile.TemporaryDirectory() as directory:
            step = Path(directory) / "step_0007"
            step.mkdir()
            Image.new("RGB", (12, 24), "blue").save(step / "7.jpg")
            (step / "actions.json").write_text(json.dumps({"app_name": "clock", "actions": [
                {"type": "click", "position_x": 6, "position_y": 12, "bounds": [2, 3, 10, 20]}]}))
            (step / "react.json").write_text(json.dumps([{"function": {"name": "click", "parameters": {"target_element": "Save"}}}]))
            rows = single_step_samples(step, "failed_episode", Counter())
            self.assertEqual(len(rows), 1, "An executed grounded step is not lost just because DFS failed to finish its later path")
            self.assertEqual(rows[0]["point_pixels"], [6, 12])
            self.assertEqual(rows[0]["step"], 7)
            self.assertEqual(rows[0]["semantic_completion"], "unverified")

    def test_duplicate_prefix_and_done_never_become_extra_grounding_or_semantic_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            expected = {"episode_id": "episode_001", "task": "ClockStopWatchRunning", "parameters": {}, "seed": 1, "app": "clock"}
            manifest.write_text(json.dumps({"episodes": [expected]}))
            episodes = root / "episodes"
            episode = episodes / "episode_001"
            episode.mkdir(parents=True)
            (episodes / "input_binding.json").write_text(json.dumps({"manifest_sha256": file_hash(manifest), "warmup": False}))
            (episode / "episode.json").write_text(json.dumps({**expected, "status": "collector_returned", "oracle_success": 1}))
            first = episode / "paths/path_0001"
            first.mkdir(parents=True)
            Image.new("RGB", (12, 24), "blue").save(first / "1.jpg")
            actions = {"app_name": "clock", "actions": [{"type": "click", "position_x": 6, "position_y": 12, "bounds": [2, 3, 10, 20]}, {"type": "done", "status": "success"}]}
            reacts = [{"function": {"name": "click", "parameters": {"target_element": "Save"}}}, {"function": {"name": "done", "parameters": {"status": "success"}}}]
            (first / "actions.json").write_text(json.dumps(actions))
            (first / "react.json").write_text(json.dumps(reacts))
            shutil.copytree(first, episode / "paths/path_0002")
            output = root / "conversion"
            with mock.patch.object(sys, "argv", ["converter", "--episodes", str(episodes), "--manifest", str(manifest), "--output", str(output)]), contextlib.redirect_stdout(io.StringIO()):
                main()
            rows = json.loads((output / "grounding_candidates.json").read_text())
            report = json.loads((output / "quality_report.json").read_text())
            self.assertEqual(len(rows), 1)
            self.assertEqual(report["conversion_counts"]["candidate_occurrences"], 2)
            self.assertEqual(report["conversion_counts"]["repeated_prefix_or_candidate"], 1)
            self.assertEqual(rows[0]["semantic_completion"], "unverified", "Even oracle success cannot certify this particular instruction/action")
            self.assertEqual(rows[0]["instruction_quality"], "not_human_validated")
            with Image.open(rows[0]["image"]) as canonical:
                self.assertEqual(screenshot_hash(canonical.convert("RGB")), rows[0]["image_sha256"])
            self.assertEqual(Path(rows[0]["image"]).suffix, ".png")


if __name__ == "__main__":
    unittest.main()
