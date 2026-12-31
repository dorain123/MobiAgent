"""App guidance must reach exploration without exposing hidden task instances."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from collect.run_androidworld_collection import collect_episode, prepare


class CollectionProfileTests(unittest.TestCase):
    def test_profile_reaches_dfs_without_hidden_goal_or_instance_parameters(self):
        task = mock.Mock()
        task.is_successful.side_effect = [0.0, 0.0]
        device = mock.Mock(action_count=0)
        device._observe.return_value = {"fixture": True}
        episode = {"episode_id": "fixture", "task": "FixtureTask", "app": "contacts", "seed": 42,
                   "parameters": {"name": "SEALED_INSTANCE_NAME"}, "hidden_task_goal": "SEALED_TASK_GOAL"}
        profile = "Explore visible local contact form controls."
        configuration = {"mode": "A_free_exploration_task_goal_not_given_to_collector", "model": "fixture",
                         "budget": {"depth": 2, "breadth": 2, "seconds": 240, "model_calls": 16, "physical_actions": 16},
                         "app_profiles": {"contacts": profile}}
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("collect.run_androidworld_collection.task_types", return_value={"FixtureTask": lambda parameters: task}), mock.patch("collect.androidworld_compat.launch_pilot_app"), mock.patch("android_world.env.adb_utils.issue_generic_request"), mock.patch("auto_explore.adapters.androidworld.AndroidWorldDevice", return_value=device), mock.patch("auto_explore.core.dfs.explore_dfs") as explore:
                record = collect_episode(SimpleNamespace(controller=object()), episode, Path(directory) / "fixture", object(), Path(directory), configuration)
        self.assertEqual(record["status"], "collector_returned")
        kwargs = explore.call_args.kwargs
        self.assertEqual(kwargs.get("app_profile_content"), profile)
        self.assertNotIn("SEALED_INSTANCE_NAME", repr(kwargs))
        self.assertNotIn("SEALED_TASK_GOAL", repr(kwargs))
        task.tear_down.assert_called_once()

    def test_prepared_manifest_embeds_profiles_and_preserves_all_twenty_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            profiles.mkdir()
            expected = {app: f"Generic visible {app} functions" for app in ["clock", "contacts", "markor"]}
            for app, content in expected.items():
                (profiles / f"{app}.md").write_text(content, encoding="utf-8")
            prepare(root / "baseline.json")
            prepare(root / "guided.json", profile_dir=profiles)
            baseline = json.loads((root / "baseline.json").read_text(encoding="utf-8"))
            guided = json.loads((root / "guided.json").read_text(encoding="utf-8"))
        self.assertEqual(guided["episodes"], baseline["episodes"])
        self.assertEqual(len(guided["episodes"]), 20)
        self.assertEqual(guided["app_profiles"], expected)


if __name__ == "__main__":
    unittest.main()
