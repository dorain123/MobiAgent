"""Filtered candidate evidence must predate execution without changing agent inputs."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from auto_explore.adapters.androidworld import AndroidWorldDevice
from auto_explore.core import dfs
from auto_explore.core.runtime import FeatureFlags, MetricsCollector, RuntimeContext
from collect.androidworld_frontier import FrontierRecorder


XML = '<root><node clickable="true" text="Example" bounds="[0,0][8,8]" resource-id="sample"/></root>'
ITEM = {"rank": 4, "single_step_task": 'click "Example"', "action_kind": "transition",
        "reason": "PRIVATE_REASON", "_frontier": {"id": 999}}


class FrontierTests(unittest.TestCase):
    def test_duplicate_label_cannot_create_false_control_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = FrontierRecorder(tmp)
            duplicate = XML.replace("</root>", '<node clickable="true" text="Example" bounds="[9,9][16,16]"/></root>')
            recorder.record([ITEM], app="demo", depth=0, screenshot_b64="YWJj",
                            hierarchy=duplicate, history=[], stage="initial", offset=0)
            data = json.loads((recorder.folder / "frontier_0001.json").read_bytes())
            self.assertIsNone(data["candidates"][0]["control_sha256"])
            self.assertIsNotNone(data["state_sha256"])

    def test_regeneration_preserves_absolute_position_and_prior_states_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = FrontierRecorder(tmp)
            args = dict(app="demo", depth=1, screenshot_b64="YWJj",
                        history=[{"source_task": "PRIVATE_INPUT", "action_kind": "input"}])
            recorder.record([], stage="initial", offset=0, hierarchy=XML, **args)
            refs = recorder.record([ITEM], stage="regenerate", offset=1,
                                   hierarchy=XML.replace('text=', 'selected="true" text='), **args)
            first, second = [json.loads(f.read_bytes()) for f in sorted(recorder.folder.glob("*.json"))]
            self.assertEqual(first["candidates"], [])
            self.assertEqual(first["previous_frontier_states"], [])
            self.assertEqual(second["previous_frontier_states"], [first["state_sha256"]])
            self.assertNotEqual(first["state_sha256"], second["state_sha256"])
            self.assertEqual(second["prefix"][0]["action_kind"], "input")
            self.assertNotIn("PRIVATE", json.dumps(second))
            self.assertEqual(refs[1]["position"], 2)
            self.assertEqual(second["candidates"][0]["position"], 2)
            self.assertEqual(second["candidates"][0]["rank"], 4)
            self.assertIsNotNone(second["candidates"][0]["control_sha256"])
            self.assertEqual(ITEM["_frontier"]["id"], 999)

    def test_only_explicit_recorder_binds_decision_even_when_execution_fails(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                device = AndroidWorldDevice.__new__(AndroidWorldDevice)
                device.app_name, device.output = "demo", Path(tmp)
                if enabled:
                    device.frontier_recorder = FrontierRecorder(tmp)
                runtime = RuntimeContext(FeatureFlags(popup_auto_dismiss=False), MetricsCollector())
                with mock.patch.object(dfs, "_capture_screen", return_value=("YWJj", XML)), \
                        mock.patch.object(dfs, "get_hierarchy_text", return_value=XML), \
                        mock.patch.object(dfs, "get_screenshot"), \
                        mock.patch.object(dfs, "_current_screenshot_path", return_value=None), \
                        mock.patch.object(dfs, "call_explorer_model", return_value=([ITEM], None)), \
                        mock.patch.object(dfs, "execute_decider_one_step", side_effect=dfs.ArtifactWriteError("stop")) as execute, \
                        self.assertRaises(dfs.ArtifactWriteError):
                    dfs.explore_dfs(
                        app_name="demo", depth_limit=1, breadth=1, current_depth=0,
                        decider_client=None, decider_model="fixture", explorer_client=None, explorer_model="fixture",
                        device=device, device_type="Android", use_qwen3=False, allow_hierarchy_text_decider=False,
                        data_dir=tmp, actions=[], reacts=[], step_counter=[0], path_counter=[0],
                        partial_path_counter=[0], page_counter=[0], steps_dir=tmp, paths_dir=tmp,
                        partial_paths_dir=tmp, enable_ui_semantic_collect=False, ui_pages_dir=tmp,
                        page_registry={}, collect_queue=None, queue_lock=None, index_lock=None,
                        index_path=None, ui_collect_async=False, ui_collect_queue_size=0, runtime=runtime,
                    )
                self.assertNotIn("frontier", execute.call_args.kwargs)
                self.assertEqual(execute.call_args.kwargs["step_task"], ITEM["single_step_task"])
                decision = json.loads((device.output / "decisions/decision_0001.json").read_bytes())
                if enabled:
                    raw = (device.output / "frontiers/frontier_0001.json").read_bytes()
                    self.assertEqual(decision["frontier"], {"id": 1, "position": 1,
                                                           "sha256": hashlib.sha256(raw).hexdigest()})
                    self.assertLessEqual(json.loads(raw)["created_unix_ns"], decision["created_unix_ns"])
                else:
                    self.assertNotIn("frontier", decision)
                    self.assertFalse((device.output / "frontiers").exists())
