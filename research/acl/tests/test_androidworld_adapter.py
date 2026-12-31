"""Protect device ownership, coordinate meaning, budgets and failed-action evidence."""

import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auto_explore.adapters.androidworld import AndroidWorldDevice, PilotBudget, PilotBudgetExceeded


class AndroidWorldAdapterTests(unittest.TestCase):
    def make_device(self):
        device = object.__new__(AndroidWorldDevice)
        device.env = SimpleNamespace(logical_screen_size=(1080, 2400), device_screen_size=(1080, 2400))
        return device

    def test_unknown_avd_is_rejected_before_actions(self):
        device = self.make_device()
        device.adb_path = "adb"
        with mock.patch("subprocess.check_output", return_value="UserPersonalAvd\nOK\n"):
            with self.assertRaisesRegex(RuntimeError, "unowned"):
                device.assert_owned()

    def test_mismatched_logical_coordinates_are_rejected(self):
        device = self.make_device()
        device.adb_path = "adb"
        device.env.logical_screen_size = (540, 1200)
        with mock.patch("subprocess.check_output", return_value="AutoSearchAndroidWorldAPI33\nOK\n"):
            with self.assertRaisesRegex(RuntimeError, "matching logical"):
                device.assert_owned()

    def test_budget_prevents_extra_model_calls(self):
        budget = PilotBudget(seconds=100, model_calls=1, actions=1)
        budget.take_model_call()
        with self.assertRaises(PilotBudgetExceeded):
            budget.take_model_call()
        self.assertEqual(budget.model_calls, 1)

    def test_splash_or_keyboard_controls_do_not_count_as_target_app_readiness(self):
        device = self.make_device()
        device.app_name = "contacts"
        device.app_package_names = {"contacts": "target.app"}
        box = SimpleNamespace(width=10, height=10)
        foreign = SimpleNamespace(package_name="keyboard", is_enabled=True, is_visible=True, is_clickable=True, is_editable=False, bbox_pixels=box)
        target = SimpleNamespace(package_name="target.app", is_enabled=True, is_visible=True, is_clickable=True, is_editable=False, bbox_pixels=box)
        splash = SimpleNamespace(ui_elements=[foreign])
        ready = SimpleNamespace(ui_elements=[target])
        device.env.get_state = mock.Mock(side_effect=[splash, ready])
        with mock.patch("time.sleep"):
            self.assertIs(device.wait_for_interactive_state(), ready)

    def test_readiness_timeout_keeps_the_last_observation_for_diagnosis(self):
        device = self.make_device()
        device.app_name = "contacts"
        device.app_package_names = {"contacts": "target.app"}
        device.env.get_state = lambda: SimpleNamespace(pixels=np.zeros((24, 12, 3), dtype=np.uint8), ui_elements=[])
        with tempfile.TemporaryDirectory() as directory:
            device.output = Path(directory)
            with mock.patch("time.monotonic", side_effect=[0, 0, 31]), mock.patch("time.sleep"):
                with self.assertRaises(TimeoutError):
                    device.wait_for_interactive_state()
            self.assertTrue((device.output / "readiness_timeout/last.png").is_file())
            self.assertTrue((device.output / "readiness_timeout/last_elements.json").is_file())

    def test_out_of_frame_click_never_reaches_environment(self):
        device = self.make_device()
        device._execute = mock.Mock()
        with self.assertRaises(ValueError):
            device.click(1080, 1200)
        device._execute.assert_not_called()

    def test_swipe_up_keeps_existing_collector_finger_direction(self):
        device = self.make_device()
        device.swipe_with_coords = mock.Mock()
        device.swipe("up")
        start_x, start_y, end_x, end_y = device.swipe_with_coords.call_args.args
        self.assertEqual(start_x, end_x)
        self.assertGreater(start_y, end_y, "AndroidWorld scroll and finger swipe use opposite conventions")

    def test_failed_action_retains_pre_action_observation_and_failure(self):
        device = self.make_device()
        device.budget = None
        device.action_count = 0
        device.env.get_state = lambda: SimpleNamespace(pixels=np.zeros((24, 12, 3), dtype=np.uint8), ui_elements=[])
        device.env.execute_action = mock.Mock(side_effect=RuntimeError("fixture_failure"))
        with tempfile.TemporaryDirectory() as directory:
            device.output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "fixture_failure"):
                device._execute({"action_type": "click", "x": 2, "y": 3})
            folder = Path(directory) / "action_0001"
            self.assertTrue((folder / "before.png").is_file())
            self.assertEqual(json.loads((folder / "action.json").read_text())["status"], "failed")
            self.assertFalse((folder / "after.png").exists())

    def test_pre_observation_failure_is_still_a_durable_failed_attempt(self):
        device = self.make_device()
        device.budget = None
        device.action_count = 0
        device.env.get_state = mock.Mock(side_effect=RuntimeError("observation_failure"))
        with tempfile.TemporaryDirectory() as directory:
            device.output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "observation_failure"):
                device._execute({"action_type": "click", "x": 2, "y": 3})
            path = Path(directory) / "action_0001/action.json"
            self.assertTrue(path.exists(), "Missing frames must not erase attempted actions from the audit")
            self.assertEqual(json.loads(path.read_text())["status"], "failed")

    def test_recorded_element_digest_matches_actual_bytes_on_windows(self):
        device = self.make_device()
        state = SimpleNamespace(pixels=np.zeros((24, 12, 3), dtype=np.uint8), ui_elements=[])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            evidence = device._observe(folder, 'before', state=state)
            self.assertEqual(evidence['elements_sha256'], hashlib.sha256((folder / 'before_elements.json').read_bytes()).hexdigest())

    def test_optional_rule_blocks_selected_navigation_before_sdk_and_keeps_evidence(self):
        device = self.make_device()
        device.budget = PilotBudget()
        device.action_count = 0
        device.ui_rules = True
        device.env.get_state = lambda: SimpleNamespace(pixels=np.zeros((24, 12, 3), dtype=np.uint8), ui_elements=[])
        device.env.execute_action = mock.Mock()
        xml = '<hierarchy><node selected="true" enabled="true" clickable="false" bounds="[0,0][10,10]"><node resource-id="demo:id/navigation_bar_item_icon_container"/></node></hierarchy>'
        device.dump_hierarchy = lambda: xml
        with tempfile.TemporaryDirectory() as directory:
            device.output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, 'already_selected_navigation'):
                device.click(2, 3)
            saved = json.loads((device.output / 'action_0001/action.json').read_text())
            self.assertEqual(saved['status'], 'rejected_by_ui_rule')
            self.assertFalse(saved['ui_rule']['allowed'])
            self.assertTrue((device.output / 'action_0001/ui_rule.xml').is_file())
            self.assertEqual(device.budget.actions, 1, 'Rejected attempts must remain within the finite attempt budget')
        device.env.execute_action.assert_not_called()

    def test_click_rule_does_not_make_backtracking_depend_on_an_available_ui_tree(self):
        device = self.make_device()
        device.budget = None
        device.action_count = 0
        device.ui_rules = True
        device.env.get_state = lambda: SimpleNamespace(pixels=np.zeros((24, 12, 3), dtype=np.uint8), ui_elements=[])
        device.env.execute_action = mock.Mock()
        device.dump_hierarchy = mock.Mock(side_effect=RuntimeError('tree unavailable'))
        with tempfile.TemporaryDirectory() as directory, mock.patch('time.sleep'):
            device.output = Path(directory)
            device.keyevent('back')
        device.env.execute_action.assert_called_once()
        device.dump_hierarchy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
