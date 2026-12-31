"""Separate task trials from free exploration and keep all attempted goals."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from collect.run_androidworld_task_trials import build_design, check_calibration, summarize


class TaskTrialTests(unittest.TestCase):
    def test_fresh_timer_instances_are_paired_and_do_not_reuse_development_goals(self):
        dev = build_design([], version=2)
        self.assertEqual(build_design([], version=3)["transfer"], dev["transfer"])
        fresh = build_design([], version=4)
        rows = fresh["transfer"]
        self.assertEqual(len(rows), 40)
        goals = {r["goal"] for r in rows}
        self.assertEqual(len(goals), 20)
        self.assertTrue(goals.isdisjoint(r["goal"] for r in dev["transfer"] + dev["calibration"]))
        self.assertTrue(all(r["task"] == "ClockTimerEntry" for r in rows))
        self.assertEqual(sum(r["mode"] == "script" for r in rows[::2]), 10)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["params"], b["params"])
            self.assertNotEqual(a["mode"], b["mode"])

    def test_contacts_waits_out_a_transient_button_and_restores_the_starting_tab(self):
        from collect.run_androidworld_task_trials import ready_contacts

        def node(name, label, selected):
            return dict(resource_id="com.google.android.contacts:id/" + name,
                        package_name="com.google.android.contacts", is_visible=True, is_enabled=True,
                        content_description=label, is_selected=selected, is_clickable=not selected,
                        bbox_pixels=dict(x_min=10, x_max=40, y_min=10, y_max=50))
        splash = [node("floating_action_button", "Create contact", False)]
        other = [node("highlights", "Highlights", True), node("contacts", "Contacts", False)]
        ready = [node("contacts", "Contacts", True), *splash]
        device = Mock()
        from contextlib import nullcontext
        device.decision.return_value = nullcontext()
        history = []
        with patch("collect.run_androidworld_task_trials._elements", side_effect=[other, other, ready, ready]), \
                patch("time.sleep"):
            actual = ready_contacts(None, device, splash, history)
        self.assertEqual(actual, ready)
        device.click.assert_called_once_with(25, 30)
        self.assertEqual(history, ["reset_contacts"])

    def test_two_clock_policies_get_identical_goals_without_calibration_leakage(self):
        design = build_design([])
        pairs = design["transfer"]
        self.assertEqual(len(pairs), 12)
        for offset in range(0, len(pairs), 2):
            first, second = pairs[offset:offset+2]
            self.assertEqual(first["goal"], second["goal"])
            self.assertEqual(first["params"], second["params"])
            self.assertEqual({first["mode"], second["mode"]}, {"script", "model"})
            self.assertNotEqual(first["goal"], design["calibration"][0]["goal"])
        self.assertEqual(len({item["goal"] for item in pairs}), 6)
        self.assertNotEqual(pairs[0]["mode"], pairs[2]["mode"])

    def test_discovery_counts_unsupported_sources_as_errors_not_silent_drops(self):
        with self.assertRaises(ValueError):
            build_design([{"app": "clock", "label": "Reset"}])
        with self.assertRaises(ValueError):
            build_design([{"app": "markor", "label": "Files"}] * 2)

    def test_absent_positive_or_missing_reset_blocks_transfer(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.json"
            row = {"mode": "script", "initial": 0, "final": 1, "reset": 0,
                   "status": "returned", "teardown": "completed"}
            path.write_text(json.dumps([row]), encoding="utf-8")
            check_calibration(path)
            for key, value in [("final", 0), ("reset", None), ("initial", 1), ("teardown", "failed")]:
                path.write_text(json.dumps([{**row, key: value}]), encoding="utf-8")
                with self.assertRaises(ValueError):
                    check_calibration(path)

    def test_missing_attempts_and_missing_outcomes_differ_from_observed_failures(self):
        planned = [{"mode": "model", "task": "ClockTimerEntry"}] * 4
        records = [{**planned[0], "status": "returned", "final": 1},
                   {**planned[0], "status": "planner_rejected", "final": 0},
                   {**planned[0], "status": "technical_error", "final": None}]
        result = summarize(planned, records)["ClockTimerEntry/model"]
        self.assertEqual((result["planned"], result["attempted"], result["observed"], result["positive"]),
                         (4, 3, 2, 1))


if __name__ == "__main__":
    unittest.main()
