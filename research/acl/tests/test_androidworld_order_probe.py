import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from collect import androidworld_order_probe as probe


class OrderProbeTests(unittest.TestCase):
    def setUp(self):
        self.rows = [((0, 0, 10, 10), "a", "", False, ["first"]),
                     ((10, 0, 20, 10), "b", "", False, ["second"])]
        self.candidates = [{"single_step_task": 'Tap "First"', "action_kind": "navigation"},
                           {"single_step_task": 'Tap "Second"', "action_kind": "transition"}]

    def test_unseen_probability_uses_all_visits_and_keeps_ties(self):
        current = probe.state(self.rows)
        counts = {("app", current, ("resource", "a")): Counter({current: 6, "other": 3}),
                  ("app", current, ("resource", "b")): Counter({current: 1, "other": 2})}
        def choose(seen):
            return probe.novelty_order(self.candidates, "app", self.rows, seen, counts)
        self.assertTrue(choose({current}))
        self.assertFalse(choose({current, "other"}))
        counts.pop(("app", current, ("resource", "a")))
        self.assertIsNone(choose({current}))

    def test_nested_click_and_ambiguous_text_must_not_receive_credit(self):
        rows = self.rows + [((0, 0, 20, 10), "parent", "", False, ["first"])]
        self.assertIsNone(probe.control(rows, point=(4, 4)))
        self.assertIsNone(probe.control(rows, label="first"))

    def test_archived_device_elements_and_live_xml_use_the_same_resource_id(self):
        from collect.androidworld_frontier import _widgets

        elements = [{"is_clickable": True, "resource_name": None, "resource_id": "demo:id/new",
                     "class_name": "Button", "content_description": "Add",
                     "bbox_pixels": dict(x_min=0, x_max=10, y_min=0, y_max=20)}]
        xml = ('<hierarchy><node clickable="true" resource-id="demo:id/new" class="Button" '
               'content-desc="Add" bounds="[0,0][10,20]"/></hierarchy>')
        self.assertEqual(probe.widgets(elements), _widgets(xml))
        self.assertEqual(probe.control(probe.widgets(elements), label="add"), ("resource", "demo:id/new"))

    def test_rare_extension_needs_two_independent_episodes_in_same_app(self):
        counts = Counter({("app", ("click",)): 1, ("other", ("click",)): 5,
                          ("app", ("click", "navigation")): 1})
        self.assertIsNone(probe.prefix_order(self.candidates, "app", "click", counts))
        counts["app", ("click",)] += 1
        self.assertTrue(probe.prefix_order(self.candidates, "app", "click", counts))
        counts["app", ("click", "transition")] += 1
        self.assertFalse(probe.prefix_order(self.candidates, "app", "click", counts))

    def test_replay_stops_at_frozen_cutoff_and_refuses_incomplete_records(self):
        with patch.object(probe, "read", return_value={"status": "collector_returned", "teardown": "completed"}) as read:
            self.assertEqual(len(list(probe.finished(Path("batch"), 2))), 2)
            self.assertEqual(read.call_count, 2)
            read.return_value = {"status": "collecting"}
            with self.assertRaises(ValueError):
                list(probe.finished(Path("batch"), 1))

    def test_future_proposals_cannot_resolve_missing_history(self):
        batch = Path("batch")
        record = {"app": "app"}
        history = '1. task=Tap "First" | action=click'
        with patch.object(probe, "finished", return_value=[(batch, record)]), \
                patch.object(Path, "glob", return_value=[Path("call2"), Path("call3")]), \
                patch.object(probe, "read", return_value={"role": "explorer", "status": "completed", "call_index": 2}), \
                patch.object(probe, "proposal", side_effect=[(history, "", self.candidates), ("", "", self.candidates)]):
            report = probe.replay(batch, Path("teacher"), 1, {}, Counter({("app", ("navigation",)): 5}))
        self.assertEqual(report["unbound_prefix"], 1)
        self.assertEqual(report["prefix_comparable"], 0)
