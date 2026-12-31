"""Review allocation must preserve the same click pool and budget."""

import unittest

from collect.androidworld_review_sampling import click_target, metrics, ordering, post_state


class ReviewSamplingTests(unittest.TestCase):
    def test_rounds_exhaust_distinct_transitions_before_repeats(self):
        pool = [{"transition": key} for key in "aaaabbc"]
        for seed in range(5):
            order = ordering(pool, "transition", seed)
            self.assertEqual(len({row["transition"] for row in order[:3]}), 3)
            self.assertCountEqual(map(id, order), map(id, pool))

    def test_rare_control_first_without_using_outcome_or_target_labels(self):
        pool = [{"control": key} for key in "aaaabbc"]
        order = ordering(pool, "control", 10)
        self.assertEqual([row["control"] for row in order[:3]], list("cba"))
        self.assertCountEqual(map(id, order), map(id, pool))

    def test_no_invented_target_from_ambiguous_or_missing_boxes(self):
        node = {"is_clickable": True, "resource_id": "app:id/save", "class_name": "Button",
                "bbox_pixels": {"x_min": 1, "x_max": 6, "y_min": 1, "y_max": 5}}
        self.assertIsNone(click_target([node, dict(node)], 3, 2)[0])
        self.assertIsNone(click_target([node], 6, 2)[0])
        self.assertIsNone(click_target([dict(node, is_enabled=False)], 3, 2)[0])
        self.assertEqual(click_target([node, {"is_clickable": False}], 3, 2)[0], "app:id/save")

    def test_state_tracks_selection_without_using_dynamic_text(self):
        node = {"resource_id": "app:id/nav", "text": "1", "is_selected": False}
        self.assertEqual(post_state([node]), post_state([dict(node, text="2")]))
        self.assertNotEqual(post_state([node]), post_state([dict(node, is_selected=True)]))

    def test_unresolved_click_costs_a_slot_without_increasing_coverage(self):
        rows = [{"target": key, "state": state, "unchanged": False} for key, state in
                [(None, None), ("same", "page"), ("same", "page")]]
        self.assertEqual(metrics(rows), {"targets": 1, "states": 1, "unresolved": 1, "unchanged": 0})
