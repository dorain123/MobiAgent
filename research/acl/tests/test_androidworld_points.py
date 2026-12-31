"""Point compatibility must use observed bounds and reject missing evidence."""

from copy import deepcopy
import unittest

from collect.androidworld_point_adapter import canonicalize_point_action
from auto_explore.core.decider import sanitize_decider_response


def hierarchy(*nodes):
    return "<hierarchy>" + "".join(nodes) + "</hierarchy>"


BUTTON = '<node text="Add" resource-id="app:id/add" class="android.widget.Button" clickable="true" enabled="true" bounds="[100,700][500,900]"/>'


class AndroidWorldPointTests(unittest.TestCase):
    def action(self, key="point", value=None):
        return {"reasoning": "Select the visible control.", "action": "click", "parameters": {"target_element": "Add", key: [300, 400] if value is None else value}}

    def test_point_becomes_exact_observed_component_bounds_without_mutating_raw_action(self):
        action = self.action()
        original = deepcopy(action)
        parent = '<node clickable="true" enabled="true" bounds="[0,0][1000,2000]"/>'
        result, evidence = canonicalize_point_action(action, hierarchy(parent, BUTTON), (1000, 2000))
        self.assertEqual(action, original)
        self.assertEqual(result["parameters"]["bbox"], [100, 350, 500, 450])
        self.assertEqual(evidence["observed_bounds_pixels"], [100, 700, 500, 900])
        self.assertEqual(evidence["model_point"], [300, 400])

    def test_aliases_only_gain_point_semantics_in_the_explicit_new_interface(self):
        for key in ["point", "coordinate", "bbox_2d", "bbox"]:
            with self.subTest(key=key):
                result, evidence = canonicalize_point_action(self.action(key), hierarchy(BUTTON), (1000, 2000))
                self.assertEqual(result["parameters"]["bbox"], [100, 350, 500, 450])
                self.assertEqual(evidence["coordinate_key"], key)
        with self.assertRaises(ValueError):
            sanitize_decider_response(self.action("bbox"))

    def test_point_without_an_observed_control_cannot_be_padded_into_a_box(self):
        with self.assertRaises(ValueError):
            canonicalize_point_action(self.action(), hierarchy(), (1000, 2000))

    def test_disabled_and_selected_noninteractive_controls_are_not_valid_grounding_boxes(self):
        for attributes in ['clickable="true" enabled="false"', 'clickable="false" enabled="true" selected="true"']:
            with self.subTest(attributes=attributes):
                with self.assertRaises(ValueError):
                    canonicalize_point_action(self.action(), hierarchy(f'<node {attributes} bounds="[100,700][500,900]"/>'), (1000, 2000))

    def test_overlapping_non_nested_controls_are_ambiguous(self):
        other = '<node clickable="true" enabled="true" bounds="[200,750][600,950]"/>'
        with self.assertRaises(ValueError):
            canonicalize_point_action(self.action(), hierarchy(BUTTON, other), (1000, 2000))

    def test_conflicting_coordinate_representations_are_rejected(self):
        action = self.action()
        action["parameters"]["coordinate"] = [600, 400]
        with self.assertRaises(ValueError):
            canonicalize_point_action(action, hierarchy(BUTTON), (1000, 2000))

    def test_missing_or_invalid_points_remain_rejected(self):
        for value in [[True, 400], [-1, 400], [1000, 400], [300.5, 400], [[100, 700], [500, 900]]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonicalize_point_action(self.action(value=value), hierarchy(BUTTON), (1000, 2000))
        with self.assertRaises(ValueError):
            canonicalize_point_action({"action": "click_input", "parameters": {"text": "fixture"}}, hierarchy(BUTTON), (1000, 2000))

    def test_input_needs_no_invented_click_coordinate(self):
        action = {"action": "input", "parameters": {"text": "fixture"}}
        result, evidence = canonicalize_point_action(action, "", (1000, 2000))
        self.assertEqual(result, action)
        self.assertEqual(evidence["resolution_kind"], "no_click_point_required")

    def test_existing_four_corner_boxes_remain_explicit_model_boxes(self):
        action = self.action("bbox", [100, 350, 500, 450])
        result, evidence = canonicalize_point_action(action, "", (1000, 2000))
        self.assertEqual(result, action)
        self.assertEqual(evidence["resolution_kind"], "explicit_model_bbox4")


if __name__ == "__main__":
    unittest.main()
