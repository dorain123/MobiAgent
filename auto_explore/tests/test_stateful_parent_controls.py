import json
from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core import fingerprints


class StatefulParentControlTests(TestCase):
    def verify(self, before, after):
        with mock.patch.object(fingerprints, "compute_fingerprints", return_value=("", "same", "0" * 16)):
            return fingerprints._relaxed_verify(before, "same", "0" * 16, after, "unused.png")

    def screen(self, node):
        return ('<hierarchy><node text="Home" selected="true" resource-id="app:id/tab_home"/>'
                + node + '</hierarchy>')

    def test_checkbox_change_cannot_be_hidden_by_matching_tab_layout_and_pixels(self):
        control = '<node class="android.widget.CheckBox" text="Only unread" checkable="true" checked="{}"/>'
        self.assertFalse(self.verify(self.screen(control.format("false")), self.screen(control.format("true"))))

    def test_search_query_is_part_of_the_parent_interaction_context(self):
        control = '<node class="android.widget.EditText" text="{}"/>'
        self.assertFalse(self.verify(self.screen(control.format("coffee")), self.screen(control.format("tea"))))

    def test_unchanged_control_values_still_allow_the_observable_parent(self):
        screen = self.screen('<node class="android.widget.EditText" text="coffee"/>')
        self.assertTrue(self.verify(screen, screen))

    def test_harmony_nested_control_values_are_protected_too(self):
        home = {"attributes": {"selected": True, "id": "home", "text": "Home"}}
        before = {"children": [home, {"attributes": {"type": "TextInput", "text": "coffee"}}]}
        after = {"children": [home, {"attributes": {"type": "TextInput", "text": "tea"}}]}
        self.assertFalse(self.verify(json.dumps(before), json.dumps(after)))

    def test_local_acceptance_rate_is_not_an_independent_state_success_measure(self):
        from auto_explore.core.runtime import MetricsCollector

        metrics = MetricsCollector()
        metrics.record_backtrack(verified_without_recovery=True, recovery_attempts=0,
                                 recovery_succeeded=False, duration_sec=0.01)
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["final_backtrack_success_rate"], 1.0)
        self.assertFalse(snapshot["independent_parent_state_evaluated"])
        self.assertIn("Observable", snapshot["backtrack_measurement_scope"])
