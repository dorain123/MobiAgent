from pathlib import Path
import tempfile
import unittest

from collect.grounding_dataset import file_hash
from research.acl.scripts.audit_androidworld_calls import rejected_click_shape
from research.acl.scripts.audit_androidworld_guidance import check_click, check_prompt


class GuidanceAuditTests(unittest.TestCase):
    def test_legacy_box_failures_are_diagnosed_without_reinterpreting_coordinates(self):
        body = dict(action="click", parameters=dict(bbox=[12, 42], target_element="private label"))
        self.assertEqual(rejected_click_shape(body), "two_item_bbox")
        self.assertEqual(body["parameters"]["bbox"], [12, 42])
        self.assertEqual(rejected_click_shape(dict(action="click", parameters={})), "missing_bbox")
        self.assertEqual(rejected_click_shape(None), "other")
        self.assertEqual(rejected_click_shape(dict(body, action="swipe")), "other")

    def test_static_blocks_and_example_suffix_must_reach_the_teacher(self):
        template = '{profile_text}\nDo this {depth} times. Return {{"value":1}}.\n{history_text}'
        prompt = 'Do this 2 times. Return {"value":1}.\nnew'
        check_prompt(template, prompt, False)
        with self.assertRaises(ValueError):
            check_prompt(template, prompt.replace("value", "other"), False)
        with self.assertRaises(ValueError):
            check_prompt(template, prompt + "\nManually authored development examples, not observed outcomes:\nDemo", False)
        with self.assertRaises(ValueError):
            check_prompt(template + "\nExamples", prompt, True)

    def test_rejected_click_must_be_reproducible_from_the_archived_hierarchy(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            xml = folder / "ui_rule.xml"
            xml.write_text('<hierarchy><node selected="true" clickable="false" enabled="true" '
                           'bounds="[0,0][20,20]"><node resource-id="app:id/navigation_bar_item_icon_container"/>'
                           '</node></hierarchy>')
            record = dict(action=dict(action_type="click", x=5, y=8), status="rejected_by_ui_rule",
                          ui_rule=dict(allowed=False, reason="already_selected_navigation", hierarchy_file=xml.name,
                                       hierarchy_sha256=file_hash(xml)))
            self.assertEqual(check_click(folder, record, True), "already_selected_navigation")
            with self.assertRaises(ValueError):
                check_click(folder, record, False)
            with self.assertRaises(ValueError):
                check_click(folder, dict(record, status="executed"), True)
            xml.write_text("<hierarchy/>")
            with self.assertRaises(ValueError):
                check_click(folder, record, True)
