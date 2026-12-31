"""A named transition is a local UI claim, irrespective of a DFS path or goal."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from auto_explore.adapters.androidworld import AndroidWorldDevice
from collect.androidworld_contracts import classify, label_at, resolve_label, target_for_intent


def element(resource, label="", *, selected=False, clickable=False, editor=False,
            package="net.gsantner.markor", x=10):
    return {"resource_id": package + ":id/" + resource, "content_description": label,
            "package_name": package, "is_enabled": True, "is_visible": True, "is_clickable": clickable,
            "is_selected": selected, "class_name": "android.widget.EditText" if editor else "android.view.View",
            "bbox_pixels": {"x_min": x, "x_max": x + 20, "y_min": 30, "y_max": 60}}


class LocalContractTests(unittest.TestCase):
    def setUp(self):
        self.before = [element("nav_quicknote", "QuickNote", clickable=True)]
        self.after = [element("nav_quicknote", "QuickNote", selected=True),
                      element("document__fragment__edit__highlighting_editor", editor=True),
                      element("action_save")]

    def test_navigation_needs_selection_and_page_evidence(self):
        check = lambda before, after: classify("markor", "QuickNote", before, after)
        self.assertEqual(check(self.before, self.after), "observed")
        self.assertEqual(check(self.before, self.after[:1]), "unconfirmed")
        self.assertEqual(check(self.before, self.after[1:]), "unconfirmed")
        self.assertEqual(check(self.after, self.after), "already_present")
        self.assertEqual(check(self.before, self.before), "unconfirmed")
        self.assertEqual(check(self.before, []), "unknown")
        self.assertEqual(check(self.before, [dict(e, package_name="foreign") for e in self.after]), "unknown")
        self.assertEqual(classify("markor", "To-Do", self.before, self.after), "unconfirmed")

    def test_dialog_is_local_and_requires_a_visible_editable_field(self):
        label = "Create a new file or folder"
        before = [element("fab_add_new_item", label, clickable=True)]
        dialog = [element("new_file_dialog__root"), element("new_file_dialog__name", editor=True)]
        self.assertEqual(classify("markor", label, before, dialog), "observed")
        dialog[-1]["is_visible"] = False
        self.assertEqual(classify("markor", label, before, dialog), "unconfirmed")
        self.assertEqual(classify("markor", "Save the file", before, dialog), "unsupported")

    def test_action_selection_does_not_use_destination_ids_or_discovery_coordinates(self):
        self.assertEqual(resolve_label("markor", "QuickNote", self.before), (20, 45))
        self.before[0]["resource_id"] = "changed"
        self.assertEqual(label_at("markor", self.before, 10, 30), "QuickNote")
        self.assertIsNone(label_at("markor", self.before, 30, 30))
        self.before.append(element("overlay", clickable=True, package="foreign"))
        self.assertIsNone(label_at("markor", self.before, 19, 31))
        with self.assertRaises(ValueError):
            resolve_label("markor", "QuickNote", self.before)
        with self.assertRaises(ValueError):
            resolve_label("markor", "QuickNote", self.before[:1] * 2)

    def test_never_reduce_input_or_creation_intents_to_navigation_success(self):
        self.assertEqual(target_for_intent("markor", "点击底部导航栏的‘QuickNote’标签进入笔记页面"), "QuickNote")
        for task in ["Click 'QuickNote' and write a note", "点击'QuickNote'输入咖啡", "Open 'QuickNote' or 'Files'",
                     "Create a contact", "Click 'Save'"]:
            self.assertIsNone(target_for_intent("markor", task))

    def test_a_decision_is_durable_before_execution_and_not_inherited_by_recovery(self):
        device = object.__new__(AndroidWorldDevice)
        device.budget = None
        device.action_count = 0
        device.app_name = "markor"
        device._observe = mock.Mock(return_value={})
        with tempfile.TemporaryDirectory() as tmp:
            device.output = Path(tmp)
            def execute(_):
                row = json.loads((device.output / f"action_{device.action_count:04d}/action.json").read_bytes())
                if device.action_count < 3:
                    self.assertEqual(row["decision"]["id"], 1)
                    self.assertTrue((device.output / "decisions/decision_0001.json").exists())
                else:
                    self.assertNotIn("decision", row)
            device.env = mock.Mock()
            device.env.execute_action.side_effect = execute
            with mock.patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "break"):
                with device.decision("Open 'QuickNote'", history=[], checker="unit"):
                    device._execute({"action_type": "click", "x": 10, "y": 40})
                    device.input("scratch")
                    raise RuntimeError("break")
            with mock.patch("time.sleep"):
                device.keyevent("back")
            data = json.loads((device.output / "decisions/decision_0001.json").read_bytes())
            self.assertEqual(data["intent"], "Open 'QuickNote'")
            self.assertEqual(data["checker"], "unit")
            self.assertEqual(device.action_count, 3)


if __name__ == "__main__":
    unittest.main()
