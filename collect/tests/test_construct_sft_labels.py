import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image

from collect import construct_sft


class LegacySFTLabelTests(unittest.TestCase):
    def export(self, *, explicit_done=False, task_type="auto_search"):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace = root / "raw" / "trace"
            trace.mkdir(parents=True)
            reacts = [
                {"reasoning": "Select search", "function": {
                    "name": "click", "parameters": {"target_element": "Search"}}},
                {"reasoning": "Enter query", "function": {
                    "name": "input", "parameters": {"text": "camera"}}},
            ]
            actions = [{"type": "click", "position_x": 25, "position_y": 30,
                        "bounds": [10, 20, 40, 50]}, {"type": "input", "text": "camera"}]
            if explicit_done:
                reacts.append({"reasoning": "Controller depth reached", "function": {
                    "name": "done", "parameters": {"status": "success"}}})
                actions.append({"type": "done", "status": "success"})
            for index in range(1, 4):
                Image.new("RGB", (100, 200)).save(trace / f"{index}.jpg")
            (trace / "react.json").write_text(json.dumps(reacts), encoding="utf-8")
            (trace / "actions.json").write_text(json.dumps({
                "task_type": task_type, "task_description": "Search for camera", "actions": actions,
            }), encoding="utf-8")
            with mock.patch.object(construct_sft, "load_augmentation_rules", return_value=[]):
                with contextlib.redirect_stdout(io.StringIO()):
                    construct_sft.construct_ds(str(root / "raw"), str(root / "ss"),
                                               str(root / "unexpected"), str(root / "out"),
                                               train_ratio=1.0, do_copy=False, num_workers=1)
            entries = json.loads((root / "out/mobimind_decider_train.json").read_text(encoding="utf-8"))
            return [json.loads(row["output"])["action"] for row in entries]

    def test_extra_terminal_image_does_not_invent_success_and_input_is_retained(self):
        actions = self.export()
        self.assertIn("input", actions)
        self.assertIn("click", actions)
        self.assertNotIn("done", actions)

    def test_autosearch_controller_done_is_not_a_success_training_label(self):
        actions = self.export(explicit_done=True)
        self.assertIn("input", actions)
        self.assertNotIn("done", actions)

    def test_explicit_manual_done_remains_available(self):
        actions = self.export(explicit_done=True, task_type="manual")
        self.assertIn("done", actions)


if __name__ == "__main__":
    unittest.main()
