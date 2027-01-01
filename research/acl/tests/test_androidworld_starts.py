import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from research.acl.scripts.audit_androidworld_starts import audit, starts


class StartTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def batch(self, name, color="red", label="a", seed=1, selected=False, empty=False):
        path = self.root / name
        folder = path / "episode_001"
        initial = folder / "initial"
        initial.mkdir(parents=True)
        image = Image.new("RGB", (10, 10), color)
        image.save(initial / "initial.png")
        items = [] if empty else [dict(text=label, is_clickable=True, is_selected=selected,
                                       bbox_pixels=dict(x_min=0, y_min=0, x_max=5, y_max=8))]
        data = json.dumps(items).encode()
        (initial / "initial_elements.json").write_bytes(data)
        obs = dict(pixel_sha256=hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
                   elements_sha256=hashlib.sha256(data).hexdigest(), image_size=list(image.size),
                   element_count=len(items))
        record = dict(episode_id="episode_001", app="contacts", task="demo", seed=seed, parameters={},
                      hidden_task_goal="private", initial_observation=obs)
        (folder / "episode.json").write_text(json.dumps(record))
        (path / "progress.json").write_text(json.dumps(dict(planned=1, attempted=1, records=[record])))
        (path / "completed.json").write_text(json.dumps(dict(status="all_planned_attempts_terminal", attempts=1)))
        return path

    def test_dynamic_text_and_pixels_do_not_inflate_layout_count_or_leak_into_report(self):
        pilot = self.batch("pilot", seed=90)
        pair = [self.batch("c0", "yellow", "private"), self.batch("c3", "blue", "different")]
        report = audit(pilot, [pair])
        self.assertNotIn("private", json.dumps(report))
        app = report["contacts"]
        self.assertEqual(app["paired_equal"], {"rgb": 0, "layout": 1})
        self.assertEqual(app["C0"]["layout_in_pilot"], 1)
        self.assertEqual(app["C3"]["rgb_in_pilot"], 0)

    def test_empty_tree_is_unavailable_and_selection_changes_structure(self):
        pilot = self.batch("pilot")
        pairs = [[self.batch("a"), self.batch("b", selected=True)],
                 [self.batch("c", seed=2, empty=True), self.batch("d", seed=2, empty=True)]]
        app = audit(pilot, pairs)["contacts"]
        self.assertEqual(app["C0"]["distinct_rgb"], 1)
        self.assertEqual(app["C0"]["missing_layout"], 1)
        self.assertEqual(app["C3"]["layout_in_pilot"], 0)
        self.assertEqual(app["paired_equal"], {"rgb": 2, "layout": 0})

    def test_mismatched_parameters_duplicate_batch_and_tampered_observations_abort(self):
        pilot, first, second = self.batch("pilot"), self.batch("a"), self.batch("b", seed=3)
        with self.assertRaises(ValueError):
            audit(pilot, [[first, second]])
        with self.assertRaises(ValueError):
            audit(pilot, [[first, first]])
        (first / "episode_001/initial/initial_elements.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            starts(first)
