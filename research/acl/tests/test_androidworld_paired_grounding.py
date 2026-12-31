from pathlib import Path
import tempfile
import unittest

from collect.androidworld_paired_grounding import check_separation, match_clicks, partition, timer_slots
from collect.grounding_dataset import file_hash, write_json
from research.acl.scripts.run_androidworld_small_transfer import inputs


class PairedGroundingTests(unittest.TestCase):
    def test_shared_training_data_does_not_get_counted_as_independent_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = dict(status="prepared", same_ordered_data=True)
            for name, n in (("model", 64), ("script", 64), ("dev", 18), ("public", 501)):
                path = root / (name + ".json")
                tag = "timer" if n == 64 else name
                write_json(path, [dict(id=i, image_sha256=tag + str(i)) for i in range(n)])
                report[name + "_sha256"] = file_hash(path)
            write_json(root / "report.json", report)
            self.assertEqual(inputs(root, path), ("model",))
            write_json(root / "model.json", [])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                inputs(root, path)

    def test_alternating_order_keeps_the_correct_policy_for_each_click(self):
        cases = [dict(app="clock", task="ClockTimerEntry", goal=str(i), params={"hours": i}, mode=m)
                 for i in range(20) for m in (("script", "model") if i % 2 == 0 else ("model", "script"))]
        origin = dict(source=0, case=3, step=2, mode="model", app="clock", task="ClockTimerEntry")
        design = {"version": 4, "transfer": cases}
        self.assertEqual(timer_slots(design, {"id": [origin]})[1, 2], {"model": "id"})
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            timer_slots(design, {"id": [dict(origin, mode="script")]})

    def test_a_repeated_screen_or_one_sided_failure_cannot_inflate_matched_budget(self):
        rows = {(0, 1): {"script": "a", "model": "b"},
                (0, 2): {"script": "a", "model": "c"},
                (1, 1): {"model": "d"},
                (2, 1): {"script": "e", "model": "e"}}
        selected = match_clicks(rows)
        self.assertEqual(len(selected), 2)
        self.assertIn((2, 1), selected)
        self.assertNotIn((1, 1), selected)
        self.assertEqual(match_clicks(dict(reversed(list(rows.items())))), selected)

    def test_sharing_a_frame_across_apps_is_detected_even_if_intents_differ(self):
        with self.assertRaisesRegex(ValueError, "pixels"):
            check_separation([dict(image_sha256="same", instruction="Open")],
                             [dict(image_sha256="same", instruction="Press")])

    def test_only_local_non_clock_goals_can_be_evaluated(self):
        origin = dict(app="contacts", task="LocalOpen", case=1, step=1, mode="fixed", source=0)
        rows = {"a": [origin], "b": [dict(origin, app="clock")],
                "c": [dict(origin, app="markor", mode="live")]}
        self.assertEqual(partition(rows), {"a": "contacts", "c": "markor"})
        with self.assertRaisesRegex(ValueError, "Mixed"):
            partition({"a": [origin, dict(origin, app="clock")]})
