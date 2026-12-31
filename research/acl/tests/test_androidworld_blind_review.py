"""Keep executed points private and require two independent, valid boxes."""

import csv
import tempfile
from pathlib import Path
import unittest

from PIL import Image, PngImagePlugin

from collect.androidworld_blind_review import FIELDS, prepare, read_json, score
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


class BlindReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "private_source.png"
        rgb = Image.new("RGB", (20, 40), "green")
        meta = PngImagePlugin.PngInfo()
        meta.add_text("source", "REDACT_ME")
        rgb.save(self.image, pnginfo=meta)
        self.row = dict(id="SECRET_ID", image=str(self.image), image_sha256=screenshot_hash(rgb),
                        instruction="Demo </script>", image_size=[20, 40], point_pixels=[6, 12],
                        app="REDACT_ME", description_source="semantic_target", source_episode_ids=["E1"],
                        source_evidence_kinds=["steps"], task_oracle_success=1)
        self.package = self.root / "prepared"
        self.groups = [("HIDDEN_A", self.export("run1")), ("HIDDEN_B", self.export("run2"))]

    def export(self, name):
        folder = self.root / name
        source = folder / "grounding_candidates.json"
        write_json(source, [self.row])
        write_json(folder / "quality_report.json", dict(episodes=[{"episode_id": "E1"}], planned_episodes=2,
                   recorded_episodes=1, input_binding_sha256=name, unique_grounding_candidates=1,
                   grounding_candidates_sha256=file_hash(source)))
        return folder

    def rate(self, label, *rows):
        key = read_json(self.package / "private/key.json")
        alias = next(iter(key["assignments"][label]))
        path = self.root / f"{label}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for row in rows:
                writer.writerow([alias, *row])
        return path

    def test_anonymous_packets_preserve_pixels_but_hide_source_and_answer(self):
        self.assertEqual(prepare(self.groups, self.package), 1)
        aliases = []
        for label in "AB":
            folder = self.package / label
            html = (folder / "index.html").read_text(encoding="utf-8")
            for forbidden in ("HIDDEN_", "REDACT_ME", "SECRET_ID", "point_pixels", "oracle", "Demo </script>"):
                self.assertNotIn(forbidden, html)
            png = next(folder.glob("*.png"))
            aliases.append(png.stem)
            with Image.open(png) as image:
                self.assertFalse(image.info)
                self.assertEqual(screenshot_hash(image), self.row["image_sha256"])
        self.assertNotEqual(*aliases)
        result = score(self.package, *(self.package / name / "blank.csv" for name in "AB"))
        self.assertIsNone(result["pooled"]["V"])
        self.assertIsNone(result["pooled"]["agreement"])
        self.assertEqual(result["pooled"]["missing"], 1)

    def test_shared_case_passes_once_per_group_and_uses_planned_denominator(self):
        prepare(self.groups + [("HIDDEN_A", self.export("run3"))], self.package)
        a = self.rate("A", ["yes", 6, 12, 7, 13])
        b = self.rate("B", ["yes", 5, 11, 20, 40])
        result = score(self.package, a, b)
        self.assertEqual(result["pooled"]["V"], 1)
        self.assertEqual(result["groups"]["HIDDEN_A"]["V_per_N"], 0.25)
        self.assertEqual(result["groups"]["HIDDEN_B"]["V_per_N"], 0.5)
        b = self.rate("B", ["yes", 1, 1, 6, 40])
        self.assertEqual(score(self.package, a, b)["pooled"]["V"], 0, "Right edge is excluded")
        b = self.rate("B", ["no", "", "", "", ""])
        self.assertEqual(score(self.package, a, b)["pooled"]["disagreements"], 1)

    def test_missing_and_uncertain_cannot_be_counted_as_failure_or_success(self):
        prepare(self.groups, self.package)
        a = self.rate("A", ["yes", 1, 2, 9, 15])
        for row in ([], [["uncertain", "", "", "", ""]]):
            result = score(self.package, a, self.rate("B", *row))["pooled"]
            self.assertIsNone(result["V"])
            self.assertEqual(result["unknown"], 1)
            self.assertEqual(result["confirmed_fail"], 0)

    def test_reject_wrong_assignment_duplicates_invalid_boxes_and_changed_materials(self):
        prepare(self.groups, self.package)
        yes = ["yes", 1, 2, 9, 15]
        a = self.rate("A", yes)
        b = self.rate("B", yes)
        for inputs in [(a, a), (b, a)]:
            with self.assertRaises(ValueError):
                score(self.package, *inputs)
        for rows in ([yes, yes], [["yes", 1, 1, 21, 40]], [["yes", 1, 1, 1, 2]],
                     [["yes", "", "", "", ""]], [["no", 1, 2, 3, 4]], [["maybe", "", "", "", ""]]):
            with self.assertRaises(ValueError):
                score(self.package, a, self.rate("B", *rows))
        (self.package / "A/index.html").write_text("altered")
        with self.assertRaisesRegex(ValueError, "Frozen"):
            score(self.package, a, self.rate("B", yes))

    def test_reject_changed_pixels_or_repeated_input_batch(self):
        with self.assertRaises(ValueError):
            prepare(self.groups * 2, self.package)
        Image.new("RGB", (20, 40), "red").save(self.image)
        with self.assertRaises(ValueError):
            prepare(self.groups, self.package)


if __name__ == "__main__":
    unittest.main()
