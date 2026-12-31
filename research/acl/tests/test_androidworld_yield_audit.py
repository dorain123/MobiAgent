"""Verify exposure accounting independently of semantic judgments."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.androidworld_yield_audit import curve, export_rows, references, sensitivity
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


def candidate(x=6, label="Contacts", app="contacts"):
    return dict(app=app, image_sha256="pixels", interior="center", bbox=[0, 0, 1, 1],
                point_pixels=[x, 10], instruction=label)


def event(episode, refs, batch="one", status="collector_returned"):
    return dict(episode=episode, batch=batch, app="contacts", status=status, refs=refs, counts={})


class YieldTests(unittest.TestCase):
    def test_late_occurrences_do_not_leak_into_prefix_or_count_as_new_candidates(self):
        early = event("episode_009", [("a", "paths"), ("a", "steps")])
        late = event("episode_001", [("a", "partial_paths"), ("b", "steps")], batch="two")
        result = curve([early, event("episode_010", [], status="missing"), late],
                       {"b": candidate(7), "a": candidate()}, [1, 2])
        first, missing, final = result["points"]
        self.assertEqual(first["sources"], {"paths": 1, "steps": 1})
        self.assertEqual((missing["planned"], missing["recorded"]), (2, 1))
        self.assertEqual((final["unique"], final["references"], final["repeated_refs"], final["added"]),
                         (2, 4, 2, 1))
        self.assertEqual(result["first"]["a"]["batch"], "one")
        self.assertEqual(result["first"]["b"]["slot"], 3)
        self.assertEqual(final["candidate_apps"], {"contacts": 2})

    def test_four_pixel_anchors_are_not_transitive_or_shared_across_apps(self):
        rows = [candidate(1), candidate(5, " CONTACTS "), candidate(9), candidate(1, app="clock")]
        counts = sensitivity(rows)
        self.assertEqual(counts["labels"], 1)
        self.assertEqual(counts["interior_label_point_exact"], 4)
        self.assertEqual(counts["interior_label_point_4px"], 3)
        self.assertEqual(counts["navigation"], 4)

    def test_crop_changes_diagnostic_grouping_without_changing_png_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index in (1, 2):
                image = Image.new("RGB", (12, 24))
                image.putpixel((0, 0), (index, 0, 0))
                path = root / f"{index}.png"
                image.save(path)
                row = candidate()
                row.update(image=str(path), image_sha256=screenshot_hash(image), image_size=[12, 24], id=str(index))
                rows.append(row)
            source = root / "grounding_candidates.json"
            write_json(source, rows)
            write_json(root / "quality_report.json", dict(grounding_candidates_sha256=file_hash(source),
                                                         unique_grounding_candidates=2))
            counts = sensitivity(export_rows(root)[1])
            self.assertEqual((counts["screen_boxes"], counts["interior_boxes"]), (2, 1))
            Image.new("RGB", (12, 24)).save(path)
            with self.assertRaisesRegex(ValueError, "PNG"):
                export_rows(root)

    def test_empty_trace_is_recorded_without_inventing_a_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "steps/step_0001").mkdir(parents=True)
            counts = Counter()
            self.assertEqual(list(references(root, "episode_001", counts)), [])
            self.assertEqual(counts, {"missing_trace_json": 1, "empty_trace_folders": 1})


if __name__ == "__main__":
    unittest.main()
