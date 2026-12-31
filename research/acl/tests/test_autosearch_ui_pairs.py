import tempfile
from pathlib import Path
import unittest

from collect.autosearch_ui_pairs import prepare_pairs, select_pairs, verify_pairs


def row(index, session="S01", rgb=None):
    return dict(id=str(index), image_sha256=rgb or str(index), session=session,
                instruction="placeholder", point_pixels=[1, 2], evidence=set(), sessions={session})


class UiPairsTests(unittest.TestCase):
    def test_source_order_is_matched_and_shared_examples_are_not_forced_out(self):
        rows = [row(i) for i in range(5)] + [row(5, "S02"), row(6, "S03")]
        kept = rows[:4] + [rows[5]]
        result = select_pairs(rows, kept, 4)
        self.assertEqual(result, select_pairs(rows[::-1], kept[::-1], 4))
        for values in result.values():
            self.assertEqual([item["session"] for item in values], ["S01", "S02", "S01", "S01"])
            self.assertEqual(values[1]["id"], "5")
        self.assertTrue({r["id"] for r in result["filtered"]} <= {r["id"] for r in kept})

    def test_duplicate_pixels_and_insufficient_coverage_do_not_fill_the_budget(self):
        rows = [row(1), row(2, rgb="1"), row(3)]
        arms = select_pairs(rows, rows[:2], 3)
        self.assertEqual([len(v) for v in arms.values()], [1, 1])
        with tempfile.TemporaryDirectory() as temp:
            report = prepare_pairs(rows, rows[:2], Path(temp), 3)
            self.assertEqual(report["status"], "insufficient")
            self.assertFalse((Path(temp) / "filtered.json").exists())

    def test_changed_labels_or_test_pixels_cannot_be_passed_as_a_frozen_split(self):
        rows = [row(i) for i in range(5)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = prepare_pairs(rows, rows[1:], root, 4)
            self.assertEqual(report["status"], "prepared")
            verify_pairs(root, [row(90)], size=4)
            with self.assertRaisesRegex(ValueError, "overlap"):
                verify_pairs(root, [row(2)], size=4)
            path = root / "filtered.json"
            path.write_text(path.read_text().replace("placeholder", "changed"))
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_pairs(root, [row(90)], size=4)
