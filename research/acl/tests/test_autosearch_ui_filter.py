import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.audit_autosearch_inventory import inventory
from collect.audit_autosearch_ui import assess, filter_inputs, inspect_inventory, summarize


def node(text, bounds="[0,0][20,20]", click="true", children="", package="demo"):
    return (f'<node visible-to-user="true" text="{text}" enabled="true" clickable="{click}" '
            f'package="{package}" bounds="{bounds}">{children}</node>')


def check(content, point=(4, 5)):
    return assess(f"<hierarchy>{content}</hierarchy>".encode(), "Start", point, (0, 0, 20, 20), (40, 30))


class UiFilterTests(unittest.TestCase):
    def test_child_label_requires_one_click_owner_and_matching_box(self):
        text = node(" START ", "[2,3][17,19]", click="false")
        match = check(node("", children=text))
        self.assertEqual(match.label, (2, 3, 17, 19))
        self.assertEqual(match.owner, (0, 0, 20, 20))
        self.assertIsNone(check(node("", children=text, package="overlay")).owner)
        self.assertIsNone(check(node("", children=node("Start"))).owner)
        self.assertIsNone(check(node("", "[1,0][20,20]", children=text)).owner)

    def test_duplicate_labels_and_right_border_do_not_pass(self):
        self.assertIsNone(check(node("Start") + node("Start", "[21,0][39,20]")).label)
        self.assertIsNone(check(node("Start"), (20, 5)).owner)
        self.assertIsNone(check(node("Start").replace('text=', 'password="true" text=')).label)
        self.assertIsNone(check(node("Start").replace('text=', 'selected="true" text=')).owner)
        self.assertIsNone(check(node("Restart")).label)

    def test_swaps_use_the_full_denominator_and_missing_evidence_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "single/test/paths"
            for i, (text, x) in enumerate([("Start", 4), ("Finish", 27), ("Start", 4), ("Absent", 8)]):
                trace = folder / f"path_{i}"
                trace.mkdir(parents=True)
                bounds = [0, 0, 20, 20] if x < 20 else [21, 0, 40, 20]
                action = dict(type="click", bounds=bounds, position_x=x, position_y=5)
                react = dict(function=dict(name="click", parameters=dict(target_element=text)))
                (trace / "actions.json").write_text(json.dumps(dict(actions=[action])))
                (trace / "react.json").write_text(json.dumps([react]))
                Image.new("RGB", (40, 30), "white").save(trace / "1.jpg")
                if i != 2:
                    xml = node("Start") + node("Finish", "[21,0][40,20]")
                    (trace / "1.xml").write_text("<hierarchy>" + xml + "</hierarchy>")
            inventory(root, root / "counts")
            records, info = inspect_inventory(root, root / "counts")
            self.assertEqual(info["references"], 4)
            self.assertEqual(info["missing_xml"], 1)
            report = summarize(records)
            self.assertEqual(report["candidates"], 3)
            self.assertEqual(report["swap"]["pairs"], 6)
            self.assertEqual(report["swap"]["own"], 2)
            self.assertEqual(report["swap"]["other"], 0)
            selected = filter_inputs(records)
            self.assertEqual([row["instruction"] for row in selected], ["Finish"])
            self.assertEqual(selected[0]["ui_filter"]["clickable_box"], (21, 0, 40, 20))
            self.assertEqual(selected[0]["ui_filter"]["sessions"], ["S01"])
            self.assertNotIn("Finish", json.dumps(report))
            (trace / "1.xml").write_bytes(b'<?xml version="1.0" encoding="no-such-encoding"?><hierarchy/>')
            self.assertEqual(inspect_inventory(root, root / "counts")[1]["malformed_xml"], 1)
            (trace / "actions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                inspect_inventory(root, root / "counts")

    def test_same_input_requires_consistent_control_across_distinct_points(self):
        record = dict(id="a", image_sha256="img", instruction="Start", point_pixels=[4, 5], sessions={"S01"},
                      evidence={check(node("Start"))})
        other = dict(record, id="b", point_pixels=[7, 6])
        self.assertEqual(len(filter_inputs([record, other])), 1)
        other["evidence"] = {assess(("<hierarchy>" + node("Start", "[1,0][20,20]") +
                                    "</hierarchy>").encode(), "Start", (7, 6), (1, 0, 20, 20), (40, 30))}
        self.assertEqual(filter_inputs([record, other]), [])

    def test_dense_screens_do_not_dominate_the_image_weighted_estimate(self):
        rows = []
        for image, count in (("dense", 3), ("sparse", 2)):
            for i in range(count):
                rows.append(dict(id=image + str(i), image_sha256=image, instruction=str(i),
                                 sessions={"S01"}, point_pixels=[i + 1, 5],
                                 evidence={check(node("Start" if count == 3 else "Other"))}))
        swap = summarize(rows)["swap"]
        self.assertEqual((swap["pairs"], swap["own"], swap["other"]), (8, 6, 6))
        self.assertEqual(swap["image_mean_own"], 0.5)
        self.assertEqual(swap["image_mean_other"], 0.5)
