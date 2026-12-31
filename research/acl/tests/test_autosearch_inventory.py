"""Inventory invariants for archived paths with repeated supervision."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.audit_autosearch_inventory import inspect_trace, inventory, trace_role
from collect.grounding_dataset import file_hash, trace_samples


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "single/test/paths"

    def make_trace(self, folder, clicks=1):
        folder.mkdir(parents=True)
        actions = [dict(type="click", bounds=[0, 0, 8, 10], position_x=2, position_y=3)] * clicks
        actions.append(dict(type="done", status="success"))
        reacts = [dict(function=dict(name="click", parameters=dict(target_element=" PRIVATE "))) for _ in range(clicks)]
        reacts.append(dict(function=dict(name="done")))
        (folder / "actions.json").write_text(json.dumps(dict(actions=actions)), encoding="utf-8")
        (folder / "react.json").write_text(json.dumps(reacts), encoding="utf-8")
        for step in range(1, clicks + 1):
            Image.new("RGB", (12, 20), "red").save(folder / f"{step}.jpg")
        return folder

    def test_matches_original_pixel_ids_including_unstripped_text_and_fallback(self):
        trace = self.make_trace(self.folder / "path_01", 3)
        path = trace / "react.json"
        reacts = json.loads(path.read_bytes())
        reacts[1]["function"]["parameters"] = dict(box=dict(content_desc="fallback"))
        path.write_text(json.dumps(reacts))
        (trace / "3.jpg").unlink()
        counts = Counter()
        original = trace_samples(trace, "session", counts)
        cache = {}
        record = inspect_trace(trace, cache)
        self.assertEqual(len(cache), 1)
        self.assertEqual([item["id"] for item in record["clicks"]], [item["id"] for item in original])
        self.assertEqual([item["rgb"] for item in record["clicks"]], [item["image_sha256"] for item in original])
        self.assertEqual(record["clicks"][0]["file"], file_hash(trace / "1.jpg"))
        self.assertEqual(counts["missing_click_evidence"], record["counts"]["missing_click_evidence"])

    def test_source_globs_and_shared_prefixes_do_not_imply_independent_success(self):
        self.make_trace(self.folder / "path_01")
        self.make_trace(self.folder / "path_02", 2)
        self.make_trace(self.root / "ablation/test/E0_full/run_1/data/paths/path_03")
        self.make_trace(self.root / "ablation/test/E1/run_1/data/paths/path_04")
        self.make_trace(self.root / "single/test/partial_paths/path_05")
        (self.root / "single/empty/paths").mkdir(parents=True)
        output = self.root / "out"
        result = inventory(self.root, output)
        self.assertEqual(len(result["sessions"]), 3)
        total = result["groups"]["all"]
        self.assertEqual(total["counts"]["paths"], 3)
        self.assertEqual(total["counts"]["role_unknown"], 3)
        self.assertEqual(total["counts"]["strict_prefix_in_session"], 1)
        self.assertEqual(total["counts"]["click_refs"], 4)
        self.assertEqual(total["unique"]["id"], 1)
        self.assertEqual(total["unique"]["file_pairs"], 2)
        for name in ("single", "ablation"):
            self.assertEqual(result["groups"][name]["unique"]["rgb"], 1)
        self.assertNotIn("PRIVATE", (output / "private_hashes.jsonl").read_text())
        with self.assertRaises(FileExistsError):
            inventory(self.root, output)

    def test_explicit_metadata_takes_precedence_over_paths_directory(self):
        self.assertEqual(trace_role({"derived_from": "parent"}, {"status": "depth_complete"}), "derived")
        self.assertEqual(trace_role({}, {"status": "partial"}), "partial")
        self.assertEqual(trace_role({}, {"status": "depth_complete"}), "depth_complete")
        self.assertEqual(trace_role({}, {}), "unknown")

    def test_damaged_or_misaligned_trace_is_visible_and_cannot_supply_clicks(self):
        trace = self.make_trace(self.folder / "path_01")
        (trace / "react.json").write_text("[]")
        self.assertEqual(inspect_trace(trace, {})["counts"]["unaligned_traces"], 1)
        (trace / "react.json").write_text("{")
        bad = inspect_trace(trace, {})
        self.assertEqual(bad["counts"]["trace_error_JSONDecodeError"], 1)
        self.assertFalse(bad["clicks"])
