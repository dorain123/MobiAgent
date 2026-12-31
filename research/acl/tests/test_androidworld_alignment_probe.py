from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

from collect import androidworld_alignment_probe as probe


class AlignmentTests(unittest.TestCase):
    def test_shared_examples_are_counted_per_batch_and_once_in_the_review(self):
        cases = {"one": dict(image_sha256="rgb", point_pixels=[1, 2], instruction="local", image_size=[5, 5])}
        batches = [(name, Path(name, "episodes"), Path(name, "quality")) for name in ("A", "B")]
        bindings = [dict(input=name, candidates="same", episodes=["e"]) for name in ("A", "B")]
        key = dict(cases=cases, batches=bindings)
        def collect(groups):
            return cases, [bindings[int(groups[0][0] == "B")]]
        with patch.object(probe, "score", return_value={"details": {"one": {}}}), \
                patch.object(probe, "read", return_value=key), \
                patch.object(probe, "collect_cases", side_effect=collect), \
                patch.object(probe, "file_hash", side_effect=lambda p: p.parents[1].name), \
                patch.object(probe, "audit_batch", return_value={"unique_ids": {"total": 1}}):
            summary = probe.probe_batches(batches, Path("review"))
            self.assertEqual(summary["totals"]["unique_ids"]["total"], 2)
            self.assertEqual(summary["reviewed_ids"], 1)
            with self.assertRaises(ValueError):
                probe.probe_batches(batches[:1], Path("review"))

    def test_hidden_disabled_and_boundary_nodes_cannot_prove_clickability(self):
        item = dict(is_clickable=True, is_visible=True, is_enabled=True,
                    bbox_pixels=dict(x_min=0, x_max=5, y_min=0, y_max=6))
        nodes = [dict(item, is_visible=False), dict(item, is_enabled=False), item]
        self.assertEqual(probe.geometry(nodes, (5, 4), (8, 8)), (0, 0, 0))
        self.assertEqual(probe.geometry(nodes, (4, 4), (8, 8)), (1, 1, 0))
        nodes.append(dict(item, is_clickable=False, is_editable=True, is_selected=True))
        self.assertEqual(probe.geometry(nodes, (4, 4), (8, 8)), (1, 2, 1))

    def test_selected_navigation_need_not_be_interactive(self):
        counts = Counter()
        self.assertFalse(probe.classify({("e", 1): (0, 0, 1)}, True, counts))
        self.assertEqual(counts["selected_navigation"], 1)
        self.assertEqual(counts["selected_navigation_interactive"], 0)

    def test_physical_click_multiplicity_survives_candidate_deduplication(self):
        evidence = dict(image_sha256="fixture", point_pixels=[2, 3], instruction="fixture", image_size=[8, 8])
        cases = {"id": dict(evidence, origins=[dict(episodes=["a", "b"])])}
        details = {"id": dict(navigation=False, result="pass")}
        def index(episode, counts):
            return {((2, 3), b"jpeg"): {(episode.name, 1): (1, 1, 0)}}
        with patch.object(probe, "physical_index", side_effect=index), \
                patch.object(Path, "glob", return_value=[Path("step_1")]), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(probe, "single_step_samples", return_value=[dict(evidence, id="id", image="fake")]), \
                patch.object(Path, "read_bytes", return_value=b"jpeg") as image:
            report = probe.audit_batch(Path("batch"), ["a", "b"], cases, details)
            self.assertEqual(report["steps"]["interactive"], 2)
            self.assertEqual(report["unique_ids"]["multiple_actions"], 1)
            self.assertEqual(report["cross"]["device_0_model_1"], 1)
            image.return_value = b"different"
            report = probe.audit_batch(Path("batch"), ["a", "b"], cases, details)
            self.assertEqual(report["steps"]["point_only"], 2)
            self.assertEqual(report["unique_ids"]["no_action"], 1)
