from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

from collect import androidworld_alignment_probe as probe


class AlignmentTests(unittest.TestCase):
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
