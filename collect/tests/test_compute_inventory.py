import json
from pathlib import Path
import tempfile
import unittest

from research.acl.scripts.inventory_recorded_compute import inventory


class ComputeInventoryTests(unittest.TestCase):
    def test_debug_runs_count_but_cpu_rescoring_does_not_add_gpu_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runs"
            for name, data in [
                ("debug/completed.json", {"model_id": "fixture", "status": "completed", "coordinate_space": "normalized", "elapsed_seconds": 12}),
                ("native/summary.json", {"model_id": "fixture", "coordinate_space": "pixels", "elapsed_seconds": 60}),
                ("rescored/summary.json", {"raw_predictions_sha256": "fixture"}),
            ]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            report = inventory([root])
        self.assertEqual(report["recorded_seconds"], {"training_loop": 12, "generation_loop": 60})
        self.assertEqual(len(report["cpu_rescoring_summaries_not_counted_as_new_generation"]), 1)

    def test_nested_scopes_cannot_double_count_reused_physical_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                inventory([temporary, Path(temporary) / "child"])

    def test_partial_runs_remain_explicit_instead_of_being_assumed_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text(json.dumps({"steps": 128, "rank": 8}), encoding="utf-8")
            report = inventory([root])
        self.assertEqual(report["untimed_or_incomplete"][0]["kind"], "incomplete_training")
        self.assertEqual(report["timed_run_counts"], {})


if __name__ == "__main__":
    unittest.main()
