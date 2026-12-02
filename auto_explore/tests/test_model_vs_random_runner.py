import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

from auto_explore.eval.loader import collect_trace_dirs, load_trace_sample
from random_explore.runner import _resolve_app_start_name, summarize_methods


class ModelVsRandomRunnerTests(TestCase):
    def test_cloudmusic_alias_resolves_for_random_startup(self):
        self.assertEqual(_resolve_app_start_name("网易云"), "com.netease.cloudmusic")
        self.assertEqual(_resolve_app_start_name("网易云音乐"), "com.netease.cloudmusic")

    def test_random_path_layout_is_path_multimodal_compatible(self):
        with tempfile.TemporaryDirectory(prefix="model_vs_random_") as tmp:
            root = Path(tmp)
            run_dir = root / "random_dfs" / "run_001"
            path_dir = run_dir / "paths" / "path_0001"
            path_dir.mkdir(parents=True)
            path_dir.joinpath("1.jpg").write_bytes(b"x")
            path_dir.joinpath("actions.json").write_text(
                json.dumps(
                    {
                        "app_name": "DemoApp",
                        "task_type": "random_explore",
                        "task_description": "Random non-semantic exploration in DemoApp",
                        "actions": [{"type": "wait", "duration_sec": 1.0}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            path_dir.joinpath("react.json").write_text(
                json.dumps(
                    [
                        {
                            "reasoning": "Random exploration selected a UI box/action without semantic target selection.",
                            "function": {"name": "wait", "parameters": {"duration_sec": 1.0}},
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            run_dir.joinpath("metrics.json").write_text(
                json.dumps(
                    {
                        "run_wall_time_sec": 2.0,
                        "step_count": 1,
                        "complete_path_count": 1,
                        "partial_path_count": 0,
                        "total_saved_trace_count": 1,
                        "configured_depth_limit": 1,
                        "configured_breadth": 1,
                    }
                ),
                encoding="utf-8",
            )
            run_dir.joinpath("eval_summary.json").write_text(
                json.dumps(
                    {
                        "sample_count": 1,
                        "error_count": 0,
                        "averages": {
                            "trajectory_completeness_score": 2,
                            "image_coherence_score": 3,
                            "task_operation_match_score": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )

            traces = collect_trace_dirs(run_dir, target_level="paths", allow_auto_step_fallback=False)
            self.assertEqual([item.name for item in traces], ["path_0001"])
            sample = load_trace_sample(traces[0], judge_mode="path_multimodal")
            self.assertEqual(sample["sample_kind"], "path")
            self.assertEqual(sample["image_count"], 1)
            self.assertEqual(sample["configured_depth_limit"], 1)

            payload = summarize_methods(root)
            self.assertIn("random_dfs", payload["methods"])
            self.assertTrue(root.joinpath("model_vs_random_table.csv").exists())

    def test_model_vs_random_random_command_does_not_use_profile(self):
        comparison_dir = Path(__file__).resolve().parents[1] / "comparison"
        if str(comparison_dir) not in sys.path:
            sys.path.insert(0, str(comparison_dir))
        import model_vs_random

        args = model_vs_random.parse_args(
            [
                "--app_name",
                "DemoApp",
                "--openrouter_api_key",
                "k",
                "--judge_model",
                "judge",
                "--judge_api_key",
                "k",
            ]
        )
        cmd = model_vs_random._random_cmd(args, "random_dfs", Path("out/random_dfs/run_001"), 0)
        self.assertNotIn("--app_profile_path", cmd)
