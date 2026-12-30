from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, mock


COMPARISON_DIR = Path(__file__).resolve().parent
if str(COMPARISON_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARISON_DIR))

import run_comparison
import summarize_comparison


class ComparisonTests(TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="auto_explore_comparison_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_run(
        self,
        experiment: str,
        run_name: str = "run_001",
        *,
        wall_time: float = 10.0,
        explorer_calls: int = 2,
        decider_calls: int = 3,
        complete_paths: int = 1,
        scores: tuple[float, float, float] | None = (6.0, 7.0, 8.0),
        sample_count: int = 2,
        error_count: int = 0,
    ) -> Path:
        run_dir = self.tmpdir / experiment / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics = {
            "run_wall_time_sec": wall_time,
            "explorer_call_count": explorer_calls,
            "decider_call_count": decider_calls,
            "complete_path_count": complete_paths,
        }
        run_dir.joinpath("metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        if scores is not None:
            eval_summary = {
                "judge_mode": "path_multimodal",
                "sample_count": sample_count,
                "error_count": error_count,
                "averages": {
                    "trajectory_completeness_score": scores[0],
                    "image_coherence_score": scores[1],
                    "task_operation_match_score": scores[2],
                },
            }
            run_dir.joinpath("eval_summary.json").write_text(json.dumps(eval_summary), encoding="utf-8")
        return run_dir

    def test_core_feature_direction_is_full_minus_disabled_experiment(self):
        self._write_run(
            "E0_full",
            wall_time=12.0,
            explorer_calls=5,
            decider_calls=7,
            complete_paths=4,
            scores=(8.0, 8.0, 8.0),
        )
        self._write_run(
            "E1_no_triple_verify",
            wall_time=10.0,
            explorer_calls=4,
            decider_calls=5,
            complete_paths=2,
            scores=(6.0, 6.0, 6.0),
        )

        payload = summarize_comparison.build_comparison(self.tmpdir)
        row = next(item for item in payload["comparisons"] if item["feature"] == "triple_verify")

        self.assertEqual(row["off_experiment"], "E1_no_triple_verify")
        self.assertEqual(row["on_experiment"], "E0_full")
        self.assertEqual(row["score_delta"], 2.0)
        self.assertEqual(row["wall_time_delta"], 2.0)
        self.assertEqual(row["explorer_call_delta"], 1.0)
        self.assertEqual(row["decider_call_delta"], 2.0)
        self.assertEqual(row["complete_path_delta"], 2.0)

    def test_ui_semantic_collect_direction_is_u1_minus_u0(self):
        self._write_run("U0_ui_collect_off", scores=(5.0, 5.0, 5.0))
        self._write_run("U1_ui_collect_on", scores=(7.0, 8.0, 9.0))

        payload = summarize_comparison.build_comparison(self.tmpdir)
        row = next(item for item in payload["comparisons"] if item["feature"] == "ui_semantic_collect")

        self.assertEqual(row["off_experiment"], "U0_ui_collect_off")
        self.assertEqual(row["on_experiment"], "U1_ui_collect_on")
        self.assertEqual(row["off_correctness_score"], 5.0)
        self.assertEqual(row["on_correctness_score"], 8.0)
        self.assertEqual(row["score_delta"], 3.0)

    def test_path_multimodal_correctness_is_three_main_score_mean(self):
        eval_summary = {
            "averages": {
                "trajectory_completeness_score": 9,
                "image_coherence_score": 6,
                "task_operation_match_score": 3,
            }
        }

        self.assertEqual(summarize_comparison.correctness_score(eval_summary), 6.0)

    def test_delta_pct_is_none_when_off_value_is_zero(self):
        self.assertIsNone(summarize_comparison.delta_pct(3.0, 0.0))

    def test_run_missing_eval_calls_eval_for_missing_summary_only(self):
        missing = self._write_run("E0_full", "run_001", scores=None)
        existing = self._write_run("E0_full", "run_002", scores=(5.0, 5.0, 5.0))
        args = mock.Mock(
            judge_model="judge",
            judge_api_key="key",
            judge_base_url="",
            python_executable="python",
            force_eval=False,
            max_samples=0,
            max_tokens=8192,
            request_timeout=300.0,
            enable_thinking="on",
            continue_on_error="on",
        )

        with mock.patch("run_comparison._run_child") as mocked_run:
            run_comparison._run_missing_eval(args, self.tmpdir)

        mocked_run.assert_called_once()
        cmd = mocked_run.call_args.args[0]
        self.assertIn(str(missing), cmd)
        self.assertNotIn(str(existing), cmd)
        self.assertEqual(cmd[cmd.index("--output_path") + 1], str(missing / "eval_summary.json"))

    def test_write_comparison_outputs_creates_expected_files(self):
        self._write_run("E0_full", scores=(8.0, 8.0, 8.0))
        payload = summarize_comparison.build_comparison(self.tmpdir)
        summarize_comparison.write_comparison_outputs(payload, self.tmpdir)

        self.assertTrue((self.tmpdir / "comparison_summary.json").exists())
        self.assertTrue((self.tmpdir / "comparison_table.csv").exists())
        self.assertTrue((self.tmpdir / "comparison_table.md").exists())
