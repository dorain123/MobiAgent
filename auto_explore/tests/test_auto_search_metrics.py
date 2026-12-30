import json
from pathlib import Path
from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.cli import auto_search
from auto_explore.core.artifacts import persist_outputs
from auto_explore.core.runtime import FeatureFlags


class AutoSearchMetricsTests(TestCase):
    def test_parse_args_exposes_feature_flags_with_defaults_enabled(self):
        args = auto_search.parse_args(
            [
                "--app_name",
                "DemoApp",
                "--depth",
                "2",
                "--breadth",
                "2",
                "--openrouter_api_key",
                "dummy-key",
            ]
        )

        flags = FeatureFlags.from_namespace(args)
        self.assertTrue(flags.triple_verify)
        self.assertTrue(flags.replay_recovery)
        self.assertTrue(flags.candidate_dedup)
        self.assertTrue(flags.already_explored_filter)
        self.assertTrue(flags.explorer_cache)
        self.assertTrue(flags.screen_cache)
        self.assertTrue(flags.popup_auto_dismiss)
        self.assertTrue(flags.async_artifact_io)
        self.assertTrue(flags.concurrent_fingerprint)
        self.assertTrue(flags.hierarchy_text_decider)
        self.assertEqual(args.collect_number, 0)

    def test_run_single_bat_adds_repo_root_and_src_to_pythonpath(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_single.bat"
        content = script_path.read_text(encoding="utf-8")

        self.assertIn("set \"PYTHONPATH=%AUTO_EXPLORE_DIR%;%SRC_ROOT%\"", content)
        self.assertIn("set \"PYTHONPATH=%AUTO_EXPLORE_DIR%;%SRC_ROOT%;%PYTHONPATH%\"", content)
        self.assertIn('set "COLLECT_NUMBER=0"', content)

    def test_load_app_profile_returns_free_explore_without_profile(self):
        args = auto_search.parse_args(
            [
                "--app_name",
                "DemoApp",
                "--depth",
                "1",
                "--breadth",
                "1",
                "--openrouter_api_key",
                "dummy-key",
            ]
        )

        mode, path, content = auto_search._load_app_profile(args)

        self.assertEqual(mode, "free_explore")
        self.assertIsNone(path)
        self.assertIsNone(content)

    def test_load_app_profile_reads_markdown_profile(self):
        tmpdir = make_workspace_tempdir("auto_search_profile")
        try:
            profile_path = tmpdir / "meituan.md"
            profile_path.write_text("# Meituan\n\n## Core\n- Food delivery", encoding="utf-8")
            args = auto_search.parse_args(
                [
                    "--app_name",
                    "DemoApp",
                    "--depth",
                    "1",
                    "--breadth",
                    "1",
                    "--openrouter_api_key",
                    "dummy-key",
                    "--app_profile_path",
                    str(profile_path),
                ]
            )

            mode, path, content = auto_search._load_app_profile(args)

            self.assertEqual(mode, "profile_guided")
            self.assertEqual(path, str(profile_path.resolve()))
            self.assertIn("Food delivery", content)
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_validate_args_rejects_missing_profile_path(self):
        args = auto_search.parse_args(
            [
                "--app_name",
                "DemoApp",
                "--depth",
                "1",
                "--breadth",
                "1",
                "--openrouter_api_key",
                "dummy-key",
                "--app_profile_path",
                "missing-profile.md",
            ]
        )

        with self.assertRaisesRegex(ValueError, "app_profile_path"):
            auto_search._validate_args(args)

    def test_run_writes_metrics_json_with_expected_fields(self):
        tmpdir = make_workspace_tempdir("auto_search_metrics")
        try:
            data_dir = tmpdir / "data"
            metrics_path = tmpdir / "metrics.json"
            args = auto_search.parse_args(
                [
                    "--app_name",
                    "DemoApp",
                    "--depth",
                    "1",
                    "--breadth",
                    "1",
                    "--device",
                    "Android",
                    "--openrouter_api_key",
                    "dummy-key",
                    "--data_dir",
                    str(data_dir),
                    "--metrics_output_path",
                    str(metrics_path),
                    "--experiment_tag",
                    "unit-test",
                    "--collect_number",
                    "7",
                    "--enable_explorer_cache",
                    "off",
                ]
            )

            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            with mock.patch("auto_explore.cli.auto_search.AndroidDevice", return_value=fake_device), mock.patch(
                "auto_explore.cli.auto_search.init_decider_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.init_explorer_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.explore_dfs"
            ) as mocked_explore_dfs, mock.patch(
                "auto_explore.cli.auto_search.flush_artifact_tasks"
            ):
                payload = auto_search.run(args)

            self.assertTrue(metrics_path.exists())
            saved_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_payload["experiment_tag"], "unit-test")
            self.assertEqual(saved_payload["data_dir"], str(data_dir))
            self.assertIn("run_wall_time_sec", saved_payload)
            self.assertIn("step_count", saved_payload)
            self.assertIn("timing_traces", saved_payload)
            self.assertIn("partial_path_count", saved_payload)
            self.assertIn("complete_path_count", saved_payload)
            self.assertIn("total_saved_trace_count", saved_payload)
            self.assertEqual(saved_payload["configured_depth_limit"], 1)
            self.assertEqual(saved_payload["configured_breadth"], 1)
            self.assertEqual(saved_payload["configured_collect_number"], 7)
            self.assertEqual(saved_payload["collected_complete_paths"], 0)
            self.assertFalse(saved_payload["collect_number_reached"])
            self.assertEqual(payload["feature_flags"]["explorer_cache"], False)
            mocked_explore_dfs.assert_called_once()
            self.assertEqual(mocked_explore_dfs.call_args.kwargs["collect_number"], 7)
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_run_passes_zero_collect_number_as_unlimited_default(self):
        tmpdir = make_workspace_tempdir("auto_search_collect_unlimited")
        try:
            data_dir = tmpdir / "data"
            metrics_path = tmpdir / "metrics.json"
            args = auto_search.parse_args(
                [
                    "--app_name",
                    "DemoApp",
                    "--depth",
                    "1",
                    "--breadth",
                    "1",
                    "--device",
                    "Android",
                    "--openrouter_api_key",
                    "dummy-key",
                    "--data_dir",
                    str(data_dir),
                    "--metrics_output_path",
                    str(metrics_path),
                    "--enable_explorer_cache",
                    "off",
                ]
            )

            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            with mock.patch("auto_explore.cli.auto_search.AndroidDevice", return_value=fake_device), mock.patch(
                "auto_explore.cli.auto_search.init_decider_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.init_explorer_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.explore_dfs"
            ) as mocked_explore_dfs, mock.patch(
                "auto_explore.cli.auto_search.flush_artifact_tasks"
            ):
                auto_search.run(args)

            saved_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(mocked_explore_dfs.call_args.kwargs["collect_number"], 0)
            self.assertEqual(saved_payload["configured_collect_number"], 0)
            self.assertEqual(saved_payload["collected_complete_paths"], 0)
            self.assertFalse(saved_payload["collect_number_reached"])
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_validate_args_rejects_negative_collect_number(self):
        args = auto_search.parse_args(
            [
                "--app_name",
                "DemoApp",
                "--depth",
                "1",
                "--breadth",
                "1",
                "--openrouter_api_key",
                "dummy-key",
                "--collect_number",
                "-1",
            ]
        )

        with self.assertRaisesRegex(ValueError, "collect_number"):
            auto_search._validate_args(args)

    def test_run_passes_profile_guided_mode_to_dfs(self):
        tmpdir = make_workspace_tempdir("auto_search_profile_run")
        try:
            data_dir = tmpdir / "data"
            metrics_path = tmpdir / "metrics.json"
            profile_path = tmpdir / "profile.md"
            profile_path.write_text("# DemoApp\n\n## Core\n- Search camera products", encoding="utf-8")
            args = auto_search.parse_args(
                [
                    "--app_name",
                    "DemoApp",
                    "--depth",
                    "1",
                    "--breadth",
                    "1",
                    "--device",
                    "Android",
                    "--openrouter_api_key",
                    "dummy-key",
                    "--data_dir",
                    str(data_dir),
                    "--metrics_output_path",
                    str(metrics_path),
                    "--app_profile_path",
                    str(profile_path),
                    "--enable_explorer_cache",
                    "off",
                ]
            )

            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            with mock.patch("auto_explore.cli.auto_search.AndroidDevice", return_value=fake_device), mock.patch(
                "auto_explore.cli.auto_search.init_decider_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.init_explorer_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.explore_dfs"
            ) as mocked_explore_dfs, mock.patch(
                "auto_explore.cli.auto_search.flush_artifact_tasks"
            ):
                auto_search.run(args)

            kwargs = mocked_explore_dfs.call_args.kwargs
            self.assertEqual(kwargs["collection_mode"], "profile_guided")
            self.assertEqual(kwargs["app_profile_path"], str(profile_path.resolve()))
            self.assertIn("Search camera products", kwargs["app_profile_content"])
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_run_can_enable_sensitive_guard_without_app_profile(self):
        tmpdir = make_workspace_tempdir("auto_search_sensitive_guard")
        try:
            data_dir = tmpdir / "data"
            metrics_path = tmpdir / "metrics.json"
            args = auto_search.parse_args(
                [
                    "--app_name",
                    "DemoApp",
                    "--depth",
                    "1",
                    "--breadth",
                    "1",
                    "--device",
                    "Android",
                    "--openrouter_api_key",
                    "dummy-key",
                    "--data_dir",
                    str(data_dir),
                    "--metrics_output_path",
                    str(metrics_path),
                    "--enable_sensitive_action_guard",
                    "on",
                    "--enable_explorer_cache",
                    "off",
                ]
            )

            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            with mock.patch("auto_explore.cli.auto_search.AndroidDevice", return_value=fake_device), mock.patch(
                "auto_explore.cli.auto_search.init_decider_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.init_explorer_client", return_value=object()
            ), mock.patch(
                "auto_explore.cli.auto_search.explore_dfs"
            ) as mocked_explore_dfs, mock.patch(
                "auto_explore.cli.auto_search.flush_artifact_tasks"
            ):
                auto_search.run(args)

            kwargs = mocked_explore_dfs.call_args.kwargs
            self.assertEqual(kwargs["collection_mode"], "free_explore")
            self.assertIsNone(kwargs["app_profile_path"])
            self.assertIsNone(kwargs["app_profile_content"])
            self.assertTrue(kwargs["enable_sensitive_action_guard"])
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_persist_outputs_records_collection_mode_and_profile_path(self):
        tmpdir = make_workspace_tempdir("auto_search_profile_output")
        try:
            persist_outputs(
                str(tmpdir),
                "DemoApp",
                [{"type": "click", "source_task": "tap search"}],
                [{"function": {"name": "click"}}],
                collection_mode="profile_guided",
                app_profile_path="profiles/demo.md",
            )

            payload = json.loads((tmpdir / "actions.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["collection_mode"], "profile_guided")
            self.assertEqual(payload["app_profile_path"], "profiles/demo.md")
        finally:
            remove_workspace_tempdir(tmpdir)
