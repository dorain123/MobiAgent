import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.core.decider import execute_decider_one_step
from auto_explore.core.dfs import (
    _candidate_visibility_reason,
    _filter_profile_guided_candidates,
    _filter_tag_row_exclusive_candidates,
    _get_repeat_skip_reason,
    _get_tag_row_exclusive_skip_reason,
    _order_profile_priority_candidates,
    _refill_candidates_to_breadth,
    explore_dfs,
)


class _Metrics:
    def __init__(self):
        self.saved_traces = {"partial": 0, "complete": 0}

    def now(self):
        return 0.0

    def relative_time(self, value=None):
        return 0.0 if value is None else value

    def record_decider_call(self, *_args, **_kwargs):
        return None

    def record_timing_trace(self, *_args, **_kwargs):
        return None

    def record_step_duration(self, *_args, **_kwargs):
        return None

    def record_backtrack(self, *_args, **_kwargs):
        return None

    def record_artifact_io(self, *_args, **_kwargs):
        return None

    def record_saved_trace(self, status):
        self.saved_traces[status] = self.saved_traces.get(status, 0) + 1


class DeciderHistoryTests(TestCase):
    def test_execute_decider_one_step_passes_history_into_prompt_builder(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(hierarchy_text_decider=False, async_artifact_io=False),
        )
        fake_device = mock.Mock()
        fake_device.click = mock.Mock()

        with mock.patch("auto_explore.core.decider.get_screenshot", return_value="img-b64"), mock.patch(
            "auto_explore.core.decider.get_hierarchy_text", return_value="<root />"
        ), mock.patch(
            "auto_explore.core.decider.wait_for_stable_page", return_value="<root />"
        ), mock.patch(
            "auto_explore.core.decider.build_auto_decider_messages", return_value=[{"role": "user", "content": []}]
        ) as mocked_messages, mock.patch(
            "auto_explore.core.decider.call_model_with_validation_retry",
            return_value={"reasoning": "ok", "action": "click", "parameters": {"bbox": [0, 0, 10, 10]}},
        ), mock.patch(
            "auto_explore.core.decider.save_raw_screenshot", return_value="dummy.jpg"
        ), mock.patch(
            "auto_explore.core.decider.save_hierarchy"
        ), mock.patch(
            "auto_explore.core.decider.refine_bbox_with_hierarchy", return_value=[0, 0, 10, 10]
        ):
            execute_decider_one_step(
                decider_client=object(),
                decider_model="demo-model",
                device=fake_device,
                device_type="Android",
                app_name="DemoApp",
                step_task="tap target",
                use_qwen3=False,
                allow_hierarchy_text_decider=False,
                output_dir="unused",
                step_index=1,
                runtime=runtime,
                history=["Step 1: open home", "Step 2: tap search"],
            )

        self.assertEqual(
            mocked_messages.call_args.kwargs["history"],
            ["Step 1: open home", "Step 2: tap search"],
        )

    def test_search_click_input_mismatch_downgrades_to_click_entry(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(hierarchy_text_decider=False, async_artifact_io=False),
        )
        fake_device = mock.Mock()
        hierarchy = '<root><node text="search" bounds="[0,0][100,40]" /></root>'

        with mock.patch("auto_explore.core.decider.get_screenshot", return_value="img-b64"), mock.patch(
            "auto_explore.core.decider.get_hierarchy_text", return_value=hierarchy
        ), mock.patch(
            "auto_explore.core.decider.wait_for_stable_page", return_value=hierarchy
        ), mock.patch(
            "auto_explore.core.decider.build_auto_decider_messages", return_value=[{"role": "user", "content": []}]
        ), mock.patch(
            "auto_explore.core.decider.call_model_with_validation_retry",
            return_value={
                "reasoning": "tap search and type",
                "action": "click_input",
                "parameters": {
                    "target_element": "top search box",
                    "text": "coffee shop",
                    "bbox": [200, 200, 300, 240],
                },
            },
        ), mock.patch(
            "auto_explore.core.decider.save_raw_screenshot", return_value="dummy.jpg"
        ), mock.patch(
            "auto_explore.core.decider.save_hierarchy"
        ), mock.patch(
            "auto_explore.core.decider.Image.open", return_value=nullcontext(SimpleNamespace(size=(1000, 2000)))
        ), mock.patch(
            "auto_explore.core.decider.refine_bbox_with_hierarchy", side_effect=lambda _h, bbox, *_args: bbox
        ), mock.patch(
            "auto_explore.core.decider._run_annotation_safe"
        ):
            result = execute_decider_one_step(
                decider_client=object(),
                decider_model="demo-model",
                device=fake_device,
                device_type="Android",
                app_name="DemoApp",
                step_task='click search box and input "coffee shop"',
                use_qwen3=False,
                allow_hierarchy_text_decider=False,
                output_dir="unused",
                step_index=1,
                runtime=runtime,
            )

        self.assertEqual(result["action_record"]["type"], "click")
        self.assertEqual(result["action_record"]["downgraded_from"], "click_input")
        self.assertEqual(result["action_record"]["intended_text"], "coffee shop")
        fake_device.click.assert_called_once_with(250, 220)
        fake_device.input.assert_not_called()


class ProfileSafetyFilterTests(TestCase):
    def test_filter_profile_guided_candidates_skips_sensitive_actions(self):
        candidates = [
            {"rank": 1, "single_step_task": "点击提交订单按钮", "reason": "visible button"},
            {"rank": 2, "single_step_task": "点击开始导航按钮", "reason": "visible route action"},
            {"rank": 3, "single_step_task": "打开酒店详情页查看信息", "reason": "safe read-only page"},
        ]

        filtered = _filter_profile_guided_candidates(candidates)

        self.assertEqual([item["single_step_task"] for item in filtered], ["打开酒店详情页查看信息"])

    def test_profile_priority_ordering_prefers_undercovered_core_flows(self):
        profile = """
        # Demo

        Structured app profile (JSON):
        {
          "core_flows": [
            {"id": "food_delivery", "description": "澶栧崠"},
            {"id": "search", "description": "鎼滅储"}
          ]
        }
        """
        candidates = [
            {"rank": 1, "single_step_task": "鎵撳紑鍏朵粬鍏ュ彛", "profile_goal": "other", "action_kind": "navigation"},
            {"rank": 2, "single_step_task": "杩涘叆鎼滅储", "profile_goal": "search", "action_kind": "transition"},
            {"rank": 3, "single_step_task": "杩涘叆澶栧崠", "profile_goal": "food_delivery", "action_kind": "transition"},
        ]

        ordered = _order_profile_priority_candidates(
            candidates,
            app_profile_content=profile,
            profile_goal_counts={"search": 2, "food_delivery": 0},
        )

        self.assertEqual(
            [item["single_step_task"] for item in ordered],
            ["杩涘叆澶栧崠", "杩涘叆鎼滅储", "鎵撳紑鍏朵粬鍏ュ彛"],
        )


class CandidateRefillTests(TestCase):
    def test_refill_candidates_replaces_filtered_items_until_breadth(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(
                candidate_dedup=False,
                already_explored_filter=False,
                profile_priority_ordering=False,
            ),
        )
        hierarchy = """
        <root>
          <node text="Visible" bounds="[0,0][100,100]" />
          <node text="Extra" bounds="[0,100][100,200]" />
        </root>
        """
        candidates = [
            {"rank": 1, "single_step_task": '输入"Hidden"', "reason": "not visible"},
            {"rank": 2, "single_step_task": '点击"Visible"按钮', "reason": "visible"},
        ]

        with mock.patch(
            "auto_explore.core.dfs.call_explorer_model",
            return_value=([{"rank": 3, "single_step_task": '点击"Extra"按钮', "reason": "replacement"}], None),
        ) as mocked_explorer:
            result = _refill_candidates_to_breadth(
                candidates,
                breadth=2,
                explorer_client=object(),
                explorer_model="explorer",
                screenshot_b64="img",
                hierarchy_text=hierarchy,
                current_depth=0,
                action_history=[],
                already_explored_list=[],
                app_profile_content=None,
                profile_goal_counts={},
                runtime=runtime,
                explorer_disable_thinking=False,
                enable_sensitive_action_guard=False,
                suppressed_no_progress_tasks=set(),
                current_page_fp="pagefp",
                executed_tasks_by_page={},
                path_level_repeat_history=[],
                stage="test",
            )

        self.assertEqual([item["single_step_task"] for item in result], ['点击"Visible"按钮', '点击"Extra"按钮'])
        self.assertEqual(mocked_explorer.call_count, 1)
        self.assertIn('输入"Hidden"', mocked_explorer.call_args.kwargs["already_explored"])
        self.assertIn('点击"Visible"按钮', mocked_explorer.call_args.kwargs["already_explored"])
        refill_context = mocked_explorer.call_args.kwargs["refill_context"]
        self.assertEqual(refill_context["needed"], 1)
        self.assertEqual(refill_context["attempt"], 1)
        self.assertEqual(refill_context["max_attempts"], 3)
        self.assertIn('点击"Visible"按钮', refill_context["kept_tasks"])
        self.assertIn('输入"Hidden"', refill_context["removed_tasks"])


class DfsProgressGateTests(TestCase):
    def test_explore_dfs_returns_when_collect_number_already_reached(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(
                popup_auto_dismiss=False,
                already_explored_filter=False,
                explorer_cache=False,
                candidate_dedup=False,
                screen_cache=False,
                concurrent_fingerprint=False,
                hierarchy_text_decider=False,
                async_artifact_io=False,
                replay_recovery=False,
                triple_verify=False,
            ),
        )

        with mock.patch("auto_explore.core.dfs._capture_screen") as mocked_capture:
            explore_dfs(
                app_name="DemoApp",
                depth_limit=1,
                breadth=1,
                current_depth=0,
                decider_client=object(),
                decider_model="decider",
                explorer_client=object(),
                explorer_model="explorer",
                device=mock.Mock(),
                device_type="Android",
                use_qwen3=False,
                allow_hierarchy_text_decider=False,
                data_dir="unused",
                actions=[],
                reacts=[],
                step_counter=[0],
                path_counter=[2],
                partial_path_counter=[0],
                page_counter=[0],
                steps_dir="unused",
                paths_dir="unused",
                partial_paths_dir="unused",
                enable_ui_semantic_collect=False,
                ui_pages_dir="unused",
                page_registry={},
                collect_queue=None,
                queue_lock=None,
                index_lock=None,
                index_path=None,
                ui_collect_async=False,
                ui_collect_queue_size=0,
                runtime=runtime,
                collect_number=2,
            )

        mocked_capture.assert_not_called()

    def test_search_transition_does_not_require_editable_input(self):
        reason = _candidate_visibility_reason(
            "click top search box to enter search page",
            "<root><node text='Discover' bounds='[0,0][100,100]'/></root>",
        )

        self.assertIsNone(reason)

    def test_missing_click_target_is_kept_for_decider_validation(self):
        reason = _candidate_visibility_reason(
            'click "Food" icon',
            "<root><node text='Home' bounds='[0,0][100,100]'/></root>",
        )

        self.assertIsNone(reason)

    def test_search_click_input_can_enter_search_before_text_input(self):
        reason = _candidate_visibility_reason(
            'click "search box" and input "coffee"',
            "<root><node text='Discover' bounds='[0,0][100,100]'/></root>",
        )

        self.assertIsNone(reason)

    def test_search_click_input_candidate_can_fallback_to_click_entry(self):
        reason = _candidate_visibility_reason(
            'click top search box and input "coffee shop"',
            "<root><node text='Discover' bounds='[0,0][100,100]'/></root>",
        )

        self.assertIsNone(reason)

    def test_non_search_input_candidate_still_requires_input_control(self):
        reason = _candidate_visibility_reason(
            'input "coffee shop"',
            "<root><node text='Discover' bounds='[0,0][100,100]'/></root>",
        )

        self.assertEqual(reason, "candidate_not_visible: search/input control is not visible")

    def test_explore_dfs_does_not_save_leaf_path_when_page_does_not_change(self):
        tmpdir = make_workspace_tempdir("dfs_progress_gate")
        try:
            data_dir = tmpdir / "data"
            steps_dir = data_dir / "steps"
            paths_dir = data_dir / "paths"
            partial_paths_dir = data_dir / "partial_paths"
            ui_pages_dir = data_dir / "ui-pages"
            steps_dir.mkdir(parents=True, exist_ok=True)
            paths_dir.mkdir(parents=True, exist_ok=True)
            partial_paths_dir.mkdir(parents=True, exist_ok=True)
            ui_pages_dir.mkdir(parents=True, exist_ok=True)

            runtime = SimpleNamespace(
                metrics=_Metrics(),
                features=SimpleNamespace(
                    popup_auto_dismiss=False,
                    already_explored_filter=False,
                    explorer_cache=False,
                    candidate_dedup=False,
                    screen_cache=False,
                    concurrent_fingerprint=False,
                    hierarchy_text_decider=False,
                    async_artifact_io=False,
                    replay_recovery=False,
                    triple_verify=False,
                    unchanged_action_retry=False,
                ),
            )
            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            with mock.patch(
                "auto_explore.core.dfs._capture_screen",
                return_value=("img-b64", "<root><node text='home'/></root>"),
            ), mock.patch(
                "auto_explore.core.dfs.call_explorer_model",
                return_value=([{"rank": 1, "single_step_task": "tap target", "reason": "test"}], None),
            ), mock.patch(
                "auto_explore.core.dfs.compute_fingerprints",
                return_value=("pagefp", "structfp", "dhash"),
            ), mock.patch(
                "auto_explore.core.dfs.execute_decider_one_step",
                return_value={
                    "action_record": {"action_index": 1, "source_task": "tap target", "type": "click"},
                    "react_item": {"action_index": 1},
                    "post_hierarchy_text": "<root><node text='home'/></root>",
                },
            ), mock.patch(
                "auto_explore.core.dfs.get_hierarchy_text", return_value="<root><node text='home'/></root>"
            ), mock.patch(
                "auto_explore.core.dfs.get_screenshot", return_value=""
            ), mock.patch(
                "auto_explore.core.dfs._current_screenshot_path", return_value="mock-screenshot.jpg"
            ), mock.patch(
                "auto_explore.core.dfs._persist_step_output_safe"
            ), mock.patch(
                "auto_explore.core.dfs.perform_backtrack_action"
            ), mock.patch(
                "auto_explore.core.dfs._is_app_in_foreground", return_value=True
            ), mock.patch(
                "auto_explore.core.dfs._simple_verify", return_value=True
            ), mock.patch(
                "auto_explore.core.dfs.copy_step_artifacts_to_path"
            ) as mocked_copy_to_path, mock.patch(
                "auto_explore.core.dfs._persist_outputs_safe"
            ):
                path_counter = [0]
                partial_path_counter = [0]
                explore_dfs(
                    app_name="DemoApp",
                    depth_limit=1,
                    breadth=1,
                    current_depth=0,
                    decider_client=object(),
                    decider_model="decider",
                    explorer_client=object(),
                    explorer_model="explorer",
                    device=fake_device,
                    device_type="Android",
                    use_qwen3=False,
                    allow_hierarchy_text_decider=False,
                    data_dir=str(data_dir),
                    actions=[],
                    reacts=[],
                    step_counter=[0],
                    path_counter=path_counter,
                    partial_path_counter=partial_path_counter,
                    page_counter=[0],
                    steps_dir=str(steps_dir),
                    paths_dir=str(paths_dir),
                    partial_paths_dir=str(partial_paths_dir),
                    enable_ui_semantic_collect=False,
                    ui_pages_dir=str(ui_pages_dir),
                    page_registry={},
                    collect_queue=None,
                    queue_lock=None,
                    index_lock=None,
                    index_path=None,
                    ui_collect_async=False,
                    ui_collect_queue_size=0,
                    runtime=runtime,
                    visited_tasks={},
                    explorer_cache=None,
                    screen_cache=None,
                    popup_dismiss_max_attempts=0,
                )

            self.assertEqual(path_counter[0], 0)
            self.assertEqual(partial_path_counter[0], 0)
            mocked_copy_to_path.assert_not_called()
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_explore_dfs_retries_and_drops_unchanged_candidate(self):
        tmpdir = make_workspace_tempdir("dfs_unchanged_retry")
        try:
            data_dir = tmpdir / "data"
            steps_dir = data_dir / "steps"
            paths_dir = data_dir / "paths"
            partial_paths_dir = data_dir / "partial_paths"
            ui_pages_dir = data_dir / "ui-pages"
            steps_dir.mkdir(parents=True, exist_ok=True)
            paths_dir.mkdir(parents=True, exist_ok=True)
            partial_paths_dir.mkdir(parents=True, exist_ok=True)
            ui_pages_dir.mkdir(parents=True, exist_ok=True)

            runtime = SimpleNamespace(
                metrics=_Metrics(),
                features=SimpleNamespace(
                    popup_auto_dismiss=False,
                    already_explored_filter=False,
                    explorer_cache=False,
                    candidate_dedup=False,
                    screen_cache=False,
                    concurrent_fingerprint=False,
                    hierarchy_text_decider=False,
                    async_artifact_io=False,
                    replay_recovery=False,
                    triple_verify=False,
                    unchanged_action_retry=True,
                ),
            )
            fake_device = mock.Mock()

            with mock.patch(
                "auto_explore.core.dfs._capture_screen",
                return_value=("img-b64", "<root><node text='home'/></root>"),
            ), mock.patch(
                "auto_explore.core.dfs.call_explorer_model",
                return_value=([{"rank": 1, "single_step_task": "tap inert target", "reason": "test"}], None),
            ), mock.patch(
                "auto_explore.core.dfs.compute_fingerprints",
                return_value=("pagefp", "structfp", "dhash"),
            ), mock.patch(
                "auto_explore.core.dfs.execute_decider_one_step",
                return_value={
                    "action_record": {"action_index": 1, "source_task": "tap inert target", "type": "click"},
                    "react_item": {"action_index": 1},
                    "post_hierarchy_text": "<root><node text='home'/></root>",
                },
            ) as mocked_execute, mock.patch(
                "auto_explore.core.dfs.get_hierarchy_text", return_value="<root><node text='home'/></root>"
            ), mock.patch(
                "auto_explore.core.dfs.get_screenshot", return_value=""
            ), mock.patch(
                "auto_explore.core.dfs._current_screenshot_path", return_value="mock-screenshot.jpg"
            ), mock.patch(
                "auto_explore.core.dfs._persist_step_output_safe"
            ) as mocked_persist, mock.patch(
                "auto_explore.core.dfs.copy_step_artifacts_to_path"
            ) as mocked_copy_to_path:
                step_counter = [0]
                path_counter = [0]
                partial_path_counter = [0]
                explore_dfs(
                    app_name="DemoApp",
                    depth_limit=1,
                    breadth=1,
                    current_depth=0,
                    decider_client=object(),
                    decider_model="decider",
                    explorer_client=object(),
                    explorer_model="explorer",
                    device=fake_device,
                    device_type="Android",
                    use_qwen3=False,
                    allow_hierarchy_text_decider=False,
                    data_dir=str(data_dir),
                    actions=[],
                    reacts=[],
                    step_counter=step_counter,
                    path_counter=path_counter,
                    partial_path_counter=partial_path_counter,
                    page_counter=[0],
                    steps_dir=str(steps_dir),
                    paths_dir=str(paths_dir),
                    partial_paths_dir=str(partial_paths_dir),
                    enable_ui_semantic_collect=False,
                    ui_pages_dir=str(ui_pages_dir),
                    page_registry={},
                    collect_queue=None,
                    queue_lock=None,
                    index_lock=None,
                    index_path=None,
                    ui_collect_async=False,
                    ui_collect_queue_size=0,
                    runtime=runtime,
                    visited_tasks={},
                    explorer_cache=None,
                    screen_cache=None,
                    popup_dismiss_max_attempts=0,
                )

            self.assertEqual(mocked_execute.call_count, 2)
            self.assertEqual(step_counter[0], 0)
            self.assertEqual(path_counter[0], 0)
            self.assertEqual(partial_path_counter[0], 0)
            self.assertEqual(list(steps_dir.iterdir()), [])
            mocked_persist.assert_not_called()
            mocked_copy_to_path.assert_not_called()
        finally:
            remove_workspace_tempdir(tmpdir)


class DfsRepeatFilterTests(TestCase):
    def _tag_row_hierarchy(self):
        return """
        <hierarchy>
          <node text="Home" class="android.widget.TextView" clickable="true" bounds="[0,80][120,140]" />
          <node text="Market" class="android.widget.TextView" clickable="true" bounds="[130,80][260,140]" />
          <node text="Me" class="android.widget.TextView" clickable="true" bounds="[270,80][390,140]" />
          <node text="Messages" class="android.widget.TextView" clickable="true" bounds="[400,80][560,140]" />
          <node text="Latest" class="android.widget.TextView" clickable="true" bounds="[0,180][120,240]" />
          <node text="Hot" class="android.widget.TextView" clickable="true" bounds="[130,180][260,240]" />
          <node text="Market News" class="android.widget.TextView" clickable="true" bounds="[0,320][560,420]" />
        </hierarchy>
        """

    def test_path_tag_row_exclusive_skips_other_tag_in_same_row(self):
        reason = _get_tag_row_exclusive_skip_reason(
            task="click Messages tab",
            hierarchy_text=self._tag_row_hierarchy(),
            path_level_repeat_history=["click Market tab"],
        )

        self.assertEqual(reason, "path_tag_row_exclusive")

    def test_path_tag_row_exclusive_does_not_skip_content_card(self):
        reason = _get_tag_row_exclusive_skip_reason(
            task="open content card Market News",
            hierarchy_text=self._tag_row_hierarchy(),
            path_level_repeat_history=["click Market tab"],
        )

        self.assertIsNone(reason)

    def test_path_tag_row_exclusive_does_not_skip_different_row(self):
        reason = _get_tag_row_exclusive_skip_reason(
            task="click Hot tab",
            hierarchy_text=self._tag_row_hierarchy(),
            path_level_repeat_history=["click Market tab"],
        )

        self.assertIsNone(reason)

    def test_filter_tag_row_exclusive_candidates_keeps_sibling_path_clean(self):
        candidates = [
            {"single_step_task": "click Home tab"},
            {"single_step_task": "click Messages tab"},
            {"single_step_task": "open content card Market News"},
        ]

        filtered_without_history = _filter_tag_row_exclusive_candidates(
            candidates,
            hierarchy_text=self._tag_row_hierarchy(),
            path_level_repeat_history=[],
        )
        filtered_with_history = _filter_tag_row_exclusive_candidates(
            candidates,
            hierarchy_text=self._tag_row_hierarchy(),
            path_level_repeat_history=["click Market tab"],
        )

        self.assertEqual([item["single_step_task"] for item in filtered_without_history], [item["single_step_task"] for item in candidates])
        self.assertEqual([item["single_step_task"] for item in filtered_with_history], ["open content card Market News"])

    def test_same_page_repeat_is_skipped_from_executed_task_history(self):
        reason = _get_repeat_skip_reason(
            task='click "Profile" icon',
            current_page_fp="pagefp",
            executed_tasks_by_page={"pagefp": {'click "Profile" icon'}},
            path_level_repeat_history=[],
        )

        self.assertEqual(reason, "same_page")

    def test_cross_page_navigation_repeat_is_skipped_from_path_history(self):
        reason = _get_repeat_skip_reason(
            task='click "Profile" icon',
            current_page_fp="pagefp-next",
            executed_tasks_by_page={},
            path_level_repeat_history=['click "Profile" icon'],
        )

        self.assertEqual(reason, "path_navigation")

    def test_cross_page_non_navigation_repeat_is_not_skipped(self):
        reason = _get_repeat_skip_reason(
            task='open content card "iPhone 15"',
            current_page_fp="pagefp-next",
            executed_tasks_by_page={},
            path_level_repeat_history=['open content card "iPhone 15"'],
        )

        self.assertIsNone(reason)


    def test_cross_page_navigation_target_is_still_skipped_even_with_different_wording(self):
        reason = _get_repeat_skip_reason(
            task='open "Discover" entry',
            current_page_fp="pagefp-next",
            executed_tasks_by_page={},
            path_level_repeat_history=['click "Discover" icon'],
        )

        self.assertEqual(reason, "path_navigation")

    def test_explore_dfs_skips_repeated_navigation_candidate_before_step_creation(self):
        tmpdir = make_workspace_tempdir("dfs_repeat_skip")
        try:
            data_dir = tmpdir / "data"
            steps_dir = data_dir / "steps"
            paths_dir = data_dir / "paths"
            partial_paths_dir = data_dir / "partial_paths"
            ui_pages_dir = data_dir / "ui-pages"
            steps_dir.mkdir(parents=True, exist_ok=True)
            paths_dir.mkdir(parents=True, exist_ok=True)
            partial_paths_dir.mkdir(parents=True, exist_ok=True)
            ui_pages_dir.mkdir(parents=True, exist_ok=True)

            runtime = SimpleNamespace(
                metrics=_Metrics(),
                features=SimpleNamespace(
                    popup_auto_dismiss=False,
                    already_explored_filter=True,
                    explorer_cache=False,
                    candidate_dedup=False,
                    screen_cache=False,
                    concurrent_fingerprint=False,
                    hierarchy_text_decider=False,
                    async_artifact_io=False,
                    replay_recovery=False,
                    triple_verify=False,
                    unchanged_action_retry=False,
                ),
            )
            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            path_actions = [
                {
                    "action_index": 1,
                    "source_task": 'click "Profile" icon',
                    "type": "click",
                }
            ]
            path_reacts = [{"action_index": 1}]

            with mock.patch(
                "auto_explore.core.dfs._capture_screen",
                return_value=("img-b64", "<root><node text='my taobao'/></root>"),
            ), mock.patch(
                "auto_explore.core.dfs.call_explorer_model",
                return_value=(
                    [{"rank": 1, "single_step_task": 'click "Profile" icon', "reason": "same tab"}],
                    None,
                ),
            ), mock.patch(
                "auto_explore.core.dfs.compute_fingerprints",
                return_value=("pagefp", "structfp", "dhash"),
            ), mock.patch(
                "auto_explore.core.dfs._filter_repeated_candidates",
                side_effect=lambda candidates, **_kwargs: candidates,
            ), mock.patch(
                "auto_explore.core.dfs.execute_decider_one_step"
            ) as mocked_execute, mock.patch(
                "auto_explore.core.dfs.get_hierarchy_text", return_value="<root><node text='my taobao'/></root>"
            ), mock.patch(
                "auto_explore.core.dfs.get_screenshot", return_value=""
            ), mock.patch(
                "auto_explore.core.dfs._current_screenshot_path", return_value="mock-screenshot.jpg"
            ), mock.patch(
                "auto_explore.core.dfs._persist_step_output_safe"
            ), mock.patch(
                "auto_explore.core.dfs.perform_backtrack_action"
            ), mock.patch(
                "auto_explore.core.dfs._is_app_in_foreground", return_value=True
            ), mock.patch(
                "auto_explore.core.dfs._simple_verify", return_value=True
            ), mock.patch(
                "auto_explore.core.dfs.copy_step_artifacts_to_path"
            ), mock.patch(
                "auto_explore.core.dfs._persist_outputs_safe"
            ):
                step_counter = [0]
                explore_dfs(
                    app_name="DemoApp",
                    depth_limit=2,
                    breadth=1,
                    current_depth=0,
                    decider_client=object(),
                    decider_model="decider",
                    explorer_client=object(),
                    explorer_model="explorer",
                    device=fake_device,
                    device_type="Android",
                    use_qwen3=False,
                    allow_hierarchy_text_decider=False,
                    data_dir=str(data_dir),
                    actions=[],
                    reacts=[],
                    step_counter=step_counter,
                    path_counter=[0],
                    partial_path_counter=[0],
                    page_counter=[0],
                    steps_dir=str(steps_dir),
                    paths_dir=str(paths_dir),
                    partial_paths_dir=str(partial_paths_dir),
                    enable_ui_semantic_collect=False,
                    ui_pages_dir=str(ui_pages_dir),
                    page_registry={},
                    collect_queue=None,
                    queue_lock=None,
                    index_lock=None,
                    index_path=None,
                    ui_collect_async=False,
                    ui_collect_queue_size=0,
                    runtime=runtime,
                    path_actions=path_actions,
                    path_reacts=path_reacts,
                    visited_tasks={},
                    explorer_cache=None,
                    screen_cache=None,
                    popup_dismiss_max_attempts=0,
                )

            mocked_execute.assert_not_called()
            self.assertEqual(step_counter[0], 0)
            self.assertEqual(list(steps_dir.iterdir()), [])
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_explore_dfs_saves_partial_trace_without_done_success(self):
        tmpdir = make_workspace_tempdir("dfs_partial_trace")
        try:
            data_dir = tmpdir / "data"
            steps_dir = data_dir / "steps"
            paths_dir = data_dir / "paths"
            partial_paths_dir = data_dir / "partial_paths"
            ui_pages_dir = data_dir / "ui-pages"
            steps_dir.mkdir(parents=True, exist_ok=True)
            paths_dir.mkdir(parents=True, exist_ok=True)
            partial_paths_dir.mkdir(parents=True, exist_ok=True)
            ui_pages_dir.mkdir(parents=True, exist_ok=True)

            metrics = _Metrics()
            runtime = SimpleNamespace(
                metrics=metrics,
                features=SimpleNamespace(
                    popup_auto_dismiss=False,
                    already_explored_filter=False,
                    explorer_cache=False,
                    candidate_dedup=False,
                    screen_cache=False,
                    concurrent_fingerprint=False,
                    hierarchy_text_decider=False,
                    async_artifact_io=False,
                    replay_recovery=False,
                    triple_verify=False,
                    unchanged_action_retry=False,
                ),
            )
            fake_device = mock.Mock()
            fake_device.start_app = mock.Mock()

            path_actions = [
                {"action_index": 1, "source_task": "step1", "type": "click"},
                {"action_index": 2, "source_task": "step2", "type": "click"},
            ]
            for index in (1, 2, 3):
                step_dir = steps_dir / f"step_{index:04d}"
                step_dir.mkdir(exist_ok=True)
                (step_dir / f"{index}.jpg").write_bytes(b"image")
                (step_dir / f"{index}.xml").write_text("<hierarchy/>", encoding="utf-8")
            path_reacts = [{"action_index": 1}, {"action_index": 2}]

            with mock.patch(
                "auto_explore.core.dfs._capture_screen",
                return_value=("img-b64", "<root><node text='home'/></root>"),
            ), mock.patch(
                "auto_explore.core.dfs.call_explorer_model",
                return_value=([{"rank": 1, "single_step_task": "tap-search", "reason": "test"}], None),
            ), mock.patch(
                "auto_explore.core.dfs.compute_fingerprints",
                return_value=("pagefp", "structfp", "dhash"),
            ), mock.patch(
                "auto_explore.core.dfs.execute_decider_one_step",
                return_value={
                    "action_record": {"action_index": 3, "source_task": "tap-search", "type": "click"},
                    "react_item": {"action_index": 3},
                    "post_hierarchy_text": "<root><node text='home'/></root>",
                },
            ), mock.patch(
                "auto_explore.core.dfs.get_hierarchy_text", return_value="<root><node text='home'/></root>"
            ), mock.patch(
                "auto_explore.core.dfs.get_screenshot", return_value=""
            ), mock.patch(
                "auto_explore.core.dfs._current_screenshot_path", return_value="mock-screenshot.jpg"
            ), mock.patch(
                "auto_explore.core.trace_store.save_named_raw_screenshot"
            ), mock.patch(
                "auto_explore.core.trace_store.get_screenshot"
            ), mock.patch(
                "auto_explore.core.trace_store.save_named_hierarchy"
            ), mock.patch(
                "auto_explore.core.dfs.perform_backtrack_action"
            ), mock.patch(
                "auto_explore.core.dfs._is_app_in_foreground", return_value=True
            ), mock.patch(
                "auto_explore.core.dfs._simple_verify", return_value=True
            ):
                partial_path_counter = [0]
                explore_dfs(
                    app_name="DemoApp",
                    depth_limit=4,
                    breadth=1,
                    current_depth=0,
                    decider_client=object(),
                    decider_model="decider",
                    explorer_client=object(),
                    explorer_model="explorer",
                    device=fake_device,
                    device_type="Android",
                    use_qwen3=False,
                    allow_hierarchy_text_decider=False,
                    data_dir=str(data_dir),
                    actions=[],
                    reacts=[],
                    step_counter=[2],
                    path_counter=[0],
                    partial_path_counter=partial_path_counter,
                    page_counter=[0],
                    steps_dir=str(steps_dir),
                    paths_dir=str(paths_dir),
                    partial_paths_dir=str(partial_paths_dir),
                    enable_ui_semantic_collect=False,
                    ui_pages_dir=str(ui_pages_dir),
                    page_registry={},
                    collect_queue=None,
                    queue_lock=None,
                    index_lock=None,
                    index_path=None,
                    ui_collect_async=False,
                    ui_collect_queue_size=0,
                    runtime=runtime,
                    path_actions=path_actions,
                    path_reacts=path_reacts,
                    visited_tasks={},
                    explorer_cache=None,
                    screen_cache=None,
                    popup_dismiss_max_attempts=0,
                )

            self.assertEqual(partial_path_counter[0], 1)
            self.assertEqual(metrics.saved_traces["partial"], 1)
            partial_dir = partial_paths_dir / "path_0001"
            self.assertTrue((partial_dir / "actions.json").exists())
            self.assertTrue((partial_dir / "trace_meta.json").exists())
            actions_payload = json.loads((partial_dir / "actions.json").read_text(encoding="utf-8"))
            self.assertEqual(actions_payload["action_count"], 3)
            self.assertNotIn("done", json.dumps(actions_payload, ensure_ascii=False))
            meta_payload = json.loads((partial_dir / "trace_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_payload["status"], "partial")
            self.assertEqual(meta_payload["saved_reason"], "no_progress")
        finally:
            remove_workspace_tempdir(tmpdir)
