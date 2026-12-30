from types import SimpleNamespace
from contextlib import nullcontext
from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core.decider import (
    DeciderTargetMismatch,
    execute_decider_one_step,
    resolve_action_bbox,
    sanitize_decider_response,
)


class _Metrics:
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


class DeciderResponseSanitizationTests(TestCase):
    def test_sanitize_accepts_valid_click_bbox(self):
        response = sanitize_decider_response(
            {"action": "click", "parameters": {"bbox": [126, "895", 258, 928]}, "reasoning": "ok"}
        )
        self.assertEqual(response["parameters"]["bbox"], [126, 895, 258, 928])

    def test_sanitize_rejects_non_numeric_bbox_value(self):
        with self.assertRaisesRegex(ValueError, "Decider invalid bbox"):
            sanitize_decider_response(
                {"action": "click", "parameters": {"bbox": [126, "8PS", 258, 928]}, "reasoning": "bad"}
            )

    def test_sanitize_rejects_wrong_bbox_length(self):
        with self.assertRaisesRegex(ValueError, "Decider invalid bbox"):
            sanitize_decider_response(
                {"action": "click", "parameters": {"bbox": [0, 10, 20]}, "reasoning": "bad"}
            )

    def test_sanitize_rejects_click_input_without_text(self):
        with self.assertRaisesRegex(ValueError, "Decider invalid action schema"):
            sanitize_decider_response(
                {"action": "click_input", "parameters": {"bbox": [0, 0, 10, 10]}, "reasoning": "bad"}
            )

    def test_sanitize_rejects_swipe_invalid_coords(self):
        with self.assertRaisesRegex(ValueError, "Decider invalid coords"):
            sanitize_decider_response(
                {
                    "action": "swipe",
                    "parameters": {"start_coords": [0, "left"], "end_coords": [10, 20]},
                    "reasoning": "bad",
                }
            )

    def test_resolve_action_bbox_prefers_bottom_nav_for_bottom_tab_task(self):
        hierarchy = """
        {
          "nodes": [
            {"text": "视频", "bounds": [123, 0, 158, 64]},
            {"text": "视频", "bounds": [144, 1518, 288, 1606]}
          ]
        }
        """

        bbox = resolve_action_bbox(
            hierarchy,
            [123, 0, 158, 64],
            720,
            1600,
            use_qwen3=False,
            target_element="视频",
            step_task="点击底部导航栏的“视频”图标",
        )

        self.assertEqual(bbox, [144, 1518, 288, 1606])

    def test_resolve_action_bbox_prefers_top_search_control_over_bad_model_bbox(self):
        hierarchy = """
        {
          "nodes": [
            {"text": "大家正在搜：王鹤棣", "className": "android.widget.EditText", "bounds": [28, 72, 692, 142]},
            {"text": "视频", "bounds": [144, 1518, 288, 1606]}
          ]
        }
        """

        bbox = resolve_action_bbox(
            hierarchy,
            [144, 1518, 288, 1606],
            720,
            1600,
            use_qwen3=False,
            target_element="顶部的搜索框",
            step_task="点击顶部搜索框",
        )

        self.assertEqual(bbox, [28, 72, 692, 142])


class DeciderRetryTests(TestCase):
    def test_execute_decider_retries_after_invalid_bbox_and_succeeds(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(hierarchy_text_decider=False, async_artifact_io=False),
        )
        fake_device = mock.Mock()
        fake_device.click = mock.Mock()

        responses = [
            {"reasoning": "bad", "action": "click", "parameters": {"bbox": [126, "8PS", 258, 928]}},
            {"reasoning": "ok", "action": "click", "parameters": {"bbox": [10, 20, 30, 40]}},
        ]

        with mock.patch("auto_explore.core.decider.get_screenshot", return_value="img-b64"), mock.patch(
            "auto_explore.core.decider.get_hierarchy_text", return_value="<root />"
        ), mock.patch(
            "auto_explore.core.decider.wait_for_stable_page", return_value="<root />"
        ), mock.patch(
            "auto_explore.core.decider.build_auto_decider_messages", return_value=[{"role": "user", "content": []}]
        ), mock.patch(
            "auto_explore.core.decider.call_model_with_validation_retry",
            side_effect=responses,
        ) as mocked_call, mock.patch(
            "auto_explore.core.decider.save_raw_screenshot", return_value="dummy.jpg"
        ), mock.patch(
            "auto_explore.core.decider.save_hierarchy"
        ), mock.patch(
            "auto_explore.core.decider.refine_bbox_with_hierarchy", return_value=[10, 20, 30, 40]
        ), mock.patch(
            "auto_explore.core.decider._run_annotation_safe"
        ):
            result = execute_decider_one_step(
                decider_client=object(),
                decider_model="demo-model",
                device=fake_device,
                device_type="Android",
                app_name="DemoApp",
                step_task="click target",
                use_qwen3=False,
                allow_hierarchy_text_decider=False,
                output_dir="unused",
                step_index=1,
                runtime=runtime,
                history=["step 1", "step 2"],
            )

        self.assertEqual(mocked_call.call_count, 2)
        self.assertEqual(result["decider_response"]["parameters"]["bbox"], [10, 20, 30, 40])
        fake_device.click.assert_called_once_with(20, 30)

    def test_execute_decider_sensitive_guard_blocks_dangerous_target(self):
        runtime = SimpleNamespace(
            metrics=_Metrics(),
            features=SimpleNamespace(hierarchy_text_decider=False, async_artifact_io=False),
        )
        fake_device = mock.Mock()
        fake_device.click = mock.Mock()
        hierarchy = '<root><node text="提交订单" clickable="true" bounds="[10,20][90,70]" /></root>'

        with mock.patch("auto_explore.core.decider.get_screenshot", return_value="img-b64"), mock.patch(
            "auto_explore.core.decider.get_hierarchy_text", return_value=hierarchy
        ), mock.patch(
            "auto_explore.core.decider.build_auto_decider_messages", return_value=[{"role": "user", "content": []}]
        ), mock.patch(
            "auto_explore.core.decider.call_model_with_validation_retry",
            return_value={"reasoning": "ok", "action": "click", "parameters": {"bbox": [10, 20, 90, 70]}},
        ), mock.patch(
            "auto_explore.core.decider.save_raw_screenshot", return_value="dummy.jpg"
        ), mock.patch(
            "auto_explore.core.decider.save_hierarchy"
        ), mock.patch(
            "auto_explore.core.decider.Image.open",
            return_value=nullcontext(SimpleNamespace(size=(100, 100))),
        ), self.assertRaisesRegex(DeciderTargetMismatch, "sensitive_action_guard"):
            execute_decider_one_step(
                decider_client=object(),
                decider_model="demo-model",
                device=fake_device,
                device_type="Android",
                app_name="携程",
                step_task="点击页面底部主按钮",
                use_qwen3=False,
                allow_hierarchy_text_decider=False,
                output_dir="unused",
                step_index=1,
                runtime=runtime,
                enable_sensitive_action_guard=True,
            )

        fake_device.click.assert_not_called()
