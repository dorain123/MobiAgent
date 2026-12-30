from types import SimpleNamespace
from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core.explorer import _parse_explorer_response_content, call_explorer_model
from auto_explore.core.prompting import build_explorer_prompt
from auto_explore.core.settings import EXPLORER_TEMPERATURE


class _FakeCompletions:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self._content = content
        self._finish_reason = finish_reason
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._content),
                    finish_reason=self._finish_reason,
                )
            ]
        )


class _FakeChat:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.completions = _FakeCompletions(content, finish_reason=finish_reason)


class _FakeClient:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.chat = _FakeChat(content, finish_reason=finish_reason)


class ExplorerParsingTests(TestCase):
    def test_parse_explorer_response_accepts_plain_json(self):
        parsed = _parse_explorer_response_content(
            '{"candidates":[{"rank":1,"single_step_task":"tap search","reason":"high value"}]}',
            finish_reason="stop",
            attempt=1,
        )
        self.assertEqual(parsed["candidates"][0]["single_step_task"], "tap search")

    def test_parse_explorer_response_accepts_fenced_json(self):
        parsed = _parse_explorer_response_content(
            '```json\n{"candidates":[{"rank":1,"single_step_task":"open cart","reason":"next step"}]}\n```',
            finish_reason="stop",
            attempt=1,
        )
        self.assertEqual(parsed["candidates"][0]["single_step_task"], "open cart")

    def test_parse_explorer_response_accepts_json_with_prefix_suffix(self):
        parsed = _parse_explorer_response_content(
            'prefix {"candidates":[{"rank":1,"single_step_task":"open profile","reason":"visible entry"}]} suffix',
            finish_reason="stop",
            attempt=1,
        )
        self.assertEqual(parsed["candidates"][0]["single_step_task"], "open profile")

    def test_parse_explorer_response_reports_truncation(self):
        with self.assertRaisesRegex(ValueError, "JSON"):
            _parse_explorer_response_content(
                '{"candidates":[{"rank":1,"single_step_task":"tap banner","reason":"cut off"}',
                finish_reason="length",
                attempt=2,
            )

    def test_call_explorer_model_parses_fenced_json_candidates(self):
        client = _FakeClient(
            '```json\n{"candidates":[{"rank":1,"single_step_task":"tap orders","reason":"clear entry"}]}\n```'
        )

        candidates, popup_info = call_explorer_model(
            explorer_client=client,
            explorer_model="demo-model",
            screenshot_b64="abc",
            hierarchy_text="<root />",
            depth=0,
            breadth=3,
            action_history=[],
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["single_step_task"], "tap orders")
        self.assertIsNone(popup_info)

    def test_call_explorer_model_rejects_non_list_candidates(self):
        client = _FakeClient('{"candidates":{"rank":1}}')

        with mock.patch("auto_explore.core.explorer.time.sleep"), self.assertRaisesRegex(RuntimeError, "candidates"):
            call_explorer_model(
                explorer_client=client,
                explorer_model="demo-model",
                screenshot_b64="abc",
                hierarchy_text="<root />",
                depth=0,
                breadth=3,
                action_history=[],
            )

    def test_call_explorer_model_uses_configured_temperature_by_default(self):
        client = _FakeClient('{"candidates":[{"rank":1,"single_step_task":"tap search","reason":"stable"}]}')

        candidates, popup_info = call_explorer_model(
            explorer_client=client,
            explorer_model="demo-model",
            screenshot_b64="abc",
            hierarchy_text="<root />",
            depth=0,
            breadth=3,
            action_history=[],
        )

        self.assertEqual(len(candidates), 1)
        self.assertIsNone(popup_info)
        self.assertEqual(client.chat.completions.calls[0]["temperature"], EXPLORER_TEMPERATURE)

    def test_call_explorer_model_preserves_profile_fields(self):
        client = _FakeClient(
            '{"candidates":[{"rank":1,"single_step_task":"open hot search",'
            '"profile_goal":"search_flow","action_kind":"transition","reason":"core flow"}]}'
        )

        candidates, popup_info = call_explorer_model(
            explorer_client=client,
            explorer_model="demo-model",
            screenshot_b64="abc",
            hierarchy_text="<root />",
            depth=0,
            breadth=3,
            action_history=[],
            app_profile="# Weibo",
            app_profile_coverage={"search_flow": 2},
        )

        self.assertIsNone(popup_info)
        self.assertEqual(candidates[0]["profile_goal"], "search_flow")
        self.assertEqual(candidates[0]["action_kind"], "transition")

    def test_call_explorer_model_allows_popup_without_candidates(self):
        client = _FakeClient('{"popup":{"detected":true,"close_point":[10,20]},"candidates":[]}')

        candidates, popup_info = call_explorer_model(
            explorer_client=client,
            explorer_model="demo-model",
            screenshot_b64="abc",
            hierarchy_text="<root />",
            depth=0,
            breadth=3,
            action_history=[],
        )

        self.assertEqual(candidates, [])
        self.assertEqual(popup_info, {"detected": True, "close_point": [10, 20]})


class ExplorerPromptTests(TestCase):
    def test_build_explorer_prompt_enforces_strict_json_contract(self):
        prompt = build_explorer_prompt(
            depth=0,
            breadth=3,
            hierarchy_text="<root />",
            action_history=[],
        )

        self.assertIn("JSON object", prompt)
        self.assertIn("markdown", prompt)
        self.assertIn('"candidates": []', prompt)
        self.assertIn('"single_step_task"', prompt)

    def test_build_explorer_prompt_blocks_repeated_navigation_tasks(self):
        prompt = build_explorer_prompt(
            depth=1,
            breadth=2,
            hierarchy_text="<root />",
            action_history=[{"source_task": "click my taobao tab", "type": "click"}],
            already_explored=["click my taobao tab"],
        )

        self.assertIn("Additional hard constraints:", prompt)
        self.assertIn("Do not repeat a task that is already completed in the action history.", prompt)
        self.assertIn("whose same target was already clicked anywhere in the current action history", prompt)
        self.assertIn("Do not repeat a task that is already listed as explored on the current page.", prompt)
        self.assertIn("If a navigation/tab/icon entry is already selected", prompt)
        self.assertIn("prefer opening visible topics, posts, comments, or search controls", prompt)
        self.assertIn("mutually exclusive branches", prompt)
        self.assertIn("select at most one tag from the same visual row", prompt)
        self.assertIn("prefer the upper row before lower rows", prompt)
        self.assertIn("prefer opening that content instead of switching to another tag", prompt)

    def test_build_explorer_prompt_includes_refill_constraints(self):
        prompt = build_explorer_prompt(
            depth=1,
            breadth=3,
            hierarchy_text="<root />",
            action_history=[],
            already_explored=["click comments"],
            refill_context={
                "needed": 2,
                "attempt": 1,
                "max_attempts": 3,
                "kept_tasks": ["click comments"],
                "removed_tasks": ["click like"],
            },
        )

        self.assertIn("Candidate refill mode:", prompt)
        self.assertIn("replacement request", prompt)
        self.assertIn("Do not paraphrase or slightly rewrite", prompt)
        self.assertIn("clearly different visible target, screen region, or action type", prompt)
        self.assertIn('return {"candidates": []} instead of repeating', prompt)
        self.assertIn("- click comments", prompt)
        self.assertIn("- click like", prompt)

    def test_build_explorer_prompt_includes_optional_app_profile(self):
        prompt = build_explorer_prompt(
            depth=0,
            breadth=2,
            hierarchy_text="<root />",
            action_history=[],
            app_profile="# Meituan\n\n## Core\n- Collect food delivery flows.",
        )

        self.assertIn("App collection profile:", prompt)
        self.assertIn("Collect food delivery flows.", prompt)
        self.assertIn("Profile-guided collection rules:", prompt)
        self.assertIn("choose the visible clickable element most likely to advance a profile task", prompt)
        self.assertIn("Do not quote truncated text with ellipses as a click target", prompt)
        self.assertIn("select at most one tag from the same visual row", prompt)
        self.assertIn("不要在一个候选里混合两个备选目标", prompt)
        self.assertIn("点击第一个完整可见的热搜话题", prompt)

    def test_build_explorer_prompt_omits_profile_section_by_default(self):
        prompt = build_explorer_prompt(
            depth=0,
            breadth=2,
            hierarchy_text="<root />",
            action_history=[],
        )

        self.assertNotIn("App collection profile:", prompt)

    def test_build_explorer_prompt_includes_profile_coverage(self):
        prompt = build_explorer_prompt(
            depth=2,
            breadth=2,
            hierarchy_text="<root />",
            action_history=[],
            app_profile="# Weibo",
            app_profile_coverage={"search_flow": 2, "comment_browse": 0},
        )

        self.assertIn("Profile 目标覆盖情况", prompt)
        self.assertIn("- comment_browse: 0", prompt)
        self.assertIn("- search_flow: 2", prompt)
        self.assertIn('"profile_goal"', prompt)
        self.assertIn('"action_kind"', prompt)
