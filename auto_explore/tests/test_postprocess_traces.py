import argparse
import json
from pathlib import Path
from unittest import TestCase, mock

from test_support import make_workspace_tempdir, remove_workspace_tempdir

from auto_explore.cli.postprocess_traces import _call_postprocess_model, run


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, *, reject_response_format=False, content=None):
        self.reject_response_format = reject_response_format
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_response_format and "response_format" in kwargs:
            raise ValueError("response_format unsupported")
        content = self.content or json.dumps(
            {
                "can_summarize": True,
                "task_description": "Browse a demo detail page.",
                "can_truncate": False,
                "cut_after_action_index": 0,
                "truncated_task_description": "",
                "truncated_candidates": [],
                "reason": "test",
            }
        )
        return _FakeResponse(content)


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class _FakeClient:
    def __init__(self, completions):
        self.chat = _FakeChat(completions)


class PostprocessTracesTests(TestCase):
    def _write_trace(self, root: Path) -> Path:
        trace_dir = root / "paths" / "path_0001"
        trace_dir.mkdir(parents=True, exist_ok=True)
        actions_payload = {
            "app_name": "DemoApp",
            "task_type": "auto_search",
            "collection_mode": "free_explore",
            "old_task_description": None,
            "task_description": "Open DemoApp, Step 1: click search; Step 2: click first result; Step 3: open details",
            "action_count": 4,
            "actions": [
                {"action_index": 1, "type": "click", "position_x": 1, "position_y": 1, "bounds": [0, 0, 2, 2]},
                {"action_index": 2, "type": "click", "position_x": 2, "position_y": 2, "bounds": [1, 1, 3, 3]},
                {"action_index": 3, "type": "click", "position_x": 3, "position_y": 3, "bounds": [2, 2, 4, 4]},
                {"action_index": 4, "type": "done", "status": "success"},
            ],
        }
        reacts = [
            {"action_index": 1, "reasoning": "open search", "function": {"name": "click", "parameters": {"target_element": "search"}}},
            {"action_index": 2, "reasoning": "open result", "function": {"name": "click", "parameters": {"target_element": "result"}}},
            {"action_index": 3, "reasoning": "open details", "function": {"name": "click", "parameters": {"target_element": "details"}}},
            {"action_index": 4, "reasoning": "done", "function": {"name": "done", "parameters": {"status": "success"}}},
        ]
        trace_dir.joinpath("actions.json").write_text(json.dumps(actions_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        trace_dir.joinpath("react.json").write_text(json.dumps(reacts, ensure_ascii=False, indent=2), encoding="utf-8")
        for index in range(1, 5):
            trace_dir.joinpath(f"{index}.jpg").write_bytes(f"image-{index}".encode("ascii"))
            trace_dir.joinpath(f"{index}.xml").write_text(f"<root index='{index}'/>", encoding="utf-8")
        return trace_dir

    def test_postprocess_summarizes_original_and_creates_truncated_path(self):
        tmpdir = make_workspace_tempdir("postprocess_traces")
        try:
            data_dir = tmpdir / "data"
            original_trace = self._write_trace(data_dir)

            decision = {
                "can_summarize": True, "task_description": "\u5728DemoApp\u4e2d browse details.",
                "can_truncate": True,
                "prefix_judgements": [
                    {"cut_after_action_index": 2, "can_describe": True, "task_description": "Open a search result."},
                    {"cut_after_action_index": 1, "can_describe": True, "task_description": "Open search."},
                ],
            }
            with mock.patch("auto_explore.cli.postprocess_traces._call_postprocess_model", return_value=decision):
                summary = run(
                    argparse.Namespace(
                        input_path=str(data_dir),
                        output_dir="",
                        model="",
                        base_url="",
                        api_key="",
                        summarize_tasks="on",
                        derive_truncated="on",
                        run_eval="off",
                        max_derived_per_trace=0,
                    )
                )

            self.assertEqual(summary["processed_trace_count"], 1)
            self.assertEqual(summary["summarized_count"], 1)
            self.assertEqual(summary["truncated_count"], 2)

            original_payload = json.loads(original_trace.joinpath("actions.json").read_text(encoding="utf-8"))
            self.assertEqual(
                original_payload["old_task_description"],
                "Open DemoApp, Step 1: click search; Step 2: click first result; Step 3: open details",
            )
            self.assertTrue(original_payload["task_description"].startswith("在DemoApp中"))

            derived_trace = data_dir / "postprocess" / "truncated" / "paths" / "path_0001"
            derived_payload = json.loads(derived_trace.joinpath("actions.json").read_text(encoding="utf-8"))
            derived_reacts = json.loads(derived_trace.joinpath("react.json").read_text(encoding="utf-8"))

            self.assertEqual(derived_payload["action_count"], 3)
            self.assertEqual([item["action_index"] for item in derived_payload["actions"]], [1, 2, 3])
            self.assertEqual(derived_payload["actions"][-1]["type"], "done")
            self.assertEqual([item["action_index"] for item in derived_reacts], [1, 2, 3])
            self.assertEqual(derived_trace.joinpath("3.jpg").read_bytes(), b"image-3")
            self.assertEqual(derived_trace.joinpath("3.xml").read_text(encoding="utf-8"), "<root index='3'/>")

            trace_meta = json.loads(derived_trace.joinpath("trace_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(trace_meta["status"], "derived_truncated")
            self.assertEqual(trace_meta["cut_after_action_index"], 2)

            shorter_trace = data_dir / "postprocess" / "truncated" / "paths" / "path_0002"
            shorter_payload = json.loads(shorter_trace.joinpath("actions.json").read_text(encoding="utf-8"))
            self.assertEqual(shorter_payload["action_count"], 2)
            self.assertEqual(shorter_payload["actions"][-1]["type"], "done")
            shorter_meta = json.loads(shorter_trace.joinpath("trace_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(shorter_meta["cut_after_action_index"], 1)
        finally:
            remove_workspace_tempdir(tmpdir)

    def test_postprocess_model_requests_json_response_and_disables_thinking(self):
        completions = _FakeCompletions()
        decision = _call_postprocess_model(
            client=_FakeClient(completions),
            model="Qwen3.5-35B-A3B",
            actions_payload={"app_name": "DemoApp", "task_description": "Open details", "actions": []},
            reacts=[],
            force_json_response=True,
            disable_thinking=True,
        )

        self.assertTrue(decision["can_summarize"])
        self.assertEqual(completions.calls[0]["response_format"], {"type": "json_object"})
        self.assertEqual(
            completions.calls[0]["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )

    def test_postprocess_model_retries_without_response_format_when_unsupported(self):
        completions = _FakeCompletions(reject_response_format=True)
        decision = _call_postprocess_model(
            client=_FakeClient(completions),
            model="Qwen3.5-35B-A3B",
            actions_payload={"app_name": "DemoApp", "task_description": "Open details", "actions": []},
            reacts=[],
            force_json_response=True,
            disable_thinking=False,
        )

        self.assertTrue(decision["can_summarize"])
        self.assertEqual(len(completions.calls), 2)
        self.assertIn("response_format", completions.calls[0])
        self.assertNotIn("response_format", completions.calls[1])
        self.assertNotIn("extra_body", completions.calls[1])

    def test_postprocess_model_accepts_multiple_truncated_candidates(self):
        completions = _FakeCompletions(
            content=json.dumps(
                {
                    "can_summarize": True,
                    "task_description": "Browse details.",
                    "can_truncate": True,
                    "cut_after_action_index": 3,
                    "truncated_task_description": "Browse result details.",
                    "truncated_candidates": [
                        {
                            "cut_after_action_index": 3,
                            "truncated_task_description": "Browse result details.",
                            "reason": "longest complete prefix",
                        },
                        {
                            "cut_after_action_index": 2,
                            "truncated_task_description": "Open a search result.",
                            "reason": "shorter complete prefix",
                        },
                    ],
                    "reason": "test",
                }
            )
        )

        decision = _call_postprocess_model(
            client=_FakeClient(completions),
            model="Qwen3.5-35B-A3B",
            actions_payload={"app_name": "DemoApp", "task_description": "Open details", "actions": []},
            reacts=[],
            force_json_response=True,
            disable_thinking=True,
        )

        self.assertEqual(len(decision["truncated_candidates"]), 2)

    def test_postprocess_model_accepts_prefix_judgements(self):
        completions = _FakeCompletions(
            content=json.dumps(
                {
                    "can_summarize": True,
                    "task_description": "Browse details.",
                    "can_truncate": True,
                    "prefix_judgements": [
                        {
                            "cut_after_action_index": 1,
                            "can_describe": True,
                            "task_description": "Open search.",
                            "reason": "complete entry action",
                        },
                        {
                            "cut_after_action_index": 2,
                            "can_describe": False,
                            "task_description": "",
                            "reason": "unfinished input",
                        },
                    ],
                    "reason": "test",
                }
            )
        )

        decision = _call_postprocess_model(
            client=_FakeClient(completions),
            model="Qwen3.5-35B-A3B",
            actions_payload={"app_name": "DemoApp", "task_description": "Open details", "actions": []},
            reacts=[],
            force_json_response=True,
            disable_thinking=True,
        )

        self.assertEqual(decision["prefix_judgements"][0]["task_description"], "Open search.")
