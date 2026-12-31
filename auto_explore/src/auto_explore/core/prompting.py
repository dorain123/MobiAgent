from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from string import Formatter
from typing import Any, Dict, List, Optional

from prompts.decider_qwen3_e2e import (
    DECIDER_CURRENT_STEP_PROMPT as AUTO_DECIDER_CURRENT_STEP_PROMPT,
    DECIDER_SYSTEM_PROMPT as AUTO_DECIDER_SYSTEM_PROMPT,
    DECIDER_USER_PROMPT as AUTO_DECIDER_USER_PROMPT,
)


PROMPT_ROOT = Path(__file__).resolve().parents[3] / "prompts"
EXPLORER_PROMPT_TEMPLATE = "explorer_auto_search.md"
_EXPLORER_TEMPLATE = ContextVar("auto_explore_prompt_template", default=None)
_EXPLORER_FIELDS = {"profile_text", "breadth", "already_explored_text", "refill_text", "depth",
                    "profile_coverage_text", "history_text", "repeat_guard_text"}


def validate_explorer_prompt_template(template: str) -> None:
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Explorer template must be non-empty text")
    fields = set()
    for _, field, spec, conversion in Formatter().parse(template):
        if field is not None:
            if field not in _EXPLORER_FIELDS or spec or conversion:
                raise ValueError("Unsupported Explorer template format field")
            fields.add(field)
    if fields != _EXPLORER_FIELDS:
        raise ValueError("Explorer template must preserve all dynamic collection context fields")


@contextmanager
def explorer_prompt_template(template=None):
    if template is not None:
        validate_explorer_prompt_template(template)
    token = _EXPLORER_TEMPLATE.set(template)
    try:
        yield
    finally:
        _EXPLORER_TEMPLATE.reset(token)


def _load_prompt_template(filename: str) -> str:
    return (PROMPT_ROOT / filename).read_text(encoding="utf-8").strip()


def format_action_history(action_history: List[Dict[str, Any]], max_items: int = 20) -> str:
    if not action_history:
        return "无"

    recent = action_history[-max_items:]
    lines = []
    for i, item in enumerate(recent, 1):
        task = str(item.get("source_task", "")).strip()
        action_type = str(item.get("type", "")).strip()
        detail_parts = []
        if action_type in {"input", "click_input"} and item.get("text"):
            detail_parts.append(f"text={item.get('text')}")
        if action_type == "swipe" and item.get("direction"):
            detail_parts.append(f"direction={item.get('direction')}")
        detail = f" ({', '.join(detail_parts)})" if detail_parts else ""
        lines.append(f"{i}. task={task or '-'} | action={action_type or '-'}{detail}")
    return "\n".join(lines)


def _format_already_explored(already_explored: Optional[List[str]]) -> str:
    if not already_explored:
        return ""
    items = "\n".join(f"- {task}" for task in already_explored)
    return f"\n已在当前页面完成探索的操作（请勿重复生成）:\n{items}\n"


def _format_refill_context(refill_context: Optional[Dict[str, Any]]) -> str:
    if not refill_context:
        return ""

    needed = int(refill_context.get("needed", 0) or 0)
    attempt = int(refill_context.get("attempt", 0) or 0)
    max_attempts = int(refill_context.get("max_attempts", 0) or 0)
    kept_tasks = [str(item).strip() for item in refill_context.get("kept_tasks", []) if str(item).strip()]
    removed_tasks = [str(item).strip() for item in refill_context.get("removed_tasks", []) if str(item).strip()]

    kept_text = "\n".join(f"- {task}" for task in kept_tasks) if kept_tasks else "- none"
    removed_text = "\n".join(f"- {task}" for task in removed_tasks) if removed_tasks else "- none"
    return f"""
Candidate refill mode:
- This is a replacement request, not the first candidate generation pass.
- Need up to {needed} new candidate(s). Refill attempt {attempt}/{max_attempts}.
- Do not paraphrase or slightly rewrite any task in the kept/excluded lists below.
- A replacement must use a clearly different visible target, screen region, or action type from kept/excluded tasks.
- If existing candidates already cover comment, shopping/product, topic/tag, share/more, full-screen, danmaku, like/favorite, and related-search areas, look for other visible entries such as author/profile, search, title/details, tabs/channels, list items, visible buttons, scrollable content, or safe navigation entries.
- Prefer diversity in profile_goal and action_kind over producing another candidate from the same area.
- If no genuinely different executable candidate is visible, return {{"candidates": []}} instead of repeating.

Kept candidates that must not be repeated:
{kept_text}

Filtered/explored candidates that must not be repeated:
{removed_text}
""".strip()


def _format_repeat_guard() -> str:
    return """
Additional hard constraints:
- Do not repeat a task that is already completed in the action history.
- Do not click a visible target/tab/button/list item whose same target was already clicked anywhere in the current action history, even if the wording is different.
- Do not repeat a task that is already listed as explored on the current page.
- If a navigation/tab/icon entry is already selected, or the target page is already reached, propose the next unexplored action on the current page instead of repeating the same navigation task.
- If the current page is already a discovery/hot-search/search-results/feed page, prefer opening visible topics, posts, comments, or search controls instead of switching to another bottom tab.
- Do not output a bottom navigation/tab switching task if it only returns to the page the user is already on.
- Treat a horizontal row of tags/tabs/channels/chips as mutually exclusive branches, not as a checklist.
- In one complete path, select at most one tag from the same visual row. Example: for "Home / Market / Me / Messages", if the path already selected "Market", do not propose switching to "Home", "Me", or "Messages" later in the same path.
- If multiple tag rows are visible, prefer the upper row before lower rows.
- After entering one tag branch, if the main content area contains visible posts, products, topics, comments, cards, or list items, prefer opening that content instead of switching to another tag in the same row.
- Only consider another tag row or other navigation entry when the current branch has no clear content to explore.
""".strip()


def _format_app_profile(app_profile: Optional[str]) -> str:
    if not app_profile or not app_profile.strip():
        return ""
    return f"""
App collection profile:
{app_profile.strip()}

Profile-guided collection rules:
- Prefer candidate actions that help collect the app's core functions and one-sentence task examples in the profile.
- Infer the best clickable target from the current screenshot/hierarchy: choose the visible clickable element most likely to advance a profile task, not a made-up or memorized target.
- When opening list content such as hot-search topics, posts, products, or comments, prefer role/index descriptions like "click the first fully visible hot-search topic" if the exact title is truncated or uncertain.
- Do not quote truncated text with ellipses as a click target; use only complete visible text, or describe the visible item's position and role.
- Avoid low-priority or prohibited behaviors described in the profile, especially final payment, account-security changes, and privacy-setting changes.
- Transitional actions are allowed when needed, such as closing popups, entering search, switching channels, or opening a visible core-function entry.
- Candidates must still be executable single-step actions visible or directly available on the current screen.
""".strip()


def _format_profile_coverage(app_profile_coverage: Optional[Dict[str, int]]) -> str:
    if not app_profile_coverage:
        return "无"
    return "\n".join(
        f"- {goal}: {count}"
        for goal, count in sorted(app_profile_coverage.items(), key=lambda item: (item[1], item[0]))
    )


def build_explorer_prompt(
    depth: int,
    breadth: int,
    hierarchy_text: str,
    action_history: List[Dict[str, Any]],
    already_explored: Optional[List[str]] = None,
    app_profile: Optional[str] = None,
    app_profile_coverage: Optional[Dict[str, int]] = None,
    refill_context: Optional[Dict[str, Any]] = None,
) -> str:
    """构建通用大模型的候选动作生成提示词。"""
    del hierarchy_text  # Explorer receives hierarchy-derived context through the captured screen and runtime filters.
    template = _EXPLORER_TEMPLATE.get()
    if template is None:
        template = _load_prompt_template(EXPLORER_PROMPT_TEMPLATE)
    return template.format(
        profile_text=_format_app_profile(app_profile),
        breadth=breadth,
        already_explored_text=_format_already_explored(already_explored),
        refill_text=_format_refill_context(refill_context),
        depth=depth,
        profile_coverage_text=_format_profile_coverage(app_profile_coverage),
        history_text=format_action_history(action_history),
        repeat_guard_text=_format_repeat_guard(),
    ).strip()


def _load_auto_decider_system_prompt() -> str:
    return AUTO_DECIDER_SYSTEM_PROMPT.strip()


def build_auto_decider_messages(task: str, history: List[str], screenshot_b64: str) -> List[Dict[str, Any]]:
    if history:
        history_str = "\n".join(f"{idx}. {h}" for idx, h in enumerate(history, 1))
    else:
        history_str = "(No history)"

    context_text = AUTO_DECIDER_USER_PROMPT.format(task=task, history=history_str)
    system_prompt = _load_auto_decider_system_prompt()
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": context_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"}},
                {"type": "text", "text": AUTO_DECIDER_CURRENT_STEP_PROMPT},
            ],
        },
    ]


def append_done_to_path(
    path_actions: List[Dict[str, Any]],
    path_reacts: List[Dict[str, Any]],
    path_task_description: str,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    actions_with_done = [dict(item) for item in path_actions]
    reacts_with_done = [dict(item) for item in path_reacts]

    actions_with_done.append({"type": "done", "status": "success"})
    done_react = {
        "reasoning": (
            f"当前任务为：{path_task_description}。"
            "该任务执行完成，任务结束。"
        ),
        "function": {"name": "done", "parameters": {"status": "success"}},
    }
    reacts_with_done.append(done_react)
    return actions_with_done, reacts_with_done


__all__ = [
    "AUTO_DECIDER_CURRENT_STEP_PROMPT",
    "AUTO_DECIDER_SYSTEM_PROMPT",
    "AUTO_DECIDER_USER_PROMPT",
    "EXPLORER_PROMPT_TEMPLATE",
    "PROMPT_ROOT",
    "_load_auto_decider_system_prompt",
    "_load_prompt_template",
    "append_done_to_path",
    "build_auto_decider_messages",
    "build_explorer_prompt",
    "format_action_history",
]
