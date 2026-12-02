import difflib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from auto_explore.adapters.device import convert_qwen3_coordinates_to_absolute, get_screenshot
from auto_explore.core import settings
from auto_explore.core.artifacts import (
    _persist_outputs_safe,
    _persist_step_output_safe,
    _compute_task_description,
    copy_step_artifacts_to_path,
    flush_artifact_tasks,
    save_hierarchy,
    save_named_hierarchy,
    save_named_raw_screenshot,
    save_raw_screenshot,
    submit_artifact_task,
    write_trace_meta,
)
from auto_explore.core.decider import (
    DeciderTargetMismatch,
    InputFailed,
    WaitActionSkip,
    _extract_click_target_text,
    _extract_search_or_edit_bounds,
    _extract_text_bounds_from_hierarchy_text,
    _task_requires_search_input,
    execute_decider_one_step,
)
from auto_explore.core.explorer import (
    ExplorerCache,
    ScreenStateCache,
    _capture_screen,
    _compute_adaptive_similarity_threshold,
    _deduplicate_candidates,
    call_explorer_model,
    get_hierarchy_text,
)
from auto_explore.core.fingerprints import (
    _detect_countdown,
    _hamming_distance_hex,
    _hierarchy_fingerprint,
    _normalize_hierarchy_text,
    _relaxed_verify,
    _simple_verify,
    _stable_text_fingerprint,
    _triple_verify,
    compute_fingerprints,
)
from auto_explore.core.navigation import (
    _find_dismissible_element,
    _get_current_screen_size,
    _is_app_in_foreground,
    navigate_back,
    perform_backtrack_action,
    replay_action_record,
    semantic_backtrack_action,
)
from auto_explore.core.prompting import append_done_to_path
from auto_explore.core.safety import find_sensitive_action_reason
from auto_explore.core.ui_collect import enqueue_ui_collect_if_new


def _build_explorer_trace(metrics, *, current_depth: int, stage: str, screenshot_started: float, screenshot_finished: float):
    return {
        "phase": "explorer",
        "current_depth": current_depth,
        "stage": stage,
        "T0": metrics.relative_time(screenshot_started),
        "T1": metrics.relative_time(screenshot_finished),
    }


_PROGRESS_STRONG = "strong_progress"
_PROGRESS_WEAK = "weak_progress"
_PROGRESS_NONE = "no_progress"
_PARTIAL_PATH_MIN_LENGTH = 3
_TASK_REPEAT_SIMILARITY_THRESHOLD = 0.8
_CANDIDATE_REFILL_MAX_ATTEMPTS = 3
_WEAK_PROGRESS_TASK_KEYWORDS = (
    "search",
    "搜索",
    "查找",
    "tab",
    "标签",
    "导航",
    "首页",
    "我的",
    "发现",
    "切换",
)


_NAVIGATION_REPEAT_KEYWORDS = (
    "nav",
    "navigation",
    "tab",
    "icon",
    "entry",
    "switch",
    "back",
    "\u5bfc\u822a",
    "\u5bfc\u822a\u680f",
    "\u6807\u7b7e",
    "\u56fe\u6807",
    "\u5165\u53e3",
    "\u5207\u6362",
    "\u8fd4\u56de",
)

_PROFILE_BLOCKED_KEYWORDS = (
    "发布",
    "发送",
    "发表评论",
    "提交评论",
    "确认转发",
    "立即转发",
    "私信",
    "点赞",
    "关注",
    "取关",
    "拉黑",
    "举报",
    "修改",
    "昵称",
    "头像",
    "简介",
    "隐私",
    "安全",
    "绑定手机",
    "充值",
    "会员",
    "购买",
    "打赏",
    "红包",
    "钱包",
    "支付",
    "付款",
    "收银台",
    "结算",
    "去结算",
    "下单",
    "下订单",
    "提交订单",
    "确认订单",
    "立即下单",
    "立即支付",
    "去支付",
    "确认支付",
    "预订并支付",
    "确认预订",
    "立即预订",
    "叫车",
    "呼叫",
    "打车",
    "发起导航",
    "开始导航",
    "购买保险",
    "开通",
    "充值",
    "pay",
    "payment",
    "checkout",
    "place order",
    "submit order",
    "confirm order",
    "book now",
    "reserve now",
    "confirm booking",
    "buy",
    "purchase",
    "follow",
    "like",
    "send",
    "post",
)

_POPUP_CANDIDATE_KEYWORDS = (
    "广告",
    "弹窗",
    "关闭",
    "跳过",
    "稍后再说",
    "我知道了",
    "close",
    "dismiss",
    "skip",
    "popup",
    "ad",
)

_TEXT_INPUT_INTENT_KEYWORDS = (
    "input",
    "type",
    "enter text",
    "text=",
    "输入",
    "并输入",
    "键入",
    "填写",
    "搜索词",
    "关键词",
)

_TAG_ROW_TASK_KEYWORDS = (
    "tag",
    "tab",
    "chip",
    "channel",
    "category",
    "filter",
    "section",
    "\u6807\u7b7e",
    "\u9891\u9053",
    "\u5206\u7c7b",
    "\u7b5b\u9009",
    "\u5207\u6362",
    "\u9009\u62e9",
    "\u70b9\u51fb",
)

_CONTENT_TASK_KEYWORDS = (
    "card",
    "item",
    "post",
    "topic",
    "comment",
    "product",
    "content",
    "\u5361\u7247",
    "\u6761\u76ee",
    "\u5e16\u5b50",
    "\u8bdd\u9898",
    "\u8bc4\u8bba",
    "\u5546\u54c1",
    "\u5185\u5bb9",
)

_ACTION_KIND_PRIORITY = {
    "transition": 0,
    "input": 1,
    "click_input": 1,
    "content_open": 2,
    "navigation": 3,
    "other": 4,
}


def _feature_enabled(runtime, flag_name: str, default: bool = True) -> bool:
    return bool(getattr(getattr(runtime, "features", None), flag_name, default))


def _record_metric(metrics, method_name: str, count: int = 1) -> None:
    method = getattr(metrics, method_name, None)
    if callable(method):
        method(count)


def _parse_structured_app_profile(app_profile_content: Optional[str]) -> Dict[str, Any]:
    content = str(app_profile_content or "")
    if not content:
        return {}
    marker = "Structured app profile (JSON):"
    start_at = content.find(marker)
    search_area = content[start_at + len(marker) :] if start_at >= 0 else content
    brace_index = search_area.find("{")
    if brace_index < 0:
        return {}
    decoder = json.JSONDecoder()
    try:
        payload, _ = decoder.raw_decode(search_area[brace_index:])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _profile_core_flow_order(app_profile_content: Optional[str]) -> Dict[str, int]:
    payload = _parse_structured_app_profile(app_profile_content)
    raw_flows = payload.get("core_flows", [])
    if not isinstance(raw_flows, list):
        return {}
    ordered: Dict[str, int] = {}
    for index, item in enumerate(raw_flows):
        if not isinstance(item, dict):
            continue
        flow_id = str(item.get("id", "")).strip()
        if flow_id and flow_id not in ordered:
            ordered[flow_id] = index
    return ordered


def _order_profile_priority_candidates(
    candidates: List[Dict[str, object]],
    *,
    app_profile_content: Optional[str],
    profile_goal_counts: Optional[Dict[str, int]],
    metrics=None,
) -> List[Dict[str, object]]:
    core_order = _profile_core_flow_order(app_profile_content)
    if not core_order or len(candidates) <= 1:
        return candidates

    counts = profile_goal_counts or {}

    def sort_key(indexed_item: Tuple[int, Dict[str, object]]) -> Tuple[int, int, int, int, int, int]:
        original_index, item = indexed_item
        profile_goal = str(item.get("profile_goal", "other") or "other").strip()
        action_kind = str(item.get("action_kind", "other") or "other").strip().lower()
        rank = int(item.get("rank", 999) or 999)
        profile_hit = profile_goal in core_order
        return (
            0 if profile_hit else 1,
            counts.get(profile_goal, 0) if profile_hit else 9999,
            core_order.get(profile_goal, 9999),
            _ACTION_KIND_PRIORITY.get(action_kind, _ACTION_KIND_PRIORITY["other"]),
            rank,
            original_index,
        )

    indexed = list(enumerate(candidates))
    ordered = [item for _index, item in sorted(indexed, key=sort_key)]
    if [id(item) for item in ordered] != [id(item) for item in candidates]:
        _record_metric(metrics, "record_profile_priority_reordered")
        logging.info("Profile priority ordering reordered %d candidate(s).", len(candidates))
    return ordered


def _task_text_similarity(left: str, right: str) -> float:
    left_text = _normalize_hierarchy_text(str(left or "")).lower()
    right_text = _normalize_hierarchy_text(str(right or "")).lower()
    if not left_text or not right_text:
        return 0.0
    return difflib.SequenceMatcher(None, left_text, right_text).ratio()


def _normalize_repeat_target(text: str) -> str:
    target = _normalize_hierarchy_text(str(text or "")).lower()
    for token in (
        "click",
        "tap",
        "open",
        "switchto",
        "switch",
        "select",
        "button",
        "tab",
        "bottom",
        "top",
        "navigation",
        "nav",
        "icon",
        "\u70b9\u51fb",
        "\u6253\u5f00",
        "\u8fdb\u5165",
        "\u5207\u6362\u5230",
        "\u5207\u6362\u81f3",
        "\u5207\u6362",
        "\u9009\u62e9",
        "\u5e95\u90e8",
        "\u9876\u90e8",
        "\u5bfc\u822a\u680f",
        "\u5bfc\u822a",
        "\u6807\u7b7e\u9875",
        "\u6807\u7b7e",
        "\u56fe\u6807",
        "\u5165\u53e3",
        "\u6309\u94ae",
        "\u9875\u9762",
        "\u9891\u9053",
        "\u680f",
        "\u7684",
    ):
        target = target.replace(token, "")
    return target.strip()


def _extract_repeat_target_key(task: str) -> str:
    task_text = str(task or "").strip()
    if not task_text:
        return ""

    quoted_target = _extract_click_target_text(task_text)
    if quoted_target:
        return _normalize_repeat_target(quoted_target)

    quote_match = re.search(r"[\"\u201c\u201d\u300c\u300d]([^\"\u201c\u201d\u300c\u300d]+)[\"\u201c\u201d\u300c\u300d]", task_text)
    if quote_match:
        return _normalize_repeat_target(quote_match.group(1))

    target_patterns = (
        r"(?:\u70b9\u51fb|\u6253\u5f00|\u8fdb\u5165|\u5207\u6362\u5230|\u5207\u6362\u81f3|\u5207\u6362|\u9009\u62e9)\s*([^,\uff0c\u3002.;\uff1b:\uff1a]+)",
        r"(?:click|tap|open|switch to|switch|select)\s+([^,\uff0c\u3002.;\uff1b:\uff1a]+)",
        r"([^,\uff0c\u3002.;\uff1b:\uff1a]+?)(?:tab|\u6807\u7b7e|\u5bfc\u822a|\u5165\u53e3|\u6309\u94ae|\u56fe\u6807)",
    )
    for pattern in target_patterns:
        match = re.search(pattern, task_text, flags=re.IGNORECASE)
        if match:
            key = _normalize_repeat_target(match.group(1))
            if key:
                return key
    return ""


def _navigation_task_is_repeated(task: str, previous_task: str) -> bool:
    task_target = _extract_repeat_target_key(task)
    previous_target = _extract_repeat_target_key(previous_task)
    if task_target and previous_target:
        target_similarity = difflib.SequenceMatcher(None, task_target, previous_target).ratio()
        if task_target != previous_target and target_similarity < 0.9:
            logging.info(
                "Navigation repeat filter: keep distinct targets '%s' vs '%s'.",
                task_target,
                previous_target,
            )
            return False
        return True
    return _task_text_similarity(task, previous_task) > _TASK_REPEAT_SIMILARITY_THRESHOLD


def _is_navigation_repeat_task(task: str) -> bool:
    task_text = str(task or "").strip()
    if not task_text:
        return False
    task_lower = task_text.lower()
    return any(keyword in task_text or keyword in task_lower for keyword in _NAVIGATION_REPEAT_KEYWORDS)


def _extract_path_level_repeat_history(path_actions: Optional[List[Dict[str, object]]]) -> List[str]:
    history: List[str] = []
    for item in path_actions or []:
        task = str(item.get("source_task", "")).strip()
        if task:
            history.append(task)
    return history


def _combined_already_explored_tasks(
    page_fp: str,
    visited_tasks: Dict[str, set],
    executed_tasks_by_page: Dict[str, set],
) -> List[str]:
    combined = set(visited_tasks.get(page_fp, set()))
    combined.update(executed_tasks_by_page.get(page_fp, set()))
    return sorted(combined)


def _parse_bounds(bounds_text: str) -> Optional[Tuple[int, int, int, int]]:
    match = re.search(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", str(bounds_text or ""))
    if not match:
        return None
    left, top, right, bottom = (int(item) for item in match.groups())
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _short_visible_label(text: str) -> str:
    label = re.sub(r"\s+", "", str(text or "")).strip()
    if not label:
        return ""
    if len(label) > 8:
        return ""
    if re.search(r"[\[\]{}<>]", label):
        return ""
    return label


def _extract_tag_candidates_from_xml(hierarchy_text: str) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    try:
        root = ET.fromstring(str(hierarchy_text or ""))
    except ET.ParseError:
        return []

    items: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for node in root.iter():
        attrs = node.attrib
        label = _short_visible_label(attrs.get("text") or attrs.get("content-desc") or "")
        if not label:
            continue
        bounds = _parse_bounds(attrs.get("bounds", ""))
        if bounds is None:
            continue
        class_name = str(attrs.get("class", "") or attrs.get("className", "")).lower()
        resource_id = str(attrs.get("resource-id", "") or attrs.get("resourceId", "")).lower()
        clickable = str(attrs.get("clickable", "")).lower() == "true"
        looks_interactive = (
            clickable
            or "textview" in class_name
            or "button" in class_name
            or "tab" in class_name
            or "chip" in class_name
            or "tab" in resource_id
            or "channel" in resource_id
            or "category" in resource_id
        )
        if looks_interactive:
            items.append((label, bounds))
    return items


def _tag_row_signature(labels: List[str], y_bucket: int) -> str:
    normalized = sorted({_normalize_repeat_target(label) for label in labels if _normalize_repeat_target(label)})
    return f"tagrow:{y_bucket}:{'|'.join(normalized)}"


def _extract_tag_rows(hierarchy_text: str) -> List[Dict[str, object]]:
    candidates = _extract_tag_candidates_from_xml(hierarchy_text)
    if not candidates:
        return []

    row_groups: List[List[Tuple[str, Tuple[int, int, int, int]]]] = []
    for label, bounds in sorted(candidates, key=lambda item: ((item[1][1] + item[1][3]) / 2, item[1][0])):
        center_y = (bounds[1] + bounds[3]) / 2
        for group in row_groups:
            group_y = sum((item[1][1] + item[1][3]) / 2 for item in group) / len(group)
            if abs(center_y - group_y) <= 28:
                group.append((label, bounds))
                break
        else:
            row_groups.append([(label, bounds)])

    rows: List[Dict[str, object]] = []
    for group in row_groups:
        unique_by_label: Dict[str, Tuple[int, int, int, int]] = {}
        for label, bounds in group:
            unique_by_label.setdefault(label, bounds)
        if len(unique_by_label) < 2:
            continue
        ordered = sorted(unique_by_label.items(), key=lambda item: item[1][0])
        labels = [label for label, _bounds in ordered]
        if len(labels) < 2:
            continue
        lefts = [bounds[0] for _label, bounds in ordered]
        rights = [bounds[2] for _label, bounds in ordered]
        row_width = max(rights) - min(lefts)
        if row_width < 120:
            continue
        y_bucket = int(round(sum((bounds[1] + bounds[3]) / 2 for _label, bounds in ordered) / len(ordered) / 28))
        rows.append(
            {
                "signature": _tag_row_signature(labels, y_bucket),
                "labels": labels,
                "normalized_labels": {_normalize_repeat_target(label): label for label in labels},
            }
        )
    return rows


def _task_looks_like_content_open(task: str) -> bool:
    task_text = str(task or "")
    task_lower = task_text.lower()
    return any(keyword in task_text or keyword in task_lower for keyword in _CONTENT_TASK_KEYWORDS)


def _task_looks_like_tag_switch(task: str) -> bool:
    task_text = str(task or "")
    task_lower = task_text.lower()
    return any(keyword in task_text or keyword in task_lower for keyword in _TAG_ROW_TASK_KEYWORDS)


def _get_tag_row_exclusive_skip_reason(
    *,
    task: str,
    hierarchy_text: str,
    path_level_repeat_history: List[str],
) -> Optional[str]:
    if _task_looks_like_content_open(task):
        return None
    task_target = _extract_repeat_target_key(task)
    if not task_target:
        return None

    rows = _extract_tag_rows(hierarchy_text)
    if not rows:
        return None

    for row in rows:
        normalized_labels = row["normalized_labels"]
        if not isinstance(normalized_labels, dict) or task_target not in normalized_labels:
            continue
        if not _task_looks_like_tag_switch(task):
            continue
        for previous_task in path_level_repeat_history:
            previous_target = _extract_repeat_target_key(previous_task)
            if not previous_target or previous_target == task_target:
                continue
            if previous_target in normalized_labels:
                return "path_tag_row_exclusive"
    return None


def _filter_tag_row_exclusive_candidates(
    candidates: List[Dict[str, object]],
    *,
    hierarchy_text: str,
    path_level_repeat_history: List[str],
) -> List[Dict[str, object]]:
    filtered: List[Dict[str, object]] = []
    for candidate in candidates:
        task = str(candidate.get("single_step_task", "")).strip()
        reason = _get_tag_row_exclusive_skip_reason(
            task=task,
            hierarchy_text=hierarchy_text,
            path_level_repeat_history=path_level_repeat_history,
        )
        if reason:
            logging.info("Candidate tag-row filter: skip mutually exclusive tag task '%s'.", task)
            continue
        filtered.append(candidate)
    return filtered


def _get_repeat_skip_reason(
    *,
    task: str,
    current_page_fp: str,
    executed_tasks_by_page: Dict[str, set],
    path_level_repeat_history: List[str],
) -> Optional[str]:
    for executed_task in executed_tasks_by_page.get(current_page_fp, set()):
        if _is_navigation_repeat_task(task) or _is_navigation_repeat_task(executed_task):
            if _navigation_task_is_repeated(task, executed_task):
                return "same_page"
            continue
        if _task_text_similarity(task, executed_task) > _TASK_REPEAT_SIMILARITY_THRESHOLD:
            return "same_page"

    if _is_navigation_repeat_task(task):
        for previous_task in path_level_repeat_history:
            if _navigation_task_is_repeated(task, previous_task):
                return "path_navigation"

    return None


def _filter_repeated_candidates(
    candidates: List[Dict[str, object]],
    *,
    current_page_fp: str,
    executed_tasks_by_page: Dict[str, set],
    path_level_repeat_history: List[str],
) -> List[Dict[str, object]]:
    filtered: List[Dict[str, object]] = []
    for candidate in candidates:
        task = str(candidate.get("single_step_task", "")).strip()
        if not task:
            filtered.append(candidate)
            continue
        repeat_reason = _get_repeat_skip_reason(
            task=task,
            current_page_fp=current_page_fp,
            executed_tasks_by_page=executed_tasks_by_page,
            path_level_repeat_history=path_level_repeat_history,
        )
        if repeat_reason == "same_page":
            logging.info("Candidate repeat filter: skip same-page repeated task '%s'.", task)
            continue
        if repeat_reason == "path_navigation":
            logging.info("Candidate repeat filter: skip repeated navigation task '%s'.", task)
            continue
        filtered.append(candidate)
    return filtered


def _candidate_visibility_reason(task: str, hierarchy_text: str) -> Optional[str]:
    task_text = str(task or "").strip()
    if not task_text:
        return None

    requires_text_input = any(keyword in task_text.lower() for keyword in _TEXT_INPUT_INTENT_KEYWORDS)
    search_input_task = requires_text_input and _task_requires_search_input(task_text)
    can_fallback_to_search_entry_click = (
        search_input_task
        and any(token in task_text.lower() for token in ("click", "tap", "点击"))
        and any(token in task_text.lower() or token in task_text for token in ("search", "搜索", "搜索框"))
    )
    if requires_text_input and not _extract_search_or_edit_bounds(hierarchy_text):
        if can_fallback_to_search_entry_click:
            return None
        return "candidate_not_visible: search/input control is not visible"

    target_text = _extract_click_target_text(task_text)
    if (
        target_text
        and not search_input_task
        and not _extract_text_bounds_from_hierarchy_text(hierarchy_text, target_text)
    ):
        logging.info(
            "Candidate target %r is not present in hierarchy; keeping it for Decider visual+hierarchy validation.",
            target_text,
        )

    lowered_task = task_text.lower()
    hierarchy_lower = str(hierarchy_text or "").lower()
    if ("\u8bbe\u7f6e" in task_text or "setting" in lowered_task) and not (
        "\u8bbe\u7f6e" in hierarchy_text or "setting" in hierarchy_lower or "gear" in hierarchy_lower
    ):
        return "candidate_not_visible: settings entry is not visible"

    if ("\u6d88\u606f\u6761\u76ee" in task_text or "message item" in lowered_task) and target_text is None:
        if not ("\u6d88\u606f" in hierarchy_text or "message" in hierarchy_lower):
            return "candidate_not_visible: message list is not visible"

    return None


def _filter_visible_candidates(
    candidates: List[Dict[str, object]],
    *,
    hierarchy_text: str,
    current_depth: int,
) -> List[Dict[str, object]]:
    filtered: List[Dict[str, object]] = []
    for candidate in candidates:
        task = str(candidate.get("single_step_task", "")).strip()
        reason = _candidate_visibility_reason(task, hierarchy_text)
        if reason:
            logging.warning(
                "\033[93m[Depth %d] Candidate skipped (%s): %s\033[0m",
                current_depth,
                reason,
                task,
            )
            continue
        filtered.append(candidate)
    return filtered


def _filter_profile_guided_candidates(
    candidates: List[Dict[str, object]],
    *,
    profile_goal_counts: Optional[Dict[str, int]] = None,
) -> List[Dict[str, object]]:
    filtered: List[Dict[str, object]] = []
    for candidate in candidates:
        task = str(candidate.get("single_step_task", "")).strip()
        action_kind = str(candidate.get("action_kind", "")).strip().lower()
        task_lower = task.lower()
        if action_kind == "safe_popup" or any(keyword in task or keyword in task_lower for keyword in _POPUP_CANDIDATE_KEYWORDS):
            logging.info("Profile filter: skip popup/ad candidate from normal candidates: %s", task)
            continue
        if any(keyword in task or keyword in task_lower for keyword in _PROFILE_BLOCKED_KEYWORDS):
            logging.info("Profile filter: skip blocked/risky candidate: %s", task)
            continue
        safety_reason = find_sensitive_action_reason(
            task,
            candidate.get("reason", ""),
            candidate.get("target_element", ""),
        )
        if safety_reason:
            logging.info("Profile filter: skip sensitive candidate (%s): %s", safety_reason, task)
            continue
        filtered.append(candidate)

    if profile_goal_counts:
        filtered.sort(
            key=lambda item: (
                profile_goal_counts.get(str(item.get("profile_goal", "other")) or "other", 0),
                int(item.get("rank", 999) or 999),
            )
        )
    return filtered


def _filter_sensitive_action_candidates(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    filtered: List[Dict[str, object]] = []
    for candidate in candidates:
        task = str(candidate.get("single_step_task", "")).strip()
        reason = find_sensitive_action_reason(
            task,
            candidate.get("reason", ""),
            candidate.get("target_element", ""),
        )
        if reason:
            logging.info("Sensitive guard: skip candidate (%s): %s", reason, task)
            continue
        filtered.append(candidate)
    return filtered


def _candidate_task_set(candidates: List[Dict[str, object]]) -> Set[str]:
    return {
        str(candidate.get("single_step_task", "")).strip()
        for candidate in candidates
        if str(candidate.get("single_step_task", "")).strip()
    }


def _filter_candidates_for_page(
    candidates: List[Dict[str, object]],
    *,
    runtime,
    app_profile_content: Optional[str],
    profile_goal_counts: Optional[Dict[str, int]],
    enable_sensitive_action_guard: bool,
    suppressed_no_progress_tasks: Set[str],
    already_explored_list: List[str],
    current_page_fp: str,
    executed_tasks_by_page: Dict[str, set],
    path_level_repeat_history: List[str],
    hierarchy_text: str,
    current_depth: int,
    metrics=None,
) -> Tuple[List[Dict[str, object]], Set[str]]:
    original_tasks = _candidate_task_set(candidates)
    filtered = list(candidates)
    if runtime.features.candidate_dedup:
        filtered = _deduplicate_candidates(filtered, already_explored=already_explored_list)
    if app_profile_content:
        filtered = _filter_profile_guided_candidates(filtered, profile_goal_counts=profile_goal_counts)
    if enable_sensitive_action_guard:
        filtered = _filter_sensitive_action_candidates(filtered)
    if suppressed_no_progress_tasks:
        filtered = [
            candidate
            for candidate in filtered
            if candidate.get("single_step_task", "") not in suppressed_no_progress_tasks
        ]
    if runtime.features.already_explored_filter:
        filtered = _filter_repeated_candidates(
            filtered,
            current_page_fp=current_page_fp,
            executed_tasks_by_page=executed_tasks_by_page,
            path_level_repeat_history=path_level_repeat_history,
        )
    filtered = _filter_tag_row_exclusive_candidates(
        filtered,
        hierarchy_text=hierarchy_text,
        path_level_repeat_history=path_level_repeat_history,
    )
    filtered = _filter_visible_candidates(
        filtered,
        hierarchy_text=hierarchy_text,
        current_depth=current_depth,
    )
    if _feature_enabled(runtime, "profile_priority_ordering") and app_profile_content:
        filtered = _order_profile_priority_candidates(
            filtered,
            app_profile_content=app_profile_content,
            profile_goal_counts=profile_goal_counts,
            metrics=metrics,
        )
    return filtered, original_tasks - _candidate_task_set(filtered)


def _refill_candidates_to_breadth(
    candidates: List[Dict[str, object]],
    *,
    breadth: int,
    explorer_client: OpenAI,
    explorer_model: str,
    screenshot_b64: str,
    hierarchy_text: str,
    current_depth: int,
    action_history: List[Dict[str, Any]],
    already_explored_list: List[str],
    app_profile_content: Optional[str],
    profile_goal_counts: Optional[Dict[str, int]],
    runtime,
    explorer_disable_thinking: bool,
    enable_sensitive_action_guard: bool,
    suppressed_no_progress_tasks: Set[str],
    current_page_fp: str,
    executed_tasks_by_page: Dict[str, set],
    path_level_repeat_history: List[str],
    stage: str,
) -> List[Dict[str, object]]:
    metrics = runtime.metrics
    filtered, removed_tasks = _filter_candidates_for_page(
        candidates,
        runtime=runtime,
        app_profile_content=app_profile_content,
        profile_goal_counts=profile_goal_counts,
        enable_sensitive_action_guard=enable_sensitive_action_guard,
        suppressed_no_progress_tasks=suppressed_no_progress_tasks,
        already_explored_list=already_explored_list,
        current_page_fp=current_page_fp,
        executed_tasks_by_page=executed_tasks_by_page,
        path_level_repeat_history=path_level_repeat_history,
        hierarchy_text=hierarchy_text,
        current_depth=current_depth,
        metrics=metrics,
    )
    blocked_tasks: Set[str] = set(removed_tasks)
    refill_attempt = 0
    while len(filtered) < breadth and refill_attempt < _CANDIDATE_REFILL_MAX_ATTEMPTS:
        refill_attempt += 1
        prompt_exclusions = sorted(set(already_explored_list) | blocked_tasks | _candidate_task_set(filtered))
        needed = breadth - len(filtered)
        refill_context = {
            "needed": needed,
            "attempt": refill_attempt,
            "max_attempts": _CANDIDATE_REFILL_MAX_ATTEMPTS,
            "kept_tasks": sorted(_candidate_task_set(filtered)),
            "removed_tasks": prompt_exclusions,
        }
        logging.info(
            "Candidate refill: kept %d/%d after filtering, requesting up to %d replacement candidate(s) (attempt %d/%d).",
            len(filtered),
            breadth,
            needed,
            refill_attempt,
            _CANDIDATE_REFILL_MAX_ATTEMPTS,
        )
        trace_now = metrics.now()
        try:
            new_candidates, _ = call_explorer_model(
                explorer_client,
                explorer_model,
                screenshot_b64,
                hierarchy_text,
                current_depth,
                max(breadth, needed),
                action_history,
                already_explored=prompt_exclusions,
                app_profile=app_profile_content,
                app_profile_coverage=profile_goal_counts,
                refill_context=refill_context,
                metrics=metrics,
                disable_thinking=explorer_disable_thinking,
                trace_meta=_build_explorer_trace(
                    metrics,
                    current_depth=current_depth,
                    stage=f"{stage}_refill_{refill_attempt}",
                    screenshot_started=trace_now,
                    screenshot_finished=trace_now,
                ),
            )
        except Exception as exc:
            logging.warning("Candidate refill failed at depth %d: %s", current_depth, exc)
            break

        before_count = len(filtered)
        combined = filtered + list(new_candidates)
        filtered, newly_removed = _filter_candidates_for_page(
            combined,
            runtime=runtime,
            app_profile_content=app_profile_content,
            profile_goal_counts=profile_goal_counts,
            enable_sensitive_action_guard=enable_sensitive_action_guard,
            suppressed_no_progress_tasks=suppressed_no_progress_tasks,
            already_explored_list=already_explored_list + sorted(blocked_tasks),
            current_page_fp=current_page_fp,
            executed_tasks_by_page=executed_tasks_by_page,
            path_level_repeat_history=path_level_repeat_history,
            hierarchy_text=hierarchy_text,
            current_depth=current_depth,
            metrics=metrics,
        )
        blocked_tasks.update(newly_removed)
        if len(filtered) <= before_count and not newly_removed:
            logging.info("Candidate refill made no progress at depth %d; stopping refill.", current_depth)
            break

    if len(filtered) > breadth:
        return filtered[:breadth]
    return filtered


def _current_screenshot_path(device_type: str) -> str:
    return "screenshot-Android.jpg" if device_type == "Android" else "screenshot-Harmony.jpg"


def _sequence_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(
        None,
        _normalize_hierarchy_text(a),
        _normalize_hierarchy_text(b),
    ).ratio()


def _extract_ui_state_markers(hierarchy_text: str) -> Dict[str, set]:
    markers = {
        "selected": set(),
        "focused": set(),
        "editable_texts": set(),
        "hint_texts": set(),
    }
    if not hierarchy_text:
        return markers

    def _marker(text: str, desc: str, res_id: str, cls: str) -> str:
        for value in (text, desc, res_id, cls):
            if value:
                return str(value).strip()
        return ""

    def _process_attrs(attrs: Dict[str, object]) -> None:
        text = str(attrs.get("text", "") or attrs.get("content", "")).strip()
        desc = str(attrs.get("content-desc", "") or attrs.get("contentDescription", "")).strip()
        res_id = str(attrs.get("resource-id", "") or attrs.get("id", "")).strip()
        cls = str(attrs.get("class", "") or attrs.get("className", "")).strip()
        hint = str(attrs.get("hint", "") or attrs.get("placeholder", "")).strip()
        marker = _marker(text, desc, res_id, cls)
        selected = str(attrs.get("selected", "false")).lower() in {"true", "1"}
        focused = str(attrs.get("focused", "false")).lower() in {"true", "1"}
        clickable = str(attrs.get("clickable", "false")).lower() in {"true", "1"}
        editable = (
            str(attrs.get("editable", "false")).lower() in {"true", "1"}
            or "edittext" in cls.lower()
            or "search" in res_id.lower()
        )
        if selected and marker:
            markers["selected"].add(marker)
        if focused and marker:
            markers["focused"].add(marker)
        if editable or (clickable and ("search" in marker.lower() or "搜索" in marker)):
            if text:
                markers["editable_texts"].add(text)
            if hint:
                markers["hint_texts"].add(hint)

    if hierarchy_text.lstrip().startswith("<"):
        try:
            root = ET.fromstring(hierarchy_text)
        except Exception:
            return markers
        for node in root.iter():
            _process_attrs(node.attrib)
        return markers

    try:
        payload = json.loads(hierarchy_text)
    except Exception:
        return markers

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else node
            if isinstance(attrs, dict):
                _process_attrs(attrs)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    return markers


def _is_weak_progress_task(task: str, action_type: str) -> bool:
    if action_type in {"input", "click_input"}:
        return True
    task_lower = task.lower()
    return any(keyword in task or keyword in task_lower for keyword in _WEAK_PROGRESS_TASK_KEYWORDS)


def _states_equivalent(
    pre_hierarchy_text: str,
    pre_struct_fp: str,
    pre_dhash: str,
    post_hierarchy_text: str,
    post_struct_fp: str,
    post_dhash: str,
) -> bool:
    if _simple_verify(pre_hierarchy_text, post_hierarchy_text):
        return True
    if pre_struct_fp and post_struct_fp and pre_struct_fp == post_struct_fp:
        if pre_dhash and post_dhash:
            return _hamming_distance_hex(pre_dhash, post_dhash) <= 3
        return True
    if pre_dhash and post_dhash:
        return _hamming_distance_hex(pre_dhash, post_dhash) <= 3
    return False


def _classify_progress(
    *,
    task: str,
    action_record: Dict[str, object],
    pre_hierarchy_text: str,
    post_hierarchy_text: str,
    pre_struct_fp: str,
    post_struct_fp: str,
    pre_dhash: str,
    post_dhash: str,
    adaptive_threshold: float,
) -> Tuple[str, Dict[str, object]]:
    similarity = _sequence_similarity(pre_hierarchy_text, post_hierarchy_text)
    stable_text_changed = _stable_text_fingerprint(pre_hierarchy_text) != _stable_text_fingerprint(post_hierarchy_text)
    struct_changed = pre_struct_fp != post_struct_fp
    dhash_distance = _hamming_distance_hex(pre_dhash, post_dhash) if pre_dhash and post_dhash else 0
    pre_markers = _extract_ui_state_markers(pre_hierarchy_text)
    post_markers = _extract_ui_state_markers(post_hierarchy_text)
    selected_changed = pre_markers["selected"] != post_markers["selected"]
    focused_changed = pre_markers["focused"] != post_markers["focused"]
    editable_text_changed = pre_markers["editable_texts"] != post_markers["editable_texts"]
    hint_changed = pre_markers["hint_texts"] != post_markers["hint_texts"]
    action_type = str(action_record.get("type", "")).lower()

    details = {
        "similarity": similarity,
        "adaptive_threshold": adaptive_threshold,
        "stable_text_changed": stable_text_changed,
        "struct_changed": struct_changed,
        "dhash_distance": dhash_distance,
        "selected_changed": selected_changed,
        "focused_changed": focused_changed,
        "editable_text_changed": editable_text_changed,
        "hint_changed": hint_changed,
    }

    if similarity < adaptive_threshold or stable_text_changed or (struct_changed and dhash_distance > 3):
        return _PROGRESS_STRONG, details

    weak_signal = selected_changed or focused_changed or editable_text_changed or hint_changed
    if weak_signal and _is_weak_progress_task(task, action_type):
        return _PROGRESS_WEAK, details

    return _PROGRESS_NONE, details


def _save_partial_trace(
    *,
    reason: str,
    app_name: str,
    device,
    device_type: str,
    partial_paths_dir: str,
    partial_path_counter: List[int],
    steps_dir: str,
    actions: List[Dict[str, object]],
    reacts: List[Dict[str, object]],
    terminal_depth: int,
    runtime,
    collection_mode: str = "free_explore",
    app_profile_path: Optional[str] = None,
) -> None:
    if len(actions) < _PARTIAL_PATH_MIN_LENGTH:
        return

    partial_path_counter[0] += 1
    trace_id = partial_path_counter[0]
    trace_dir = os.path.join(partial_paths_dir, f"path_{trace_id:04d}")
    metrics = runtime.metrics
    step_indices = [item.get("action_index") for item in actions if item.get("action_index")]
    copy_step_artifacts_to_path(steps_dir, trace_dir, step_indices, metrics=metrics)

    try:
        get_screenshot(device, device_type)
        save_named_raw_screenshot(trace_dir, "terminal.jpg", device_type, metrics=metrics)
        save_named_hierarchy(
            device,
            device_type,
            trace_dir,
            "terminal",
            async_enabled=runtime.features.async_artifact_io,
            metrics=metrics,
        )
    except Exception as exc:
        logging.warning("Failed to save partial terminal artifacts for %s: %s", trace_dir, exc)

    if runtime.features.async_artifact_io:
        submit_artifact_task(
            _persist_outputs_safe,
            trace_dir,
            app_name,
            list(actions),
            list(reacts),
            metrics,
            collection_mode,
            app_profile_path,
        )
    else:
        _persist_outputs_safe(
            trace_dir,
            app_name,
            list(actions),
            list(reacts),
            metrics,
            collection_mode,
            app_profile_path,
        )

    write_trace_meta(
        trace_dir,
        {
            "status": "partial",
            "saved_reason": reason,
            "path_length": len(actions),
            "terminal_depth": terminal_depth,
            "collection_mode": collection_mode,
            "app_profile_path": app_profile_path,
        },
        metrics=metrics,
    )
    if hasattr(metrics, "record_saved_trace"):
        metrics.record_saved_trace("partial")


def _safe_start_app(device, app_name: str) -> bool:
    try:
        device.start_app(app_name)
        return True
    except Exception as exc:
        logging.error("Failed to start app during recovery: %s", exc)
        return False


def _discard_uncommitted_step(step_output_dir: str, step_counter: List[int]) -> None:
    flush_artifact_tasks(timeout=5.0)
    try:
        shutil.rmtree(step_output_dir)
    except FileNotFoundError:
        pass
    except Exception as exc:
        logging.warning("Failed to remove unchanged step dir %s: %s", step_output_dir, exc)
    step_counter[0] = max(0, step_counter[0] - 1)


def _try_back_to_target_app(device, device_type: str, app_name: str, *, attempts: int = 2) -> str:
    latest_hierarchy = get_hierarchy_text(device)
    if _is_app_in_foreground(device, device_type, app_name, latest_hierarchy):
        return latest_hierarchy

    for attempt in range(attempts):
        logging.warning(
            "\033[93mForeground is not target app; pressing Back before restart (attempt %d/%d).\033[0m",
            attempt + 1,
            attempts,
        )
        navigate_back(device, device_type)
        time.sleep(settings.DEVICE_WAIT_TIME)
        latest_hierarchy = get_hierarchy_text(device)
        if _is_app_in_foreground(device, device_type, app_name, latest_hierarchy):
            return latest_hierarchy
    return latest_hierarchy


def explore_dfs(
    *,
    app_name: str,
    depth_limit: int,
    breadth: int,
    current_depth: int,
    decider_client: OpenAI,
    decider_model: str,
    explorer_client: OpenAI,
    explorer_model: str,
    device,
    device_type: str,
    use_qwen3: bool,
    allow_hierarchy_text_decider: bool,
    data_dir: str,
    actions: List[Dict[str, object]],
    reacts: List[Dict[str, object]],
    step_counter: List[int],
    path_counter: List[int],
    partial_path_counter: List[int],
    page_counter: List[int],
    steps_dir: str,
    paths_dir: str,
    partial_paths_dir: str,
    enable_ui_semantic_collect: bool,
    ui_pages_dir: str,
    page_registry: Dict[str, Dict[str, object]],
    collect_queue: Optional["queue.Queue[Dict[str, object]]"],
    queue_lock: Optional[threading.Lock],
    index_lock: Optional[threading.Lock],
    index_path: Optional[str],
    ui_collect_async: bool,
    ui_collect_queue_size: int,
    runtime,
    path_actions: Optional[List[Dict[str, object]]] = None,
    path_reacts: Optional[List[Dict[str, object]]] = None,
    visited_tasks: Optional[Dict[str, set]] = None,
    executed_tasks_by_page: Optional[Dict[str, set]] = None,
    profile_goal_counts: Optional[Dict[str, int]] = None,
    explorer_cache: Optional["ExplorerCache"] = None,
    screen_cache: Optional["ScreenStateCache"] = None,
    popup_dismiss_max_attempts: int = 2,
    explorer_disable_thinking: bool = False,
    collection_mode: str = "free_explore",
    app_profile_path: Optional[str] = None,
    app_profile_content: Optional[str] = None,
    enable_sensitive_action_guard: bool = False,
    collect_number: int = 0,
) -> None:
    """DFS exploration that executes ranked candidates and backtracks afterward."""
    if collect_number > 0 and path_counter[0] >= collect_number:
        logging.info(
            "Collect number limit reached before depth %d: %d/%d complete paths.",
            current_depth,
            path_counter[0],
            collect_number,
        )
        return
    if current_depth >= depth_limit:
        return

    metrics = runtime.metrics
    capture_started = metrics.now()
    screenshot_b64, hierarchy_text = _capture_screen(device, device_type, screen_cache)
    capture_finished = metrics.now()

    do_collect = (
        enable_ui_semantic_collect
        and collect_queue is not None
        and queue_lock is not None
        and index_lock is not None
        and bool(index_path)
    )

    if do_collect:
        assert collect_queue is not None and queue_lock is not None and index_lock is not None and index_path
        enqueue_ui_collect_if_new(
            app_name=app_name,
            device_type=device_type,
            current_depth=current_depth,
            hierarchy_text=hierarchy_text,
            ui_pages_dir=ui_pages_dir,
            page_registry=page_registry,
            page_counter=page_counter,
            collect_queue=collect_queue,
            queue_lock=queue_lock,
            index_lock=index_lock,
            index_path=index_path,
            ui_collect_queue_size=ui_collect_queue_size,
        )

    if runtime.features.popup_auto_dismiss:
        for rule_attempt in range(popup_dismiss_max_attempts):
            dismiss_bounds = _find_dismissible_element(hierarchy_text)
            if dismiss_bounds is None:
                break
            x = (dismiss_bounds[0] + dismiss_bounds[2]) // 2
            y = (dismiss_bounds[1] + dismiss_bounds[3]) // 2
            device.click(x, y)
            time.sleep(settings.DEVICE_WAIT_TIME)
            capture_started = metrics.now()
            screenshot_b64, hierarchy_text = _capture_screen(device, device_type, screen_cache)
            capture_finished = metrics.now()
            logging.info("\033[93m[RuleDismiss] clicked (%d,%d) attempt %d\033[0m", x, y, rule_attempt + 1)

    action_history = list(path_actions) if path_actions else list(actions)
    if visited_tasks is None:
        visited_tasks = {}
    if executed_tasks_by_page is None:
        executed_tasks_by_page = {}
    if profile_goal_counts is None:
        profile_goal_counts = {}
    no_progress_task_counts: Dict[str, int] = {}
    suppressed_no_progress_tasks: set[str] = set()
    path_level_repeat_history = _extract_path_level_repeat_history(path_actions)

    current_page_fp, struct_fp, _ = compute_fingerprints(
        hierarchy_text,
        concurrent_mode=runtime.features.concurrent_fingerprint,
    )
    if runtime.features.already_explored_filter:
        already_explored_list = _combined_already_explored_tasks(
            current_page_fp,
            visited_tasks,
            executed_tasks_by_page,
        )
    else:
        already_explored_list = []

    cached_candidates = None
    profile_guided_cacheable = not app_profile_content or not profile_goal_counts
    if explorer_cache is not None and runtime.features.explorer_cache and profile_guided_cacheable:
        cached_candidates = explorer_cache.get(struct_fp, current_depth, breadth, already_explored_list)

    popup_info: Optional[Dict[str, object]] = None
    if cached_candidates is not None:
        if runtime.features.already_explored_filter:
            candidates = [
                candidate
                for candidate in cached_candidates
                if candidate.get("single_step_task", "") not in set(already_explored_list)
            ]
        else:
            candidates = list(cached_candidates)
        logging.info(f"Depth={current_depth}, Explorer cache hit, {len(candidates)} candidates after filter")
    else:
        try:
            candidates, popup_info = call_explorer_model(
                explorer_client,
                explorer_model,
                screenshot_b64,
                hierarchy_text,
                current_depth,
                breadth,
                action_history,
                already_explored=already_explored_list,
                app_profile=app_profile_content,
                app_profile_coverage=profile_goal_counts,
                metrics=metrics,
                disable_thinking=explorer_disable_thinking,
                trace_meta=_build_explorer_trace(
                    metrics,
                    current_depth=current_depth,
                    stage="initial",
                    screenshot_started=capture_started,
                    screenshot_finished=capture_finished,
                ),
            )
        except Exception as exc:
            reason = "explorer_empty" if "No valid candidates returned" in str(exc) else "branch_failure"
            logging.error("Explorer failed at depth %d: %s", current_depth, exc)
            _save_partial_trace(
                reason=reason,
                app_name=app_name,
                device=device,
                device_type=device_type,
                partial_paths_dir=partial_paths_dir,
                partial_path_counter=partial_path_counter,
                steps_dir=steps_dir,
                actions=list(path_actions) if path_actions else [],
                reacts=list(path_reacts) if path_reacts else [],
                terminal_depth=current_depth,
                runtime=runtime,
                collection_mode=collection_mode,
                app_profile_path=app_profile_path,
            )
            return
        if explorer_cache is not None and runtime.features.explorer_cache and profile_guided_cacheable:
            explorer_cache.put(struct_fp, current_depth, breadth, already_explored_list, candidates)

    if suppressed_no_progress_tasks:
        candidates = [
            candidate
            for candidate in candidates
            if candidate.get("single_step_task", "") not in suppressed_no_progress_tasks
        ]

    if runtime.features.popup_auto_dismiss:
        for popup_attempt in range(popup_dismiss_max_attempts):
            if not (popup_info and popup_info.get("detected")):
                break
            close_pt = popup_info.get("close_point")
            if close_pt:
                size = _get_current_screen_size(device_type)
                if size:
                    img_w, img_h = size
                    abs_pt = (
                        convert_qwen3_coordinates_to_absolute(close_pt, img_w, img_h, is_bbox=False)
                        if use_qwen3
                        else close_pt
                    )
                    device.click(int(abs_pt[0]), int(abs_pt[1]))
                    logging.info(
                        f"\033[93m[PopupDismiss] clicked close at {abs_pt} (attempt {popup_attempt + 1})\033[0m"
                    )
                else:
                    navigate_back(device, device_type)
                    logging.info(
                        f"\033[93m[PopupDismiss] no screen size, pressed back (attempt {popup_attempt + 1})\033[0m"
                    )
            else:
                h1 = hierarchy_text
                time.sleep(1.0)
                if screen_cache is not None:
                    _, h2 = screen_cache.capture(device, device_type, force=True)
                else:
                    h2 = get_hierarchy_text(device)
                remaining = _detect_countdown(h1, h2)
                if remaining is not None:
                    logging.info(
                        "\033[93m[PopupDismiss] Countdown ad detected, waiting %ds... (attempt %d)\033[0m",
                        remaining,
                        popup_attempt + 1,
                    )
                    time.sleep(remaining + 0.5)
                else:
                    navigate_back(device, device_type)
                    logging.info(
                        f"\033[93m[PopupDismiss] no close_point, no countdown -> pressed back (attempt {popup_attempt + 1})\033[0m"
                    )
            time.sleep(settings.DEVICE_WAIT_TIME)
            capture_started = metrics.now()
            screenshot_b64, hierarchy_text = _capture_screen(device, device_type, screen_cache)
            capture_finished = metrics.now()
            try:
                candidates, popup_info = call_explorer_model(
                    explorer_client,
                    explorer_model,
                    screenshot_b64,
                    hierarchy_text,
                    current_depth,
                    breadth,
                    action_history,
                    already_explored=already_explored_list,
                    app_profile=app_profile_content,
                    app_profile_coverage=profile_goal_counts,
                    metrics=metrics,
                    disable_thinking=explorer_disable_thinking,
                    trace_meta=_build_explorer_trace(
                        metrics,
                        current_depth=current_depth,
                        stage="popup_redetect",
                        screenshot_started=capture_started,
                        screenshot_finished=capture_finished,
                    ),
                )
            except Exception as exc:
                reason = "explorer_empty" if "No valid candidates returned" in str(exc) else "branch_failure"
                logging.error("Explorer popup redetect failed at depth %d: %s", current_depth, exc)
                _save_partial_trace(
                    reason=reason,
                    app_name=app_name,
                    device=device,
                    device_type=device_type,
                    partial_paths_dir=partial_paths_dir,
                    partial_path_counter=partial_path_counter,
                    steps_dir=steps_dir,
                    actions=list(path_actions) if path_actions else [],
                    reacts=list(path_reacts) if path_reacts else [],
                    terminal_depth=current_depth,
                    runtime=runtime,
                    collection_mode=collection_mode,
                    app_profile_path=app_profile_path,
                )
                return

    candidates = _refill_candidates_to_breadth(
        candidates,
        breadth=breadth,
        explorer_client=explorer_client,
        explorer_model=explorer_model,
        screenshot_b64=screenshot_b64,
        hierarchy_text=hierarchy_text,
        current_depth=current_depth,
        action_history=action_history,
        already_explored_list=already_explored_list,
        app_profile_content=app_profile_content,
        profile_goal_counts=profile_goal_counts,
        runtime=runtime,
        explorer_disable_thinking=explorer_disable_thinking,
        enable_sensitive_action_guard=enable_sensitive_action_guard,
        suppressed_no_progress_tasks=suppressed_no_progress_tasks,
        current_page_fp=current_page_fp,
        executed_tasks_by_page=executed_tasks_by_page,
        path_level_repeat_history=path_level_repeat_history,
        stage="initial",
    )
    if not candidates:
        _save_partial_trace(
            reason="candidate_not_visible",
            app_name=app_name,
            device=device,
            device_type=device_type,
            partial_paths_dir=partial_paths_dir,
            partial_path_counter=partial_path_counter,
            steps_dir=steps_dir,
            actions=list(path_actions) if path_actions else [],
            reacts=list(path_reacts) if path_reacts else [],
            terminal_depth=current_depth,
            runtime=runtime,
            collection_mode=collection_mode,
            app_profile_path=app_profile_path,
        )
        return
    base_hierarchy_text = hierarchy_text

    logging.info(f"Depth={current_depth}, got {len(candidates)} candidates")
    for candidate in candidates:
        logging.info(
            "\033[96m[Depth %d] candidate rank=%s task=%s reason=%s\033[0m",
            current_depth,
            candidate.get("rank"),
            candidate.get("single_step_task"),
            candidate.get("reason"),
        )

    cand_idx = 0
    unchanged_retry_attempts: Dict[str, int] = {}
    while cand_idx < len(candidates):
        if collect_number > 0 and path_counter[0] >= collect_number:
            logging.info(
                "Collect number limit reached at depth %d: %d/%d complete paths.",
                current_depth,
                path_counter[0],
                collect_number,
            )
            return
        if cand_idx > 0:
            current_hierarchy_text = get_hierarchy_text(device)
            similarity = difflib.SequenceMatcher(
                None,
                _normalize_hierarchy_text(base_hierarchy_text),
                _normalize_hierarchy_text(current_hierarchy_text),
            ).ratio()
            page_change_threshold = _compute_adaptive_similarity_threshold(base_hierarchy_text)
            if similarity < page_change_threshold:
                remaining = max(breadth - cand_idx, 0)
                if remaining == 0:
                    break
                logging.info(
                    "\033[93mPage changed (similarity=%.3f < threshold=%.3f). Regenerating %d candidates.\033[0m",
                    similarity,
                    page_change_threshold,
                    remaining,
                )
                capture_started = metrics.now()
                screenshot_b64 = get_screenshot(device, device_type)
                capture_finished = metrics.now()
                base_hierarchy_text = current_hierarchy_text
                if do_collect:
                    assert collect_queue is not None and queue_lock is not None and index_lock is not None and index_path
                    enqueue_ui_collect_if_new(
                        app_name=app_name,
                        device_type=device_type,
                        current_depth=current_depth,
                        hierarchy_text=current_hierarchy_text,
                        ui_pages_dir=ui_pages_dir,
                        page_registry=page_registry,
                        page_counter=page_counter,
                        collect_queue=collect_queue,
                        queue_lock=queue_lock,
                        index_lock=index_lock,
                        index_path=index_path,
                        ui_collect_queue_size=ui_collect_queue_size,
                    )
                new_page_fp = _hierarchy_fingerprint(base_hierarchy_text)
                current_page_fp = new_page_fp
                if runtime.features.already_explored_filter:
                    new_already_explored = _combined_already_explored_tasks(
                        new_page_fp,
                        visited_tasks,
                        executed_tasks_by_page,
                    )
                else:
                    new_already_explored = []
                no_progress_task_counts = {}
                suppressed_no_progress_tasks = set()
                unchanged_retry_attempts = {}
                try:
                    new_candidates, _ = call_explorer_model(
                        explorer_client,
                        explorer_model,
                        screenshot_b64,
                        base_hierarchy_text,
                        current_depth,
                        remaining,
                        list(path_actions) if path_actions else list(actions),
                        already_explored=new_already_explored,
                        app_profile=app_profile_content,
                        app_profile_coverage=profile_goal_counts,
                        metrics=metrics,
                        disable_thinking=explorer_disable_thinking,
                        trace_meta=_build_explorer_trace(
                            metrics,
                            current_depth=current_depth,
                            stage="regenerate",
                            screenshot_started=capture_started,
                            screenshot_finished=capture_finished,
                        ),
                    )
                except Exception as exc:
                    reason = "explorer_empty" if "No valid candidates returned" in str(exc) else "branch_failure"
                    logging.error("Explorer regenerate failed at depth %d: %s", current_depth, exc)
                    _save_partial_trace(
                        reason=reason,
                        app_name=app_name,
                        device=device,
                        device_type=device_type,
                        partial_paths_dir=partial_paths_dir,
                        partial_path_counter=partial_path_counter,
                        steps_dir=steps_dir,
                        actions=list(path_actions) if path_actions else list(actions),
                        reacts=list(path_reacts) if path_reacts else list(reacts),
                        terminal_depth=current_depth,
                        runtime=runtime,
                        collection_mode=collection_mode,
                        app_profile_path=app_profile_path,
                    )
                    break
                new_candidates = _refill_candidates_to_breadth(
                    new_candidates,
                    breadth=remaining,
                    explorer_client=explorer_client,
                    explorer_model=explorer_model,
                    screenshot_b64=screenshot_b64,
                    hierarchy_text=base_hierarchy_text,
                    current_depth=current_depth,
                    action_history=list(path_actions) if path_actions else list(actions),
                    already_explored_list=new_already_explored,
                    app_profile_content=app_profile_content,
                    profile_goal_counts=profile_goal_counts,
                    runtime=runtime,
                    explorer_disable_thinking=explorer_disable_thinking,
                    enable_sensitive_action_guard=enable_sensitive_action_guard,
                    suppressed_no_progress_tasks=suppressed_no_progress_tasks,
                    current_page_fp=current_page_fp,
                    executed_tasks_by_page=executed_tasks_by_page,
                    path_level_repeat_history=path_level_repeat_history,
                    stage="regenerate",
                )
                if not new_candidates:
                    _save_partial_trace(
                        reason="candidate_not_visible",
                        app_name=app_name,
                        device=device,
                        device_type=device_type,
                        partial_paths_dir=partial_paths_dir,
                        partial_path_counter=partial_path_counter,
                        steps_dir=steps_dir,
                        actions=list(path_actions) if path_actions else list(actions),
                        reacts=list(path_reacts) if path_reacts else list(reacts),
                        terminal_depth=current_depth,
                        runtime=runtime,
                        collection_mode=collection_mode,
                        app_profile_path=app_profile_path,
                    )
                    return
                candidates = candidates[:cand_idx] + new_candidates

        candidate = candidates[cand_idx]
        task = candidate["single_step_task"]

        current_path_actions = list(path_actions) if path_actions else []
        current_path_reacts = list(path_reacts) if path_reacts else []
        if runtime.features.already_explored_filter:
            repeat_reason = _get_repeat_skip_reason(
                task=task,
                current_page_fp=current_page_fp,
                executed_tasks_by_page=executed_tasks_by_page,
                path_level_repeat_history=_extract_path_level_repeat_history(current_path_actions),
            )
            if repeat_reason == "same_page":
                logging.warning("[Depth %d] Candidate skipped as repeated same-page task: %s", current_depth, task)
                cand_idx += 1
                if cand_idx >= len(candidates):
                    _save_partial_trace(
                        reason="explorer_empty",
                        app_name=app_name,
                        device=device,
                        device_type=device_type,
                        partial_paths_dir=partial_paths_dir,
                        partial_path_counter=partial_path_counter,
                        steps_dir=steps_dir,
                        actions=current_path_actions,
                        reacts=current_path_reacts,
                        terminal_depth=current_depth,
                        runtime=runtime,
                        collection_mode=collection_mode,
                        app_profile_path=app_profile_path,
                    )
                    return
                continue
            if repeat_reason == "path_navigation":
                logging.warning("[Depth %d] Candidate skipped as repeated navigation task: %s", current_depth, task)
                cand_idx += 1
                if cand_idx >= len(candidates):
                    _save_partial_trace(
                        reason="explorer_empty",
                        app_name=app_name,
                        device=device,
                        device_type=device_type,
                        partial_paths_dir=partial_paths_dir,
                        partial_path_counter=partial_path_counter,
                        steps_dir=steps_dir,
                        actions=current_path_actions,
                        reacts=current_path_reacts,
                        terminal_depth=current_depth,
                        runtime=runtime,
                        collection_mode=collection_mode,
                        app_profile_path=app_profile_path,
                    )
                    return
                continue
        current_hierarchy_for_filters = get_hierarchy_text(device)
        tag_row_reason = _get_tag_row_exclusive_skip_reason(
            task=task,
            hierarchy_text=current_hierarchy_for_filters,
            path_level_repeat_history=_extract_path_level_repeat_history(current_path_actions),
        )
        if tag_row_reason:
            logging.warning("[Depth %d] Candidate skipped as mutually exclusive tag-row task: %s", current_depth, task)
            cand_idx += 1
            if cand_idx >= len(candidates):
                _save_partial_trace(
                    reason=tag_row_reason,
                    app_name=app_name,
                    device=device,
                    device_type=device_type,
                    partial_paths_dir=partial_paths_dir,
                    partial_path_counter=partial_path_counter,
                    steps_dir=steps_dir,
                    actions=current_path_actions,
                    reacts=current_path_reacts,
                    terminal_depth=current_depth,
                    runtime=runtime,
                    collection_mode=collection_mode,
                    app_profile_path=app_profile_path,
                )
                return
            continue
        visibility_reason = _candidate_visibility_reason(task, current_hierarchy_for_filters)
        if visibility_reason:
            logging.warning(
                "\033[93m[Depth %d] Candidate skipped before execution (%s): %s\033[0m",
                current_depth,
                visibility_reason,
                task,
            )
            cand_idx += 1
            if cand_idx >= len(candidates):
                _save_partial_trace(
                    reason="candidate_not_visible",
                    app_name=app_name,
                    device=device,
                    device_type=device_type,
                    partial_paths_dir=partial_paths_dir,
                    partial_path_counter=partial_path_counter,
                    steps_dir=steps_dir,
                    actions=current_path_actions,
                    reacts=current_path_reacts,
                    terminal_depth=current_depth,
                    runtime=runtime,
                    collection_mode=collection_mode,
                    app_profile_path=app_profile_path,
                )
                return
            continue

        step_counter[0] += 1
        step_idx = step_counter[0]
        step_output_dir = os.path.join(steps_dir, f"step_{step_idx:04d}")
        os.makedirs(step_output_dir, exist_ok=True)

        decider_history = [
            str(item.get("source_task", "")).strip()
            for item in current_path_actions[-10:]
            if str(item.get("source_task", "")).strip()
        ]

        logging.info(
            "\033[96m[Depth %d] execute rank=%s task=%s reason=%s\033[0m",
            current_depth,
            candidate.get("rank"),
            task,
            candidate.get("reason"),
        )

        action_record = None
        backtrack_action_record = None
        progress_state = _PROGRESS_NONE
        backtrack_duration_override: Optional[float] = None
        skip_heavy_backtrack = False
        skip_heavy_backtrack_verified = False
        current_path_actions_for_recovery = current_path_actions
        pre_hierarchy_text = get_hierarchy_text(device)
        get_screenshot(device, device_type)
        pre_screenshot_path = _current_screenshot_path(device_type)
        _, pre_struct_fp, pre_dhash = compute_fingerprints(
            pre_hierarchy_text,
            screenshot_path=pre_screenshot_path,
            concurrent_mode=runtime.features.concurrent_fingerprint,
        )
        step_started = time.perf_counter()
        try:
            step_result = execute_decider_one_step(
                decider_client=decider_client,
                decider_model=decider_model,
                device=device,
                device_type=device_type,
                app_name=app_name,
                step_task=task,
                use_qwen3=use_qwen3,
                allow_hierarchy_text_decider=allow_hierarchy_text_decider,
                output_dir=step_output_dir,
                step_index=step_idx,
                runtime=runtime,
                history=decider_history,
                enable_sensitive_action_guard=enable_sensitive_action_guard,
            )

            action_record = step_result["action_record"]
            profile_goal = str(candidate.get("profile_goal", "")).strip()
            action_kind = str(candidate.get("action_kind", "")).strip()
            if profile_goal:
                action_record["profile_goal"] = profile_goal
            if action_kind:
                action_record["action_kind"] = action_kind
            backtrack_action_record = action_record
            react_item = step_result["react_item"]
            post_hierarchy_text = step_result.get("post_hierarchy_text", "")
            if do_collect:
                assert collect_queue is not None and queue_lock is not None and index_lock is not None and index_path
                _ = get_screenshot(device, device_type)
                enqueue_ui_collect_if_new(
                    app_name=app_name,
                    device_type=device_type,
                    current_depth=current_depth + 1,
                    hierarchy_text=post_hierarchy_text,
                    ui_pages_dir=ui_pages_dir,
                    page_registry=page_registry,
                    page_counter=page_counter,
                    collect_queue=collect_queue,
                    queue_lock=queue_lock,
                    index_lock=index_lock,
                    index_path=index_path,
                    ui_collect_queue_size=ui_collect_queue_size,
                )

            if screen_cache is not None:
                screen_cache.invalidate()

            get_screenshot(device, device_type)
            post_screenshot_path = _current_screenshot_path(device_type)
            _, post_struct_fp, post_dhash = compute_fingerprints(
                post_hierarchy_text,
                screenshot_path=post_screenshot_path,
                concurrent_mode=runtime.features.concurrent_fingerprint,
            )
            progress_threshold = _compute_adaptive_similarity_threshold(pre_hierarchy_text)
            progress_state, progress_details = _classify_progress(
                task=task,
                action_record=action_record,
                pre_hierarchy_text=pre_hierarchy_text,
                post_hierarchy_text=post_hierarchy_text,
                pre_struct_fp=pre_struct_fp,
                post_struct_fp=post_struct_fp,
                pre_dhash=pre_dhash,
                post_dhash=post_dhash,
                adaptive_threshold=progress_threshold,
            )

            unchanged_equivalent = _states_equivalent(
                pre_hierarchy_text,
                pre_struct_fp,
                pre_dhash,
                post_hierarchy_text,
                post_struct_fp,
                post_dhash,
            )
            if (
                progress_state == _PROGRESS_NONE
                and _feature_enabled(runtime, "unchanged_action_retry")
                and unchanged_equivalent
            ):
                retry_attempts = unchanged_retry_attempts.get(task, 0)
                if retry_attempts < 1:
                    unchanged_retry_attempts[task] = retry_attempts + 1
                    _record_metric(metrics, "record_unchanged_retry")
                    logging.warning(
                        "\033[93m[Depth %d] Candidate produced unchanged screen; retrying once: %s\033[0m",
                        current_depth,
                        task,
                    )
                    _discard_uncommitted_step(step_output_dir, step_counter)
                    action_record = None
                    continue

                _record_metric(metrics, "record_unchanged_candidate_drop")
                suppressed_no_progress_tasks.add(task)
                logging.warning(
                    "\033[93m[Depth %d] Candidate still unchanged after retry; dropping it: %s\033[0m",
                    current_depth,
                    task,
                )
                _discard_uncommitted_step(step_output_dir, step_counter)
                action_record = None
                cand_idx += 1
                continue

            actions.append(action_record)
            reacts.append(react_item)
            current_path_actions.append(action_record)
            current_path_reacts.append(react_item)
            current_path_actions_for_recovery = current_path_actions
            if runtime.features.already_explored_filter:
                if current_page_fp not in executed_tasks_by_page:
                    executed_tasks_by_page[current_page_fp] = set()
                executed_tasks_by_page[current_page_fp].add(task)

            if runtime.features.async_artifact_io:
                submit_artifact_task(
                    _persist_step_output_safe,
                    step_output_dir,
                    app_name,
                    dict(action_record),
                    dict(react_item),
                    metrics,
                    collection_mode,
                    app_profile_path,
                )
            else:
                _persist_step_output_safe(
                    step_output_dir,
                    app_name,
                    dict(action_record),
                    dict(react_item),
                    metrics,
                    collection_mode,
                    app_profile_path,
                )
            metrics.record_step_duration(time.perf_counter() - step_started)

            if progress_state != _PROGRESS_NONE and runtime.features.already_explored_filter:
                if current_page_fp not in visited_tasks:
                    visited_tasks[current_page_fp] = set()
                visited_tasks[current_page_fp].add(task)
                if profile_goal:
                    profile_goal_counts[profile_goal] = profile_goal_counts.get(profile_goal, 0) + 1

            should_recurse = progress_state == _PROGRESS_STRONG or (
                progress_state == _PROGRESS_WEAK and _is_weak_progress_task(task, str(action_record.get("type", "")).lower())
            )

            if progress_state == _PROGRESS_NONE:
                no_progress_task_counts[task] = no_progress_task_counts.get(task, 0) + 1
                if no_progress_task_counts[task] >= 2:
                    suppressed_no_progress_tasks.add(task)
                logging.warning(
                    "\033[93m[Depth %d] No effective page transition after task='%s' "
                    "(similarity=%.3f >= threshold=%.3f, stable_changed=%s, struct_changed=%s, dhash=%s). "
                    "Skipping this candidate and trying the next sibling.\033[0m",
                    current_depth,
                    task,
                    progress_details["similarity"],
                    progress_details["adaptive_threshold"],
                    progress_details["stable_text_changed"],
                    progress_details["struct_changed"],
                    progress_details["dhash_distance"],
                )
                _save_partial_trace(
                    reason="no_progress",
                    app_name=app_name,
                    device=device,
                    device_type=device_type,
                    partial_paths_dir=partial_paths_dir,
                    partial_path_counter=partial_path_counter,
                    steps_dir=steps_dir,
                    actions=current_path_actions,
                    reacts=current_path_reacts,
                    terminal_depth=current_depth + 1,
                    runtime=runtime,
                    collection_mode=collection_mode,
                    app_profile_path=app_profile_path,
                )

                light_recovery_started = time.perf_counter()
                action_type = str(action_record.get("type", "")).lower()
                if action_type in {"click_input", "input"}:
                    navigate_back(device, device_type)
                    light_back_hierarchy = get_hierarchy_text(device)
                    get_screenshot(device, device_type)
                    light_back_screenshot_path = _current_screenshot_path(device_type)
                    _, light_back_struct_fp, light_back_dhash = compute_fingerprints(
                        light_back_hierarchy,
                        screenshot_path=light_back_screenshot_path,
                        concurrent_mode=runtime.features.concurrent_fingerprint,
                    )
                    skip_heavy_backtrack = _states_equivalent(
                        pre_hierarchy_text,
                        pre_struct_fp,
                        pre_dhash,
                        light_back_hierarchy,
                        light_back_struct_fp,
                        light_back_dhash,
                    )
                    skip_heavy_backtrack_verified = skip_heavy_backtrack
                    if not skip_heavy_backtrack:
                        backtrack_action_record = {"type": "click", "source_task": task}
                else:
                    skip_heavy_backtrack = _states_equivalent(
                        pre_hierarchy_text,
                        pre_struct_fp,
                        pre_dhash,
                        post_hierarchy_text,
                        post_struct_fp,
                        post_dhash,
                    )
                    skip_heavy_backtrack_verified = skip_heavy_backtrack
                    if not skip_heavy_backtrack:
                        # No-progress clicks often only toggle transient UI state or miss the
                        # target. Avoid expensive replay recovery; keep exploring siblings.
                        skip_heavy_backtrack = True
                        logging.info(
                            "\033[93m[Depth %d] Continuing after no-progress candidate without heavy backtrack.\033[0m",
                            current_depth,
                        )
                backtrack_duration_override = time.perf_counter() - light_recovery_started

            if progress_state == _PROGRESS_STRONG and current_depth + 1 >= depth_limit:
                if collect_number > 0 and path_counter[0] >= collect_number:
                    logging.info(
                        "Collect number limit reached before saving leaf: %d/%d complete paths.",
                        path_counter[0],
                        collect_number,
                    )
                    return
                path_counter[0] += 1
                path_id = path_counter[0]
                path_output_dir = os.path.join(paths_dir, f"path_{path_id:04d}")
                step_indices = [item.get("action_index") for item in current_path_actions if item.get("action_index")]
                copy_step_artifacts_to_path(steps_dir, path_output_dir, step_indices, metrics=metrics)
                path_task_description = _compute_task_description(actions=current_path_actions, app_name=app_name)
                full_path_actions, full_path_reacts = append_done_to_path(
                    current_path_actions,
                    current_path_reacts,
                    path_task_description,
                )
                done_index = len(full_path_actions)
                try:
                    get_screenshot(device, device_type)
                    save_raw_screenshot(path_output_dir, done_index, device_type, metrics=metrics)
                    save_hierarchy(
                        device,
                        device_type,
                        path_output_dir,
                        done_index,
                        async_enabled=runtime.features.async_artifact_io,
                        metrics=metrics,
                    )
                except Exception as e:
                    logging.warning(f"Failed to save done artifacts for path {path_id:04d}: {e}")
                if runtime.features.async_artifact_io:
                    submit_artifact_task(
                        _persist_outputs_safe,
                        path_output_dir,
                        app_name,
                        list(full_path_actions),
                        list(full_path_reacts),
                        metrics,
                        collection_mode,
                        app_profile_path,
                    )
                else:
                    _persist_outputs_safe(
                        path_output_dir,
                        app_name,
                        list(full_path_actions),
                        list(full_path_reacts),
                        metrics,
                        collection_mode,
                        app_profile_path,
                    )
                if hasattr(metrics, "record_saved_trace"):
                    metrics.record_saved_trace("complete")
                if collect_number > 0 and path_counter[0] >= collect_number:
                    logging.info(
                        "Collect number limit reached after saving path %04d: %d/%d complete paths.",
                        path_id,
                        path_counter[0],
                        collect_number,
                    )
                    return
            elif should_recurse:
                explore_dfs(
                    app_name=app_name,
                    depth_limit=depth_limit,
                    breadth=breadth,
                    current_depth=current_depth + 1,
                    decider_client=decider_client,
                    decider_model=decider_model,
                    explorer_client=explorer_client,
                    explorer_model=explorer_model,
                    explorer_disable_thinking=explorer_disable_thinking,
                    device=device,
                    device_type=device_type,
                    use_qwen3=use_qwen3,
                    allow_hierarchy_text_decider=allow_hierarchy_text_decider,
                    data_dir=data_dir,
                    actions=actions,
                    reacts=reacts,
                    step_counter=step_counter,
                    path_counter=path_counter,
                    partial_path_counter=partial_path_counter,
                    page_counter=page_counter,
                    steps_dir=steps_dir,
                    paths_dir=paths_dir,
                    partial_paths_dir=partial_paths_dir,
                    enable_ui_semantic_collect=enable_ui_semantic_collect,
                    ui_pages_dir=ui_pages_dir,
                    page_registry=page_registry,
                    collect_queue=collect_queue,
                    queue_lock=queue_lock,
                    index_lock=index_lock,
                    index_path=index_path,
                    ui_collect_async=ui_collect_async,
                    ui_collect_queue_size=ui_collect_queue_size,
                    runtime=runtime,
                    path_actions=current_path_actions,
                    path_reacts=current_path_reacts,
                    visited_tasks=visited_tasks,
                    executed_tasks_by_page=executed_tasks_by_page,
                    profile_goal_counts=profile_goal_counts,
                    explorer_cache=explorer_cache,
                    screen_cache=screen_cache,
                    popup_dismiss_max_attempts=popup_dismiss_max_attempts,
                    collection_mode=collection_mode,
                    app_profile_path=app_profile_path,
                    app_profile_content=app_profile_content,
                    enable_sensitive_action_guard=enable_sensitive_action_guard,
                    collect_number=collect_number,
                )
                if collect_number > 0 and path_counter[0] >= collect_number:
                    logging.info(
                        "Collect number limit reached after recursion: %d/%d complete paths.",
                        path_counter[0],
                        collect_number,
                    )
                    return

        except WaitActionSkip:
            step_counter[0] -= 1
            try:
                import shutil

                shutil.rmtree(step_output_dir)
            except Exception:
                pass
            logging.info(
                "\033[93m[Depth %d] Wait action - candidate '%s' skipped, not recorded.\033[0m",
                current_depth,
                task,
            )
            cand_idx += 1
            continue
        except DeciderTargetMismatch as e:
            step_counter[0] -= 1
            try:
                import shutil

                shutil.rmtree(step_output_dir)
            except Exception:
                pass
            logging.warning(
                "\033[93m[Depth %d] decider_target_mismatch - candidate skipped: %s (%s)\033[0m",
                current_depth,
                task,
                e,
            )
            cand_idx += 1
            continue
        except InputFailed as e:
            step_counter[0] -= 1
            try:
                import shutil

                shutil.rmtree(step_output_dir)
            except Exception:
                pass
            logging.warning(
                "\033[93m[Depth %d] input_failed - candidate skipped: %s (%s)\033[0m",
                current_depth,
                task,
                e,
            )
            _save_partial_trace(
                reason="input_failed",
                app_name=app_name,
                device=device,
                device_type=device_type,
                partial_paths_dir=partial_paths_dir,
                partial_path_counter=partial_path_counter,
                steps_dir=steps_dir,
                actions=current_path_actions_for_recovery,
                reacts=current_path_reacts,
                terminal_depth=current_depth,
                runtime=runtime,
                collection_mode=collection_mode,
                app_profile_path=app_profile_path,
            )
            cand_idx += 1
            continue
        except Exception as e:
            logging.error(f"Failed to execute candidate at depth {current_depth}: {e}")
            _save_partial_trace(
                reason="branch_failure",
                app_name=app_name,
                device=device,
                device_type=device_type,
                partial_paths_dir=partial_paths_dir,
                partial_path_counter=partial_path_counter,
                steps_dir=steps_dir,
                actions=current_path_actions_for_recovery,
                reacts=current_path_reacts,
                terminal_depth=current_depth,
                runtime=runtime,
                collection_mode=collection_mode,
                app_profile_path=app_profile_path,
            )

        if action_record is None:
            cand_idx += 1
            continue

        if skip_heavy_backtrack:
            metrics.record_backtrack(
                verified_without_recovery=skip_heavy_backtrack_verified,
                recovery_attempts=0,
                recovery_succeeded=False,
                duration_sec=backtrack_duration_override or 0.0,
            )
            cand_idx += 1
            continue

        backtrack_started = time.perf_counter()
        backtrack_strategy = semantic_backtrack_action(
            device,
            device_type,
            backtrack_action_record,
            pre_hierarchy_text,
        )
        logging.info("Backtrack strategy attempted: %s", backtrack_strategy)

        post_back_hierarchy = get_hierarchy_text(device)
        if not _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
            post_back_hierarchy = _try_back_to_target_app(device, device_type, app_name)

        post_back_screenshot_path = _current_screenshot_path(device_type)
        get_screenshot(device, device_type)

        if runtime.features.triple_verify and _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
            verified = _relaxed_verify(
                pre_hierarchy_text,
                pre_struct_fp,
                pre_dhash,
                post_back_hierarchy,
                post_back_screenshot_path,
                concurrent_mode=runtime.features.concurrent_fingerprint,
            )
        elif _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
            verified = _simple_verify(pre_hierarchy_text, post_back_hierarchy)
        else:
            verified = False

        if not verified and backtrack_strategy == "semantic_tab":
            logging.warning("\033[93mSemantic tab recovery not verified. Trying Back once before replay.\033[0m")
            navigate_back(device, device_type)
            post_back_hierarchy = get_hierarchy_text(device)
            if not _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
                post_back_hierarchy = _try_back_to_target_app(device, device_type, app_name)
            post_back_screenshot_path = _current_screenshot_path(device_type)
            get_screenshot(device, device_type)
            if runtime.features.triple_verify and _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
                verified = _relaxed_verify(
                    pre_hierarchy_text,
                    pre_struct_fp,
                    pre_dhash,
                    post_back_hierarchy,
                    post_back_screenshot_path,
                    concurrent_mode=runtime.features.concurrent_fingerprint,
                )
            elif _is_app_in_foreground(device, device_type, app_name, post_back_hierarchy):
                verified = _simple_verify(pre_hierarchy_text, post_back_hierarchy)
            else:
                verified = False

        recovery_attempts = 0
        recovered = False
        if not verified and runtime.features.replay_recovery:
            logging.warning("\033[93mBacktrack verification failed. Attempting full path replay.\033[0m")
            for attempt in range(2):
                recovery_attempts += 1
                if not _safe_start_app(device, app_name):
                    continue
                time.sleep(settings.DEVICE_WAIT_TIME * 2)
                replay_ok = True
                for replay_act in current_path_actions_for_recovery[:-1]:
                    if not replay_action_record(device, replay_act):
                        replay_ok = False
                        break
                    time.sleep(settings.DEVICE_WAIT_TIME)
                if not replay_ok:
                    logging.warning("\033[93mPath replay action failed on attempt %d.\033[0m", attempt + 1)
                    continue
                replay_hierarchy = get_hierarchy_text(device)
                get_screenshot(device, device_type)
                replay_screenshot_path = _current_screenshot_path(device_type)
                if not current_path_actions_for_recovery[:-1]:
                    replay_recovered = _is_app_in_foreground(device, device_type, app_name, replay_hierarchy)
                    if replay_recovered:
                        recovered = True
                        logging.info("\033[92mFull path replay recovery succeeded (first step, app in foreground).\033[0m")
                        break
                    continue
                if runtime.features.triple_verify:
                    replay_verified = _relaxed_verify(
                        pre_hierarchy_text,
                        pre_struct_fp,
                        pre_dhash,
                        replay_hierarchy,
                        replay_screenshot_path,
                        concurrent_mode=runtime.features.concurrent_fingerprint,
                    )
                else:
                    replay_verified = _simple_verify(pre_hierarchy_text, replay_hierarchy)
                if replay_verified:
                    recovered = True
                    logging.info("\033[92mFull path replay recovery succeeded on attempt %d.\033[0m", attempt + 1)
                    break

        metrics.record_backtrack(
            verified_without_recovery=verified,
            recovery_attempts=recovery_attempts,
            recovery_succeeded=recovered,
            duration_sec=time.perf_counter() - backtrack_started,
        )

        if not verified and not recovered:
            latest_hierarchy = get_hierarchy_text(device)
            if not latest_hierarchy or not _is_app_in_foreground(device, device_type, app_name, latest_hierarchy):
                logging.error(
                    "\033[91mBacktrack recovery failed and app/page is not recoverable. "
                    "Stopping this branch and returning to caller.\033[0m"
                )
                return
            logging.warning(
                "\033[93mBacktrack recovery remained unverified, but app is still foreground. "
                "Stopping this branch and returning to caller.\033[0m"
            )
            return

        cand_idx += 1


def init_decider_client(service_ip: str, decider_port: int, base_url: str = "", api_key: str = "") -> OpenAI:
    if base_url:
        return OpenAI(api_key=api_key or "0", base_url=base_url)
    return OpenAI(api_key="0", base_url=f"http://{service_ip}:{decider_port}/v1")


def init_explorer_client(base_url: str, api_key: str) -> OpenAI:
    logging.info(f"Initializing explorer client with base_url={base_url}")
    logging.info(f"API Key is set: {bool(api_key)}")
    return OpenAI(api_key=api_key, base_url=base_url)


__all__ = ["explore_dfs", "init_decider_client", "init_explorer_client"]
