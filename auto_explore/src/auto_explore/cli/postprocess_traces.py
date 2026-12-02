from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Optional

from openai import OpenAI

from auto_explore.core.prompting import append_done_to_path
from auto_explore.eval.loader import collect_trace_dirs


PATH_MULTIMODAL_SCORE_FIELDS = (
    "trajectory_completeness_score",
    "image_coherence_score",
    "task_operation_match_score",
)


def _default_base_url() -> str:
    return (
        os.getenv("AUTO_EXPLORE_POSTPROCESS_BASE_URL", "").strip()
        or os.getenv("AUTO_EXPLORE_EVAL_BASE_URL", "").strip()
        or os.getenv("EXPLORER_BASE_URL", "").strip()
        or os.getenv("OPENROUTER_BASE_URL", "").strip()
        or ""
    )


def _default_api_key() -> str:
    return (
        os.getenv("AUTO_EXPLORE_POSTPROCESS_API_KEY", "").strip()
        or os.getenv("AUTO_EXPLORE_EVAL_API_KEY", "").strip()
        or os.getenv("EXPLORER_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
    )


def _default_model() -> str:
    return (
        os.getenv("AUTO_EXPLORE_POSTPROCESS_MODEL", "").strip()
        or os.getenv("AUTO_EXPLORE_EVAL_MODEL", "").strip()
        or os.getenv("EXPLORER_MODEL", "").strip()
    )


def _default_force_json_response() -> str:
    value = os.getenv("AUTO_EXPLORE_POSTPROCESS_FORCE_JSON_RESPONSE", "").strip().lower()
    return value if value in {"on", "off"} else "on"


def _default_disable_thinking() -> str:
    value = (
        os.getenv("AUTO_EXPLORE_POSTPROCESS_DISABLE_THINKING", "").strip()
        or os.getenv("EXPLORER_DISABLE_THINKING", "").strip()
    ).lower()
    return value if value in {"on", "off"} else "on"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_json_object(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    if start < 0:
        raise ValueError("response does not contain a JSON object")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(stripped)):
        ch = stripped[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                payload = json.loads(stripped[start : index + 1])
                if not isinstance(payload, dict):
                    raise ValueError("response JSON is not an object")
                return payload
    raise ValueError("response JSON object is incomplete")


def _action_type(action: Mapping[str, Any]) -> str:
    return str(action.get("type", "")).strip()


def _non_done_actions(actions: List[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [item for item in actions if _action_type(item) != "done"]


def _compact_description(text: str, *, app_name: str, limit: int = 140) -> str:
    desc = str(text or "").strip()
    if not desc:
        return f"在{app_name}中完成一条自动探索任务。"
    desc = re.sub(rf"^Open\s+{re.escape(app_name)}\s*,?\s*", "", desc, flags=re.IGNORECASE)
    desc = re.sub(r"Step\s+\d+\s*:\s*", "", desc)
    desc = desc.replace("; ", "，").replace(";", "，")
    desc = re.sub(r"\s+", " ", desc).strip(" ，,")
    if not desc:
        return f"在{app_name}中完成一条自动探索任务。"
    if len(desc) > limit:
        desc = desc[: limit - 1].rstrip(" ，,;") + "…"
    if desc.endswith(("。", ".", "!", "！", "?", "？")):
        return desc
    return f"在{app_name}中{desc}。"


def _trace_brief(actions_payload: Mapping[str, Any], reacts: List[Mapping[str, Any]]) -> str:
    action_items = actions_payload.get("actions", [])
    if not isinstance(action_items, list):
        action_items = []
    lines = [
        f"app_name: {actions_payload.get('app_name', '')}",
        f"current_task_description: {actions_payload.get('task_description', '')}",
        "actions:",
    ]
    reacts_by_index = {
        int(item.get("action_index", index)): item
        for index, item in enumerate(reacts, 1)
        if isinstance(item, Mapping) and str(item.get("action_index", index)).isdigit()
    }
    for index, action in enumerate(action_items, 1):
        if not isinstance(action, Mapping):
            continue
        react = reacts_by_index.get(int(action.get("action_index", index) or index), {})
        function = react.get("function", {}) if isinstance(react, Mapping) else {}
        params = function.get("parameters", {}) if isinstance(function, Mapping) else {}
        target = params.get("target_element", "") if isinstance(params, Mapping) else ""
        text = action.get("text", "")
        detail = f" target={target}" if target else ""
        if text:
            detail += f" text={text}"
        lines.append(f"- {index}. type={action.get('type', '')}{detail}")
    return "\n".join(lines)


def _heuristic_decision(actions_payload: Mapping[str, Any]) -> Dict[str, Any]:
    app_name = str(actions_payload.get("app_name", "")).strip() or "App"
    actions = actions_payload.get("actions", [])
    action_items = [item for item in actions if isinstance(item, Mapping)] if isinstance(actions, list) else []
    non_done = _non_done_actions(action_items)
    summary = _compact_description(str(actions_payload.get("task_description", "")), app_name=app_name)
    can_truncate = len(non_done) >= 2
    cut_after = len(non_done) - 1 if can_truncate else 0
    truncated_candidates = [
        {
            "cut_after_action_index": index,
            "truncated_task_description": summary,
            "reason": "heuristic fallback based on the existing trajectory description",
        }
        for index in range(len(non_done) - 1, 0, -1)
    ] if can_truncate else []
    return {
        "can_summarize": True,
        "task_description": summary,
        "can_truncate": can_truncate,
        "cut_after_action_index": cut_after,
        "truncated_task_description": summary,
        "truncated_candidates": truncated_candidates,
        "prefix_judgements": [
            {
                "cut_after_action_index": item["cut_after_action_index"],
                "can_describe": True,
                "task_description": item["truncated_task_description"],
                "reason": item["reason"],
            }
            for item in truncated_candidates
        ],
        "reason": "heuristic fallback based on the existing trajectory description",
    }


def _call_postprocess_model(
    *,
    client: Optional[OpenAI],
    model: str,
    actions_payload: Mapping[str, Any],
    reacts: List[Mapping[str, Any]],
    force_json_response: bool = True,
    disable_thinking: bool = True,
) -> Dict[str, Any]:
    if client is None or not model:
        return _heuristic_decision(actions_payload)

    action_items = actions_payload.get("actions", [])
    non_done_count = len(_non_done_actions(action_items if isinstance(action_items, list) else []))
    system_prompt = (
        "You are an Auto Explore trajectory postprocessor. "
        "Return only one JSON object. Decide whether the trajectory can be summarized as one natural task sentence, "
        "and whether a prefix can become a complete, semantically coherent and action-coherent truncated trajectory. "
        "Do not output markdown, prose, XML tags, or hidden thinking. The response must begin with { and end with }."
    )
    user_prompt = f"""
Input trajectory:
{_trace_brief(actions_payload, reacts)}

Return this JSON schema:
{{
  "can_summarize": true,
  "task_description": "one concise task sentence",
  "can_truncate": true,
  "cut_after_action_index": 2,
  "truncated_task_description": "one concise task sentence for the prefix",
  "truncated_candidates": [
    {{
      "cut_after_action_index": 3,
      "truncated_task_description": "one concise task sentence for this prefix",
      "reason": "short reason"
    }},
    {{
      "cut_after_action_index": 2,
      "truncated_task_description": "another concise task sentence for a shorter complete prefix",
      "reason": "short reason"
    }}
  ],
  "prefix_judgements": [
    {{
      "cut_after_action_index": 1,
      "can_describe": true,
      "task_description": "one concise task sentence for the prefix ending after action 1",
      "reason": "short reason"
    }},
    {{
      "cut_after_action_index": 2,
      "can_describe": false,
      "task_description": "",
      "reason": "why this prefix is not a complete coherent task"
    }}
  ],
  "reason": "short reason"
}}

Rules:
- cut_after_action_index must be an existing non-done action index.
- Evaluate every prefix ending after action indexes 1 through {max(non_done_count - 1, 0)}. Put the result in prefix_judgements.
- For each prefix, set can_describe=true only if that prefix can be described as a complete one-sentence task with coherent actions.
- If can_describe=true, task_description must be that one-sentence task.
- truncated_candidates is optional but preferred. Include every prefix that can stand alone as a complete task, ordered from longest to shortest.
- Each truncated candidate cut_after_action_index must be an existing non-done action index.
- Only set can_truncate=true if at least one prefix can stand alone as a complete task.
- Valid prefixes must be shorter than the full non-done action sequence of length {non_done_count}.
- Do not choose a cut that leaves only a popup dismissal, repeated navigation, or an unfinished input.
""".strip()

    def request_once(*, use_response_format: bool, strict_retry: bool = False) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if strict_retry:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response was not accepted. Return valid JSON only. "
                        "No markdown fence, no explanation, no thinking text. The first character must be {."
                    ),
                }
            )
        request_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 700,
        }
        if use_response_format:
            request_kwargs["response_format"] = {"type": "json_object"}
        if disable_thinking:
            request_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        response = client.chat.completions.create(**request_kwargs)
        content = response.choices[0].message.content
        return _extract_json_object(content if isinstance(content, str) else str(content or ""))

    try:
        return request_once(use_response_format=force_json_response)
    except Exception as exc:
        retry_response_format = force_json_response
        error_text = str(exc).lower()
        if "response_format" in error_text and any(token in error_text for token in ("unsupported", "not support", "invalid", "400")):
            retry_response_format = False
        try:
            logging.warning(
                "Postprocess JSON request failed; retrying with strict JSON prompt: %s",
                exc,
            )
            return request_once(use_response_format=retry_response_format, strict_retry=True)
        except Exception as retry_exc:
            logging.warning("Postprocess model failed; using heuristic fallback: %s", retry_exc)
            return _heuristic_decision(actions_payload)


def _normalize_action_indexes(actions: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, action in enumerate(actions, 1):
        item = dict(action)
        item["action_index"] = index
        normalized.append(item)
    return normalized


def _normalize_react_indexes(reacts: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, react in enumerate(reacts, 1):
        item = dict(react)
        item["action_index"] = index
        normalized.append(item)
    return normalized


def _copy_prefixed_files(src_dir: Path, dst_dir: Path, *, src_index: int, dst_index: int) -> None:
    src_prefix = str(src_index)
    dst_prefix = str(dst_index)
    for child in src_dir.iterdir():
        if not child.is_file():
            continue
        name = child.name
        if name.startswith(src_prefix + ".") or name.startswith(src_prefix + "_"):
            target_name = dst_prefix + name[len(src_prefix) :]
            shutil.copy2(child, dst_dir / target_name)


def _create_truncated_trace(
    *,
    trace_dir: Path,
    output_paths_dir: Path,
    derived_index: int,
    actions_payload: Mapping[str, Any],
    reacts: List[Mapping[str, Any]],
    cut_after_action_index: int,
    task_description: str,
    reason: str,
) -> Optional[Path]:
    action_items = actions_payload.get("actions", [])
    if not isinstance(action_items, list):
        return None
    original_actions = [item for item in action_items if isinstance(item, Mapping)]
    non_done = _non_done_actions(original_actions)
    if cut_after_action_index <= 0 or cut_after_action_index >= len(non_done):
        return None

    output_dir = output_paths_dir / f"path_{derived_index:04d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, cut_after_action_index + 1):
        _copy_prefixed_files(trace_dir, output_dir, src_index=idx, dst_index=idx)

    done_index = cut_after_action_index + 1
    _copy_prefixed_files(trace_dir, output_dir, src_index=done_index, dst_index=done_index)

    prefix_actions = [dict(item) for item in non_done[:cut_after_action_index]]
    prefix_reacts = [
        dict(item)
        for item in reacts
        if isinstance(item, Mapping)
        and int(item.get("action_index", 0) or 0) <= cut_after_action_index
    ]
    actions_with_done, reacts_with_done = append_done_to_path(prefix_actions, prefix_reacts, task_description)
    actions_with_done = _normalize_action_indexes(actions_with_done)
    reacts_with_done = _normalize_react_indexes(reacts_with_done)

    derived_payload = dict(actions_payload)
    derived_payload["old_task_description"] = actions_payload.get("task_description")
    derived_payload["task_description"] = task_description
    derived_payload["action_count"] = len(actions_with_done)
    derived_payload["actions"] = actions_with_done
    derived_payload["derived_from"] = str(trace_dir)
    _write_json(output_dir / "actions.json", derived_payload)
    _write_json(output_dir / "react.json", reacts_with_done)
    _write_json(
        output_dir / "trace_meta.json",
        {
            "status": "derived_truncated",
            "derived_from": str(trace_dir),
            "cut_after_action_index": cut_after_action_index,
            "reason": reason,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    return output_dir


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _candidate_truncations(
    decision: Mapping[str, Any],
    *,
    fallback_description: str,
    fallback_reason: str,
) -> List[Dict[str, Any]]:
    prefix_judgements = decision.get("prefix_judgements")
    if isinstance(prefix_judgements, list):
        candidates: List[Dict[str, Any]] = []
        seen: set[int] = set()
        for item in prefix_judgements:
            if not isinstance(item, Mapping) or not item.get("can_describe"):
                continue
            cut_after = _safe_int(item.get("cut_after_action_index"))
            if cut_after <= 0 or cut_after in seen:
                continue
            description = str(
                item.get("task_description")
                or item.get("truncated_task_description")
                or fallback_description
            ).strip()
            if not description:
                continue
            candidates.append(
                {
                    "cut_after_action_index": cut_after,
                    "truncated_task_description": description,
                    "reason": str(item.get("reason") or fallback_reason).strip(),
                }
            )
            seen.add(cut_after)
        candidates.sort(key=lambda item: item["cut_after_action_index"], reverse=True)
        return candidates

    raw_candidates = decision.get("truncated_candidates")
    items: List[Mapping[str, Any]] = []
    if isinstance(raw_candidates, list):
        items = [item for item in raw_candidates if isinstance(item, Mapping)]
    if not items and decision.get("can_truncate"):
        items = [decision]

    candidates: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for item in items:
        cut_after = _safe_int(item.get("cut_after_action_index"))
        if cut_after <= 0 or cut_after in seen:
            continue
        description = str(
            item.get("truncated_task_description")
            or item.get("task_description")
            or fallback_description
        ).strip()
        if not description:
            continue
        reason = str(item.get("reason") or fallback_reason).strip()
        candidates.append(
            {
                "cut_after_action_index": cut_after,
                "truncated_task_description": description,
                "reason": reason,
            }
        )
        seen.add(cut_after)
    candidates.sort(key=lambda item: item["cut_after_action_index"], reverse=True)
    return candidates


def _process_trace(
    *,
    trace_dir: Path,
    output_paths_dir: Path,
    derived_index: int,
    client: Optional[OpenAI],
    model: str,
    summarize_tasks: bool,
    derive_truncated: bool,
    max_derived_per_trace: int,
    force_json_response: bool,
    disable_thinking: bool,
) -> Dict[str, Any]:
    actions_path = trace_dir / "actions.json"
    reacts_path = trace_dir / "react.json"
    actions_payload = _read_json(actions_path)
    reacts_payload = _read_json(reacts_path)
    if not isinstance(actions_payload, Mapping):
        return {"summarized": 0, "truncated": 0, "next_index": derived_index}
    reacts = [item for item in reacts_payload if isinstance(item, Mapping)] if isinstance(reacts_payload, list) else []
    decision = _call_postprocess_model(
        client=client,
        model=model,
        actions_payload=actions_payload,
        reacts=reacts,
        force_json_response=force_json_response,
        disable_thinking=disable_thinking,
    )

    summarized = 0
    if summarize_tasks and decision.get("can_summarize"):
        new_description = str(decision.get("task_description", "")).strip()
        old_description = str(actions_payload.get("task_description", "")).strip()
        if new_description and new_description != old_description:
            updated = dict(actions_payload)
            updated["old_task_description"] = actions_payload.get("old_task_description") or old_description
            updated["task_description"] = new_description
            _write_json(actions_path, updated)
            actions_payload = updated
            summarized = 1

    truncated = 0
    if derive_truncated and max_derived_per_trace >= 0 and decision.get("can_truncate"):
        truncation_candidates = _candidate_truncations(
            decision,
            fallback_description=str(decision.get("task_description", "")).strip(),
            fallback_reason=str(decision.get("reason", "")).strip(),
        )
        selected_truncations = (
            truncation_candidates
            if max_derived_per_trace == 0
            else truncation_candidates[:max_derived_per_trace]
        )
        for truncation in selected_truncations:
            created = _create_truncated_trace(
                trace_dir=trace_dir,
                output_paths_dir=output_paths_dir,
                derived_index=derived_index,
                actions_payload=actions_payload,
                reacts=reacts,
                cut_after_action_index=int(truncation["cut_after_action_index"]),
                task_description=str(truncation["truncated_task_description"]),
                reason=str(truncation.get("reason", "")),
            )
            if created is not None:
                truncated += 1
                derived_index += 1

    return {"summarized": summarized, "truncated": truncated, "next_index": derived_index}


def _score_from_summary(summary: Mapping[str, Any]) -> Dict[str, float]:
    averages = summary.get("averages", {})
    if not isinstance(averages, Mapping):
        averages = {}
    scores = {field: float(averages.get(field, 0.0) or 0.0) for field in PATH_MULTIMODAL_SCORE_FIELDS}
    values = [value for value in scores.values() if math.isfinite(value)]
    scores["correctness_score"] = mean(values) if values else 0.0
    return scores


def _run_eval(
    *,
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "auto_explore.eval.cli",
        "--input_path",
        str(input_path),
        "--target_level",
        "paths",
        "--judge_mode",
        "path_multimodal",
        "--judge_base_url",
        args.base_url,
        "--judge_api_key",
        args.api_key,
        "--judge_model",
        args.model,
        "--output_path",
        str(output_path),
    ]
    env = os.environ.copy()
    src_root = str(Path(__file__).resolve().parents[2])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_root if not existing else f"{src_root}{os.pathsep}{existing}"
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[4]), env=env)
    return _read_json(output_path)


def _write_truncation_comparison(
    *,
    postprocess_dir: Path,
    original_summary: Mapping[str, Any],
    truncated_summary: Mapping[str, Any],
) -> None:
    original_scores = _score_from_summary(original_summary)
    truncated_scores = _score_from_summary(truncated_summary)
    payload = {
        "original": {
            "sample_count": original_summary.get("sample_count", 0),
            "scores": original_scores,
        },
        "truncated": {
            "sample_count": truncated_summary.get("sample_count", 0),
            "scores": truncated_scores,
        },
        "delta_truncated_minus_original": {
            key: truncated_scores.get(key, 0.0) - original_scores.get(key, 0.0)
            for key in (*PATH_MULTIMODAL_SCORE_FIELDS, "correctness_score")
        },
    }
    _write_json(postprocess_dir / "truncation_comparison.json", payload)


def run(args: argparse.Namespace) -> Dict[str, Any]:
    input_path = Path(args.input_path).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else input_path / "postprocess" / "truncated"
    output_paths_dir = output_dir / "paths"
    postprocess_dir = output_dir.parent
    traces = collect_trace_dirs(input_path, target_level="paths", allow_auto_step_fallback=False)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key or "EMPTY") if args.model else None
    summarize_tasks = args.summarize_tasks == "on"
    derive_truncated = args.derive_truncated == "on"
    force_json_response = getattr(args, "force_json_response", _default_force_json_response()) == "on"
    disable_thinking = getattr(args, "disable_thinking", _default_disable_thinking()) == "on"
    derived_index = 1
    summarized_count = 0
    truncated_count = 0

    for trace_dir in traces:
        result = _process_trace(
            trace_dir=trace_dir,
            output_paths_dir=output_paths_dir,
            derived_index=derived_index,
            client=client,
            model=args.model,
            summarize_tasks=summarize_tasks,
            derive_truncated=derive_truncated,
            max_derived_per_trace=args.max_derived_per_trace,
            force_json_response=force_json_response,
            disable_thinking=disable_thinking,
        )
        summarized_count += int(result["summarized"])
        truncated_count += int(result["truncated"])
        derived_index = int(result["next_index"])

    summary = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "processed_trace_count": len(traces),
        "summarized_count": summarized_count,
        "truncated_count": truncated_count,
    }
    _write_json(postprocess_dir / "postprocess_summary.json", summary)

    if args.run_eval == "on" and truncated_count > 0:
        original_summary = _run_eval(
            input_path=input_path,
            output_path=postprocess_dir / "original_eval_summary.json",
            args=args,
        )
        truncated_summary = _run_eval(
            input_path=output_dir,
            output_path=postprocess_dir / "truncated_eval_summary.json",
            args=args,
        )
        _write_truncation_comparison(
            postprocess_dir=postprocess_dir,
            original_summary=original_summary,
            truncated_summary=truncated_summary,
        )

    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Postprocess Auto Explore complete path traces")
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--model", type=str, default=_default_model())
    parser.add_argument("--base_url", type=str, default=_default_base_url())
    parser.add_argument("--api_key", type=str, default=_default_api_key())
    parser.add_argument("--summarize_tasks", choices=["on", "off"], default="on")
    parser.add_argument("--derive_truncated", choices=["on", "off"], default="on")
    parser.add_argument("--run_eval", choices=["on", "off"], default="off")
    parser.add_argument("--max_derived_per_trace", type=int, default=0, help="Max truncated derived paths per original trace; 0 means unlimited")
    parser.add_argument("--force_json_response", choices=["on", "off"], default=_default_force_json_response())
    parser.add_argument("--disable_thinking", choices=["on", "off"], default=_default_disable_thinking())
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    summary = run(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
