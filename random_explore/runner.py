from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from random_explore import collector


LOGGER = logging.getLogger("random_explore.runner")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _iso_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    return float(sum(items) / len(items)) if items else 0.0


def _safe_rate(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_name(value: str) -> str:
    cleaned = "".join("_" if char in '\\/:*?"<>| ' else char for char in value.strip())
    return cleaned or "random"


def _default_output_dir(args: argparse.Namespace) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return Path("random_explore") / "results" / args.mode / f"{timestamp}_{_safe_name(args.app_name)}"


def _resolve_app_start_name(app_name: str) -> str:
    mapping_path = _repo_root() / "runner" / "mobiagent" / "config" / "apps_android.json"
    try:
        mapping = _read_json(mapping_path)
    except Exception:
        return app_name
    return str(mapping.get(app_name, app_name))


def _collector_args(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    metrics_output_path: Path,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
    experiment_tag: Optional[str] = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        app_name=_resolve_app_start_name(args.app_name),
        skip_start_app=False,
        device=args.device,
        adb_endpoint=args.adb_endpoint,
        steps=int(steps if steps is not None else args.depth),
        output_dir=str(output_dir),
        seed=seed,
        action_weights=args.action_weights,
        box_source=args.box_source,
        min_box_area=args.min_box_area,
        max_box_area_ratio=args.max_box_area_ratio,
        box_point_inset_ratio=args.box_point_inset_ratio,
        min_swipe_box_area_ratio=args.min_swipe_box_area_ratio,
        fallback_to_screen_point=args.fallback_to_screen_point,
        margin_ratio=args.margin_ratio,
        min_swipe_distance_ratio=args.min_swipe_distance_ratio,
        swipe_duration=args.swipe_duration,
        wait_sec=args.wait_sec,
        start_wait_sec=args.start_wait_sec,
        post_action_wait_sec=args.post_action_wait_sec,
        experiment_tag=experiment_tag or args.mode,
        metrics_output_path=str(metrics_output_path),
        dry_run=args.dry_run,
    )


def _normalize_path_metrics(path_metrics: Mapping[str, Any], *, path_dir: Path) -> Dict[str, Any]:
    payload = dict(path_metrics)
    payload["data_dir"] = str(path_dir)
    return payload


def _aggregate_run_metrics(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    method: str,
    path_metrics: Sequence[Mapping[str, Any]],
    run_started_at: str,
    run_finished_at: str,
    run_wall_time_sec: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    finished = [item for item in path_metrics if str(item.get("status", "")) == "finished"]
    step_count = sum(int(item.get("step_count", 0) or 0) for item in path_metrics)
    complete_count = sum(int(item.get("complete_path_count", 0) or 0) for item in path_metrics)
    partial_count = sum(int(item.get("partial_path_count", 0) or 0) for item in path_metrics)
    total_saved = complete_count + partial_count
    explorer_calls = sum(float(item.get("explorer_call_count", 0.0) or 0.0) for item in path_metrics)
    decider_calls = sum(float(item.get("decider_call_count", 0.0) or 0.0) for item in path_metrics)
    backtrack_count = sum(float(item.get("backtrack_count", 0.0) or 0.0) for item in path_metrics)
    backtrack_success_values = [
        float(item.get("final_backtrack_success_rate", 0.0) or 0.0)
        for item in path_metrics
        if float(item.get("backtrack_count", 0.0) or 0.0) > 0
    ]
    timing_traces: List[Mapping[str, Any]] = []
    for item in path_metrics:
        traces = item.get("timing_traces", [])
        if isinstance(traces, list):
            timing_traces.extend(trace for trace in traces if isinstance(trace, Mapping))

    payload: Dict[str, Any] = {
        "collector": "random_explore.runner",
        "method": method,
        "experiment_tag": method,
        "data_dir": str(output_dir),
        "status": "finished" if len(finished) == len(path_metrics) else "partial",
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "run_wall_time_sec": float(run_wall_time_sec),
        "task_type": method,
        "configured_depth_limit": args.depth,
        "configured_breadth": args.breadth if method == "random_dfs" else 1,
        "configured_collect_number": args.collect_number,
        "step_count": step_count,
        "action_count": step_count,
        "avg_step_time_sec": _safe_mean(float(item.get("avg_step_time_sec", 0.0) or 0.0) for item in path_metrics),
        "p50_step_time_sec": _safe_mean(float(item.get("p50_step_time_sec", 0.0) or 0.0) for item in path_metrics),
        "p90_step_time_sec": _safe_mean(float(item.get("p90_step_time_sec", 0.0) or 0.0) for item in path_metrics),
        "explorer_call_count": explorer_calls,
        "explorer_time_sec_total": 0.0,
        "avg_explorer_time_sec": 0.0,
        "decider_call_count": decider_calls,
        "decider_time_sec_total": 0.0,
        "avg_decider_time_sec": 0.0,
        "backtrack_count": backtrack_count,
        "avg_backtrack_time_sec": _safe_mean(float(item.get("avg_backtrack_time_sec", 0.0) or 0.0) for item in path_metrics),
        "final_backtrack_success_rate": _safe_mean(backtrack_success_values),
        "artifact_io_time_sec_total": 0.0,
        "partial_path_count": partial_count,
        "complete_path_count": complete_count,
        "total_saved_trace_count": total_saved,
        "paths_per_hour": _safe_rate(total_saved * 3600.0, run_wall_time_sec),
        "seconds_per_complete_path": _safe_rate(run_wall_time_sec, complete_count),
        "timing_traces": timing_traces,
    }
    if extra:
        payload.update(dict(extra))
    _write_json(output_dir / "metrics.json", payload)
    return payload


def _write_path_payload(path_dir: Path, app_name: str, actions: Sequence[Mapping[str, Any]], reacts: Sequence[Mapping[str, Any]]) -> None:
    normalized_actions = []
    for index, action in enumerate(actions, 1):
        item = dict(action)
        item["action_index"] = index
        normalized_actions.append(item)

    payload = {
        "app_name": app_name,
        "task_type": "random_explore",
        "old_task_description": None,
        "task_description": f"Random non-semantic exploration in {app_name}",
        "execution_timestamp": {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "weekday": datetime.now().strftime("%A"),
            "time": datetime.now().strftime("%H:%M:%S"),
        },
        "action_count": len(normalized_actions),
        "actions": normalized_actions,
    }
    _write_json(path_dir / "actions.json", payload)
    path_dir.joinpath("react.json").write_text(
        json.dumps(list(reacts), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _copy_step_artifacts(path_dir: Path, actions: Sequence[Mapping[str, Any]]) -> None:
    for index, action in enumerate(actions, 1):
        screenshot = Path(str(action.get("screenshot", "")))
        if screenshot.exists():
            shutil.copy2(screenshot, path_dir / f"{index}{screenshot.suffix.lower() or '.jpg'}")
            random_action = screenshot.with_name(f"{screenshot.stem}_random_action{screenshot.suffix}")
            if random_action.exists():
                shutil.copy2(random_action, path_dir / f"{index}_random_action{random_action.suffix.lower()}")
        hierarchy = Path(str(action.get("hierarchy", "")))
        if hierarchy.exists():
            shutil.copy2(hierarchy, path_dir / f"{index}{hierarchy.suffix.lower() or '.xml'}")


def _replay_action(device: Any, action: Mapping[str, Any], args: argparse.Namespace) -> None:
    action_type = str(action.get("type", ""))
    if args.dry_run:
        return
    if action_type == "click":
        device.click(int(action["position_x"]), int(action["position_y"]))
    elif action_type == "swipe":
        sx = int(action["press_position_x"])
        sy = int(action["press_position_y"])
        ex = int(action["release_position_x"])
        ey = int(action["release_position_y"])
        if hasattr(device, "swipe_with_coords"):
            device.swipe_with_coords(sx, sy, ex, ey)
        else:
            device.swipe(sx, sy, ex, ey, duration=args.swipe_duration)
    elif action_type == "back":
        device.keyevent("back" if args.device == "Android" else "BACK")
    elif action_type == "wait":
        time.sleep(float(action.get("duration_sec", args.wait_sec) or args.wait_sec))
    time.sleep(args.post_action_wait_sec)


def _restore_state(device: Any, app_name: str, prefix_actions: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> bool:
    try:
        if app_name and not args.skip_start_app:
            device.start_app(app_name)
            time.sleep(args.start_wait_sec)
        for action in prefix_actions:
            _replay_action(device, action, args)
        return True
    except Exception as exc:
        LOGGER.warning("Failed to restore random DFS parent state: %s", exc)
        return False


def _collect_random_step(
    *,
    device: Any,
    output_dir: Path,
    step_index: int,
    run_started_perf: float,
    args: argparse.Namespace,
    random_args: argparse.Namespace,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    step_dir = output_dir / "steps" / f"step_{step_index:04d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    step_started_at = _iso_timestamp()
    step_started_perf = time.perf_counter()
    screenshot_path = step_dir / "1.jpg"
    screenshot_started = time.perf_counter()
    width, height = collector._screenshot(device, screenshot_path)
    screenshot_finished = time.perf_counter()
    hierarchy_started = time.perf_counter()
    hierarchy_path, hierarchy_text = collector._dump_hierarchy(device, args.device, step_dir, 1)
    hierarchy_finished = time.perf_counter()
    boxes = collector._extract_action_boxes(hierarchy_text, args.device, width, height, random_args)
    weights = collector._parse_action_weights(args.action_weights)
    action_type = collector._choose_action(weights)
    if action_type in {"click", "swipe"} and not boxes and not args.fallback_to_screen_point:
        action_type = "wait"

    action_started = time.perf_counter()
    try:
        action_record = collector._execute_action(device, action_type, width, height, boxes, random_args)
    except RuntimeError as exc:
        LOGGER.warning("%s; using wait.", exc)
        action_record = collector._execute_action(device, "wait", width, height, boxes, random_args)
    action_finished = time.perf_counter()
    time.sleep(args.post_action_wait_sec)
    step_finished_perf = time.perf_counter()

    action_record.update(
        {
            "source_task": f"random_dfs_step_{step_index}",
            "screen_width": width,
            "screen_height": height,
            "screenshot": str(screenshot_path),
            "hierarchy": hierarchy_path,
            "candidate_box_count": len(boxes),
            "elapsed_sec": round(action_finished - action_started, 4),
            "action_elapsed_sec": round(action_finished - action_started, 4),
            "step_elapsed_sec": round(step_finished_perf - step_started_perf, 4),
            "screenshot_elapsed_sec": round(screenshot_finished - screenshot_started, 4),
            "hierarchy_elapsed_sec": round(hierarchy_finished - hierarchy_started, 4),
            "step_started_at": step_started_at,
            "step_finished_at": _iso_timestamp(),
            "T0": round(step_started_perf - run_started_perf, 4),
            "T1": round(screenshot_finished - run_started_perf, 4),
            "T2": round(hierarchy_finished - run_started_perf, 4),
            "T3": round(action_started - run_started_perf, 4),
            "T4": round(action_finished - run_started_perf, 4),
            "T5": round(action_finished - run_started_perf, 4),
            "T6": round(step_finished_perf - run_started_perf, 4),
        }
    )
    collector._annotate_action(screenshot_path, step_dir, 1, action_record)
    return action_record, collector._build_react_item(step_index, action_record)


def run_random_sequence(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir or _default_output_dir(args)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started_at = _iso_timestamp()
    run_started_perf = time.perf_counter()
    path_metrics: List[Mapping[str, Any]] = []

    for path_index in range(1, args.collect_number + 1):
        path_dir = output_dir / "paths" / f"path_{path_index:04d}"
        metrics_path = path_dir / "path_metrics.json"
        seed = None if args.seed is None else args.seed + path_index - 1
        cargs = _collector_args(
            args,
            output_dir=path_dir,
            metrics_output_path=metrics_path,
            steps=args.depth,
            seed=seed,
            experiment_tag="random_sequence",
        )
        collector.collect_random_trace(cargs)
        path_metrics.append(_normalize_path_metrics(_read_json(metrics_path), path_dir=path_dir))

    run_finished_at = _iso_timestamp()
    metrics = _aggregate_run_metrics(
        args=args,
        output_dir=output_dir,
        method="random_sequence",
        path_metrics=path_metrics,
        run_started_at=run_started_at,
        run_finished_at=run_finished_at,
        run_wall_time_sec=time.perf_counter() - run_started_perf,
    )
    _write_json(output_dir / "trace_meta.json", {"method": "random_sequence", "paths": len(path_metrics)})
    return metrics


def run_random_dfs(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir or _default_output_dir(args)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        random.seed(args.seed)
    random_args = _collector_args(
        args,
        output_dir=output_dir,
        metrics_output_path=output_dir / "metrics.json",
        steps=args.depth,
        seed=args.seed,
        experiment_tag="random_dfs",
    )
    app_start_name = _resolve_app_start_name(args.app_name)
    device = collector._create_device(args.device, args.adb_endpoint)
    run_started_at = _iso_timestamp()
    run_started_perf = time.perf_counter()
    path_metrics: List[Mapping[str, Any]] = []
    counters = {"path": 0, "step": 0, "restore": 0, "restore_success": 0}

    def save_path(actions: Sequence[Mapping[str, Any]], reacts: Sequence[Mapping[str, Any]], status: str) -> None:
        counters["path"] += 1
        container = "paths" if status == "complete" else "partial_paths"
        path_dir = output_dir / container / f"path_{counters['path']:04d}"
        path_dir.mkdir(parents=True, exist_ok=True)
        _copy_step_artifacts(path_dir, actions)
        _write_path_payload(path_dir, args.app_name, actions, reacts)
        step_durations = [float(item.get("step_elapsed_sec", 0.0) or 0.0) for item in actions]
        path_metrics.append(
            {
                "status": "finished" if status == "complete" else "partial",
                "step_count": len(actions),
                "avg_step_time_sec": _safe_mean(step_durations),
                "p50_step_time_sec": _safe_mean(step_durations),
                "p90_step_time_sec": max(step_durations) if step_durations else 0.0,
                "complete_path_count": 1 if status == "complete" else 0,
                "partial_path_count": 1 if status == "partial" else 0,
                "backtrack_count": counters["restore"],
                "final_backtrack_success_rate": _safe_rate(counters["restore_success"], counters["restore"]),
                "timing_traces": [
                    {
                        "phase": "random_dfs_step",
                        "step_index": idx,
                        "action_type": item.get("type"),
                        "step_elapsed_sec": item.get("step_elapsed_sec"),
                        "action_elapsed_sec": item.get("action_elapsed_sec"),
                    }
                    for idx, item in enumerate(actions, 1)
                ],
            }
        )

    def dfs(prefix_actions: List[Mapping[str, Any]], prefix_reacts: List[Mapping[str, Any]], depth: int) -> None:
        if counters["path"] >= args.collect_number:
            return
        if depth >= args.depth:
            save_path(prefix_actions, prefix_reacts, "complete")
            return

        expanded = 0
        for _ in range(args.breadth):
            if counters["path"] >= args.collect_number:
                return
            counters["restore"] += 1
            if _restore_state(device, app_start_name, prefix_actions, args):
                counters["restore_success"] += 1
            else:
                if prefix_actions:
                    save_path(prefix_actions, prefix_reacts, "partial")
                continue
            counters["step"] += 1
            action, react = _collect_random_step(
                device=device,
                output_dir=output_dir,
                step_index=counters["step"],
                run_started_perf=run_started_perf,
                args=args,
                random_args=random_args,
            )
            expanded += 1
            dfs([*prefix_actions, action], [*prefix_reacts, react], depth + 1)
        if expanded == 0 and prefix_actions and counters["path"] < args.collect_number:
            save_path(prefix_actions, prefix_reacts, "partial")

    dfs([], [], 0)
    run_finished_at = _iso_timestamp()
    metrics = _aggregate_run_metrics(
        args=args,
        output_dir=output_dir,
        method="random_dfs",
        path_metrics=path_metrics,
        run_started_at=run_started_at,
        run_finished_at=run_finished_at,
        run_wall_time_sec=time.perf_counter() - run_started_perf,
        extra={
            "backtrack_count": counters["restore"],
            "final_backtrack_success_rate": _safe_rate(counters["restore_success"], counters["restore"]),
            "random_dfs_restore_count": counters["restore"],
            "random_dfs_restore_success_rate": _safe_rate(counters["restore_success"], counters["restore"]),
        },
    )
    _write_json(
        output_dir / "trace_meta.json",
        {
            "method": "random_dfs",
            "paths": counters["path"],
            "restore_count": counters["restore"],
            "restore_success": counters["restore_success"],
        },
    )
    return metrics


def summarize_methods(input_root: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    comparison_dir = _repo_root() / "auto_explore" / "comparison"
    if str(comparison_dir) not in sys.path:
        sys.path.insert(0, str(comparison_dir))
    from summarize_comparison import correctness_score, safe_float, safe_int

    output = output_dir or input_root
    methods: Dict[str, Any] = {}
    for method_dir in sorted(child for child in input_root.iterdir() if child.is_dir()):
        runs = []
        for run_dir in sorted(child for child in method_dir.iterdir() if child.is_dir() and child.name.startswith("run_")):
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                continue
            metrics = _read_json(metrics_path)
            eval_summary = _read_json(run_dir / "eval_summary.json") if run_dir.joinpath("eval_summary.json").exists() else {}
            averages = eval_summary.get("averages", {}) if isinstance(eval_summary.get("averages", {}), Mapping) else {}
            runs.append(
                {
                    "run_dir": str(run_dir),
                    "metrics": metrics,
                    "eval_summary": eval_summary,
                    "correctness_score": correctness_score(eval_summary),
                    "trajectory_completeness_score": safe_float(averages.get("trajectory_completeness_score")),
                    "image_coherence_score": safe_float(averages.get("image_coherence_score")),
                    "task_operation_match_score": safe_float(averages.get("task_operation_match_score")),
                    "eval_sample_count": safe_int(eval_summary.get("sample_count")),
                    "eval_error_count": safe_int(eval_summary.get("error_count")),
                }
            )

        aggregate = {
            "run_count": len(runs),
            "correctness_score": _safe_mean(run["correctness_score"] for run in runs),
            "trajectory_completeness_score": _safe_mean(run["trajectory_completeness_score"] for run in runs),
            "image_coherence_score": _safe_mean(run["image_coherence_score"] for run in runs),
            "task_operation_match_score": _safe_mean(run["task_operation_match_score"] for run in runs),
            "run_wall_time_sec": _safe_mean(float(run["metrics"].get("run_wall_time_sec", 0.0) or 0.0) for run in runs),
            "step_count": _safe_mean(float(run["metrics"].get("step_count", 0.0) or 0.0) for run in runs),
            "complete_path_count": _safe_mean(float(run["metrics"].get("complete_path_count", 0.0) or 0.0) for run in runs),
            "partial_path_count": _safe_mean(float(run["metrics"].get("partial_path_count", 0.0) or 0.0) for run in runs),
            "total_saved_trace_count": _safe_mean(float(run["metrics"].get("total_saved_trace_count", 0.0) or 0.0) for run in runs),
            "paths_per_hour": _safe_mean(float(run["metrics"].get("paths_per_hour", 0.0) or 0.0) for run in runs),
            "seconds_per_complete_path": _safe_mean(float(run["metrics"].get("seconds_per_complete_path", 0.0) or 0.0) for run in runs),
            "explorer_call_count": _safe_mean(float(run["metrics"].get("explorer_call_count", 0.0) or 0.0) for run in runs),
            "decider_call_count": _safe_mean(float(run["metrics"].get("decider_call_count", 0.0) or 0.0) for run in runs),
            "backtrack_count": _safe_mean(float(run["metrics"].get("backtrack_count", 0.0) or 0.0) for run in runs),
            "final_backtrack_success_rate": _safe_mean(float(run["metrics"].get("final_backtrack_success_rate", 0.0) or 0.0) for run in runs),
            "eval_sample_count": sum(run["eval_sample_count"] for run in runs),
            "eval_error_count": sum(run["eval_error_count"] for run in runs),
        }
        methods[method_dir.name] = {"method": method_dir.name, "runs": runs, "aggregate": aggregate}

    payload = {"input_root": str(input_root), "methods": methods}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "model_vs_random_summary.json", payload)

    fields = [
        "method",
        "run_count",
        "correctness_score",
        "trajectory_completeness_score",
        "image_coherence_score",
        "task_operation_match_score",
        "run_wall_time_sec",
        "step_count",
        "complete_path_count",
        "partial_path_count",
        "total_saved_trace_count",
        "paths_per_hour",
        "seconds_per_complete_path",
        "explorer_call_count",
        "decider_call_count",
        "backtrack_count",
        "final_backtrack_success_rate",
        "eval_sample_count",
        "eval_error_count",
    ]
    rows = []
    for method, summary in methods.items():
        row = {"method": method, **summary["aggregate"]}
        rows.append(row)
    with (output / "model_vs_random_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)
    md_lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        md_lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    (output / "model_vs_random_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run random mobile exploration baselines")
    parser.add_argument("--mode", choices=["sequence", "dfs", "summarize"], required=True)
    parser.add_argument("--app_name", type=str, default="")
    parser.add_argument("--device", choices=["Android", "Harmony"], default="Android")
    parser.add_argument("--adb_endpoint", type=str, default="")
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--breadth", type=int, default=8)
    parser.add_argument("--collect_number", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip_start_app", action="store_true")
    parser.add_argument("--action_weights", type=str, default="click=0.8,swipe=0.2,back=0,wait=0")
    parser.add_argument("--box_source", choices=["clickable", "all"], default="clickable")
    parser.add_argument("--min_box_area", type=int, default=64)
    parser.add_argument("--max_box_area_ratio", type=float, default=0.92)
    parser.add_argument("--box_point_inset_ratio", type=float, default=0.18)
    parser.add_argument("--min_swipe_box_area_ratio", type=float, default=0.12)
    parser.add_argument("--fallback_to_screen_point", action="store_true")
    parser.add_argument("--margin_ratio", type=float, default=0.06)
    parser.add_argument("--min_swipe_distance_ratio", type=float, default=0.28)
    parser.add_argument("--swipe_duration", type=float, default=0.2)
    parser.add_argument("--wait_sec", type=float, default=1.0)
    parser.add_argument("--start_wait_sec", type=float, default=1.5)
    parser.add_argument("--post_action_wait_sec", type=float, default=1.0)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()
    if args.mode == "summarize":
        if not args.output_dir:
            raise ValueError("--output_dir is required for summarize mode")
        summarize_methods(Path(args.output_dir).resolve())
        return
    if args.depth <= 0:
        raise ValueError("--depth must be > 0")
    if args.breadth <= 0:
        raise ValueError("--breadth must be > 0")
    if args.collect_number <= 0:
        raise ValueError("--collect_number must be > 0")
    if args.mode == "sequence":
        run_random_sequence(args)
    elif args.mode == "dfs":
        run_random_dfs(args)


if __name__ == "__main__":
    main()
