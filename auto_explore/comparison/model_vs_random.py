from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _src_root() -> Path:
    return _repo_root() / "auto_explore" / "src"


if str(_src_root()) not in sys.path:
    sys.path.insert(0, str(_src_root()))
if str(_repo_root()) not in sys.path:
    sys.path.insert(0, str(_repo_root()))

from random_explore.runner import summarize_methods


METHODS = ("autosearch", "random_sequence", "random_dfs")


def _default_judge_base_url() -> str:
    explicit = os.getenv("AUTO_EXPLORE_EVAL_BASE_URL", "").strip()
    if explicit:
        return explicit
    explorer = os.getenv("EXPLORER_BASE_URL", "").strip()
    if explorer:
        return explorer
    return os.getenv("OPENROUTER_BASE_URL", "").strip()


def _default_judge_api_key() -> str:
    return (
        os.getenv("AUTO_EXPLORE_EVAL_API_KEY", "").strip()
        or os.getenv("EXPLORER_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
    )


def _default_judge_model() -> str:
    return os.getenv("AUTO_EXPLORE_EVAL_MODEL", "").strip() or os.getenv("EXPLORER_MODEL", "").strip()


def _default_enable_thinking() -> str:
    explicit = os.getenv("AUTO_EXPLORE_EVAL_ENABLE_THINKING", "").strip().lower()
    if explicit in {"on", "off"}:
        return explicit
    explorer_disable = os.getenv("EXPLORER_DISABLE_THINKING", "").strip().lower()
    if explorer_disable in {"1", "true", "yes", "on"}:
        return "off"
    if explorer_disable in {"0", "false", "no", "off"}:
        return "on"
    return "on"


def _default_request_timeout() -> float:
    raw_value = os.getenv("AUTO_EXPLORE_EVAL_REQUEST_TIMEOUT_SEC", "300").strip()
    try:
        return float(raw_value)
    except ValueError:
        return 300.0


def _safe_name(value: str) -> str:
    cleaned = "".join("_" if char in '\\/:*?"<>| ' else char for char in value.strip())
    return cleaned or "app"


def _default_output_root(app_name: str) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return _repo_root() / "auto_explore" / "results" / "model_vs_random" / f"{timestamp}_{_safe_name(app_name)}"


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(_src_root()), str(_repo_root())]
    existing = env.get("PYTHONPATH", "")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _terminate_child(process: subprocess.Popen[bytes], *, reason: str) -> None:
    if process.poll() is not None:
        return
    print(f"[model-vs-random] terminating child process: {reason}", flush=True)
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print("[model-vs-random] killing unresponsive child process", flush=True)
        process.kill()
        process.wait(timeout=5)


def _run_child(cmd: List[str], *, env: dict[str, str], timeout_seconds: Optional[float] = None) -> None:
    process = subprocess.Popen(cmd, cwd=str(_repo_root()), env=env)
    started_at = time.monotonic()
    while True:
        try:
            return_code = process.wait(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if timeout_seconds and timeout_seconds > 0 and time.monotonic() - started_at >= timeout_seconds:
                _terminate_child(process, reason=f"timeout after {timeout_seconds:.0f}s")
                raise subprocess.TimeoutExpired(cmd, timeout_seconds)
        except KeyboardInterrupt:
            _terminate_child(process, reason="keyboard interrupt")
            raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, cmd)


def _eval_child_timeout(args: argparse.Namespace) -> float:
    raw_value = os.getenv("AUTO_EXPLORE_EVAL_CHILD_TIMEOUT_SEC", "").strip()
    if raw_value:
        try:
            return float(raw_value)
        except ValueError:
            return 0.0
    if args.eval_max_samples > 0 and args.request_timeout > 0:
        return args.eval_max_samples * args.request_timeout + 120.0
    return 0.0


def _autosearch_cmd(args: argparse.Namespace, run_dir: Path) -> List[str]:
    data_dir = run_dir / "data"
    return [
        args.python_executable,
        "-m",
        "auto_explore.cli.auto_search",
        "--app_name",
        args.app_name,
        "--depth",
        str(args.depth),
        "--breadth",
        str(args.breadth),
        "--collect_number",
        str(args.collect_number),
        "--device",
        args.device,
        "--adb_endpoint",
        args.adb_endpoint,
        "--decider_base_url",
        args.decider_base_url,
        "--decider_api_key",
        args.decider_api_key,
        "--decider_model",
        args.decider_model,
        "--openrouter_base_url",
        args.openrouter_base_url,
        "--openrouter_api_key",
        args.openrouter_api_key,
        "--explorer_model",
        args.explorer_model,
        "--explorer_disable_thinking",
        args.explorer_disable_thinking,
        "--use_qwen3",
        args.use_qwen3,
        "--allow_hierarchy_text_decider",
        args.allow_hierarchy_text_decider,
        "--data_dir",
        str(data_dir),
        "--metrics_output_path",
        str(run_dir / "metrics.json"),
        "--experiment_tag",
        "autosearch",
        "--enable_ui_semantic_collect",
        args.enable_ui_semantic_collect,
        "--ui_collect_async",
        args.ui_collect_async,
        "--ui_collect_queue_size",
        str(args.ui_collect_queue_size),
        "--ui_collect_drain_on_exit",
        args.ui_collect_drain_on_exit,
        "--ui_collect_drain_timeout_sec",
        str(args.ui_collect_drain_timeout_sec),
        "--ui_collect_use_vlm",
        args.ui_collect_use_vlm,
        "--ui_collect_vlm_text_only",
        args.ui_collect_vlm_text_only,
        "--ui_collect_vlm_model",
        args.ui_collect_vlm_model,
        "--ui_collect_base_url",
        args.ui_collect_base_url or args.openrouter_base_url,
        "--ui_collect_api_key",
        args.ui_collect_api_key or args.openrouter_api_key,
        "--ui_collect_max_items",
        str(args.ui_collect_max_items),
        "--ui_collect_max_vlm_calls",
        str(args.ui_collect_max_vlm_calls),
        "--ui_collect_min_area",
        str(args.ui_collect_min_area),
        "--bbox_iou_threshold",
        str(args.bbox_iou_threshold),
        "--bbox_center_dist_ratio",
        str(args.bbox_center_dist_ratio),
        "--bbox_area_ratio_min",
        str(args.bbox_area_ratio_min),
        "--bbox_area_ratio_max",
        str(args.bbox_area_ratio_max),
        "--popup_dismiss_max_attempts",
        str(args.popup_dismiss_max_attempts),
    ]


def _random_cmd(args: argparse.Namespace, method: str, run_dir: Path, seed: int) -> List[str]:
    mode = "sequence" if method == "random_sequence" else "dfs"
    return [
        args.python_executable,
        "-m",
        "random_explore.runner",
        "--mode",
        mode,
        "--app_name",
        args.app_name,
        "--depth",
        str(args.depth),
        "--breadth",
        str(args.breadth),
        "--collect_number",
        str(args.collect_number),
        "--device",
        args.device,
        "--adb_endpoint",
        args.adb_endpoint,
        "--output_dir",
        str(run_dir),
        "--seed",
        str(seed),
        "--action_weights",
        args.random_action_weights,
        "--box_source",
        args.random_box_source,
        "--min_box_area",
        str(args.random_min_box_area),
        "--max_box_area_ratio",
        str(args.random_max_box_area_ratio),
        "--box_point_inset_ratio",
        str(args.random_box_point_inset_ratio),
        "--min_swipe_box_area_ratio",
        str(args.random_min_swipe_box_area_ratio),
        "--margin_ratio",
        str(args.random_margin_ratio),
        "--min_swipe_distance_ratio",
        str(args.random_min_swipe_distance_ratio),
        "--swipe_duration",
        str(args.random_swipe_duration),
        "--wait_sec",
        str(args.random_wait_sec),
        "--start_wait_sec",
        str(args.start_wait_sec),
        "--post_action_wait_sec",
        str(args.random_post_action_wait_sec),
    ] + (["--fallback_to_screen_point"] if args.random_fallback_to_screen_point else [])


def _eval_cmd(args: argparse.Namespace, run_dir: Path) -> List[str]:
    return [
        args.python_executable,
        "-m",
        "auto_explore.eval.cli",
        "--input_path",
        str(run_dir),
        "--target_level",
        "paths",
        "--judge_mode",
        "path_multimodal",
        "--judge_base_url",
        args.judge_base_url,
        "--judge_api_key",
        args.judge_api_key,
        "--judge_model",
        args.judge_model,
        "--max_samples",
        str(args.eval_max_samples),
        "--max_tokens",
        str(args.max_tokens),
        "--request_timeout",
        str(args.request_timeout),
        "--enable_thinking",
        args.enable_thinking,
        "--continue_on_error",
        args.continue_on_error,
        "--output_path",
        str(run_dir / "eval_summary.json"),
    ]


def _selected_methods(args: argparse.Namespace) -> List[str]:
    if not args.method:
        return list(METHODS)
    selected = []
    for method in args.method:
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        selected.append(method)
    return selected


def run(args: argparse.Namespace) -> Path:
    if not args.openrouter_api_key:
        raise ValueError("Please provide --openrouter_api_key or set OPENROUTER_API_KEY")
    if not args.judge_model:
        raise ValueError("Please provide --judge_model or set AUTO_EXPLORE_EVAL_MODEL")
    if not args.judge_api_key:
        raise ValueError("Please provide --judge_api_key, AUTO_EXPLORE_EVAL_API_KEY, or OPENROUTER_API_KEY")
    output_root = args.output_root.resolve() if args.output_root else _default_output_root(args.app_name)
    output_root.mkdir(parents=True, exist_ok=True)
    env = _build_env()
    methods = _selected_methods(args)
    print(f"[model-vs-random] output root: {output_root}", flush=True)
    print(f"[model-vs-random] methods: {', '.join(methods)}", flush=True)

    for method in methods:
        for run_index in range(1, args.repeats + 1):
            run_dir = output_root / method / f"run_{run_index:03d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            seed = args.seed + run_index - 1
            if method == "autosearch":
                cmd = _autosearch_cmd(args, run_dir)
            else:
                cmd = _random_cmd(args, method, run_dir, seed)
            print(f"[model-vs-random] collect start: {method}/{run_dir.name}", flush=True)
            _run_child(cmd, env=env)
            print(f"[model-vs-random] collect done: {method}/{run_dir.name}", flush=True)
            if args.skip_eval:
                continue
            eval_path = run_dir / "eval_summary.json"
            if eval_path.exists() and not args.force_eval:
                print(f"[model-vs-random] eval skip existing: {method}/{run_dir.name}", flush=True)
                continue
            print(f"[model-vs-random] eval start: {method}/{run_dir.name}", flush=True)
            _run_child(_eval_cmd(args, run_dir), env=env, timeout_seconds=_eval_child_timeout(args))
            print(f"[model-vs-random] eval done: {method}/{run_dir.name}", flush=True)

    summarize_methods(output_root)
    print(f"[model-vs-random] summary written: {output_root}", flush=True)
    return output_root


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare AutoSearch against random exploration baselines")
    parser.add_argument("--app_name", type=str, required=True)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--breadth", type=int, default=8)
    parser.add_argument("--collect_number", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--python-executable", type=str, default=sys.executable)
    parser.add_argument("--method", action="append", default=[], help="Run one method: autosearch, random_sequence, random_dfs")

    parser.add_argument("--device", choices=["Android", "Harmony"], default="Android")
    parser.add_argument("--adb_endpoint", type=str, default="")
    parser.add_argument("--start_wait_sec", type=float, default=1.5)

    parser.add_argument("--decider_base_url", type=str, default=os.getenv("AUTO_EXPLORE_DECIDER_BASE_URL", ""))
    parser.add_argument("--decider_api_key", type=str, default=os.getenv("DECIDER_API_KEY", ""))
    parser.add_argument("--decider_model", type=str, default=os.getenv("AUTO_EXPLORE_DECIDER_MODEL", "MobiMind-1.5-4B"))
    parser.add_argument("--openrouter_base_url", type=str, default=os.getenv("AUTO_EXPLORE_EXPLORER_BASE_URL", ""))
    parser.add_argument("--openrouter_api_key", type=str, default=os.getenv("AUTO_EXPLORE_EXPLORER_API_KEY", os.getenv("OPENROUTER_API_KEY", "")))
    parser.add_argument("--explorer_model", type=str, default=os.getenv("AUTO_EXPLORE_EXPLORER_MODEL", "qwen/qwen3-vl-235b-a22b-instruct"))
    parser.add_argument("--explorer_disable_thinking", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_EXPLORER_DISABLE_THINKING", "on"))
    parser.add_argument("--use_qwen3", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_USE_QWEN3", "on"))
    parser.add_argument("--allow_hierarchy_text_decider", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_ALLOW_HIERARCHY_TEXT_DECIDER", "on"))
    parser.add_argument("--enable_ui_semantic_collect", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_ENABLE_UI_SEMANTIC_COLLECT", "off"))
    parser.add_argument("--ui_collect_async", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_UI_COLLECT_ASYNC", "on"))
    parser.add_argument("--ui_collect_queue_size", type=int, default=int(os.getenv("AUTO_EXPLORE_UI_COLLECT_QUEUE_SIZE", "8")))
    parser.add_argument("--ui_collect_drain_on_exit", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_UI_COLLECT_DRAIN_ON_EXIT", "on"))
    parser.add_argument("--ui_collect_drain_timeout_sec", type=int, default=int(os.getenv("AUTO_EXPLORE_UI_COLLECT_DRAIN_TIMEOUT_SEC", "180")))
    parser.add_argument("--ui_collect_use_vlm", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_UI_COLLECT_USE_VLM", "on"))
    parser.add_argument("--ui_collect_vlm_text_only", choices=["on", "off"], default=os.getenv("AUTO_EXPLORE_UI_COLLECT_VLM_TEXT_ONLY", "off"))
    parser.add_argument("--ui_collect_vlm_model", type=str, default=os.getenv("AUTO_EXPLORE_UI_COLLECT_VLM_MODEL", "qwen/qwen3-vl-30b-a3b-instruct"))
    parser.add_argument("--ui_collect_base_url", type=str, default=os.getenv("AUTO_EXPLORE_UI_COLLECT_BASE_URL", ""))
    parser.add_argument("--ui_collect_api_key", type=str, default=os.getenv("AUTO_EXPLORE_UI_COLLECT_API_KEY", ""))
    parser.add_argument("--ui_collect_max_items", type=int, default=int(os.getenv("AUTO_EXPLORE_UI_COLLECT_MAX_ITEMS", "32")))
    parser.add_argument("--ui_collect_max_vlm_calls", type=int, default=int(os.getenv("AUTO_EXPLORE_UI_COLLECT_MAX_VLM_CALLS", "12")))
    parser.add_argument("--ui_collect_min_area", type=int, default=int(os.getenv("AUTO_EXPLORE_UI_COLLECT_MIN_AREA", "16")))
    parser.add_argument("--bbox_iou_threshold", type=float, default=float(os.getenv("AUTO_EXPLORE_BBOX_IOU_THRESHOLD", "0.1")))
    parser.add_argument("--bbox_center_dist_ratio", type=float, default=float(os.getenv("AUTO_EXPLORE_BBOX_CENTER_DIST_RATIO", "0.15")))
    parser.add_argument("--bbox_area_ratio_min", type=float, default=float(os.getenv("AUTO_EXPLORE_BBOX_AREA_RATIO_MIN", "0.3")))
    parser.add_argument("--bbox_area_ratio_max", type=float, default=float(os.getenv("AUTO_EXPLORE_BBOX_AREA_RATIO_MAX", "3.0")))
    parser.add_argument("--popup_dismiss_max_attempts", type=int, default=int(os.getenv("AUTO_EXPLORE_POPUP_DISMISS_MAX_ATTEMPTS", "2")))

    parser.add_argument("--random_action_weights", type=str, default="click=0.8,swipe=0.2,back=0,wait=0")
    parser.add_argument("--random_box_source", choices=["clickable", "all"], default="clickable")
    parser.add_argument("--random_min_box_area", type=int, default=64)
    parser.add_argument("--random_max_box_area_ratio", type=float, default=0.92)
    parser.add_argument("--random_box_point_inset_ratio", type=float, default=0.18)
    parser.add_argument("--random_min_swipe_box_area_ratio", type=float, default=0.12)
    parser.add_argument("--random_fallback_to_screen_point", action="store_true")
    parser.add_argument("--random_margin_ratio", type=float, default=0.06)
    parser.add_argument("--random_min_swipe_distance_ratio", type=float, default=0.28)
    parser.add_argument("--random_swipe_duration", type=float, default=0.2)
    parser.add_argument("--random_wait_sec", type=float, default=1.0)
    parser.add_argument("--random_post_action_wait_sec", type=float, default=1.0)

    parser.add_argument("--judge_base_url", type=str, default=_default_judge_base_url())
    parser.add_argument("--judge_api_key", type=str, default=_default_judge_api_key())
    parser.add_argument("--judge_model", type=str, default=_default_judge_model())
    parser.add_argument("--eval_max_samples", type=int, default=100)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--request_timeout", type=float, default=_default_request_timeout())
    parser.add_argument("--enable_thinking", choices=["on", "off"], default=_default_enable_thinking())
    parser.add_argument("--continue_on_error", choices=["on", "off"], default="on")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--force_eval", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
