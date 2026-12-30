from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _src_root() -> Path:
    return _repo_root() / "auto_explore" / "src"


def _comparison_root() -> Path:
    return Path(__file__).resolve().parent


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


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(_src_root()) if not existing else f"{_src_root()}{os.pathsep}{existing}"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _terminate_child(process: subprocess.Popen[bytes], *, reason: str) -> None:
    if process.poll() is not None:
        return
    print(f"[eval-existing] terminating child process: {reason}", flush=True)
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print("[eval-existing] killing unresponsive child process", flush=True)
        process.kill()
        process.wait(timeout=5)


def _run(cmd: list[str], *, env: dict[str, str], timeout_seconds: Optional[float] = None) -> None:
    process = subprocess.Popen(cmd, cwd=str(_repo_root()), env=env)
    started_at = time.monotonic()
    while True:
        try:
            return_code = process.wait(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if timeout_seconds and timeout_seconds > 0 and time.monotonic() - started_at >= timeout_seconds:
                _terminate_child(process, reason=f"timeout after {_format_duration(timeout_seconds)}")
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
    if args.max_samples > 0 and args.request_timeout > 0:
        return args.max_samples * args.request_timeout + 120.0
    return 0.0


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _is_trace_dir(path: Path) -> bool:
    return path.is_dir() and path.joinpath("actions.json").exists() and path.joinpath("react.json").exists()


def _trace_containers(run_dir: Path, target_level: str) -> list[tuple[Path, str]]:
    if target_level == "steps":
        return [(run_dir / "steps", "step_"), (run_dir / "data" / "steps", "step_")]
    return [(run_dir / "paths", "path_"), (run_dir / "data" / "paths", "path_")]


def _has_trace_dirs(run_dir: Path, target_level: str) -> bool:
    if _is_trace_dir(run_dir):
        return True
    for container, prefix in _trace_containers(run_dir, target_level):
        if not container.is_dir():
            continue
        if any(child.name.startswith(prefix) and _is_trace_dir(child) for child in container.iterdir()):
            return True
    return False


def _existing_eval_error_count(eval_output: Path) -> Optional[int]:
    if not eval_output.exists():
        return None
    try:
        payload = json.loads(eval_output.read_text(encoding="utf-8-sig"))
    except Exception:
        return -1
    try:
        return int(payload.get("error_count", 0))
    except (TypeError, ValueError):
        return -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate existing Auto Explore comparison results")
    parser.add_argument("--input-root", type=Path, required=True, help="Existing comparison result root")
    parser.add_argument("--python-executable", type=str, default=sys.executable)
    parser.add_argument("--judge-base-url", type=str, default=_default_judge_base_url())
    parser.add_argument("--judge-api-key", type=str, default=_default_judge_api_key())
    parser.add_argument("--judge-model", type=str, default=_default_judge_model())
    parser.add_argument("--max-samples", type=int, default=0, help="Max eval samples per run; 0 means all")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=_default_request_timeout(),
        help="Per judge request timeout in seconds; use 0 to keep the OpenAI SDK default",
    )
    parser.add_argument("--enable-thinking", choices=["on", "off"], default=_default_enable_thinking())
    parser.add_argument("--continue-on-error", choices=["on", "off"], default="on")
    parser.add_argument("--target-level", choices=["auto", "paths", "steps"], default="paths")
    parser.add_argument("--progress-interval", type=int, default=1, help="Print child eval progress every N samples")
    parser.add_argument("--force", action="store_true", help="Overwrite existing eval_summary.json files")
    parser.add_argument("--fail-on-empty", action="store_true", help="Fail instead of skipping runs with no trace samples")
    parser.add_argument("--no-summary", action="store_true", help="Skip summarize_comparison.py")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot_comparison.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    if not args.judge_model:
        raise ValueError("Please provide --judge-model or set AUTO_EXPLORE_EVAL_MODEL / EXPLORER_MODEL")
    if not args.judge_api_key:
        raise ValueError("Please provide --judge-api-key or set AUTO_EXPLORE_EVAL_API_KEY / EXPLORER_API_KEY")

    env = _build_env()
    is_single_run = input_root.joinpath("metrics.json").exists()
    metrics_paths = [input_root / "metrics.json"] if is_single_run else sorted(input_root.glob("*/run_*/metrics.json"))
    if not metrics_paths:
        raise FileNotFoundError(f"No metrics.json or */run_*/metrics.json files found under: {input_root}")

    print(f"[eval-existing] input root: {input_root}", flush=True)
    print(f"[eval-existing] judge base URL: {args.judge_base_url}", flush=True)
    print(f"[eval-existing] judge model: {args.judge_model}", flush=True)
    print(f"[eval-existing] runs: {len(metrics_paths)}", flush=True)

    run_started_at = time.monotonic()
    evaluated_runs = 0
    skipped_runs = 0
    empty_runs = 0
    failed_runs = 0
    evaluated_seconds = 0.0
    progress_interval = max(1, int(args.progress_interval or 1))

    for index, metrics_path in enumerate(metrics_paths, 1):
        run_dir = metrics_path.parent
        eval_output = run_dir / "eval_summary.json"
        label = f"{run_dir.parent.name}/{run_dir.name}"
        if eval_output.exists() and not args.force:
            existing_error_count = _existing_eval_error_count(eval_output)
            if existing_error_count is None:
                pass
            elif existing_error_count == 0:
                skipped_runs += 1
                remaining_runs = len(metrics_paths) - index
                print(f"[eval-existing] {index}/{len(metrics_paths)} skip existing ok: {label}", flush=True)
                print(
                    f"[eval-existing] runs done={evaluated_runs} skipped={skipped_runs} empty={empty_runs} failed={failed_runs} "
                    f"remaining={remaining_runs} elapsed={_format_duration(time.monotonic() - run_started_at)}",
                    flush=True,
                )
                continue
            else:
                reason = "invalid eval_summary.json" if existing_error_count < 0 else f"error_count={existing_error_count}"
                print(f"[eval-existing] {index}/{len(metrics_paths)} rerun existing: {label} ({reason})", flush=True)

        if not _has_trace_dirs(run_dir, args.target_level):
            if args.fail_on_empty:
                raise ValueError(f"No traces found under: {run_dir}")
            empty_runs += 1
            remaining_runs = len(metrics_paths) - index
            print(f"[eval-existing] {index}/{len(metrics_paths)} skip empty: {label}", flush=True)
            print(
                f"[eval-existing] runs done={evaluated_runs} skipped={skipped_runs} empty={empty_runs} failed={failed_runs} "
                f"remaining={remaining_runs} elapsed={_format_duration(time.monotonic() - run_started_at)}",
                flush=True,
            )
            continue

        run_start = time.monotonic()
        print(
            f"[eval-existing] {index}/{len(metrics_paths)} eval start: {label} "
            f"done={evaluated_runs} skipped={skipped_runs} empty={empty_runs} failed={failed_runs}",
            flush=True,
        )
        cmd = [
            args.python_executable,
            "-m",
            "auto_explore.eval.cli",
            "--input_path",
            str(run_dir),
            "--target_level",
            args.target_level,
            "--judge_mode",
            "path_multimodal",
            "--judge_base_url",
            args.judge_base_url,
            "--judge_api_key",
            args.judge_api_key,
            "--judge_model",
            args.judge_model,
            "--max_samples",
            str(args.max_samples),
            "--max_tokens",
            str(args.max_tokens),
            "--request_timeout",
            str(args.request_timeout),
            "--enable_thinking",
            args.enable_thinking,
            "--continue_on_error",
            args.continue_on_error,
            "--progress_interval",
            str(progress_interval),
            "--output_path",
            str(eval_output),
        ]
        try:
            _run(cmd, env=env, timeout_seconds=_eval_child_timeout(args))
        except subprocess.TimeoutExpired:
            failed_runs += 1
            elapsed = time.monotonic() - run_start
            print(
                f"[eval-existing] {index}/{len(metrics_paths)} eval timeout: {label} "
                f"run_elapsed={_format_duration(elapsed)} done={evaluated_runs} "
                f"skipped={skipped_runs} empty={empty_runs} failed={failed_runs}",
                flush=True,
            )
            raise
        except subprocess.CalledProcessError:
            failed_runs += 1
            elapsed = time.monotonic() - run_start
            print(
                f"[eval-existing] {index}/{len(metrics_paths)} eval failed: {label} "
                f"run_elapsed={_format_duration(elapsed)} done={evaluated_runs} "
                f"skipped={skipped_runs} empty={empty_runs} failed={failed_runs}",
                flush=True,
            )
            raise

        run_elapsed = time.monotonic() - run_start
        evaluated_runs += 1
        evaluated_seconds += run_elapsed
        remaining_runs = len(metrics_paths) - index
        avg_run_seconds = evaluated_seconds / evaluated_runs if evaluated_runs else 0.0
        eta_seconds = avg_run_seconds * remaining_runs
        print(
            f"[eval-existing] {index}/{len(metrics_paths)} eval done: {label} "
            f"run_elapsed={_format_duration(run_elapsed)} avg/run={_format_duration(avg_run_seconds)} "
            f"ETA={_format_duration(eta_seconds)} done={evaluated_runs} "
            f"skipped={skipped_runs} empty={empty_runs} failed={failed_runs} remaining={remaining_runs}",
            flush=True,
        )

    if is_single_run and not args.no_summary:
        print("[eval-existing] summary skip: input root is a single run directory", flush=True)
    elif not args.no_summary:
        print("[eval-existing] summary start", flush=True)
        _run(
            [
                args.python_executable,
                str(_comparison_root() / "summarize_comparison.py"),
                "--input-root",
                str(input_root),
            ],
            env=env,
        )
        print("[eval-existing] summary done", flush=True)

    if is_single_run and not args.no_plot:
        print("[eval-existing] plot skip: input root is a single run directory", flush=True)
    elif not args.no_plot:
        print("[eval-existing] plot start", flush=True)
        _run(
            [
                args.python_executable,
                str(_comparison_root() / "plot_comparison.py"),
                "--input-root",
                str(input_root),
            ],
            env=env,
        )
        print("[eval-existing] plot done", flush=True)


if __name__ == "__main__":
    main()
