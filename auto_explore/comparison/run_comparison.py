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
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from auto_explore.cli.ablation_runner import default_experiments, run_ablation
from summarize_comparison import COMPARISON_EXPERIMENTS, build_comparison, write_comparison_outputs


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
    print(f"[comparison] terminating child process: {reason}", flush=True)
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print("[comparison] killing unresponsive child process", flush=True)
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
    if args.max_samples > 0 and args.request_timeout > 0:
        return args.max_samples * args.request_timeout + 120.0
    return 0.0


def _resolve_base_args(args: argparse.Namespace) -> List[str]:
    if args.manifest:
        return []
    if args.base_args and args.base_args[0] == "--":
        return args.base_args[1:]
    return list(args.base_args)


def _app_name_from_args(base_args: List[str], manifest: str) -> str:
    if "--app_name" in base_args:
        index = base_args.index("--app_name")
        if index + 1 < len(base_args):
            return base_args[index + 1]
    if manifest:
        try:
            import json

            payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
            if "app_name" in payload:
                return str(payload["app_name"])
        except Exception:
            pass
    return "comparison"


def _safe_name(value: str) -> str:
    forbidden = '\\/:*?"<>| '
    cleaned = "".join("_" if char in forbidden else char for char in value.strip())
    return cleaned or "comparison"


def _default_output_root(app_name: str) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return _repo_root() / "auto_explore" / "results" / "comparison" / f"{timestamp}_{_safe_name(app_name)}"


def _selected_experiments(names: List[str] | None = None):
    experiments = default_experiments()
    if names:
        wanted = set(names)
        selected = [experiment for experiment in experiments if experiment.name in wanted]
        found = {experiment.name for experiment in selected}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"Unknown experiment name(s): {', '.join(missing)}")
        return selected

    wanted = set(COMPARISON_EXPERIMENTS)
    return [experiment for experiment in experiments if experiment.name in wanted]


def _run_missing_eval(args: argparse.Namespace, output_root: Path) -> None:
    if not args.judge_model:
        raise ValueError("Please provide --judge-model or set AUTO_EXPLORE_EVAL_MODEL / EXPLORER_MODEL before auto evaluation")
    if not args.judge_api_key:
        raise ValueError("Please provide --judge-api-key, AUTO_EXPLORE_EVAL_API_KEY, EXPLORER_API_KEY, or OPENROUTER_API_KEY")

    env = _build_env()
    metrics_paths = sorted(output_root.glob("*/run_*/metrics.json"))
    print(f"[comparison] stage 2/3 eval: {len(metrics_paths)} run(s)", flush=True)
    for eval_index, metrics_path in enumerate(metrics_paths, 1):
        run_dir = metrics_path.parent
        eval_output = run_dir / "eval_summary.json"
        if eval_output.exists() and not args.force_eval:
            print(
                f"[comparison]   eval {eval_index}/{len(metrics_paths)} skip existing: {run_dir}",
                flush=True,
            )
            continue
        experiment_name = run_dir.parent.name
        print(
            f"[comparison]   eval {eval_index}/{len(metrics_paths)} start: {experiment_name}/{run_dir.name}",
            flush=True,
        )
        cmd = [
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
            str(args.max_samples),
            "--max_tokens",
            str(args.max_tokens),
            "--request_timeout",
            str(args.request_timeout),
            "--enable_thinking",
            args.enable_thinking,
            "--continue_on_error",
            args.continue_on_error,
            "--output_path",
            str(eval_output),
        ]
        _run_child(cmd, env=env, timeout_seconds=_eval_child_timeout(args))
        print(
            f"[comparison]   eval {eval_index}/{len(metrics_paths)} done: {eval_output}",
            flush=True,
        )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Auto Explore semantic/backtrack on/off comparison")
    parser.add_argument("--manifest", type=str, default="", help="JSON manifest forwarded to ablation_runner")
    parser.add_argument("--output-root", type=Path, default=None, help="Root directory for comparison outputs")
    parser.add_argument("--repeats", type=int, default=1, help="Repeated runs per experiment")
    parser.add_argument("--python-executable", type=str, default=sys.executable, help="Python executable for child runs")
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Run only selected experiment name(s). Repeat this option for multiple experiments.",
    )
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
    parser.add_argument("--force-eval", action="store_true", help="Re-run eval even when eval_summary.json exists")
    parser.add_argument(
        "base_args",
        nargs=argparse.REMAINDER,
        help="Direct auto_search args when --manifest is not provided. Use -- --app_name App --depth 2 --breadth 2 ...",
    )
    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()
    base_args = _resolve_base_args(args)
    if not args.manifest and not base_args:
        raise ValueError("Please provide --manifest or direct auto_search args after --")

    app_name = _app_name_from_args(base_args, args.manifest)
    output_root = args.output_root.resolve() if args.output_root else _default_output_root(app_name)

    if args.manifest:
        from auto_explore.cli.ablation_runner import _base_args_from_manifest, _load_manifest

        base_args = _base_args_from_manifest(_load_manifest(args.manifest))

    selected_experiments = _selected_experiments(args.experiment or None)
    print(f"[comparison] output root: {output_root}", flush=True)
    print(
        "[comparison] selected experiments: "
        + ", ".join(experiment.name for experiment in selected_experiments),
        flush=True,
    )
    print("[comparison] stage 1/3 collection start", flush=True)
    run_ablation(
        base_args=base_args,
        output_root=output_root,
        repeats=args.repeats,
        experiments=selected_experiments,
        python_executable=args.python_executable,
    )
    print("[comparison] stage 1/3 collection done", flush=True)
    _run_missing_eval(args, output_root)
    print("[comparison] stage 3/3 summary start", flush=True)
    payload = build_comparison(output_root)
    write_comparison_outputs(payload, output_root)
    print("[comparison] stage 3/3 summary done", flush=True)
    print(f"Wrote comparison outputs to {output_root}", flush=True)


if __name__ == "__main__":
    main()
