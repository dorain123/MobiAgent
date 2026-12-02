from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional


PATH_MULTIMODAL_SCORE_FIELDS = (
    "trajectory_completeness_score",
    "image_coherence_score",
    "task_operation_match_score",
)

COMPARISON_PAIRS = (
    ("triple_verify", "E1_no_triple_verify", "E0_full"),
    ("replay_recovery", "E2_no_replay_recovery", "E0_full"),
    ("candidate_dedup", "E3_no_candidate_dedup", "E0_full"),
    ("already_explored_filter", "E4_no_already_explored_filter", "E0_full"),
    ("popup_auto_dismiss", "E7_no_popup_auto_dismiss", "E0_full"),
    ("async_artifact_io", "E8_no_async_artifact_io", "E0_full"),
    ("hierarchy_text_decider", "E10_no_hierarchy_text_decider", "E0_full"),
    ("profile_priority_ordering", "E11_no_profile_priority_ordering", "E0_full"),
    ("unchanged_action_retry", "E12_no_unchanged_action_retry", "E0_full"),
    ("ui_semantic_collect", "U0_ui_collect_off", "U1_ui_collect_on"),
)

COMPARISON_EXPERIMENTS = tuple(
    sorted({experiment for _feature, off, on in COMPARISON_PAIRS for experiment in (off, on)})
)

TABLE_FIELDS = (
    "feature",
    "off_experiment",
    "on_experiment",
    "off_correctness_score",
    "on_correctness_score",
    "score_delta",
    "score_delta_pct",
    "off_run_wall_time_sec",
    "on_run_wall_time_sec",
    "wall_time_delta",
    "wall_time_delta_pct",
    "off_explorer_call_count",
    "on_explorer_call_count",
    "explorer_call_delta",
    "explorer_call_delta_pct",
    "off_decider_call_count",
    "on_decider_call_count",
    "decider_call_delta",
    "decider_call_delta_pct",
    "off_complete_path_count",
    "on_complete_path_count",
    "complete_path_delta",
    "complete_path_delta_pct",
    "eval_sample_count",
    "eval_error_count",
)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def delta_pct(on_value: float, off_value: float) -> Optional[float]:
    if off_value == 0:
        return None
    return (on_value - off_value) / off_value


def correctness_score(eval_summary: Mapping[str, Any]) -> float:
    averages = eval_summary.get("averages", {})
    if not isinstance(averages, Mapping):
        return 0.0
    values = [
        safe_float(averages.get(field), math.nan)
        for field in PATH_MULTIMODAL_SCORE_FIELDS
        if field in averages
    ]
    values = [value for value in values if math.isfinite(value)]
    if values:
        return mean(values)
    if "overall_score" in averages:
        return safe_float(averages.get("overall_score"))
    return 0.0


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return mean(items) if items else 0.0


def _run_dirs(experiment_dir: Path) -> List[Path]:
    if not experiment_dir.is_dir():
        return []
    return sorted(
        child
        for child in experiment_dir.iterdir()
        if child.is_dir() and child.name.startswith("run_") and child.joinpath("metrics.json").exists()
    )


def summarize_experiment(input_root: Path, experiment_name: str) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for run_dir in _run_dirs(input_root / experiment_name):
        metrics = read_json(run_dir / "metrics.json")
        eval_path = run_dir / "eval_summary.json"
        eval_summary = read_json(eval_path) if eval_path.exists() else {}
        eval_sample_count = safe_int(eval_summary.get("sample_count"))
        runs.append(
            {
                "run_dir": str(run_dir),
                "metrics": metrics,
                "eval_summary": eval_summary,
                "correctness_score": correctness_score(eval_summary),
                "eval_sample_count": eval_sample_count,
                "eval_error_count": safe_int(eval_summary.get("error_count")),
                "eval_ready": eval_sample_count > 0,
            }
        )

    evaluated_runs = [run for run in runs if run["eval_ready"]]
    aggregate = {
        "correctness_score": _mean(run["correctness_score"] for run in evaluated_runs),
        "run_wall_time_sec": _mean(safe_float(run["metrics"].get("run_wall_time_sec")) for run in runs),
        "explorer_call_count": _mean(safe_float(run["metrics"].get("explorer_call_count")) for run in runs),
        "decider_call_count": _mean(safe_float(run["metrics"].get("decider_call_count")) for run in runs),
        "complete_path_count": _mean(safe_float(run["metrics"].get("complete_path_count")) for run in runs),
        "eval_sample_count": sum(run["eval_sample_count"] for run in runs),
        "eval_error_count": sum(run["eval_error_count"] for run in runs),
        "evaluated_run_count": len(evaluated_runs),
        "skipped_eval_run_count": len(runs) - len(evaluated_runs),
    }
    return {
        "experiment": experiment_name,
        "run_count": len(runs),
        "runs": runs,
        "aggregate": aggregate,
    }


def _comparison_row(
    *,
    feature: str,
    off_experiment: str,
    on_experiment: str,
    summaries: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    off = summaries.get(off_experiment, {}).get("aggregate", {})
    on = summaries.get(on_experiment, {}).get("aggregate", {})

    off_score = safe_float(off.get("correctness_score"))
    on_score = safe_float(on.get("correctness_score"))
    off_wall = safe_float(off.get("run_wall_time_sec"))
    on_wall = safe_float(on.get("run_wall_time_sec"))
    off_explorer = safe_float(off.get("explorer_call_count"))
    on_explorer = safe_float(on.get("explorer_call_count"))
    off_decider = safe_float(off.get("decider_call_count"))
    on_decider = safe_float(on.get("decider_call_count"))
    off_complete = safe_float(off.get("complete_path_count"))
    on_complete = safe_float(on.get("complete_path_count"))

    return {
        "feature": feature,
        "off_experiment": off_experiment,
        "on_experiment": on_experiment,
        "off_correctness_score": off_score,
        "on_correctness_score": on_score,
        "score_delta": on_score - off_score,
        "score_delta_pct": delta_pct(on_score, off_score),
        "off_run_wall_time_sec": off_wall,
        "on_run_wall_time_sec": on_wall,
        "wall_time_delta": on_wall - off_wall,
        "wall_time_delta_pct": delta_pct(on_wall, off_wall),
        "off_explorer_call_count": off_explorer,
        "on_explorer_call_count": on_explorer,
        "explorer_call_delta": on_explorer - off_explorer,
        "explorer_call_delta_pct": delta_pct(on_explorer, off_explorer),
        "off_decider_call_count": off_decider,
        "on_decider_call_count": on_decider,
        "decider_call_delta": on_decider - off_decider,
        "decider_call_delta_pct": delta_pct(on_decider, off_decider),
        "off_complete_path_count": off_complete,
        "on_complete_path_count": on_complete,
        "complete_path_delta": on_complete - off_complete,
        "complete_path_delta_pct": delta_pct(on_complete, off_complete),
        "eval_sample_count": safe_int(off.get("eval_sample_count")) + safe_int(on.get("eval_sample_count")),
        "eval_error_count": safe_int(off.get("eval_error_count")) + safe_int(on.get("eval_error_count")),
    }


def build_comparison(input_root: Path) -> Dict[str, Any]:
    summaries = {
        experiment: summarize_experiment(input_root, experiment)
        for experiment in COMPARISON_EXPERIMENTS
    }
    rows = [
        _comparison_row(
            feature=feature,
            off_experiment=off_experiment,
            on_experiment=on_experiment,
            summaries=summaries,
        )
        for feature, off_experiment, on_experiment in COMPARISON_PAIRS
    ]
    return {
        "input_root": str(input_root),
        "experiments": summaries,
        "comparisons": rows,
    }


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_comparison_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows = list(payload.get("comparisons", []))
    with (output_dir / "comparison_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in TABLE_FIELDS})

    md_lines = [
        "| " + " | ".join(TABLE_FIELDS) + " |",
        "| " + " | ".join("---" for _field in TABLE_FIELDS) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(_format_value(row.get(field)) for field in TABLE_FIELDS) + " |")
    (output_dir / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Auto Explore on/off comparison results")
    parser.add_argument("--input-root", type=Path, required=True, help="Comparison or ablation output root")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for comparison_summary/table outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else input_root
    payload = build_comparison(input_root)
    write_comparison_outputs(payload, output_dir)
    print(f"Wrote comparison outputs to {output_dir}")


if __name__ == "__main__":
    main()
