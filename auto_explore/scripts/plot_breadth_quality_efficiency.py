"""Generate SVG figures for auto_explore breadth, correctness, and efficiency.

The script uses only the Python standard library. It reads:
- auto_explore/results/**/metrics.json
- auto_explore/eval/results/*/summary.json

Outputs:
- auto_explore/figures/breadth_quality_efficiency/plot_data.csv
- auto_explore/figures/breadth_quality_efficiency/breadth_correctness.svg
- auto_explore/figures/breadth_quality_efficiency/breadth_efficiency.svg
- auto_explore/figures/breadth_quality_efficiency/correctness_efficiency_pareto.svg
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SCORE_KEYS = (
    "overall_score",
    "trajectory_completeness_score",
    "reasoning_quality_score",
    "image_coherence_score",
    "task_operation_match_score",
)

COLORS = {
    "taobao": "#2F6BFF",
    "weibo": "#D94C4C",
    "toutiao": "#18A058",
    "other": "#7A4CC2",
}


@dataclass
class RunMetrics:
    run_dir: Path
    app: str
    breadth: int
    depth: int
    wall_time_sec: float
    step_count: int
    complete_path_count: int
    partial_path_count: int
    saved_trace_count: int
    explorer_calls: int
    decider_calls: int
    avg_explorer_time_sec: float
    avg_decider_time_sec: float
    cache_hit_rate: float


@dataclass
class EvalSummary:
    eval_dir: Path
    input_path: Path
    sample_count: int
    success_count: int
    error_count: int
    score: float
    score_source: str


@dataclass
class PlotRow:
    run_dir: Path
    app: str
    breadth: int
    depth: int
    complete_path_count: int
    partial_path_count: int
    step_count: int
    wall_time_sec: float
    paths_per_hour: float
    seconds_per_complete_path: float
    explorer_calls_per_path: float
    decider_calls_per_path: float
    avg_explorer_time_sec: float
    avg_decider_time_sec: float
    cache_hit_rate: float
    eval_sample_count: int
    eval_success_count: int
    eval_error_count: int
    eval_success_rate: float
    correctness_score: float
    score_source: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _norm(path: Path) -> str:
    return str(path.resolve()).casefold()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _infer_app(run_dir: Path, payload: dict[str, Any]) -> str:
    data_dir = str(payload.get("data_dir", ""))
    joined = str(run_dir) + " " + data_dir
    if "淘宝" in joined:
        return "Taobao"
    if "微博" in joined:
        return "Weibo"
    if "今日头条" in joined:
        return "Toutiao"
    return run_dir.name


def _app_key(app: str) -> str:
    lowered = app.lower()
    if "taobao" in lowered:
        return "taobao"
    if "weibo" in lowered:
        return "weibo"
    if "toutiao" in lowered or "头条" in lowered:
        return "toutiao"
    return "other"


def _score_from_averages(averages: dict[str, Any]) -> tuple[float, str]:
    if "overall_score" in averages:
        return _safe_float(averages.get("overall_score")), "overall_score"
    available = [(key, _safe_float(averages.get(key), math.nan)) for key in SCORE_KEYS if key in averages]
    values = [value for _key, value in available if not math.isnan(value)]
    if not values:
        return 0.0, "missing"
    return sum(values) / len(values), "+".join(key for key, _value in available)


def load_run_metrics(results_root: Path) -> list[RunMetrics]:
    runs: list[RunMetrics] = []
    for metrics_path in sorted(results_root.rglob("metrics.json")):
        payload = _read_json(metrics_path)
        run_dir = metrics_path.parent
        complete_path_count = _safe_int(payload.get("complete_path_count"))
        wall_time_sec = _safe_float(payload.get("run_wall_time_sec"))
        runs.append(
            RunMetrics(
                run_dir=run_dir,
                app=_infer_app(run_dir, payload),
                breadth=_safe_int(payload.get("configured_breadth")),
                depth=_safe_int(payload.get("configured_depth_limit")),
                wall_time_sec=wall_time_sec,
                step_count=_safe_int(payload.get("step_count")),
                complete_path_count=complete_path_count,
                partial_path_count=_safe_int(payload.get("partial_path_count")),
                saved_trace_count=_safe_int(payload.get("total_saved_trace_count")),
                explorer_calls=_safe_int(payload.get("explorer_call_count")),
                decider_calls=_safe_int(payload.get("decider_call_count")),
                avg_explorer_time_sec=_safe_float(payload.get("avg_explorer_time_sec")),
                avg_decider_time_sec=_safe_float(payload.get("avg_decider_time_sec")),
                cache_hit_rate=_safe_float(payload.get("cache_hit_rate")),
            )
        )
    return runs


def load_eval_summaries(eval_root: Path) -> list[EvalSummary]:
    summaries: list[EvalSummary] = []
    for summary_path in sorted(eval_root.glob("*/summary.json")):
        payload = _read_json(summary_path)
        input_path_raw = payload.get("input_path", "")
        if not input_path_raw:
            continue
        score, source = _score_from_averages(payload.get("averages") or {})
        summaries.append(
            EvalSummary(
                eval_dir=summary_path.parent,
                input_path=Path(input_path_raw),
                sample_count=_safe_int(payload.get("sample_count")),
                success_count=_safe_int(payload.get("success_count")),
                error_count=_safe_int(payload.get("error_count")),
                score=score,
                score_source=source,
            )
        )
    return summaries


def _eval_matches_run(summary: EvalSummary, run: RunMetrics) -> bool:
    input_norm = _norm(summary.input_path)
    run_norm = _norm(run.run_dir)
    run_data_norm = _norm(run.run_dir / "data")
    return input_norm == run_norm or input_norm.startswith(run_norm + "\\") or input_norm.startswith(run_data_norm)


def build_rows(runs: Iterable[RunMetrics], summaries: Iterable[EvalSummary]) -> list[PlotRow]:
    rows: list[PlotRow] = []
    summary_list = list(summaries)
    for run in runs:
        matched = [summary for summary in summary_list if _eval_matches_run(summary, run)]
        if not matched:
            continue
        total_samples = sum(summary.sample_count for summary in matched)
        total_success = sum(summary.success_count for summary in matched)
        total_errors = sum(summary.error_count for summary in matched)
        if total_samples > 0:
            weighted_score = sum(summary.score * summary.sample_count for summary in matched) / total_samples
        else:
            weighted_score = sum(summary.score for summary in matched) / len(matched)
        score_sources = sorted({summary.score_source for summary in matched})
        hours = run.wall_time_sec / 3600.0 if run.wall_time_sec > 0 else 0.0
        paths_per_hour = run.complete_path_count / hours if hours else 0.0
        seconds_per_path = run.wall_time_sec / run.complete_path_count if run.complete_path_count else 0.0
        explorer_calls_per_path = run.explorer_calls / run.complete_path_count if run.complete_path_count else 0.0
        decider_calls_per_path = run.decider_calls / run.complete_path_count if run.complete_path_count else 0.0
        rows.append(
            PlotRow(
                run_dir=run.run_dir,
                app=run.app,
                breadth=run.breadth,
                depth=run.depth,
                complete_path_count=run.complete_path_count,
                partial_path_count=run.partial_path_count,
                step_count=run.step_count,
                wall_time_sec=run.wall_time_sec,
                paths_per_hour=paths_per_hour,
                seconds_per_complete_path=seconds_per_path,
                explorer_calls_per_path=explorer_calls_per_path,
                decider_calls_per_path=decider_calls_per_path,
                avg_explorer_time_sec=run.avg_explorer_time_sec,
                avg_decider_time_sec=run.avg_decider_time_sec,
                cache_hit_rate=run.cache_hit_rate,
                eval_sample_count=total_samples,
                eval_success_count=total_success,
                eval_error_count=total_errors,
                eval_success_rate=total_success / total_samples if total_samples else 0.0,
                correctness_score=weighted_score,
                score_source=";".join(score_sources),
            )
        )
    return sorted(rows, key=lambda row: (row.breadth, row.app))


def write_csv(rows: list[PlotRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "app",
        "breadth",
        "depth",
        "complete_path_count",
        "partial_path_count",
        "step_count",
        "wall_time_sec",
        "paths_per_hour",
        "seconds_per_complete_path",
        "explorer_calls_per_path",
        "decider_calls_per_path",
        "avg_explorer_time_sec",
        "avg_decider_time_sec",
        "cache_hit_rate",
        "eval_sample_count",
        "eval_success_count",
        "eval_error_count",
        "eval_success_rate",
        "correctness_score",
        "score_source",
        "run_dir",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fieldnames if field != "run_dir"} | {"run_dir": row.run_dir})


def _nice_range(values: list[float], pad_ratio: float = 0.08) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    if lo == hi:
        delta = abs(lo) * 0.1 or 1.0
        return lo - delta, hi + delta
    pad = (hi - lo) * pad_ratio
    return lo - pad, hi + pad


def _scale(value: float, src: tuple[float, float], dst: tuple[float, float]) -> float:
    lo, hi = src
    start, end = dst
    if hi == lo:
        return (start + end) / 2.0
    return start + (value - lo) * (end - start) / (hi - lo)


def _ticks(src: tuple[float, float], count: int = 5) -> list[float]:
    lo, hi = src
    if count <= 1:
        return [lo]
    return [lo + (hi - lo) * idx / (count - 1) for idx in range(count)]


def _format_tick(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def render_scatter_svg(
    rows: list[PlotRow],
    output_path: Path,
    *,
    title: str,
    x_attr: str,
    y_attr: str,
    x_label: str,
    y_label: str,
    size_attr: str = "eval_sample_count",
) -> None:
    width, height = 960, 640
    left, right, top, bottom = 110, 40, 70, 95
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_values = [_safe_float(getattr(row, x_attr)) for row in rows]
    y_values = [_safe_float(getattr(row, y_attr)) for row in rows]
    size_values = [_safe_float(getattr(row, size_attr)) for row in rows]
    x_range = _nice_range(x_values)
    y_range = _nice_range(y_values)
    max_size = max(size_values) if size_values else 1.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Microsoft YaHei,SimHei,Arial,sans-serif;fill:#1f2937}",
        ".title{font-size:24px;font-weight:700}",
        ".label{font-size:15px;font-weight:600}",
        ".tick{font-size:12px;fill:#4b5563}",
        ".note{font-size:12px;fill:#6b7280}",
        ".point-label{font-size:13px;font-weight:600}",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text class="title" x="{width / 2}" y="36" text-anchor="middle">{html.escape(title)}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfdff" stroke="#d1d5db"/>',
    ]

    for tick in _ticks(y_range):
        y = _scale(tick, y_range, (top + plot_h, top))
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        parts.append(f'<text class="tick" x="{left - 12}" y="{y + 4:.2f}" text-anchor="end">{_format_tick(tick)}</text>')
    for tick in _ticks(x_range):
        x = _scale(tick, x_range, (left, left + plot_w))
        parts.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" stroke="#eef2f7"/>')
        parts.append(f'<text class="tick" x="{x:.2f}" y="{top + plot_h + 24}" text-anchor="middle">{_format_tick(tick)}</text>')

    parts.append(f'<text class="label" x="{left + plot_w / 2}" y="{height - 30}" text-anchor="middle">{html.escape(x_label)}</text>')
    parts.append(
        f'<text class="label" x="26" y="{top + plot_h / 2}" text-anchor="middle" transform="rotate(-90 26 {top + plot_h / 2})">{html.escape(y_label)}</text>'
    )

    for row in rows:
        x = _scale(_safe_float(getattr(row, x_attr)), x_range, (left, left + plot_w))
        y = _scale(_safe_float(getattr(row, y_attr)), y_range, (top + plot_h, top))
        radius = 8.0 + 22.0 * math.sqrt((_safe_float(getattr(row, size_attr)) or 1.0) / max_size)
        color = COLORS[_app_key(row.app)]
        label = f"{row.app} (B={row.breadth})"
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{color}" fill-opacity="0.78" stroke="#111827" stroke-width="1.2"/>')
        parts.append(f'<text class="point-label" x="{x + radius + 7:.2f}" y="{y + 4:.2f}">{html.escape(label)}</text>')
        tooltip = (
            f"{row.app}: breadth={row.breadth}, score={row.correctness_score:.3f}, "
            f"paths/hour={row.paths_per_hour:.2f}, samples={row.eval_sample_count}"
        )
        parts.append(f'<title>{html.escape(tooltip)}</title>')

    parts.append(f'<text class="note" x="{left}" y="{height - 10}">Bubble size = eval sample count. Correctness uses overall_score when available; otherwise weighted mean of available eval scores.</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Plot auto_explore breadth, correctness, and efficiency as SVG files.")
    parser.add_argument("--results-root", type=Path, default=repo_root / "auto_explore/results")
    parser.add_argument("--eval-root", type=Path, default=repo_root / "auto_explore/eval/results")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "auto_explore/figures/breadth_quality_efficiency")
    args = parser.parse_args()

    rows = build_rows(load_run_metrics(args.results_root), load_eval_summaries(args.eval_root))
    if not rows:
        raise SystemExit("No matched metrics/eval rows found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "plot_data.csv")
    render_scatter_svg(
        rows,
        args.output_dir / "breadth_correctness.svg",
        title="Breadth vs Correctness",
        x_attr="breadth",
        y_attr="correctness_score",
        x_label="Configured breadth",
        y_label="Correctness score",
    )
    render_scatter_svg(
        rows,
        args.output_dir / "breadth_efficiency.svg",
        title="Breadth vs Efficiency",
        x_attr="breadth",
        y_attr="paths_per_hour",
        x_label="Configured breadth",
        y_label="Complete paths per hour",
    )
    render_scatter_svg(
        rows,
        args.output_dir / "correctness_efficiency_pareto.svg",
        title="Correctness vs Efficiency",
        x_attr="paths_per_hour",
        y_attr="correctness_score",
        x_label="Complete paths per hour",
        y_label="Correctness score",
    )
    for row in rows:
        print(
            f"{row.app}: breadth={row.breadth}, score={row.correctness_score:.3f}, "
            f"paths/hour={row.paths_per_hour:.2f}, samples={row.eval_sample_count}"
        )
    print(f"Wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
