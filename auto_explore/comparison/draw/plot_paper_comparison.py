from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence


QUALITY_FEATURES = (
    "popup_auto_dismiss",
    "replay_recovery",
    "hierarchy_text_decider",
    "ui_semantic_collect",
    "triple_verify",
    "candidate_dedup",
)

ASYNC_OFF_EXPERIMENT = "E8_no_async_artifact_io"
ASYNC_ON_EXPERIMENT = "E0_full"

BACKTRACK_EXPERIMENTS = (
    ("E1_no_triple_verify", "No triple verify"),
    ("E2_no_replay_recovery", "No replay recovery"),
    ("E0_full", "Full system"),
)

SVG_STYLE = """
text{font-family:Arial,Helvetica,sans-serif;fill:#111827}
.title{font-size:22px;font-weight:700}
.subtitle{font-size:12px;fill:#4b5563}
.panel-title{font-size:16px;font-weight:700}
.axis{stroke:#9ca3af;stroke-width:1}
.grid{stroke:#e5e7eb;stroke-width:1}
.tick{font-size:11px;fill:#4b5563}
.label{font-size:12px;fill:#374151}
.note{font-size:11px;fill:#6b7280}
.primary{fill:#2563eb}
.secondary{fill:#0f766e}
.accent{fill:#d97706}
.muted{fill:#94a3b8}
.soft-blue{fill:#dbeafe}
.soft-green{fill:#dcfce7}
.soft-orange{fill:#ffedd5}
"""


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean_metric(summary: Mapping[str, Any], experiment: str, metric: str) -> float:
    runs = summary.get("experiments", {}).get(experiment, {}).get("runs", [])
    values = [
        safe_float(run.get("metrics", {}).get(metric), math.nan)
        for run in runs
        if isinstance(run, Mapping)
    ]
    values = [value for value in values if math.isfinite(value)]
    return mean(values) if values else 0.0


def ratio_metric(summary: Mapping[str, Any], experiment: str, numerator: str, denominator: str) -> float:
    runs = summary.get("experiments", {}).get(experiment, {}).get("runs", [])
    values: list[float] = []
    for run in runs:
        metrics = run.get("metrics", {}) if isinstance(run, Mapping) else {}
        num = safe_float(metrics.get(numerator), math.nan)
        den = safe_float(metrics.get(denominator), math.nan)
        if math.isfinite(num) and math.isfinite(den) and den > 0:
            values.append(num / den)
    return mean(values) if values else 0.0


def nice_upper(values: Iterable[float], minimum: float = 1.0) -> float:
    upper = max([minimum, *values])
    if upper <= 1:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(upper))
    normalized = upper / magnitude
    if normalized <= 2:
        nice = 2
    elif normalized <= 5:
        nice = 5
    else:
        nice = 10
    return nice * magnitude


def scale(value: float, domain: tuple[float, float], output: tuple[float, float]) -> float:
    lo, hi = domain
    out_lo, out_hi = output
    if hi == lo:
        return (out_lo + out_hi) / 2
    return out_lo + (value - lo) * (out_hi - out_lo) / (hi - lo)


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        SVG_STYLE,
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]


def svg_footer() -> str:
    return "</svg>"


def write_svg(path: Path, parts: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def quality_data(rows: Sequence[Mapping[str, str]]) -> list[tuple[str, float]]:
    by_feature = {row.get("feature", ""): row for row in rows}
    items = [
        (feature, safe_float(by_feature.get(feature, {}).get("score_delta")))
        for feature in QUALITY_FEATURES
        if feature in by_feature
    ]
    return sorted(items, key=lambda item: item[1], reverse=True)


def render_quality_delta(items: Sequence[tuple[str, float]], output: Path) -> None:
    width, height = 980, 460
    left, top, plot_w, row_h = 250, 86, 650, 48
    max_value = nice_upper((value for _name, value in items), minimum=0.5)
    parts = svg_header(width, height)
    parts.extend(
        [
            '<text class="title" x="40" y="36">Feature impact on trajectory correctness</text>',
            '<text class="subtitle" x="40" y="58">Score delta is enabled minus disabled; higher is better.</text>',
        ]
    )
    for tick in range(0, 6):
        value = max_value * tick / 5
        x = scale(value, (0, max_value), (left, left + plot_w))
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 18}" x2="{x:.1f}" y2="{top + row_h * len(items)}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{top + row_h * len(items) + 24}" text-anchor="middle">{value:.1f}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + row_h * len(items)}" x2="{left + plot_w}" y2="{top + row_h * len(items)}"/>')

    for index, (feature, value) in enumerate(items):
        y = top + index * row_h
        bar_w = scale(value, (0, max_value), (0, plot_w))
        parts.append(f'<text class="label" x="{left - 12}" y="{y + 23}" text-anchor="end">{esc(feature)}</text>')
        parts.append(f'<rect class="primary" x="{left}" y="{y + 7}" width="{bar_w:.1f}" height="24" rx="4"/>')
        parts.append(f'<text class="label" x="{left + bar_w + 8:.1f}" y="{y + 24}">+{value:.2f}</text>')
    parts.append('<text class="note" x="40" y="430">Recommended use: show that stability and semantic modules improve judged path quality.</text>')
    parts.append(svg_footer())
    write_svg(output, parts)


def async_data(summary: Mapping[str, Any]) -> list[tuple[str, float, float]]:
    off_avg_step = mean_metric(summary, ASYNC_OFF_EXPERIMENT, "avg_step_time_sec")
    on_avg_step = mean_metric(summary, ASYNC_ON_EXPERIMENT, "avg_step_time_sec")
    off_io_step = ratio_metric(summary, ASYNC_OFF_EXPERIMENT, "artifact_io_time_sec_total", "step_count")
    on_io_step = ratio_metric(summary, ASYNC_ON_EXPERIMENT, "artifact_io_time_sec_total", "step_count")
    return [
        ("Avg step time", off_avg_step, on_avg_step),
        ("Artifact I/O per step", off_io_step, on_io_step),
    ]


def render_async_overhead(items: Sequence[tuple[str, float, float]], output: Path) -> None:
    width, height = 760, 430
    left, top, plot_w, plot_h = 92, 88, 590, 250
    max_value = nice_upper((v for _name, off, on in items for v in (off, on)), minimum=1.0)
    group_w = plot_w / max(1, len(items))
    bar_w = 52
    parts = svg_header(width, height)
    parts.extend(
        [
            '<text class="title" x="40" y="36">Async artifact writing reduces per-step overhead</text>',
            '<text class="subtitle" x="40" y="58">Normalized timing avoids confounding from different exploration lengths.</text>',
        ]
    )
    for tick in range(0, 6):
        value = max_value * tick / 5
        y = scale(value, (0, max_value), (top + plot_h, top))
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{value:.1f}s</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')

    for index, (label, off, on) in enumerate(items):
        cx = left + group_w * index + group_w / 2
        for offset, value, css, name in ((-bar_w * 0.6, off, "muted", "sync"), (bar_w * 0.6, on, "secondary", "async")):
            bar_h = scale(value, (0, max_value), (0, plot_h))
            x = cx + offset - bar_w / 2
            y = top + plot_h - bar_h
            parts.append(f'<rect class="{css}" x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="4"/>')
            parts.append(f'<text class="tick" x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle">{value:.2f}s</text>')
            parts.append(f'<title>{esc(label)} {name}: {value:.4f}s</title>')
        parts.append(f'<text class="label" x="{cx:.1f}" y="{top + plot_h + 28}" text-anchor="middle">{esc(label)}</text>')

    parts.extend(
        [
            '<rect class="muted" x="520" y="38" width="14" height="14" rx="2"/><text class="tick" x="540" y="50">sync artifacts</text>',
            '<rect class="secondary" x="520" y="58" width="14" height="14" rx="2"/><text class="tick" x="540" y="70">async artifacts</text>',
            '<text class="note" x="40" y="398">Do not use total wall time alone here; it also changes with explored paths and model calls.</text>',
        ]
    )
    parts.append(svg_footer())
    write_svg(output, parts)


def backtrack_data(summary: Mapping[str, Any]) -> list[tuple[str, float, float]]:
    return [
        (
            label,
            mean_metric(summary, experiment, "backtrack_verify_success_rate"),
            mean_metric(summary, experiment, "final_backtrack_success_rate"),
        )
        for experiment, label in BACKTRACK_EXPERIMENTS
    ]


def render_backtrack_success(items: Sequence[tuple[str, float, float]], output: Path) -> None:
    width, height = 850, 460
    left, top, plot_w, plot_h = 90, 90, 700, 260
    group_w = plot_w / max(1, len(items))
    bar_w = 54
    parts = svg_header(width, height)
    parts.extend(
        [
            '<text class="title" x="40" y="36">Backtracking accuracy improves with verification and replay</text>',
            '<text class="subtitle" x="40" y="58">Direct verification and final recovery success rates.</text>',
        ]
    )
    for tick in range(0, 6):
        value = tick / 5
        y = scale(value, (0, 1), (top + plot_h, top))
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{value * 100:.0f}%</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')

    for index, (label, direct, final) in enumerate(items):
        cx = left + group_w * index + group_w / 2
        for offset, value, css, name in ((-bar_w * 0.6, direct, "accent", "direct"), (bar_w * 0.6, final, "primary", "final")):
            bar_h = scale(value, (0, 1), (0, plot_h))
            x = cx + offset - bar_w / 2
            y = top + plot_h - bar_h
            parts.append(f'<rect class="{css}" x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="4"/>')
            parts.append(f'<text class="tick" x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle">{value * 100:.1f}%</text>')
            parts.append(f'<title>{esc(label)} {name}: {value:.4f}</title>')
        parts.append(f'<text class="label" x="{cx:.1f}" y="{top + plot_h + 30}" text-anchor="middle">{esc(label)}</text>')

    parts.extend(
        [
            '<rect class="accent" x="570" y="38" width="14" height="14" rx="2"/><text class="tick" x="590" y="50">direct verify</text>',
            '<rect class="primary" x="570" y="58" width="14" height="14" rx="2"/><text class="tick" x="590" y="70">final success</text>',
        ]
    )
    parts.append(svg_footer())
    write_svg(output, parts)


def render_three_panel(
    quality_items: Sequence[tuple[str, float]],
    async_items: Sequence[tuple[str, float, float]],
    backtrack_items: Sequence[tuple[str, float, float]],
    output: Path,
) -> None:
    width, height = 1280, 520
    parts = svg_header(width, height)
    parts.extend(
        [
            '<text class="title" x="40" y="36">AutoSearch ablation evidence on Xiaohongshu</text>',
            '<text class="subtitle" x="40" y="58">Quality gains, normalized async overhead, and backtracking success.</text>',
        ]
    )

    panel_specs = [
        (40, 86, 370, 370, "A. Correctness gain"),
        (455, 86, 370, 370, "B. Async overhead"),
        (870, 86, 370, 370, "C. Backtracking success"),
    ]
    for x, y, w, h, title in panel_specs:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
        parts.append(f'<text class="panel-title" x="{x + 18}" y="{y + 28}">{esc(title)}</text>')

    # Panel A: compact horizontal bars.
    px, py, pw, _ph, _ = panel_specs[0]
    chart_x, chart_y, chart_w, row_h = px + 145, py + 54, 190, 38
    max_q = nice_upper((value for _feature, value in quality_items), minimum=0.5)
    for idx, (feature, value) in enumerate(quality_items[:6]):
        y = chart_y + idx * row_h
        bar_w = scale(value, (0, max_q), (0, chart_w))
        parts.append(f'<text class="tick" x="{chart_x - 8}" y="{y + 18}" text-anchor="end">{esc(feature)}</text>')
        parts.append(f'<rect class="primary" x="{chart_x}" y="{y + 5}" width="{bar_w:.1f}" height="20" rx="4"/>')
        parts.append(f'<text class="tick" x="{chart_x + bar_w + 6:.1f}" y="{y + 19}">+{value:.2f}</text>')
    parts.append(f'<text class="note" x="{px + 18}" y="{py + 345}">Score delta: enabled - disabled.</text>')

    # Panel B: compact grouped bars.
    px, py, pw, _ph, _ = panel_specs[1]
    chart_x, chart_y, chart_w, chart_h = px + 52, py + 62, 270, 210
    max_a = nice_upper((v for _name, off, on in async_items for v in (off, on)), minimum=1.0)
    group_w = chart_w / max(1, len(async_items))
    for idx, (label, off, on) in enumerate(async_items):
        cx = chart_x + group_w * idx + group_w / 2
        for offset, value, css in ((-18, off, "muted"), (18, on, "secondary")):
            bar_h = scale(value, (0, max_a), (0, chart_h))
            parts.append(f'<rect class="{css}" x="{cx + offset - 13:.1f}" y="{chart_y + chart_h - bar_h:.1f}" width="26" height="{bar_h:.1f}" rx="3"/>')
        parts.append(f'<text class="tick" x="{cx:.1f}" y="{chart_y + chart_h + 22}" text-anchor="middle">{esc(label)}</text>')
    parts.append(f'<text class="note" x="{px + 18}" y="{py + 320}">Gray: sync. Green: async.</text>')
    parts.append(f'<text class="note" x="{px + 18}" y="{py + 340}">Use per-step timing, not total wall time.</text>')

    # Panel C: compact grouped bars.
    px, py, pw, _ph, _ = panel_specs[2]
    chart_x, chart_y, chart_w, chart_h = px + 54, py + 62, 270, 210
    group_w = chart_w / max(1, len(backtrack_items))
    for idx, (label, direct, final) in enumerate(backtrack_items):
        cx = chart_x + group_w * idx + group_w / 2
        for offset, value, css in ((-17, direct, "accent"), (17, final, "primary")):
            bar_h = scale(value, (0, 1), (0, chart_h))
            parts.append(f'<rect class="{css}" x="{cx + offset - 13:.1f}" y="{chart_y + chart_h - bar_h:.1f}" width="26" height="{bar_h:.1f}" rx="3"/>')
            parts.append(f'<text class="tick" x="{cx + offset:.1f}" y="{chart_y + chart_h - bar_h - 5:.1f}" text-anchor="middle">{value * 100:.0f}%</text>')
        parts.append(f'<text class="tick" x="{cx:.1f}" y="{chart_y + chart_h + 20}" text-anchor="middle">{esc(label)}</text>')
    parts.append(f'<text class="note" x="{px + 18}" y="{py + 320}">Orange: direct verify. Blue: final success.</text>')
    parts.append(svg_footer())
    write_svg(output, parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw paper-focused Auto Explore comparison figures.")
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Comparison result directory containing comparison_table.csv and comparison_summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for SVG outputs. Defaults to <input-root>/paper_figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    table_path = input_root / "comparison_table.csv"
    summary_path = input_root / "comparison_summary.json"
    if not table_path.exists():
        raise FileNotFoundError(f"Missing {table_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")

    output_dir = args.output_dir.resolve() if args.output_dir else input_root / "paper_figures"
    rows = read_rows(table_path)
    summary = read_json(summary_path)

    q_items = quality_data(rows)
    a_items = async_data(summary)
    b_items = backtrack_data(summary)

    render_quality_delta(q_items, output_dir / "fig_quality_delta.svg")
    render_async_overhead(a_items, output_dir / "fig_async_overhead.svg")
    render_backtrack_success(b_items, output_dir / "fig_backtrack_success.svg")
    render_three_panel(q_items, a_items, b_items, output_dir / "fig_ablation_three_panel.svg")

    print(f"Wrote paper comparison figures to {output_dir}")


if __name__ == "__main__":
    main()
