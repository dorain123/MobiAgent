from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


PANELS = (
    ("score_delta", "Correctness delta", "score"),
    ("wall_time_delta", "Runtime delta", "seconds"),
    ("complete_path_delta", "Complete path delta", "paths"),
)

COLORS = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
)


def _safe_float(value: Any) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _nice_range(values: Iterable[float]) -> tuple[float, float]:
    items = list(values) or [0.0]
    lower = min(items + [0.0])
    upper = max(items + [0.0])
    if lower == upper:
        pad = 1.0 if upper == 0.0 else abs(upper) * 0.2
        return lower - pad, upper + pad
    pad = (upper - lower) * 0.15
    return lower - pad, upper + pad


def _scale(value: float, domain: tuple[float, float], output: tuple[float, float]) -> float:
    lo, hi = domain
    out_lo, out_hi = output
    if hi == lo:
        return (out_lo + out_hi) / 2
    return out_lo + (value - lo) * (out_hi - out_lo) / (hi - lo)


def _format_tick(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _default_label(root: Path) -> str:
    parts = root.name.split("_", 2)
    if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
        return parts[2]
    return root.name


def _read_payload(root: Path) -> Mapping[str, Any]:
    summary_path = root / "comparison_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run summarize_comparison.py first.")
    return json.loads(summary_path.read_text(encoding="utf-8-sig"))


def _experiment_ready(payload: Mapping[str, Any], experiment_name: str) -> bool:
    experiment = payload.get("experiments", {}).get(experiment_name, {})
    aggregate = experiment.get("aggregate", {}) if isinstance(experiment, Mapping) else {}
    return _safe_int(experiment.get("run_count")) > 0 and _safe_int(aggregate.get("eval_sample_count")) > 0


def _valid_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in payload.get("comparisons", []):
        if not isinstance(row, Mapping):
            continue
        off_experiment = str(row.get("off_experiment", ""))
        on_experiment = str(row.get("on_experiment", ""))
        if not _experiment_ready(payload, off_experiment) or not _experiment_ready(payload, on_experiment):
            continue
        rows.append(dict(row))
    return rows


def _load_series(roots: list[Path], labels: list[str]) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    by_feature: dict[str, dict[str, dict[str, Any]]] = {}
    feature_order: list[str] = []
    for root, label in zip(roots, labels):
        payload = _read_payload(root)
        for row in _valid_rows(payload):
            feature = str(row.get("feature", ""))
            if not feature:
                continue
            if feature not in by_feature:
                by_feature[feature] = {}
                feature_order.append(feature)
            row["source_root"] = str(root)
            by_feature[feature][label] = row
    return feature_order, by_feature


def render_svg(roots: list[Path], labels: list[str], output_path: Path) -> None:
    features, by_feature = _load_series(roots, labels)
    if not features:
        raise ValueError("No valid comparison rows found. Make sure both off/on experiments have eval summaries.")

    width = max(1120, 220 + 125 * len(features))
    panel_h = 290
    height = 105 + panel_h * len(PANELS)
    left = 120
    right = 42
    top = 78
    gap = 48
    plot_w = width - left - right
    group_gap = 20
    group_w = max(70, (plot_w - group_gap * (len(features) + 1)) / max(1, len(features)))
    bar_gap = 5
    bar_w = max(8, min(26, (group_w - bar_gap * (len(labels) - 1)) / max(1, len(labels))))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,'Microsoft YaHei',sans-serif;fill:#111827}",
        ".title{font-size:22px;font-weight:700}.panel-title{font-size:16px;font-weight:700}",
        ".axis{stroke:#9ca3af;stroke-width:1}.grid{stroke:#e5e7eb;stroke-width:1}",
        ".tick{font-size:11px;fill:#4b5563}.label{font-size:12px;fill:#374151}",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text class="title" x="{left}" y="30">Auto Explore comparison deltas by app</text>',
    ]

    legend_x = left
    legend_y = 52
    for index, label in enumerate(labels):
        x = legend_x + index * 125
        color = COLORS[index % len(COLORS)]
        parts.append(f'<rect x="{x}" y="{legend_y - 10}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text class="label" x="{x + 18}" y="{legend_y}">{html.escape(label)}</text>')

    for panel_index, (field, title, unit) in enumerate(PANELS):
        panel_top = top + panel_index * panel_h
        plot_top = panel_top + 30
        plot_h = panel_h - gap - 66
        values = [
            _safe_float(row.get(field))
            for feature in features
            for row in by_feature.get(feature, {}).values()
        ]
        domain = _nice_range(values)
        zero_y = _scale(0.0, domain, (plot_top + plot_h, plot_top))

        parts.append(f'<text class="panel-title" x="{left}" y="{panel_top}">{html.escape(title)}</text>')
        parts.append(f'<text class="label" x="{left}" y="{panel_top + 18}">on - off, unit: {html.escape(unit)}</text>')

        for tick in (domain[0], 0.0, domain[1]):
            y = _scale(tick, domain, (plot_top + plot_h, plot_top))
            parts.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}"/>')
            parts.append(f'<text class="tick" x="{left - 8}" y="{y + 4:.2f}" text-anchor="end">{_format_tick(tick)}</text>')
        parts.append(f'<line class="axis" x1="{left}" y1="{zero_y:.2f}" x2="{left + plot_w}" y2="{zero_y:.2f}"/>')

        for feature_index, feature in enumerate(features):
            group_x = left + group_gap + feature_index * (group_w + group_gap)
            center_x = group_x + group_w / 2
            present_labels = [label for label in labels if label in by_feature.get(feature, {})]
            used_group_w = len(labels) * bar_w + max(0, len(labels) - 1) * bar_gap
            start_x = center_x - used_group_w / 2
            for label_index, label in enumerate(labels):
                row = by_feature.get(feature, {}).get(label)
                if row is None:
                    continue
                value = _safe_float(row.get(field))
                x = start_x + label_index * (bar_w + bar_gap)
                y = _scale(value, domain, (plot_top + plot_h, plot_top))
                bar_y = min(y, zero_y)
                bar_h = max(1.0, abs(zero_y - y))
                color = COLORS[label_index % len(COLORS)]
                parts.append(
                    f'<rect x="{x:.2f}" y="{bar_y:.2f}" width="{bar_w:.2f}" '
                    f'height="{bar_h:.2f}" fill="{color}" rx="2"/>'
                )
                tooltip = f"{label} {feature}: {field}={value:.6g}, eval_error_count={row.get('eval_error_count', '')}"
                parts.append(f'<title>{html.escape(tooltip)}</title>')

            missing = len(labels) - len(present_labels)
            label_text = html.escape(feature + (f" ({missing} missing)" if missing else ""))
            parts.append(
                f'<text class="tick" x="{center_x:.2f}" y="{plot_top + plot_h + 18}" '
                f'text-anchor="middle" transform="rotate(30 {center_x:.2f} {plot_top + plot_h + 18})">{label_text}</text>'
            )

    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot multiple Auto Explore comparison summaries in one SVG")
    parser.add_argument("--input-root", action="append", type=Path, required=True, help="Comparison result root; repeat for multiple apps")
    parser.add_argument("--label", action="append", default=[], help="Label for each input root, in the same order")
    parser.add_argument("--output", type=Path, required=True, help="Output SVG path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = [root.resolve() for root in args.input_root]
    labels = list(args.label)
    if labels and len(labels) != len(roots):
        raise ValueError("--label count must match --input-root count")
    if not labels:
        labels = [_default_label(root) for root in roots]
    render_svg(roots, labels, args.output.resolve())
    print(f"Wrote multi comparison plot to {args.output.resolve()}")


if __name__ == "__main__":
    main()
