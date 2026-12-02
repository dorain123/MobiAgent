from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path
from typing import Any, Iterable


PANELS = (
    ("score_delta", "Correctness delta", "score"),
    ("wall_time_delta", "Runtime delta", "seconds"),
    ("complete_path_delta", "Complete path delta", "paths"),
)


def _safe_float(value: Any) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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


def render_svg(rows: list[dict[str, str]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No rows found in comparison table")

    features = [row.get("feature", "") for row in rows]
    width = max(980, 160 + 82 * len(features))
    panel_h = 260
    height = 80 + panel_h * len(PANELS)
    left = 115
    right = 36
    top = 56
    gap = 42
    plot_w = width - left - right
    bar_gap = 12
    bar_w = max(18, min(56, (plot_w - bar_gap * (len(features) + 1)) / max(1, len(features))))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,'Microsoft YaHei',sans-serif;fill:#111827}",
        ".title{font-size:22px;font-weight:700}.panel-title{font-size:16px;font-weight:700}",
        ".axis{stroke:#9ca3af;stroke-width:1}.grid{stroke:#e5e7eb;stroke-width:1}",
        ".tick{font-size:11px;fill:#4b5563}.label{font-size:12px;fill:#374151}",
        ".pos{fill:#2563eb}.neg{fill:#dc2626}",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text class="title" x="{left}" y="30">Auto Explore comparison deltas</text>',
    ]

    for panel_index, (field, title, unit) in enumerate(PANELS):
        panel_top = top + panel_index * panel_h
        plot_top = panel_top + 28
        plot_h = panel_h - gap - 58
        values = [_safe_float(row.get(field)) for row in rows]
        domain = _nice_range(values)
        zero_y = _scale(0.0, domain, (plot_top + plot_h, plot_top))

        parts.append(f'<text class="panel-title" x="{left}" y="{panel_top}">{html.escape(title)}</text>')
        parts.append(f'<text class="label" x="{left}" y="{panel_top + 18}">on - off, unit: {html.escape(unit)}</text>')
        parts.append(f'<line class="axis" x1="{left}" y1="{zero_y:.2f}" x2="{left + plot_w}" y2="{zero_y:.2f}"/>')

        for tick in (domain[0], 0.0, domain[1]):
            y = _scale(tick, domain, (plot_top + plot_h, plot_top))
            parts.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}"/>')
            parts.append(f'<text class="tick" x="{left - 8}" y="{y + 4:.2f}" text-anchor="end">{_format_tick(tick)}</text>')

        for index, row in enumerate(rows):
            value = _safe_float(row.get(field))
            x = left + bar_gap + index * (bar_w + bar_gap)
            y = _scale(value, domain, (plot_top + plot_h, plot_top))
            bar_y = min(y, zero_y)
            bar_h = max(1.0, abs(zero_y - y))
            cls = "pos" if value >= 0 else "neg"
            label = html.escape(features[index])
            parts.append(f'<rect class="{cls}" x="{x:.2f}" y="{bar_y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" rx="2"/>')
            parts.append(f'<text class="tick" x="{x + bar_w / 2:.2f}" y="{plot_top + plot_h + 18}" text-anchor="middle" transform="rotate(30 {x + bar_w / 2:.2f} {plot_top + plot_h + 18})">{label}</text>')
            parts.append(f'<title>{label}: {field}={value:.6g}</title>')

    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Auto Explore comparison deltas from comparison_table.csv")
    parser.add_argument("--input-root", type=Path, required=True, help="Directory containing comparison_table.csv")
    parser.add_argument("--output", type=Path, default=None, help="Output SVG path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    csv_path = input_root / "comparison_table.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run summarize_comparison.py first.")
    output_path = args.output.resolve() if args.output else input_root / "comparison_delta.svg"
    render_svg(_read_rows(csv_path), output_path)
    print(f"Wrote comparison plot to {output_path}")


if __name__ == "__main__":
    main()
