"""Generate paper-ready Auto-Explore figures and LaTeX snippets.

Inputs:
- auto_explore/figures/paper/main_results_table.csv
- auto_explore/results/**/metrics.json
- auto_explore/eval/results/**/summary.json
- trace_meta.json files under paths/ and partial_paths/

Outputs default to auto_explore/figures/paper/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


SCORE_KEYS = (
    "overall_score",
    "trajectory_completeness_score",
    "reasoning_quality_score",
    "image_coherence_score",
    "task_operation_match_score",
)

APP_CATEGORY_HINTS = {
    "淘宝": "Shopping",
    "taobao": "Shopping",
    "抖音": "Short Video",
    "douyin": "Short Video",
    "微博": "Social",
    "weibo": "Social",
    "今日头条": "News",
    "toutiao": "News",
    "小红书": "Lifestyle",
    "xiaohongshu": "Lifestyle",
    "微信": "Social",
    "wechat": "Social",
    "高德": "Maps",
    "地图": "Maps",
    "美团": "Local Service",
    "京东": "Shopping",
}

MOJIBAKE_HINTS = {
    "鎶栭煶": "抖音",
    "娣樺疂": "淘宝",
    "寰崥": "微博",
    "浠婃棩澶存潯": "今日头条",
}


@dataclass
class RunRecord:
    run_dir: Path
    app: str
    depth: int
    breadth: int
    wall_time_sec: float
    step_count: int
    avg_step_time_sec: float
    complete_count: int
    partial_count: int
    total_count: int
    explorer_calls: int
    decider_calls: int
    experiment_tag: str


@dataclass
class EvalSample:
    summary_path: Path
    trace_dir: Path
    app: str
    kind: str
    score: float
    action_count: int
    step_count: int
    status: str


@dataclass
class TraceMeta:
    trace_dir: Path
    app: str
    kind: str
    path_length: int
    saved_reason: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _decode_label(text: str) -> str:
    for bad, good in MOJIBAKE_HINTS.items():
        text = text.replace(bad, good)
    return text


def _infer_app_from_path(path: Path, payload: dict[str, Any] | None = None) -> str:
    payload = payload or {}
    for value in (payload.get("app_name"), payload.get("data_dir"), str(path)):
        raw = _decode_label(str(value or ""))
        for hint in APP_CATEGORY_HINTS:
            if hint in raw:
                return hint
        if raw:
            parts = [part for part in Path(raw).parts if part]
            for part in reversed(parts):
                decoded = _decode_label(part)
                if "_" in decoded:
                    suffix = decoded.split("_")[-1]
                    if suffix and not suffix.isdigit():
                        return suffix
    name = _decode_label(path.name)
    return name.split("_")[-1] if "_" in name else name


def _app_category(app: str) -> str:
    lowered = app.lower()
    for hint, category in APP_CATEGORY_HINTS.items():
        if hint.lower() in lowered or hint in app:
            return category
    return "Other"


def _score_from_item(item: dict[str, Any]) -> float:
    if "overall_score" in item:
        return _safe_float(item.get("overall_score"))
    values = [_safe_float(item.get(key), math.nan) for key in SCORE_KEYS if key in item]
    values = [value for value in values if math.isfinite(value)]
    if values:
        return sum(values) / len(values)
    subscores = item.get("subscores")
    if isinstance(subscores, dict):
        sub_values = [_safe_float(value, math.nan) for value in subscores.values()]
        sub_values = [value for value in sub_values if math.isfinite(value)]
        if sub_values:
            return sum(sub_values) / len(sub_values)
    return 0.0


def _kind_from_path(trace_dir: Path, fallback: str = "") -> str:
    raw = str(trace_dir).replace("\\", "/").lower()
    if "/partial_paths/" in raw or "partial" in fallback.lower():
        return "partial"
    if "/paths/" in raw or "complete" in fallback.lower() or "path" in fallback.lower():
        return "complete"
    return fallback or "unknown"


def load_runs(results_root: Path) -> list[RunRecord]:
    runs: list[RunRecord] = []
    for metrics_path in sorted(results_root.rglob("metrics.json")):
        payload = _read_json(metrics_path)
        complete = _safe_int(payload.get("complete_path_count"))
        partial = _safe_int(payload.get("partial_path_count"))
        runs.append(
            RunRecord(
                run_dir=metrics_path.parent,
                app=_infer_app_from_path(metrics_path.parent, payload),
                depth=_safe_int(payload.get("configured_depth_limit")),
                breadth=_safe_int(payload.get("configured_breadth")),
                wall_time_sec=_safe_float(payload.get("run_wall_time_sec")),
                step_count=_safe_int(payload.get("step_count")),
                avg_step_time_sec=_safe_float(payload.get("avg_step_time_sec")),
                complete_count=complete,
                partial_count=partial,
                total_count=_safe_int(payload.get("total_saved_trace_count"), complete + partial),
                explorer_calls=_safe_int(payload.get("explorer_call_count")),
                decider_calls=_safe_int(payload.get("decider_call_count")),
                experiment_tag=str(payload.get("experiment_tag", "")),
            )
        )
    return runs


def load_eval_samples(eval_root: Path) -> list[EvalSample]:
    samples: list[EvalSample] = []
    for summary_path in sorted(eval_root.rglob("summary.json")):
        payload = _read_json(summary_path)
        input_app = _infer_app_from_path(Path(str(payload.get("input_path", ""))))
        for item in payload.get("samples", []):
            if not isinstance(item, dict):
                continue
            trace_dir = Path(str(item.get("trace_dir") or payload.get("input_path") or ""))
            app = str(item.get("app_name") or input_app)
            kind = _kind_from_path(trace_dir, str(item.get("sample_kind", "")))
            samples.append(
                EvalSample(
                    summary_path=summary_path,
                    trace_dir=trace_dir,
                    app=_decode_label(app),
                    kind=kind,
                    score=_score_from_item(item),
                    action_count=_safe_int(item.get("action_count")),
                    step_count=_safe_int(item.get("step_count")),
                    status=str(item.get("status", "ok")),
                )
            )
    return samples


def load_trace_meta(results_root: Path) -> list[TraceMeta]:
    metas: list[TraceMeta] = []
    for meta_path in sorted(results_root.rglob("trace_meta.json")):
        payload = _read_json(meta_path)
        trace_dir = meta_path.parent
        kind = str(payload.get("status") or _kind_from_path(trace_dir))
        metas.append(
            TraceMeta(
                trace_dir=trace_dir,
                app=_infer_app_from_path(trace_dir, payload),
                kind=kind,
                path_length=_safe_int(payload.get("path_length")),
                saved_reason=str(payload.get("saved_reason", "complete" if kind == "complete" else "unknown")),
            )
        )
    return metas


def _configure_matplotlib(repo_root: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.labelsize"] = 9
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["savefig.bbox"] = "tight"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def _aggregate_by_app(runs: Iterable[RunRecord]) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for run in runs:
        row = rows[run.app]
        row["complete"] += run.complete_count
        row["partial"] += run.partial_count
        row["total"] += run.total_count
        row["wall_time_sec"] += run.wall_time_sec
        row["step_count"] += run.step_count
        row["explorer_calls"] += run.explorer_calls
        row["decider_calls"] += run.decider_calls
    return rows


def load_main_results_table(path: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            app = item["app"].strip()
            total = _safe_int(item["trajectory_count"])
            complete = _safe_int(item["complete_count"])
            partial = _safe_int(item["partial_count"])
            score = _safe_float(item["avg_eval_score"], math.nan)
            if not app or total <= 0 or complete + partial != total:
                raise ValueError(f"Invalid main-results row for {app or '<blank>'}: {item}")
            if math.isfinite(score) and not 0 <= score <= 10:
                raise ValueError(f"Average score outside [0, 10] for {app}: {score}")
            rows[app] = {
                "complete": complete,
                "partial": partial,
                "total": total,
                "avg_eval_score": score,
                "wall_time_sec": _safe_float(item["runtime_sec"]),
                "step_count": _safe_int(item["step_count"]),
            }
    if len(rows) != 7:
        raise ValueError(f"Expected seven apps in {path}, found {len(rows)}")
    return rows


def plot_pipeline_flow(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 3.2))
    ax.axis("off")
    labels = [
        "Launch\nApp",
        "Capture\nScreenshot + UI Tree",
        "Explorer\nProposes Goals",
        "Decider\nExecutes ADB Action",
        "Save\nTrace Artifacts",
        "Judge\nEval Scores",
    ]
    xs = [0.07, 0.24, 0.43, 0.62, 0.79, 0.93]
    y = 0.55
    for idx, (x, label) in enumerate(zip(xs, labels)):
        box = FancyBboxPatch(
            (x - 0.075, y - 0.16),
            0.15,
            0.32,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            linewidth=1.2,
            edgecolor="#1f2937",
            facecolor="#eef6ff" if idx % 2 == 0 else "#f4f7f2",
        )
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=10, weight="bold")
        if idx < len(xs) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.08, y), (xs[idx + 1] - 0.08, y), arrowstyle="-|>", mutation_scale=14, linewidth=1.2))
    ax.text(0.53, 0.16, "Failure recovery: back navigation, replay recovery, popup dismissal, and deduplication", ha="center", fontsize=9)
    _save(fig, output_dir / "fig01_pipeline_flow.pdf")


def plot_app_counts(app_rows: dict[str, dict[str, float]], output_dir: Path) -> list[str]:
    ordered = sorted(app_rows, key=lambda app: app_rows[app]["total"], reverse=True)
    complete = [app_rows[app]["complete"] for app in ordered]
    partial = [app_rows[app]["partial"] for app in ordered]
    y = list(range(len(ordered)))
    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    ax.barh(y, complete, label="Complete", color="#2f6bff")
    ax.barh(y, partial, left=complete, label="Partial", color="#f59e0b")
    for position, app in zip(y, ordered):
        ax.text(
            app_rows[app]["total"] + 70,
            position,
            f"{int(app_rows[app]['total']):,}",
            ha="left",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(y, ordered)
    ax.invert_yaxis()
    ax.set_xlim(0, max(app_rows[app]["total"] for app in ordered) * 1.16)
    ax.set_xlabel("Collected trajectories")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", alpha=0.25)
    _save(fig, output_dir / "fig02_app_trajectory_counts.pdf")
    return ordered


def plot_app_scores(app_rows: dict[str, dict[str, float]], app_order: list[str], output_dir: Path) -> None:
    ordered = [app for app in app_order if math.isfinite(app_rows[app]["avg_eval_score"])]
    values = [app_rows[app]["avg_eval_score"] for app in ordered]
    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    bars = ax.barh(ordered, values, color="#3471e8")
    for bar, value in zip(bars, values):
        ax.text(
            value + 0.10,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.invert_yaxis()
    ax.set_xlim(0, 10.2)
    ax.set_xlabel("Average evaluation score")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, output_dir / "fig03_app_eval_scores.pdf")


def plot_completeness(app_rows: dict[str, dict[str, float]], output_dir: Path) -> None:
    complete = sum(row["complete"] for row in app_rows.values())
    partial = sum(row["partial"] for row in app_rows.values())
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    ax.barh(["All apps"], [complete], color="#2f6bff", label=f"Complete ({int(complete)})")
    ax.barh(["All apps"], [partial], left=[complete], color="#f59e0b", label=f"Partial ({int(partial)})")
    ax.set_xlabel("Saved trajectories")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax.grid(axis="x", alpha=0.25)
    _save(fig, output_dir / "fig04_completeness_distribution.pdf")


def plot_complete_partial_scores(samples: list[EvalSample], output_dir: Path) -> None:
    grouped = {
        "Complete": [s.score for s in samples if s.kind == "complete" and s.status != "error" and s.score > 0],
        "Partial": [s.score for s in samples if s.kind == "partial" and s.status != "error" and s.score > 0],
    }
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    data = [values or [0] for values in grouped.values()]
    ax.boxplot(data, tick_labels=list(grouped), showmeans=True, patch_artist=True, boxprops={"facecolor": "#e8eefc"})
    ax.set_ylabel("Eval score")
    ax.set_ylim(0, max(10, max((max(v) for v in data if v), default=0) * 1.1))
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output_dir / "fig05_complete_partial_scores.pdf")


def plot_efficiency(app_rows: dict[str, dict[str, float]], output_dir: Path) -> None:
    ordered = sorted(app_rows, key=lambda app: app_rows[app]["wall_time_sec"], reverse=True)
    totals = [app_rows[app]["total"] for app in ordered]
    hours = [app_rows[app]["wall_time_sec"] / 3600 for app in ordered]
    sec_per_trace = [app_rows[app]["wall_time_sec"] / app_rows[app]["total"] if app_rows[app]["total"] else 0 for app in ordered]
    sec_per_step = [app_rows[app]["wall_time_sec"] / app_rows[app]["step_count"] if app_rows[app]["step_count"] else 0 for app in ordered]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.8))
    axes[0].bar(ordered, totals, color="#2f6bff")
    axes[0].set_ylabel("Collected trajectories")
    axes[0].set_xlabel("App")
    axes[0].tick_params(axis="x", rotation=35)
    ax2 = axes[0].twinx()
    ax2.plot(ordered, hours, color="#d94c4c", marker="o", linewidth=1.8)
    ax2.set_ylabel("Runtime (hours)")
    axes[0].text(-0.09, 1.04, "a", transform=axes[0].transAxes, fontweight="bold")
    x = range(len(ordered))
    width = 0.35
    axes[1].bar([i - width / 2 for i in x], sec_per_trace, width, label="sec/trajectory", color="#18a058")
    axes[1].bar([i + width / 2 for i in x], sec_per_step, width, label="sec/step", color="#f59e0b")
    axes[1].set_xticks(list(x), ordered, rotation=35)
    axes[1].set_ylabel("Seconds")
    axes[1].legend(frameon=False)
    axes[1].text(-0.09, 1.04, "b", transform=axes[1].transAxes, fontweight="bold")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, output_dir / "fig06_collection_efficiency.pdf")


def plot_operation_mix(source_path: Path, output_dir: Path) -> None:
    with source_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels = [row["operation"] for row in rows]
    shares = [_safe_float(row["share_percent"]) for row in rows]
    if labels != ["Click", "Click+input", "Swipe"] or not math.isclose(sum(shares), 100.0, abs_tol=0.05):
        raise ValueError(f"Invalid operation-share data in {source_path}")

    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    bars = ax.barh(labels, shares, color=["#3471E8", "#F28E2B", "#4DB6AC"], height=0.56)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of executed operations (%)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, share in zip(bars, shares):
        ax.text(
            share + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1f}%",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(output_dir / "fig09_coverage_action_summary.svg", bbox_inches="tight")
    _save(fig, output_dir / "fig09_coverage_action_summary.pdf")


def plot_ablation_quality(source_path: Path, output_dir: Path) -> None:
    with source_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    features = [
        "full",
        "triple_verify",
        "replay_recovery",
        "candidate_dedup",
        "already_explored_filter",
        "popup_auto_dismiss",
        "hierarchy_text_decider",
        "ui_semantic_collect",
    ]
    labels = [
        "Full",
        "Triple",
        "Replay",
        "Dedup",
        "Explored",
        "Popup",
        "Hier-text",
        "UI sem.",
    ]
    apps = [
        ("Toutiao", "#3471E8", "fig11a_toutiao_quality_delta.pdf"),
        ("XHS", "#ED956B", "fig11b_xhs_quality_delta.pdf"),
    ]
    records = {(row["app"], row["feature"]): row for row in rows}
    missing = [
        (app, feature)
        for app, _, _ in apps
        for feature in features
        if (app, feature) not in records
    ]
    if missing:
        raise ValueError(f"Missing ablation values in {source_path}: {missing}")

    x = list(range(len(features)))
    for app, color, filename in apps:
        full_score = _safe_float(records[(app, "full")]["on_score"])
        app_scores = [
            full_score if feature == "full" else _safe_float(records[(app, feature)]["off_score"])
            for feature in features
        ]
        app_deltas = [_safe_float(records[(app, feature)]["score_delta"]) for feature in features]
        fig, ax = plt.subplots(figsize=(3.35, 2.45))
        bars = ax.bar(x, app_scores, width=0.68, color=color, zorder=2)
        ax.axhline(
            full_score,
            color=color,
            linestyle=(0, (4, 3)),
            linewidth=1.0,
            alpha=0.85,
            zorder=1,
        )
        ax.axhline(0, color="#111827", linewidth=1.0)
        ax.set_title("Xiaohongshu" if app == "XHS" else app, fontsize=9, fontweight="bold")
        ax.set_ylabel("Correctness score")
        ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0, 10.7)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for index, (bar, score, delta, feature) in enumerate(
            zip(bars, app_scores, app_deltas, features)
        ):
            label = f"{score:.2f}" if feature == "full" else f"{delta:+.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.10 + (0.28 if index % 2 else 0),
                label,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4},
            )
        fig.tight_layout()
        _save(fig, output_dir / filename)


def plot_backtrack_success(output_dir: Path) -> None:
    labels = ["No triple", "No replay", "Full"]
    direct = [15.2, 58.5, 72.8]
    final = [30.1, 62.3, 83.0]
    x = list(range(len(labels)))
    width = 0.32
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    direct_bars = ax.bar([i - width / 2 for i in x], direct, width, label="Direct", color="#D97706")
    final_bars = ax.bar([i + width / 2 for i in x], final, width, label="Final", color="#2563EB")
    ax.set_ylabel("Backtracking success rate (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    for bars in (direct_bars, final_bars):
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig13_xiaohongshu_backtrack_success.svg", bbox_inches="tight")
    _save(fig, output_dir / "fig13_xiaohongshu_backtrack_success.pdf")


def plot_app_coverage(app_rows: dict[str, dict[str, float]], output_dir: Path) -> None:
    counts = Counter(_app_category(app) for app in app_rows)
    labels = list(counts)
    values = [counts[label] for label in labels]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.bar(labels, values, color="#7a4cc2")
    ax.set_ylabel("Covered apps")
    ax.set_xlabel("App category")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output_dir / "fig07_app_coverage.pdf")


def plot_failure_reasons(metas: list[TraceMeta], output_dir: Path) -> None:
    counts = Counter(meta.saved_reason or "unknown" for meta in metas if meta.kind == "partial")
    if not counts:
        counts["none"] = 0
    labels, values = zip(*counts.most_common())
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.bar(labels, values, color="#d94c4c")
    ax.set_ylabel("Partial trajectories")
    ax.set_xlabel("Saved reason")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output_dir / "fig08_partial_failure_reasons.pdf")


def plot_length_and_score_distributions(metas: list[TraceMeta], samples: list[EvalSample], output_dir: Path) -> None:
    lengths = [meta.path_length for meta in metas if meta.path_length > 0]
    scores = [sample.score for sample in samples if sample.status != "error" and sample.score > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    axes[0].hist(lengths or [0], bins=min(12, max(3, len(set(lengths)) or 3)), color="#2f6bff", alpha=0.85)
    axes[0].set_xlabel("Path length (actions)")
    axes[0].set_ylabel("Trajectories")
    axes[1].hist(scores or [0], bins=10, range=(0, 10), color="#18a058", alpha=0.85)
    axes[1].set_xlabel("Eval score")
    axes[1].set_ylabel("Trajectories")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    _save(fig, output_dir / "fig09_length_score_distributions.pdf")


def plot_quality_efficiency(app_rows: dict[str, dict[str, float]], output_dir: Path) -> None:
    apps = [app for app in app_rows if math.isfinite(app_rows[app]["avg_eval_score"])]
    x = [app_rows[app]["wall_time_sec"] / app_rows[app]["total"] if app_rows[app]["total"] else 0 for app in apps]
    y = [app_rows[app]["avg_eval_score"] for app in apps]
    sizes = [max(40, app_rows[app]["total"] * 30) for app in apps]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter(x, y, s=sizes, color="#2f6bff", alpha=0.7, edgecolor="#1f2937")
    for app, xv, yv in zip(apps, x, y):
        ax.text(xv, yv, app, fontsize=9, ha="left", va="bottom")
    ax.set_xlabel("Seconds per trajectory")
    ax.set_ylabel("Average eval score")
    ax.set_ylim(0, max(10, max(y, default=0) * 1.1))
    ax.grid(alpha=0.25)
    _save(fig, output_dir / "fig10_quality_efficiency_tradeoff.pdf")


def write_csvs(app_rows: dict[str, dict[str, float]], samples: list[EvalSample], output_dir: Path) -> None:
    score_by_app: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        if sample.status != "error" and sample.score > 0:
            score_by_app[sample.app].append(sample.score)
    with (output_dir / "main_results_table.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "app",
            "category",
            "trajectory_count",
            "complete_count",
            "partial_count",
            "complete_rate",
            "avg_eval_score",
            "runtime_sec",
            "avg_sec_per_trajectory",
            "step_count",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for app, row in sorted(app_rows.items(), key=lambda item: item[1]["total"], reverse=True):
            total = row["total"]
            scores = score_by_app.get(app, [])
            writer.writerow(
                {
                    "app": app,
                    "category": _app_category(app),
                    "trajectory_count": int(total),
                    "complete_count": int(row["complete"]),
                    "partial_count": int(row["partial"]),
                    "complete_rate": round(row["complete"] / total, 4) if total else 0,
                    "avg_eval_score": round(sum(scores) / len(scores), 3) if scores else "",
                    "runtime_sec": round(row["wall_time_sec"], 3),
                    "avg_sec_per_trajectory": round(row["wall_time_sec"] / total, 3) if total else "",
                    "step_count": int(row["step_count"]),
                }
            )


def write_latex_snippets(output_dir: Path, figure_prefix: str) -> None:
    snippets = [
        (r"fig:autosearch-pipeline", "fig01_pipeline_flow.pdf", "AutoSearch data collection and evaluation pipeline."),
        (r"fig:app-trajectory-counts", "fig02_app_trajectory_counts.pdf", "Collected trajectory counts by application."),
        (r"fig:app-eval-scores", "fig03_app_eval_scores.pdf", "Average trajectory evaluation score by application."),
        (r"fig:complete-partial-scores", "fig05_complete_partial_scores.pdf", "Evaluation score distributions for complete and partial paths."),
        (r"fig:collection-efficiency", "fig06_collection_efficiency.pdf", "Collection efficiency measured by runtime, saved trajectories, and average time cost."),
        (r"fig:quality-efficiency", "fig10_quality_efficiency_tradeoff.pdf", "Quality-efficiency tradeoff across applications."),
    ]
    lines = ["% Generated by auto_explore/scripts/plot_paper_figures.py", ""]
    for label, filename, caption in snippets:
        lines.extend(
            [
                r"\begin{figure}[t]",
                r"\centering",
                rf"\includegraphics[width=0.95\columnwidth]{{{figure_prefix}/{filename}}}",
                rf"\caption{{{caption}}}",
                rf"\label{{{label}}}",
                r"\end{figure}",
                "",
            ]
        )
    (output_dir / "figure_snippets.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Generate Auto-Explore paper figures.")
    parser.add_argument("--results-root", type=Path, default=repo_root / "auto_explore/results")
    parser.add_argument("--eval-root", type=Path, default=repo_root / "auto_explore/eval/results")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "auto_explore/figures/paper")
    parser.add_argument(
        "--main-results-csv",
        type=Path,
        default=repo_root / "auto_explore/figures/paper/main_results_table.csv",
    )
    parser.add_argument("--latex-figure-prefix", default="../auto_explore/figures/paper")
    args = parser.parse_args()

    _configure_matplotlib(repo_root)
    runs = load_runs(args.results_root)
    samples = load_eval_samples(args.eval_root)
    metas = load_trace_meta(args.results_root)
    if not runs:
        raise SystemExit(f"No metrics.json files found under {args.results_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    app_rows = load_main_results_table(args.main_results_csv)
    plot_pipeline_flow(args.output_dir)
    app_order = plot_app_counts(app_rows, args.output_dir)
    plot_app_scores(app_rows, app_order, args.output_dir)
    plot_complete_partial_scores(samples, args.output_dir)
    plot_efficiency(app_rows, args.output_dir)
    plot_operation_mix(args.output_dir / "coverage_action_summary.csv", args.output_dir)
    plot_ablation_quality(
        repo_root / "auto_explore/figures/ablation_stacked/ablation_stacked_data.csv",
        args.output_dir,
    )
    plot_backtrack_success(args.output_dir)
    plot_quality_efficiency(app_rows, args.output_dir)
    write_latex_snippets(args.output_dir, args.latex_figure_prefix)

    print(f"Wrote paper figures to {args.output_dir}")
    print(f"Runs: {len(runs)}; apps: {len(app_rows)}; eval samples: {len(samples)}; trace metadata files: {len(metas)}")


if __name__ == "__main__":
    main()
