from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image


COLORS = {
    "ink": "#243043",
    "muted": "#667085",
    "line": "#B8C2D1",
    "panel": "#F7F9FC",
    "ours": "#2F67D8",
    "ours_light": "#DCE8FF",
    "explorer": "#3A8D7C",
    "explorer_light": "#DDF2EC",
    "filter": "#A97516",
    "filter_light": "#FFF1C7",
    "recovery": "#8A5FB5",
    "recovery_light": "#EEE4F7",
    "random": "#D98B5F",
    "random_light": "#F7D9C8",
    "neutral": "#7D8796",
    "neutral_light": "#E3E7ED",
    "success": "#239B63",
    "danger": "#CC4B4B",
    "core_bg": "#F2F6FE",
    "core_line": "#C8D8F5",
}

FONT_LARGE = 7.4
FONT_SMALL = 5.8


def configure_matplotlib(repo_root: Path) -> None:
    font_path = repo_root / "msyh.ttf"
    if font_path.exists():
        mpl.font_manager.fontManager.addfont(str(font_path))
        font_name = mpl.font_manager.FontProperties(fname=str(font_path)).get_name()
        sans = [font_name, "Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
    else:
        sans = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": sans,
            "font.size": FONT_SMALL,
            "axes.titlesize": FONT_LARGE,
            "axes.labelsize": FONT_SMALL,
            "xtick.labelsize": FONT_SMALL,
            "ytick.labelsize": FONT_SMALL,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
        }
    )


def save_publication_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".svg"), facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(output_base.with_suffix(".png"), dpi=400, facecolor="white")
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.02,
        1.03,
        label,
        transform=ax.transAxes,
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
        va="bottom",
    )


def add_ui_crop(
    parent: plt.Axes,
    image_path: Path,
    crop_box: tuple[int, int, int, int],
    marker_xy: tuple[int, int],
    bounds: tuple[float, float, float, float],
    step: str,
    intent: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    crop = image.crop(crop_box)
    ax = parent.inset_axes(bounds)
    ax.imshow(crop)
    marker_x = marker_xy[0] - crop_box[0]
    marker_y = marker_xy[1] - crop_box[1]
    ax.scatter(
        [marker_x],
        [marker_y],
        s=44,
        color=COLORS["ours"],
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["line"])
        spine.set_linewidth(0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(step, loc="left", pad=2, fontsize=FONT_LARGE, fontweight="bold", color=COLORS["ink"])
    ax.text(
        0.5,
        -0.16,
        intent,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_SMALL,
        color=COLORS["ink"],
    )


def add_flow_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    icon: str | None = None,
    icon_layout: str = "side",
) -> tuple[object, tuple[plt.Text, plt.Text]]:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
    )
    ax.add_patch(patch)
    if icon is not None:
        draw_flow_icon(ax, x, y, width, height, icon, edgecolor, icon_layout)
    stacked_icon = icon is not None and icon_layout == "stacked"
    text_x = x + width * (0.64 if icon is not None and not stacked_icon else 0.50)
    title_y = y + height * (0.44 if stacked_icon else 0.64)
    subtitle_y = y + height * (0.18 if stacked_icon else 0.29)
    title_artist = ax.text(
        text_x,
        title_y,
        title,
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    subtitle_artist = ax.text(
        text_x,
        subtitle_y,
        subtitle,
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
        linespacing=0.95,
    )
    return patch, (title_artist, subtitle_artist)


def draw_flow_icon(
    parent: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    kind: str,
    color: str,
    layout: str = "side",
) -> None:
    """Draw a compact vector icon inside a flow node."""
    if layout == "stacked":
        bounds = [x + width * 0.40, y + height * 0.62, width * 0.20, height * 0.30]
    else:
        bounds = [x + width * 0.055, y + height * 0.25, width * 0.24, height * 0.50]
    icon_ax = parent.inset_axes(bounds, transform=parent.transData)
    icon_ax.set_xlim(0, 1)
    icon_ax.set_ylim(0, 1)
    icon_ax.set_aspect("equal")
    icon_ax.axis("off")
    line = {"color": color, "linewidth": 1.25, "solid_capstyle": "round"}

    if kind == "observe":
        icon_ax.add_patch(Rectangle((0.24, 0.10), 0.52, 0.80, fill=False, edgecolor=color, linewidth=1.25))
        icon_ax.plot([0.40, 0.60], [0.20, 0.20], **line)
        icon_ax.plot([0.34, 0.66], [0.75, 0.75], **line)
    elif kind == "explorer":
        icon_ax.add_patch(Circle((0.50, 0.60), 0.24, fill=False, edgecolor=color, linewidth=1.25))
        icon_ax.plot([0.39, 0.61], [0.31, 0.31], **line)
        icon_ax.plot([0.42, 0.58], [0.21, 0.21], **line)
        for x0, y0, x1, y1 in [(0.50, 0.92, 0.50, 0.99), (0.18, 0.76, 0.10, 0.81), (0.82, 0.76, 0.90, 0.81)]:
            icon_ax.plot([x0, x1], [y0, y1], **line)
    elif kind == "filter":
        icon_ax.add_patch(
            Polygon(
                [(0.12, 0.84), (0.88, 0.84), (0.62, 0.49), (0.62, 0.20), (0.40, 0.08), (0.40, 0.49)],
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.25,
                joinstyle="round",
            )
        )
    elif kind == "decider":
        icon_ax.add_patch(
            Polygon(
                [(0.18, 0.90), (0.80, 0.49), (0.56, 0.43), (0.74, 0.15), (0.57, 0.05), (0.39, 0.34), (0.18, 0.20)],
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.25,
                joinstyle="round",
            )
        )
    elif kind == "verify":
        icon_ax.add_patch(Circle((0.50, 0.50), 0.35, fill=False, edgecolor=color, linewidth=1.25))
        icon_ax.plot([0.28, 0.45, 0.73], [0.50, 0.31, 0.69], **line)
    elif kind == "artifacts":
        icon_ax.add_patch(
            Polygon(
                [(0.12, 0.72), (0.40, 0.72), (0.50, 0.61), (0.88, 0.61), (0.82, 0.20), (0.18, 0.20)],
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.25,
                joinstyle="round",
            )
        )
        icon_ax.plot([0.13, 0.88], [0.61, 0.61], **line)
    elif kind == "recovery":
        icon_ax.add_patch(
            FancyArrowPatch(
                (0.23, 0.28),
                (0.78, 0.42),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=1.25,
                color=color,
                connectionstyle="arc3,rad=-0.75",
            )
        )
        icon_ax.plot([0.23, 0.23, 0.42], [0.28, 0.51, 0.51], **line)
    elif kind == "judge":
        icon_ax.add_patch(Rectangle((0.24, 0.12), 0.52, 0.72, fill=False, edgecolor=color, linewidth=1.25))
        icon_ax.add_patch(Rectangle((0.39, 0.77), 0.22, 0.12, facecolor="white", edgecolor=color, linewidth=1.1))
        icon_ax.plot([0.34, 0.46, 0.67], [0.45, 0.32, 0.59], **line)


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = COLORS["ink"],
    connectionstyle: str = "arc3",
    linestyle: str = "-",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color=color,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
        )
    )


def add_decision_diamond(
    ax: plt.Axes,
    center: tuple[float, float],
    radius_x: float,
    radius_y: float,
    title: str,
    subtitle: str,
) -> tuple[object, tuple[plt.Text, plt.Text]]:
    cx, cy = center
    patch = Polygon(
        [(cx, cy + radius_y), (cx + radius_x, cy), (cx, cy - radius_y), (cx - radius_x, cy)],
        closed=True,
        facecolor=COLORS["ours_light"],
        edgecolor=COLORS["ours"],
        linewidth=1.15,
        joinstyle="round",
    )
    ax.add_patch(patch)
    icon_ax = ax.inset_axes([cx - 0.014, cy + 0.040, 0.028, 0.058], transform=ax.transData)
    icon_ax.set_xlim(0, 1)
    icon_ax.set_ylim(0, 1)
    icon_ax.set_aspect("equal")
    icon_ax.axis("off")
    icon_ax.add_patch(Circle((0.5, 0.5), 0.40, fill=False, edgecolor=COLORS["ours"], linewidth=1.15))
    icon_ax.plot([0.27, 0.44, 0.74], [0.50, 0.31, 0.69], color=COLORS["ours"], linewidth=1.15, solid_capstyle="round")
    title_artist = ax.text(
        cx,
        cy - 0.005,
        title,
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    subtitle_artist = ax.text(
        cx,
        cy - 0.052,
        subtitle,
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    return patch, (title_artist, subtitle_artist)


def draw_dfs_badge(parent: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    badge_ax = parent.inset_axes(bounds, transform=parent.transData)
    badge_ax.set_xlim(0, 1)
    badge_ax.set_ylim(0, 1)
    badge_ax.set_aspect("equal")
    badge_ax.axis("off")
    badge_ax.plot([0.26, 0.72], [0.50, 0.76], color=COLORS["ours"], linewidth=1.15)
    badge_ax.plot([0.26, 0.72], [0.50, 0.24], color=COLORS["ours"], linewidth=1.15)
    for center in [(0.22, 0.50), (0.76, 0.76), (0.76, 0.24)]:
        badge_ax.add_patch(Circle(center, 0.12, facecolor="white", edgecolor=COLORS["ours"], linewidth=1.05))


def validate_node_text(fig: plt.Figure, checks: list[tuple[str, object, tuple[plt.Text, plt.Text]]]) -> None:
    """Fail the export when a node label crosses its enclosing shape."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    violations: list[str] = []
    for name, patch, artists in checks:
        patch_box = patch.get_window_extent(renderer)
        for artist in artists:
            text_box = artist.get_window_extent(renderer)
            outside_box = (
                text_box.x0 < patch_box.x0 + 2
                or text_box.x1 > patch_box.x1 - 2
                or text_box.y0 < patch_box.y0 + 2
                or text_box.y1 > patch_box.y1 - 2
            )
            outside_polygon = False
            if isinstance(patch, Polygon):
                display_path = patch.get_path().transformed(patch.get_transform())
                corners = np.array(
                    [
                        [text_box.x0, text_box.y0],
                        [text_box.x0, text_box.y1],
                        [text_box.x1, text_box.y0],
                        [text_box.x1, text_box.y1],
                    ]
                )
                outside_polygon = not np.all(display_path.contains_points(corners, radius=-2.0))
            if outside_box or outside_polygon:
                violations.append(f"{name}: {artist.get_text()!r}")
    if violations:
        raise ValueError("Flow-node text exceeds its container: " + "; ".join(violations))


def plot_method_overview(repo_root: Path, output_dir: Path) -> None:
    run_path = (
        repo_root
        / "auto_explore"
        / "results"
        / "ablation"
        / "20260429_001630_淘宝"
        / "E0_full"
        / "run_001"
        / "data"
        / "paths"
        / "path_0001"
    )
    screenshots = [run_path / name for name in ("1.jpg", "2.jpg", "6.jpg")]
    missing = [path for path in screenshots if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing method-figure screenshots: {missing}")

    fig = plt.figure(figsize=(7.2, 4.25), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.92, 1.30], hspace=0.28)

    trajectory_ax = fig.add_subplot(gs[0])
    trajectory_ax.set_axis_off()
    panel_label(trajectory_ax, "a")
    trajectory_ax.text(
        0.02,
        1.03,
        "A real UI path is expressed as a sequence of atomic semantic intents",
        transform=trajectory_ax.transAxes,
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
        va="bottom",
    )
    crop_specs = [
        (screenshots[0], (0, 1320, 720, 1612), (648, 1556), "Step 1", 'Open "My Taobao"'),
        (screenshots[1], (0, 430, 720, 780), (86, 645), "Step 2", 'Select "Pending payment"'),
        (screenshots[2], (0, 25, 720, 340), (328, 105), "Step 6", "Open order search"),
    ]
    x_positions = [0.03, 0.37, 0.71]
    for x, (path, crop, marker, step, intent) in zip(x_positions, crop_specs):
        add_ui_crop(
            trajectory_ax,
            path,
            crop,
            marker,
            (x, 0.23, 0.26, 0.68),
            step,
            intent,
        )
    add_arrow(trajectory_ax, (0.30, 0.49), (0.36, 0.49), COLORS["ours"])
    add_arrow(trajectory_ax, (0.64, 0.49), (0.70, 0.49), COLORS["ours"])
    trajectory_ax.text(
        0.50,
        0.02,
        "Blue markers denote grounded actions; only interaction-relevant UI regions are shown.",
        transform=trajectory_ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    flow_ax = fig.add_subplot(gs[1])
    flow_ax.set_xlim(0, 1)
    flow_ax.set_ylim(0, 1)
    flow_ax.set_axis_off()
    panel_label(flow_ax, "b")
    flow_ax.text(
        0.02,
        1.03,
        "Online semantic DFS expands only verified transitions and restores the parent state",
        transform=flow_ax.transAxes,
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
        va="bottom",
    )

    flow_ax.add_patch(
        FancyBboxPatch(
            (0.185, 0.07),
            0.655,
            0.78,
            boxstyle="round,pad=0.012,rounding_size=0.022",
            facecolor=COLORS["core_bg"],
            edgecolor=COLORS["core_line"],
            linewidth=0.8,
            zorder=-2,
        )
    )
    draw_dfs_badge(flow_ax, (0.202, 0.785, 0.026, 0.055))
    flow_ax.text(
        0.235,
        0.82,
        "AUTOSEARCH CORE  ·  SEMANTIC DFS CONTROLLER",
        fontsize=FONT_SMALL,
        fontweight="bold",
        color=COLORS["ours"],
        va="center",
    )

    node_y = 0.52
    node_h = 0.24
    node_checks: list[tuple[str, object, tuple[plt.Text, plt.Text]]] = []
    node_checks.append(("Observe", *add_flow_box(flow_ax, 0.02, node_y, 0.14, node_h, "Observe", "screen +\nUI tree", COLORS["panel"], COLORS["neutral"], "observe")))
    node_checks.append(("Explore", *add_flow_box(flow_ax, 0.22, node_y, 0.14, node_h, "Explore", "rank semantic\ngoals", COLORS["ours_light"], COLORS["ours"], "explorer")))
    node_checks.append(("Safety", *add_flow_box(flow_ax, 0.39, node_y, 0.13, node_h, "Safety", "dedup +\nguards", COLORS["ours_light"], COLORS["ours"], "filter")))
    node_checks.append(("Ground", *add_flow_box(flow_ax, 0.55, node_y, 0.14, node_h, "Ground", "one device\naction", COLORS["ours_light"], COLORS["ours"], "decider")))
    node_checks.append(("Verify", *add_decision_diamond(flow_ax, (0.765, 0.64), 0.060, 0.145, "Verify", "3 signals")))
    node_checks.append(("Save", *add_flow_box(flow_ax, 0.855, node_y, 0.13, node_h, "Save", "complete /\npartial paths", COLORS["panel"], COLORS["neutral"], "artifacts")))

    add_arrow(flow_ax, (0.16, 0.64), (0.22, 0.64))
    add_arrow(flow_ax, (0.36, 0.64), (0.39, 0.64))
    add_arrow(flow_ax, (0.52, 0.64), (0.55, 0.64))
    add_arrow(flow_ax, (0.69, 0.64), (0.705, 0.64))
    add_arrow(flow_ax, (0.825, 0.64), (0.855, 0.64), COLORS["ours"])
    flow_ax.text(0.840, 0.685, "valid", fontsize=FONT_SMALL, color=COLORS["ours"], ha="center")

    node_checks.append(
        (
            "Recover parent",
            *add_flow_box(
                flow_ax,
                0.43,
                0.13,
                0.25,
                0.20,
                "Recover parent",
                "semantic backtrack · replay",
                COLORS["recovery_light"],
                COLORS["recovery"],
                "recovery",
            ),
        )
    )
    add_arrow(flow_ax, (0.765, 0.495), (0.68, 0.28), COLORS["recovery"], connectionstyle="arc3,rad=0.12")
    flow_ax.text(0.795, 0.385, "invalid", fontsize=FONT_SMALL, color=COLORS["recovery"], ha="center")
    add_arrow(flow_ax, (0.43, 0.22), (0.29, 0.52), COLORS["recovery"], connectionstyle="arc3,rad=-0.28")
    flow_ax.text(0.30, 0.10, "next sibling from verified parent", fontsize=FONT_SMALL, color=COLORS["recovery"], ha="center")

    node_checks.append(
        (
            "Offline judge",
            *add_flow_box(
                flow_ax,
                0.84,
                0.10,
                0.145,
                0.23,
                "Offline judge",
                "trajectory quality",
                COLORS["panel"],
                COLORS["neutral"],
                "judge",
                "stacked",
            ),
        )
    )
    add_arrow(flow_ax, (0.93, 0.52), (0.92, 0.33), COLORS["neutral"])

    validate_node_text(fig, node_checks)

    save_publication_figure(fig, output_dir / "fig01_method_overview")


def load_baseline_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No baseline rows found in {csv_path}")
    return rows


def plot_baseline(repo_root: Path, output_dir: Path) -> None:
    csv_path = repo_root / "auto_explore" / "figures" / "baseline" / "baseline_netease_data.csv"
    rows = load_baseline_rows(csv_path)
    display_names = {
        "autosearch": "AutoSearch",
        "random_sequence": "Random sequence",
        "random_dfs": "Random DFS",
    }
    row_by_id = {row["method_id"]: row for row in rows}
    order = ["autosearch", "random_sequence", "random_dfs"]
    rows = [row_by_id[key] for key in order]
    names = [display_names[row["method_id"]] for row in rows]
    overall = np.array([float(row["correctness_score"]) for row in rows])
    samples = [int(row["sample_count"]) for row in rows]
    errors = [int(row["error_count"]) for row in rows]
    subscore_fields = [
        "trajectory_completeness_score",
        "image_coherence_score",
        "task_operation_match_score",
    ]
    subscores = np.array([[float(row[field]) for field in subscore_fields] for row in rows])

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.50),
        gridspec_kw={"width_ratios": [1.35, 0.90], "wspace": 0.32},
        facecolor="white",
    )

    panel_label(ax_a, "a")
    ax_a.set_title("AutoSearch leads by 1.42–3.94 points", loc="left", x=0.04, pad=7, fontweight="bold")
    colors = [COLORS["ours"], COLORS["line"], COLORS["neutral"]]
    y = np.arange(len(names))
    bars = ax_a.barh(y, overall, height=0.54, color=colors, edgecolor="white", linewidth=0.8)
    ax_a.set_yticks(y, names)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 10.5)
    ax_a.set_xlabel("Mean trajectory correctness (0–10)")
    ax_a.set_xticks(np.arange(0, 11, 2))
    ax_a.grid(axis="x", color="#E5E9F0", linewidth=0.6)
    ax_a.set_axisbelow(True)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    for idx, (bar, value, n, err) in enumerate(zip(bars, overall, samples, errors)):
        ax_a.text(value + 0.12, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=FONT_LARGE, fontweight="bold", color=COLORS["ink"])
        count_label = f"n={n}" if err == 0 else f"n={n} · {err} errors"
        ax_a.text(0.18, bar.get_y() + bar.get_height() / 2, count_label, va="center", fontsize=FONT_SMALL, color="white" if idx == 0 else COLORS["ink"])

    panel_label(ax_b, "b")
    ax_b.set_title("Gains span all judge dimensions", loc="left", x=0.04, pad=7, fontweight="bold")
    cmap = LinearSegmentedColormap.from_list("score_blues", ["#F2F5FA", "#AFC8F5", COLORS["ours"]])
    ax_b.imshow(subscores, cmap=cmap, vmin=5.5, vmax=10.0, aspect="auto")
    ax_b.set_xticks(np.arange(len(subscore_fields)), ["Complete", "Coherence", "Task match"])
    ax_b.set_yticks(np.arange(len(names)), names)
    ax_b.tick_params(length=0)
    for row_idx in range(subscores.shape[0]):
        for col_idx in range(subscores.shape[1]):
            value = subscores[row_idx, col_idx]
            ax_b.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=FONT_LARGE,
                fontweight="bold",
                color="white" if value >= 8.8 else COLORS["ink"],
            )
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    fig.text(
        0.50,
        0.01,
        "NetEase Cloud Music · one collected run per method · descriptive means only",
        ha="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(bottom=0.20)

    save_publication_figure(fig, output_dir / "fig08_netease_baseline")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / "auto_explore" / "figures" / "paper"
    configure_matplotlib(repo_root)
    plot_method_overview(repo_root, output_dir)
    plot_baseline(repo_root, output_dir)
    print(f"Wrote method and baseline figures to {output_dir}")


if __name__ == "__main__":
    main()
