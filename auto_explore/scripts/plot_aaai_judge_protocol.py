from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image


COLORS = {
    "ink": "#243043",
    "muted": "#667085",
    "line": "#B8C2D1",
    "panel": "#F6F8FB",
    "blue": "#2F67D8",
    "blue_fill": "#E7EFFF",
    "purple": "#7957C8",
    "purple_fill": "#EEE8FA",
    "teal": "#238B7A",
    "teal_fill": "#E2F4F0",
    "white": "#FFFFFF",
}

FONT_LARGE = 6.8
FONT_SMALL = 5.0


def configure_matplotlib(repo_root: Path) -> None:
    font_path = repo_root / "msyh.ttf"
    if font_path.exists():
        mpl.font_manager.fontManager.addfont(str(font_path))
        font_name = mpl.font_manager.FontProperties(fname=str(font_path)).get_name()
        fonts = [font_name, "Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
    else:
        fonts = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": fonts,
            "font.size": FONT_SMALL,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.9,
) -> FancyBboxPatch:
    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.009,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(card)
    return card


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    connectionstyle: str = "arc3,rad=0",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7.5,
            linewidth=1.0,
            color=color,
            connectionstyle=connectionstyle,
            shrinkA=1,
            shrinkB=1,
            zorder=5,
        )
    )


def add_trajectory_thumbnail(
    parent: plt.Axes,
    image_path: Path,
    crop_box: tuple[int, int, int, int],
    bounds: tuple[float, float, float, float],
    step: str,
) -> None:
    image = Image.open(image_path).convert("RGB").crop(crop_box)
    image_ax = parent.inset_axes(bounds, transform=parent.transData)
    image_ax.imshow(image)
    image_ax.set_xticks([])
    image_ax.set_yticks([])
    image_ax.set_title(
        step,
        loc="left",
        pad=1.5,
        fontsize=FONT_SMALL,
        fontweight="bold",
        color=COLORS["ink"],
    )
    for spine in image_ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["blue"])
        spine.set_linewidth(0.75)


def draw_robot_llm_icon(ax: plt.Axes, center_x: float, center_y: float) -> None:
    head_x = center_x - 0.065
    head_y = center_y - 0.040
    ax.add_patch(
        FancyBboxPatch(
            (head_x, head_y),
            0.130,
            0.080,
            boxstyle="round,pad=0.006,rounding_size=0.016",
            facecolor=COLORS["white"],
            edgecolor=COLORS["purple"],
            linewidth=1.1,
        )
    )
    ax.plot(
        [center_x, center_x],
        [head_y + 0.086, head_y + 0.108],
        color=COLORS["purple"],
        linewidth=1.0,
        solid_capstyle="round",
    )
    ax.add_patch(
        Circle(
            (center_x, head_y + 0.116),
            0.008,
            facecolor=COLORS["purple"],
            edgecolor=COLORS["purple"],
        )
    )
    for eye_x in (center_x - 0.030, center_x + 0.030):
        ax.add_patch(Circle((eye_x, center_y + 0.010), 0.008, facecolor=COLORS["purple"], edgecolor="none"))
    ax.plot(
        [center_x - 0.028, center_x + 0.028],
        [center_y - 0.018, center_y - 0.018],
        color=COLORS["purple"],
        linewidth=1.0,
        solid_capstyle="round",
    )
    ax.add_patch(
        FancyBboxPatch(
            (center_x + 0.047, center_y + 0.034),
            0.065,
            0.037,
            boxstyle="round,pad=0.003,rounding_size=0.009",
            facecolor=COLORS["purple"],
            edgecolor=COLORS["white"],
            linewidth=0.6,
            zorder=6,
        )
    )
    ax.text(
        center_x + 0.079,
        center_y + 0.052,
        "LLM",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        fontweight="bold",
        color=COLORS["white"],
        zorder=7,
    )


def draw_score_icon(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            0.050,
            0.064,
            facecolor=COLORS["white"],
            edgecolor=COLORS["teal"],
            linewidth=0.9,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.013, y + 0.054),
            0.024,
            0.015,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            facecolor=COLORS["teal"],
            edgecolor=COLORS["teal"],
            linewidth=0.5,
        )
    )
    for row_y in (y + 0.042, y + 0.026, y + 0.010):
        ax.plot([x + 0.011, x + 0.019], [row_y, row_y], color=COLORS["teal"], linewidth=0.8)
        ax.plot([x + 0.026, x + 0.041], [row_y, row_y], color=COLORS["line"], linewidth=0.8)


def draw_funnel_icon(ax: plt.Axes, center_x: float, center_y: float) -> None:
    ax.add_patch(
        Polygon(
            [
                (center_x - 0.040, center_y + 0.024),
                (center_x + 0.040, center_y + 0.024),
                (center_x + 0.014, center_y - 0.004),
                (center_x + 0.014, center_y - 0.033),
                (center_x - 0.014, center_y - 0.047),
                (center_x - 0.014, center_y - 0.004),
            ],
            closed=True,
            facecolor=COLORS["white"],
            edgecolor=COLORS["teal"],
            linewidth=1.0,
        )
    )


def validate_text_inside(
    fig: plt.Figure,
    checks: list[tuple[str, object, list[plt.Text]]],
) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    violations: list[str] = []
    for name, patch, artists in checks:
        patch_box = patch.get_window_extent(renderer)
        for artist in artists:
            text_box = artist.get_window_extent(renderer)
            if (
                text_box.x0 < patch_box.x0 + 2
                or text_box.x1 > patch_box.x1 - 2
                or text_box.y0 < patch_box.y0 + 2
                or text_box.y1 > patch_box.y1 - 2
            ):
                violations.append(f"{name}: {artist.get_text()!r}")
    if violations:
        raise ValueError("Judge-protocol text exceeds its card: " + "; ".join(violations))


def plot_judge_protocol(repo_root: Path, output_dir: Path) -> None:
    path_dir = (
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
    screenshots = [path_dir / "1.jpg", path_dir / "2.jpg", path_dir / "6.jpg"]
    missing = [path for path in screenshots if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing real trajectory screenshots: {missing}")

    fig = plt.figure(figsize=(3.40, 2.35), facecolor=COLORS["white"])
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.50,
        0.962,
        "Offline Trajectory Judge Protocol",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.50,
        0.918,
        "A separate multimodal LLM evaluates the complete saved path",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    isolation = add_card(ax, 0.285, 0.845, 0.430, 0.042, COLORS["panel"], COLORS["line"], linewidth=0.7)
    ax.add_patch(
        FancyBboxPatch(
            (0.304, 0.855),
            0.020,
            0.018,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor="none",
            edgecolor=COLORS["muted"],
            linewidth=0.75,
        )
    )
    ax.plot([0.309, 0.309, 0.319, 0.319], [0.873, 0.882, 0.882, 0.873], color=COLORS["muted"], linewidth=0.7)
    isolation_text = ax.text(
        0.520,
        0.866,
        "No feedback to online action selection",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    trajectory_card = add_card(ax, 0.025, 0.455, 0.565, 0.350, COLORS["blue_fill"], COLORS["blue"])
    trajectory_title = ax.text(
        0.307,
        0.774,
        "Saved trajectory",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    thumbnail_specs = [
        (screenshots[0], (0, 1320, 720, 1612), (0.050, 0.578, 0.155, 0.135), "Step 1"),
        (screenshots[1], (0, 430, 720, 780), (0.230, 0.578, 0.155, 0.135), "Step 2"),
        (screenshots[2], (0, 25, 720, 340), (0.410, 0.578, 0.155, 0.135), "Step 6"),
    ]
    for image_path, crop_box, bounds, step in thumbnail_specs:
        add_trajectory_thumbnail(ax, image_path, crop_box, bounds, step)
    ax.plot([0.205, 0.229], [0.646, 0.646], color=COLORS["blue"], linewidth=0.8)
    ax.plot([0.385, 0.409], [0.646, 0.646], color=COLORS["blue"], linewidth=0.8)
    artifact_text = ax.text(
        0.307,
        0.505,
        "task | actions/react | screenshots | click points",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    judge_card = add_card(ax, 0.655, 0.455, 0.320, 0.350, COLORS["purple_fill"], COLORS["purple"])
    draw_robot_llm_icon(ax, 0.815, 0.686)
    judge_title = ax.text(
        0.815,
        0.552,
        "Multimodal LLM judge",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    judge_subtitle = ax.text(
        0.815,
        0.505,
        "reads the full path",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    add_arrow(ax, (0.594, 0.630), (0.651, 0.630), COLORS["purple"])

    score_card = add_card(ax, 0.025, 0.070, 0.700, 0.290, COLORS["teal_fill"], COLORS["teal"])
    draw_score_icon(ax, 0.079, 0.285)
    score_title = ax.text(
        0.395,
        0.324,
        "Structured scorecard",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    score_rows: list[plt.Text] = []
    row_specs = [
        ("Trajectory completeness", 0.263),
        ("Image coherence", 0.211),
        ("Task-operation match", 0.159),
    ]
    for label, row_y in row_specs:
        label_artist = ax.text(
            0.095,
            row_y,
            label,
            ha="left",
            va="center",
            fontsize=FONT_SMALL,
            color=COLORS["ink"],
        )
        score_rows.append(label_artist)
        for index in range(5):
            ax.add_patch(
                FancyBboxPatch(
                    (0.405 + index * 0.039, row_y - 0.010),
                    0.030,
                    0.020,
                    boxstyle="round,pad=0.001,rounding_size=0.004",
                    facecolor=COLORS["teal"] if index < 3 else COLORS["white"],
                    edgecolor=COLORS["teal"],
                    linewidth=0.55,
                )
            )
        range_artist = ax.text(
            0.650,
            row_y,
            "1-10",
            ha="center",
            va="center",
            fontsize=FONT_SMALL,
            fontweight="bold",
            color=COLORS["teal"],
        )
        score_rows.append(range_artist)
    diagnostics = ax.text(
        0.375,
        0.105,
        "diagnostics: grounding | continuity | termination",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    offline_card = add_card(ax, 0.765, 0.070, 0.210, 0.290, COLORS["panel"], COLORS["teal"])
    draw_funnel_icon(ax, 0.870, 0.284)
    offline_title = ax.text(
        0.870,
        0.218,
        "Offline only",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    offline_body = ax.text(
        0.870,
        0.137,
        "filter\nanalyze\ncompare",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
        linespacing=0.95,
    )
    add_arrow(ax, (0.755, 0.452), (0.690, 0.364), COLORS["teal"], connectionstyle="arc3,rad=0.08")
    add_arrow(ax, (0.875, 0.452), (0.872, 0.364), COLORS["teal"])

    validate_text_inside(
        fig,
        [
            ("isolation", isolation, [isolation_text]),
            ("trajectory", trajectory_card, [trajectory_title, artifact_text]),
            ("judge", judge_card, [judge_title, judge_subtitle]),
            ("score", score_card, [score_title, *score_rows, diagnostics]),
            ("offline", offline_card, [offline_title, offline_body]),
        ],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / "fig07_offline_trajectory_scoring_protocol"
    fig.savefig(output_base.with_suffix(".svg"), facecolor=COLORS["white"], bbox_inches=None, pad_inches=0)
    fig.savefig(output_base.with_suffix(".pdf"), facecolor=COLORS["white"], bbox_inches=None, pad_inches=0)
    fig.savefig(output_base.with_suffix(".png"), dpi=400, facecolor=COLORS["white"], bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    configure_matplotlib(repo_root)
    plot_judge_protocol(repo_root, repo_root / "auto_explore" / "figures" / "paper")


if __name__ == "__main__":
    main()
