from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


COLORS = {
    "ink": "#243043",
    "muted": "#667085",
    "neutral": "#7D8796",
    "neutral_fill": "#F4F6F8",
    "neutral_line": "#C8D0DB",
    "blue": "#2F67D8",
    "blue_fill": "#E5EEFF",
    "teal": "#238B7A",
    "teal_fill": "#E2F4F0",
    "white": "#FFFFFF",
}

FONT_LARGE = 6.4
FONT_SMALL = 5.2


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


def draw_icon(
    parent: plt.Axes,
    bounds: tuple[float, float, float, float],
    kind: str,
    color: str,
) -> None:
    ax = parent.inset_axes(bounds, transform=parent.transData)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    line = {"color": color, "linewidth": 1.05, "solid_capstyle": "round"}

    if kind == "human":
        ax.add_patch(Circle((0.50, 0.72), 0.16, fill=False, edgecolor=color, linewidth=1.05))
        ax.plot([0.50, 0.50], [0.54, 0.25], **line)
        ax.plot([0.24, 0.50, 0.76], [0.43, 0.54, 0.43], **line)
        ax.plot([0.50, 0.32], [0.25, 0.06], **line)
        ax.plot([0.50, 0.68], [0.25, 0.06], **line)
    elif kind == "script":
        ax.add_patch(Rectangle((0.23, 0.10), 0.54, 0.78, fill=False, edgecolor=color, linewidth=1.05))
        ax.plot([0.34, 0.66], [0.64, 0.64], **line)
        ax.plot([0.34, 0.66], [0.47, 0.47], **line)
        ax.plot([0.34, 0.56], [0.30, 0.30], **line)
    elif kind == "testing":
        ax.add_patch(Rectangle((0.18, 0.18), 0.64, 0.64, fill=False, edgecolor=color, linewidth=1.05))
        ax.plot([0.18, 0.82], [0.50, 0.50], **line)
        ax.plot([0.50, 0.50], [0.18, 0.82], **line)
        ax.add_patch(Circle((0.66, 0.66), 0.07, facecolor=color, edgecolor="none"))
    elif kind == "target":
        ax.add_patch(Circle((0.50, 0.50), 0.38, fill=False, edgecolor=color, linewidth=1.05))
        ax.add_patch(Circle((0.50, 0.50), 0.21, fill=False, edgecolor=color, linewidth=1.05))
        ax.add_patch(Circle((0.50, 0.50), 0.06, facecolor=color, edgecolor="none"))
    elif kind == "device":
        ax.add_patch(Rectangle((0.28, 0.08), 0.44, 0.82, fill=False, edgecolor=color, linewidth=1.05))
        ax.plot([0.41, 0.59], [0.18, 0.18], **line)
        ax.plot([0.39, 0.48, 0.66], [0.54, 0.43, 0.66], **line)
    elif kind == "semantic":
        ax.plot([0.25, 0.72], [0.50, 0.73], **line)
        ax.plot([0.25, 0.72], [0.50, 0.27], **line)
        for center in [(0.22, 0.50), (0.75, 0.75), (0.75, 0.25)]:
            ax.add_patch(Circle(center, 0.11, facecolor="white", edgecolor=color, linewidth=1.0))
    elif kind == "task":
        ax.add_patch(Rectangle((0.20, 0.15), 0.60, 0.70, fill=False, edgecolor=color, linewidth=1.05))
        ax.plot([0.32, 0.68], [0.62, 0.62], **line)
        ax.plot([0.32, 0.60], [0.45, 0.45], **line)
        ax.plot([0.32, 0.53], [0.28, 0.28], **line)
    elif kind == "recover":
        ax.add_patch(
            FancyArrowPatch(
                (0.25, 0.34),
                (0.76, 0.40),
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=1.05,
                color=color,
                connectionstyle="arc3,rad=-0.75",
            )
        )
        ax.plot([0.25, 0.25, 0.45], [0.34, 0.56, 0.56], **line)


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    icon: str,
) -> tuple[object, tuple[plt.Text, plt.Text]]:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
    )
    ax.add_patch(patch)
    draw_icon(ax, (x + width * 0.055, y + height * 0.28, width * 0.18, height * 0.45), icon, edgecolor)
    text_x = x + width * 0.62
    title_y = y + height * (0.50 if not subtitle else 0.63)
    title_artist = ax.text(
        text_x,
        title_y,
        title,
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
        linespacing=0.95,
    )
    subtitle_artist = ax.text(
        text_x,
        y + height * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
        linespacing=0.95,
    )
    return patch, (title_artist, subtitle_artist)


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    connectionstyle: str = "arc3",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6.5,
            linewidth=0.9,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def validate_layout(
    fig: plt.Figure,
    checks: list[tuple[str, object, tuple[plt.Text, plt.Text]]],
) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_width, canvas_height = fig.canvas.get_width_height()
    violations: list[str] = []
    for name, patch, artists in checks:
        patch_box = patch.get_window_extent(renderer)
        if patch_box.x0 < 4 or patch_box.y0 < 4 or patch_box.x1 > canvas_width - 4 or patch_box.y1 > canvas_height - 4:
            violations.append(f"{name}: container touches canvas edge")
        for artist in artists:
            text_box = artist.get_window_extent(renderer)
            if (
                text_box.x0 < patch_box.x0 + 2
                or text_box.x1 > patch_box.x1 - 2
                or text_box.y0 < patch_box.y0 + 2
                or text_box.y1 > patch_box.y1 - 2
            ):
                violations.append(f"{name}: {artist.get_text()!r} exceeds its box")
    if violations:
        raise ValueError("Collection-problem layout validation failed: " + "; ".join(violations))


def plot_collection_problem(output_dir: Path) -> None:
    fig = plt.figure(figsize=(3.40, 2.42), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.50,
        0.955,
        "Mobile Trajectory Collection Problem",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.50,
        0.905,
        "Existing routes satisfy only part of the training-data requirements",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    checks: list[tuple[str, object, tuple[plt.Text, plt.Text]]] = []
    source_y = 0.655
    source_w = 0.285
    source_h = 0.175
    source_specs = [
        (0.030, "Human demos", "Coherent\nbut costly", "human"),
        (0.358, "Task scripts", "Reliable\nbut narrow", "script"),
        (0.685, "GUI testing", "Broad coverage\nweak semantics", "testing"),
    ]
    for x, title, subtitle, icon in source_specs:
        checks.append(
            (
                title,
                *add_box(
                    ax,
                    x,
                    source_y,
                    source_w,
                    source_h,
                    title,
                    subtitle,
                    COLORS["neutral_fill"],
                    COLORS["neutral"],
                    icon,
                ),
            )
        )

    target_x, target_y, target_w, target_h = 0.245, 0.385, 0.510, 0.165
    checks.append(
        (
            "AutoSearch target",
            *add_box(
                ax,
                target_x,
                target_y,
                target_w,
                target_h,
                "AutoSearch target",
                "Scalable · on-device · useful",
                COLORS["blue_fill"],
                COLORS["blue"],
                "target",
            ),
        )
    )

    add_arrow(ax, (0.172, source_y), (0.405, target_y + target_h), COLORS["neutral"], "arc3,rad=-0.10")
    add_arrow(ax, (0.500, source_y), (0.500, target_y + target_h), COLORS["neutral"])
    add_arrow(ax, (0.828, source_y), (0.595, target_y + target_h), COLORS["neutral"], "arc3,rad=0.10")

    outcome_y = 0.075
    outcome_w = 0.215
    outcome_h = 0.180
    outcome_specs = [
        (0.020, "On-device", "device"),
        (0.268, "Coherent", "semantic"),
        (0.516, "Describable", "task"),
        (0.764, "Recoverable", "recover"),
    ]
    for x, title, icon in outcome_specs:
        checks.append(
            (
                title.replace("\n", " "),
                *add_box(
                    ax,
                    x,
                    outcome_y,
                    outcome_w,
                    outcome_h,
                    title,
                    "",
                    COLORS["teal_fill"],
                    COLORS["teal"],
                    icon,
                ),
            )
        )

    target_bottom = target_y
    for end_x in (0.128, 0.376, 0.624, 0.872):
        add_arrow(ax, (0.500, target_bottom), (end_x, outcome_y + outcome_h), COLORS["teal"], "arc3,rad=0.08")

    validate_layout(fig, checks)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / "fig00_collection_problem"
    fig.savefig(base.with_suffix(".svg"), facecolor="white", bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".pdf"), facecolor="white", bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=400, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    configure_matplotlib(repo_root)
    plot_collection_problem(repo_root / "auto_explore" / "figures" / "paper")
    print("Wrote fig00_collection_problem in SVG, PDF, and PNG formats")


if __name__ == "__main__":
    main()
