from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


COLORS = {
    "ink": "#243043",
    "muted": "#667085",
    "line": "#B8C2D1",
    "panel": "#F6F8FB",
    "blue": "#2F67D8",
    "blue_fill": "#E5EEFF",
    "teal": "#238B7A",
    "teal_fill": "#E2F4F0",
    "white": "#FFFFFF",
}

FONT_LARGE = 6.6
FONT_SMALL = 5.1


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
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
    )
    ax.add_patch(patch)
    return patch


def add_number_badge(ax: plt.Axes, x: float, y: float, number: int, color: str) -> None:
    ax.add_patch(Circle((x, y), 0.013, facecolor=color, edgecolor="white", linewidth=0.6, zorder=7))
    ax.text(
        x,
        y,
        str(number),
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        fontweight="bold",
        color="white",
        zorder=8,
    )


def plot_real_page(
    parent: plt.Axes,
    screenshot_path: Path,
    item_map: dict[int, dict[str, object]],
    selected: list[dict[str, object]],
) -> None:
    frame = FancyBboxPatch(
        (0.018, 0.160),
        0.365,
        0.705,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor="#111827",
        edgecolor="#111827",
        linewidth=0.8,
    )
    parent.add_patch(frame)
    image_ax = parent.inset_axes((0.031, 0.180, 0.339, 0.665), transform=parent.transData)
    screenshot = Image.open(screenshot_path).convert("RGB")
    crop_box = (0, 0, screenshot.width, 1000)
    crop = screenshot.crop(crop_box)
    image_ax.imshow(crop)
    image_ax.set_xlim(0, crop.width)
    image_ax.set_ylim(crop.height, 0)
    image_ax.set_xticks([])
    image_ax.set_yticks([])
    for spine in image_ax.spines.values():
        spine.set_visible(False)

    for record in selected:
        item_id = int(record["id"])
        bbox = item_map[item_id]["bbox"]
        x0, y0, x1, y1 = [int(value) for value in bbox]
        color = str(record["color"])
        image_ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="none",
                edgecolor=color,
                linewidth=1.25,
                zorder=5,
            )
        )
        image_ax.add_patch(
            Circle(
                (x0 + 14, y0 + 14),
                13,
                facecolor=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=6,
            )
        )
        image_ax.text(
            x0 + 14,
            y0 + 14,
            str(record["number"]),
            ha="center",
            va="center",
            fontsize=4.8,
            fontweight="bold",
            color="white",
            zorder=7,
        )

    parent.text(
        0.200,
        0.875,
        "Real collected screenshot",
        ha="center",
        va="bottom",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )


def validate_text_inside(
    fig: plt.Figure,
    checks: list[tuple[str, object, list[plt.Text]]],
) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    violations: list[str] = []
    for name, patch, artists in checks:
        box = patch.get_window_extent(renderer)
        for artist in artists:
            text_box = artist.get_window_extent(renderer)
            if (
                text_box.x0 < box.x0 + 2
                or text_box.x1 > box.x1 - 2
                or text_box.y0 < box.y0 + 2
                or text_box.y1 > box.y1 - 2
            ):
                violations.append(f"{name}: {artist.get_text()!r}")
    if violations:
        raise ValueError("UI-semantics text exceeds its card: " + "; ".join(violations))


def plot_ui_semantics(repo_root: Path, output_dir: Path) -> None:
    page_dir = (
        repo_root
        / "auto_explore"
        / "results"
        / "comparison"
        / "20260607_191925_小红书"
        / "U1_ui_collect_on"
        / "run_001"
        / "data"
        / "ui-pages"
        / "page_0096"
    )
    screenshot_path = page_dir / "screenshot.jpg"
    semantics_path = page_dir / "ui_semantics.json"
    if not screenshot_path.exists() or not semantics_path.exists():
        raise FileNotFoundError(f"Missing real UI-page artifact under {page_dir}")

    semantics = json.loads(semantics_path.read_text(encoding="utf-8"))
    items = semantics.get("items", [])
    item_map = {int(item["id"]): item for item in items}
    selected = [
        {"number": 1, "id": 16, "label": "Search field", "detail": "input · high", "color": COLORS["blue"]},
        {"number": 2, "id": 7, "label": "History query", "detail": "text · medium", "color": COLORS["teal"]},
        {"number": 3, "id": 4, "label": "More control", "detail": "control · medium", "color": COLORS["blue"]},
        {"number": 4, "id": 9, "label": "Suggested query", "detail": "text · medium", "color": COLORS["teal"]},
        {"number": 5, "id": 18, "label": "Ranked result", "detail": "content · medium", "color": COLORS["teal"]},
    ]
    missing_ids = [record["id"] for record in selected if record["id"] not in item_map]
    if missing_ids:
        raise ValueError(f"Selected semantic element IDs are missing: {missing_ids}")

    fig = plt.figure(figsize=(3.40, 2.55), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.50,
        0.962,
        "UI Semantic Collection Artifact",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.50,
        0.918,
        "A real page becomes reusable page-level supervision",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )

    plot_real_page(ax, screenshot_path, item_map, selected)
    ax.add_patch(
        FancyArrowPatch(
            (0.390, 0.505),
            (0.440, 0.505),
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.9,
            color=COLORS["blue"],
        )
    )

    checks: list[tuple[str, object, list[plt.Text]]] = []
    meta_card = add_card(ax, 0.445, 0.710, 0.535, 0.145, COLORS["blue_fill"], COLORS["blue"])
    meta_title = ax.text(
        0.712,
        0.805,
        "Xiaohongshu search page",
        ha="center",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    meta_subtitle = ax.text(
        0.712,
        0.750,
        f"{len(items)} elements · screenshot + hierarchy",
        ha="center",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    checks.append(("page metadata", meta_card, [meta_title, meta_subtitle]))

    list_card = add_card(ax, 0.445, 0.315, 0.535, 0.355, COLORS["panel"], COLORS["line"])
    list_title = ax.text(
        0.475,
        0.635,
        "Selected semantic records",
        ha="left",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    row_texts = [list_title]
    row_y = [0.572, 0.520, 0.468, 0.416, 0.364]
    for record, y in zip(selected, row_y):
        color = str(record["color"])
        add_number_badge(ax, 0.480, y, int(record["number"]), color)
        label = ax.text(
            0.505,
            y,
            str(record["label"]),
            ha="left",
            va="center",
            fontsize=FONT_LARGE,
            fontweight="bold",
            color=COLORS["ink"],
        )
        detail = ax.text(
            0.950,
            y,
            str(record["detail"]),
            ha="right",
            va="center",
            fontsize=FONT_SMALL,
            color=COLORS["muted"],
        )
        row_texts.extend([label, detail])
    checks.append(("semantic records", list_card, row_texts))

    bundle_card = add_card(ax, 0.445, 0.155, 0.535, 0.115, COLORS["teal_fill"], COLORS["teal"])
    bundle_title = ax.text(
        0.468,
        0.235,
        "Saved page bundle",
        ha="left",
        va="center",
        fontsize=FONT_LARGE,
        fontweight="bold",
        color=COLORS["ink"],
    )
    bundle_line_1 = ax.text(
        0.468,
        0.198,
        "screenshot.jpg · hierarchy.xml · ui_semantics.json",
        ha="left",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    bundle_line_2 = ax.text(
        0.468,
        0.170,
        "annotated.jpg · pages_index.json",
        ha="left",
        va="center",
        fontsize=FONT_SMALL,
        color=COLORS["muted"],
    )
    checks.append(("saved page bundle", bundle_card, [bundle_title, bundle_line_1, bundle_line_2]))

    validate_text_inside(fig, checks)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / "fig04_ui_semantics_example"
    fig.savefig(base.with_suffix(".svg"), facecolor="white", bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".pdf"), facecolor="white", bbox_inches=None, pad_inches=0)
    fig.savefig(base.with_suffix(".png"), dpi=400, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    configure_matplotlib(repo_root)
    plot_ui_semantics(repo_root, repo_root / "auto_explore" / "figures" / "paper")
    print("Wrote fig04_ui_semantics_example from a real collected UI page")


if __name__ == "__main__":
    main()
