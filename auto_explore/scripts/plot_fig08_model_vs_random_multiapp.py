from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


METHODS = ["autosearch", "random_sequence", "random_dfs"]
NAMES = {
    "autosearch": "AutoSearch",
    "random_sequence": "Random sequence",
    "random_dfs": "Random DFS",
}
COLORS = {
    "autosearch": "#2F67D8",
    "random_sequence": "#D98B5F",
    "random_dfs": "#7D8796",
    "ink": "#243043",
    "muted": "#667085",
    "grid": "#E5E9F0",
}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def configure(repo: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_data(repo: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    netease = {r["method_id"]: r for r in rows(repo / "auto_explore" / "figures" / "baseline" / "baseline_netease_data.csv")}
    xiaohongshu = {
        r["method_id"]: r
        for r in rows(repo / "auto_explore" / "figures" / "baseline" / "baseline_xiaohongshu_data.csv")
    }
    taobao = {
        r["method"]: r
        for r in rows(
            repo
            / "auto_explore"
            / "results"
            / "model_vs_random"
            / "taobao_0726"
            / "model_vs_random_table.csv"
        )
    }
    datasets = [
        ("NetEase", netease, "sample_count", "error_count"),
        ("Taobao", taobao, "eval_sample_count", "eval_error_count"),
        ("Xiaohongshu", xiaohongshu, "sample_count", "error_count"),
    ]
    scores = np.array([[float(data[m]["correctness_score"]) for m in METHODS] for _, data, _, _ in datasets])
    samples = np.array(
        [[float(data[m].get(sample_key) or "nan") for m in METHODS] for _, data, sample_key, _ in datasets]
    )
    errors = np.array(
        [[float(data[m].get(error_key) or "nan") for m in METHODS] for _, data, _, error_key in datasets]
    )
    return [name for name, *_ in datasets], scores, samples, errors


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    configure(repo)
    apps, scores, samples, errors = load_data(repo)

    out_dir = repo / "auto_explore" / "figures" / "paper"
    out_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(apps))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.2, 2.6), facecolor="white")
    for idx, method in enumerate(METHODS):
        bars = ax.bar(
            x + (idx - 1) * width,
            scores[:, idx],
            width,
            label=NAMES[method],
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.8,
        )
        for app_idx, bar in enumerate(bars):
            value = scores[app_idx, idx]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.14,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color=COLORS["ink"],
            )

    ax.set_ylabel("Mean trajectory correctness (0-10)")
    ax.set_xticks(x, apps)
    ax.set_ylim(0, 10.5)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.20, top=0.82)

    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(out_dir / f"fig08_netease_baseline{suffix}", dpi=600 if suffix == ".png" else None, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
