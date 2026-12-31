"""Render verified replication results and an automatically populated paper table."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json


def percent(value):
    return str(Decimal(str(value * 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


MATRIX_CONDITIONS = {"target": "Short target", "intent": "Recovered step", "template": "Template", "osgenesis": "OS-Genesis"}
MATRIX_SPLITS = {"mobile": "Mobile", "internal": "Internal", "desktop": "Desktop", "web": "Web"}


def check_matrix_coverage(report):
    if report.get("study") != "matrix_v2" or set(report.get("conditions", {})) != set(MATRIX_CONDITIONS):
        raise ValueError("Render every registered matrix condition")
    for condition, endpoints in report["conditions"].items():
        if set(endpoints) != set(MATRIX_SPLITS):
            raise ValueError("Render every registered matrix endpoint")
        for split, item in endpoints.items():
            if set(item["seeds"]) != {"42", "43", "44"}:
                raise ValueError("A matrix figure must include all three training seeds")
            reference = report["conditions"]["target"][split]
            if any(item[field] != reference[field] for field in ["n", "base_correct", "base_accuracy"]):
                raise ValueError("Matrix conditions do not share a baseline/cohort")


def render_matrix(args, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    check_matrix_coverage(report)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Keep complete-matrix figures versioned")
    output.mkdir(parents=True)
    conditions = report["conditions"]
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.5), sharex=True, sharey=True)
    extents = [0]
    for axis, (split, label) in zip(axes.flat, MATRIX_SPLITS.items()):
        reference = conditions["target"][split]
        images = reference["mean_seed_vs_base"]["screenshots"]
        units = "3 source sessions" if split == "internal" else f"{images} screenshots"
        axis.set_title(f"{label}: {reference['n']} instructions / {units}\nBase {percent(reference['base_accuracy'])}%", fontsize=9)
        axis.axvline(0, color="#666666", linewidth=0.8, linestyle="--")
        for y, condition in enumerate(MATRIX_CONDITIONS):
            item = conditions[condition][split]
            result = item["mean_seed_vs_base"]
            mean = result["delta"] * 100
            lower, upper = [value * 100 for value in result["conditional_screenshot_bootstrap_95_percent_ci"]]
            axis.hlines(y, lower, upper, color="#24618a", linewidth=1.4, zorder=3)
            axis.vlines([lower, upper], y - 0.08, y + 0.08, color="#24618a", linewidth=1.0, zorder=3)
            for offset, seed in zip([-0.15, 0, 0.15], ["42", "43", "44"]):
                point = item["seeds"][seed]["paired_vs_base"]["delta"] * 100
                axis.plot(point, y + offset, "o", markersize=3, color="#999999", zorder=2)
                extents.append(point)
            axis.plot(mean, y, "o", markersize=4, color="#24618a", zorder=4)
            extents.extend([mean, lower, upper])
        axis.set_yticks(range(len(MATRIX_CONDITIONS)), list(MATRIX_CONDITIONS.values()))
        axis.set_ylim(len(MATRIX_CONDITIONS) - 0.5, -0.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.2)
    margin = max(1, (max(extents) - min(extents)) * 0.06)
    axes[0, 0].set_xlim(min(extents) - margin, max(extents) + margin)
    figure.supxlabel("Accuracy change from base (percentage points)", fontsize=9)
    figure.legend(handles=[Line2D([], [], color="#999999", marker="o", linestyle="None", markersize=3, label="Individual training seed"),
                           Line2D([], [], color="#24618a", marker="o", markersize=4, label="Mean and conditional 95% interval")],
                  loc="upper center", ncol=2, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    for suffix in ["pdf", "png"]:
        figure.savefig(output / f"matrix.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(figure)

    header = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Training condition & Mobile & Internal & Desktop & Web \\", r"\midrule"]
    base = "Base & " + " & ".join(percent(conditions["target"][split]["base_accuracy"]) for split in MATRIX_SPLITS) + r" \\"
    mean_rows = [base, r"\midrule"]
    seed_rows = ["Base & " + " & ".join(str(conditions["target"][split]["base_correct"]) for split in MATRIX_SPLITS) + r" \\", r"\midrule"]
    for condition, label in MATRIX_CONDITIONS.items():
        values = [f"{percent(conditions[condition][split]['mean_accuracy'])} $\\pm$ {percent(conditions[condition][split]['sample_standard_deviation'])}"
                  for split in MATRIX_SPLITS]
        mean_rows.append(label + " & " + " & ".join(values) + r" \\")
        for seed in ["42", "43", "44"]:
            seed_rows.append(f"{label} / {seed} & " + " & ".join(str(conditions[condition][split]["seeds"][seed]["correct"])
                                                                            for split in MATRIX_SPLITS) + r" \\")
    for name, rows in [("matrix_table.tex", mean_rows), ("matrix_seeds_table.tex", seed_rows)]:
        selected_header = header if name == "matrix_table.tex" else [r"\begin{tabular}{lrrrr}", r"\toprule",
            r"Model / seed & Mobile (501) & Internal (64) & Desktop (334) & Web (437) \\", r"\midrule"]
        (output / name).write_text("\n".join(selected_header + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    write_json(output / "matrix_plot_provenance.json", {"source_sha256": file_hash(args.summary),
        "script_sha256": file_hash(__file__), "matplotlib": matplotlib.__version__,
        "rounding": "Decimal ROUND_HALF_UP to two decimal percentage points; machine-readable raw values unchanged",
        "coverage": "All four conditions, four endpoints and seeds42/43/44; base is a single fixed model",
        "error_bars": "Paired screenshot bootstrap conditional on the three fixed models; not training-seed population uncertainty",
        "limitations": "Exploratory unadjusted comparisons; internal endpoint has only three source sessions."})


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = Path(args.summary)
    report = json.loads(source.read_text(encoding="utf-8"))
    if report["study"] == "matrix_v2":
        return render_matrix(args, report)
    if report["study"] != "replication_v1":
        raise ValueError("This plot is for the completed registered replication")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "replication_plot_provenance.json").exists():
        raise FileExistsError("Use a new figure version")
    endpoints = report["endpoints"]
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for axis, (name, title) in zip(axes, [("mobile", "ScreenSpot-v2 mobile (501 examples)"),
                                         ("internal", "Internal holdout (64 examples; 3 sessions)")]):
        item = endpoints[name]
        axis.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        for x, seed in enumerate([42, 43, 44]):
            result = item["seeds"][str(seed)]["paired_vs_base"]
            mean = result["delta"] * 100
            lower, upper = [value * 100 for value in result["paired_bootstrap_95_percent_ci"]]
            axis.errorbar(x, mean, yerr=[[mean - lower], [upper - mean]], fmt="o", color="#24618a", capsize=3)
        axis.set_xticks([0, 1, 2], ["42", "43", "44"])
        axis.set_xlabel("Training seed")
        axis.set_title(title, fontsize=9)
        axis.set_xlim(-0.6, 2.6)
        axis.set_ylim(-10, 35)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Accuracy change vs. base (pp)")
    figure.tight_layout()
    for suffix in ["pdf", "png"]:
        figure.savefig(output / f"replication.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(figure)
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Model / seed & Mobile & Internal \\", r"\midrule"]
    lines.append("Base & " + " & ".join(percent(endpoints[name]["base_accuracy"]) for name in ["mobile", "internal"]) + r" \\")
    for seed in [42, 43, 44]:
        lines.append(f"Target / {seed} & " + " & ".join(percent(endpoints[name]["seeds"][str(seed)]["accuracy"])
                                                        for name in ["mobile", "internal"]) + r" \\")
    lines.append(r"\midrule")
    lines.append("Mean $\\pm$ SD & " + " & ".join(
        f"{percent(endpoints[name]['mean_accuracy'])} $\\pm$ {percent(endpoints[name]['sample_standard_deviation'])}"
        for name in ["mobile", "internal"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (output / "replication_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "replication_plot_provenance.json", {"source_sha256": file_hash(source),
        "script_sha256": file_hash(Path(__file__)), "matplotlib": matplotlib.__version__,
        "error_bars": "Paired screenshot-cluster bootstrap intervals, conditional on each trained model",
        "limitations": "Internal intervals do not establish generalization beyond the three source sessions."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
