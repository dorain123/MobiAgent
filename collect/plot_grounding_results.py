"""Render verified replication results and an automatically populated paper table."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json


def percent(value):
    return str(Decimal(str(value * 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = Path(args.summary)
    report = json.loads(source.read_text(encoding="utf-8"))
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
