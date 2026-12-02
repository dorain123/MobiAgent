# Paper Comparison Figures

This folder contains paper-focused plotting code for Auto Explore comparison
results. It reads:

- `comparison_table.csv`
- `comparison_summary.json`

and writes four SVG files:

- `fig_quality_delta.svg`: correctness gains from selected stability/semantic modules.
- `fig_async_overhead.svg`: async artifact I/O using normalized per-step timing.
- `fig_backtrack_success.svg`: direct and final backtracking success rates.
- `fig_ablation_three_panel.svg`: a compact three-panel paper figure.

Example:

```powershell
python auto_explore/comparison/draw/plot_paper_comparison.py `
  --input-root "auto_explore/results/comparison/20260607_191925_小红书"
```

Default output:

```text
auto_explore/results/comparison/<run>/paper_figures/
```

Note: use normalized timing for async artifact I/O. Total wall time is affected
by exploration depth, recovered branches, and model call counts, so it is not a
clean async-only efficiency metric.
