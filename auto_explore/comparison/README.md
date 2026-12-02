# Auto Explore Comparison

This folder contains the comparison-only code for semantic and backtracking feature experiments. It does not change DFS, Explorer, Decider, or judge behavior.

## Run Collection + Evaluation + Summary

```powershell
$env:PYTHONPATH = "$PWD\auto_explore\src;$env:PYTHONPATH"
$env:OPENROUTER_API_KEY = "your-explorer-key"
$env:AUTO_EXPLORE_EVAL_API_KEY = "your-judge-key"
$env:AUTO_EXPLORE_EVAL_MODEL = "Qwen3.5-35B-A3B"

python auto_explore/comparison/run_comparison.py `
  --repeats 1 `
  -- `
  --app_name DemoApp `
  --depth 2 `
  --breadth 2 `
  --openrouter_api_key "$env:OPENROUTER_API_KEY"
```

Default output:

```text
auto_explore/results/comparison/<timestamp>_<app_name>/
```

Each run keeps its own `metrics.json`, `runner.log`, and `eval_summary.json`.

## Summarize Existing Results

```powershell
python auto_explore/comparison/summarize_comparison.py `
  --input-root auto_explore/results/comparison/<timestamp>_<app_name>
```

Outputs:

- `comparison_summary.json`
- `comparison_table.csv`
- `comparison_table.md`

## Compared Features

For core semantic/backtracking ablations, the enabled feature is `E0_full` and the disabled feature is the matching `E*_no_*` experiment:

- `triple_verify`
- `replay_recovery`
- `candidate_dedup`
- `already_explored_filter`
- `popup_auto_dismiss`
- `async_artifact_io`
- `hierarchy_text_decider`

For UI semantic collection:

- off: `U0_ui_collect_off`
- on: `U1_ui_collect_on`

## Metrics

Cost is reported with both runtime and model-call proxies:

- `run_wall_time_sec`
- `explorer_call_count`
- `decider_call_count`

Quality uses the existing `path_multimodal` judge scores:

```text
correctness_score =
  mean(trajectory_completeness_score,
       image_coherence_score,
       task_operation_match_score)
```

Each delta uses:

```text
delta = on - off
delta_pct = delta / off
```

When the off value is zero, `delta_pct` is written as `null` in JSON and blank in CSV/Markdown.

`eval_sample_count` and `eval_error_count` are the total judged sample/error counts across both the on and off sides of that comparison row.
