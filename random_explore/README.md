# Random Explore

`random_explore` collects non-semantic mobile trajectories. It does not call
Explorer, Decider, Grounder, OCR, VLM, or UI semantic boxing. Each step extracts
candidate UI boxes from the hierarchy, randomly chooses a box/action, executes
it, and writes trace artifacts.

This is not semantic exploration: the collector uses `bounds`, `clickable`, and
`scrollable` metadata only. It does not infer what a button means.

## Run

```powershell
cd D:\cdl\MobiAgent
conda activate collect

python -m random_explore.collector `
  --app_name com.taobao.taobao `
  --device Android `
  --steps 50 `
  --output_dir random_explore/data/taobao/random_001
```

Use `--experiment_tag` and `--metrics_output_path` when running ablations that
expect the same metrics file contract as AutoSearch.

To collect from the current foreground screen:

```powershell
python -m random_explore.collector --skip_start_app --steps 30
```

## Outputs

- `1.jpg`, `2.jpg`, ...: pre-action screenshots
- `1.xml` / `1.json`, ...: pre-action hierarchy snapshots
- `*_random_action.jpg`: visualization of the sampled UI box, point, or swipe
- `actions.json`: action trajectory
- `react.json`: record with explicit random non-semantic reasoning
- `trace_meta.json`: collector parameters and run start/end timestamps
- `metrics.json`: AutoSearch-compatible timing summary, including
  `run_started_at`, `run_finished_at`, `run_wall_time_sec`, step counts, and
  per-step timing traces

## Box Sampling

By default, clicks are sampled from clickable/scrollable hierarchy boxes:

```powershell
python -m random_explore.collector --skip_start_app --steps 30 --box_source clickable
```

Use all hierarchy boxes when the device hierarchy lacks reliable clickable
flags:

```powershell
python -m random_explore.collector --skip_start_app --steps 30 --box_source all
```

If no candidate boxes exist, the collector records `wait` instead of falling
back to pure screen-random points. Add `--fallback_to_screen_point` only when
you explicitly want that fallback.

Random box actions may still tap real UI controls. Use a test account/device or
`--dry_run` when you only want to verify sampling and artifact writing.
