# AutoSearch mobile GUI supervision study

Start with the [framework paper](paper/acl/autosearch.tex), its [build instructions](paper/acl/AUTOSEARCH.md) and the [experiment ledger](research/acl/ANDROIDWORLD_METHOD_RESULTS_v1.md). This research checkpoint includes the collector, local grounding experiments, tests, protocols, aggregate evidence and manuscript sources. It has a separate history from the private research checkout. Original source headers and the Apache-2.0 license are retained.

## What the experiments show

* [Historical audit](research/acl/LEGACY_UI_FILTER_RESULTS_v1.md). Of 17,588 distinct click candidates, 5,592 inputs met a strict UI-tree check. The check measures local agreement between a description, a point and a control. It cannot certify full tasks.
* [Source-matched training](research/acl/LEGACY_UI_FILTER_RESULTS_v1.md). With 512 examples per arm and three training seeds, UI filtering raised mean ScreenSpot-v2 mobile accuracy from 83.97% to 85.96%. The unrounded difference was +2.00 percentage points, with a conditional paired screenshot interval of [+0.21, +3.86]. The interval against the unadapted base included zero. The gains were concentrated on text targets.
* [Paired exploration](research/acl/ANDROIDWORLD_PAIRED_RESULTS_v1.md). Across 40 episodes per condition, the default prompt yielded 31 distinct candidates and the guided combination yielded four. The full benchmark goal remained hidden.
* [Task-conditioned collection](research/acl/ANDROIDWORLD_SMALL_TRANSFER_RESULTS_v1.md). A local planner and a fixed parser each met the timer checker on 20 fresh durations. Grounding adapters trained on 64 examples per arm averaged 85.76% and 85.10% on a previously inspected mobile set. The base achieved 84.83%. This small study does not establish a reliable improvement over the base.
* [Earlier language study](paper/acl/main.tex). A separate 18-adapter matrix compares labels, templates, recovered steps, external sources and a fixed label permutation. Short targets improved the internal result, while the public mobile mean fell from 84.83% to 84.03%.

Independent human acceptance of the new examples, permissions and author disclosures remain open. The manuscripts are working drafts.

## Run the code

For the dedicated emulator, use the [Windows runbook](research/acl/ANDROIDWORLD_PILOT_RUNBOOK.md). The [initial pilot](research/acl/ANDROIDWORLD_PILOT_RESULTS_v1.md) used the original Qwen2.5-VL-3B-Instruct model. Subsequent studies include [model size](research/acl/ANDROIDWORLD_MODEL_SCALE_PROTOCOL_v1.md), [examples and UI rules](research/acl/ANDROIDWORLD_GUIDANCE_RESULTS_v1.md), [read-only Settings navigation](research/acl/ANDROIDWORLD_SETTINGS_RESULTS_v1.md) and new training runs. Keep device traces and weights local.

Use Python3.10+ and a separate environment for the pinned GPU experiment stack. The observed training versions are in `research/acl/requirements-experiments.txt` and `research/acl/evidence/runtime_versions.json`. CPU development dependencies are recorded separately in `research/acl/requirements-development-observed.txt`; that inventory describes an existing environment, not a freshly rebuilt lockfile. Do not mix its Pillow/NumPy versions into the training environment. Real device collection additionally needs the relevant Android/Harmony driver and configured ADB connection.

From this branch's root in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\auto_explore\src;$PWD"
python -m collect.grounding_experiment --help
python -m unittest discover -s collect/tests
python -m unittest discover -s research/acl/tests
python -m unittest discover -s auto_explore/tests
python -m unittest discover -s auto_explore/comparison -p test_comparison.py
```

The tests use fixtures and mocks; passing them does not establish real-phone task success. The observed development environment includes OpenCV. Dataset preparation, training and evaluation commands expose `--help`; supply authorized model/data paths and fresh output directories. Obtain model weights and public datasets from the providers at the pinned versions in the protocols. The Qwen model has its own research license; repository code licensing does not replace provider terms.

The legacy `path_multimodal` evaluator saves `trajectory_completeness_score`, `reasoning_quality_score` and `image_coherence_score` as model judgments of retained traces. These are descriptive judge outputs, not independently verified task-success labels. Likewise, collector restoration metrics describe local observable acceptance rather than an independent task-state oracle.

Private AutoSearch training/internal screenshots are absent. This branch alone cannot reconstruct that private cohort or independently repeat its training. Portable cohort hashes bind the recorded supervised examples, while public per-example benchmark data must be obtained separately. Do not infer semantic task success from spatial click labels or local restoration acceptance.

## Contents and limits

- `auto_explore/src/`: collector invariants, intent provenance, bounded restoration and artifact publication.
- `collect/`: dataset conversion, matched studies, training, scoring and exploratory diagnostics.
- `research/acl/`: fixed protocols, source/model pins, dependency inventories and aggregate evidence.
- `paper/acl/` includes the current framework paper, the companion study and the earlier language paper. The [framework build](paper/acl/AUTOSEARCH.md) uses a native TeX plot. Only the earlier language paper requires the matrix plot below.

The complete matrix aggregate is included as `research/acl/evidence/matrix_v2_completed_v1.json`. To reproduce the earlier language paper (`main.tex`), generate its vector figure with Matplotlib.

```powershell
python -m collect.plot_grounding_results --summary research/acl/evidence/matrix_v2_completed_v1.json --output paper/acl/generated/matrix_v2b
```

The output directory must be fresh. Public-only matrix recomputation and separate software/data ZIP tools are included, but they require the separately supplied prediction export or full combined artifact respectively. This code-only branch does not contain those data; matching working-release assets provide the distributed source/data scope when published. All original raw-response withholding and fixed-model interval limitations still apply. The full software package omits `acl.sty` and supplies pinned official dependency instructions; see the third-party notice before compiling.

Raw screenshots, state-probe observation images, private reviews, annotation packets/keys/ratings, public per-example benchmark exports, logs, model weights, credentials and the original Git history are excluded. Aggregate reports do not replace the separate complete source/result archive or its independent reproduction checks. The archive packaging and retained-observation replay tools require their documented source assets; this code-only branch does not include those assets.

`publication_manifest.json` documents the earlier snapshot at `bb31043`. For subsequent changes use the Git tree of the specific revision, including its updated code, tests and research notes. Read the [paper build notes](paper/acl/AUTOSEARCH.md) before packaging any manuscript.
