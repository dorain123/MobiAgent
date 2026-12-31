# GUI supervision study: working code snapshot

This branch is a code-only research checkpoint, not a submission-ready paper or final experiment release. It contains allowlisted AutoSearch collector code, local grounding training/scoring tools, tests, fixed study protocols, safe aggregate evidence and manuscript source. It has separate Git history from the private research checkout. Original source headers and the Apache-2.0 license are retained.

The four-condition matrix, fixed label-permutation diagnostic and official human-demonstration reference are complete, with three seeds per condition and18 formal models. Target training yields mobile correct counts425/424/414 out of501 (base425), internal54/51/51 out of64 (base42), desktop214/215/216 out of334 (base205) and web269/267/266 out of437 (base264). Fixed desktop/web scores increase, but every public condition-versus-base conditional interval includes zero. The registered recovered-step versus target comparison does not establish a transfer advantage. Human-reference mobile counts414/416/415 give82.83%, versus base84.83%, with change-2.00pp and conditional interval[-4.21,0.13]pp. Internal data cover only three sessions. One fixed label permutation harms grounding; it does not authenticate intent semantics or identify correct-language benefit. Actual new language-fidelity human ratings remain zero.

## Run the code

The AndroidWorld local pilot is complete: 20 baseline attempts and three six-instance diagnostics. It uses the original Qwen2.5-VL-3B-Instruct model for exploration, decisions and grounding, with no new training. See the [pilot results and limitations](research/acl/ANDROIDWORLD_PILOT_RESULTS_v1.md) and [Windows runbook](research/acl/ANDROIDWORLD_PILOT_RUNBOOK.md). Free exploration produced limited candidates and no final task-oracle successes; these are not task-conditioned benchmark scores or evidence of transfer gains. Raw pilot data and local environment files are excluded.

Use Python3.10+ and a separate environment for the pinned GPU experiment stack. The observed training versions are in `research/acl/requirements-experiments.txt` and `research/acl/evidence/runtime_versions.json`. CPU development dependencies are recorded separately in `research/acl/requirements-development-observed.txt`; that inventory describes an existing environment, not a freshly rebuilt lockfile. Do not mix its Pillow/NumPy versions into the training environment. Real device collection additionally needs the relevant Android/Harmony driver and configured ADB connection.

From this branch's root in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\auto_explore\src;$PWD"
python -m collect.grounding_experiment --help
python -m unittest discover -s collect/tests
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
- `paper/acl/`: anonymous working manuscript sources and bibliography. Official ACL style files, generated figures and compiled PDFs are omitted here. Obtain the two style files from the exact official revision/hashes in `template_provenance.json`, generate the required figure as below, then run `latexmk -pdf main.tex` in `paper/acl/`.

The independently audited complete matrix aggregate is included as `research/acl/evidence/matrix_v2_completed_v1.json`. It contains counts, statistics and source hashes, not private examples. Before compiling the paper in a fresh checkout, generate its vector figure with Matplotlib:

```powershell
python -m collect.plot_grounding_results --summary research/acl/evidence/matrix_v2_completed_v1.json --output paper/acl/generated/matrix_v2b
```

The output directory must be fresh. Public-only matrix recomputation and separate software/data ZIP tools are included, but they require the separately supplied prediction export or full combined artifact respectively. This code-only branch does not contain those data; matching working-release assets provide the distributed source/data scope when published. All original raw-response withholding and fixed-model interval limitations still apply. The full software package omits `acl.sty` and supplies pinned official dependency instructions; see the third-party notice before compiling.

Raw screenshots, state-probe observation images, private reviews, annotation packets/keys/ratings, public per-example benchmark exports, logs, model weights, credentials and the original Git history are excluded. Aggregate reports do not replace the separate complete source/result archive or its independent reproduction checks. The archive packaging and retained-observation replay tools require their documented source assets; this code-only branch does not include those assets.

`publication_manifest.json` lists every released file's SHA256 and records the limited transformation of mocked test IP addresses to RFC5737 addresses. Production source is otherwise copied byte-for-byte. The working manuscript and model-assisted code/audits require author verification; this checkpoint does not certify scientific novelty, independent human evaluation, complete reviewer resolution or ACL acceptance.
