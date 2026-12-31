"""Recompute the complete public matrix and registered contrasts from released points."""

import argparse
import json
from pathlib import Path
import statistics

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json
from collect.score_released_points import score_cell
from collect.summarize_grounding_study import mean_seed_cluster_interval
from research.acl.scripts.summarize_registered_contrasts import CONTRASTS, SEEDS, compare_models

CONDITIONS = ("target", "intent", "template", "osgenesis")
SPLITS = ("mobile", "desktop", "web")
EXPECTED = {f"base_{split}" for split in SPLITS} | {
    f"{condition}_seed_{seed}_{split}" for condition in CONDITIONS for seed in SEEDS for split in SPLITS}


def evidence_signature(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Complete unique-ID evaluation evidence is required")
    return sorted((row["id"], row["image_sha256"], row["instruction_sha256"], tuple(row["bbox"]),
                   row["coordinate_space"], tuple(row["input_size"])) for row in rows)


def recompute_matrix(cells):
    if set(cells) != EXPECTED:
        raise ValueError("The public matrix requires base and all four conditions/three seeds on all three splits")
    report = {"conditions": {}, "contrasts": {}}
    for split in SPLITS:
        base = cells[f"base_{split}"]
        reference = evidence_signature(base)
        n = len(base)
        conditions = {}
        for condition in CONDITIONS:
            by_seed = {seed: cells[f"{condition}_seed_{seed}_{split}"] for seed in sorted(SEEDS)}
            if any(evidence_signature(rows) != reference for rows in by_seed.values()):
                raise ValueError("Public cells differ in annotations or preprocessing evidence")
            accuracies = [sum(row["correct"] for row in rows) / n for rows in by_seed.values()]
            conditions[condition] = by_seed
            report["conditions"].setdefault(condition, {})[split] = {
                "n": n, "base_correct": sum(row["correct"] for row in base),
                "base_accuracy": sum(row["correct"] for row in base) / n,
                "seed_correct": {str(seed): sum(row["correct"] for row in rows) for seed, rows in by_seed.items()},
                "seed_invalid": {str(seed): sum(row["point"] is None for row in rows) for seed, rows in by_seed.items()},
                "mean_accuracy": statistics.mean(accuracies), "sample_standard_deviation": statistics.stdev(accuracies),
                "mean_seed_vs_base": mean_seed_cluster_interval(base, list(by_seed.values()))}
        for before, after in CONTRASTS:
            value = compare_models(conditions[before], conditions[after])
            value["registered_role"] = "primary_contrast_endpoint" if (before, after) == ("target", "intent") and split in {"desktop", "web"} else "secondary_or_exploratory_endpoint"
            report["contrasts"].setdefault(f"{after}_minus_{before}", {})[split] = value
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Complete matrix public-point export, not a private study directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Preserve public-matrix recomputations")
    root = Path(args.release)
    manifest = read_json(root / "release_manifest.json")
    names = {name: name.replace("/", "_") for name in manifest["cells"]}
    if len(set(names.values())) != len(names) or set(names.values()) != EXPECTED:
        raise ValueError("Release does not contain exactly the complete public matrix")
    if {name + ".jsonl" for name in names.values()} != {path.name for path in root.glob("*.jsonl")}:
        raise ValueError("Public files differ from the manifest's complete cell set")
    cells, scores = {}, {}
    for name, normalized in names.items():
        path = root / (normalized + ".jsonl")
        scores[name] = score_cell(path, manifest["cells"][name])
        cells[normalized] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    report = recompute_matrix(cells)
    report.update({"study": "public_matrix_recomputation_v1", "release_manifest_sha256": file_hash(root / "release_manifest.json"),
                   "public_cells_checked": len(scores), "public_rows_checked": sum(value["n"] for value in scores.values()),
                   "point_scores": scores, "code_sha256": {name: file_hash(path) for name, path in {
                       "public_matrix": __file__, "point_scorer": "collect/score_released_points.py",
                       "mean_vs_base": "collect/summarize_grounding_study.py",
                       "registered_contrasts": "research/acl/scripts/summarize_registered_contrasts.py",
                       "paired_bootstrap": "collect/compare_instruction_contrasts.py"}.items()},
                   "limitations": [
                       "Only released public matrix points and their annotations are used; no private training/internal data, screenshots, adapters or GPU inference.",
                       "Point scores are checked for all rows; raw parser replay is limited to available coordinate-only responses. Withheld text is not reconstructed.",
                       "All four conditions/three seeds/three public splits and all registered trained-condition contrasts are required; test denominators are not multiplied by model count.",
                       "Intervals are conditional on fixed models, unadjusted for multiple comparisons. Pooled trained-condition intervals remain a post-outcome analysis extension.",
                       "Recomputation does not regenerate model predictions, authenticate instruction semantics or exclude pretraining contamination."
                   ]})
    write_json(output, report)
    print(f"Recomputed {len(scores)} public matrix cells and all registered public contrasts without private data")


if __name__ == "__main__":
    main()
