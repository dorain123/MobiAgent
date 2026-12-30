"""Compute paired, fixed-model-set differences from released grounding points."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import re
import statistics

from collect.audit_public_instruction_contrasts import separated
from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside
from collect.run_grounding_study import read_json
from collect.score_released_points import score_cell


def annotation_signature(rows):
    return sorted((row["id"], row["image_sha256"], row["instruction_sha256"], tuple(row["bbox"])) for row in rows)


def screenshot_counts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_sha256"]].append(row)
    result = {}
    for digest, group in sorted(groups.items()):
        successes, pairs = 0, 0
        for first, second in combinations(sorted(group, key=lambda row: row["id"]), 2):
            if first["instruction_sha256"] == second["instruction_sha256"] or not separated(first["bbox"], second["bbox"]):
                continue
            pairs += 1
            successes += inside(first["point"], first["bbox"]) and inside(second["point"], second["bbox"])
        if pairs:
            result[digest] = (successes, pairs)
    if not result:
        raise ValueError("No eligible instruction pairs")
    return result


def average_models(models):
    reference = {key: count[1] for key, count in models[0].items()}
    if any({key: count[1] for key, count in model.items()} != reference for model in models):
        raise ValueError("Models have different screenshot/pair denominators")
    return {key: (statistics.mean(model[key][0] for model in models), pairs) for key, pairs in reference.items()}


def paired_difference(first, second, draws=10000):
    if {key: value[1] for key, value in first.items()} != {key: value[1] for key, value in second.items()}:
        raise ValueError("Comparisons require identical eligible screenshots and pair counts")
    keys = sorted(first)
    differences = [first[key][0] - second[key][0] for key in keys]
    counts = [first[key][1] for key in keys]
    local = [difference / count for difference, count in zip(differences, counts)]
    rng, macro, micro = random.Random(42), [], []
    for _ in range(draws):
        indices = rng.choices(range(len(keys)), k=len(keys))
        macro.append(sum(local[index] for index in indices) / len(keys))
        micro.append(sum(differences[index] for index in indices) / sum(counts[index] for index in indices))
    lo, hi = int(draws * 0.025), int(draws * 0.975)
    return {
        "macro_screenshot_difference": statistics.mean(local),
        "macro_conditional_paired_bootstrap_95_ci": [sorted(macro)[lo], sorted(macro)[hi]],
        "micro_pair_difference": sum(differences) / sum(counts),
        "micro_conditional_paired_bootstrap_95_ci": [sorted(micro)[lo], sorted(micro)[hi]],
    }


def compare_cells(cells, conditions, seeds):
    expected = {"base"} | {f"{condition}/{seed}" for condition in conditions for seed in seeds}
    if set(cells) != expected:
        raise ValueError("Every requested condition and optimization seed must be present, without extra selected cells")
    signature = annotation_signature(cells["base"])
    if any(annotation_signature(rows) != signature for rows in cells.values()):
        raise ValueError("Prediction cells differ in benchmark annotations or instructions")
    counts = {name: screenshot_counts(rows) for name, rows in cells.items()}
    averaged = {"base": counts["base"], **{
        condition: average_models([counts[f"{condition}/{seed}"] for seed in seeds]) for condition in conditions}}
    comparisons = {}
    for first, second in combinations(["base", *conditions], 2):
        comparisons[f"{second}_minus_{first}"] = paired_difference(averaged[second], averaged[first])
    return {
        "eligible_screenshots": len(counts["base"]),
        "eligible_unordered_pairs": sum(value[1] for value in counts["base"].values()),
        "screenshots_by_eligible_pair_count": dict(sorted(Counter(value[1] for value in counts["base"].values()).items())),
        "conditional_fixed_models_per_condition": {"base": 1, **{condition: len(seeds) for condition in conditions}},
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="append", required=True)
    parser.add_argument("--conditions", nargs="+", required=True,
                        choices=["target", "intent", "template", "osgenesis", "shuffled", "human"])
    parser.add_argument("--split", choices=["mobile", "desktop", "web"], default="mobile")
    parser.add_argument("--protocol", default="research/acl/instruction_contrast_paired_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Keep paired exploratory diagnostics versioned")
    if len(set(args.conditions)) != len(args.conditions):
        raise ValueError("Conditions must be unique")
    protocol, cells, manifests, predictions = read_json(args.protocol), {}, [], {}
    for release in args.release:
        root = Path(release)
        manifest = read_json(root / "release_manifest.json")
        manifests.append(file_hash(root / "release_manifest.json"))
        for name, metadata in manifest["cells"].items():
            normalized = name.replace("/", "_")
            match = re.fullmatch(r"(target|intent|template|osgenesis|shuffled|human)_seed_?(42|43|44)_" + args.split, normalized)
            if normalized == "base_" + args.split:
                key = "base"
            elif match and match[1] in args.conditions:
                key = f"{match[1]}/{match[2]}"
            else:
                continue
            path = root / (normalized + ".jsonl")
            score_cell(path, metadata)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if key in cells and cells[key] != rows:
                raise ValueError("Duplicate releases disagree for the same model cell")
            cells[key], predictions[key] = rows, file_hash(path)
    report = {
        "study": protocol["study"], "status": protocol["status"], "split": args.split,
        "protocol_sha256": file_hash(args.protocol), "script_sha256": file_hash(__file__),
        "source_manifest_sha256": manifests, "prediction_sha256": predictions,
        "limitations": protocol["limitations"], **compare_cells(cells, args.conditions, [42, 43, 44]),
    }
    write_json(args.output, report)
    print(f"Computed {len(report['comparisons'])} paired exploratory comparisons")


if __name__ == "__main__":
    main()
