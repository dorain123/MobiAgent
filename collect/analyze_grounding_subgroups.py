"""Describe grounding errors by annotation type and target size, without new inference."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

from collect.compare_instruction_contrasts import annotation_signature, average_models, paired_difference
from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside
from collect.run_grounding_study import read_json
from collect.score_released_points import score_cell


def annotation_strata(rows):
    areas = [(row["bbox"][2] - row["bbox"][0]) * (row["bbox"][3] - row["bbox"][1]) for row in rows]
    cutoffs = statistics.quantiles(areas, n=4, method="inclusive") if len(areas) > 1 else areas * 3
    types = sorted({row["element_type"] for row in rows})
    groups = {"all": {row["id"] for row in rows}, **{f"type:{name}": set() for name in types},
              **{f"area_q{index + 1}": set() for index in range(4)}}
    for row, area in zip(rows, areas):
        groups[f"type:{row['element_type']}"].add(row["id"])
        groups[f"area_q{bisect_left(cutoffs, area) + 1}"].add(row["id"])
    return groups, cutoffs


def hit_counts(rows):
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        groups[row["image_sha256"]][0] += inside(row["point"], row["bbox"])
        groups[row["image_sha256"]][1] += 1
    return {key: tuple(value) for key, value in groups.items()}


def accuracy(rows):
    correct = sum(inside(row["point"], row["bbox"]) for row in rows)
    return {"n": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "invalid_points": sum(row["point"] is None for row in rows)}


def analyze_cells(cells, conditions, draws=10000):
    expected = {"base"} | {f"{condition}/{seed}" for condition in conditions for seed in [42, 43, 44]}
    if set(cells) != expected:
        raise ValueError("All requested conditions and all three seeds are required")
    signature = annotation_signature(cells["base"])
    labels = sorted((row["id"], row["element_type"]) for row in cells["base"])
    for rows in cells.values():
        if annotation_signature(rows) != signature or sorted((row["id"], row["element_type"]) for row in rows) != labels:
            raise ValueError("Annotations or subgroup labels differ between model cells")
    groups, cutoffs = annotation_strata(cells["base"])
    report = {}
    for name, ids in groups.items():
        selected = {key: [row for row in rows if row["id"] in ids] for key, rows in cells.items()}
        count = len({row["image_sha256"] for row in selected["base"]})
        if not ids:
            report[name] = {"n": 0, "screenshots": 0, "status": "empty_annotation_stratum", "conditions": None}
            continue
        baseline = hit_counts(selected["base"])
        models = {}
        for condition in conditions:
            names = [f"{condition}/{seed}" for seed in [42, 43, 44]]
            scores = {str(seed): accuracy(selected[key]) for seed, key in zip([42, 43, 44], names)}
            mean_accuracy = statistics.mean(item["accuracy"] for item in scores.values())
            difference = paired_difference(average_models([hit_counts(selected[key]) for key in names]), baseline, draws) if count > 1 else None
            models[condition] = {
                "seeds": scores, "mean_accuracy": mean_accuracy,
                "seed_sample_sd": statistics.stdev(item["accuracy"] for item in scores.values()),
                "mean_change_from_base": mean_accuracy - accuracy(selected["base"])["accuracy"],
                "conditional_paired_screenshot_bootstrap_95_ci": difference["micro_conditional_paired_bootstrap_95_ci"] if difference else None,
                "interval_status": "conditional_fixed_model_set" if difference else "insufficient_screenshot_clusters",
            }
        report[name] = {"n": len(ids), "screenshots": count, "status": "reported", "base": accuracy(selected["base"]), "conditions": models}
    return {"area_quartile_cutoffs_normalized": cutoffs, "groups": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="append", required=True)
    parser.add_argument("--conditions", nargs="+", required=True,
                        choices=["target", "intent", "template", "osgenesis", "shuffled", "human"])
    parser.add_argument("--split", choices=["mobile", "desktop", "web"], default="mobile")
    parser.add_argument("--protocol", default="research/acl/grounding_subgroups_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Preserve exploratory report versions")
    if len(set(args.conditions)) != len(args.conditions):
        raise ValueError("Duplicate requested condition")
    cells, manifests, hashes = {}, [], {}
    for release in args.release:
        root = Path(release)
        manifests.append(file_hash(root / "release_manifest.json"))
        for name, metadata in read_json(root / "release_manifest.json")["cells"].items():
            normalized = name.replace("/", "_")
            match = re.fullmatch(r"(target|intent|template|osgenesis|shuffled|human)_seed_?(42|43|44)_" + args.split, normalized)
            if normalized == "base_" + args.split:
                key = "base"
            elif match and match[1] in args.conditions:
                key = f"{match[1]}/{match[2]}"
            else:
                key = None
            if key is None:
                continue
            path = root / (normalized + ".jsonl")
            score_cell(path, metadata)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if key in cells and cells[key] != rows:
                raise ValueError("Duplicate releases disagree for the same model")
            cells[key], hashes[key] = rows, file_hash(path)
    protocol = read_json(args.protocol)
    result = {"study": protocol["study"], "status": protocol["status"], "split": args.split,
              "protocol_sha256": file_hash(args.protocol), "script_sha256": file_hash(__file__),
              "paired_bootstrap_helper_sha256": file_hash(Path(__file__).with_name("compare_instruction_contrasts.py")),
              "source_manifest_sha256": manifests, "prediction_sha256": hashes,
              "limitations": protocol["limitations"], **analyze_cells(cells, args.conditions)}
    write_json(args.output, result)
    print(f"Reported every subgroup ({len(result['groups'])}) for {len(args.conditions)} conditions")


if __name__ == "__main__":
    main()
