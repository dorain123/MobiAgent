"""Measure within-image instruction contrasts from already released public points."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import statistics

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside
from collect.run_grounding_study import read_json
from collect.score_released_points import score_cell


def separated(first, second):
    return first[2] < second[0] or second[2] < first[0] or first[3] < second[1] or second[3] < first[1]


def summarize_contrasts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_sha256"]].append(row)
    metrics = defaultdict(list)
    excluded, pairs = defaultdict(int), 0
    for digest in sorted(groups):
        local = defaultdict(list)
        for first, second in combinations(sorted(groups[digest], key=lambda row: row["id"]), 2):
            if first["instruction_sha256"] == second["instruction_sha256"]:
                excluded["identical_instruction_hash"] += 1
                continue
            if not separated(first["bbox"], second["bbox"]):
                excluded["overlapping_or_touching_boxes"] += 1
                continue
            a, b = first["point"], second["point"]
            local["joint_correct"].append(float(inside(a, first["bbox"]) and inside(b, second["bbox"])))
            aligned = (inside(a, first["bbox"]) + inside(b, second["bbox"])) / 2
            crossed = (inside(a, second["bbox"]) + inside(b, first["bbox"])) / 2
            local["aligned_minus_crossed"].append(aligned - crossed)
            local["same_valid_point"].append(float(a is not None and b is not None and a == b))
            local["both_invalid"].append(float(a is None and b is None))
            pairs += 1
        if local:
            for name, values in local.items():
                metrics[name].append({"mean": statistics.mean(values), "sum": sum(values), "pairs": len(values)})
    if not pairs:
        raise ValueError("No eligible strictly separated within-screenshot instruction pairs")
    summaries = {}
    for name, values in metrics.items():
        means = [item["mean"] for item in values]
        rng = random.Random(42)
        samples = sorted(statistics.mean(rng.choices(means, k=len(means))) for _ in range(10000))
        summaries[name] = {"macro_screenshot_mean": statistics.mean(means),
            "micro_pair_mean": sum(item["sum"] for item in values) / pairs,
            "conditional_screenshot_bootstrap_95_percent_ci": [samples[250], samples[9750]]}
    return {"evaluation_instructions": len(rows), "all_screenshots": len(groups),
            "eligible_screenshots": len(next(iter(metrics.values()))), "eligible_unordered_pairs": pairs,
            "excluded_unordered_pairs": dict(excluded), "metrics": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--protocol", default="research/acl/instruction_contrast_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.release), Path(args.output)
    if output.exists():
        raise FileExistsError("Keep exploratory diagnostics versioned")
    protocol, manifest = read_json(args.protocol), read_json(root / "release_manifest.json")
    report = {"study": protocol["study"], "scope": protocol["scope"], "status": protocol["status"],
        "protocol_sha256": file_hash(args.protocol), "script_sha256": file_hash(__file__),
        "source_manifest_sha256": file_hash(root / "release_manifest.json"), "cells": {},
        "limitations": protocol["limitations"]}
    for name, metadata in manifest["cells"].items():
        path = root / (name.replace("/", "_") + ".jsonl")
        score_cell(path, metadata)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        report["cells"][name] = {**summarize_contrasts(rows), "predictions_sha256": file_hash(path)}
    write_json(output, report)
    print(f"Computed exploratory instruction contrasts for every released cell ({len(report['cells'])})")


if __name__ == "__main__":
    main()
