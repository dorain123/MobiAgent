"""Post hoc text and icon contrasts for a completed three-seed mobile study."""

import argparse
from pathlib import Path

from collect.analyze_grounding_subgroups import annotation_strata
from collect.grounding_dataset import file_hash, write_json
from collect.summarize_grounding_study import paired_seed_cluster_interval, verified_predictions
from research.acl.scripts.run_androidworld_small_transfer import read
from research.acl.scripts.summarize_androidworld_small_transfer import check_evaluation, check_seeds


def describe(data, base, left, right):
    check_seeds(left)
    check_seeds(right)
    groups, _ = annotation_strata(data)
    expected = {row["id"]: row["element_type"] for row in data}
    if set(expected.values()) != {"text", "icon"} or len(expected) != len(data):
        raise ValueError("Expected distinct text and icon examples")
    for rows in [base, *left.values(), *right.values()]:
        if len(rows) != len(expected) or {r["id"]: r["element_type"] for r in rows} != expected:
            raise ValueError("Subgroup annotations differ from the evaluation manifest")
    report = {}
    for kind in ("text", "icon"):
        ids = groups["type:" + kind]
        arms = [{seed: [r for r in rows if r["id"] in ids] for seed, rows in arm.items()} for arm in (left, right)]
        report[kind] = dict(n=len(ids), base_correct=sum(r["correct"] for r in base if r["id"] in ids),
                            correct=[{seed: sum(r["correct"] for r in rows) for seed, rows in a.items()} for a in arms],
                            difference=paired_seed_cluster_interval(*arms))
    return report


def run(public, baseline, runs, study, summary):
    data, original = read(public), read(summary)
    base = verified_predictions(baseline, data)
    arms = ("script", "model") if study == "clock" else ("unfiltered", "filtered")
    values = {arm: {} for arm in arms}
    for folder in runs:
        seed = read(folder / "binding.json").get("training_seed", 42)
        for arm in arms:
            target = folder / (arm + "_mobile")
            check_evaluation(read(target / "summary.json"), file_hash(public), folder / arm / "adapter")
            rows = verified_predictions(target / "predictions.jsonl", data)
            main = original["mobile"][arm]
            if (seed in values[arm] or main["base_correct"] != sum(r["correct"] for r in base)
                    or main["seeds"][str(seed)]["correct"] != sum(r["correct"] for r in rows)):
                raise ValueError("Duplicate seed or outcomes differ from the verified study")
            values[arm][seed] = rows
    result = describe(data, base, *values.values())
    return dict(study=study, order=arms, difference="second minus first", groups=result,
                summary_sha256=file_hash(summary), scope="Exploratory breakdown, unadjusted screenshot intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "baseline", "summary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--runs", nargs=3, type=Path, required=True)
    parser.add_argument("--study", choices=("clock", "ui"), required=True)
    args = parser.parse_args()
    output = vars(args).pop("output")
    if output.exists():
        raise FileExistsError("Use a new result path")
    write_json(output, run(**vars(args)))
