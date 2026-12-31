"""Aggregate complete grounding studies without treating seeds as new test samples."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside, paired_statistics, parse_point
from collect.run_grounding_matrix import assert_complete_matrix
from collect.run_grounding_study import check_predictions, logical_cohort_hash, read_json


def verified_study_metadata(root, matrix=False):
    root = Path(root)
    state = read_json(root / ("matrix_state.json" if matrix else "study_state.json"))
    plan_path = root / ("matrix_plan.json" if matrix else "registered_plan.json")
    if file_hash(plan_path) != state["plan_sha256"]:
        raise ValueError("Frozen study plan changed after launch")
    plan = read_json(plan_path)
    registration = None
    if matrix:
        registration_path = root / "registration.json"
        if file_hash(registration_path) != state["registration_sha256"] or state["registration_sha256"] != plan["registration_sha256"]:
            raise ValueError("Frozen matrix registration changed after launch")
        registration = read_json(registration_path)
        if state["dataset_sha256"] != plan["dataset_sha256"] or state["trainer_sha256"] != plan["trainer_sha256"]:
            raise ValueError("Matrix source identity differs from its plan")
        datasets = {f"{category}_{name}": digest for category, group in state["dataset_sha256"].items()
                    for name, digest in group.items()}
    else:
        datasets = state["dataset_sha256"]
    for name, digest in datasets.items():
        if file_hash(root / f"{name}.json") != digest:
            raise ValueError("Frozen cohort changed after launch")
    for name, digest in state["trainer_sha256" if matrix else "code_sha256"].items():
        if file_hash(root / "frozen_code/collect" / name) != digest:
            raise ValueError("Frozen trainer changed after launch")
    return state, plan, registration


def verified_predictions(path, data):
    if not check_predictions(path, data):
        raise ValueError("No complete predictions")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["coordinate_space"] != "pixels":
            raise ValueError("Debug coordinate protocols are not study evidence")
        try:
            point = parse_point(row["raw_output"], *row["input_size"])
        except json.JSONDecodeError:
            point = None
        if point != row["point"] or inside(point, row["bbox"]) != row["correct"]:
            raise ValueError("Stored hit disagrees with canonical rescoring")
    return rows


def mean_seed_cluster_interval(before, after_by_seed, seed=42, repetitions=10000):
    """Test-set uncertainty conditional on the fixed set of trained models."""
    if not after_by_seed:
        raise ValueError("At least one completed training seed is required")
    expected_ids = {row["id"] for row in before}
    by_seed = [{row["id"]: row for row in rows} for rows in after_by_seed]
    if any(set(rows) != expected_ids for rows in by_seed):
        raise ValueError("Seeds evaluated different cohorts")
    clusters = defaultdict(list)
    for row in before:
        delta = statistics.mean(int(rows[row["id"]]["correct"]) for rows in by_seed) - int(row["correct"])
        clusters[row["image_sha256"]].append(delta)
    return _screenshot_interval(clusters, len(after_by_seed), seed, repetitions)


def paired_seed_cluster_interval(before_by_seed, after_by_seed, seed=42, repetitions=10000):
    """Compare two fitted arms, averaging paired changes before resampling screens."""
    if not before_by_seed or before_by_seed.keys() != after_by_seed.keys():
        raise ValueError("Both arms must contain the same training seeds")
    reference = next(iter(before_by_seed.values()))
    fields = ("image_sha256", "instruction_sha256", "bbox", "coordinate_space", "input_size")
    evidence = {row["id"]: [row.get(k) for k in fields] for row in reference}
    if not reference or len(evidence) != len(reference):
        raise ValueError("Expected distinct nonempty evaluation rows")
    totals = dict.fromkeys(evidence, 0)
    for training_seed in before_by_seed:
        for arm, sign in ((before_by_seed, -1), (after_by_seed, 1)):
            rows = arm[training_seed]
            if (len(rows) != len(evidence)
                    or {r["id"]: [r.get(k) for k in fields] for r in rows} != evidence):
                raise ValueError("Evaluation evidence differs between trained arms")
            for row in rows:
                totals[row["id"]] += sign * int(row["correct"])
    clusters = defaultdict(list)
    for row in reference:
        clusters[row["image_sha256"]].append(totals[row["id"]] / len(before_by_seed))
    return _screenshot_interval(clusters, len(before_by_seed), seed, repetitions)


def _screenshot_interval(clusters, fixed_seeds, seed, repetitions):
    groups = list(clusters.values())
    size = sum(map(len, groups))
    rng = random.Random(seed)
    samples = []
    for _ in range(repetitions):
        selected = rng.choices(groups, k=len(groups))
        samples.append(sum(map(sum, selected)) / sum(map(len, selected)))
    samples.sort()
    return {"delta": sum(map(sum, groups)) / size,
        "conditional_screenshot_bootstrap_95_percent_ci": [samples[int(0.025 * repetitions)], samples[int(0.975 * repetitions)]],
        "screenshots": len(groups), "test_examples": size, "fixed_training_seeds": fixed_seeds,
        "scope": "Test-screenshot sampling conditional on these trained models; not a training-seed population interval"}


def summarize_endpoint(base, by_seed):
    n = len(base)
    if not n:
        raise ValueError("Empty endpoint")
    accuracies = [sum(row["correct"] for row in rows) / n for rows in by_seed.values()]
    return {"n": n, "base_correct": sum(row["correct"] for row in base),
        "base_accuracy": sum(row["correct"] for row in base) / n,
        "seeds": {str(seed): {"correct": sum(row["correct"] for row in rows),
                              "invalid": sum(row["point"] is None for row in rows),
                              "accuracy": sum(row["correct"] for row in rows) / n,
                              "paired_vs_base": paired_statistics(base, rows)} for seed, rows in by_seed.items()},
        "mean_accuracy": statistics.mean(accuracies),
        "sample_standard_deviation": statistics.stdev(accuracies) if len(accuracies) > 1 else None,
        "mean_seed_vs_base": mean_seed_cluster_interval(base, list(by_seed.values()))}


def summarize_replication(root):
    root = Path(root).resolve()
    state, plan, _ = verified_study_metadata(root)
    if plan.get("study_type") != "exploratory_replication" or not plan.get("reuse_completed_pilot_seed_42"):
        raise ValueError("This summarizer is only for v1 with its verified seed-42 pilot reuse")
    if state["status"] != "completed":
        raise ValueError("Do not aggregate an incomplete replication as a completed study")
    pilot = root.parents[1] / "local_training"
    report = {"study": "replication_v1", "study_type": "exploratory", "endpoints": {}, "sources": {}}
    for name, base_path, pilot_path in [("mobile", "base_native_scored", "lora_native_scored"),
                                        ("internal", "base_native_internal", "lora_native_internal")]:
        split = "public" if name == "mobile" else "internal"
        data = read_json(root / f"{split}.json")
        base_file = pilot / base_path / "predictions.jsonl"
        base = verified_predictions(base_file, data)
        paths = {42: pilot / pilot_path / "predictions.jsonl",
                 **{seed: root / f"seed_{seed}/{split}/predictions.jsonl" for seed in [43, 44]}}
        by_seed = {seed: verified_predictions(path, data) for seed, path in paths.items()}
        report["endpoints"][name] = summarize_endpoint(base, by_seed)
        report["sources"][name] = {"base_predictions_sha256": file_hash(base_file),
            "logical_cohort_sha256": logical_cohort_hash(data),
            "data_sha256": file_hash(root / f"{split}.json"),
            "prediction_sha256": {str(seed): file_hash(path) for seed, path in paths.items()}}
    report["limitations"] = ["Public mobile outcomes had already been observed in the initial pilot.",
        "The internal endpoint has only three source sessions; screenshot intervals are conditional and do not imply session-level generalization."]
    return report


def summarize_negative_control(root, reference):
    root, reference = Path(root).resolve(), Path(reference).resolve()
    state, plan, _ = verified_study_metadata(root)
    matrix_state, matrix_plan, matrix_registration = verified_study_metadata(reference, matrix=True)
    if (state["status"] != "completed" or matrix_state["status"] != "completed"
            or plan["study_type"] != "exploratory_fixed_permutation_negative_control"):
        raise ValueError("A complete pairing diagnostic and aligned reference matrix are required")
    assert_complete_matrix(matrix_state, matrix_plan["condition_order"], matrix_registration["seeds"], matrix_plan["evaluation"])
    if state["code_sha256"] != matrix_state["trainer_sha256"]:
        raise ValueError("Aligned and permuted trainer sources differ")
    report = {"study": "negative_control_v3", "permutation_seed": plan["permutation_seed"],
              "permutation_repetitions": plan["permutation_repetitions"], "endpoints": {}, "sources": {},
              "interpretation_limits": plan["interpretation_limits"]}
    for name, split in [("mobile", "public"), ("internal", "internal")]:
        data = read_json(root / f"{split}.json")
        reference_data = read_json(reference / f"eval_{name}.json")
        if logical_cohort_hash(data) != logical_cohort_hash(reference_data):
            raise ValueError("Diagnostic and aligned reference evaluated different cohorts")
        paired = {}
        for seed in plan["seeds"]:
            cell = matrix_state["cells"][f"target/seed_{seed}/{name}"]
            before = Path(cell["location"]) / "predictions.jsonl"
            after = root / f"seed_{seed}/{split}/predictions.jsonl"
            if file_hash(before) != cell["predictions_sha256"]:
                raise ValueError("Aligned reference predictions changed")
            paired[str(seed)] = paired_statistics(verified_predictions(before, reference_data), verified_predictions(after, data))
            report["sources"][f"{name}/seed_{seed}"] = {"aligned_predictions_sha256": file_hash(before),
                                                               "permuted_predictions_sha256": file_hash(after)}
        deltas = [value["delta"] for value in paired.values()]
        report["endpoints"][name] = {"n": len(data), "paired_seed_results": paired,
            "mean_permuted_minus_aligned": statistics.mean(deltas), "sample_sd_of_paired_seed_deltas": statistics.stdev(deltas)}
    return report


def summarize_human_reference(root, reference):
    root, reference = Path(root).resolve(), Path(reference).resolve()
    state, plan, _ = verified_study_metadata(root)
    matrix_state, matrix_plan, registration = verified_study_metadata(reference, matrix=True)
    if (state["status"] != "completed" or matrix_state["status"] != "completed"
            or plan["study_type"] != "exploratory_human_demonstration_reference"
            or plan["reuse_completed_pilot_seed_42"]):
        raise ValueError("A complete fresh human reference and aligned matrix are required")
    if set(state["cells"]) != set(map(str, plan["seeds"])) or any(cell["status"] != "completed" for cell in state["cells"].values()):
        raise ValueError("A registered human-reference seed is missing or incomplete")
    assert_complete_matrix(matrix_state, matrix_plan["condition_order"], registration["seeds"], matrix_plan["evaluation"])
    if state["code_sha256"] != matrix_state["trainer_sha256"]:
        raise ValueError("Human and synthetic trainer sources differ")
    report = {"study": "human_reference_v4", "endpoints": {}, "comparisons": {}, "sources": {},
              "plan_sha256": state["plan_sha256"], "limitations": plan["limitations"]}
    for name, split in [("mobile", "public"), ("internal", "internal")]:
        data = read_json(root / f"{split}.json")
        reference_data = read_json(reference / f"eval_{name}.json")
        if logical_cohort_hash(data) != logical_cohort_hash(reference_data):
            raise ValueError("Human and synthetic models evaluated different cohorts")
        base_cell = matrix_state["cells"][f"base/{name}"]
        base_path = Path(base_cell["location"]) / "predictions.jsonl"
        if file_hash(base_path) != base_cell["predictions_sha256"]:
            raise ValueError("Human-reference base predictions changed")
        by_seed = {}
        for seed in plan["seeds"]:
            path = root / f"seed_{seed}/{split}/predictions.jsonl"
            summary = read_json(path.parent / "summary.json")
            for field, expected in {"model_id": plan["model_id"], "revision": plan["model_revision"], "seed": seed,
                    "max_pixels": plan["max_pixels"], "coordinate_space": plan["coordinate_space"],
                    "data_sha256": file_hash(root / f"{split}.json")}.items():
                if summary[field] != expected:
                    raise ValueError("Human-reference generation protocol differs from registration")
            if Path(summary["adapter"]).resolve() != root / f"seed_{seed}/train/adapter":
                raise ValueError("Human-reference adapter role differs")
            by_seed[seed] = verified_predictions(path, data)
            report["sources"][f"human/seed_{seed}/{name}"] = file_hash(path)
        report["sources"][f"base/{name}"] = file_hash(base_path)
        report["endpoints"][name] = summarize_endpoint(verified_predictions(base_path, reference_data), by_seed)
        for condition in ["target", "intent", "osgenesis"]:
            paired = {}
            for seed in plan["seeds"]:
                cell = matrix_state["cells"][f"{condition}/seed_{seed}/{name}"]
                path = Path(cell["location"]) / "predictions.jsonl"
                if file_hash(path) != cell["predictions_sha256"]:
                    raise ValueError("Synthetic-reference predictions changed")
                paired[str(seed)] = paired_statistics(verified_predictions(path, reference_data), by_seed[seed])
                report["sources"][f"{condition}/seed_{seed}/{name}"] = file_hash(path)
            deltas = [item["delta"] for item in paired.values()]
            report["comparisons"].setdefault(f"human_minus_{condition}", {})[name] = {
                "paired_seed_results": paired, "mean_delta": statistics.mean(deltas),
                "sample_sd_of_paired_seed_deltas": statistics.stdev(deltas)}
    return report


def summarize_matrix(root):
    root = Path(root).resolve()
    state, plan, registration = verified_study_metadata(root, matrix=True)
    if state["status"] != "completed":
        raise ValueError("Do not report an incomplete matrix as a completed study")
    assert_complete_matrix(state, plan["condition_order"], registration["seeds"], plan["evaluation"])
    report = {"study": "matrix_v2", "registration_sha256": file_hash(root / "registration.json"),
              "plan_sha256": file_hash(root / "matrix_plan.json"), "conditions": {}, "contrasts": {}, "sources": {}}
    report["logical_cohort_sha256"] = plan["logical_cohort_sha256"]

    def load(key, data):
        cell = state["cells"][key]
        path = Path(cell["location"]) / "predictions.jsonl"
        if file_hash(path) != cell["predictions_sha256"]:
            raise ValueError("Matrix predictions changed after completion")
        report["sources"][key] = file_hash(path)
        return verified_predictions(path, data)

    for split in plan["evaluation"]:
        data = read_json(root / f"eval_{split}.json")
        base = load(f"base/{split}", data)
        conditions = {}
        for condition in plan["condition_order"]:
            by_seed = {seed: load(f"{condition}/seed_{seed}/{split}", data) for seed in registration["seeds"]}
            conditions[condition] = by_seed
            report["conditions"].setdefault(condition, {})[split] = summarize_endpoint(base, by_seed)
        for before, after in [("target", "intent"), ("template", "intent"), ("target", "osgenesis")]:
            report["contrasts"].setdefault(f"{after}_minus_{before}", {})[split] = {
                str(seed): paired_statistics(conditions[before][seed], conditions[after][seed])
                for seed in registration["seeds"]}
    report["limitations"] = registration["limitations"]
    report["statistical_note"] = "Mean +/- sample SD describes three training seeds on the same test set. The test denominator is never multiplied by three."
    return report


def write_tables(report, output):
    if report["study"] == "negative_control_v3":
        lines = ["| Endpoint | Permuted minus aligned (pp), mean +/- SD |", "| --- | --- |"]
        for name, value in report["endpoints"].items():
            lines.append(f"| {name} | {value['mean_permuted_minus_aligned'] * 100:.2f} +/- {value['sample_sd_of_paired_seed_deltas'] * 100:.2f} |")
        (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    if report["study"] in {"replication_v1", "human_reference_v4"}:
        conditions = {"target" if report["study"] == "replication_v1" else "human": report["endpoints"]}
    else:
        conditions = report["conditions"]
    splits = list(next(iter(conditions.values())))
    header = ["Condition", *[split for split in splits]]
    markdown = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    latex = [r"\begin{tabular}{l" + "r" * len(splits) + "}", r"\toprule",
             "Condition & " + " & ".join(splits) + r" \\", r"\midrule"]
    for condition, endpoints in conditions.items():
        values = []
        for split in splits:
            item = endpoints[split]
            mean, deviation = item["mean_accuracy"] * 100, item["sample_standard_deviation"]
            values.append(f"{mean:.2f} $\\pm$ {deviation * 100:.2f}" if deviation is not None else f"{mean:.2f}")
        markdown.append("| " + " | ".join([condition, *values]) + " |")
        latex.append(condition + " & " + " & ".join(values) + r" \\")
    latex += [r"\bottomrule", r"\end{tabular}"]
    (output / "results.md").write_text("\n".join(markdown) + "\n\nAccuracy (%), mean and sample SD across fixed training seeds.\n", encoding="utf-8")
    (output / "results.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["replication", "matrix", "negative-control", "human-reference"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", help="Complete aligned reference matrix for the additional study")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh summary version; never overwrite a released result")
    if args.kind in {"negative-control", "human-reference"} and not args.reference:
        parser.error(f"{args.kind} requires --reference")
    if args.kind == "replication":
        report = summarize_replication(args.source)
    elif args.kind == "matrix":
        report = summarize_matrix(args.source)
    elif args.kind == "negative-control":
        report = summarize_negative_control(args.source, args.reference)
    else:
        report = summarize_human_reference(args.source, args.reference)
    write_json(output / "results.json", report)
    write_tables(report, output)
    print(f"Verified complete study: {report['study']}")


if __name__ == "__main__":
    main()
