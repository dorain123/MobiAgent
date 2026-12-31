"""Report registered trained-condition contrasts with fixed-model paired uncertainty."""

import argparse
from collections import defaultdict
from pathlib import Path
import statistics

from collect.compare_instruction_contrasts import average_models, paired_difference
from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_matrix import assert_complete_matrix
from collect.run_grounding_study import read_json
from collect.summarize_grounding_study import verified_predictions, verified_study_metadata

SEEDS = {42, 43, 44}
CONTRASTS = [("target", "intent"), ("template", "intent"), ("target", "osgenesis")]


def compare_models(before, after):
    if set(before) != SEEDS or set(after) != SEEDS:
        raise ValueError("Both conditions require all three registered seeds")
    reference = None
    averaged = []
    for condition in [before, after]:
        models = []
        for seed in sorted(SEEDS):
            rows = condition[seed]
            if not rows or len({row["id"] for row in rows}) != len(rows):
                raise ValueError("A complete unique-ID cohort is required")
            signature = sorted((row["id"], row["image_sha256"], row["instruction_sha256"], tuple(row["bbox"]),
                                row["coordinate_space"], tuple(row["input_size"])) for row in rows)
            if reference is not None and signature != reference:
                raise ValueError("Conditions or seeds differ in their evaluation evidence")
            reference = signature
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["image_sha256"]].append(int(row["correct"]))
            models.append({image: (sum(values), len(values)) for image, values in grouped.items()})
        averaged.append(average_models(models))
    # Reuse the frozen count-ratio bootstrap; denominators here are instructions, not pairs.
    result = paired_difference(averaged[1], averaged[0])
    n = len(reference)
    deltas = {str(seed): (sum(row["correct"] for row in after[seed]) - sum(row["correct"] for row in before[seed])) / n
              for seed in sorted(SEEDS)}
    return {"n": n, "screenshots": len(averaged[0]), "fixed_models_per_condition": 3,
            "seed_accuracy_differences": deltas, "mean_accuracy_difference": statistics.mean(deltas.values()),
            "sample_sd_of_seed_differences": statistics.stdev(deltas.values()),
            "conditional_screenshot_bootstrap_95_ci": result["micro_conditional_paired_bootstrap_95_ci"],
            "instruction_weighted_difference_check": result["micro_pair_difference"],
            "screenshot_weighted_secondary": {"difference": result["macro_screenshot_difference"],
                "conditional_95_ci": result["macro_conditional_paired_bootstrap_95_ci"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Preserve planned-contrast analysis versions")
    root = Path(args.matrix)
    state, plan, registration = verified_study_metadata(root, matrix=True)
    if state["status"] != "completed" or set(registration["seeds"]) != SEEDS:
        raise ValueError("The complete registered matrix is required")
    assert_complete_matrix(state, plan["condition_order"], registration["seeds"], plan["evaluation"])
    report = {"study": "registered_matrix_contrasts_v1", "plan_sha256": state["plan_sha256"],
              "registration_sha256": state["registration_sha256"], "script_sha256": file_hash(__file__),
              "bootstrap_helper_sha256": file_hash("collect/compare_instruction_contrasts.py"), "sources": {}, "contrasts": {}}
    for split in plan["evaluation"]:
        data = read_json(root / f"eval_{split}.json")
        conditions = {}
        for condition in plan["condition_order"]:
            conditions[condition] = {}
            for seed in sorted(SEEDS):
                name = f"{condition}/seed_{seed}/{split}"
                cell = state["cells"][name]
                path = Path(cell["location"]) / "predictions.jsonl"
                actual = file_hash(path)
                if actual != cell["predictions_sha256"]:
                    raise ValueError("Complete-matrix source changed")
                report["sources"][name] = actual
                conditions[condition][seed] = verified_predictions(path, data)
        for before, after in CONTRASTS:
            value = compare_models(conditions[before], conditions[after])
            value["registered_role"] = "primary_contrast_endpoint" if (before, after) == ("target", "intent") and split in {"desktop", "web"} else "secondary_or_exploratory_endpoint"
            report["contrasts"].setdefault(f"{after}_minus_{before}", {})[split] = value
    report["limitations"] = [
        "Scientific contrasts were registered before desktop/web generation; these pooled fixed-model intervals are an analysis extension computed after viewing matrix outcomes, not a fresh confirmatory test.",
        "Each trained condition is averaged over the same three fixed seeds before shared screenshot resampling. Test denominators are not multiplied by model count.",
        "Primary accuracy weights instructions equally; screenshot-weighted summaries are explicitly secondary. The reused helper's original pair terminology does not change the instruction denominators here.",
        "All three registered contrasts and all four endpoints are retained; percentile intervals use10000 draws, seed42 and deterministic SHA-sorted screenshot keys, unadjusted for multiple comparisons.",
        "Intervals describe test-screenshot resampling conditional on these fixed models, not a training-seed population. Internal has only three source sessions.",
        "Changing recovered text alters meaning, specificity and length together; no causal provenance-only or semantic-fidelity effect is identified."
    ]
    write_json(args.output, report)
    print("Complete registered contrasts reported; primary desktop/web comparisons retained")


if __name__ == "__main__":
    main()
