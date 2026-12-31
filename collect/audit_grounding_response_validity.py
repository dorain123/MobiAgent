"""Account for response-validity transitions in a complete matrix, without changing scores."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_matrix import assert_complete_matrix
from collect.run_grounding_study import read_json
from collect.summarize_grounding_study import verified_predictions, verified_study_metadata


def response_reason(row):
    if row["point"] is not None:
        return "valid"
    match = re.search(r'"point(?:_2d)?"\s*:\s*(\[[^\]]*\])', row["raw_output"])
    if not match:
        return "no_supported_complete_point_array"
    try:
        point = json.loads(match[1])
    except json.JSONDecodeError:
        return "malformed_first_point_array"
    if len(point) != 2:
        return "wrong_coordinate_dimension"
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in point):
        return "non_numeric_coordinate"
    if any(not math.isfinite(value) for value in point):
        return "non_finite_coordinate"
    if any(value < 0 or value > limit for value, limit in zip(point, row["input_size"])):
        return "outside_actual_input_bounds"
    raise ValueError("Canonical invalid point has no supported invalidity reason")


def account_transitions(before, after):
    base = {row["id"]: row for row in before}
    if len(base) != len(before) or len({row["id"] for row in after}) != len(after) or set(base) != {row["id"] for row in after}:
        raise ValueError("Response accounting requires the same unique evaluation IDs")
    recovered = Counter({response_reason(row): 0 for row in before if row["point"] is None})
    valid_wrong_to_correct, correct_to_wrong = 0, 0
    for row in after:
        previous = base[row["id"]]
        if row["correct"] and not previous["correct"]:
            if previous["point"] is None:
                recovered[response_reason(previous)] += 1
            else:
                valid_wrong_to_correct += 1
        correct_to_wrong += previous["correct"] and not row["correct"]
    delta = sum(row["correct"] for row in after) - sum(row["correct"] for row in before)
    assert delta == sum(recovered.values()) + valid_wrong_to_correct - correct_to_wrong
    return {"n": len(before), "after_correct": sum(row["correct"] for row in after),
            "after_response_reasons": dict(Counter(map(response_reason, after))),
            "new_correct_on_base_invalid_by_reason": dict(recovered),
            "new_correct_on_base_valid_wrong": valid_wrong_to_correct,
            "new_wrong_on_base_correct": correct_to_wrong, "net_correct_change": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Keep exploratory accounting versions")
    root = Path(args.matrix)
    state, plan, registration = verified_study_metadata(root, matrix=True)
    if state["status"] != "completed":
        raise ValueError("A complete registered matrix is required")
    assert_complete_matrix(state, plan["condition_order"], registration["seeds"], plan["evaluation"])
    report = {"study": "matrix_response_validity_v1", "status": "exploratory_after_complete_matrix",
              "plan_sha256": state["plan_sha256"], "script_sha256": file_hash(__file__), "sources": {}, "endpoints": {},
              "limitations": ["Base-output-defined accounting is not an annotation-only subgroup analysis or a new independent benchmark.",
                              "Invalidity includes numeric bounds failures as well as schema failures; these are not all formatting errors.",
                              "Transitions do not isolate a causal effect of output formatting, geometry calibration, image adaptation or instruction semantics.",
                              "Every original instruction remains in the primary score; no outcome-based filtering or rescoring is applied."]}
    for split in plan["evaluation"]:
        data = read_json(root / f"eval_{split}.json")

        def load(name):
            cell = state["cells"][name]
            path = Path(cell["location"]) / "predictions.jsonl"
            if file_hash(path) != cell["predictions_sha256"]:
                raise ValueError("Complete matrix predictions changed")
            report["sources"][name] = file_hash(path)
            return verified_predictions(path, data)

        base = load(f"base/{split}")
        endpoint = {"n": len(base), "base_correct": sum(row["correct"] for row in base),
                    "base_response_reasons": dict(Counter(map(response_reason, base))), "conditions": {}}
        for condition in plan["condition_order"]:
            endpoint["conditions"][condition] = {str(seed): account_transitions(base, load(f"{condition}/seed_{seed}/{split}"))
                                                  for seed in registration["seeds"]}
        report["endpoints"][split] = endpoint
    write_json(args.output, report)
    print("Accounted for every registered response transition; original scores unchanged")


if __name__ == "__main__":
    main()
