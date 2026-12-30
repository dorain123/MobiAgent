"""Export public-benchmark points, retaining only coordinate-only raw responses."""

import argparse
import hashlib
import json
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_matrix import assert_complete_matrix
from collect.run_grounding_study import read_json
from collect.summarize_grounding_study import verified_predictions, verified_study_metadata


def coordinate_only_response(raw):
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict) or len(value) != 1 or next(iter(value)) not in {"point", "point_2d"}:
        return False
    point = next(iter(value.values()))
    return isinstance(point, list) and len(point) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)


def export_cell(path, data, destination):
    rows = verified_predictions(path, data)
    withheld = 0
    with destination.open("x", encoding="utf-8") as stream:
        for row in rows:
            safe = row["point"] is not None and coordinate_only_response(row["raw_output"])
            result = {key: row[key] for key in ["id", "image_sha256", "instruction_sha256", "coordinate_space",
                                               "input_size", "point", "correct", "bbox", "platform", "element_type"]}
            result.update({"raw_output": row["raw_output"] if safe else None,
                           "raw_output_sha256": hashlib.sha256(row["raw_output"].encode()).hexdigest(),
                           "raw_output_withheld": not safe})
            withheld += not safe
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    return {"n": len(rows), "correct": sum(row["correct"] for row in rows),
            "withheld_raw_responses": withheld, "source_predictions_sha256": file_hash(path),
            "release_sha256": file_hash(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--replication")
    group.add_argument("--matrix")
    group.add_argument("--additional-study", help="Complete fresh negative-control or human-reference study")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Keep public result exports versioned")
    output.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Public benchmark predictions only; no private internal examples or training screenshots",
        "raw_response_policy": "Only bounded valid coordinate-only JSON is released verbatim. Other raw text stays private; its hash and canonical parsed point remain available.",
        "limitation": "Released points support hit recomputation. Complete parser replay for withheld text requires the retained original raw outputs.",
        "cells": {}}
    if args.replication:
        root = Path(args.replication).resolve()
        state, plan, _ = verified_study_metadata(root)
        if plan.get("study_type") != "exploratory_replication" or not plan.get("reuse_completed_pilot_seed_42"):
            raise ValueError("Replication export requires v1 with verified seed-42 pilot reuse")
        if state["status"] != "completed":
            raise ValueError("Replication is incomplete")
        pilot = root.parents[1] / "local_training"
        data = read_json(root / "public.json")
        paths = {"base_mobile": pilot / "base_native_scored/predictions.jsonl",
                 "target_seed42_mobile": pilot / "lora_native_scored/predictions.jsonl",
                 **{f"target_seed{seed}_mobile": root / f"seed_{seed}/public/predictions.jsonl" for seed in [43, 44]}}
        for name, path in paths.items():
            report["cells"][name] = export_cell(path, data, output / f"{name}.jsonl")
    elif args.additional_study:
        root = Path(args.additional_study).resolve()
        state, plan, _ = verified_study_metadata(root)
        kinds = {"exploratory_fixed_permutation_negative_control": "shuffled",
                 "exploratory_human_demonstration_reference": "human"}
        if plan["study_type"] not in kinds or plan.get("reuse_completed_pilot_seed_42") or state["status"] != "completed":
            raise ValueError("Additional-study export requires a complete fresh registered study")
        if set(state["cells"]) != set(map(str, plan["seeds"])) or any(cell["status"] != "completed" for cell in state["cells"].values()):
            raise ValueError("A registered additional-study seed is missing or incomplete")
        data = read_json(root / "public.json")
        report["study_plan_sha256"] = state["plan_sha256"]
        for seed in plan["seeds"]:
            path = root / f"seed_{seed}/public/predictions.jsonl"
            summary = read_json(path.parent / "summary.json")
            if (summary["seed"] != seed or summary["model_id"] != plan["model_id"]
                    or summary["revision"] != plan["model_revision"] or summary["data_sha256"] != file_hash(root / "public.json")
                    or Path(summary["adapter"]).resolve() != root / f"seed_{seed}/train/adapter"):
                raise ValueError("Additional-study generation identity differs")
            name = f"{kinds[plan['study_type']]}_seed{seed}_mobile"
            report["cells"][name] = export_cell(path, data, output / f"{name}.jsonl")
    else:
        root = Path(args.matrix).resolve()
        state, plan, registration = verified_study_metadata(root, matrix=True)
        if state["status"] != "completed":
            raise ValueError("Matrix is incomplete")
        assert_complete_matrix(state, plan["condition_order"], registration["seeds"], plan["evaluation"])
        for name, cell in state["cells"].items():
            split = name.split("/")[-1]
            if split not in {"mobile", "desktop", "web"}:
                continue
            path = Path(cell["location"]) / "predictions.jsonl"
            if file_hash(path) != cell["predictions_sha256"]:
                raise ValueError("Matrix output changed after completion")
            report["cells"][name] = export_cell(path, read_json(root / f"eval_{split}.json"), output / f"{name.replace('/', '_')}.jsonl")
    write_json(output / "release_manifest.json", report)
    print(f"Exported {len(report['cells'])} complete public-benchmark cells")


if __name__ == "__main__":
    main()
