"""Run the fixed instruction-pairing diagnostic after the main GPU matrix completes."""

import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_matrix import assert_complete_matrix
from collect.run_grounding_study import read_json, run

LOG = logging.getLogger(__name__)


def validate_binding(plan_path, binding_path):
    plan, binding = read_json(plan_path), read_json(binding_path)
    if file_hash(plan_path) != binding["registration_sha256"]:
        raise ValueError("Negative-control registration changed after freezing")
    rows = read_json(plan["train_manifest"])
    if file_hash(plan["train_manifest"]) != binding["permuted_train_sha256"]:
        raise ValueError("Negative-control data changed after freezing")
    original_path = "auto_explore/results/local_training/autosearch_native_data/train.json"
    if file_hash(original_path) != binding["source_train_sha256"]:
        raise ValueError("Aligned reference cohort changed")
    original = read_json(original_path)
    if len(rows) != len(original) or len(rows) != plan["training_examples"]:
        raise ValueError("Pairing diagnostic changed the cohort size")
    for before, after in zip(original, rows):
        for field in ["id", "image", "image_sha256", "point_pixels", "image_size", "bbox", "app"]:
            if before[field] != after[field]:
                raise ValueError("Pairing diagnostic changed visual/action evidence or order")
        if before["instruction"] == after["instruction"] or before["instruction"] != after["original_instruction"]:
            raise ValueError("Instruction mapping is not the registered string derangement")
    for app in {row["app"] for row in original}:
        if Counter(row["instruction"] for row in original if row["app"] == app) != Counter(row["instruction"] for row in rows if row["app"] == app):
            raise ValueError("Within-stratum instruction multiset changed")
    mapping = [{key: row[key] for key in ["id", "app", "original_instruction", "instruction", "instruction_donor_id"]} for row in rows]
    digest = hashlib.sha256(json.dumps(mapping, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != binding["mapping_sha256"]:
        raise ValueError("Negative-control donor mapping changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "runtime", "output", "after-matrix"]:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--plan", default="research/acl/experiments_v3.json")
    parser.add_argument("--binding", default="research/acl/negative_control_v3_binding.json")
    parser.add_argument("--pilot-root", default="auto_explore/results/local_training")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != repository:
        raise ValueError("Run this registered workflow from the repository root")
    validate_binding(args.plan, args.binding)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    matrix = Path(args.after_matrix)
    queue_path = Path(args.output).parent / "negative_control_queue.json"
    if queue_path.exists():
        raise FileExistsError("A negative-control queue already exists; inspect it before starting another")
    queue = {"status": "waiting_for_main_matrix", "plan_sha256": file_hash(args.plan),
             "binding_sha256": file_hash(args.binding), "driver_sha256": file_hash(Path(__file__)),
             "after_matrix": str(matrix), "output": str(args.output)}
    write_json(queue_path, queue)
    try:
        deadline = time.monotonic() + 24 * 60 * 60
        while time.monotonic() < deadline:
            state = read_json(matrix / "matrix_state.json")
            if state["status"] == "completed":
                matrix_plan = read_json(matrix / "matrix_plan.json")
                registration = read_json(matrix / "registration.json")
                assert_complete_matrix(state, matrix_plan["condition_order"], registration["seeds"], matrix_plan["evaluation"])
                break
            if state["status"] != "running":
                raise RuntimeError("Main matrix did not complete; never start a competing GPU job")
            time.sleep(30)
        else:
            raise TimeoutError("Main matrix exceeded the negative-control queue deadline")
        validate_binding(args.plan, args.binding)
        if file_hash(args.plan) != queue["plan_sha256"] or file_hash(args.binding) != queue["binding_sha256"]:
            raise ValueError("Queued protocol changed while waiting")
        for name, expected in matrix_plan["trainer_sha256"].items():
            if file_hash(repository / "collect" / name) != expected:
                raise ValueError("Main and negative-control trainer sources differ")
        for name, expected in matrix_plan["model_files_sha256"].items():
            if file_hash(Path(args.model) / name) != expected:
                raise ValueError("Negative-control weights differ from the main study")
        queue["status"] = "running"
        write_json(queue_path, queue)
        LOG.info("Main matrix complete; starting the frozen negative-control diagnostic")
        run(args)
        queue["status"] = "completed"
        write_json(queue_path, queue)
    except (Exception, KeyboardInterrupt):
        queue["status"] = "failed_or_interrupted"
        write_json(queue_path, queue)
        raise


if __name__ == "__main__":
    main()
