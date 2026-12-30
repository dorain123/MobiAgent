"""Run a registered grounding replication using a frozen copy of the trainer."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys

from collect.grounding_dataset import file_hash, write_json

LOG = logging.getLogger(__name__)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def logical_cohort_hash(rows):
    """Identify ordered supervision independently of machine-local asset paths."""
    portable = [{key: value for key, value in row.items() if key not in {"image", "source"}} for row in rows]
    encoded = json.dumps(portable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_revision_or_none(repository):
    """Anonymous source archives have no Git history and must still be runnable."""
    if not (Path(repository) / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def check_completion(path, expected):
    if not Path(path).is_file():
        return False
    actual = read_json(path)
    if actual.get("status") != "completed":
        raise ValueError(f"Incomplete training marker: {path}")
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"Training provenance differs: {field}")
    return True


def check_predictions(path, data):
    if not Path(path).is_file():
        return False
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    expected = {row["id"]: row for row in data}
    if len(rows) != len(data) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Prediction set is partial or contains duplicate IDs")
    for row in rows:
        source = expected.get(row["id"])
        if source is None or row["image_sha256"] != source["image_sha256"] or row["bbox"] != source["bbox"]:
            raise ValueError("Prediction evidence differs from the registered dataset")
        expected_instruction = hashlib.sha256(source["instruction"].encode()).hexdigest()
        if row.get("instruction_sha256") != expected_instruction:
            raise ValueError("Prediction instruction differs from the registered dataset")
    return True


def run(args):
    repository = Path(__file__).resolve().parents[1]
    plan_path = Path(args.plan).resolve()
    plan = read_json(plan_path)
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh study output directory; partial runs are never silently skipped")
    datasets = {name: (repository / plan[key]).resolve() for name, key in [
        ("train", "train_manifest"), ("internal", "validation_manifest"), ("public", "public_manifest")
    ]}
    data = {name: read_json(path) for name, path in datasets.items()}
    hashes = {name: file_hash(path) for name, path in datasets.items()}
    if len(data["train"]) != plan["training_examples"]:
        raise ValueError("Training cohort size differs from registration")
    training_screens = {row["image_sha256"] for row in data["train"]}
    for name in ["internal", "public"]:
        if training_screens & {row["image_sha256"] for row in data[name]}:
            raise ValueError(f"Training screenshots overlap {name}")
    expected_config = {
        "data_sha256": hashes["train"], "steps": plan["optimizer_updates"],
        "accumulation": plan["gradient_accumulation"], "rank": plan["lora_rank"],
        "learning_rate": plan["learning_rate"], "max_pixels": plan["max_pixels"],
        "coordinate_space": plan["coordinate_space"], "revision": plan["model_revision"],
    }
    pilot = Path(args.pilot_root).resolve()
    if plan.get("reuse_completed_pilot_seed_42"):
        pilot_protocol = read_json(pilot / "native_protocol.json")
        for name, expected_hash in pilot_protocol["code_sha256"].items():
            if file_hash(repository / name) != expected_hash:
                raise ValueError("Pilot trainer source differs; do not mix implementations")
        if not check_completion(pilot / "autosearch_native_lora/completed.json", {**expected_config, "seed": 42}):
            raise ValueError("Requested pilot reuse has no verified checkpoint")
        for name, location in [("public", "lora_native_scored"), ("internal", "lora_native_internal")]:
            if not check_predictions(pilot / location / "predictions.jsonl", data[name]):
                raise ValueError("Requested pilot reuse has no complete predictions")
    output.mkdir(parents=True)
    snapshot = output / "frozen_code" / "collect"
    snapshot.mkdir(parents=True)
    (snapshot / "__init__.py").write_text("", encoding="utf-8")
    code_hashes = {}
    for name in ["grounding_dataset.py", "grounding_experiment.py"]:
        source = repository / "collect" / name
        shutil.copyfile(source, snapshot / name)
        code_hashes[name] = file_hash(source)
    frozen_datasets = {}
    for name, path in datasets.items():
        destination = output / f"{name}.json"
        shutil.copyfile(path, destination)
        frozen_datasets[name] = destination
    shutil.copyfile(plan_path, output / "registered_plan.json")
    state = {"status": "running", "plan_sha256": file_hash(plan_path),
             "dataset_sha256": hashes, "code_sha256": code_hashes, "cells": {},
             "source_commit": git_revision_or_none(repository)}
    write_json(output / "study_state.json", state)
    common = ["--model", str(Path(args.model).resolve()), "--model-id", plan["model_id"],
              "--revision", plan["model_revision"], "--coordinate-space", plan["coordinate_space"],
              "--max-pixels", str(plan["max_pixels"])]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join([str(Path(args.runtime).resolve()), str(snapshot.parent)])

    def execute(arguments):
        subprocess.run([sys.executable, "-m", "collect.grounding_experiment", *arguments],
                       cwd=snapshot.parent, env=environment, check=True)

    try:
        for seed in plan["seeds"]:
            key = str(seed)
            if seed == 42 and plan.get("reuse_completed_pilot_seed_42"):
                state["cells"][key] = {"status": "reused_complete_pilot", "pilot_root": str(pilot)}
                write_json(output / "study_state.json", state)
                continue
            seed_root = output / f"seed_{seed}"
            train_root = seed_root / "train"
            state["cells"][key] = {"status": "training"}
            write_json(output / "study_state.json", state)
            LOG.info("Training registered seed %s", seed)
            execute(["train", *common, "--seed", key, "--data", str(frozen_datasets["train"]),
                     "--exclude", str(frozen_datasets["public"]), "--output", str(train_root),
                     "--steps", str(plan["optimizer_updates"]), "--accumulation", str(plan["gradient_accumulation"]),
                     "--rank", str(plan["lora_rank"]), "--learning-rate", str(plan["learning_rate"])])
            if not check_completion(train_root / "completed.json", {**expected_config, "seed": seed}):
                raise RuntimeError("Trainer returned without a complete checkpoint")
            for split in ["public", "internal"]:
                state["cells"][key]["status"] = f"evaluating_{split}"
                write_json(output / "study_state.json", state)
                destination = seed_root / split
                execute(["evaluate", *common, "--seed", key, "--data", str(frozen_datasets[split]),
                         "--adapter", str(train_root / "adapter"), "--output", str(destination)])
                if not check_predictions(destination / "predictions.jsonl", data[split]):
                    raise RuntimeError("Evaluator returned without complete predictions")
            state["cells"][key] = {"status": "completed", "root": str(seed_root)}
            write_json(output / "study_state.json", state)
        state["status"] = "completed"
        write_json(output / "study_state.json", state)
    except (Exception, KeyboardInterrupt):
        state["status"] = "failed_or_interrupted"
        write_json(output / "study_state.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pilot-root", default="auto_explore/results/local_training")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
