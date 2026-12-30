"""Execute a frozen instruction/reference matrix without selecting public winners."""

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside, parse_point
from collect.run_grounding_study import check_completion, check_predictions, read_json

LOG = logging.getLogger(__name__)


def assert_complete_matrix(state, conditions, seeds, splits):
    expected = {f"base/{split}" for split in splits}
    for condition in conditions:
        for seed in seeds:
            key = f"{condition}/seed_{seed}"
            expected.add(key)
            expected.update(f"{key}/{split}" for split in splits)
    if set(state["cells"]) != expected or any(cell.get("status") != "completed" for cell in state["cells"].values()):
        raise ValueError("A registered matrix cell is missing or incomplete")


def check_reuse(location, data, evidence, expected, adapter_hash):
    """Bind legacy outputs to generation metadata, raw answers and current scoring."""
    for field in ["summary", "raw_predictions", "predictions"]:
        if file_hash(evidence[field]["path"]) != evidence[field]["sha256"]:
            raise ValueError(f"Reused evidence changed: {field}")
    if Path(evidence["predictions"]["path"]).resolve() != (location / "predictions.jsonl").resolve():
        raise ValueError("Reuse descriptor refers to different predictions")
    if evidence["adapter_sha256"] != adapter_hash:
        raise ValueError("Reused outputs are bound to a different adapter")
    summary = read_json(evidence["summary"]["path"])
    for field, value in expected.items():
        if field == "adapter" and value is not None:
            if summary.get(field) and Path(summary[field]).resolve() == Path(value).resolve():
                continue
        if summary.get(field) != value:
            raise ValueError(f"Reused generation protocol differs: {field}")
    if bool(summary.get("adapter")) != (adapter_hash is not None):
        raise ValueError("Base/adapter reuse role differs")
    if not check_predictions(location / "predictions.jsonl", data):
        raise ValueError("Missing complete reused predictions")
    raw_rows = [json.loads(line) for line in
                Path(evidence["raw_predictions"]["path"]).read_text(encoding="utf-8").splitlines()]
    raw = {row["id"]: row for row in raw_rows}
    predictions = [json.loads(line) for line in (location / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(raw_rows) != len(predictions) or len(raw) != len(raw_rows) or set(raw) != {row["id"] for row in predictions}:
        raise ValueError("Raw/canonical prediction IDs differ")
    for row in predictions:
        for field in ["raw_output", "coordinate_space", "input_size", "image_sha256", "instruction_sha256", "bbox"]:
            if raw[row["id"]].get(field) != row.get(field):
                raise ValueError("Reused canonical output differs from the original generation evidence")
        if row["coordinate_space"] != expected["coordinate_space"]:
            raise ValueError("Reused prediction uses a different coordinate protocol")
        try:
            point = parse_point(row["raw_output"], *row["input_size"])
        except json.JSONDecodeError:
            point = None
        if row["point"] != point or row["correct"] != inside(point, row["bbox"]):
            raise ValueError("Reused score differs from the frozen canonical parser")


def validate_cohorts(training, evaluation, size):
    if set(training) != {"target", "template", "intent", "osgenesis"}:
        raise ValueError("The registered four conditions are required")
    reference = training["target"]
    if any(len(rows) != size for rows in training.values()):
        raise ValueError("Training example budgets differ")
    if not evaluation or any(not rows for rows in evaluation.values()):
        raise ValueError("Nonempty evaluation endpoints are required")
    for condition in ["template", "intent"]:
        for original, variant in zip(reference, training[condition]):
            for field in ["id", "image_sha256", "point_pixels", "image_size", "bbox"]:
                if original[field] != variant[field]:
                    raise ValueError("Instruction intervention changed visual/action evidence")
    evaluation_images = {row["image_sha256"] for rows in evaluation.values() for row in rows}
    for rows in training.values():
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Duplicate training IDs")
        if evaluation_images & {row["image_sha256"] for row in rows}:
            raise ValueError("Training and evaluation share exact decoded screenshots")


def run(args):
    repository = Path(__file__).resolve().parents[1]
    plan_path = Path(args.plan).resolve()
    plan = read_json(plan_path)
    registration_path = repository / plan["registration"]
    if file_hash(registration_path) != plan["registration_sha256"]:
        raise ValueError("Experiment registration changed after matrix freezing")
    registration = read_json(registration_path)
    if set(plan["evaluation"]) != {"mobile", "internal", "desktop", "web"}:
        raise ValueError("Every registered evaluation endpoint is required")
    if (set(plan["condition_order"]) != set(plan["training"])
            or len(plan["condition_order"]) != len(plan["training"])):
        raise ValueError("Execution order must include each registered condition exactly once")
    if (registration["batch_size"] != 1 or registration["lora_alpha"] != 16
            or registration["lora_dropout"] != 0.0
            or registration["decoding"] != {"do_sample": False, "max_new_tokens": 48}):
        raise ValueError("Registration requests unsupported frozen-trainer settings")
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh matrix directory; interrupted evidence is preserved")
    training_paths = {key: (repository / value).resolve() for key, value in plan["training"].items()}
    evaluation_paths = {key: (repository / value).resolve() for key, value in plan["evaluation"].items()}
    training = {key: read_json(value) for key, value in training_paths.items()}
    evaluation = {key: read_json(value) for key, value in evaluation_paths.items()}
    if {key: len(value) for key, value in evaluation.items()} != plan["evaluation_counts"]:
        raise ValueError("Evaluation cohort sizes differ from the frozen matrix")
    validate_cohorts(training, evaluation, registration["training_examples_per_condition"])
    hashes = {"train": {key: file_hash(value) for key, value in training_paths.items()},
              "eval": {key: file_hash(value) for key, value in evaluation_paths.items()}}
    if hashes != plan["dataset_sha256"]:
        raise ValueError("Dataset manifests changed since matrix registration")
    for name, expected_hash in plan["model_files_sha256"].items():
        if Path(name).name != name or file_hash(Path(args.model) / name) != expected_hash:
            raise ValueError("Local model weights differ from the verified pinned snapshot")
    output.mkdir(parents=True)
    snapshot = output / "frozen_code" / "collect"
    snapshot.mkdir(parents=True)
    (snapshot / "__init__.py").write_text("", encoding="utf-8")
    code_hashes = {}
    for name in ["grounding_dataset.py", "grounding_experiment.py"]:
        source = repository / "collect" / name
        code_hashes[name] = file_hash(source)
        shutil.copyfile(source, snapshot / name)
    if code_hashes != plan["trainer_sha256"]:
        raise ValueError("Trainer differs from the registered source")
    frozen_training, frozen_evaluation = {}, {}
    for paths, frozen, category in [(training_paths, frozen_training, "train"),
                                    (evaluation_paths, frozen_evaluation, "eval")]:
        for key, path in paths.items():
            target = output / f"{category}_{key}.json"
            shutil.copyfile(path, target)
            frozen[key] = target
    shutil.copyfile(plan_path, output / "matrix_plan.json")
    shutil.copyfile(registration_path, output / "registration.json")
    state = {"status": "running", "plan_sha256": file_hash(plan_path),
             "orchestrator_sha256": file_hash(Path(__file__)),
             "registration_sha256": file_hash(registration_path), "dataset_sha256": hashes,
             "trainer_sha256": code_hashes, "cells": {}}
    write_json(output / "matrix_state.json", state)
    common = ["--model", str(Path(args.model).resolve()), "--model-id", registration["model_id"],
              "--revision", registration["model_revision"], "--coordinate-space", registration["coordinate_space"],
              "--max-pixels", str(registration["max_pixels"])]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join([str(Path(args.runtime).resolve()), str(snapshot.parent)])

    def execute(arguments, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", "collect.grounding_experiment", *arguments],
                           cwd=snapshot.parent, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

    def evaluate(key, adapter, seed, reuse=None):
        adapter_hash = file_hash(adapter / "adapter_model.safetensors") if adapter else None
        for split, data_path in frozen_evaluation.items():
            cell_key = f"{key}/{split}"
            state["cells"][cell_key] = {"status": "evaluating"}
            write_json(output / "matrix_state.json", state)
            prior = Path(reuse[split]).resolve() if reuse and split in reuse else None
            if prior is not None:
                evidence = plan["reuse_evidence"][str(prior)]
                if evidence["trainer_sha256"] != code_hashes:
                    raise ValueError("Reused trainer protocol differs from the frozen source")
                check_reuse(prior, evaluation[split], evidence, {
                    "model_id": registration["model_id"], "revision": registration["model_revision"],
                    "adapter": str(adapter) if adapter else None,
                    "max_pixels": registration["max_pixels"], "coordinate_space": registration["coordinate_space"],
                    "data_sha256": hashes["eval"][split]}, adapter_hash)
                location = prior
            else:
                location = output / key / split
                arguments = ["evaluate", *common, "--seed", str(seed), "--data", str(data_path), "--output", str(location)]
                if adapter is not None:
                    arguments += ["--adapter", str(adapter)]
                LOG.info("Evaluating fixed cell %s", cell_key)
                execute(arguments, output / "logs" / f"{key.replace('/', '_')}_{split}.log")
                if not check_predictions(location / "predictions.jsonl", evaluation[split]):
                    raise RuntimeError("Incomplete evaluation output")
            state["cells"][cell_key] = {"status": "completed", "location": str(location),
                "reused": prior is not None, "predictions_sha256": file_hash(location / "predictions.jsonl")}
            write_json(output / "matrix_state.json", state)

    try:
        evaluate("base", None, 42, plan.get("base_reuse"))
        for seed in registration["seeds"]:
            for condition in plan["condition_order"]:
                key = f"{condition}/seed_{seed}"
                train_root = output / key / "train"
                expected = {"status": "completed", "data_sha256": hashes["train"][condition], "seed": seed,
                    "model_id": registration["model_id"], "precision": "bfloat16", "quantization": None,
                    "steps": registration["optimizer_updates"], "accumulation": registration["gradient_accumulation"],
                    "rank": registration["lora_rank"], "learning_rate": registration["learning_rate"],
                    "batch_size": 1, "examples_seen": registration["training_examples_per_condition"],
                    "lora_alpha": 16, "lora_dropout": 0.0, "answer_only_loss": True,
                    "max_pixels": registration["max_pixels"], "coordinate_space": registration["coordinate_space"],
                    "revision": registration["model_revision"]}
                reuse = plan.get("target_reuse", {}).get(str(seed)) if condition == "target" else None
                if reuse:
                    train_root = Path(reuse["train"]).resolve()
                    if not check_completion(train_root / "completed.json", expected):
                        raise ValueError("Missing verified target checkpoint")
                else:
                    state["cells"][key] = {"status": "training"}
                    write_json(output / "matrix_state.json", state)
                    LOG.info("Training fixed cell %s", key)
                    execute(["train", *common, "--seed", str(seed), "--data", str(frozen_training[condition]),
                        "--exclude", str(frozen_evaluation["mobile"]), "--output", str(train_root),
                        "--steps", str(registration["optimizer_updates"]),
                        "--accumulation", str(registration["gradient_accumulation"]),
                        "--rank", str(registration["lora_rank"]), "--learning-rate", str(registration["learning_rate"])],
                        output / "logs" / f"{condition}_seed_{seed}_train.log")
                    if not check_completion(train_root / "completed.json", expected):
                        raise RuntimeError("Incomplete training output")
                state["cells"][key] = {"status": "trained", "train": str(train_root),
                    "adapter_sha256": file_hash(train_root / "adapter" / "adapter_model.safetensors")}
                if reuse and state["cells"][key]["adapter_sha256"] != reuse["adapter_sha256"]:
                    raise ValueError("Reused adapter changed from its registered hash")
                write_json(output / "matrix_state.json", state)
                evaluate(key, train_root / "adapter", seed, reuse.get("predictions") if reuse else None)
                state["cells"][key]["status"] = "completed"
                write_json(output / "matrix_state.json", state)
        assert_complete_matrix(state, plan["condition_order"], registration["seeds"], evaluation)
        state["status"] = "completed"
        write_json(output / "matrix_state.json", state)
    except (Exception, KeyboardInterrupt):
        state["status"] = "failed_or_interrupted"
        write_json(output / "matrix_state.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["plan", "model", "runtime", "output"]:
        parser.add_argument(f"--{name}", required=True)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
