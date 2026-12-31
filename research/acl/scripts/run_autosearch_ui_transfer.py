"""Evaluate the source-matched XML screen with the existing pixel-coordinate trainer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from collect.autosearch_ui_pairs import ARMS, verify_pairs
from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import MODEL_REVISION, paired_statistics
from collect.summarize_grounding_study import paired_seed_cluster_interval, summarize_endpoint, verified_predictions


SEEDS = (42, 43, 44)
ENDPOINTS = {
    "internal": ("autosearch_native_data/validation.json", "base_native_internal", 64),
    "mobile": ("screenspot_mobile_full/test.json", "base_native_scored", 501),
}


def read(path):
    return json.loads(path.read_bytes())


def inputs(root, data):
    excluded = read(data / "autosearch_native_data/train.json")
    endpoints, reference = {}, {}
    for name, (filename, base, size) in ENDPOINTS.items():
        path, baseline = data / filename, data / base / "predictions.jsonl"
        rows = read(path)
        if len(rows) != size or read(baseline.parent / "summary.json")["data_sha256"] != file_hash(path):
            raise ValueError("Wrong baseline or evaluation cohort")
        reference[name] = verified_predictions(baseline, rows)
        excluded.extend(rows)
        endpoints[name] = dict(data_sha256=file_hash(path), base_sha256=file_hash(baseline))
    pairs = verify_pairs(root, excluded)
    if pairs["shared_id"] == 512:
        raise ValueError("The two training cohorts are identical")
    identity = dict(endpoints=endpoints, pairs_sha256=file_hash(root / "pairs.json"),
                    trainer_sha256=file_hash(Path("collect/grounding_experiment.py")),
                    dataset_sha256=file_hash(Path("collect/grounding_dataset.py")))
    return identity, reference


def run(root, data, output, model, seed):
    identity, _ = inputs(root, data)
    output.mkdir(parents=True)
    write_json(output / "binding.json", dict(identity=identity, training_seed=seed, code_sha256=file_hash(__file__)))
    common = ["--model", model, "--coordinate-space", "pixels", "--max-pixels", "301056"]

    def stage(name, *args, module="collect.grounding_experiment"):
        print(seed, name, flush=True)
        with (output / f"{name}.log").open("xb") as stream:
            subprocess.run([sys.executable, "-B", "-m", module, *args], check=True, timeout=5400,
                           stdout=stream, stderr=subprocess.STDOUT)

    hashes = {}
    for arm in ARMS:
        folder = output / arm
        stage(arm, "train", *common, "--seed", str(seed), "--data", root / f"{arm}.json",
              "--exclude", data / ENDPOINTS["mobile"][0], "--steps", "128", "--accumulation", "4",
              "--rank", "8", "--learning-rate", "0.0001", "--output", folder)
        stage(arm + "_health", "--training", f"{arm}={folder}", "--output", output / f"{arm}_health.json",
              module="collect.audit_training_health")
        for name, (filename, _, _) in ENDPOINTS.items():
            target = f"{arm}_{name}"
            stage(target, "evaluate", *common, "--seed", "42", "--adapter", folder / "adapter",
                  "--data", data / filename, "--output", output / target)
            hashes[target] = file_hash(output / target / "predictions.jsonl")
    write_json(output / "completed.json", dict(predictions_sha256=hashes, binding_sha256=file_hash(output / "binding.json")))


def summarize(root, data, runs):
    identity, reference = inputs(root, data)
    predictions = {name: {arm: {} for arm in ARMS} for name in ENDPOINTS}
    seen = set()
    for folder in runs:
        binding = read(folder / "binding.json")
        complete = read(folder / "completed.json")
        seed = binding["training_seed"]
        if (seed in seen or seed not in SEEDS or binding["identity"] != identity
                or complete["binding_sha256"] != file_hash(folder / "binding.json")):
            raise ValueError("Duplicate seed or changed study identity")
        seen.add(seed)
        for arm in ARMS:
            train = folder / arm
            done = read(train / "completed.json")
            audit = read(folder / f"{arm}_health.json")["training"][arm]
            if (done["data_sha256"] != file_hash(root / f"{arm}.json") or done["seed"] != seed
                    or done["revision"] != MODEL_REVISION or done["coordinate_space"] != "pixels"
                    or done["steps"] != 128 or done["examples_seen"] != 512 or done["rank"] != 8
                    or done["learning_rate"] != 0.0001 or done["max_pixels"] != 301056
                    or not audit["finite_losses"] or not audit["finite_adapter_tensors"]
                    or audit["nonzero_lora_B_tensors"] < 1 or audit["completed_sha256"] != file_hash(train / "completed.json")
                    or audit["loss_sha256"] != file_hash(train / "loss.jsonl")
                    or audit["adapter_sha256"] != file_hash(train / "adapter/adapter_model.safetensors")):
                raise ValueError("Unverified training history")
            for name, (filename, _, _) in ENDPOINTS.items():
                target = f"{arm}_{name}"
                path = folder / target / "predictions.jsonl"
                info = read(path.parent / "summary.json")
                if (info["seed"] != 42 or info["data_sha256"] != identity["endpoints"][name]["data_sha256"]
                        or info["revision"] != MODEL_REVISION or info["max_pixels"] != 301056
                        or Path(info["adapter"]).resolve() != (train / "adapter").resolve()
                        or file_hash(path) != complete["predictions_sha256"][target]):
                    raise ValueError("Evaluation identity mismatch")
                predictions[name][arm][seed] = verified_predictions(path, read(data / filename))
    if seen != set(SEEDS):
        raise ValueError("Expected all three training seeds")
    result = dict(training_seeds=sorted(seen))
    for name, values in predictions.items():
        result[name] = {arm: summarize_endpoint(reference[name], rows) for arm, rows in values.items()}
        left, right = (values[a] for a in ARMS)
        result[name]["mean_filtered_minus_unfiltered"] = paired_seed_cluster_interval(left, right)
        result[name]["paired_filtered_minus_unfiltered"] = {
            str(seed): paired_statistics(left[seed], right[seed]) for seed in SEEDS}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "data", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument("--summarize", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Keep original evidence")
    if args.model:
        if args.seed is None:
            parser.error("Supply --seed to train both arms")
        run(args.root, args.data, args.output, args.model, args.seed)
    else:
        write_json(args.output, summarize(args.root, args.data, args.summarize))
