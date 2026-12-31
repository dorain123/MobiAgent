"""Recheck local grounding runs, then aggregate by image and fixed training seed."""

import argparse
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import paired_statistics
from collect.summarize_grounding_study import paired_seed_cluster_interval, summarize_endpoint, verified_predictions
from research.acl.scripts.run_androidworld_small_transfer import inputs, read


def summarize(root, public, runs):
    modes = inputs(root, public)
    seeds = {}
    for folder in runs:
        binding = read(folder / "binding.json")
        if (binding["split_report"] != file_hash(root / "report.json")
                or tuple(read(folder / "completed.json")["modes"]) != modes):
            raise ValueError("Wrong training cohort or incomplete run")
        # The original seed-42 wrapper did not include a seed in the run binding.
        seed = binding.get("training_seed", 42)
        if seed in seeds:
            raise ValueError("Duplicate training seed")
        for mode in modes:
            done = read(folder / mode / "completed.json")
            audit = read(folder / f"{mode}_health.json")["training"][mode]
            if (done["seed"] != seed or done["data_sha256"] != file_hash(root / f"{mode}.json")
                    or done["steps"] != 16 or done["examples_seen"] != 64 or not audit["finite_losses"]
                    or not audit["finite_adapter_tensors"] or audit["nonzero_lora_B_tensors"] < 1
                    or audit["adapter_sha256"] != file_hash(folder / mode / "adapter/adapter_model.safetensors")
                    or audit["completed_sha256"] != file_hash(folder / mode / "completed.json")
                    or audit["loss_sha256"] != file_hash(folder / mode / "loss.jsonl")):
                raise ValueError("Training history mismatch")
        seeds[seed] = folder
    result = {"training_seeds": sorted(seeds)}
    for split, source in (("dev", root / "dev.json"), ("mobile", public)):
        data = read(source)
        by_mode = {mode: {} for mode in modes}
        base = None
        paired = {}
        for seed, folder in seeds.items():
            for mode in ("base", *modes):
                stem = folder / f"{mode}_{split}"
                if read(stem / "summary.json")["data_sha256"] != file_hash(source):
                    raise ValueError("Evaluation split changed")
                rows = verified_predictions(stem / "predictions.jsonl", data)
                if mode == "base":
                    if base is not None and base != rows:
                        raise ValueError("Base predictions changed")
                    base = rows
                else:
                    by_mode[mode][seed] = rows
            if len(modes) == 2:
                paired[seed] = paired_statistics(by_mode["script"][seed], by_mode["model"][seed])
        result[split] = {mode: summarize_endpoint(base, rows) for mode, rows in by_mode.items()}
        result[split]["paired_model_minus_script"] = paired
        if len(modes) == 2:
            result[split]["mean_model_minus_script"] = paired_seed_cluster_interval(
                by_mode["script"], by_mode["model"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh result path")
    write_json(args.output, summarize(args.root, args.public, args.runs))
