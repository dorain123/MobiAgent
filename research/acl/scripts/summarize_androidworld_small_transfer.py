"""Recheck local grounding runs, then aggregate by image and fixed training seed."""

import argparse
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import MODEL_REVISION, paired_statistics
from collect.summarize_grounding_study import paired_seed_cluster_interval, summarize_endpoint, verified_predictions
from research.acl.scripts.run_androidworld_small_transfer import inputs, lines, read


def check_seeds(seeds, initial=False):
    if sorted(seeds) != ([42] if initial else [42, 43, 44]):
        raise ValueError("Expected the original seed 42 or the complete three-seed study")


def check_evaluation(info, data_hash, adapter):
    actual = Path(info["adapter"]).resolve() if info["adapter"] is not None else None
    if (actual != (adapter.resolve() if adapter is not None else None)
            or info["seed"] != 42 or info["revision"] != MODEL_REVISION or info["max_pixels"] != 301056
            or info["precision"] != "bfloat16" or info["quantization"] is not None
            or info["coordinate_space"] != "pixels" or info["data_sha256"] != data_hash):
        raise ValueError("Wrong evaluation model, protocol or split")


def check_rescore(raw, rescored):
    for original, row in zip(raw, rescored, strict=True):
        if dict(original, point=row["point"], correct=row["correct"]) != row:
            raise ValueError("Rescoring modified raw predictions")


def summarize(root, public, runs, baseline, initial=False):
    modes = inputs(root, public)
    check_evaluation(read(baseline.parent / "summary.json"), file_hash(public), None)
    base_hash = file_hash(baseline)
    raw = lines(baseline)
    seeds = {}
    for folder in runs:
        binding = read(folder / "binding.json")
        if (binding["split_report"] != file_hash(root / "report.json") or binding["raw_public_baseline"] != base_hash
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
                    or done["revision"] != MODEL_REVISION or done["coordinate_space"] != "pixels"
                    or done["rank"] != 8 or done["learning_rate"] != 0.0001 or done["max_pixels"] != 301056
                    or done["precision"] != "bfloat16" or done["quantization"] is not None
                    or done["steps"] != 16 or done["examples_seen"] != 64 or not audit["finite_losses"]
                    or not audit["finite_adapter_tensors"] or audit["nonzero_lora_B_tensors"] < 1
                    or audit["adapter_sha256"] != file_hash(folder / mode / "adapter/adapter_model.safetensors")
                    or audit["completed_sha256"] != file_hash(folder / mode / "completed.json")
                    or audit["loss_sha256"] != file_hash(folder / mode / "loss.jsonl")):
                raise ValueError("Training history mismatch")
        seeds[seed] = folder
    check_seeds(seeds, initial)
    result = {"training_seeds": sorted(seeds)}
    for split, source in (("dev", root / "dev.json"), ("mobile", public)):
        data = read(source)
        by_mode = {mode: {} for mode in modes}
        base = None
        paired = {}
        for seed, folder in seeds.items():
            for mode in ("base", *modes):
                stem = folder / f"{mode}_{split}"
                info = read(stem / "summary.json")
                rows = verified_predictions(stem / "predictions.jsonl", data)
                if (info["count"] != len(rows) or info["correct"] != sum(r["correct"] for r in rows)
                        or info["invalid_predictions"] != sum(r["point"] is None for r in rows)):
                    raise ValueError("Evaluation counts disagree with re-parsed predictions")
                if mode == "base" and split == "mobile":
                    if info["raw_predictions_sha256"] != base_hash or info["data_sha256"] != file_hash(source):
                        raise ValueError("Wrong public baseline")
                    check_rescore(raw, rows)
                else:
                    check_evaluation(info, file_hash(source), None if mode == "base" else folder / mode / "adapter")
                if mode == "base":
                    if base is not None and base != rows:
                        raise ValueError("Base predictions changed")
                    base = rows
                else:
                    counts = read(folder / "completed.json")["results"][stem.name]
                    if counts["after_correct"] != info["correct"] or counts["after_invalid"] != info["invalid_predictions"]:
                        raise ValueError("Run completion record disagrees with evaluation")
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
    for name in ("root", "public", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--initial", action="store_true", help="Report only the original seed-42 run")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh result path")
    write_json(args.output, summarize(args.root, args.public, args.runs, args.baseline, args.initial))
