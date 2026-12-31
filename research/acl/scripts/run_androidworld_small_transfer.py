"""Run the frozen, paired 64-click pilot with the original native-pixel trainer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from collect.androidworld_paired_grounding import MODES, SIZE, check_separation
from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import paired_statistics


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def inputs(root, public):
    summary = read(root / "report.json")
    if summary["status"] != "prepared" or summary["public_sha256"] != file_hash(public):
        raise ValueError("Unprepared split or changed regression set")
    rows = {}
    for name in (*MODES, "dev"):
        path = root / f"{name}.json"
        rows[name] = read(path)
        size = 18 if name == "dev" else SIZE
        if (file_hash(path) != summary[name + "_sha256"] or len(rows[name]) != size
                or len({r["id"] for r in rows[name]}) != size):
            raise ValueError("Split digest or distinct sample count mismatch")
    check_separation(rows["script"] + rows["model"], rows["dev"] + read(public))
    same = rows["script"] == rows["model"]
    if same != summary["same_ordered_data"]:
        raise ValueError("Unverified training equivalence")
    return ("model",) if same else ("model", "script")


def run(*, root, public, baseline, model, output, seed=42):
    modes = inputs(root, public)
    if output.exists():
        raise FileExistsError("Use a fresh pilot directory")
    output.mkdir(parents=True)
    common = ["--model", model, "--coordinate-space", "pixels", "--max-pixels", "301056"]
    datasets = {"dev": root / "dev.json", "mobile": public}

    def stage(name, *args, module="collect.grounding_experiment"):
        print(name, flush=True)
        with (output / f"{name}.log").open("xb") as stream:
            subprocess.run([sys.executable, "-B", "-m", module, *args], check=True, timeout=3600,
                           stdout=stream, stderr=subprocess.STDOUT)

    write_json(output / "binding.json", {
        "split_report": file_hash(root / "report.json"), "modes": modes, "training_seed": seed,
        "raw_public_baseline": file_hash(baseline),
        "code": {p.name: file_hash(p) for p in (
            Path(__file__), Path("collect/grounding_experiment.py"), Path("collect/grounding_dataset.py"),
            Path("collect/androidworld_paired_grounding.py"), Path("collect/audit_training_health.py"))},
    })
    stage("base_mobile", "rescore", "--data", public, "--predictions", baseline,
          "--output", output / "base_mobile")
    stage("base_dev", "evaluate", *common, "--data", datasets["dev"], "--output", output / "base_dev")
    for mode in modes:
        folder = output / mode
        stage(mode, "train", *common, "--seed", str(seed), "--data", root / f"{mode}.json", "--exclude", public,
              "--steps", "16", "--accumulation", "4", "--rank", "8", "--learning-rate", "0.0001",
              "--output", folder)
        stage(mode + "_health", "--training", f"{mode}={folder}", "--steps", "16", "--examples", "64",
              "--output", output / f"{mode}_health.json", module="collect.audit_training_health")
        if read(folder / "completed.json")["data_sha256"] != file_hash(root / f"{mode}.json"):
            raise ValueError("Training file changed")
    results = {}
    for split, data in datasets.items():
        before = lines(output / f"base_{split}" / "predictions.jsonl")
        for mode in modes:
            name = f"{mode}_{split}"
            folder = output / name
            stage(name, "evaluate", *common, "--data", data, "--adapter", output / mode / "adapter",
                  "--output", folder)
            after = lines(folder / "predictions.jsonl")
            result = paired_statistics(before, after)
            for prefix, records in (("before", before), ("after", after)):
                result[prefix + "_correct"] = sum(r["correct"] for r in records)
                result[prefix + "_invalid"] = sum(r["point"] is None for r in records)
            results[name] = result
            write_json(folder / "comparison.json", result)
            print(name, result["before_correct"], result["after_correct"], flush=True)
    write_json(output / "completed.json", {"modes": modes, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Training seed only. Evaluation stays fixed.")
    for key in ("root", "public", "baseline", "model", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
