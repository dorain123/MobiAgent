"""Verify complete loss histories and finite CPU-loaded LoRA tensors."""

import argparse
import json
import math
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json


def verify_losses(records, completed, steps, examples):
    if completed["status"] != "completed" or completed["steps"] != steps or completed["examples_seen"] != examples:
        raise ValueError("Training completion does not match the expected budget")
    if len(records) != steps or [row["step"] for row in records] != list(range(1, steps + 1)):
        raise ValueError("Missing, duplicated or reordered optimizer steps")
    per_step = completed["accumulation"] * completed["batch_size"]
    if any(row["examples_seen"] != row["step"] * per_step or not math.isfinite(row["loss"]) for row in records):
        raise ValueError("Nonfinite loss or inconsistent example exposure")
    if completed["step"] != steps or completed["loss"] != records[-1]["loss"]:
        raise ValueError("Completion marker differs from its final loss record")


def audit_training(root, steps, examples):
    from safetensors.torch import load_file
    import torch

    root = Path(root)
    completed = read_json(root / "completed.json")
    records = [json.loads(line) for line in (root / "loss.jsonl").read_text(encoding="utf-8").splitlines()]
    verify_losses(records, completed, steps, examples)
    config = read_json(root / "adapter/adapter_config.json")
    if (config["r"] != completed["rank"] or config["lora_alpha"] != completed["lora_alpha"]
            or config["lora_dropout"] != completed["lora_dropout"]
            or sorted(config["target_modules"]) != sorted(completed["target_modules"])):
        raise ValueError("Saved adapter configuration differs from training metadata")
    adapter = root / "adapter/adapter_model.safetensors"
    tensors = load_file(adapter, device="cpu")
    if not tensors or any(not bool(torch.isfinite(value).all()) for value in tensors.values()):
        raise ValueError("Missing or nonfinite saved LoRA parameters")
    nonzero_b = sum(bool(torch.count_nonzero(value)) for name, value in tensors.items() if "lora_B" in name)
    if not nonzero_b:
        raise ValueError("All saved LoRA B matrices remain zero")
    parameters = sum(value.numel() for value in tensors.values())
    if parameters != completed["trainable_parameters"]:
        raise ValueError("Saved parameter count differs from the recorded training budget")
    return {"steps": steps, "examples_seen": examples, "finite_losses": True, "finite_adapter_tensors": True,
            "adapter_tensors": len(tensors), "adapter_parameters": parameters, "nonzero_lora_B_tensors": nonzero_b,
            "adapter_sha256": file_hash(adapter), "loss_sha256": file_hash(root / "loss.jsonl"),
            "completed_sha256": file_hash(root / "completed.json"), "training_data_sha256": completed["data_sha256"],
            "first_loss": records[0]["loss"], "final_loss": records[-1]["loss"],
            "note": "Finite losses and nonzero adapter updates establish training execution, not downstream utility"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="append", required=True, help="public_label=training_directory")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Keep training-health audits versioned")
    import torch

    torch.set_num_threads(2)
    result = {"scope": "CPU inspection of complete histories and saved adapters; not a new training run or efficacy claim",
              "script_sha256": file_hash(__file__), "training": {}}
    for entry in args.training:
        label, path = entry.split("=", 1)
        if label in result["training"]:
            raise ValueError("Duplicate training label")
        result["training"][label] = audit_training(path, args.steps, args.examples)
    write_json(args.output, result)
    print(f"Verified finite histories and CPU-loaded adapters for {len(result['training'])} complete models")


if __name__ == "__main__":
    main()
