"""Measure actual processor token budgets without loading a model or using the GPU."""

import argparse
import importlib.metadata
import logging
from pathlib import Path
import statistics
import sys

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import make_inputs
from collect.run_grounding_study import logical_cohort_hash, read_json

LOG = logging.getLogger(__name__)


def describe(values):
    ordered = sorted(values)
    return {"sum": sum(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "minimum": min(values), "maximum": max(values), "p95": ordered[int((len(values) - 1) * 0.95)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", action="append", required=True, help="condition=manifest.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Keep token audits versioned")
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True,
        min_pixels=64 * 28 * 28, max_pixels=384 * 28 * 28)
    report = {"scope": "Actual CPU processor input and answer tokens; not FLOPs or wall-clock matching",
              "script_sha256": file_hash(Path(__file__)), "conditions": {},
              "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "Pillow"]}}
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    for entry in args.data:
        name, path = entry.split("=", 1)
        if name in report["conditions"]:
            raise ValueError("Duplicate condition name")
        rows = read_json(path)
        before = file_hash(path)
        lengths, answers, images = [], [], []
        for index, row in enumerate(rows, 1):
            inputs = make_inputs(processor, row, training=True, coordinate_space="pixels")
            lengths.append(inputs["input_ids"].shape[1])
            answers.append(int((inputs["labels"] != -100).sum()))
            grid = inputs["image_grid_thw"][0].tolist()
            images.append(grid[0] * grid[1] * grid[2] // 4)
            if index % 128 == 0:
                LOG.info("Audited token budgets for %s: %d/%d", name, index, len(rows))
        if file_hash(path) != before:
            raise ValueError("Dataset changed during the CPU audit")
        report["conditions"][name] = {"n": len(rows), "data_sha256": before,
            "logical_cohort_sha256": logical_cohort_hash(rows), "total_sequence_tokens": describe(lengths),
            "answer_tokens": describe(answers), "image_tokens": describe(images),
            "instruction_characters": describe([len(row["instruction"]) for row in rows]),
            "instructions_with_cjk": sum(any("\u4e00" <= character <= "\u9fff" for character in row["instruction"]) for row in rows)}
    write_json(output, report)


if __name__ == "__main__":
    main()
