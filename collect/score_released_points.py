"""Recompute public grounding metrics from released points without private data."""

import argparse
import json
import math
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside, parse_point
from collect.run_grounding_study import read_json


def score_cell(path, metadata):
    if file_hash(path) != metadata["release_sha256"]:
        raise ValueError("Released prediction file differs from its manifest")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != metadata["n"] or len({row["id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("Incomplete or duplicate public prediction IDs")
    parser_replayed = 0
    for row in rows:
        point, bbox = row["point"], row["bbox"]
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1 for v in bbox)
                or not (bbox[0] < bbox[2] and bbox[1] < bbox[3])):
            raise ValueError("Invalid released normalized box")
        if point is not None and (not isinstance(point, list) or len(point) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1 for v in point)):
            raise ValueError("Invalid released normalized point")
        if inside(point, bbox) != row["correct"]:
            raise ValueError("Released hit decision disagrees with point-in-box recomputation")
        if row["raw_output"] is not None:
            if row["raw_output_withheld"] or row["coordinate_space"] != "pixels":
                raise ValueError("Inconsistent public parser evidence")
            if parse_point(row["raw_output"], *row["input_size"]) != point:
                raise ValueError("Released raw coordinates disagree with canonical point")
            parser_replayed += 1
        elif not row["raw_output_withheld"]:
            raise ValueError("Missing raw response without an explicit withholding marker")
    correct = sum(row["correct"] for row in rows)
    if correct != metadata["correct"] or len(rows) - parser_replayed != metadata["withheld_raw_responses"]:
        raise ValueError("Released aggregate differs from recomputed rows")
    return {"n": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "invalid_points": sum(row["point"] is None for row in rows),
            "raw_parser_replayed": parser_replayed, "raw_parser_unavailable": len(rows) - parser_replayed,
            "release_sha256": file_hash(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Directory containing release_manifest.json and public JSONL files")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.release), Path(args.output)
    if output.exists():
        raise FileExistsError("Keep independent metric recomputations versioned")
    manifest = read_json(root / "release_manifest.json")
    names = {name: name.replace("/", "_") + ".jsonl" for name in manifest["cells"]}
    if len(set(names.values())) != len(names) or set(names.values()) != {p.name for p in root.glob("*.jsonl")}:
        raise ValueError("Public result files differ from the complete released cell set")
    result = {"scope": "Point-in-box recomputation for every released public example; only available raw coordinate responses permit parser replay",
              "release_manifest_sha256": file_hash(root / "release_manifest.json"), "scorer_sha256": file_hash(__file__),
              "cells": {name: score_cell(root / filename, manifest["cells"][name]) for name, filename in names.items()}}
    write_json(output, result)
    print(f"Recomputed {len(result['cells'])} public cells from released points without private screenshots")


if __name__ == "__main__":
    main()
