"""Inventory retained run-loop timers without calling them total GPU or energy use."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read_record(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def inventory(roots):
    resolved = [Path(root).resolve() for root in roots]
    if len({root.name for root in resolved}) != len(resolved):
        raise ValueError("Use distinct scope names")
    if any(first == second or first in second.parents or second in first.parents
           for index, first in enumerate(resolved) for second in resolved[index + 1:]):
        raise ValueError("Overlapping scopes would double-count reused runs")
    records, untimed, rescoring = [], [], []
    for root in resolved:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("*.json")):
            relative = path.relative_to(root)
            if {"assets", "runtime", "__pycache__", "frozen_code"}.intersection(relative.parts):
                continue
            if path.name not in {"completed.json", "summary.json", "config.json"}:
                continue
            item, digest = read_record(path)
            label = f"{root.name}/{relative.as_posix()}"
            if path.name == "config.json":
                if "steps" in item and "rank" in item and not path.with_name("completed.json").exists():
                    untimed.append({"source": label, "kind": "incomplete_training", "sha256": digest})
                continue
            if path.name == "summary.json" and "raw_predictions_sha256" in item and "elapsed_seconds" not in item:
                rescoring.append({"source": label, "sha256": digest})
                continue
            if "model_id" not in item:
                continue
            if "elapsed_seconds" not in item:
                untimed.append({"source": label, "kind": "missing_elapsed_timer", "sha256": digest})
                continue
            seconds = item["elapsed_seconds"]
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Invalid elapsed timer: {label}")
            kind = "training_loop" if path.name == "completed.json" else "generation_loop"
            if kind == "training_loop" and item.get("status") != "completed":
                raise ValueError(f"Non-complete training marker: {label}")
            records.append({"source": label, "sha256": digest, "kind": kind,
                            "coordinate_space": item.get("coordinate_space", "unspecified"),
                            "model_id": item["model_id"], "elapsed_seconds": seconds})
        for path in sorted(root.rglob("predictions.jsonl")):
            relative = path.relative_to(root)
            if {"assets", "runtime", "__pycache__", "frozen_code"}.intersection(relative.parts):
                continue
            if not path.with_name("summary.json").exists():
                untimed.append({"source": f"{root.name}/{relative.as_posix()}", "kind": "generation_without_summary"})
    totals = {kind: sum(row["elapsed_seconds"] for row in records if row["kind"] == kind)
              for kind in ["training_loop", "generation_loop"]}
    return {"status": "recorded_loop_inventory_not_total_project_compute", "scopes": [root.name for root in resolved],
            "records": records, "timed_run_counts": dict(Counter(row["kind"] for row in records)),
            "recorded_seconds": totals, "recorded_loop_hours": sum(totals.values()) / 3600,
            "untimed_or_incomplete": untimed, "cpu_rescoring_summaries_not_counted_as_new_generation": rescoring,
            "limitations": [
                "Includes all retained completed timer records within the explicit scopes, including coordinate-debug runs; no score-based selection.",
                "Reused results are read from their original physical run directories, not counted again from study-state references. Distinct runs are not deduplicated merely for identical outputs.",
                "Training timers start after model/optimizer setup and end before adapter serialization. Generation timers exclude model loading. Neither is complete process or GPU-reservation wall time.",
                "Missing summaries, partial/failed starts, environment setup, downloads, collection, CPU analyses and waits have no complete budget here. Empty or unretained failed starts may not be discoverable.",
                "This is a timestamp-free snapshot of recorded timers, not a complete project budget, energy measurement, carbon estimate or speed benchmark."
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Preserve previous compute inventories")
    report = inventory(args.roots)
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"timed_run_counts": report["timed_run_counts"], "recorded_loop_hours": report["recorded_loop_hours"],
                      "untimed_or_incomplete": len(report["untimed_or_incomplete"])}))


if __name__ == "__main__":
    main()
