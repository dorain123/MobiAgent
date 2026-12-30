"""Recompute controlled probe decisions from released raw observations on CPU."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "auto_explore/src"))
sys.path.insert(0, str(REPOSITORY))

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json


def load_frozen(path, expected, name):
    if file_hash(path) != expected:
        raise ValueError("Frozen verifier source differs from its registered hash")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(root, modules, original):
    provenance, summary = read_json(root / "provenance.json"), read_json(root / "summary.json")
    plan = provenance["plan"]
    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(variant, condition) for variant in plan["content_variants"] for condition in plan["conditions"]}
    observed = [(row["variant"], row["condition"]) for row in rows]
    if set(observed) != expected or len(observed) != len(expected) or summary["status"] != "completed":
        raise ValueError("Probe is incomplete or contains duplicate case identities")
    counts = {name: Counter(false_accepts=0, false_rejects=0) for name in modules}
    for row in rows:
        parent = root / f"variant_{row['variant']}/parent"
        candidate = root / f"variant_{row['variant']}/{row['condition']}"
        truth = read_json(parent / "oracle.json") == read_json(candidate / "oracle.json")
        if truth != row["oracle_equal"] or truth != (row["condition"] in plan["positive_conditions"]):
            raise ValueError("Stored pair label disagrees with the separate private-state projection")
        before = (parent / "hierarchy.xml").read_text(encoding="utf-8")
        after = (candidate / "hierarchy.xml").read_text(encoding="utf-8")
        _, structure, dhash = original.compute_fingerprints(before, str(parent / "screen.png"), concurrent_mode=False)
        for name, module in modules.items():
            accepted = (module._simple_verify(before, after) if name == "current_simple" else
                module._relaxed_verify(before, structure, dhash, after, str(candidate / "screen.png"), concurrent_mode=False))
            if accepted != row[name]:
                raise ValueError(f"Frozen verifier replay differs for case {row['variant']}/{row['condition']}")
            counts[name]["false_accepts"] += int(accepted and not truth)
            counts[name]["false_rejects"] += int(not accepted and truth)
    for name, count in counts.items():
        for field, value in count.items():
            if summary["verifiers"][name][field] != value:
                raise ValueError("Reported summary differs from per-pair replay")
    return {"pairs": len(rows), "decisions_replayed_exactly": True, "counts": counts,
            "scope": "Controlled observation equivalence, not task success or a sampled application population"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="Completed probe_v1 directory")
    parser.add_argument("--controls", required=True, help="Completed probe_v2 directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Keep replay audits versioned")
    first, second = Path(args.original), Path(args.controls)
    old = load_frozen(first / "frozen_code/fingerprints.py",
                      read_json(first / "provenance.json")["source_sha256"]["fingerprints.py"], "baseline_probe")
    current = load_frozen(second / "frozen_code/fingerprints.py",
                          read_json(second / "provenance.json")["after_source_sha256"], "control_probe")
    report = {"original": replay(first, {"current_simple": old, "current_relaxed": old}, old),
              "controls": replay(second, {"before_control_guard": old, "after_control_guard": current}, old)}
    write_json(args.output, report)
    print("Replayed all 72 controlled pairs and both sets of frozen verifier decisions")


if __name__ == "__main__":
    main()
