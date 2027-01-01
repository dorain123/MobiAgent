"""Compare paired initial screens with each other and with the original pilot."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from collect.androidworld_order_probe import read, state, widgets
from collect.androidworld_transition_audit import _observation


def starts(root):
    progress = read(root / "progress.json")
    done = read(root / "completed.json")
    records = progress["records"]
    if (done["status"] != "all_planned_attempts_terminal"
            or not (len(records) == progress["planned"] == progress["attempted"] == done["attempts"])
            or not records or len({r["episode_id"] for r in records}) != len(records)):
        raise ValueError("Expected all planned episodes exactly once")
    result = []
    for record in records:
        eid = record["episode_id"]
        if not re.fullmatch(r"episode_[0-9]+", eid) or read(root / eid / "episode.json") != record:
            raise ValueError("Episode receipt mismatch")
        identity = {k: record[k] for k in ("episode_id", "app", "task", "parameters", "seed", "hidden_task_goal")}
        meta = record.get("initial_observation")
        if meta is None and record.get("status") == "initialization_error":
            result.append((identity, {"rgb": None, "layout": None}))
            continue
        folder = root / eid / "initial"
        evidence, _ = _observation(folder, "initial", meta)
        elements = read(folder / "initial_elements.json")
        if evidence is None or len(elements) != meta["element_count"]:
            raise ValueError("Unverified initial screen")
        result.append((identity, {"rgb": evidence[0], "layout": state(widgets(elements)) or None}))
    return result


def audit(pilot, pairs):
    roots = [pilot] + [root for pair in pairs for root in pair]
    if not pairs or len({p.resolve() for p in roots}) != len(roots):
        raise ValueError("Expected distinct paired runs")
    reference, paired = defaultdict(list), defaultdict(list)
    for identity, start in starts(pilot):
        reference[identity["app"]].append(start)
    for first, second in pairs:
        for (left, a), (right, b) in zip(starts(first), starts(second), strict=True):
            if left != right:
                raise ValueError("Starting screens from different task instances")
            paired[left["app"]].append((a, b))
    report = {}
    for app, rows in paired.items():
        if app not in reference:
            raise ValueError("Missing pilot app")
        metrics = dict(pairs=len(rows), pilot=len(reference[app]), paired_equal={}, C0={}, C3={})
        for key in ("rgb", "layout"):
            known = {r[key] for r in reference[app]} - {None}
            metrics["pilot_distinct_" + key] = len(known)
            metrics["pilot_missing_" + key] = sum(r[key] is None for r in reference[app])
            metrics["paired_equal"][key] = sum(a[key] is not None and a[key] == b[key] for a, b in rows)
            for i, mode in enumerate(("C0", "C3")):
                values = [pair[i][key] for pair in rows]
                metrics[mode]["distinct_" + key] = len(set(values) - {None})
                metrics[mode]["missing_" + key] = values.count(None)
                metrics[mode][key + "_in_pilot"] = sum(v in known for v in values)
        report[app] = metrics
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", metavar=("C0", "C3"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.pilot, args.pair)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
