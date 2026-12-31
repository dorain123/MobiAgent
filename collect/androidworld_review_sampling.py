"""Offline, equal-budget coverage comparison over verified AndroidWorld device clicks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from collect.androidworld_transition_audit import _transition


BATCHES = ("pilot_004", "pilot_profile_001", "pilot_native_001", "pilot_point_001")


def click_target(elements, x, y):
    hits = []
    for node in elements:
        box = node.get("bbox_pixels")
        if not box or node.get("is_visible") is False or node.get("is_enabled") is False:
            continue
        if not any(node.get(k) for k in ("is_clickable", "is_editable", "is_long_clickable")):
            continue
        if box["x_min"] <= x < box["x_max"] and box["y_min"] <= y < box["y_max"]:
            hits.append(node)
    if len(hits) != 1:
        return None, "ambiguous" if hits else "unmatched"
    node = hits[0]
    return node.get("resource_id") or None, (node.get("class_name"), node.get("is_editable"), node.get("is_checkable"))


def post_state(elements):
    return frozenset((node["resource_id"], bool(node.get("is_selected")), bool(node.get("is_checked")),
                      bool(node.get("is_focused"))) for node in elements
                     if node.get("resource_id") and node.get("is_visible") is not False) or None


def load_batch(root):
    counts = Counter()
    rows = []
    for episode in sorted(root.glob("*/episode.json")):
        summary = json.loads(episode.read_bytes())
        counts["episodes"] += 1
        counts["collector_not_returned"] += summary["status"] != "collector_returned"
        counts["oracle_success"] += summary["oracle_success"] == 1
        counts["oracle_missing"] += summary["oracle_success"] is None
        folders = sorted((episode.parent / "observed_actions").glob("action_*"))
        if len(folders) != summary["observed_action_records"]:
            raise ValueError("Episode action count mismatch")
        coords = Counter()
        seen = set()
        for folder in folders:
            status, key = _transition(folder, int(folder.name.removeprefix("action_")))
            counts[status] += 1
            if key is None:
                continue
            before, serialized, after = key
            action = json.loads(serialized)
            if action["action_type"] != "click":
                counts["non_click"] += 1
                continue
            counts["clicks"] += 1
            counts["episode_repeat"] += key in seen
            seen.add(key)
            x, y = action["x"], action["y"]
            coords[x, y] += 1
            target, control = click_target(json.loads((folder / "before_elements.json").read_bytes()), x, y)
            state = post_state(json.loads((folder / "after_elements.json").read_bytes()))
            if not target:
                counts[control if isinstance(control, str) else "no_resource_id"] += 1
            rows.append({"transition": (before, after), "control": control, "state": state,
                         "target": target, "unchanged": before == after})
        counts["episodes_without_click"] += not coords
        for step in (episode.parent / "steps").glob("step_*/actions.json"):
            for action in json.loads(step.read_bytes())["actions"]:
                if action["type"] == "click":
                    count = coords[action["position_x"], action["position_y"]]
                    counts["step_xy_none" if not count else "step_xy_single" if count == 1 else "step_xy_many"] += 1
    if not counts["episodes"]:
        raise ValueError("Missing historical episodes")
    return rows, dict(counts)


def ordering(pool, method, seed):
    rng = random.Random(seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    if method == "uniform":
        return shuffled
    buckets = defaultdict(list)
    for row in shuffled:
        buckets[row[method]].append(row)
    groups = list(buckets.values())
    rng.shuffle(groups)
    if method == "control":
        groups.sort(key=len)
    result = []
    while groups:
        result.extend(group.pop() for group in groups)
        groups = [group for group in groups if group]
    return result


def metrics(rows):
    return {"targets": len({r["target"] for r in rows} - {None}),
            "states": len({r["state"] for r in rows} - {None}),
            "unresolved": sum(r["target"] is None for r in rows),
            "unchanged": sum(r["unchanged"] for r in rows)}


def compare(pool, seeds=500):
    result = {"size": len(pool), "full": metrics(pool),
              "groups": {k: len({r[k] for r in pool}) for k in ("transition", "control")}}
    for budget in (4, 8, 16, 32):
        if budget > len(pool):
            continue
        methods = {}
        for method in ("uniform", "transition", "control"):
            trials = [metrics(ordering(pool, method, seed)[:budget]) for seed in range(seeds)]
            summary = {}
            for metric in trials[0]:
                values = sorted(t[metric] for t in trials)
                summary[metric] = [round(mean(values), 3), values[seeds // 10], values[9 * seeds // 10]]
            methods[method] = summary
        result[str(budget)] = methods
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pools, counts = [], {}
    for name in BATCHES:
        rows, counts[name] = load_batch(args.root / name)
        pools.append(rows)
    all_rows = [row for pool in pools for row in pool]
    report = {"batches": counts, "seeds": "0..499", "summary_order": ["mean", "p10", "p90"],
              "all": compare(all_rows), "baseline": compare(pools[0]),
              "followups": compare(all_rows[len(pools[0]):]),
              "resolved": compare([r for r in all_rows if r["target"] is not None])}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"batches": counts, "full": report["all"]["full"]}))


if __name__ == "__main__":
    main()
