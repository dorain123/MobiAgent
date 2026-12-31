"""Offline, aggregate-only comparison of saved steps, physical clicks and model boxes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from collect.androidworld_blind_review import collect_cases, score
from collect.androidworld_grounding import single_step_samples
from collect.androidworld_order_probe import jpeg, read
from collect.androidworld_transition_audit import _transition
from collect.grounding_dataset import file_hash


def geometry(elements, point, size):
    x, y = point
    interactive = clickable = selected = 0
    for element in elements:
        box = element.get("bbox_pixels")
        if not box or element.get("is_visible") is not True or element.get("is_enabled") is not True:
            continue
        if not (0 <= box["x_min"] <= x < box["x_max"] <= size[0]
                and 0 <= box["y_min"] <= y < box["y_max"] <= size[1]):
            continue
        selected += int(element.get("is_selected") is True)
        clickable += int(element.get("is_clickable") is True)
        interactive += int(any(element.get(k) is True for k in ("is_clickable", "is_editable", "is_long_clickable")))
    return clickable, interactive, selected


def physical_index(episode, counts):
    index = defaultdict(dict)
    for folder in sorted((episode / "observed_actions").glob("action_*")):
        event = read(folder / "action.json")
        action = event["action"]
        if event["status"] != "executed" or action["action_type"] != "click":
            continue
        counts["executed_clicks"] += 1
        _, verified = _transition(folder, int(folder.name.removeprefix("action_")))
        if verified is None:
            raise ValueError("Unverified click could affect uniqueness")
        point = (action["x"], action["y"])
        elements = read(folder / "before_elements.json")
        key = (point, jpeg(folder / "before.png"))
        index[key][(episode.name, event["index"])] = geometry(elements, point, event["before"]["image_size"])
    return index


def classify(matches, navigation, counts):
    counts["total"] += 1
    if len(matches) != 1:
        counts["multiple_actions" if matches else "no_action"] += 1
        return False
    counts["unique_action"] += 1
    clickable, interactive, selected = next(iter(matches.values()))
    counts["clickable"] += int(clickable > 0)
    counts["interactive"] += int(interactive > 0)
    counts["one_interactive_node"] += int(interactive == 1)
    counts["multiple_interactive_nodes"] += int(interactive > 1)
    counts["no_interactive_node"] += int(interactive == 0)
    counts["selected_navigation"] += int(navigation and selected > 0)
    counts["selected_navigation_interactive"] += int(navigation and selected > 0 and interactive > 0)
    return interactive > 0


def audit_batch(batch, episodes, cases, details):
    steps, unique, joint = Counter(), Counter(), Counter()
    by_id = defaultdict(dict)
    occurrence = defaultdict(list)
    sources = defaultdict(set)
    for name in episodes:
        episode = batch / name
        index = physical_index(episode, steps)
        for step in sorted((episode / "steps").glob("step_*")):
            steps["folders"] += 1
            if not (step / "actions.json").exists() or not (step / "react.json").exists():
                steps["missing_json"] += 1
                continue
            rows = single_step_samples(step, name, steps)
            if not rows:
                continue
            row = rows[0]
            cid = row["id"]
            case = cases[cid]
            if any(row[k] != case[k] for k in ("image_sha256", "point_pixels", "instruction", "image_size")):
                raise ValueError("Exported case differs from saved step")
            point = tuple(row["point_pixels"])
            matches = index.get((point, Path(row["image"]).read_bytes()), {})
            if not matches and any(key[0] == point for key in index):
                steps["point_only"] += 1
            hit = classify(matches, details[cid]["navigation"], steps)
            by_id[cid].update(matches)
            occurrence[cid].append(hit)
            sources[cid].add(name)
    if by_id.keys() != cases.keys() or any(sources[k] != set(v["origins"][0]["episodes"]) for k, v in cases.items()):
        raise ValueError("Incomplete saved-step coverage of exported candidates")
    for cid, matches in by_id.items():
        detail = details[cid]
        device = classify(matches, detail["navigation"], unique)
        unique["repeated_steps"] += int(len(occurrence[cid]) > 1)
        unique["any_step_unique_interactive"] += int(any(occurrence[cid]))
        unique["all_steps_unique_interactive"] += int(all(occurrence[cid]))
        model = detail["result"] == "pass"
        joint[f"device_{int(device)}_model_{int(model)}"] += 1
        joint["model_unknown"] += int(detail["result"] == "unknown")
        if model:
            category = "unique" if len(matches) == 1 else ("multiple" if matches else "none")
            joint[f"model_pass_action_{category}"] += 1
    return {"steps": steps, "unique_ids": unique, "cross": joint}


def probe(pilot, review):
    groups = []
    for suffix in ("004", "profile_001", "point_001", "native_001"):
        batch = pilot / f"pilot_{suffix}"
        export = pilot / ("quality_004_v1" if suffix == "004" else f"quality_{suffix}")
        groups.append((batch.name, batch, export))
    return probe_batches(groups, review)


def probe_batches(groups, review):
    results = score(review, review / "model_A.csv", review / "model_B.csv")
    key = read(review / "private/key.json")
    totals = {name: Counter() for name in ("steps", "unique_ids", "cross")}
    batches = {}
    ids, seen = set(), set()
    expected = {b["input"]: b["candidates"] for b in key["batches"]}
    for name, batch, export in groups:
        cases, (binding,) = collect_cases([(name, Path(export))])
        batch = Path(batch)
        if binding["input"] != file_hash(batch / "input_binding.json"):
            raise ValueError("Batch does not match candidate export")
        if (name in batches or binding["input"] in seen
                or expected.get(binding["input"]) != binding["candidates"]):
            raise ValueError("Repeated batch or unbound review packet")
        seen.add(binding["input"])
        for cid, case in cases.items():
            if any(case[k] != key["cases"][cid][k] for k in ("image_sha256", "point_pixels", "instruction", "image_size")):
                raise ValueError("Model packet differs from candidate export")
        ids.update(cases)
        report = audit_batch(batch, binding["episodes"], cases, results["details"])
        batches[name] = report
        for k, counts in report.items():
            totals[k].update(counts)
    if ids != results["details"].keys() or seen != expected.keys():
        raise ValueError("Unexpected review case set")
    return {"batches": batches, "totals": totals, "model_only": True, "reviewed_ids": len(ids),
            "scope": "Totals count candidate IDs once per source batch. A shared ID has one pair of model ratings."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot", type=Path)
    source.add_argument("--batch", nargs=3, action="append", metavar=("NAME", "EPISODES", "QUALITY"))
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = probe_batches(args.batch, args.review) if args.batch else probe(args.pilot, args.review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()
