"""Read-only post-filter frontier, decision and physical-action audit."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from collect import androidworld_contracts as local
from collect.androidworld_frontier import _digest
from collect.androidworld_trial_audit import _check, _frame, _read
from collect.androidworld_ui_rules import check_ui_action
from collect.grounding_dataset import file_hash


def _files(folder, name, suffix=".json"):
    paths = sorted(folder.glob(f"{name}_*"))
    for i, path in enumerate(paths, 1):
        _check(path.name == f"{name}_{i:04d}{suffix}", "Unexpected gap in evidence")
        yield i, path


def _hash(value):
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid evidence hash")


def _frontiers(root, app, budget, counts):
    seen, frontiers = set(), {}
    previous = 0
    for i, path in _files(root / "frontiers", "frontier"):
        row = _read(path)
        offset, items = row["offset"], row["candidates"]
        _check(row["id"] == i and row["app"] == app and row["created_unix_ns"] >= previous
               and row["depth"] == len(row["prefix"]) < budget["depth"]
               and 0 <= offset < budget["breadth"] and offset + len(items) <= budget["breadth"]
               and row["stage"] == ("initial" if not offset else "regenerate")
               and row["previous_frontier_states"] == sorted(seen), "Invalid frontier context")
        previous = row["created_unix_ns"]
        for value in (row["hierarchy_sha256"], row["screenshot_sha256"]):
            _hash(value)
        if row["state_sha256"] is not None:
            _hash(row["state_sha256"])
            seen.add(row["state_sha256"])
        for prefix in row["prefix"]:
            _hash(prefix["task_sha256"])
        controls = set()
        for position, item in enumerate(items, offset + 1):
            _check(item["position"] == position, "Invalid candidate position")
            _hash(item["task_sha256"])
            _hash(item["profile_goal_sha256"])
            if item["control_sha256"] is not None:
                _hash(item["control_sha256"])
                controls.add(item["control_sha256"])
        counts["frontiers"] += 1
        counts["empty_frontiers"] += not items
        counts["candidates"] += len(items)
        counts["two_or_more_candidates"] += len(items) >= 2
        counts["two_or_more_distinct_controls"] += len(controls) >= 2
        frontiers[i] = row, file_hash(path)
    return frontiers


def _decisions(root, app, frontiers, counts):
    decisions, selected = {}, set()
    previous = 0
    for i, path in _files(root / "decisions", "decision"):
        d = _read(path)
        ref = d.get("frontier")
        _check(ref and type(ref["id"]) is int and ref["id"] in frontiers, "Missing decision frontier")
        row, sha = frontiers[ref["id"]]
        position = ref["position"]
        _check(type(position) is int, "Invalid selected position")
        index = position - row["offset"] - 1
        _check(0 <= index < len(row["candidates"]) and ref["sha256"] == sha
               and d["app"] == app and d["id"] == i and d["checker"] is None
               and d["created_unix_ns"] >= max(previous, row["created_unix_ns"])
               and row["candidates"][index]["task_sha256"] == _digest(d["intent"])
               and [p["task_sha256"] for p in row["prefix"][-10:]] == [_digest(t) for t in d["history"]],
               "Invalid decision binding, timing or history")
        previous = d["created_unix_ns"]
        decisions[i] = d
        selected.add((ref["id"], position))
        counts["decisions"] += 1
        counts["decisions_supported_intent"] += local.target_for_intent(app, d["intent"]) is not None
    counts["frontiers_without_decision"] += len(frontiers) - len({fid for fid, _ in selected})
    counts["repeated_selections"] += len(decisions) - len(selected)
    counts["selected_positions"] += len(selected)
    return decisions


def _click(app, point, before, after, decision, counts, effects, matched):
    counts["clicks"] += 1
    label = local.label_at(app, before, *point)
    if label in local.CHECKS[app]:
        effect = local.classify(app, label, before, after)
        effects[effect] += 1
        counts["clicks_supported_control"] += 1
    else:
        effects["unsupported_or_ambiguous_control"] += 1
    if decision is None:
        counts["clicks_without_decision"] += 1
        return
    counts["bound_clicks"] += 1
    target = local.target_for_intent(app, decision["intent"])
    if target is None:
        counts["unsupported_intent_clicks"] += 1
    elif target != label:
        counts["intent_mismatch_or_ambiguous"] += 1
    else:
        counts["matched_intent_clicks"] += 1
        matched[effect] += 1
    if label not in local.CHECKS[app] or effect != "observed":
        return None
    # Post hoc language sensitivity only. Require the original quoted label,
    # matched point and independently observed destination in both variants.
    if target is None:
        normalized = re.sub(r"^(?:Tap|click) ", "Click ", decision["intent"].strip())
        if local.target_for_intent(app, normalized) != label:
            return None
    elif target != label:
        return None
    return dict(verb_alias=target is None, goal_sha256=_digest(app + "\n" + label))


def _actions(root, episode, decisions, counts, effects, matched):
    previous = 0
    observed = []
    attempted, executed = set(), set()
    actions = list(_files(root, "action", ""))
    _check(len(actions) == episode.get("observed_action_records", 0) == episode.get("physical_action_attempts", 0),
           "Physical action count mismatch")
    for i, folder in actions:
        row = _read(folder / "action.json")
        action, status = row["action"], row["status"]
        start, end = row["observation_started_unix_ns"], row["finished_unix_ns"]
        _check(row["index"] == i and previous <= start <= end and status in
               ("executed", "failed", "rejected_by_ui_rule"), "Invalid physical action")
        previous = end
        counts["attempts"] += 1
        counts[status] += 1
        if "decision" in row:
            _check(isinstance(row["decision"], dict) and type(row["decision"].get("id")) is int
                   and row["decision"]["id"] in decisions, "Missing physical decision")
        decision = local.bound_decision(folder, row)
        if decision is None:
            counts["attempts_without_decision"] += 1
        else:
            did = decision["id"]
            _check(decisions.get(did) == decision and
                   (did + 1 not in decisions or end <= decisions[did + 1]["created_unix_ns"]),
                   "Attempt outside decision scope")
            attempted.add(did)
        if status == "failed":
            continue
        before = _frame(folder, "before", row["before"])
        if episode["ui_rules_enabled"] and action["action_type"] == "click":
            xml = folder / "ui_rule.xml"
            rule = row["ui_rule"]
            allowed, reason = check_ui_action(xml.read_text(encoding="utf-8"), action)
            _check(rule["hierarchy_sha256"] == file_hash(xml) and rule["allowed"] is allowed
                   and rule["reason"] == reason and allowed == (status == "executed"), "Rule evidence mismatch")
        else:
            _check(status != "rejected_by_ui_rule" and "ui_rule" not in row, "Unexpected rule evidence")
        if status != "executed":
            continue
        _check(start <= row["execution_started_unix_ns"] <= end, "Invalid execution timing")
        after = _frame(folder, "after", row["after"])
        if decision is not None:
            executed.add(decision["id"])
        if action["action_type"] == "click":
            point = action["x"], action["y"]
            _check(all(type(x) is int and 0 <= x < n for x, n in zip(point, row["before"]["image_size"])),
                   "Invalid click point")
            target = _click(episode["app"], point, before, after, decision, counts, effects, matched)
            if target is not None:
                observed.append(dict(target, app=episode["app"], episode=episode["episode_id"], action=i))
    counts["decisions_without_attempt"] += len(decisions) - len(attempted)
    counts["decisions_without_execution"] += len(decisions) - len(executed)
    return observed


def audit_frontiers(manifest: Path, episodes: Path) -> dict:
    design = _read(manifest)
    binding, done, progress = (_read(episodes / name) for name in ("input_binding.json", "completed.json", "progress.json"))
    planned = design["episodes"]
    _check(design.get("record_frontiers") is True and binding["manifest_sha256"] == file_hash(manifest)
           and binding["warmup"] is False and done["warmup"] is False
           and done["status"] == "all_planned_attempts_terminal"
           and 0 < len(planned) == done["attempts"] == progress["planned"] == progress["attempted"]
           == len(progress["records"]) == len(list(episodes.glob("episode_*"))), "Incomplete or unbound batch")
    counts = Counter(dict.fromkeys(("episodes frontiers candidates two_or_more_candidates two_or_more_distinct_controls "
                                    "decisions decisions_supported_intent attempts attempts_without_decision executed "
                                    "clicks clicks_supported_control clicks_without_decision bound_clicks unsupported_intent_clicks "
                                    "intent_mismatch_or_ambiguous matched_intent_clicks").split(), 0))
    effects = Counter(dict.fromkeys(("observed", "unknown", "unconfirmed", "already_present"), 0))
    matched = effects.copy()
    observed = []
    for i, (case, record) in enumerate(zip(planned, progress["records"]), 1):
        folder = episodes / f"episode_{i:03d}"
        _check(record == _read(folder / "episode.json") and case["episode_id"] == folder.name
               and all(record[k] == v for k, v in case.items()) and record["record_frontiers"] is True
               and record["ui_rules_enabled"] is design.get("ui_rules", False)
               and record["status"] in ("collector_returned", "budget_exhausted", "collector_error", "initialization_error")
               and (record.get("teardown") == "completed" or
                    (record["status"] == "initialization_error" and "teardown" not in record)), "Episode mismatch")
        counts["episodes"] += 1
        counts[record["status"]] += 1
        root = folder / "observed_actions"
        frontiers = _frontiers(root, case["app"], design["budget"], counts)
        decisions = _decisions(root, case["app"], frontiers, counts)
        observed.extend(_actions(root, record, decisions, counts, effects, matched))
    _check(sum(not row["verb_alias"] for row in observed) == matched["observed"], "Lost local effect")
    return {"manifest_sha256": binding["manifest_sha256"], "counts": counts,
            "all_click_effects": effects, "matched_intent_effects": matched, "observed_targets": observed,
            "limits": ["Frontiers without decisions and decisions without attempts lack downstream hash commitments.",
                       "Verb aliases are a post hoc sensitivity analysis, excluded from matched intent counts.",
                       "Local effects count executed clicks, not independent tasks or human judgments."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "episodes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = audit_frontiers(args.manifest, args.episodes)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
