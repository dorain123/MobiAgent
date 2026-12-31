"""Read-only audit of a completed AndroidWorld trial phase against a trusted manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from collect import androidworld_contracts as local
from collect import androidworld_timer_transfer as clock
from collect.androidworld_transition_audit import _observation


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_plan(goal, version, request, response):
    """Reconstruct the expected request and parse the recorded answer, without inference."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        choices = [SimpleNamespace(finish_reason=c["finish_reason"], message=SimpleNamespace(**c["message"]))
                   for c in response["choices"]]
        return SimpleNamespace(choices=choices)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        labels = clock.make_plan(goal, "model", client, examples=version >= 2, structured=version >= 3)
    except ValueError:
        labels = None
    _check(calls == [request] and request["model"] == response["model"], "Model request mismatch")
    return labels


def audit_teacher(manifest, episodes, teacher):
    design = _read(manifest)
    _check(episodes.name == "transfer" and design["version"] in (1, 2, 3, 4), "Expected Clock transfer")
    records = _read(episodes / "records.json")
    files = []
    count = rejected = 0
    for index, (plan, row) in enumerate(zip(design["transfer"], records, strict=True), 1):
        if not row["model_calls"]:
            continue
        _check(plan["mode"] == "model" and row["model_calls"] == 1, "Unexpected model call")
        count += 1
        stem = f"request_{count:06d}"
        req, resp = (teacher / (stem + suffix) for suffix in (".json", ".response.json"))
        files.extend([req, resp])
        labels = replay_plan(plan["goal"], design["version"], _read(req), _read(resp)["response"])
        if labels is None:
            _check(row["status"] == "planner_rejected", "Rejected model output was used")
            rejected += 1
        else:
            _check(labels == _read(episodes / f"case_{index:03d}" / "plan.json")["labels"],
                   "Model response differs from executed plan")
    _check(sorted(teacher.glob("request_*.json")) == sorted(files), "Unexpected model log count")
    return dict(matched_requests=count, rejected=rejected, planned=count - rejected,
                log_sha256={p.name: _digest(p) for p in files},
                association="Request order and content without an independently bound call identifier")


def _frame(folder, name, metadata):
    digest, legacy = _observation(folder, name, metadata)
    _check(digest is not None and not legacy, "Frame digest mismatch")
    nodes = _read(folder / f"{name}_elements.json")
    _check(len(nodes) == metadata["element_count"], "Element count mismatch")
    return nodes


def _element_match(case, nodes):
    # Only the element predicates in upstream clock.py. The oracle also checks activity.
    if case["task"] == "ClockStopWatchRunning":
        return {"Pause", "Lap"} <= {e.get("content_description") for e in nodes}
    p = case["params"]
    h, m, s = p["hours"], p["minutes"], p["seconds"]
    return any(n.get("text") == f"{h:02d}h {m:02d}m {s:02d}s"
               or n.get("content_description") == f"{h} hours, {m} minutes, {s} seconds" for n in nodes)


def _clock_plan(folder, case, row, stats):
    path = folder / "plan.json"
    if row["status"] in ("planner_rejected", "invalid_initial"):
        _check(not path.exists() and not row["physical_attempts"], "Unexpected rejected-plan actions")
        return [], 0
    plan = _read(path)
    labels = plan["labels"]
    expected = clock.make_plan(case["goal"], "script")
    if case["task"] == "ClockTimerEntry":
        _check(isinstance(labels, list) and 2 <= len(labels) <= 7 and labels[0] == "Timer"
               and all(k in tuple("0123456789") for k in labels[1:]), "Invalid timer action domain")
    else:
        _check(case["task"] == "ClockStopWatchRunning" and labels == ["Stopwatch", "Start"], "Invalid stopwatch")
    _check(case["mode"] == "model" or labels == expected, "Script plan differs from goal")
    stats["plan_matches_script"] += labels == expected
    if row["status"] == "control_unavailable":
        _check(row["failed_step"] == row["physical_attempts"] + 1 <= len(labels), "Invalid failure step")
    if row["status"] == "returned":
        _check(len(labels) == row["physical_attempts"], "Incomplete returned plan")
    return labels, plan["created_unix_ns"]


def _actions(folder, case, row, stats):
    root = folder / "observed_actions"
    count = row["physical_attempts"]
    status = row["status"]
    is_local = case["task"] == "LocalOpen"
    app = case["app"]
    decisions = sorted((root / "decisions").glob("decision_*"))
    trailing = status in ("control_unavailable", "unsafe_replay_abstained")
    lookup_failed = is_local and status == "technical_error" and row.get("error_type") == "ValueError"
    _check(len(decisions) == count + int(trailing or lookup_failed), "Missing or surplus decisions")
    _check(sorted(root.glob("action_*")) == [root / f"action_{i:04d}" for i in range(1, count + 1)],
           "Physical action count or index mismatch")
    if is_local:
        labels = []
        if decisions and _read(decisions[0])["intent"] == "Dismiss contact onboarding overlay":
            _check(app == "contacts", "Unexpected setup")
            labels.append("dismiss_overlay")
        if len(decisions) > len(labels) and _read(decisions[len(labels)])["intent"] == "Restore Contacts starting tab":
            _check(app == "contacts", "Unexpected Contacts reset")
            labels.append("reset_contacts")
        if case["prelude"]:
            labels.append(case["prelude"])
        labels.append(case["label"])
        previous = 0
        if status == "returned" or trailing:
            _check(len(labels) == len(decisions), "Incomplete local decision sequence")
    else:
        labels, previous = _clock_plan(folder, case, row, stats)
    _check(len(decisions) <= len(labels), "Extra decisions")
    for i, path in enumerate(decisions, 1):
        _check(path.name == f"decision_{i:04d}.json", "Decision order mismatch")
        d = _read(path)
        label = labels[i - 1]
        intent, checker = f"Press '{label}'", case["task"]
        if is_local:
            intent = "Dismiss contact onboarding overlay" if label == "dismiss_overlay" else f"Open '{label}'"
            if label == "reset_contacts":
                intent = "Restore Contacts starting tab"
            checker = "local_open_v1" if i == len(labels) else "setup"
        _check(d["id"] == i and d["app"] == app and d["intent"] == intent and d["checker"] == checker
               and d["history"] == labels[:i - 1] and previous <= d["created_unix_ns"], "Decision sequence mismatch")
        if i > count:
            stats["unexecuted_decisions"] += 1
            continue
        action_dir = root / f"action_{i:04d}"
        rec = _read(action_dir / "action.json")
        _check(rec["index"] == i and rec["status"] == "executed" and local.bound_decision(action_dir, rec) == d
               and rec["observation_started_unix_ns"] <= rec["execution_started_unix_ns"] <= rec["finished_unix_ns"],
               "Unverified action or timing")
        previous = rec["finished_unix_ns"]
        before, after = (_frame(action_dir, s, rec[s]) for s in ("before", "after"))
        action = rec["action"]
        x, y = action["x"], action["y"]
        width, height = rec["before"]["image_size"]
        _check(action["action_type"] == "click" and type(x) is int and type(y) is int
               and 0 <= x < width and 0 <= y < height, "Invalid recorded click")
        if not is_local:
            _check(clock.resolve_label(before, label) == (x, y), "Clock click differs from planned control")
        elif label == "dismiss_overlay":
            _check((x, y) == (180, 2320) and any(n.get("resource_id") == local.PACKAGES[app] + ":id/og_tooltip_scrim_view"
                   and n.get("is_visible") and n.get("is_clickable") and n.get("bbox_pixels") ==
                   dict(x_min=0, x_max=1080, y_min=0, y_max=2400) for n in before), "Unverified overlay")
        else:
            if label == "reset_contacts":
                label = "Contacts"
                stats["reset_clicks"] += 1
            hit = local.label_at(app, before, x, y) == label
            if checker == "setup" or case["mode"] == "live":
                _check(hit and local.resolve_label(app, label, before) == (x, y), "Local label mismatch")
            effect = local.classify(app, label, before, after) if hit else "changed_before_execution"
            if checker == "local_open_v1":
                _check(effect == row["effect"] and row["final"] == {"observed": 1, "unconfirmed": 0}.get(effect),
                       "Local result differs from observed action")
            else:
                stats["setup_unconfirmed_at_action"] += effect != "observed"
        stats["checked_clicks"] += 1
    if not is_local:
        stats["plan_completed"] += bool(labels) and len(labels) == count


def audit_trials(manifest: Path, episodes: Path) -> dict:
    design, binding = _read(manifest), _read(episodes / "binding.json")
    phase = binding["phase"]
    _check(phase in ("local", "calibration", "transfer") and phase == episodes.name
           and binding["manifest_sha256"] == _digest(manifest)
           and binding["source_sha256"] == design["source_sha256"], "Trial manifest binding mismatch")
    if phase == "transfer":
        calibration = episodes.parent / "calibration"
        _check(binding["calibration_sha256"] == _digest(calibration / "records.json"), "Unbound calibration")
        _check(_read(calibration / "binding.json")["smoke_sha256"] == binding["smoke_sha256"],
               "Different calibration smoke evidence")
        audit_trials(manifest, calibration)
    plans, records = design[phase], _read(episodes / "records.json")
    _check(len(records) == len(plans) > 0 and _read(episodes / "completed.json") ==
           {"phase": phase, "attempts": len(plans)}, "Incomplete phase")
    folders = [episodes / f"case_{i:03d}" for i in range(1, len(plans) + 1)]
    _check(sorted(episodes.glob("case_*")) == folders, "Case indices do not match manifest")
    groups, totals = {}, {}
    for folder, case, row in zip(folders, plans, records):
        _check(_read(folder / "case.json") == case and _read(folder / "receipt.json") == row
               and all(row[k] == case[k] for k in ("task", "mode", "app")), "Case order or receipt mismatch")
        if phase == "local":
            _check(case["task"] == "LocalOpen" and case["mode"] in ("live", "fixed")
                   and case["goal"] == f"Open '{case['label']}'", "Unknown local goal")
            if row["status"] == "unsafe_replay_abstained":
                _check(case["mode"] == "fixed" and row["final"] is None, "Invalid abstention")
        else:
            _check(case["mode"] in ("script", "model"), "Unknown Clock mode")
            if row["status"] in ("returned", "planner_rejected", "control_unavailable"):
                _check(row["initial"] == 0 and row["final"] in (0, 1), "Incomplete Clock oracle receipt")
            if row["status"] == "planner_rejected":
                _check(case["mode"] == "model", "Script cannot reject a valid public goal")
        _check(row["teardown"] == "completed" and row["final"] in (0, 1, None)
               and 0 <= row["physical_attempts"] <= design["limits"]["actions"]
               and row["model_calls"] == int(case["mode"] == "model" and row["status"] != "invalid_initial")
               <= design["limits"]["model_calls"], "Invalid receipt or budget")
        if row["status"] == "returned":
            _check(row["initial"] == 0, "Missing initial negative")
        if phase == "calibration":
            _check(len(plans) == 1 and case["mode"] == "script" and case["task"] == "ClockTimerEntry"
                   and row["status"] == "returned" and row["final"] == 1 and row["reset"] == 0,
                   "Calibration did not establish negative, positive and reset")
        key = case["task"] + "/" + case["mode"]
        summary = totals.setdefault(key, Counter())
        summary.update(dict(planned=1, attempted=1, observed=int(row["final"] is not None),
                            positive=int(row["final"] == 1), physical_attempts=row["physical_attempts"],
                            model_calls=row["model_calls"]))
        summary[row["status"]] += 1
        stats = groups.setdefault(key, Counter())
        stats["failed"] += row["status"] != "returned" or row["final"] != 1
        stats["observed_negative"] += row["final"] == 0
        stats["unobserved"] += row["final"] is None
        _frame(folder, "initial", row["initial_obs"])
        if phase == "local" and row["status"] == "technical_error" and "final_obs" not in row:
            _check(row["final"] is None and row.get("error_type"), "Unobserved technical failure required")
            stats["failed_without_final_frame"] += 1
        else:
            final = _frame(folder, "final", row["final_obs"])
        _actions(folder, case, row, stats)
        if phase != "local":
            match = _element_match(case, final)
            stats["final_element_match"] += match
            stats["element_disagreement"] += row["final"] is not None and match != row["final"]
    _check(_read(episodes / "summary.json") == totals, "Summary differs from receipts")
    for key, summary in totals.items():
        groups[key].update(summary)
    return {"phase": phase, "groups": groups, "manifest_sha256": binding["manifest_sha256"],
            "limits": ["Trusted manifest. No external smoke or historical source click replay.",
                       "Final elements sampled separately without activity. Original oracle retained.",
                       "Failed means non-return or no positive observation. Incomplete evidence aborts audit."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "episodes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Replay stored Clock model requests and responses")
    args = parser.parse_args()
    result = audit_trials(args.manifest, args.episodes)
    if args.teacher:
        result["teacher"] = audit_teacher(args.manifest, args.episodes, args.teacher)
    else:
        result["limits"].append("No model log replay requested.")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result["groups"]))


if __name__ == "__main__":
    main()
