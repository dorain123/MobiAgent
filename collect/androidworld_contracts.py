"""Discover local UI goals from device transitions and check their observable effects.

These versioned predicates do not certify the task, a file save, or the language
quality of a training example. Discovery never consumes the benchmark goal.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from collect.androidworld_transition_audit import _transition


PACKAGES = {"contacts": "com.google.android.contacts", "markor": "net.gsantner.markor",
            "clock": "com.google.android.deskclock"}
# App-specific evidence is deliberately separate from the label-based executor.
# Values are selected tab, required page markers, and minimum visible editors.
CHECKS = {
    "contacts": {
        "Contacts": ("contacts", {"floating_action_button"}, 0),
        "Highlights": ("highlights", {"highlights_recycler_view"}, 0),
        "Fix & manage": ("nav_manage", {"manage_tools_list"}, 0),
        "Create contact": (None, {"contact_editor_fragment", "menu_save"}, 2),
        "Search contacts": (None, {"open_search_view", "open_search_view_edit_text"}, 1),
    },
    "markor": {
        "Files": ("nav_notebook", {"fab_add_new_item"}, 0),
        "QuickNote": ("nav_quicknote", {"document__fragment__edit__highlighting_editor", "action_save"}, 1),
        "To-Do": ("nav_todo", {"document__fragment__edit__highlighting_editor", "action_save"}, 1),
        "More": ("nav_more", {"more__fragment__placeholder_fragment"}, 0),
        "Create a new file or folder": (None, {"new_file_dialog__root", "new_file_dialog__name"}, 1),
    },
    "clock": {"Alarm": ("tab_menu_alarm", {"alarm_recycler_view"}, 0),
              "Clock": ("tab_menu_clock", {"cities"}, 0)},
}


def target_for_intent(app, intent):
    """Only recognize a narrow language for opening a single page/control."""
    match = re.fullmatch(
        r"""(?:点击(?:底部导航栏(?:中)?的)?\s*|(?:Click|Open) )['"‘“]([^'"‘’“”]+)['"’”]"""
        r"(?:\s*标签)?(?:进入[\u4e00-\u9fff]{1,8}页面)?[。.！!]?", intent.strip())
    if match and match[1] in CHECKS.get(app, {}):
        return match[1]
    return None


def _visible(app, nodes):
    return [node for node in nodes if node.get("package_name") == PACKAGES[app]
            and node.get("is_visible") is True and node.get("bbox_pixels")
            and node["bbox_pixels"]["x_min"] < node["bbox_pixels"]["x_max"]
            and node["bbox_pixels"]["y_min"] < node["bbox_pixels"]["y_max"]]


def _signature(app, nodes):
    visible = _visible(app, nodes)
    ids, selected, editors = set(), set(), 0
    for node in visible:
        resource = node.get("resource_id") or ""
        if resource.startswith(PACKAGES[app] + ":id/"):
            name = resource.split("/", 1)[1]
            ids.add(name)
            if node.get("is_selected"):
                selected.add(name)
        if node.get("is_enabled") and node.get("class_name") == "android.widget.EditText":
            editors += 1
    return ids, selected, editors


def classify(app, label, before, after):
    if label not in CHECKS.get(app, {}):
        return "unsupported"
    tab, required, minimum = CHECKS[app][label]

    def present(state):
        ids, selected, editors = state
        return (tab is None or tab in selected) and required <= ids and editors >= minimum

    initial, final = _signature(app, before), _signature(app, after)
    if not initial[0] or not final[0]:
        return "unknown"
    if present(initial):
        return "already_present"
    return "observed" if present(final) else "unconfirmed"


def _label(node):
    return (node.get("content_description") or node.get("text") or "").strip()


def label_at(app, elements, x, y):
    hits = []
    for node in elements:
        box = node.get("bbox_pixels")
        if (box and node.get("is_visible") and node.get("is_enabled")
                and (node.get("is_clickable") or node.get("is_editable") or node.get("is_long_clickable"))
                and box["x_min"] <= x < box["x_max"] and box["y_min"] <= y < box["y_max"]):
            hits.append(node)
    if len(hits) == 1 and hits[0].get("package_name") == PACKAGES[app] and hits[0].get("is_clickable"):
        return _label(hits[0]) or None
    return None


def resolve_label(app, label, elements):
    """The executor sees current controls, never the destination signatures."""
    options = [node for node in _visible(app, elements) if node.get("is_clickable")
               and node.get("is_enabled") and not node.get("is_selected") and _label(node) == label]
    if len(options) != 1:
        raise ValueError("Missing or ambiguous live target")
    box = options[0]["bbox_pixels"]
    x, y = (box["x_min"] + box["x_max"]) // 2, (box["y_min"] + box["y_max"]) // 2
    if label_at(app, elements, x, y) != label:
        raise ValueError("An overlapping control prevents unique attribution")
    return x, y


def bound_decision(folder, record):
    link = record.get("decision")
    if link is None:
        return None
    raw = (folder.parent / "decisions" / f"decision_{link['id']:04d}.json").read_bytes()
    decision = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != link["sha256"] or decision["id"] != link["id"]
            or decision["created_unix_ns"] > record["observation_started_unix_ns"]):
        raise ValueError("Decision must be intact and predate the physical action")
    return decision


def discover(batches):
    """Mine proposals from real clicks. No retrospective assignment of an original intent."""
    counts, effects, goals = Counter(), Counter(), {}
    negatives = Counter()
    for batch in batches:
        completed = json.loads((batch / "completed.json").read_bytes())
        episodes = sorted(batch.glob("episode_*/episode.json"))
        if len(episodes) != completed["attempts"] or completed.get("warmup"):
            raise ValueError("Expected a complete development batch")
        for episode in episodes:
            summary = json.loads(episode.read_bytes())
            app = summary["app"]
            counts["episodes"] += 1
            actions = sorted((episode.parent / "observed_actions").glob("action_*"))
            if len(actions) != summary["observed_action_records"]:
                raise ValueError("Incomplete action evidence")
            for index, folder in enumerate(actions, 1):
                if folder.name != f"action_{index:04d}":
                    raise ValueError("Unexpected gap in physical action indices")
                counts["attempts"] += 1
                status, key = _transition(folder, index)
                if status == "not_executed":
                    counts[status] += 1
                    continue
                if key is None:
                    raise ValueError("Damaged transition evidence")
                action = json.loads(key[1])
                if action["action_type"] != "click":
                    counts["nonclick"] += 1
                    continue
                counts["clicks"] += 1
                before, after = (json.loads((folder / f"{s}_elements.json").read_bytes()) for s in ("before", "after"))
                label = label_at(app, before, action["x"], action["y"])
                if label not in CHECKS[app]:
                    counts["unknown_or_ambiguous_control"] += 1
                    continue
                counts["named_clicks"] += 1
                record = json.loads((folder / "action.json").read_bytes())
                decision = bound_decision(folder, record)
                if decision is not None:
                    if decision["app"] != app:
                        raise ValueError("Decision app mismatch")
                    counts["bound_named_clicks"] += 1
                    intent = target_for_intent(app, decision["intent"])
                    if intent and intent == label and classify(app, intent, before, after) == "observed":
                        counts["bound_local_effects"] += 1
                # Proposal rule uses only a new selection or an increase in editors.
                _, selected, editors = _signature(app, before)
                _, next_selected, next_editors = _signature(app, after)
                if not (next_selected - selected or next_editors > editors):
                    counts["no_proposal"] += 1
                    continue
                counts["proposals"] += 1
                result = classify(app, label, before, after)
                effects[result] += 1
                goal = goals.setdefault((app, label), {
                    "app": app, "label": label, "origin": "post_action_discovery",
                    "source": [batch.name, episode.parent.name, index],
                    "source_action_sha256": hashlib.sha256((folder / "action.json").read_bytes()).hexdigest(),
                    "support": 0, "observed_effects": 0})
                goal["support"] += 1
                goal["observed_effects"] += result == "observed"
                negatives["identity_checks"] += 1
                negatives["identity_hits"] += classify(app, label, before, before) == "observed"
                for other in CHECKS[app]:
                    if other != label:
                        negatives["other_label_checks"] += 1
                        negatives["other_label_hits"] += classify(app, other, before, after) == "observed"
    return {"version": 1, "counts": dict(counts), "proposal_checks": dict(effects),
            "diagnostics": dict(negatives), "goals": list(goals.values()),
            "limits": ["Goal discovery is retrospective. Re-execute in a new session for prospective evidence.",
                       "Other labels can co-occur. These checks are not a human precision estimate."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh development output")
    result = discover(args.episodes)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({**result["counts"], "unique_proposals": len(result["goals"]),
                      "checks": result["proposal_checks"], "diagnostics": result["diagnostics"]}))


if __name__ == "__main__":
    main()
