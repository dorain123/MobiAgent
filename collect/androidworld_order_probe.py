"""Offline intervention opportunities in raw Explorer proposals, never DFS outcomes."""

import argparse
import base64
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import re

from PIL import Image

from collect.androidworld_transition_audit import _observation


def read(path):
    return json.loads(path.read_bytes())


def finished(batch, limit):
    indices = (1, 2, 4, 5, 9, 10) if batch.name in {"pilot_profile_001", "pilot_point_001", "pilot_native_001"} else range(1, limit + 1)
    for index in indices:
        folder = batch / f"episode_{index:03d}"
        record = read(folder / "episode.json")
        if record.get("teardown") != "completed" or record["status"] not in {"collector_returned", "budget_exhausted"}:
            raise ValueError("Expected a terminal collection episode")
        yield folder, record


def widgets(elements):
    rows = []
    for item in elements:
        box = item.get("bbox_pixels")
        if (not box or not item.get("is_clickable") or item.get("is_visible") is False
                or item.get("is_enabled") is False):
            continue
        bounds = tuple(box[key] for key in ("x_min", "y_min", "x_max", "y_max"))
        labels = {(item.get(key) or "").strip().casefold() for key in ("text", "content_description")} - {""}
        rows.append((bounds, item.get("resource_id") or item.get("resource_name") or "", item.get("class_name") or "",
                     bool(item.get("is_selected")), sorted(labels)))
    return rows


def state(rows):
    return tuple(sorted(row[:4] for row in rows))


def control(rows, *, point=None, label=None):
    matches = []
    for row in rows:
        (left, top, right, bottom), _, _, _, labels = row
        if (label and label in labels) or (point and left <= point[0] < right and top <= point[1] < bottom):
            matches.append(row)
    if len(matches) != 1:
        return None
    resource, labels = matches[0][1], matches[0][4]
    if resource and sum(row[1] == resource for row in rows) == 1:
        return "resource", resource
    return next((("label", text) for text in labels if sum(text in row[4] for row in rows) == 1), None)


def jpeg(path, explorer=False):
    with Image.open(path) as image:
        encoded = io.BytesIO()
        image.convert("RGB").save(encoded, format="JPEG")
    if not explorer:
        return encoded.getvalue()
    with Image.open(encoded) as image:
        scaled = image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS)
        result = io.BytesIO()
        scaled.save(result, format="JPEG")
        return result.getvalue()


def fit(batch):
    """Use only the initial physical sequence, excluding later replay/backtracking."""
    transitions = defaultdict(Counter)
    prefixes = Counter()
    audit = Counter()
    for folder, record in finished(batch, 20):
        app = record["app"]
        audit["episodes"] += 1
        # A second action must belong to the same saved path as the first.
        paths = [read(path)["actions"] for path in folder.glob("*paths/*/actions.json")]
        chain = []
        for index in (1, 2):
            step = folder / "steps" / f"step_{index:04d}"
            obs = folder / "observed_actions" / f"action_{index:04d}"
            if not (step / "actions.json").exists() or not (obs / "action.json").exists():
                audit[f"missing_{index}"] += 1
                break
            saved = read(step / "actions.json")["actions"][0]
            event = read(obs / "action.json")
            action = event["action"]
            point = saved.get("position_x"), saved.get("position_y")
            if (event["index"] != index or event["status"] != "executed" or saved["type"] != "click"
                    or action["action_type"] != "click" or point != (action["x"], action["y"])
                    or jpeg(obs / "before.png") != (step / f"{index}.jpg").read_bytes()):
                audit[f"unaligned_{index}"] += 1
                break
            chain.append(saved)
            # A single step always starts at index one. Path indices count from the root.
            if index == 2 and not any(path[:2] == [dict(a, action_index=i) for i, a in enumerate(chain, 1)]
                                      for path in paths):
                audit["unconfirmed_path"] += 1
                break
            if not all(_observation(obs, side, event[side])[0] for side in ("before", "after")):
                audit["hash_mismatch"] += 1
                break
            before, after = (widgets(read(obs / f"{side}_elements.json")) for side in ("before", "after"))
            if not before or not after:
                audit["empty_structure"] += 1
                break
            target = control(before, point=point)
            if target:
                transitions[app, state(before), target][state(after)] += 1
                audit["mapped_clicks"] += 1
            else:
                audit["ambiguous_clicks"] += 1
            if state(before) == state(after):
                audit[f"same_structure_{index}"] += 1
                break
            kinds = tuple(a.get("action_kind") for a in chain)
            if not all(kinds):
                audit["missing_kind"] += 1
                break
            prefixes[app, kinds] += 1
            audit[f"changed_{index}"] += 1
    audit["transition_keys"] = len(transitions)
    audit["supported_prefixes"] = sum(len(seq) == 1 and n >= 2 for (_, seq), n in prefixes.items())
    return dict(transitions), prefixes, audit


def novelty_order(candidates, app, rows, seen, transitions):
    scores = []
    for candidate in candidates:
        labels = re.findall(r"""['"“‘]([^'"“”‘’]+)['"”’]""", candidate["single_step_task"])
        if len(labels) != 1 or candidate.get("action_kind") not in {"navigation", "transition", "content_open"}:
            return None
        target = control(rows, label=labels[0].strip().casefold())
        counts = transitions.get((app, state(rows), target))
        if not counts:
            return None
        scores.append(sum(n for dest, n in counts.items() if dest not in seen) / sum(counts.values()))
    return scores[1] > scores[0]


def prefix_order(candidates, app, previous, prefixes):
    if prefixes[app, (previous,)] < 2:
        return None
    counts = [prefixes[app, (previous, c["action_kind"])] for c in candidates]
    return counts[1] < counts[0]


def proposal(call, teacher):
    identifier = call["server_request_id"]
    if not re.fullmatch(r"chatcmpl-local-\d{6}", identifier):
        raise ValueError("Invalid request identifier")
    stem = teacher / ("request_" + identifier[-6:])
    response = read(stem.with_suffix(".response.json"))["response"]
    if response["id"] != identifier:
        raise ValueError("Unbound response")
    parts = read(stem.with_suffix(".json"))["messages"][0]["content"]
    content = response["choices"][0]["message"]["content"].strip()
    parsed = json.loads(content.removeprefix("\x60\x60\x60json").removesuffix("\x60\x60\x60"))
    return parts[0]["text"], parts[-1]["image_url"]["url"].split(",", 1)[1], parsed.get("candidates", [])[:2]


def replay(batch, teacher, limit, transitions, prefixes):
    audit = Counter(episodes=0, explorer_calls=0, pairs=0, novelty_comparable=0, novelty_changed=0,
                    prefix_comparable=0, prefix_changed=0)
    for folder, record in finished(batch, limit):
        audit["episodes"] += 1
        app = record["app"]
        earlier = defaultdict(set)
        for path in sorted((folder / "calls").glob("model_call_*.json")):
            call = read(path)
            if call["role"] != "explorer":
                continue
            audit["explorer_calls"] += 1
            if call["status"] != "completed":
                audit["failed"] += 1
                continue
            try:
                prompt, image, candidates = proposal(call, teacher)
            except json.JSONDecodeError:
                audit["invalid_json"] += 1
                continue
            history = re.findall(r"^\d+\. task=(.*?) \| action=click$", prompt, re.M)
            if "Candidate refill mode:" in prompt:
                audit["refill"] += 1
                continue
            if len(candidates) != 2 or not all(c.get("single_step_task") and c.get("action_kind") for c in candidates):
                audit["not_pair"] += 1
                continue
            audit["pairs"] += 1
            if call["call_index"] == 1:
                audit["initial_pairs"] += 1
                initial = folder / "initial"
                if (not _observation(initial, "initial", record["initial_observation"])[0]
                        or jpeg(initial / "initial.png", explorer=True) != base64.b64decode(image)):
                    audit["initial_image_mismatch"] += 1
                elif record.get("app_profile_sha256") and candidates[0].get("profile_goal") != candidates[1].get("profile_goal"):
                    audit["different_profile_goals"] += 1
                else:
                    rows = widgets(read(initial / "initial_elements.json"))
                    change = novelty_order(candidates, app, rows, {state(rows)}, transitions)
                    if change is None:
                        audit["insufficient_mapping_or_history"] += 1
                    else:
                        audit["novelty_comparable"] += 1
                        audit["novelty_changed"] += int(change)
            if len(history) == 1:
                audit["one_click_history"] += 1
                kinds = earlier.get(history[0], set())
                if len(kinds) != 1:
                    audit["unbound_prefix"] += 1
                elif candidates[0]["action_kind"] == candidates[1]["action_kind"]:
                    audit["same_extension_kind"] += 1
                else:
                    change = prefix_order(candidates, app, next(iter(kinds)), prefixes)
                    if change is None:
                        audit["unsupported_prefix"] += 1
                    else:
                        audit["prefix_comparable"] += 1
                        audit["prefix_changed"] += int(change)
            for c in candidates:
                earlier[c["single_step_task"].strip()].add(c["action_kind"])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument("--completed-3b", type=int, required=True, choices=range(1, 21))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    transitions, prefixes, train = fit(args.pilot / "pilot_004")
    report = {"pilot_004": train}
    for batch, teacher in (("pilot_profile_001", "teacher_005"), ("pilot_point_001", "teacher_006"),
                           ("pilot_native_001", "teacher_008")):
        report[batch] = replay(args.pilot / batch, args.pilot / teacher, 6, transitions, prefixes)
    report["pilot3b_001"] = replay(args.compare / "pilot3b_001", args.compare / "teacher3b_001",
                                   args.completed_3b, transitions, prefixes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
