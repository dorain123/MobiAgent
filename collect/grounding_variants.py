"""Construct instruction ablations while holding screenshots and clicks fixed."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import random
import statistics

from collect.grounding_dataset import file_hash, write_json


def serialized_intents(payload):
    """Recover only the collector's explicit numbered format, not free summaries."""
    actions = payload.get("actions", [])
    if not actions:
        return {}, "missing"
    structured = payload.get("step_intents")
    if structured:
        recovered = {}
        for item in structured:
            index, text = item.get("action_index"), item.get("text")
            if (not isinstance(index, int) or isinstance(index, bool) or not 1 <= index <= len(actions)
                    or index in recovered or not isinstance(text, str) or not text.strip()
                    or item.get("source") != "pre_action"):
                raise ValueError("Invalid or ambiguous structured intent provenance")
            if actions[index - 1].get("type") != "done":
                recovered[index] = text.strip()
        return recovered, "structured_pre_action"
    non_done = [i for i, action in enumerate(actions, 1) if action.get("type") != "done"]
    if non_done != list(range(1, len(non_done) + 1)):
        return {}, "unmappable_stop_positions"
    prefix = f"Open {payload.get('app_name', '')}, "
    for field in ["old_task_description", "task_description"]:
        text = payload.get(field)
        if not isinstance(text, str) or not text.startswith(prefix):
            continue
        markers = list(re.finditer(r"(?:^|;\s*|,\s*)Step (\d+):\s*", text))
        if not markers or markers[0].start() != len(prefix) - 2:
            continue
        if [int(m.group(1)) for m in markers] != list(range(1, len(markers) + 1)):
            continue
        if len(markers) not in {len(actions), len(non_done)}:
            continue
        recovered = {i + 1: text[m.end():markers[i + 1].start() if i + 1 < len(markers) else len(text)].strip()
                     for i, m in enumerate(markers) if i + 1 in non_done}
        if any(not value for value in recovered.values()):
            continue
        return recovered, f"legacy_serialized:{field}"
    return {}, "missing"


def coordinate_hint(text):
    lowered = text.lower()
    return bool(re.search(r"\d", text) and any(marker in lowered for marker in
                ["坐标", "coordinate", "bbox", "point_2d"]))


def shuffle_targets(rows, seed):
    groups = {}
    output = [dict(row, original_instruction=row["instruction"]) for row in rows]
    for index, row in enumerate(rows):
        if not isinstance(row.get("app"), str) or not row["app"]:
            raise ValueError("A recorded App stratum is required for every negative-control row")
        groups.setdefault(row["app"], {}).setdefault(row["instruction"], []).append(index)
    for app in sorted(groups):
        labels = sorted(groups[app])
        rng = random.Random(f"{seed}:{app}")
        rng.shuffle(labels)
        indices = []
        for label in labels:
            members = list(groups[app][label])
            rng.shuffle(members)
            indices.extend(members)
        shift = max(len(group) for group in groups[app].values())
        if shift * 2 > len(indices):
            raise ValueError("No complete within-App string derangement exists; do not drop rows or relax strata")
        for offset, index in enumerate(indices):
            donor = rows[indices[(offset + shift) % len(indices)]]
            output[index]["instruction"] = donor["instruction"]
            output[index]["instruction_origin"] = "within_recorded_app_label_derangement"
            output[index]["instruction_donor_id"] = donor["id"]
            output[index]["permutation_seed"] = seed
        if Counter(rows[index]["instruction"] for index in indices) != Counter(output[index]["instruction"] for index in indices):
            raise ValueError("Within-App instruction multiset changed")
    if any(before["instruction"] == after["instruction"] for before, after in zip(rows, output)):
        raise ValueError("A negative-control row retained its original instruction string")
    return output, {"within_recorded_app_label_derangement": len(output)}


def create_variant(rows, kind, *, missing="error", seed=42):
    if kind == "shuffled_target":
        return shuffle_targets(rows, seed)
    if kind not in {"target_template", "legacy_intent"}:
        raise ValueError("Unknown instruction intervention")
    output, counts = [], Counter()
    payload_cache = {}
    for row in rows:
        updated = dict(row)
        updated["original_instruction"] = row["instruction"]
        if kind == "target_template":
            updated["instruction"] = f"点击当前界面中标记为“{row['instruction']}”的控件。"
            updated["instruction_origin"] = "fixed_target_template"
        else:
            source = Path(row["source"]) / "actions.json"
            if source not in payload_cache:
                payload = json.loads(source.read_text(encoding="utf-8-sig"))
                intents, origin = serialized_intents(payload)
                payload_cache[source] = payload, intents, origin, file_hash(source)
            payload, intents, origin, digest = payload_cache[source]
            step = row["step"]
            action = payload["actions"][step - 1]
            if (action.get("type") != "click"
                    or [action.get("position_x"), action.get("position_y")] != row["point_pixels"]):
                raise ValueError("Recorded click differs from the source action")
            intent = intents.get(step)
            if intent and coordinate_hint(intent):
                counts["rejected_coordinate_hint"] += 1
                intent = None
            if not intent:
                if missing == "error":
                    raise ValueError("No recoverable non-coordinate instruction; cohort must be registered explicitly")
                updated["instruction_origin"] = "unchanged_target_missing_intent"
            else:
                updated["instruction"] = intent
                updated["instruction_origin"] = origin
            updated["intent_source_sha256"] = digest
            updated["intent_source_action_index"] = step
        counts[updated["instruction_origin"]] += 1
        output.append(updated)
    return output, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--kind", choices=["target_template", "legacy_intent", "shuffled_target"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing", choices=["error", "keep-target"], default="error")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh instruction-variant output directory")
    original = json.loads(Path(args.data).read_text(encoding="utf-8"))
    rows, counts = create_variant(original, args.kind, missing=args.missing, seed=args.seed)
    if not rows:
        raise ValueError("Empty variant")
    for before, after in zip(original, rows):
        for field in ["id", "image", "image_sha256", "point_pixels", "image_size", "bbox"]:
            if before[field] != after[field]:
                raise ValueError(f"An instruction intervention changed visual/click evidence: {field}")
    write_json(output / "train.json", rows)
    write_json(output / "manifest.json", {
        "kind": args.kind, "source_sha256": file_hash(args.data), "count": len(rows),
        "train_sha256": file_hash(output / "train.json"), "provenance_counts": counts,
        "unchanged_visual_click_evidence": True,
        "permutation_seed": args.seed if args.kind == "shuffled_target" else None,
        "permutation_rule": ("Within each original App string: shuffle sorted label groups and row members with Random(f'{seed}:{app}'); rotate the grouped donor indices by the maximum label frequency; preserve row order"
                             if args.kind == "shuffled_target" else None),
        "median_instruction_characters": statistics.median(len(row["instruction"]) for row in rows),
        "limitations": ["Legacy serialized text has recoverable file provenance, not independent semantic validation.",
                        "A more detailed instruction may still be incorrect; no quality acceptance label is inferred."],
    })
    print(json.dumps({"count": len(rows), "provenance_counts": counts}, ensure_ascii=True))


if __name__ == "__main__":
    main()
