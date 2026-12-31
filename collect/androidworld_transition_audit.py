"""Offline AndroidWorld observation audit. No semantic labels or candidate edits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image


def _observation(folder, side, metadata):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid observation metadata")
    with Image.open(folder / f"{side}.png", formats=["PNG"]) as source:
        image = source.convert("RGB")
    pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    elements = (folder / f"{side}_elements.json").read_bytes()
    digest = hashlib.sha256(elements).hexdigest()
    crlf = False
    # Legacy Windows write_text translated the serializer's one trailing LF.
    if digest != metadata["elements_sha256"] and elements.endswith(b"\r\n"):
        digest = hashlib.sha256(elements[:-2] + b"\n").hexdigest()
        crlf = True
    if pixels != metadata["pixel_sha256"] or digest != metadata["elements_sha256"]:
        return None, False
    if metadata["image_size"] != list(image.size) or not isinstance(json.loads(elements), list):
        raise ValueError("Invalid observation data")
    return (pixels, digest), crlf


def _transition(folder, index):
    record = json.loads((folder / "action.json").read_bytes())
    if not isinstance(record, dict) or record["index"] != index:
        raise ValueError("Invalid action record")
    if record["status"] != "executed":
        return "not_executed", None
    action = record["action"]
    if not isinstance(action, dict) or not isinstance(action["action_type"], str):
        raise ValueError("Invalid action")
    kind = action["action_type"]
    if kind == "click" and (type(action["x"]) is not int or type(action["y"]) is not int):
        raise ValueError("Invalid click")
    if kind == "input_text" and not isinstance(action["text"], str):
        raise ValueError("Invalid input")
    before, before_crlf = _observation(folder, "before", record["before"])
    after, after_crlf = _observation(folder, "after", record["after"])
    if before is None or after is None:
        return "hash_mismatch", None
    # Keep all action parameters in the in-memory comparison only.
    key = (before, json.dumps(action, sort_keys=True, allow_nan=False), after)
    return "verified_with_crlf" if before_crlf or after_crlf else "verified_raw_bytes", key


def audit_transitions(episodes: Path) -> dict:
    """Compare verified transitions within each episode, including non-adjacent repeats."""
    counts = Counter(dict.fromkeys((
        "action_folders", "not_executed", "missing_evidence", "invalid_evidence", "hash_mismatch",
        "verified", "verified_raw_bytes", "verified_with_crlf", "no_observed_change", "repeated_transition",
    ), 0))
    queue = []
    roots = sorted(episodes.glob("*/observed_actions"))
    if episodes.name == "observed_actions":
        roots = [episodes]
    elif (episodes / "observed_actions").is_dir():
        roots = [episodes / "observed_actions"]
    if not roots or not all(root.is_dir() for root in roots):
        raise ValueError("Expected AndroidWorld observed_actions directories")

    for ordinal, root in enumerate(roots, 1):
        seen = {}
        folders = [(int(path.name.removeprefix("action_")), path) for path in root.glob("action_*")]
        for index, folder in sorted(folders):
            counts["action_folders"] += 1
            try:
                status, key = _transition(folder, index)
            except (FileNotFoundError, KeyError):
                status, key = "missing_evidence", None
            except (ValueError, OSError, Image.DecompressionBombError):
                status, key = "invalid_evidence", None
            counts[status] += 1
            if status == "not_executed":
                continue
            item = {"episode_ordinal": ordinal, "index": index}
            if key is None:
                queue.append({**item, "flags": [status]})
                continue
            counts["verified"] += 1
            flags = []
            if key[0] == key[2]:
                flags.append("no_observed_change")
            if key in seen:
                flags.append("repeated_transition")
                item["first_index"] = seen[key]
            else:
                seen[key] = index
            if flags:
                counts.update(flags)
                queue.append({**item, "flags": flags})

    return {
        "scope": "All executed device actions. Episode ordinals are 1-based in sorted observed_actions path order.",
        "counts": dict(counts),
        "review_queue": queue,
        "limits": [
            "Review only. Hidden state, asynchronous effects and same-screen input may escape observation.",
            "Observation differences can reflect animation or unrelated UI changes. Neither flag judges task success.",
            "Verified counts refer to evidence integrity. CRLF compatibility permits only a final CRLF in place of LF.",
            "Flags can overlap. Repeats require identical before, action parameters and after within one episode.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Use a new audit output file")
    report = audit_transitions(args.episodes)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
