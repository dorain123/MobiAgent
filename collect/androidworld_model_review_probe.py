"""Same-model repeatability and point-swap diagnostics, separate from human review."""

import argparse
from collections import Counter
import json
from pathlib import Path

from collect.androidworld_blind_review import score


def comparison(cases, details):
    """Every ordered same-image pair with different normalized labels and points."""
    counts = Counter(ordered_pairs=0, distinct_screens=0, doubly_boxed=0,
                     original_joint_hits=0, swapped_joint_hits=0, lost=0, gained=0)
    screens = set()
    for item, case in cases.items():
        for other in cases.values():
            if (case["image_sha256"] != other["image_sha256"] or case["point_pixels"] == other["point_pixels"]
                    or " ".join(case["instruction"].casefold().split()) ==
                    " ".join(other["instruction"].casefold().split())):
                continue
            screens.add(case["image_sha256"])
            counts["ordered_pairs"] += 1
            result = details[item]
            if any(box is None for box in result["boxes"]):
                continue
            counts["doubly_boxed"] += 1
            x, y = other["point_pixels"]
            actual = all(result["hits"])
            swapped = all(l <= x < r and t <= y < b for l, t, r, b in result["boxes"])
            counts["original_joint_hits"] += actual
            counts["swapped_joint_hits"] += swapped
            counts["lost"] += actual and not swapped
            counts["gained"] += swapped and not actual
    counts["distinct_screens"] = len(screens)
    return dict(counts)


def probe(root, first, second, model):
    raw = score(root, first, second)
    cases = json.loads((root / "private/key.json").read_bytes())["cases"]
    details = raw["details"]
    agreement = Counter()
    for item in details.values():
        agreement["both_yes"] += item["judgments"] == ("yes", "yes")
        agreement["either_box_hit"] += any(item["hits"])
        agreement["one_box_hit"] += sum(v is True for v in item["hits"]) == 1
        agreement["both_boxes_hit"] += all(item["hits"])
        for index, hit in enumerate(item["hits"]):
            agreement[f"run_{index+1}_hits"] += hit is True
    return {"scope": "two masked runs of the same visual model", "model": model, "human_ratings": 0,
            "freeze_sha256": raw["freeze_sha256"], "rating_sha256": raw["ratings_sha256"],
            "visibility_label_agreement": raw["pooled"]["agreement"], "candidates": len(cases),
            "uncertain": raw["pooled"]["uncertain"], "missing": raw["pooled"]["missing"],
            "model_only": agreement, "same_image_point_swap": comparison(cases, details),
            "groups": {group: {"candidates": values["U"], "model_joint_hits": values["confirmed_pass"],
                               "non_navigation_joint_hits": values["confirmed_non_navigation"],
                               "unknown": values["unknown"]} for group, values in raw["groups"].items()},
            "limits": ["Correlated machine judgments. No human rating, task completion or training certification.",
                       "Different labels may be synonyms. Same-image point swaps are a diagnostic, not ground truth."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, nargs=2, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.root, *args.ratings, args.model)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result["model_only"]))


if __name__ == "__main__":
    main()
