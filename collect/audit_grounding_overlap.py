"""Audit fixed-cohort visual proximity without filtering examples or using the GPU."""

import argparse
from collections import Counter
from pathlib import Path
import statistics
import sys

from PIL import Image, __version__ as pillow_version, features as pillow_features

from collect.grounding_dataset import file_hash, screenshot_hash, write_json
from collect.run_grounding_study import logical_cohort_hash, read_json


def difference_hash(image):
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def image_features(rows, cache):
    for row in rows:
        digest = row["image_sha256"]
        if digest not in cache:
            with Image.open(row["image"]) as image:
                image = image.convert("RGB")
                if screenshot_hash(image) != digest:
                    raise ValueError("Decoded screenshot changed since cohort registration")
                cache[digest] = difference_hash(image)
    return {row["image_sha256"]: cache[row["image_sha256"]] for row in rows}


def summarize_overlap(training, evaluation, features, thresholds):
    train_hashes = {row["image_sha256"] for row in training}
    weights = Counter(row["image_sha256"] for row in evaluation)
    distances = {digest: min((features[digest] ^ features[other]).bit_count() for other in train_hashes)
                 for digest in weights}
    return {
        "training_examples": len(training), "training_unique_screenshots": len(train_hashes),
        "evaluation_examples": len(evaluation), "evaluation_unique_screenshots": len(weights),
        "exact_decoded_overlap_screenshots": len(train_hashes & weights.keys()),
        "nearest_distance_screenshot_histogram": {str(k): v for k, v in sorted(Counter(distances.values()).items())},
        "nearest_distance_instruction_histogram": {str(k): sum(weights[d] for d in weights if distances[d] == k)
                                                    for k in sorted(set(distances.values()))},
        "nearest_distance_screenshot_median": statistics.median(distances.values()),
        "thresholds_inclusive": {str(limit): {
            "screenshots": sum(value <= limit for value in distances.values()),
            "instructions": sum(weights[d] for d in weights if distances[d] <= limit)} for limit in thresholds},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, help="Frozen matrix cohort directory; no model inference is performed")
    parser.add_argument("--protocol", default="research/acl/visual_overlap_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.matrix), Path(args.output)
    if output.exists():
        raise FileExistsError("Keep overlap audits versioned")
    protocol = read_json(args.protocol)
    groups = {f"train_{name}": read_json(root / f"train_{name}.json") for name in protocol["training_conditions"]}
    groups.update({f"eval_{name}": read_json(root / f"eval_{name}.json") for name in protocol["evaluation_endpoints"]})
    cache, sources = {}, {}
    for name, rows in groups.items():
        before = file_hash(root / f"{name}.json")
        image_features(rows, cache)
        if file_hash(root / f"{name}.json") != before:
            raise ValueError("Cohort manifest changed during audit")
        sources[name] = {"data_sha256": before, "logical_cohort_sha256": logical_cohort_hash(rows)}
        print(f"Verified {name}: {len(rows)} examples", flush=True)
    report = {"study": protocol["study"], "protocol_sha256": file_hash(args.protocol),
              "script_sha256": file_hash(__file__), "sources": sources,
              "decoder": {"python": sys.version.split()[0], "pillow": pillow_version,
                          "jpeg": pillow_features.version("jpg"),
                          "libjpeg_turbo": pillow_features.version_feature("libjpeg_turbo")
                              if pillow_features.check_feature("libjpeg_turbo") else None},
              "limitations": protocol["limitations"], "comparisons": {}}
    for condition in protocol["training_conditions"]:
        training = groups[f"train_{condition}"]
        for split in protocol["evaluation_endpoints"]:
            evaluation = groups[f"eval_{split}"]
            summary = summarize_overlap(training, evaluation, cache, protocol["thresholds_inclusive"])
            if all("app" in row for row in training + evaluation):
                seen_apps = {row["app"] for row in training}
                summary["instructions_with_recorded_app_name_seen_in_training"] = sum(row["app"] in seen_apps for row in evaluation)
            report["comparisons"][f"{condition}/{split}"] = summary
    write_json(output, report)
    print(f"Audited {len(cache)} unique decoded images; retained all fixed examples")


if __name__ == "__main__":
    main()
