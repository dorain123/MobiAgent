"""Check a pinned public source's pairing and image headers without model inference."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image

from collect.grounding_dataset import file_hash, write_json

REVISION = "727c857bcf7cf3b4077773aefd6e3ab8295c0ed7"
QUERY_TYPES = {"direct_query", "relational_query"}


def audit_source(source):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    source = Path(source)
    metadata = json.loads((source / "provider_metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((source / "download_manifest.json").read_text(encoding="utf-8"))
    if metadata["sha"] != REVISION or manifest["revision"] != REVISION:
        raise ValueError("Source revision differs")
    files = [item for item in metadata["siblings"] if item["rfilename"].endswith(".parquet")]
    if {item["rfilename"] for item in files} != {f"data/eval-{index:05}-of-00004.parquet" for index in range(4)}:
        raise ValueError("All four declared source files are required")
    checked = {}
    for item in files:
        path = source / item["rfilename"]
        actual = file_hash(path)
        if actual != item["lfs"]["sha256"] or path.stat().st_size != item["size"]:
            raise ValueError("Source file differs from provider's pinned size/hash")
        checked[item["rfilename"]] = {"sha256": actual, "bytes": path.stat().st_size}
    conditions, formats, modes, sizes = Counter(), Counter(), Counter(), Counter()
    tasks, contexts, original_images = set(), set(), defaultdict(set)
    pairs = defaultdict(dict)
    invalid_boxes, empty_instructions, original_rows, outside, partial_outside = 0, 0, 0, 0, 0
    widths, heights, duplicate_queries = [], [], 0
    for item in files:
        parquet = pq.ParquetFile(source / item["rfilename"])
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                variant, query = row["visual_variant"], row["instruction_type"]
                if query not in QUERY_TYPES:
                    raise ValueError("Unknown query class must be inspected")
                conditions[(variant, query)] += 1
                task, step = row["task_id"], row["step_index"]
                tasks.add(task)
                contexts.add((task, step))
                empty_instructions += not isinstance(row["instruction"], str) or not row["instruction"].strip()
                box = json.loads(row["gt_bbox"])
                valid = (isinstance(box, list) and len(box) == 4
                         and all(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) for value in box)
                         and box[2] > 0 and box[3] > 0)
                invalid_boxes += not valid
                data = row["screenshot"]["bytes"]
                if not data:
                    raise ValueError("Missing embedded source image")
                encoded_hash = hashlib.sha256(data).hexdigest()
                key = (task, step, variant)
                duplicate_queries += query in pairs[key]
                pairs[key][query] = (encoded_hash, box)
                if variant != "original":
                    continue
                original_rows += 1
                original_images[encoded_hash].add(task)
                with Image.open(BytesIO(data)) as image:
                    formats[image.format] += 1
                    modes[image.mode] += 1
                    sizes[f"{image.width}x{image.height}"] += 1
                    if valid:
                        x, y, width, height = box
                        widths.append(width)
                        heights.append(height)
                        outside += x + width <= 0 or y + height <= 0 or x >= image.width or y >= image.height
                        partial_outside += not (0 <= x and 0 <= y and x + width <= image.width and y + height <= image.height)
    incomplete = sum(set(pair) != QUERY_TYPES for pair in pairs.values())
    mismatched = sum(pair["direct_query"] != pair["relational_query"] for pair in pairs.values() if set(pair) == QUERY_TYPES)
    original_pairs = sum(variant == "original" for _, _, variant in pairs)
    issues = invalid_boxes + empty_instructions + duplicate_queries + incomplete + mismatched
    return {
        "status": "source_structure_checked_no_model_evaluation" if not issues else "source_pairing_or_label_issues_require_inspection",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "dataset": "figai/GUI-Perturbed", "revision": REVISION,
        "provider_metadata_sha256": file_hash(source / "provider_metadata.json"), "source_files": checked,
        "reader": {"pyarrow": pa.__version__, "pillow": Image.__version__, "cpu_threads": 1},
        "total_rows": sum(conditions.values()), "unique_source_tasks": len(tasks), "unique_task_step_contexts": len(contexts),
        "condition_rows": [{"visual_variant": variant, "instruction_type": query, "rows": count}
                           for (variant, query), count in sorted(conditions.items())],
        "pair_checks": {"context_visual_pairs": len(pairs), "original_context_pairs": original_pairs,
                        "duplicate_query_keys": duplicate_queries, "incomplete_query_pairs": incomplete,
                        "encoded_image_or_box_mismatches": mismatched, "invalid_boxes": invalid_boxes,
                        "empty_instructions": empty_instructions},
        "original_images": {"rows": original_rows, "unique_encoded_images": len(original_images),
                            "encoded_images_shared_by_multiple_tasks": sum(len(value) > 1 for value in original_images.values()),
                            "format_counts": dict(formats), "mode_counts": dict(modes), "size_counts": dict(sizes),
                            "target_width_range_pixels": [min(widths), max(widths)] if widths else None,
                            "target_height_range_pixels": [min(heights), max(heights)] if heights else None,
                            "fully_outside_boxes": outside, "boxes_extending_outside_image": partial_outside},
        "limitations": [
            "No new model predictions, training, semantic human ratings or evaluation protocol registration.",
            "Pair checks use unchanged provider instructions, encoded image bytes and numeric boxes; they do not authenticate instruction semantics.",
            "Original-image format/size checks read headers, not decoded-pixel overlap or semantic readability. Encoded-image identity is not a general pixel-deduplication test.",
            "Visual and query variants share task/step sources; rows and pairs are not independent scenes. Source/pretraining overlap and resolution/anchor visibility remain unverified.",
            "Every source row is counted; no model-outcome filtering or label correction is applied."
        ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Preserve source-audit versions")
    report = audit_source(args.source)
    report["script_sha256"] = file_hash(__file__)
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ["status", "total_rows", "unique_source_tasks", "unique_task_step_contexts", "pair_checks", "original_images"]}))


if __name__ == "__main__":
    main()
