"""Export explicitly unverified grounding candidates and audit pilot observations."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageStat

from collect.grounding_dataset import file_hash, screenshot_hash, trace_samples


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def single_step_samples(trace, session, counts):
    data = json.loads((trace / "actions.json").read_text(encoding="utf-8"))
    reacts = json.loads((trace / "react.json").read_text(encoding="utf-8"))
    actions = data.get("actions", [])
    if len(actions) != 1 or len(reacts) != 1:
        counts["unaligned_single_step"] += 1
        return []
    action, react = actions[0], reacts[0]
    if action.get("type") != "click" or react.get("function", {}).get("name") != "click":
        counts["non_click_steps"] += 1
        return []
    index = int(trace.name.removeprefix("step_"))
    image_path = trace / f"{index}.jpg"
    parameters = react["function"].get("parameters", {})
    description = parameters.get("target_element")
    description_source = "semantic_target"
    if not description:
        box = parameters.get("box", {})
        description = box.get("text") or box.get("content_desc")
        description_source = "hierarchy_label"
    if not isinstance(description, str) or not description.strip() or not image_path.is_file():
        counts["missing_click_evidence"] += 1
        return []
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    x, y = action.get("position_x"), action.get("position_y")
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in [x, y])
            or not (0 <= x < width and 0 <= y < height)):
        counts["invalid_click_coordinates"] += 1
        return []
    bbox = action.get("bounds")
    if (not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox)
            or not (0 <= bbox[0] <= x <= bbox[2] <= width and 0 <= bbox[1] <= y <= bbox[3] <= height
                    and bbox[0] < bbox[2] and bbox[1] < bbox[3])):
        counts["invalid_click_bounds"] += 1
        return []
    digest = screenshot_hash(image)
    return [{"id": hashlib.sha256(f"{digest}:{description}:{x}:{y}".encode()).hexdigest(),
             "image": str(image_path.resolve()), "image_sha256": digest, "instruction": description.strip(),
             "point": [round(x / width * 1000), round(y / height * 1000)], "point_pixels": [x, y],
             "image_size": [width, height], "bbox": [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height],
             "source": str(trace.resolve()), "session": session, "app": data.get("app_name", "unknown"), "step": index,
             "label_source": "executed_click", "description_source": description_source, "semantic_completion": "unverified"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new conversion output version")
    args.output.mkdir(parents=True)
    images = args.output / "images"
    images.mkdir()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    binding = json.loads((args.episodes / "input_binding.json").read_text(encoding="utf-8"))
    if binding["manifest_sha256"] != file_hash(args.manifest) or binding["warmup"]:
        raise ValueError("Frozen pilot binding mismatch or warmup is not formal pilot data")
    counts = Counter()
    candidates = {}
    episodes = []
    observation_counts = Counter()
    click_geometry = Counter()
    all_images = set()
    for expected in manifest["episodes"]:
        folder = args.episodes / expected["episode_id"]
        record_path = folder / "episode.json"
        if not record_path.exists():
            counts["unattempted_episodes"] += 1
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if any(record.get(field) != expected[field] for field in ["task", "parameters", "seed", "app"]):
            raise ValueError("Episode does not match its frozen task/parameters")
        episodes.append({key: record.get(key) for key in ["episode_id", "task", "status", "oracle_success", "model_calls", "complete_paths",
                                                         "partial_paths", "observed_action_records", "elapsed_seconds", "teardown"]})
        for action_folder in sorted((folder / "observed_actions").glob("action_*")):
            action_path = action_folder / "action.json"
            if not action_path.exists():
                observation_counts["action_folders_missing_json"] += 1
                continue
            action_record = json.loads(action_path.read_text(encoding="utf-8"))
            observation_counts[action_record["status"]] += 1
            before = action_path.parent / "before.png"
            if not before.exists():
                observation_counts["missing_before_image"] += 1
                continue
            with Image.open(before) as source:
                image = source.convert("RGB")
            interior = image.crop((int(.1 * image.width), int(.1 * image.height), int(.9 * image.width), int(.9 * image.height)))
            if max(ImageStat.Stat(interior).stddev) < .5:
                observation_counts["near_uniform_interior_before_frames"] += 1
            all_images.add(screenshot_hash(image))
            if action_record["status"] == "executed" and not (action_path.parent / "after.png").exists():
                observation_counts["executed_missing_after_image"] += 1
            action = action_record["action"]
            if action["action_type"] != "click" or action_record["status"] != "executed":
                continue
            click_geometry["executed_clicks"] += 1
            x, y = action["x"], action["y"]
            if not (0 <= x < image.width and 0 <= y < image.height):
                click_geometry["out_of_image"] += 1
                continue
            elements = json.loads((action_path.parent / "before_elements.json").read_text(encoding="utf-8"))
            matches = set()
            for element in elements:
                box = element.get("bbox_pixels")
                if (not box or element.get("is_visible") is False or element.get("is_enabled") is False
                        or not (element.get("is_clickable") or element.get("is_editable") or element.get("is_long_clickable"))):
                    continue
                if (0 <= box["x_min"] <= x <= box["x_max"] <= image.width
                        and 0 <= box["y_min"] <= y <= box["y_max"] <= image.height):
                    matches.add(tuple(box[key] for key in ["x_min", "y_min", "x_max", "y_max"]))
            click_geometry["with_interactive_box" if matches else "without_interactive_box"] += 1
            if len(matches) > 1:
                click_geometry["multiple_nested_interactive_boxes"] += 1
        for kind in ["paths", "partial_paths", "steps"]:
            pattern = "step_*" if kind == "steps" else "path_*"
            for trace in sorted((folder / kind).glob(pattern)):
                if not trace.is_dir():
                    continue
                if not (trace / "actions.json").exists() or not (trace / "react.json").exists():
                    counts["missing_trace_json"] += 1
                    continue
                reader = single_step_samples if kind == "steps" else trace_samples
                for row in reader(trace, expected["episode_id"], counts):
                    counts["candidate_occurrences"] += 1
                    if row["id"] in candidates:
                        counts["repeated_prefix_or_candidate"] += 1
                        membership = candidates[row["id"]]["source_episode_ids"]
                        if expected["episode_id"] not in membership:
                            membership.append(expected["episode_id"])
                        if kind not in candidates[row["id"]]["source_evidence_kinds"]:
                            candidates[row["id"]]["source_evidence_kinds"].append(kind)
                        continue
                    original_image = Path(row["image"])
                    with Image.open(original_image) as source:
                        canonical = source.convert("RGB")
                    interior = canonical.crop((int(.1 * canonical.width), int(.1 * canonical.height), int(.9 * canonical.width), int(.9 * canonical.height)))
                    near_uniform = max(ImageStat.Stat(interior).stddev) < .5
                    if screenshot_hash(canonical) != row["image_sha256"]:
                        raise ValueError("Conversion image changed")
                    image_path = images / (row["image_sha256"] + ".png")
                    if not image_path.exists():
                        canonical.save(image_path)
                    row.update(image=str(image_path.resolve()), source_image_file_sha256=file_hash(original_image),
                               source_episode_ids=[expected["episode_id"]], source_dataset="AndroidWorld_AutoSearch_technical_pilot",
                               task_template=expected["task"], task_instance_sha256=hashlib.sha256(json.dumps(expected["parameters"], sort_keys=True).encode()).hexdigest(),
                               task_oracle_success=record.get("oracle_success"), split_eligibility="pilot_excluded_from_final_test",
                               semantic_completion="unverified", instruction_quality="not_human_validated",
                               visual_quality_flags=["near_uniform_interior"] if near_uniform else [], source_evidence_kinds=[kind])
                    candidates[row["id"]] = row
    rows = list(candidates.values())
    write_json(args.output / "grounding_candidates.json", rows)
    report = {
        "status": "automatic_geometry_and_pipeline_audit_not_semantic_quality_certification",
        "manifest_sha256": file_hash(args.manifest), "input_binding_sha256": file_hash(args.episodes / "input_binding.json"),
        "converter_sha256": file_hash(__file__), "planned_episodes": len(manifest["episodes"]), "recorded_episodes": len(episodes),
        "unique_hidden_task_goal_strings": len({item["hidden_task_goal"] for item in manifest["episodes"] if "hidden_task_goal" in item}),
        "episode_statuses": dict(Counter(row["status"] for row in episodes)), "episodes": episodes,
        "oracle_observed_episodes": sum(row["oracle_success"] is not None for row in episodes),
        "incidental_complete_task_successes": sum(row["oracle_success"] == 1 for row in episodes),
        "observation_record_counts": dict(observation_counts), "executed_click_geometry": dict(click_geometry),
        "unique_pre_action_pixel_fingerprints": len(all_images), "conversion_counts": dict(counts),
        "unique_grounding_candidates": len(rows), "unique_candidate_instruction_strings": len({row["instruction"] for row in rows}),
        "candidate_instructions_containing_CJK": sum(bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", row["instruction"])) for row in rows),
        "near_uniform_candidate_images_flagged_not_automatically_removed": sum("near_uniform_interior" in row["visual_quality_flags"] for row in rows),
        "grounding_candidates_sha256": file_hash(args.output / "grounding_candidates.json"),
        "decoder": {"canonical_output": "RGB PNG to preserve the chosen collection decoder pixels across training environments",
                    "source_decoder": Image.__version__},
        "limits": ["Free exploration never receives the hidden task goal; incidental oracle rate is not task-conditioned policy success.",
                   "A click in a UI box does not prove the instruction is supported or unique, nor task completion.",
                   "Complete DFS paths and controller done labels are not independent oracle success.",
                   "Duplicate prefixes are counted separately from unique candidate supervision; original observations remain intact.",
                   "This technical pilot is not a held-out benchmark or a human semantic evaluation."],
    }
    write_json(args.output / "quality_report.json", report)
    print(json.dumps({key: report[key] for key in ["recorded_episodes", "episode_statuses", "incidental_complete_task_successes", "unique_grounding_candidates", "executed_click_geometry"]}), flush=True)


if __name__ == "__main__":
    main()
