"""Build an auditable click-only dataset without synthetic completion labels."""

import argparse
from collections import Counter
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import sys
import zipfile

from PIL import Image

LOG = logging.getLogger(__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def screenshot_hash(image):
    """Hash decoded pixels so renamed or metadata-only copies stay together."""
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def partition_sessions(groups, seed, val_fraction):
    groups = sorted(set(groups))
    if len(groups) < 2 or not 0 < val_fraction < 1:
        raise ValueError("Need at least two sessions and 0 < val_fraction < 1")
    random.Random(seed).shuffle(groups)
    n_val = max(1, min(len(groups) - 1, round(len(groups) * val_fraction)))
    return set(groups[n_val:]), set(groups[:n_val])


def split_samples(samples, seed=42, val_fraction=0.2):
    train_groups, val_groups = partition_sessions(
        [row["session"] for row in samples], seed, val_fraction
    )
    val = [r for r in samples if r["session"] in val_groups]
    val_hashes = {r["image_sha256"] for r in val}
    train = [r for r in samples if r["session"] in train_groups
             and r["image_sha256"] not in val_hashes]
    return train, val


def trace_samples(trace, session, counts):
    """Only physical clicks are labels; input/done actions never drop a trace."""
    data = json.loads((trace / "actions.json").read_text(encoding="utf-8"))
    reacts = json.loads((trace / "react.json").read_text(encoding="utf-8"))
    actions = data.get("actions", [])
    if len(actions) != len(reacts):
        counts["unaligned_traces"] += 1
        return []
    rows = []
    for index, (action, react) in enumerate(zip(actions, reacts), 1):
        if action.get("type") != "click" or react.get("function", {}).get("name") != "click":
            counts["non_click_steps"] += 1
            continue
        parameters = react["function"].get("parameters", {})
        description = parameters.get("target_element")
        description_source = "semantic_target"
        if not description:
            box = parameters.get("box", {})
            description = box.get("text") or box.get("content_desc")
            description_source = "hierarchy_label"
        image_path = trace / f"{index}.jpg"
        if not isinstance(description, str) or not description.strip() or not image_path.is_file():
            counts["missing_click_evidence"] += 1
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        x, y = action.get("position_x"), action.get("position_y")
        if (not isinstance(x, (int, float)) or not isinstance(y, (int, float))
                or not math.isfinite(x) or not math.isfinite(y)
                or not 0 <= x < width or not 0 <= y < height):
            counts["invalid_click_coordinates"] += 1
            continue
        bbox = action.get("bounds")
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)
                or not (0 <= bbox[0] <= x <= bbox[2] <= width
                        and 0 <= bbox[1] <= y <= bbox[3] <= height
                        and bbox[0] < bbox[2] and bbox[1] < bbox[3])):
            counts["invalid_click_bounds"] += 1
            continue
        digest = screenshot_hash(image)
        rows.append({
            "id": hashlib.sha256(f"{digest}:{description}:{x}:{y}".encode()).hexdigest(),
            "image": str(image_path.resolve()), "image_sha256": digest,
            "instruction": description.strip(),
            "point": [round(x / width * 1000), round(y / height * 1000)],
            "point_pixels": [x, y], "image_size": [width, height],
            "bbox": [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height],
            "source": str(trace.resolve()), "session": session,
            "app": data.get("app_name", "unknown"), "step": index,
            "label_source": "executed_click", "description_source": description_source,
            "semantic_completion": "unverified",
        })
    return rows


def prepare(args):
    root = Path(args.source).resolve()
    if args.collection == "autosearch":
        paths_dirs = list(root.glob("single/*/paths")) + list(root.glob("ablation/*/E0_full/run_*/data/paths"))
    else:
        paths_dirs = (list(root.glob("model_vs_random/*/random_dfs/run_*/data/paths"))
                      + list(root.glob("model_vs_random/*/random_dfs/run_*/paths")))
    counts = Counter()
    samples, seen = [], set()
    for paths_dir in sorted(paths_dirs):
        traces = sorted(p for p in paths_dir.glob("path_*") if p.is_dir())
        random.Random(f"{args.seed}:{paths_dir.relative_to(root)}").shuffle(traces)
        for trace in traces[:args.max_traces_per_session]:
            if not (trace / "actions.json").is_file() or not (trace / "react.json").is_file():
                counts["missing_trace_files"] += 1
                continue
            counts["traces_read"] += 1
            session = paths_dir.relative_to(root).as_posix()
            for row in trace_samples(trace, session, counts):
                if row["id"] in seen:
                    counts["duplicate_samples"] += 1
                    continue
                seen.add(row["id"])
                samples.append(row)
        LOG.info("Read session %s; unique samples=%d", paths_dir.relative_to(root), len(samples))
    train, val = split_samples(samples, args.seed, args.val_fraction)
    random.Random(args.seed).shuffle(train)
    random.Random(args.seed).shuffle(val)
    # Round-robin sampling prevents a large app from consuming the entire pilot.
    def balanced(rows, limit):
        groups = {}
        for row in rows:
            groups.setdefault(row["app"], []).append(row)
        output = []
        while groups and len(output) < limit:
            for app in sorted(list(groups)):
                output.append(groups[app].pop())
                if not groups[app]:
                    del groups[app]
                if len(output) >= limit:
                    break
        return output
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh dataset output directory")
    train = balanced(train, args.train_limit)
    val = balanced(val, args.val_limit)
    if not train or not val:
        raise ValueError("Empty split after leakage filtering; inspect source sessions")
    write_json(output / "train.json", train)
    write_json(output / "validation.json", val)
    write_json(output / "manifest.json", {
        "seed": args.seed, "collection": args.collection, "counts": dict(counts),
        "train_count": len(train), "validation_count": len(val),
        "train_apps": dict(Counter(r["app"] for r in train)),
        "validation_apps": dict(Counter(r["app"] for r in val)),
        "split": "session first; remove all validation screenshot hashes from training",
        "train_sha256": file_hash(output / "train.json"),
        "validation_sha256": file_hash(output / "validation.json"),
        "limitations": ["Legacy traces have no independent semantic acceptance labels.",
                        "Exact pixel deduplication does not detect all near-duplicate UI states."],
    })
    LOG.info("Saved train=%d validation=%d to %s", len(train), len(val), output)


def xywh_box(box, width, height):
    x, y, w, h = box
    # One original v2 annotation extends one pixel beyond the right edge.
    # Clipping preserves point-in-box results for valid on-screen predictions.
    if not (w > 0 and h > 0 and 0 <= x < width and 0 <= y < height
            and x + w <= width + 1 and y + h <= height + 1):
        raise ValueError(f"Invalid ScreenSpot xywh box {box} for {width}x{height}")
    return [x / width, y / height, min(x + w, width) / width, min(y + h, height) / height]


def screenspot(args):
    """The original ScreenSpot/v2 annotations use pixel [x,y,width,height]."""
    source = Path(args.source)
    annotations = json.loads((source / "screenspot_mobile_v2.json").read_text(encoding="utf-8"))
    selected = list(range(len(annotations)))
    random.Random(args.seed).shuffle(selected)
    selected = selected[:args.limit]
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh benchmark output directory")
    rows = []
    with zipfile.ZipFile(source / "screenspotv2_image.zip") as archive:
        names = {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}
        for index in selected:
            item = annotations[index]
            name = item["img_filename"]
            destination = output / "images" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(names[name]))
            with Image.open(destination) as source_image:
                image = source_image.convert("RGB")
            x, y, w, h = item["bbox"]
            clipped = x + w > image.width or y + h > image.height
            if clipped:
                LOG.warning("Clipping one-pixel annotation overflow: mobile example %d", index)
            rows.append({"id": f"screenspot-v2-mobile-{index}", "image": str(destination.resolve()),
                         "image_sha256": screenshot_hash(image), "instruction": item["instruction"],
                         "bbox": xywh_box(item["bbox"], *image.size),
                         "source_bbox_xywh": item["bbox"], "bbox_clipped_to_image": clipped,
                         "platform": item["data_source"], "element_type": item["data_type"]})
    write_json(output / "test.json", rows)
    write_json(output / "manifest.json", {
        "dataset": "os-copilot/ScreenSpot-v2", "revision": args.revision,
        "split": "mobile", "seed": args.seed, "count": len(rows), "total_mobile": len(annotations),
        "annotation_sha256": file_hash(source / "screenspot_mobile_v2.json"),
        "test_sha256": file_hash(output / "test.json"), "selected_indices": selected,
        "metric": "predicted point inside ground truth xywh box; invalid output is incorrect",
        "clipped_one_pixel_boxes": sum(r["bbox_clipped_to_image"] for r in rows),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("prepare")
    local.add_argument("--source", default="auto_explore/results")
    local.add_argument("--collection", choices=["autosearch", "random_dfs"], default="autosearch")
    local.add_argument("--output", required=True)
    local.add_argument("--seed", type=int, default=42)
    local.add_argument("--val-fraction", type=float, default=0.2)
    local.add_argument("--max-traces-per-session", type=int, default=100)
    local.add_argument("--train-limit", type=int, default=512)
    local.add_argument("--val-limit", type=int, default=64)
    local.set_defaults(handler=prepare)
    public = commands.add_parser("screenspot")
    public.add_argument("--source", required=True)
    public.add_argument("--output", required=True)
    public.add_argument("--revision", default="5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c")
    public.add_argument("--seed", type=int, default=42)
    public.add_argument("--limit", type=int, default=100)
    public.set_defaults(handler=screenspot)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    args.handler(args)


if __name__ == "__main__":
    main()
