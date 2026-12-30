"""Prepare a fixed small human-demonstration reference from official AndroidControl."""

import argparse
import base64
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time

from PIL import Image
import requests

from collect.grounding_dataset import file_hash, screenshot_hash, write_json
from collect.run_grounding_study import read_json


def download_object(name, generation, size, md5_base64, assets):
    """Resume bounded HTTP ranges of a public generation, then verify the full object."""
    destination = assets / Path(name).name
    partial = destination.with_suffix(destination.suffix + ".partial")
    if not destination.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError("Partial source exceeds pinned object size")
        while offset < size:
            end = min(size - 1, offset + 32 * 1024 * 1024 - 1)
            for attempt in range(3):
                try:
                    response = requests.get(f"https://storage.googleapis.com/gresearch/{name}",
                        params={"generation": generation}, headers={"Range": f"bytes={offset}-{end}"}, timeout=(30, 120))
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError("Source did not honor the pinned byte range")
                    if len(response.content) != end - offset + 1:
                        raise ValueError("Incomplete source byte range")
                    break
                except requests.RequestException as error:
                    print(f"Source range attempt {attempt + 1} failed: {type(error).__name__}", flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(2)
            with partial.open("ab") as stream:
                stream.write(response.content)
            offset = end + 1
            if offset % (128 * 1024 * 1024) == 0 or offset == size:
                print(f"Downloaded {destination.name}: {offset}/{size} bytes", flush=True)
        candidate = partial
    else:
        candidate = destination
    if candidate.stat().st_size != size:
        raise ValueError("Source size differs from pinned generation")
    digest = hashlib.md5()
    with candidate.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if base64.b64encode(digest.digest()).decode() != md5_base64:
        raise ValueError("Full source MD5 differs from official object metadata")
    if candidate != destination:
        partial.replace(destination)
    return destination


def human_click(instruction, action, png, episode, step):
    if action.get("action_type") != "click":
        return None, "non_click"
    if not isinstance(instruction, str) or not instruction.strip():
        return None, "empty_instruction"
    point = [action.get("x"), action.get("y")]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point):
        return None, "invalid_coordinates"
    with Image.open(io.BytesIO(png)) as source:
        if source.format != "PNG":
            raise ValueError("Official screenshot is not the documented PNG encoding")
        image = source.convert("RGB")
    if not all(0 <= value < bound for value, bound in zip(point, image.size)):
        return None, "outside_image"
    return {"id": f"androidcontrol-episode-{episode}-step-{step}",
        "image_sha256": screenshot_hash(image), "image_size": list(image.size),
        "instruction": instruction.strip(), "point_pixels": point,
        "point": [round(value / bound * 1000) for value, bound in zip(point, image.size)],
        "source_dataset": "GoogleResearch/AndroidControl", "source_episode_id": episode,
        "source_step": step, "instruction_origin": "published_human_step_instruction",
        "label_source": "published_human_click", "semantic_completion": "unverified"}, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="research/acl/experiments_v4.json")
    parser.add_argument("--assets", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan, output, assets = read_json(args.plan), Path(args.output), Path(args.assets)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Keep prepared cohorts versioned")
    assets.mkdir(parents=True, exist_ok=True)
    source = plan["human_source"]
    split_file = download_object(source["split_file"], source["split_generation"], source["split_size"], source["split_md5_base64"], assets)
    shard = download_object(source["shard"], source["shard_generation"], source["shard_size"], source["shard_md5_base64"], assets)
    splits = {name: set(map(int, values)) for name, values in read_json(split_file).items()}
    if any(splits[a] & splits[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise ValueError("Official episode splits overlap")
    excluded = {row["image_sha256"] for path in source["exclude_manifests"] for row in read_json(path)}
    # Parsing does not require a GPU and must not compete with the training process.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf

    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    counts, seen_images, reservoir = Counter(), set(), []
    rng, limit = random.Random(source["selection_seed"]), plan["training_examples"]
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    for raw in tf.compat.v1.io.tf_record_iterator(str(shard), options=options):
        counts["source_episodes"] += 1
        features = tf.train.Example.FromString(raw).features.feature
        episode = int(features["episode_id"].int64_list.value[0])
        if episode not in splits["train"]:
            counts["excluded_non_train_episodes"] += 1
            continue
        counts["train_episodes"] += 1
        actions = features["actions"].bytes_list.value
        instructions = features["step_instructions"].bytes_list.value
        screenshots = features["screenshots"].bytes_list.value
        if len(actions) != len(instructions) or len(screenshots) != len(actions) + 1:
            raise ValueError("Official episode does not have the documented pre-action alignment")
        for step, (action, instruction) in enumerate(zip(actions, instructions)):
            counts["train_actions"] += 1
            row, reason = human_click(instruction.decode("utf-8"), json.loads(action), screenshots[step], episode, step)
            if reason:
                counts[reason] += 1
                continue
            digest = row["image_sha256"]
            if digest in excluded:
                counts["excluded_evaluation_screenshots"] += 1
                continue
            if digest in seen_images:
                counts["duplicate_eligible_screenshot"] += 1
                continue
            seen_images.add(digest)
            counts["eligible_unique_screenshots"] += 1
            index = len(reservoir) if len(reservoir) < limit else rng.randrange(counts["eligible_unique_screenshots"])
            if index < limit:
                item = (row, screenshots[step])
                if index == len(reservoir):
                    reservoir.append(item)
                else:
                    reservoir[index] = item
        if counts["source_episodes"] % 100 == 0:
            print(f"Scanned {counts['source_episodes']} episodes; eligible={len(seen_images)}", flush=True)
    if len(reservoir) != limit:
        raise ValueError("The prespecified shard does not provide enough eligible training examples")
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir()
    rows = []
    for row, png in sorted(reservoir, key=lambda item: (item[0]["source_episode_id"], item[0]["source_step"])):
        image = images / f"{row['image_sha256']}.png"
        image.write_bytes(png)
        rows.append({**row, "image": str(image.resolve())})
    write_json(output / "train.json", rows)
    write_json(output / "manifest.json", {"status": "completed", "examples": len(rows), "counts": dict(counts),
        "plan_sha256": file_hash(args.plan), "script_sha256": file_hash(__file__),
        "official_source": source, "source_shard_sha256": file_hash(shard), "split_file_sha256": file_hash(split_file),
        "train_sha256": file_hash(output / "train.json"), "parser_tensorflow": tf.__version__,
        "scope": "Human-instruction click subset of official training episodes in one fixed shard; full shard CRC-checked by TFRecord reader; no model or GPU used"})
    print(f"Prepared exactly {len(rows)} human-demonstration training examples", flush=True)


if __name__ == "__main__":
    main()
