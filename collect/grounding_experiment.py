"""Train a small Qwen-VL LoRA and evaluate click grounding locally."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from collect.grounding_dataset import file_hash, screenshot_hash, write_json

LOG = logging.getLogger(__name__)
MODEL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def prompt(instruction, image_size=None):
    if image_size:
        width, height = image_size
        return ("Locate the UI element described below in the screenshot. "
                'Return only JSON {"point": [x, y]}. '
                f"The screenshot is {width} pixels wide and {height} pixels tall. "
                "Coordinates must be in screenshot pixels, with (0, 0) at the top-left.\n"
                f"Element: {instruction}")
    return ("Locate the UI element described below in the screenshot. "
            'Return only JSON {"point": [x, y]}. '
            "Coordinates must be normalized integers from 0 to 1000, "
            "with (0, 0) at the top-left and (1000, 1000) at the bottom-right.\n"
            f"Element: {instruction}")


def parse_point(text, width=1000, height=1000):
    # Accept fenced JSON too; never invent a point for malformed generations.
    match = re.search(r'"point(?:_2d)?"\s*:\s*(\[[^\]]*\])', text)
    if not match:
        return None
    point = json.loads(match.group(1))
    if (len(point) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                 and math.isfinite(v) and 0 <= v <= limit
                                 for v, limit in zip(point, [width, height]))):
        return None
    return [point[0] / width, point[1] / height]


def inside(point, bbox):
    return bool(point is not None and bbox[0] <= point[0] <= bbox[2]
                and bbox[1] <= point[1] <= bbox[3])


def scale_point(point, original_size, input_size):
    if len(point) != 2 or not all(0 <= v < size for v, size in zip(point, original_size)):
        raise ValueError("Click outside the original screenshot")
    return [min(size - 1, round(value / original * size))
            for value, original, size in zip(point, original_size, input_size)]


def paired_statistics(before, after, seed=42, repetitions=10000):
    if len(before) != len(after) or not before:
        raise ValueError("Paired nonempty results required")
    if len({r["id"] for r in before}) != len(before):
        raise ValueError("Duplicate example IDs")
    after_by_id = {r["id"]: r for r in after}
    if len(after_by_id) != len(after) or set(after_by_id) != {r["id"] for r in before}:
        raise ValueError("Evaluation example IDs differ")
    groups = {}
    differences = []
    for row in before:
        other = after_by_id[row["id"]]
        for field in ["image_sha256", "instruction_sha256", "bbox", "coordinate_space", "input_size"]:
            if row.get(field) != other.get(field):
                raise ValueError(f"Evaluation evidence differs for {row['id']}: {field}")
        difference = int(other["correct"]) - int(row["correct"])
        differences.append(difference)
        groups.setdefault(row.get("image_sha256", row["id"]), []).append(difference)
    clusters = list(groups.values())
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(repetitions):
        selected = rng.choices(clusters, k=len(clusters))
        bootstrap.append(sum(sum(group) for group in selected) / sum(map(len, selected)))
    bootstrap.sort()
    return {"n": len(before), "base_accuracy": sum(r["correct"] for r in before) / len(before),
            "adapter_accuracy": sum(r["correct"] for r in after) / len(after),
            "delta": sum(differences) / len(differences),
            "paired_bootstrap_95_percent_ci": [bootstrap[int(repetitions * 0.025)],
                                                bootstrap[int(repetitions * 0.975)]],
            "improved_examples": differences.count(1), "regressed_examples": differences.count(-1),
            "bootstrap_unit": "screenshot", "screenshot_clusters": len(clusters)}


def make_inputs(processor, row, *, training=False, coordinate_space="normalized"):
    from PIL import Image
    with Image.open(row["image"]) as source:
        image = source.convert("RGB")
    if screenshot_hash(image) != row["image_sha256"]:
        raise ValueError("Screenshot changed since dataset export")
    original_size = image.size
    image_size = None
    if coordinate_space == "pixels":
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        height, width = smart_resize(image.height, image.width, factor=28,
                                     min_pixels=processor.image_processor.min_pixels,
                                     max_pixels=processor.image_processor.max_pixels)
        image = image.resize((width, height), resample=processor.image_processor.resample)
        image_size = image.size
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt(row["instruction"], image_size)}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix_inputs = processor(text=[prefix], images=[image], return_tensors="pt")
    if image_size:
        grid = prefix_inputs["image_grid_thw"][0].tolist()
        if [grid[2] * 14, grid[1] * 14] != list(image_size):
            raise ValueError("Processor resized the native-coordinate training/evaluation image again")
    if not training:
        return prefix_inputs
    if coordinate_space == "pixels":
        if list(original_size) != row["image_size"]:
            raise ValueError("Training screenshot dimensions changed")
        target_point = scale_point(row["point_pixels"], original_size, image_size)
    else:
        target_point = row["point"]
    messages.append({"role": "assistant", "content": json.dumps({"point": target_point})})
    full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[full], images=[image], return_tensors="pt")
    length = prefix_inputs["input_ids"].shape[1]
    if not inputs["input_ids"][0, :length].equal(prefix_inputs["input_ids"][0]):
        raise ValueError("Prompt token boundary changed; refusing incorrect loss masking")
    labels = inputs["input_ids"].clone()
    labels[:, :length] = -100
    if not (labels != -100).any():
        raise ValueError("No answer tokens")
    inputs["labels"] = labels
    return inputs


def load_model(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU")
    torch.set_num_threads(4)
    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(
        args.model, revision=args.revision, local_files_only=True,
        min_pixels=64 * 28 * 28, max_pixels=args.max_pixels, use_fast=False,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda")
    return model, processor


def environment(args):
    import torch
    return {"model": args.model, "model_id": args.model_id, "revision": args.revision, "seed": args.seed,
            "max_pixels": args.max_pixels, "gpu": torch.cuda.get_device_name(0),
            "precision": "bfloat16", "quantization": None, "torch_cuda": torch.version.cuda,
            "attention": "sdpa", "bitsandbytes_cuda_version": os.getenv("BNB_CUDA_VERSION", ""),
            "coordinate_space": getattr(args, "coordinate_space", "normalized"),
            "versions": {n: importlib.metadata.version(n) for n in
                         ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "Pillow"]}}


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh training output directory")
    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))
    if not rows or not all("point" in r for r in rows):
        raise ValueError("Need nonempty click training data")
    if args.coordinate_space == "pixels" and not all("point_pixels" in r and "image_size" in r for r in rows):
        raise ValueError("Native pixel training requires original click coordinates and image_size; rebuild the dataset")
    if args.steps < 1 or args.accumulation < 1 or args.rank < 1 or args.learning_rate <= 0:
        raise ValueError("Training steps, accumulation, rank and learning rate must be positive")
    if args.exclude:
        excluded = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
        excluded_hashes = {r["image_sha256"] for r in excluded}
        if any(r["image_sha256"] in excluded_hashes for r in rows):
            raise ValueError("Training and excluded evaluation screenshots overlap")
    output.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    order = list(range(len(rows)))
    rng = random.Random(args.seed)
    rng.shuffle(order)
    elapsed_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    config = {**environment(args), "data_sha256": file_hash(args.data), "examples": len(rows),
              "steps": args.steps, "accumulation": args.accumulation, "rank": args.rank,
              "learning_rate": args.learning_rate, "batch_size": 1,
              "optimizer": {"name": "AdamW", "defaults": optimizer.defaults},
              "gradient_clip_norm": 1.0, "answer_only_loss": True,
              "target_modules": ["q_proj", "v_proj"], "lora_alpha": 2 * args.rank,
              "lora_dropout": 0.0,
              "trainable_parameters": sum(p.numel() for p in parameters)}
    if args.exclude:
        config["excluded_evaluation_sha256"] = file_hash(args.exclude)
    write_json(output / "config.json", config)
    optimizer.zero_grad(set_to_none=True)
    seen = 0
    with (output / "loss.jsonl").open("x", encoding="utf-8") as log:
        for step in range(args.steps):
            total_loss = 0.0
            for _ in range(args.accumulation):
                if seen and seen % len(rows) == 0:
                    rng.shuffle(order)
                row = rows[order[seen % len(rows)]]
                inputs = make_inputs(processor, row, training=True,
                                     coordinate_space=args.coordinate_space).to("cuda")
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                total_loss += loss.item()
                (loss / args.accumulation).backward()
                seen += 1
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"step": step + 1, "loss": total_loss / args.accumulation,
                      "examples_seen": seen, "elapsed_seconds": time.perf_counter() - elapsed_start,
                      "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "peak_reserved_vram_gib": torch.cuda.max_memory_reserved() / 2**30}
            log.write(json.dumps(record) + "\n")
            log.flush()
            LOG.info("step=%d/%d loss=%.4f elapsed=%.1fs peak=%.2fGiB", step + 1, args.steps,
                     record["loss"], record["elapsed_seconds"], record["peak_vram_gib"])
    model.save_pretrained(output / "adapter")
    processor.save_pretrained(output / "adapter")
    write_json(output / "completed.json", {**config, **record, "status": "completed"})


def evaluate(args):
    import torch
    from peft import PeftModel
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh evaluation output directory")
    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("Empty evaluation dataset")
    output.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    predictions = []
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            inputs = make_inputs(processor, row, coordinate_space=args.coordinate_space).to("cuda")
            grid = inputs["image_grid_thw"][0].tolist()
            input_size = [grid[2] * 14, grid[1] * 14]
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            text = processor.tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)
            try:
                point = (parse_point(text, *input_size) if args.coordinate_space == "pixels"
                         else parse_point(text))
            except json.JSONDecodeError:
                point = None
            result = {"id": row["id"], "image_sha256": row["image_sha256"],
                      "instruction_sha256": hashlib.sha256(row["instruction"].encode()).hexdigest(),
                      "coordinate_space": args.coordinate_space, "input_size": input_size,
                      "raw_output": text, "point": point, "correct": inside(point, row["bbox"]),
                      "bbox": row["bbox"], "platform": row.get("platform", row.get("app")),
                      "element_type": row.get("element_type")}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            predictions.append(result)
            if len(predictions) % 10 == 0:
                LOG.info("Evaluated %d/%d; correct=%d", len(predictions), len(rows),
                         sum(r["correct"] for r in predictions))
    groups = {}
    for field in ["platform", "element_type"]:
        groups[field] = {}
        for value in sorted({r[field] or "unknown" for r in predictions}):
            selected = [r for r in predictions if (r[field] or "unknown") == value]
            groups[field][value] = {"count": len(selected),
                                    "accuracy": sum(r["correct"] for r in selected) / len(selected)}
    valid_count = sum(r["point"] is not None for r in predictions)
    write_json(output / "summary.json", {
        **environment(args), "adapter": args.adapter, "data_sha256": file_hash(args.data),
        "count": len(rows), "correct": sum(r["correct"] for r in predictions),
        "accuracy": sum(r["correct"] for r in predictions) / len(rows),
        "invalid_predictions": sum(r["point"] is None for r in predictions),
        "accuracy_when_valid": (sum(r["correct"] for r in predictions) / valid_count
                                if valid_count else None),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
        "platform_counts": dict(Counter(r["platform"] for r in predictions)),
        "groups": groups,
    })


def compare(args):
    before, after = [], []
    for path, rows in [(args.before, before), (args.after, after)]:
        rows.extend(json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines())
    write_json(args.output, paired_statistics(before, after, seed=args.seed))


def rescore(args):
    """Separate deterministic scoring from GPU generation; keep raw answers intact."""
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()]
    if not data or len(data) != len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Prediction count/IDs do not match evaluation data")
    by_id = {r["id"]: r for r in data}
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh rescoring output directory")
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        source = by_id[row["id"]]
        expected_instruction = hashlib.sha256(source["instruction"].encode()).hexdigest()
        if (row["image_sha256"] != source["image_sha256"] or row["bbox"] != source["bbox"]
                or row["instruction_sha256"] != expected_instruction):
            raise ValueError("Prediction evidence does not match evaluation data")
        try:
            row["point"] = (parse_point(row["raw_output"], *row["input_size"])
                            if row.get("coordinate_space") == "pixels" else parse_point(row["raw_output"]))
        except json.JSONDecodeError:
            row["point"] = None
        row["correct"] = inside(row["point"], source["bbox"])
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(output / "summary.json", {
        "count": len(rows), "correct": sum(r["correct"] for r in rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "invalid_predictions": sum(r["point"] is None for r in rows),
        "accepted_json_keys": ["point", "point_2d"],
        "data_sha256": file_hash(args.data), "raw_predictions_sha256": file_hash(args.predictions),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in [("train", train), ("evaluate", evaluate)]:
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True, help="Downloaded model snapshot directory")
        sub.add_argument("--revision", default=MODEL_REVISION)
        sub.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
        sub.add_argument("--data", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--max-pixels", type=int, default=384 * 28 * 28)
        sub.add_argument("--coordinate-space", choices=["normalized", "pixels"], default="pixels")
        sub.set_defaults(handler=handler)
        if name == "train":
            sub.add_argument("--steps", type=int, default=64)
            sub.add_argument("--accumulation", type=int, default=4)
            sub.add_argument("--rank", type=int, default=8)
            sub.add_argument("--learning-rate", type=float, default=0.0001)
            sub.add_argument("--exclude", help="Refuse training if screenshots overlap this evaluation JSON")
        else:
            sub.add_argument("--adapter")
    comparison = commands.add_parser("compare")
    comparison.add_argument("--before", required=True)
    comparison.add_argument("--after", required=True)
    comparison.add_argument("--output", required=True)
    comparison.add_argument("--seed", type=int, default=42)
    comparison.set_defaults(handler=compare)
    scoring = commands.add_parser("rescore")
    scoring.add_argument("--data", required=True)
    scoring.add_argument("--predictions", required=True)
    scoring.add_argument("--output", required=True)
    scoring.set_defaults(handler=rescore)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    args.handler(args)


if __name__ == "__main__":
    main()
