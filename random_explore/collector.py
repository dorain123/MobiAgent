from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from collect.manual.device import AndroidDevice, HarmonyDevice


LOGGER = logging.getLogger("random_explore")


DEFAULT_ACTION_WEIGHTS = {
    "click": 0.78,
    "swipe": 0.17,
    "back": 0.03,
    "wait": 0.02,
}


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _parse_bounds_value(value: Any) -> Optional[List[int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            return [int(v) for v in value]
        except Exception:
            return None
    if isinstance(value, dict):
        if all(key in value for key in ("left", "top", "right", "bottom")):
            try:
                return [int(value[key]) for key in ("left", "top", "right", "bottom")]
            except Exception:
                return None
        if all(key in value for key in ("x", "y", "width", "height")):
            try:
                x = int(value["x"])
                y = int(value["y"])
                return [x, y, x + int(value["width"]), y + int(value["height"])]
            except Exception:
                return None
    if isinstance(value, str):
        match = re.search(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", value)
        if match:
            return [int(v) for v in match.groups()]
        nums = [int(v) for v in re.findall(r"-?\d+", value)]
        if len(nums) >= 4:
            return nums[:4]
    return None


def _clip_bounds(bounds: Sequence[int], width: int, height: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = [int(v) for v in bounds[:4]]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _box_area(bounds: Sequence[int]) -> int:
    return max(0, int(bounds[2]) - int(bounds[0])) * max(0, int(bounds[3]) - int(bounds[1]))


def _is_reasonable_box(bounds: Sequence[int], width: int, height: int, args: argparse.Namespace) -> bool:
    area = _box_area(bounds)
    if area < args.min_box_area:
        return False
    if area / max(1, width * height) > args.max_box_area_ratio:
        return False
    return True


def _dedupe_boxes(boxes: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []
    for box in boxes:
        key = tuple(box["bounds"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(box)
    return deduped


def _load_font(size: int = 32):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("msyh.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _now_timestamp() -> Dict[str, str]:
    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "weekday": now.strftime("%A"),
        "time": now.strftime("%H:%M:%S"),
    }


def _iso_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _parse_action_weights(raw: str) -> Dict[str, float]:
    if not raw:
        return dict(DEFAULT_ACTION_WEIGHTS)

    weights = dict(DEFAULT_ACTION_WEIGHTS)
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid weight item {item!r}, expected name=value")
        name, value = item.split("=", 1)
        name = name.strip().lower()
        if name not in weights:
            raise ValueError(f"Unsupported random action type: {name}")
        weights[name] = max(0.0, float(value))

    if sum(weights.values()) <= 0:
        raise ValueError("At least one random action weight must be > 0")
    return weights


def _choose_action(weights: Dict[str, float]) -> str:
    names = list(weights.keys())
    values = [weights[name] for name in names]
    return random.choices(names, weights=values, k=1)[0]


def _extract_android_boxes(hierarchy_text: str, width: int, height: int, args: argparse.Namespace) -> List[Dict[str, Any]]:
    boxes: List[Dict[str, Any]] = []
    try:
        root = ET.fromstring(hierarchy_text)
    except Exception:
        return boxes

    for node in root.iter():
        bounds = _parse_bounds_value(node.attrib.get("bounds"))
        clipped = _clip_bounds(bounds, width, height) if bounds else None
        if not clipped or not _is_reasonable_box(clipped, width, height, args):
            continue
        clickable = _parse_bool(node.attrib.get("clickable"))
        long_clickable = _parse_bool(node.attrib.get("long-clickable"))
        scrollable = _parse_bool(node.attrib.get("scrollable"))
        if args.box_source == "clickable" and not (clickable or long_clickable or scrollable):
            continue
        boxes.append(
            {
                "bounds": clipped,
                "clickable": clickable or long_clickable,
                "scrollable": scrollable,
                "class": node.attrib.get("class", ""),
                "text": node.attrib.get("text", ""),
                "resource_id": node.attrib.get("resource-id", ""),
            }
        )
    return _dedupe_boxes(boxes)


def _walk_json_nodes(obj: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _walk_json_nodes(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_json_nodes(item)


def _json_node_bounds(node: Dict[str, Any]) -> Optional[List[int]]:
    for key in ("bounds", "rect", "boundsInScreen", "visibleBounds", "frame"):
        bounds = _parse_bounds_value(node.get(key))
        if bounds:
            return bounds
    return None


def _extract_json_boxes(hierarchy_text: str, width: int, height: int, args: argparse.Namespace) -> List[Dict[str, Any]]:
    try:
        obj = json.loads(hierarchy_text)
    except Exception:
        return []

    boxes: List[Dict[str, Any]] = []
    for node in _walk_json_nodes(obj):
        bounds = _json_node_bounds(node)
        clipped = _clip_bounds(bounds, width, height) if bounds else None
        if not clipped or not _is_reasonable_box(clipped, width, height, args):
            continue
        clickable = any(_parse_bool(node.get(key)) for key in ("clickable", "isClickable", "clickableState"))
        long_clickable = any(_parse_bool(node.get(key)) for key in ("longClickable", "long-clickable"))
        scrollable = any(_parse_bool(node.get(key)) for key in ("scrollable", "isScrollable"))
        if args.box_source == "clickable" and not (clickable or long_clickable or scrollable):
            continue
        boxes.append(
            {
                "bounds": clipped,
                "clickable": clickable or long_clickable,
                "scrollable": scrollable,
                "class": str(node.get("className") or node.get("type") or node.get("class") or ""),
                "text": str(node.get("text") or node.get("contentDescription") or node.get("description") or ""),
                "resource_id": str(node.get("resourceId") or node.get("id") or ""),
            }
        )
    return _dedupe_boxes(boxes)


def _extract_action_boxes(
    hierarchy_text: str,
    device_type: str,
    width: int,
    height: int,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if device_type == "Android" or hierarchy_text.lstrip().startswith("<"):
        boxes = _extract_android_boxes(hierarchy_text, width, height, args)
    else:
        boxes = _extract_json_boxes(hierarchy_text, width, height, args)
    return sorted(boxes, key=lambda item: _box_area(item["bounds"]))


def _safe_bounds(width: int, height: int, margin_ratio: float) -> Tuple[int, int, int, int]:
    margin_x = int(width * margin_ratio)
    margin_y = int(height * margin_ratio)
    left = min(max(0, margin_x), max(0, width - 1))
    top = min(max(0, margin_y), max(0, height - 1))
    right = max(left, width - 1 - margin_x)
    bottom = max(top, height - 1 - margin_y)
    return left, top, right, bottom


def _random_point_in_box(bounds: Sequence[int], inset_ratio: float) -> Tuple[int, int]:
    x1, y1, x2, y2 = [int(v) for v in bounds[:4]]
    inset_x = min((x2 - x1) // 3, int((x2 - x1) * inset_ratio))
    inset_y = min((y2 - y1) // 3, int((y2 - y1) * inset_ratio))
    left = min(x2, x1 + max(0, inset_x))
    top = min(y2, y1 + max(0, inset_y))
    right = max(left, x2 - max(0, inset_x))
    bottom = max(top, y2 - max(0, inset_y))
    return random.randint(left, right), random.randint(top, bottom)


def _random_swipe(
    width: int,
    height: int,
    margin_ratio: float,
    min_distance_ratio: float,
) -> Tuple[int, int, int, int, str]:
    left, top, right, bottom = _safe_bounds(width, height, margin_ratio)
    min_dx = max(1, int(width * min_distance_ratio))
    min_dy = max(1, int(height * min_distance_ratio))
    direction = random.choice(["up", "down", "left", "right"])

    if direction == "up":
        sx = random.randint(left, right)
        sy = random.randint(top + min_dy, bottom) if top + min_dy <= bottom else bottom
        ex = min(max(left, sx + random.randint(-width // 12, width // 12)), right)
        ey = random.randint(top, max(top, sy - min_dy))
    elif direction == "down":
        sx = random.randint(left, right)
        sy = random.randint(top, max(top, bottom - min_dy))
        ex = min(max(left, sx + random.randint(-width // 12, width // 12)), right)
        ey = random.randint(min(bottom, sy + min_dy), bottom)
    elif direction == "left":
        sx = random.randint(left + min_dx, right) if left + min_dx <= right else right
        sy = random.randint(top, bottom)
        ex = random.randint(left, max(left, sx - min_dx))
        ey = min(max(top, sy + random.randint(-height // 12, height // 12)), bottom)
    else:
        sx = random.randint(left, max(left, right - min_dx))
        sy = random.randint(top, bottom)
        ex = random.randint(min(right, sx + min_dx), right)
        ey = min(max(top, sy + random.randint(-height // 12, height // 12)), bottom)

    return sx, sy, ex, ey, direction


def _random_swipe_in_box(bounds: Sequence[int], min_distance_ratio: float) -> Tuple[int, int, int, int, str]:
    x1, y1, x2, y2 = [int(v) for v in bounds[:4]]
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    direction = random.choice(["up", "down", "left", "right"])
    if direction in {"left", "right"} and box_w < box_h * 0.5:
        direction = random.choice(["up", "down"])
    elif direction in {"up", "down"} and box_h < box_w * 0.35:
        direction = random.choice(["left", "right"])

    min_dx = max(1, int(box_w * min_distance_ratio))
    min_dy = max(1, int(box_h * min_distance_ratio))
    pad_x = max(1, box_w // 8)
    pad_y = max(1, box_h // 8)
    left = min(x2, x1 + pad_x)
    right = max(left, x2 - pad_x)
    top = min(y2, y1 + pad_y)
    bottom = max(top, y2 - pad_y)

    if direction == "up":
        sx = random.randint(left, right)
        sy = random.randint(min(bottom, top + min_dy), bottom)
        ex = random.randint(left, right)
        ey = random.randint(top, max(top, sy - min_dy))
    elif direction == "down":
        sx = random.randint(left, right)
        sy = random.randint(top, max(top, bottom - min_dy))
        ex = random.randint(left, right)
        ey = random.randint(min(bottom, sy + min_dy), bottom)
    elif direction == "left":
        sx = random.randint(min(right, left + min_dx), right)
        sy = random.randint(top, bottom)
        ex = random.randint(left, max(left, sx - min_dx))
        ey = random.randint(top, bottom)
    else:
        sx = random.randint(left, max(left, right - min_dx))
        sy = random.randint(top, bottom)
        ex = random.randint(min(right, sx + min_dx), right)
        ey = random.randint(top, bottom)

    return sx, sy, ex, ey, direction


def _create_device(device_type: str, adb_endpoint: str = ""):
    if device_type == "Android":
        return AndroidDevice(adb_endpoint or None)
    if device_type == "Harmony":
        return HarmonyDevice(adb_endpoint or None)
    raise ValueError(f"Unsupported device type: {device_type}")


def _screenshot(device, path: Path) -> Tuple[int, int]:
    from PIL import Image

    device.screenshot(str(path))
    with Image.open(path) as img:
        return img.size


def _dump_hierarchy(device, device_type: str, output_dir: Path, step_index: int) -> Tuple[str, str]:
    try:
        hierarchy = device.dump_hierarchy()
    except Exception as exc:
        LOGGER.warning("Failed to dump hierarchy at step %s: %s", step_index, exc)
        hierarchy = "<hierarchy_dump_failed/>" if device_type == "Android" else {}

    ext = "xml" if device_type == "Android" else "json"
    path = output_dir / f"{step_index}.{ext}"
    if ext == "json":
        try:
            obj = json.loads(hierarchy) if isinstance(hierarchy, str) else hierarchy
            hierarchy_text = json.dumps(obj, ensure_ascii=False)
            path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            hierarchy_text = str(hierarchy)
            path.write_text(hierarchy_text, encoding="utf-8")
    else:
        hierarchy_text = str(hierarchy)
        path.write_text(hierarchy_text, encoding="utf-8")
    return str(path), hierarchy_text


def _annotate_action(
    screenshot_path: Path,
    output_dir: Path,
    step_index: int,
    action_record: Dict[str, Any],
) -> None:
    from PIL import Image, ImageDraw

    try:
        img = Image.open(screenshot_path).convert("RGB")
    except Exception as exc:
        LOGGER.warning("Failed to annotate screenshot %s: %s", screenshot_path, exc)
        return

    draw = ImageDraw.Draw(img)
    font = _load_font()
    action = str(action_record.get("type", "")).upper()
    draw.text((12, 10), f"RANDOM {action}", fill="red", font=font)

    if action_record.get("type") == "click":
        bounds = action_record.get("bounds")
        if bounds and len(bounds) == 4:
            draw.rectangle([int(v) for v in bounds], outline="red", width=5)
        x = int(action_record["position_x"])
        y = int(action_record["position_y"])
        r = 18
        draw.ellipse((x - r, y - r, x + r, y + r), outline="red", width=5)
        draw.line((x - r, y, x + r, y), fill="red", width=3)
        draw.line((x, y - r, x, y + r), fill="red", width=3)
    elif action_record.get("type") == "swipe":
        sx = int(action_record["press_position_x"])
        sy = int(action_record["press_position_y"])
        ex = int(action_record["release_position_x"])
        ey = int(action_record["release_position_y"])
        draw.line((sx, sy, ex, ey), fill="red", width=7)
        arrow_r = 16
        draw.ellipse((ex - arrow_r, ey - arrow_r, ex + arrow_r, ey + arrow_r), fill="red")

    img.save(output_dir / f"{step_index}_random_action.jpg")


def _execute_action(
    device,
    action_type: str,
    width: int,
    height: int,
    boxes: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if action_type == "click":
        if boxes:
            box = random.choice(list(boxes))
            bounds = box["bounds"]
            x, y = _random_point_in_box(bounds, args.box_point_inset_ratio)
        elif args.fallback_to_screen_point:
            left, top, right, bottom = _safe_bounds(width, height, args.margin_ratio)
            box = None
            bounds = [left, top, right, bottom]
            x, y = _random_point_in_box(bounds, args.box_point_inset_ratio)
        else:
            raise RuntimeError("No candidate UI boxes available for random click")
        if not args.dry_run:
            device.click(x, y)
        return {
            "type": "click",
            "position_x": x,
            "position_y": y,
            "bounds": bounds,
            "box": box,
        }

    if action_type == "swipe":
        swipe_boxes = [box for box in boxes if box.get("scrollable")]
        if not swipe_boxes:
            min_area = width * height * args.min_swipe_box_area_ratio
            swipe_boxes = [box for box in boxes if _box_area(box["bounds"]) >= min_area]
        if swipe_boxes:
            box = random.choice(swipe_boxes)
            bounds = box["bounds"]
            sx, sy, ex, ey, direction = _random_swipe_in_box(bounds, args.min_swipe_distance_ratio)
        elif args.fallback_to_screen_point:
            box = None
            bounds = None
            sx, sy, ex, ey, direction = _random_swipe(
                width,
                height,
                args.margin_ratio,
                args.min_swipe_distance_ratio,
            )
        else:
            raise RuntimeError("No candidate UI boxes available for random swipe")
        if not args.dry_run:
            if hasattr(device, "swipe_with_coords"):
                device.swipe_with_coords(sx, sy, ex, ey)
            else:
                device.swipe(sx, sy, ex, ey, duration=args.swipe_duration)
        return {
            "type": "swipe",
            "direction": direction,
            "press_position_x": sx,
            "press_position_y": sy,
            "release_position_x": ex,
            "release_position_y": ey,
            "bounds": bounds,
            "box": box,
        }

    if action_type == "back":
        if not args.dry_run:
            device.keyevent("back" if args.device == "Android" else "BACK")
        return {"type": "back"}

    if action_type == "wait":
        time.sleep(args.wait_sec)
        return {"type": "wait", "duration_sec": args.wait_sec}

    raise ValueError(f"Unsupported random action type: {action_type}")


def _build_react_item(step_index: int, action_record: Dict[str, Any]) -> Dict[str, Any]:
    params = {k: v for k, v in action_record.items() if k not in {"action_index", "source_task", "type"}}
    return {
        "action_index": step_index,
        "source_task": action_record.get("source_task", ""),
        "reasoning": "Random exploration selected a UI box/action without semantic target selection.",
        "function": {
            "name": action_record["type"],
            "parameters": params,
        },
    }


def _persist_outputs(
    output_dir: Path,
    app_name: str,
    actions: Sequence[Dict[str, Any]],
    reacts: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    *,
    run_started_at: str,
    run_finished_at: Optional[str],
    run_elapsed_sec: float,
    status: str,
) -> None:
    metrics_path = _resolve_metrics_path(args, output_dir)
    normalized_actions = []
    for idx, item in enumerate(actions, 1):
        normalized = dict(item)
        normalized["action_index"] = idx
        normalized_actions.append(normalized)

    payload = {
        "app_name": app_name,
        "task_type": "random_explore",
        "old_task_description": None,
        "task_description": f"Random non-semantic exploration in {app_name or 'current foreground app'}",
        "execution_timestamp": _now_timestamp(),
        "action_count": len(normalized_actions),
        "actions": normalized_actions,
    }
    (output_dir / "actions.json").write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
    (output_dir / "react.json").write_text(json.dumps(list(reacts), ensure_ascii=False, indent=4), encoding="utf-8")

    step_durations = [
        float(item.get("step_elapsed_sec", item.get("elapsed_sec", 0.0)) or 0.0)
        for item in normalized_actions
    ]
    action_durations = [
        float(item.get("action_elapsed_sec", item.get("elapsed_sec", 0.0)) or 0.0)
        for item in normalized_actions
    ]
    timing_traces = [
        {
            "phase": "random_step",
            "step_index": item.get("action_index"),
            "action_type": item.get("type"),
            "T0": item.get("T0"),
            "T1": item.get("T1"),
            "T2": item.get("T2"),
            "T3": item.get("T3"),
            "T4": item.get("T4"),
            "T5": item.get("T5"),
            "T6": item.get("T6"),
            "step_elapsed_sec": item.get("step_elapsed_sec"),
            "action_elapsed_sec": item.get("action_elapsed_sec"),
        }
        for item in normalized_actions
    ]

    metrics = {
        "collector": "random_explore.collector",
        "experiment_tag": args.experiment_tag,
        "data_dir": str(output_dir),
        "status": status,
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "run_wall_time_sec": float(run_elapsed_sec),
        "task_type": "random_explore",
        "configured_steps": args.steps,
        "step_count": len(step_durations),
        "action_count": len(normalized_actions),
        "avg_step_time_sec": _safe_mean(step_durations),
        "p50_step_time_sec": _percentile(step_durations, 50.0),
        "p90_step_time_sec": _percentile(step_durations, 90.0),
        "random_action_time_sec_total": float(sum(action_durations)),
        "avg_random_action_time_sec": _safe_mean(action_durations),
        "explorer_call_count": 0,
        "explorer_time_sec_total": 0.0,
        "avg_explorer_time_sec": 0.0,
        "decider_call_count": 0,
        "decider_time_sec_total": 0.0,
        "avg_decider_time_sec": 0.0,
        "backtrack_count": 0,
        "avg_backtrack_time_sec": 0.0,
        "final_backtrack_success_rate": 0.0,
        "artifact_io_time_sec_total": 0.0,
        "partial_path_count": 0,
        "complete_path_count": 1 if status == "finished" else 0,
        "total_saved_trace_count": 1 if normalized_actions else 0,
        "configured_depth_limit": args.steps,
        "configured_breadth": 1,
        "timing_traces": timing_traces,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "collector": "random_explore.collector",
        "semantic_grounding": False,
        "experiment_tag": args.experiment_tag,
        "status": status,
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "run_wall_time_sec": float(run_elapsed_sec),
        "metrics_path": str(metrics_path),
        "random_seed": args.seed,
        "device": args.device,
        "adb_endpoint": args.adb_endpoint,
        "steps": args.steps,
        "margin_ratio": args.margin_ratio,
        "action_weights": _parse_action_weights(args.action_weights),
        "box_source": args.box_source,
        "min_box_area": args.min_box_area,
        "max_box_area_ratio": args.max_box_area_ratio,
        "fallback_to_screen_point": args.fallback_to_screen_point,
        "dry_run": args.dry_run,
    }
    (output_dir / "trace_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_random_trace(args: argparse.Namespace) -> Path:
    if args.seed is not None:
        random.seed(args.seed)

    run_started_at = _iso_timestamp()
    run_started_perf = time.perf_counter()
    output_dir = Path(args.output_dir or _default_output_dir(args.app_name))
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = _parse_action_weights(args.action_weights)
    device = _create_device(args.device, args.adb_endpoint)

    app_name = args.app_name.strip()
    if app_name and not args.skip_start_app:
        LOGGER.info("Starting app: %s", app_name)
        device.start_app(app_name)
        time.sleep(args.start_wait_sec)

    actions: List[Dict[str, Any]] = []
    reacts: List[Dict[str, Any]] = []

    for step_index in range(1, args.steps + 1):
        step_started_at = _iso_timestamp()
        step_started_perf = time.perf_counter()
        t0 = step_started_perf - run_started_perf
        screenshot_path = output_dir / f"{step_index}.jpg"
        screenshot_started = time.perf_counter()
        width, height = _screenshot(device, screenshot_path)
        screenshot_finished = time.perf_counter()
        hierarchy_started = time.perf_counter()
        hierarchy_path, hierarchy_text = _dump_hierarchy(device, args.device, output_dir, step_index)
        hierarchy_finished = time.perf_counter()
        boxes = _extract_action_boxes(hierarchy_text, args.device, width, height, args)
        action_type = _choose_action(weights)
        if action_type in {"click", "swipe"} and not boxes and not args.fallback_to_screen_point:
            LOGGER.warning("Step %s has no UI boxes; using wait instead of screen-random action.", step_index)
            action_type = "wait"

        LOGGER.info(
            "Step %s/%s random action=%s screen=%sx%s boxes=%s",
            step_index,
            args.steps,
            action_type,
            width,
            height,
            len(boxes),
        )
        action_started = time.perf_counter()
        try:
            action_record = _execute_action(device, action_type, width, height, boxes, args)
        except RuntimeError as exc:
            LOGGER.warning("%s; using wait.", exc)
            action_record = _execute_action(device, "wait", width, height, boxes, args)
        action_finished = time.perf_counter()
        action_elapsed = action_finished - action_started
        time.sleep(args.post_action_wait_sec)
        step_finished_perf = time.perf_counter()
        step_finished_at = _iso_timestamp()
        step_elapsed = step_finished_perf - step_started_perf

        action_record.update(
            {
                "action_index": step_index,
                "source_task": f"random_non_semantic_step_{step_index}",
                "screen_width": width,
                "screen_height": height,
                "screenshot": str(screenshot_path),
                "hierarchy": hierarchy_path,
                "candidate_box_count": len(boxes),
                "elapsed_sec": round(action_elapsed, 4),
                "action_elapsed_sec": round(action_elapsed, 4),
                "step_elapsed_sec": round(step_elapsed, 4),
                "screenshot_elapsed_sec": round(screenshot_finished - screenshot_started, 4),
                "hierarchy_elapsed_sec": round(hierarchy_finished - hierarchy_started, 4),
                "step_started_at": step_started_at,
                "step_finished_at": step_finished_at,
                "T0": round(t0, 4),
                "T1": round(screenshot_finished - run_started_perf, 4),
                "T2": round(hierarchy_finished - run_started_perf, 4),
                "T3": round(action_started - run_started_perf, 4),
                "T4": round(action_finished - run_started_perf, 4),
                "T5": round(action_finished - run_started_perf, 4),
                "T6": round(step_finished_perf - run_started_perf, 4),
            }
        )
        actions.append(action_record)
        reacts.append(_build_react_item(step_index, action_record))
        _annotate_action(screenshot_path, output_dir, step_index, action_record)
        _persist_outputs(
            output_dir,
            app_name,
            actions,
            reacts,
            args,
            run_started_at=run_started_at,
            run_finished_at=None,
            run_elapsed_sec=time.perf_counter() - run_started_perf,
            status="running",
        )

    _persist_outputs(
        output_dir,
        app_name,
        actions,
        reacts,
        args,
        run_started_at=run_started_at,
        run_finished_at=_iso_timestamp(),
        run_elapsed_sec=time.perf_counter() - run_started_perf,
        status="finished",
    )
    LOGGER.info("Random exploration finished: %s", output_dir)
    return output_dir


def _default_output_dir(app_name: str) -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    app_part = app_name.strip() or "foreground"
    return str(Path("random_explore") / "data" / app_part / timestamp)


def _resolve_metrics_path(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.metrics_output_path:
        return Path(args.metrics_output_path)
    return output_dir / "metrics.json"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect random non-semantic mobile interaction traces.")
    parser.add_argument("--app_name", type=str, default="", help="App name or package to start before collection")
    parser.add_argument("--skip_start_app", action="store_true", help="Collect from the current foreground screen")
    parser.add_argument("--device", choices=["Android", "Harmony"], default="Android", help="Device type")
    parser.add_argument("--adb_endpoint", type=str, default="", help="ADB endpoint or Harmony serial")
    parser.add_argument("--steps", type=int, default=30, help="Number of random actions to collect")
    parser.add_argument("--output_dir", type=str, default="", help="Trace output directory")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible exploration")
    parser.add_argument("--action_weights", type=str, default="", help="Comma weights, e.g. click=0.8,swipe=0.15,back=0.03,wait=0.02")
    parser.add_argument("--box_source", choices=["clickable", "all"], default="clickable", help="Use clickable/scrollable boxes or all hierarchy boxes")
    parser.add_argument("--min_box_area", type=int, default=64, help="Minimum candidate box area in pixels")
    parser.add_argument("--max_box_area_ratio", type=float, default=0.92, help="Drop boxes larger than this screen-area ratio")
    parser.add_argument("--box_point_inset_ratio", type=float, default=0.18, help="Inset ratio for random points sampled inside a box")
    parser.add_argument("--min_swipe_box_area_ratio", type=float, default=0.12, help="Fallback swipe boxes must cover this screen-area ratio")
    parser.add_argument("--fallback_to_screen_point", action="store_true", help="Allow screen-geometry fallback when no hierarchy boxes exist")
    parser.add_argument("--margin_ratio", type=float, default=0.06, help="Screen margin excluded from random points")
    parser.add_argument("--min_swipe_distance_ratio", type=float, default=0.28, help="Minimum swipe distance as screen ratio")
    parser.add_argument("--swipe_duration", type=float, default=0.2, help="Swipe duration for device adapters that support it")
    parser.add_argument("--wait_sec", type=float, default=1.0, help="Duration of random wait actions")
    parser.add_argument("--start_wait_sec", type=float, default=1.5, help="Wait after starting app")
    parser.add_argument("--post_action_wait_sec", type=float, default=1.0, help="Wait after each random action")
    parser.add_argument("--experiment_tag", type=str, default="random_baseline", help="Experiment tag written into metrics.json")
    parser.add_argument("--metrics_output_path", type=str, default="", help="Path to write metrics.json")
    parser.add_argument("--dry_run", action="store_true", help="Save sampled actions without touching the device")
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be > 0")
    if not 0.0 <= args.margin_ratio < 0.45:
        raise ValueError("--margin_ratio must be in [0.0, 0.45)")
    if not 0.0 < args.min_swipe_distance_ratio < 0.9:
        raise ValueError("--min_swipe_distance_ratio must be in (0.0, 0.9)")
    if args.min_box_area < 1:
        raise ValueError("--min_box_area must be >= 1")
    if not 0.0 < args.max_box_area_ratio <= 1.0:
        raise ValueError("--max_box_area_ratio must be in (0.0, 1.0]")
    if not 0.0 <= args.box_point_inset_ratio < 0.5:
        raise ValueError("--box_point_inset_ratio must be in [0.0, 0.5)")
    if not 0.0 < args.min_swipe_box_area_ratio <= 1.0:
        raise ValueError("--min_swipe_box_area_ratio must be in (0.0, 1.0]")
    collect_random_trace(args)


if __name__ == "__main__":
    main()
