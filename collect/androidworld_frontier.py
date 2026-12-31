"""Per-episode, pre-execution evidence for offline candidate ordering probes."""

import base64
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

from collect.androidworld_order_probe import control, state


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _widgets(hierarchy):
    try:
        root = ET.fromstring(hierarchy)
    except ET.ParseError:
        return []
    rows = []
    for node in root.iter():
        if (node.get("clickable") != "true" or node.get("enabled") == "false"
                or node.get("visible-to-user") == "false"):
            continue
        bounds = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", node.get("bounds", ""))
        if bounds:
            labels = {node.get(key, "").strip().casefold() for key in ("text", "content-desc")} - {""}
            rows.append((tuple(map(int, bounds.groups())), node.get("resource-id", ""), node.get("class", ""),
                         node.get("selected") == "true", sorted(labels)))
    return rows


def _kind(item):
    kind = item.get("action_kind")
    return kind if kind in ("navigation", "transition", "content_open", "input", "safe_popup") else "other"


def _candidate(item, rows, position):
    task = item["single_step_task"]
    labels = re.findall(r"""['"“‘]([^'"“”‘’]+)['"”’]""", task)
    key = None
    if len(labels) == 1 and _kind(item) in ("navigation", "transition", "content_open"):
        key = control(rows, label=labels[0].strip().casefold())
    return {"position": position, "rank": item.get("rank") if type(item.get("rank")) is int else None,
            "task_sha256": _digest(task), "action_kind": _kind(item),
            "profile_goal_sha256": _digest(str(item.get("profile_goal", "other"))),
            "control_sha256": _digest(json.dumps(key)) if key else None}


class FrontierRecorder:
    """Attach one recorder to one device. Seen states cover only previous filtered frontiers."""

    def __init__(self, output):
        self.folder = Path(output) / "frontiers"
        self.index = 0
        self.seen = set()

    def record(self, candidates, *, app, stage, depth, offset, screenshot_b64, hierarchy, history):
        rows = _widgets(hierarchy)
        current = _digest(json.dumps(state(rows))) if rows else None
        self.index += 1
        data = {
            "id": self.index, "app": app, "stage": stage, "depth": depth, "offset": offset,
            "created_unix_ns": time.time_ns(), "hierarchy_sha256": _digest(hierarchy),
            "screenshot_sha256": hashlib.sha256(base64.b64decode(screenshot_b64, validate=True)).hexdigest(),
            "state_sha256": current, "previous_frontier_states": sorted(self.seen),
            "prefix": [{"action_kind": _kind(a), "task_sha256": _digest(str(a.get("source_task", "")))}
                       for a in history],
            "candidates": [_candidate(item, rows, i + 1) for i, item in enumerate(candidates, offset)],
        }
        raw = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
        self.folder.mkdir(exist_ok=True)
        with (self.folder / f"frontier_{self.index:04d}.json").open("xb") as out:
            out.write(raw)
        if current:
            self.seen.add(current)
        digest = hashlib.sha256(raw).hexdigest()
        # DFS indexes the remaining suffix by absolute, zero-based candidate index.
        return {i: {"id": self.index, "sha256": digest, "position": i + 1}
                for i in range(offset, offset + len(candidates))}
