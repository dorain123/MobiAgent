"""Read-only, single-process inventory of the two legacy AutoSearch sampling globs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import sys

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json


APPS = set("淘宝 微博 今日头条 抖音 小红书 哔哩哔哩 高德地图 携程旅行 携程".split())
GLOBS = ("single/*/paths", "ablation/*/E0_full/run_*/data/paths")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trace_role(data, meta):
    if data.get("derived_from") or meta.get("derived_from") or meta.get("status") == "derived_prefix":
        return "derived"
    if meta.get("status") == "partial" or data.get("partial") is True:
        return "partial"
    if meta.get("status") == "depth_complete":
        return "depth_complete"
    return "unknown"


def click(trace, index, action, react, cache, counts):
    """Mirror trace_samples eligibility and ID while decoding each file digest once."""
    if action.get("type") != "click" or react.get("function", {}).get("name") != "click":
        counts["non_click_steps"] += 1
        return
    params = react["function"].get("parameters", {})
    box = params.get("box", {})
    desc = params.get("target_element") or box.get("text") or box.get("content_desc")
    path = trace / f"{index}.jpg"
    if not isinstance(desc, str) or not desc.strip() or not path.is_file():
        counts["missing_click_evidence"] += 1
        return
    raw = path.read_bytes()
    digest = sha(raw)
    if digest not in cache:
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
            cache[digest] = (*image.size, screenshot_hash(image))
    width, height, pixels = cache[digest]
    x, y = action.get("position_x"), action.get("position_y")
    if not (all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y))
            and 0 <= x < width and 0 <= y < height):
        counts["invalid_click_coordinates"] += 1
        return
    bounds = action.get("bounds")
    if not (isinstance(bounds, list) and len(bounds) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds)
            and 0 <= bounds[0] <= x <= bounds[2] <= width and 0 <= bounds[1] <= y <= bounds[3] <= height
            and bounds[0] < bounds[2] and bounds[1] < bounds[3]):
        counts["invalid_click_bounds"] += 1
        return
    return dict(step=index, id=sha(f"{pixels}:{desc}:{x}:{y}".encode()), rgb=pixels, file=digest,
                label=sha(" ".join(desc.casefold().split()).encode()),
                description_source="target" if params.get("target_element") else "hierarchy")


def inspect_trace(trace, cache):
    row = dict(role="unknown", app="other", clicks=[], counts=Counter())
    counts = row["counts"]
    try:
        for key in ("actions", "react", "trace_meta"):
            path = trace / f"{key}.json"
            if key == "trace_meta" and not path.exists():
                counts["no_trace_meta"] += 1
                meta = {}
                break
            raw = path.read_bytes()
            row[key + "_sha256"] = sha(raw)
            if key == "actions":
                data = json.loads(raw)
            elif key == "react":
                reacts = json.loads(raw)
            else:
                meta = json.loads(raw)
        actions = data["actions"]
        if not isinstance(actions, list) or not isinstance(reacts, list) or not isinstance(meta, dict):
            raise ValueError("Malformed trace")
        app = data.get("app_name")
        row.update(role=trace_role(data, meta), app=app if app in APPS else "other")
        terminal = actions[-1] if actions and actions[-1].get("type") == "done" else None
        if terminal and terminal.get("status") == "success":
            counts["done_success_label"] += 1
        physical = actions[:-1] if terminal else actions
        row["sequence"] = [sha(json.dumps(a, sort_keys=True, ensure_ascii=False).encode()) for a in physical]
        counts["physical_slots"] += len(physical)
        if len(actions) != len(reacts):
            counts["unaligned_traces"] += 1
            return row
        counts["aligned_traces"] += 1
        if data.get("action_count", len(actions)) != len(actions):
            counts["declared_count_mismatch"] += 1
        for index, (action, react) in enumerate(zip(actions, reacts), 1):
            try:
                item = click(trace, index, action, react, cache, counts)
            except (OSError, ValueError, AttributeError, TypeError, Image.DecompressionBombError) as error:
                counts["step_error_" + type(error).__name__] += 1
                continue
            if item:
                row["clicks"].append(item)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        counts["trace_error_" + type(error).__name__] += 1
    return row


class Stats:
    def __init__(self):
        self.counts = Counter()
        self.unique = defaultdict(set)

    def add(self, row):
        self.counts["paths"] += 1
        self.counts.update(row["counts"])
        self.counts["role_" + row["role"]] += 1
        if "react_sha256" in row:
            self.unique["file_pairs"].add((row["actions_sha256"], row["react_sha256"]))
        if row.get("sequence"):
            self.unique["action_sequences"].add(tuple(row["sequence"]))
        for item in row["clicks"]:
            self.counts["click_refs"] += 1
            self.counts[item["description_source"] + "_refs"] += 1
            for field in ("id", "rgb", "file", "label"):
                self.unique[field].add(item[field])

    def report(self):
        return dict(counts=dict(self.counts), unique={k: len(v) for k, v in self.unique.items()})


def inventory(root, output):
    folders = sorted(d for pattern in GLOBS for d in root.glob(pattern) if d.is_dir())
    if not folders:
        raise ValueError("No matching source directories")
    output.mkdir(parents=True)
    cache, groups, sessions = {}, defaultdict(Stats), []
    ledger = output / "private_hashes.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        for number, folder in enumerate(folders, 1):
            session = f"S{number:02d}"
            source = folder.relative_to(root).parts[0]
            traces = sorted(p for p in folder.glob("path_*") if p.is_dir())
            stats, rows, prefixes = Stats(), [], set()
            for index, trace in enumerate(traces, 1):
                if index == 1 or index % 250 == 0:
                    logging.info("%s %d/%d decoded=%d", session, index, len(traces), len(cache))
                row = inspect_trace(trace, cache)
                row.update(session=session, path_sha256=sha(trace.relative_to(root).as_posix().encode()))
                seq = row.get("sequence", [])
                prefixes.update(tuple(seq[:i]) for i in range(1, len(seq)))
                rows.append(row)
            for row in rows:
                if tuple(row.get("sequence", [])) in prefixes:
                    row["counts"]["strict_prefix_in_session"] += 1
                for group in ("all", source, "app:" + row["app"], "role:" + row["role"]):
                    groups[group].add(row)
                stats.add(row)
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            stream.flush()
            sessions.append(dict(session=session, source=source, apps=sorted({r["app"] for r in rows}),
                                 folder_sha256=sha(folder.relative_to(root).as_posix().encode()), **stats.report()))
            logging.info("%s complete paths=%d cumulative_unique=%d", session, len(rows), len(groups["all"].unique["id"]))
    result = dict(pillow=Image.__version__, globs=GLOBS, sessions=sessions, decoded_files=len(cache),
                  groups={key: stats.report() for key, stats in groups.items()}, ledger_sha256=file_hash(ledger),
                  script_sha256=file_hash(__file__), scope="File inventory and click geometry only. No semantic labels.")
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    inventory(args.source.resolve(), args.output.resolve())
