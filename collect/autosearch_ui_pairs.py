"""Match source counts without forcing the unfiltered arm to contain only failures."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from collect.grounding_dataset import file_hash, write_json


ARMS = ("unfiltered", "filtered")


def select_pairs(rows, kept, size):
    pool = defaultdict(list)
    retained = {r["id"]: r for r in kept}
    if (len({r["id"] for r in rows}) != len(rows) or len(retained) != len(kept)
            or not retained.keys() <= {r["id"] for r in rows}):
        raise ValueError("Expected unique candidates and a subset of retained IDs")
    for row in rows:
        pool[row["session"]].append(row)
    queues = {}
    for session, items in sorted(pool.items()):
        items.sort(key=lambda r: r["id"])
        random.Random("AutoSearch-UI-42:" + session).shuffle(items)
        queues[session] = (items, [retained[r["id"]] for r in items if r["id"] in retained])
    selected = {arm: [] for arm in ARMS}
    seen = {arm: set() for arm in ARMS}
    while len(selected["filtered"]) < size:
        count = len(selected["filtered"])
        for pair in queues.values():
            for arm, stack in zip(ARMS, pair):
                while stack and stack[-1]["image_sha256"] in seen[arm]:
                    stack.pop()
            if not all(pair):
                continue
            for arm, stack in zip(ARMS, pair):
                row = stack.pop()
                seen[arm].add(row["image_sha256"])
                selected[arm].append({k: v for k, v in row.items() if k not in ("evidence", "sessions")})
            if len(selected["filtered"]) == size:
                break
        if len(selected["filtered"]) == count:
            break
    return selected


def prepare_pairs(rows, kept, root, size=512):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a fresh pair directory")
    arms = select_pairs(rows, kept, size)
    left, right = (arms[k] for k in ARMS)
    if [r["session"] for r in left] != [r["session"] for r in right]:
        raise ValueError("Source order mismatch")
    report = dict(status="insufficient", requested=size, available_pairs=len(left), pool=len(rows),
                  retained=len(kept), sampler_sha256=file_hash(__file__),
                  sessions=Counter(r["session"] for r in left))
    for key in ("id", "image_sha256"):
        report["shared_" + key] = len({r[key] for r in left} & {r[key] for r in right})
    if len(left) == size:
        for arm, items in arms.items():
            path = root / f"{arm}.json"
            write_json(path, items)
            report[arm + "_sha256"] = file_hash(path)
        report["status"] = "prepared"
    write_json(root / "pairs.json", report)
    return report


def verify_pairs(root: Path, excluded, size=512):
    report = json.loads((root / "pairs.json").read_bytes())
    if report["status"] != "prepared" or report["available_pairs"] != size:
        raise ValueError("Incomplete matched cohort")
    sessions = None
    pixels = {r["image_sha256"] for r in excluded}
    for arm in ARMS:
        path = root / f"{arm}.json"
        if file_hash(path) != report[arm + "_sha256"]:
            raise ValueError("Training inputs changed")
        items = json.loads(path.read_bytes())
        current = [r["session"] for r in items]
        images = {r["image_sha256"] for r in items}
        if (len(images) != size or len(items) != size or len({r["id"] for r in items}) != size
                or Counter(current) != report["sessions"] or (sessions is not None and sessions != current)):
            raise ValueError("Pair size or source alignment mismatch")
        if images & pixels:
            raise ValueError("Training pixels overlap excluded evidence")
        sessions = current
    return report
