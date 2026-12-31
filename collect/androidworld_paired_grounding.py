"""Match audited Clock actions across policies and isolate non-Clock development apps."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from PIL import Image

from collect.androidworld_verified_examples import read
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


MODES = ("script", "model")
SIZE = 64


def load_export(root):
    report = read(root / "report.json")
    if (file_hash(root / "train.json") != report["train_sha256"]
            or file_hash(root / "provenance.json") != report["provenance_sha256"]):
        raise ValueError("Verified export changed")
    provenance = read(root / "provenance.json")
    rows = {}
    for row in read(root / "train.json"):
        key = row["id"]
        path = (root / row["image"]).resolve()
        if not path.is_relative_to((root / "images").resolve()) or key in rows:
            raise ValueError("Invalid image location or repeated input ID")
        with Image.open(path) as image:
            if screenshot_hash(image.convert("RGB")) != row["image_sha256"]:
                raise ValueError("Verified training pixels changed")
        rows[key] = dict(row, image=str(path))
    if set(rows) != set(provenance["origins"]) or set(rows) != set(provenance["target_groups"]):
        raise ValueError("Incomplete verified origin mapping")
    return rows, provenance, report["counts"]


def partition(origins):
    apps = {}
    for key, items in origins.items():
        identities = {(r["app"], r["task"]) for r in items}
        if len(identities) != 1:
            raise ValueError("Mixed application or task provenance")
        app, task = identities.pop()
        if app in ("contacts", "markor") and task == "LocalOpen":
            apps[key] = app
    return apps


def match_clicks(slots):
    """Retain paired steps only once in each arm, without using any evaluation score."""
    order = sorted(slots)
    random.Random(42).shuffle(order)
    used = {m: set() for m in MODES}
    selected = []
    for slot in order:
        pair = slots[slot]
        if any(m not in pair or pair[m] in used[m] for m in MODES):
            continue
        selected.append(slot)
        for m in MODES:
            used[m].add(pair[m])
    return selected


def check_separation(train, evaluation):
    if {r["image_sha256"] for r in train}.intersection(r["image_sha256"] for r in evaluation):
        raise ValueError("Training pixels overlap evaluation")


def timer_slots(design, origins):
    plans = design["transfer"]
    if design["version"] != 4 or len(plans) != 40 or len({p["goal"] for p in plans}) != 20:
        raise ValueError("Expected 20 fresh paired timer goals")
    for first, second in zip(plans[::2], plans[1::2]):
        if (first["goal"] != second["goal"] or first["params"] != second["params"]
                or {first["mode"], second["mode"]} != set(MODES)):
            raise ValueError("Mismatched pair")
    slots = defaultdict(dict)
    for key, items in origins.items():
        for origin in items:
            case, step = origin["case"], origin["step"]
            if origin["source"] != 0 or not 1 <= case <= len(plans) or step < 1:
                raise ValueError("Bad source index")
            plan = plans[case - 1]
            if (plan["task"] != "ClockTimerEntry" or plan["app"] != "clock"
                    or any(plan[k] != origin[k] for k in ("app", "task", "mode"))):
                raise ValueError("Unexpected training origin")
            slot = slots[(case - 1) // 2, step]
            if origin["mode"] in slot:
                raise ValueError("Repeated physical action")
            slot[origin["mode"]] = key
    return slots


def prepare(timer, local, manifest, public, output):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    rows, source, counts = load_export(timer)
    if (len(source["sources"]) != 1 or source["sources"][0]["phase"] != "transfer"
            or source["sources"][0]["manifest_sha256"] != file_hash(manifest)
            or counts.get("same_box_different_point", 0)):
        raise ValueError("Require one bound transfer export with unambiguous points")
    slots = timer_slots(read(manifest), source["origins"])
    selected = match_clicks(slots)
    dev_rows, dev_source, _ = load_export(local)
    apps = partition(dev_source["origins"])
    if Counter(apps.values()) != {"contacts": 10, "markor": 8}:
        raise ValueError("Expected the fixed 18-row development split")
    dev = [dict(dev_rows[k], app=app) for k, app in apps.items()]
    test = read(public)
    if len(test) != 501 or len({r["id"] for r in test}) != 501:
        raise ValueError("Expected ScreenSpot mobile regression set")
    check_separation(rows.values(), dev + test)
    if set(source["target_groups"].values()) & {dev_source["target_groups"][k] for k in apps}:
        raise ValueError("Training and development control groups overlap")
    summary = {"paired_available": len(selected), "requested": SIZE, "dev": len(dev),
               "public_sha256": file_hash(public), "manifest_sha256": file_hash(manifest),
               "timer_report_sha256": file_hash(timer / "report.json"),
               "local_report_sha256": file_hash(local / "report.json"), "prefixes": {}}
    for m in MODES:
        summary["prefixes"][m] = {}
        for n in (5, 10, 20):
            keys = [pair[m] for (i, _), pair in slots.items() if i < n and m in pair]
            summary["prefixes"][m][n] = dict(clicks=len(keys), inputs=len(set(keys)),
                                               groups=len({source["target_groups"][k] for k in keys}))
    if len(selected) < SIZE:
        write_json(output / "report.json", dict(summary, status="insufficient_pairs"))
        raise ValueError("Insufficient distinct pairs for the frozen budget")
    pairs = [slots[idx] for idx in selected[:SIZE]]
    arms = {m: [rows[p[m]] for p in pairs] for m in MODES}
    if any(rows[p["script"]]["instruction"] != rows[p["model"]]["instruction"] for p in pairs):
        raise ValueError("Paired actions address different labels")
    summary.update(status="prepared", same_ordered_data=arms["script"] == arms["model"],
                   common_ids=len(set(p["script"] for p in pairs) & set(p["model"] for p in pairs)))
    for name, data in {**arms, "dev": dev}.items():
        write_json(output / f"{name}.json", data)
        summary[name + "_sha256"] = file_hash(output / f"{name}.json")
    write_json(output / "report.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timer", "local", "manifest", "public", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))
