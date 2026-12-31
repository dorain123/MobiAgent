"""Check historical click labels against same-index UIAutomator trees, offline."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import permutations
import json
import logging
from pathlib import Path
import re
from statistics import mean
from typing import NamedTuple
import xml.etree.ElementTree as ET

from PIL import Image

from collect.audit_autosearch_inventory import GLOBS, sha
from collect.audit_autosearch_membership import check, membership
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


class Evidence(NamedTuple):
    box_seen: bool = False
    label: tuple | None = None
    owner: tuple | None = None


def normalize(text):
    return " ".join(text.casefold().split())


def contains(box, point):
    return bool(box and box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3])


def assess(xml, text, point, bounds, size):
    root = ET.fromstring(xml)
    if root.tag != "hierarchy":
        raise ValueError("Expected Android hierarchy")
    label = normalize(text)
    boxes, matches, owners = {}, [], []
    for node in root.iter("node"):
        if node.get("visible-to-user") != "true":
            continue
        if label and label in {normalize(node.get(k, "")) for k in ("text", "content-desc")}:
            matches.append(node)
        rect = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", node.get("bounds", ""))
        box = tuple(map(int, rect.groups())) if rect else None
        if box and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]:
            boxes[node] = box
        if (node.get("enabled") == node.get("clickable") == "true"
                and (box is None or contains(box, point))):
            owners.append(node)
    seen = bounds in boxes.values() and contains(bounds, point)
    if len(matches) != 1:
        return Evidence(seen)
    target = matches[0]
    if target.get("enabled") != "true" or target.get("password") == "true":
        return Evidence(seen)
    # Preserve a unique label box even on misses so point swaps have the same denominator.
    box = boxes.get(target)
    if not contains(box, point) or len(owners) != 1:
        return Evidence(seen, box)
    owner = owners[0]
    if (owner not in boxes or owner.get("selected") == "true" or owner.get("password") == "true"
            or not owner.get("package") or owner.get("package") != target.get("package")
            or bounds not in (box, boxes[owner]) or target not in owner.iter()):
        return Evidence(seen, box)
    return Evidence(seen, box, boxes[owner])


def inspect_inventory(source, inventory):
    summary = json.loads((inventory / "summary.json").read_bytes())
    ledger = inventory / "private_hashes.jsonl"
    check(file_hash(ledger) == summary["ledger_sha256"], "Inventory changed")
    traces = {sha(p.relative_to(source).as_posix().encode()): p for glob in GLOBS
              for folder in source.glob(glob) for p in folder.glob("path_*") if p.is_dir()}
    check(len(traces) == summary["groups"]["all"]["counts"]["paths"], "Source set changed")
    rows, cache, sizes = {}, {}, {}
    stats = Counter(references=0, missing_xml=0, malformed_xml=0)
    xml_digest = hashlib.sha256()
    with ledger.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            entry = json.loads(line)
            trace = traces.pop(entry["path_sha256"])
            if number % 500 == 0:
                logging.info("Checked %d paths, %d candidate IDs", number - 1, len(rows))
            if not entry["clicks"]:
                continue
            files = {}
            for name in ("actions", "react"):
                raw = (trace / f"{name}.json").read_bytes()
                check(sha(raw) == entry[name + "_sha256"], "Source action or description changed")
                files[name] = json.loads(raw)
            for item in entry["clicks"]:
                stats["references"] += 1
                cid, rgb, step = item["id"], item["rgb"], item["step"]
                action = files["actions"]["actions"][step - 1]
                params = files["react"][step - 1]["function"]["parameters"]
                box = params.get("box", {})
                desc = params.get("target_element") or box.get("text") or box.get("content_desc")
                x, y = action["position_x"], action["position_y"]
                bounds = tuple(action["bounds"])
                photo = trace / f"{step}.jpg"
                check(sha(f"{rgb}:{desc}:{x}:{y}".encode()) == cid and file_hash(photo) == item["file"],
                      "Candidate or image changed")
                if item["file"] not in sizes:
                    with Image.open(photo) as original:
                        image = original.convert("RGB")
                        check(screenshot_hash(image) == rgb, "Decoded pixels differ from inventory")
                        sizes[item["file"]] = image.size
                w, h = sizes[item["file"]]
                if cid not in rows:
                    rows[cid] = dict(id=cid, image=str(photo.resolve()), image_sha256=rgb,
                                     image_size=[w, h], point_pixels=[x, y],
                                     point=[round(x / w * 1000), round(y / h * 1000)],
                                     bbox=[v / d for v, d in zip(bounds, (w, h, w, h))],
                                     instruction=desc.strip(), step=step, app=entry["app"],
                                     session=entry["session"], source=str(trace.resolve()),
                                     label_source="recorded_click", description_source=item["description_source"],
                                     semantic_completion="unverified", evidence=set(), sessions=set())
                row = rows[cid]
                row["sessions"].add(entry["session"])
                path = trace / f"{step}.xml"
                payload = path.read_bytes() if path.is_file() else None
                digest = sha(payload) if payload is not None else "missing"
                xml_digest.update(f"{entry['path_sha256']}:{step}:{digest}\n".encode())
                key = cid, bounds, digest
                if payload is None:
                    stats["missing_xml"] += 1
                    row["evidence"].add(Evidence())
                    continue
                if key not in cache:
                    try:
                        cache[key] = assess(payload, desc, (x, y), bounds, (w, h))
                    except (ET.ParseError, ValueError, LookupError):
                        cache[key] = None
                if cache[key] is None:
                    stats["malformed_xml"] += 1
                row["evidence"].add(cache[key] or Evidence())
    expected = summary["groups"]["all"]
    check(not traces and stats["references"] == expected["counts"]["click_refs"]
          and len(rows) == expected["unique"]["id"], "Incomplete inventory")
    return list(rows.values()), dict(stats, xml_sha256=xml_digest.hexdigest(), ledger_sha256=file_hash(ledger))


def consensus(row, field):
    values = {getattr(e, field) for e in row["evidence"]}
    return next(iter(values)) if len(values) == 1 else None


def filter_inputs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["image_sha256"], normalize(row["instruction"])].append(row)
    selected = []
    for items in grouped.values():
        owners = {consensus(row, "owner") for row in items}
        labels = {consensus(row, "label") for row in items}
        if None in owners or None in labels or len(owners) != 1 or len(labels) != 1:
            continue
        first = min(items, key=lambda row: row["id"])
        result = {k: v for k, v in first.items() if k not in ("evidence", "sessions")}
        result["ui_filter"] = dict(label_box=next(iter(labels)), clickable_box=next(iter(owners)),
                                   sessions=sorted(set().union(*(row["sessions"] for row in items))),
                                   candidate_ids=sorted(row["id"] for row in items))
        selected.append(result)
    return selected


def summarize(rows):
    by_image = defaultdict(list)
    counts = Counter(candidates=len(rows), recorded_box=0, unique_label_hit=0, unique_owner_hit=0)
    for row in rows:
        label = consensus(row, "label")
        by_image[row["image_sha256"]].append((normalize(row["instruction"]), row["point_pixels"], label))
        counts["recorded_box"] += all(e.box_seen for e in row["evidence"])
        counts["unique_label_hit"] += contains(label, row["point_pixels"])
        counts["unique_owner_hit"] += label is not None and consensus(row, "owner") is not None
    swap = Counter(images=0, pairs=0, own=0, other=0)
    own_rates, other_rates = [], []
    for items in by_image.values():
        before = swap.copy()
        for (name, point, box), (alt, other, _) in permutations(items, 2):
            if name != alt and point != other:
                swap["pairs"] += 1
                swap["own"] += contains(box, point)
                swap["other"] += contains(box, other)
        pairs = swap["pairs"] - before["pairs"]
        if pairs:
            swap["images"] += 1
            own_rates.append((swap["own"] - before["own"]) / pairs)
            other_rates.append((swap["other"] - before["other"]) / pairs)
    swap["image_mean_own"] = mean(own_rates) if own_rates else None
    swap["image_mean_other"] = mean(other_rates) if other_rates else None
    chosen = filter_inputs(rows)
    return dict(counts, swap=dict(swap), inputs=len(chosen),
                screens=len({r["image_sha256"] for r in chosen}),
                labels=len({normalize(r["instruction"]) for r in chosen}))


def run(source, inventory, data, overlap, output, prepare_contrast=False):
    prior = membership(inventory, data, overlap)
    output.mkdir(parents=True)
    rows, evidence = inspect_inventory(source, inventory)
    validation = set(prior["matched"]["validation"]["recorded_sessions"])
    excluded = {r["image_sha256"] for r in rows if r["sessions"] & validation}
    cohorts = {"all": rows}
    for split in ("train", "validation"):
        ids = {row["id"] for row in json.loads((data / f"{split}.json").read_bytes())}
        cohorts[split] = [r for r in rows if r["id"] in ids]
    excluded.update(r["image_sha256"] for r in cohorts["train"])
    cohorts["additional"] = [row for row in rows if row["image_sha256"] not in excluded]
    check(len(cohorts["additional"]) == prior["additional_unseen_pixels"]["ids"], "Split exclusion changed")
    report = {k: summarize(v) for k, v in cohorts.items()}
    private = output / "private_additional.json"
    selected = filter_inputs(cohorts["additional"])
    write_json(private, selected)
    if prepare_contrast:
        from collect.autosearch_ui_pairs import prepare_pairs

        prepare_pairs(cohorts["additional"], selected, output / "pairs")
    write_json(output / "summary.json", dict(cohorts=report, evidence=evidence, script_sha256=file_hash(__file__),
               private_sha256=file_hash(private), scope="Retrospective XML consistency only. No task or human ratings."))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "inventory", "data", "overlap", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--prepare-contrast", action="store_true", help="Match 512 clicks per policy by source")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(**vars(parser.parse_args()))))
