"""Offline AndroidWorld candidate yield, provenance and duplicate sensitivity."""

import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from collect.androidworld_blind_review import NAVIGATION
from collect.androidworld_grounding import single_step_samples
from collect.grounding_dataset import file_hash, screenshot_hash, trace_samples


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def export_rows(quality):
    report = read(quality / "quality_report.json")
    source = quality / "grounding_candidates.json"
    check(file_hash(source) == report["grounding_candidates_sha256"], "Candidate file changed")
    rows = read(source)
    check(len(rows) == len({r["id"] for r in rows}) == report["unique_grounding_candidates"], "Candidate count")
    for row in rows:
        with Image.open(row["image"], formats=["PNG"]) as source_image:
            image = source_image.convert("RGB")
        check(list(image.size) == row["image_size"] and screenshot_hash(image) == row["image_sha256"],
              "Canonical PNG mismatch")
        margin = image.height // 10
        row["interior"] = screenshot_hash(image.crop((0, margin, image.width, image.height - margin)))
    return report, rows


def references(folder, episode_id, counts):
    """Use the exporter's own readers. Keep every reference, even repeated path prefixes."""
    for kind in ("paths", "partial_paths", "steps"):
        for trace in sorted((folder / kind).glob("step_*" if kind == "steps" else "path_*")):
            if not trace.is_dir():
                continue
            if not all((trace / name).is_file() for name in ("actions.json", "react.json")):
                counts["missing_trace_json"] += 1
                if not any(trace.iterdir()):
                    counts["empty_trace_folders"] += 1
                continue
            reader = single_step_samples if kind == "steps" else trace_samples
            for row in reader(trace, episode_id, counts):
                yield row, dict(kind=kind, trace=trace.name, step=row["step"])


def load_batch(name, manifest, episodes, quality):
    report, rows = export_rows(quality)
    plan = read(manifest)
    binding = episodes / "input_binding.json"
    check(file_hash(manifest) == report["manifest_sha256"] == read(binding)["manifest_sha256"]
          and file_hash(binding) == report["input_binding_sha256"], "Batch binding mismatch")
    order = [e["episode_id"] for e in plan["episodes"]]
    records = read(episodes / "progress.json")["records"]
    observed = [r["episode_id"] for r in records]
    check(len(set(order)) == len(order) == report["planned_episodes"]
          and len(observed) == report["recorded_episodes"]
          and observed == [r["episode_id"] for r in report["episodes"]]
          and observed == [key for key in order if key in observed], "Execution order mismatch")
    by_id = {r["id"]: r for r in rows}
    receipts = {r["episode_id"]: r for r in records}
    origins = {key: [] for key in by_id}
    events = []
    for expected in plan["episodes"]:
        eid, app = expected["episode_id"], expected["app"]
        folder = episodes / eid
        event = dict(batch=name, episode=eid, app=app, status="missing", refs=[], counts={})
        events.append(event)
        if eid not in receipts:
            check(not (folder / "episode.json").exists(), "Unaccounted episode")
            continue
        record = receipts[eid]
        check(read(folder / "episode.json") == record and record["app"] == app, "Receipt mismatch")
        counts = Counter()
        for key in ("model_calls", "physical_action_attempts", "elapsed_seconds", "complete_paths", "partial_paths"):
            if record.get(key) is None:
                counts["missing_" + key] += 1
            else:
                counts[key] += record[key]
        actions = list((folder / "observed_actions").glob("action_*"))
        if record.get("physical_action_attempts") is not None:
            counts["missing_action_folders"] += max(0, record["physical_action_attempts"] - len(actions))
        for path in actions:
            action = path / "action.json"
            counts["action_" + (read(action)["status"] if action.exists() else "missing_record")] += 1
        if record.get("teardown") != "completed":
            counts["teardown_incomplete"] += 1
        event.update(status=record["status"], counts=counts)
        for row, ref in references(folder, eid, counts):
            key = row["id"]
            check(key in by_id and all(row[f] == by_id[key][f] for f in
                  ("image_sha256", "point_pixels", "instruction")), "Trace differs from export; check JPEG decoder")
            origins[key].append(dict(episode=eid, **ref))
            event["refs"].append((key, ref["kind"]))
    for key, refs in origins.items():
        check(refs and list(dict.fromkeys(r["episode"] for r in refs)) == by_id[key]["source_episode_ids"]
              and set(r["kind"] for r in refs) == set(by_id[key]["source_evidence_kinds"]), "Source mismatch")
    check(sum(map(len, origins.values())) == report["conversion_counts"].get("candidate_occurrences", 0),
          "Reference count mismatch")
    return events, by_id, dict(binding=file_hash(binding), budget=plan["budget"], origins=origins,
                               png_rows=len(rows), candidates_sha256=report["grounding_candidates_sha256"])


def sensitivity(rows):
    """Alternative grouping keys are diagnostics, never edits to the primary ID."""
    labels, screens, screen_boxes, interior_boxes, app_boxes = (set() for _ in range(5))
    anchors, exact_points = {}, set()
    navigation = 0
    for row in rows:
        label = " ".join(row["instruction"].casefold().split())
        labels.add(label)
        navigation += label in NAVIGATION
        screens.add(row["image_sha256"])
        box = tuple(row["bbox"])
        screen_boxes.add((row["image_sha256"], box))
        interior_boxes.add((row["app"], row["interior"], box))
        app_boxes.add((row["app"], box))
        x, y = row["point_pixels"]
        family = (row["app"], row["interior"], label)
        exact_points.add((family, x, y))
        points = anchors.setdefault(family, [])
        if not any(max(abs(x - px), abs(y - py)) <= 4 for px, py in points):
            points.append((x, y))
    return dict(labels=len(labels), repeated_labels=len(rows) - len(labels), navigation=navigation,
                screens=len(screens), screen_boxes=len(screen_boxes), interior_boxes=len(interior_boxes),
                app_boxes=len(app_boxes), interior_label_point_exact=len(exact_points),
                interior_label_point_4px=sum(map(len, anchors.values())))


def curve(events, candidates, checkpoints):
    planned, observed, statuses, counts, kinds, by_app = (Counter() for _ in range(6))
    first, points = {}, []
    previous = 0
    for n, event in enumerate(events, 1):
        app = event["app"]
        planned[app] += 1
        statuses[event["status"]] += 1
        if event["status"] != "missing":
            observed[app] += 1
        counts.update(event["counts"])
        for key, kind in event["refs"]:
            kinds[kind] += 1
            if key not in first:
                first[key] = dict(slot=n, batch=event["batch"], episode=event["episode"], app=app)
                by_app[app] += 1
        if n in checkpoints or n == len(events):
            points.append(dict(planned=n, recorded=observed.total(), planned_apps=dict(planned),
                               observed_apps=dict(observed), statuses=dict(statuses), counts=dict(counts),
                               sources=dict(kinds), references=kinds.total(), repeated_refs=kinds.total() - len(first),
                               unique=len(first), added=len(first) - previous, candidate_apps=dict(by_app),
                               **sensitivity([candidates[k] for k in first])))
            previous = len(first)
    return dict(points=points, first=first)


def audit(batches, checkpoints):
    groups, all_events, combined = {}, [], {}
    for name, manifest, episodes, quality in batches:
        events, rows, source = load_batch(name, Path(manifest), Path(episodes), Path(quality))
        check(name not in groups and all(g["binding"] != source["binding"] for g in groups.values()),
              "Repeated batch or label")
        groups[name] = {**source, **curve(events, rows, checkpoints)}
        all_events.extend(events)
        for key, row in rows.items():
            prior = combined.setdefault(key, row)
            check(all(prior[k] == row[k] for k in ("image_sha256", "instruction", "point_pixels")),
                  "Conflicting shared candidate ID")
    return dict(pillow=Image.__version__, groups=groups, pooled=curve(all_events, combined, checkpoints),
                limits="Unrated candidates. Pooled order follows supplied batches. No semantic or task success estimate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--batch", action="append", nargs=4, metavar=("NAME", "MANIFEST", "EPISODES", "QUALITY"))
    command.add_argument("--verify-png", action="append", type=Path, metavar="QUALITY")
    parser.add_argument("--at", type=int, nargs="+", default=[5, 10, 20, 40])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.verify_png:
        checks = []
        for folder in args.verify_png:
            report, rows = export_rows(folder)
            checks.append(dict(candidates_sha256=report["grounding_candidates_sha256"], decoded_rows=len(rows),
                               distinct_images=len({r["image_sha256"] for r in rows})))
        result = dict(pillow=Image.__version__, verified=checks)
    else:
        result = audit(args.batch, args.at)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
