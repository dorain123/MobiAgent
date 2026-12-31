"""Export local-only, audited click supervision. No model or device access."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image

from collect.androidworld_contracts import PACKAGES, bound_decision
from collect.androidworld_trial_audit import audit_trials
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def target_box(nodes, app, label, point, size):
    """Reject duplicate labels, overlapping actionable nodes and off-screen bounds."""
    x, y = point
    active = [n for n in nodes if n.get("is_visible") is True and n.get("is_enabled") is True
              and (n.get("is_clickable") or n.get("is_editable") or n.get("is_long_clickable"))]
    matches = [n for n in active if n.get("package_name") == PACKAGES[app] and n.get("is_clickable")
               and label in (n.get("text"), n.get("content_description"))]
    if len(matches) != 1 or matches[0].get("is_selected"):
        return None
    hits = []
    for node in active:
        box = node.get("bbox_pixels") or {}
        bounds = [box.get(k) for k in ("x_min", "y_min", "x_max", "y_max")]
        if not all(type(v) is int for v in bounds):
            return None
        left, top, right, bottom = bounds
        if left <= x < right and top <= y < bottom:
            if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
                return None
            hits.append(bounds)
            if node is not matches[0]:
                return None
    return hits[0] if hits else None


def extract(folder, app, counts):
    record = read(folder / "action.json")
    decision = bound_decision(folder, record)
    if decision["checker"] == "setup":
        counts["setup"] += 1
        return None
    intent = decision["intent"]
    label = intent.split("'", 1)[1][:-1]  # Format already checked by audit_trials.
    point = [record["action"][key] for key in ("x", "y")]
    before = record["before"]
    size = before["image_size"]
    box = target_box(read(folder / "before_elements.json"), app, label, point, size)
    if not box or before.get("near_uniform_interior_flag"):
        counts["excluded_geometry_or_frame"] += 1
        return None
    pixels = before["pixel_sha256"]
    # Group different times, number prefixes and small content changes at the same target.
    group = digest([app, intent, size, box])
    row = dict(id=digest([pixels, intent]), image=f"images/{pixels}.png", image_sha256=pixels,
               instruction=intent, image_size=size, point_pixels=point,
               point=[round(x / d * 1000) for x, d in zip(point, size)],
               bbox=[x / d for x, d in zip(box, size * 2)])
    return row, group


def export(sources, output):
    if output.exists():
        raise FileExistsError("Use a fresh local export directory")
    if not sources or len({phase.resolve() for _, phase in sources}) != len(sources):
        raise ValueError("Supply distinct source phases")
    bindings = []
    for manifest, phase in sources:
        if phase.name not in ("local", "transfer"):
            raise ValueError("Only local and transfer phases are eligible")
        audit = audit_trials(manifest, phase)
        bindings.append(dict(phase=phase.name, manifest_sha256=audit["manifest_sha256"],
                             records_sha256=file_hash(phase / "records.json")))

    counts = Counter()
    rows, origins, images, groups = {}, {}, {}, {}
    objectives, templates = set(), set()
    for source, (_, phase) in enumerate(sources):
        for index, receipt in enumerate(read(phase / "records.json"), 1):
            counts["attempts"] += 1
            if not (receipt["status"] == "returned" and receipt["initial"] == 0 and receipt["final"] == 1):
                counts["excluded_attempts"] += 1
                counts["excluded_attempt_clicks"] += receipt["physical_attempts"]
                continue
            case_dir = phase / f"case_{index:03d}"
            case = read(case_dir / "case.json")
            app, task = case["app"], case["task"]
            for step in range(1, receipt["physical_attempts"] + 1):
                folder = case_dir / "observed_actions" / f"action_{step:04d}"
                result = extract(folder, app, counts)
                if result is None:
                    continue
                row, group = result
                key = row["id"]
                if key in rows:
                    if rows[key]["bbox"] != row["bbox"] or groups[key] != group:
                        raise ValueError("Identical input has conflicting target regions")
                    counts["same_box_different_point" if rows[key] != row else "identical_labels"] += 1
                templates.add(task)
                objectives.add((task, app, case["goal"]))
                counts["accepted_clicks"] += 1
                counts[f"accepted_{phase.name}"] += 1
                # Keep the first observed point inside the same verified control, never average.
                rows.setdefault(key, row)
                groups[key] = group
                images[row["image_sha256"]] = folder / "before.png"
                origins.setdefault(key, []).append(dict(source=source, case=index, step=step,
                                                        mode=case["mode"], task=task, app=app))

    if not rows:
        raise ValueError("No eligible supervision")
    counts.update(exact_inputs=len(rows), images=len(images), target_groups=len(set(groups.values())),
                  task_templates=len(templates), distinct_objectives=len(objectives))
    output.mkdir(parents=True)
    (output / "images").mkdir()
    for pixels, path in images.items():
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if screenshot_hash(rgb) != pixels:
                raise ValueError("Pre-action pixels changed")
            rgb.info.clear()
            rgb.save(output / "images" / f"{pixels}.png")
    write_json(output / "train.json", list(rows.values()))
    write_json(output / "provenance.json", dict(sources=bindings, origins=origins, target_groups=groups))
    report = dict(counts=counts, scope="local_development_only_not_held_out",
                  train_sha256=file_hash(output / "train.json"), provenance_sha256=file_hash(output / "provenance.json"))
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, type=Path, action="append", required=True,
                        metavar=("MANIFEST", "PHASE"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output)["counts"]))


if __name__ == "__main__":
    main()
