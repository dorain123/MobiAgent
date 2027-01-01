"""Offline Settings replay from UI dumps and the local teacher's request log."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from collect import androidworld_settings as ui
from collect import run_androidworld_settings_trials as runner
from collect.grounding_dataset import file_hash


def read(path):
    return json.loads(path.read_bytes())


def replay(folder, section, mode, request=None, response=None):
    def frame(name):
        return (folder / (name + ".xml")).read_text(encoding="utf-8")

    def home(name):
        xml = frame(name)
        return (frame(name + "_scrolled"), 1) if ui.needs_home_scroll(xml) else (xml, 0)

    def create(**kwargs):
        if request != kwargs or response["model"] != request["model"]:
            raise RuntimeError("Planner input changed")
        choices = [SimpleNamespace(finish_reason=c["finish_reason"], message=SimpleNamespace(**c["message"]))
                   for c in response["choices"]]
        return SimpleNamespace(choices=choices)

    row = dict(section=section, mode=mode, goal=ui.GOALS[section], taps=0, model_calls=0, success=False)
    if read(folder / "planned.json") != row:
        raise ValueError("Planned goal mismatch")
    start, row["setup_swipes"] = home("home")
    visible = row["visible"] = ui.visible_sections(start)
    if section not in visible or ui.page_matches(start, section):
        return dict(row, status="ineligible_start")
    row["model_calls"] = int(mode == "model")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        label, = ui.make_plan(row["goal"], mode, client, visible=visible)
    except RuntimeError as error:
        raise ValueError("Teacher request does not match goal and visible options") from error
    except ValueError:
        return dict(row, status="planner_rejected")
    row["label"] = label
    initial = frame("initial")
    if ui.visible_sections(initial) != visible or ui.page_matches(initial, section):
        return dict(row, status="start_changed")
    row.update(point=list(ui.resolve_label(initial, label)), before_sha256=file_hash(folder / "initial.xml"))
    if read(folder / "decision.json") != row:
        raise ValueError("Decision differs from the label and point derived before the tap")
    row["taps"] = 1
    reset, row["reset_swipes"] = home("reset")
    checks = ui.assess(section, initial, frame("after_one"), frame("after_two"), reset)
    return dict(row, status="returned", **checks)


def audit(root, teacher=None):
    manifest, records = read(root / "manifest.json"), read(root / "records.json")
    phase = "calibration" if teacher is None else "paired"
    plans = []
    for i, section in enumerate(ui.SECTIONS):
        modes = ["script"] if teacher is None else (["script", "model"] if i % 2 == 0 else ["model", "script"])
        plans.extend([[section, mode] for mode in modes])
    if manifest != dict(phase=phase, checker=file_hash(ui.__file__), runner=file_hash(runner.__file__),
                        plans=plans, goals=ui.GOALS) or len(plans) != len(records):
        raise ValueError("Changed Settings study or incomplete run")
    totals = Counter()
    for i, ((section, mode), expected) in enumerate(zip(plans, records), 1):
        folder = root / f"case_{i:03d}"
        request = response = None
        if expected["model_calls"]:
            if mode != "model" or teacher is None:
                raise ValueError("Unexpected planner call")
            prefix = f"request_{totals['model_calls'] + 1:06d}"
            request = read(teacher / (prefix + ".json"))
            response = read(teacher / (prefix + ".response.json"))["response"]
        row = replay(folder, section, mode, request, response)
        row["files"] = {p.name: file_hash(p) for p in folder.iterdir()}
        if row != expected:
            raise ValueError("Replayed outcome or evidence digest differs")
        for key in ("taps", "model_calls", "setup_swipes", "reset_swipes"):
            totals[key] += row.get(key, 0)
        if row["taps"]:
            frames = [(folder / (k + ".xml")).read_text(encoding="utf-8") for k in ("after_one", "after_two")]
            for other in ui.SECTIONS:
                if other != section:
                    totals["alternative_pages"] += 1
                    totals["alternative_matches"] += all(ui.page_matches(x, other) for x in frames)
    if teacher is not None and len(list(teacher.glob("request_*.json"))) != 2 * totals["model_calls"]:
        raise ValueError("Incomplete or extraneous teacher requests")
    summary = dict(planned=len(plans), observed=len(records), by_status=Counter(r["status"] for r in records),
                   by_mode=Counter(r["mode"] for r in records), positive=Counter(r["mode"] for r in records if r["success"]))
    if summary != read(root / "summary.json"):
        raise ValueError("Summary changed")
    return dict(summary, **totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.episodes, args.teacher), indent=2))
