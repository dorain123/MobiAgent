"""Prospective local re-execution and goal-conditioned Clock transfer on the pilot AVD."""

import argparse
from collections import Counter
import dataclasses
import json
from pathlib import Path
import random
import subprocess
import time

from collect import androidworld_contracts as local
from collect import androidworld_timer_transfer as clock_ui
from collect.androidworld_compat import launch_pilot_app, load_pilot_env, prepare_local_androidworld
from collect.run_androidworld_collection import file_hash, task_types, write_json


REVISION = "2482603679e6e0f021b71885a39cd22fb4676550"
PRELUDE = {"Contacts": "Highlights", "Files": "QuickNote", "Clock": "Alarm"}


def build_design(goals, *, version=2):
    from android_world.task_evals.single import clock

    if version not in (1, 2, 3, 4):
        raise ValueError("Unknown task trial design")

    def clock_case(cls, params):
        return dict(app="clock", task=cls.__name__, params=params, goal=cls(dict(params)).goal)

    calibration = clock_case(clock.ClockTimerEntry, {"hours": 12, "minutes": 34, "seconds": 56})

    def timer(seed):
        random.seed(seed)
        return clock_case(clock.ClockTimerEntry, clock.ClockTimerEntry.generate_random_params())

    cases = [clock_case(clock.ClockStopWatchRunning, {}), *(timer(seed) for seed in range(430001, 430006))]
    forbidden = {calibration["goal"], *(query for query, _, _ in clock_ui.TIMER_EXAMPLES)}
    if version == 4:
        forbidden.update(case["goal"] for case in cases)
        cases = [timer(seed) for seed in range(440001, 440021)]
    targets = {case["goal"] for case in cases}
    if targets & forbidden or len(targets) != len(cases):
        raise ValueError("Duplicate goal or overlap with examples, calibration or earlier split")
    transfer = []
    for i, case in enumerate(cases):
        for mode in (["script", "model"] if i % 2 == 0 else ["model", "script"]):
            transfer.append(dict(case, mode=mode))
    sessions, seen = [], set()
    for index, item in enumerate(goals):
        app, label = item["app"], item["label"]
        if label not in local.CHECKS.get(app, {}) or (app, label) in seen:
            raise ValueError("Unsupported or duplicate local goal")
        seen.add((app, label))
        if item.get("origin") != "post_action_discovery" or not item.get("source_action_sha256"):
            raise ValueError("Discovery provenance is required")
        # These task classes provide reset only. Their hidden parameters are never used as goals.
        reset = {"contacts": "ContactsAddContact", "markor": "MarkorCreateNote", "clock": "ClockStopWatchRunning"}[app]
        random.seed(420000 + index)
        params = task_types()[reset].generate_random_params()
        for mode in (["fixed", "live"] if index % 2 == 0 else ["live", "fixed"]):
            sessions.append(dict(app=app, label=label, goal=f"Open '{label}'", mode=mode, task="LocalOpen",
                                 reset=reset, params=params, prelude=PRELUDE.get(label),
                                 source=item["source"], source_action_sha256=item["source_action_sha256"]))
    return {"revision": REVISION, "version": version, "local": sessions, "transfer": transfer,
            "calibration": [dict(calibration, mode="script")],
            "limits": {"seconds": 120, "model_calls": 1, "actions": 8}}


def check_calibration(path):
    rows = json.loads(path.read_bytes())
    required = dict(mode="script", initial=0, final=1, reset=0, status="returned", teardown="completed")
    if len(rows) != 1 or not all(rows[0].get(k) == v for k, v in required.items()):
        raise ValueError("Clock transfer requires a verified negative, positive and reset")


def summarize(planned, records):
    groups = {}
    for item in planned:
        key = item["task"] + "/" + item["mode"]
        group = groups.setdefault(key, Counter(planned=0, attempted=0, observed=0, positive=0))
        group["planned"] += 1
    for row in records:
        group = groups[row["task"] + "/" + row["mode"]]
        group["attempted"] += 1
        group["observed"] += row.get("final") is not None
        group["positive"] += row.get("final") == 1
        group[row["status"]] += 1
        group["physical_attempts"] += row.get("physical_attempts", 0)
        group["model_calls"] += row.get("model_calls", 0)
    return groups


def _elements(env):
    return [dataclasses.asdict(e) for e in env.get_state(wait_to_stabilize=True).ui_elements]


def _fixed_point(root, plan):
    batch, episode, index = plan["source"]
    source = (root / batch / episode / "observed_actions" / f"action_{index:04d}" / "action.json").resolve()
    if not source.is_relative_to(root.resolve()) or file_hash(source) != plan["source_action_sha256"]:
        raise ValueError("Unverified source coordinate")
    row = json.loads(source.read_bytes())
    if row["status"] != "executed" or row["action"]["action_type"] != "click":
        raise ValueError("Missing real source click")
    return row["action"]["x"], row["action"]["y"]


def ready_contacts(env, device, nodes, history):
    """Wait for two consistent selected-tab observations before relying on a reset."""
    deadline = time.monotonic() + 25
    previous = None
    restored = False
    while time.monotonic() < deadline:
        tabs = tuple(sorted(n["resource_id"] for n in nodes if n.get("is_selected") and n.get("is_visible")
                            and n.get("resource_id") in {local.PACKAGES["contacts"] + ":id/" + title
                                                         for title in ("contacts", "highlights", "nav_manage")}))
        if len(tabs) == 1 and tabs == previous:
            if tabs[0].endswith(":id/contacts"):
                if local.classify("contacts", "Contacts", nodes, nodes) == "already_present":
                    return nodes
            elif not restored:
                with device.decision("Restore Contacts starting tab", history=history, checker="setup"):
                    device.click(*local.resolve_label("contacts", "Contacts", nodes))
                history.append("reset_contacts")
                restored = True
        previous = tabs
        time.sleep(.25)
        nodes = _elements(env)
    raise TimeoutError("Contacts start page could not be independently confirmed")


def _run_local(env, device, plan, history_root, row, version):
    app, label = plan["app"], plan["label"]
    history = []
    nodes = _elements(env)
    if app == "contacts" and any(n.get("resource_id") == local.PACKAGES[app] + ":id/og_tooltip_scrim_view"
                                   and n.get("is_visible") and n.get("is_clickable")
                                   and n.get("bbox_pixels") == dict(x_min=0, x_max=1080, y_min=0, y_max=2400)
                                   for n in nodes):
        with device.decision("Dismiss contact onboarding overlay", history=history, checker="setup"):
            device.click(180, 2320)
        history.append("dismiss_overlay")
        nodes = _elements(env)
    if app == "contacts" and version >= 2:
        nodes = ready_contacts(env, device, nodes, history)
        row["start_page_confirmed"] = True
    if plan["prelude"]:
        target = plan["prelude"]
        with device.decision(f"Open '{target}'", history=history, checker="setup"):
            device.click(*local.resolve_label(app, target, nodes))
        updated = _elements(env)
        if local.classify(app, target, nodes, updated) != "observed":
            row["status"] = "setup_unconfirmed"
            return
        history.append(target)
        nodes = updated
    if local.classify(app, label, nodes, nodes) in ("already_present", "unknown"):
        row["status"] = "invalid_initial"
        return
    row["initial"] = 0
    with device.decision(plan["goal"], history=history, checker="local_open_v1"):
        if plan["mode"] == "fixed":
            x, y = _fixed_point(history_root, plan)
            if local.label_at(app, nodes, x, y) != label:
                row["status"] = "unsafe_replay_abstained"
                return
        else:
            x, y = local.resolve_label(app, label, nodes)
        device.click(x, y)
    folder = device.output / f"action_{device.action_count:04d}"
    record = json.loads((folder / "action.json").read_bytes())
    decision = local.bound_decision(folder, record)
    if decision["intent"] != plan["goal"] or decision["checker"] != "local_open_v1":
        raise ValueError("Mismatched pre-action goal")
    before, after = (json.loads((folder / f"{s}_elements.json").read_bytes()) for s in ("before", "after"))
    result = local.classify(app, label, before, after)
    if local.label_at(app, before, x, y) != label:
        result = "changed_before_execution"
    row["effect"] = result
    row["final"] = {"observed": 1, "unconfirmed": 0}.get(result)
    row["status"] = "returned"


def _run_clock(env, device, task, plan, client, row, version):
    row["initial"] = float(task.is_successful(env))
    if row["initial"] != 0:
        row["status"] = "invalid_initial"
        return
    if plan["mode"] == "model":
        device.budget.take_model_call()
    try:
        labels = clock_ui.make_plan(plan["goal"], plan["mode"], client,
                                    examples=version >= 2, structured=version >= 3)
    except ValueError:
        row["status"] = "planner_rejected"
    else:
        write_json(device.output.parent / "plan.json", {"labels": labels, "created_unix_ns": time.time_ns()})
        for i, label in enumerate(labels):
            try:
                with device.decision(f"Press '{label}'", history=labels[:i], checker=plan["task"]):
                    point = clock_ui.resolve_label(_elements(env), label)
                    device.click(*point)
            except ValueError as error:
                row.update(status="control_unavailable", failed_step=i + 1, reason=str(error))
                break
        else:
            row["status"] = "returned"
    # No intermediate oracle feedback or repair. A rejected plan still gets a final check.
    row["final"] = float(task.is_successful(env))


def run_case(env, plan, directory, args, limits, client):
    from android_world.env import adb_utils
    from android_world.task_evals.single import clock
    from auto_explore.adapters.androidworld import AndroidWorldDevice, PilotBudget, PilotBudgetExceeded

    directory.mkdir()
    write_json(directory / "case.json", plan)
    row = dict(task=plan["task"], mode=plan["mode"], app=plan["app"], status="initializing", final=None)
    write_json(directory / "receipt.json", row)
    registry = {**task_types(), "ClockTimerEntry": clock.ClockTimerEntry}
    task_cls = registry[plan.get("reset", plan["task"])]
    task = task_cls(dict(plan["params"]))
    device = AndroidWorldDevice(env, adb_path=args.sdk / "platform-tools/adb.exe", app_name=plan["app"],
                                output=directory / "observed_actions", budget=PilotBudget(**limits))
    initialized = False
    started = time.perf_counter()
    try:
        task.initialize_task(env)
        initialized = True
        launch_pilot_app(plan["app"], env.controller)
        for setting in ("pointer_location", "show_touches"):
            adb_utils.issue_generic_request(f"shell settings put system {setting} 0", env.controller)
        device.wait_for_interactive_state()
        row["initial_obs"] = device._observe(directory, "initial")
        if plan["task"] == "LocalOpen":
            _run_local(env, device, plan, args.history_root, row, args.version)
        else:
            _run_clock(env, device, task, plan, client, row, args.version)
        row["final_obs"] = device._observe(directory, "final")
    except PilotBudgetExceeded as error:
        row.update(status="budget_exhausted", reason=str(error))
    except (ValueError, TimeoutError, RuntimeError, OSError) as error:
        row.update(status="technical_error", error_type=type(error).__name__, reason=str(error))
    finally:
        row.update(physical_attempts=device.budget.actions, model_calls=device.budget.model_calls,
                   teardown="pending" if initialized else "not_initialized")
        write_json(directory / "receipt.json", row)
        if initialized:
            task.tear_down(env)
            row["teardown"] = "completed"
        row["elapsed_seconds"] = time.perf_counter() - started
        write_json(directory / "receipt.json", row)
    if args.phase == "calibration":
        replacement = task_cls(dict(plan["params"]))
        replacement.initialize_task(env)
        try:
            launch_pilot_app(plan["app"], env.controller)
            device.wait_for_interactive_state()
            row["reset"] = float(replacement.is_successful(env))
        finally:
            replacement.tear_down(env)
        write_json(directory / "receipt.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["prepare", "calibration", "local", "transfer"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=(1, 2, 3, 4), help="Select a design at prepare time")
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--history-root", type=Path)
    parser.add_argument("--smoke-proof", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare_local_androidworld()
    from android_world.env import env_launcher

    upstream = Path(env_launcher.__file__).resolve().parents[2]
    if subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Unexpected AndroidWorld revision")
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), Path(local.__file__), Path(clock_ui.__file__),
               root / "auto_explore/src/auto_explore/adapters/androidworld.py",
               root / "collect/androidworld_compat.py", root / "collect/run_androidworld_collection.py",
               root / "collect/androidworld_transition_audit.py", root / "collect/serve_local_teacher.py"]
    hashes = {p.name: file_hash(p) for p in sources}
    if args.phase == "prepare":
        if args.manifest.exists() or not args.discovery:
            parser.error("Provide discovery and a new manifest path")
        discovery = json.loads(args.discovery.read_bytes())
        design = build_design(discovery["goals"], version=args.version or 2)
        write_json(args.manifest, {**design, "source_sha256": hashes, "discovery_sha256": file_hash(args.discovery)})
        print(json.dumps({phase: len(design[phase]) for phase in ("local", "calibration", "transfer")}))
        return
    if not args.sdk or not args.output or args.output.exists() or not args.smoke_proof or not args.discovery:
        parser.error("Require SDK, discovery, smoke proof and fresh output")
    design = json.loads(args.manifest.read_bytes())
    if design["source_sha256"] != hashes or design["revision"] != REVISION:
        raise ValueError("Frozen code changed")
    if design["discovery_sha256"] != file_hash(args.discovery):
        raise ValueError("Discovery source changed")
    if args.version is not None and args.version != design["version"]:
        raise ValueError("Version conflicts with frozen design")
    args.version = design["version"]
    expected = build_design(json.loads(args.discovery.read_bytes())["goals"], version=args.version)
    if any(design[key] != value for key, value in expected.items()):
        raise ValueError("Frozen task parameters, order or budgets changed")
    smoke = json.loads(args.smoke_proof.read_bytes())
    resets = smoke["continuous_reset_readiness_checks"]
    if (smoke["status"] != "all_three_task_oracle_and_reset_checks_passed" or len(resets) != 6
            or any(item["initial_oracle"] != 0 for item in resets)):
        raise ValueError("Missing task reset calibration")
    if args.phase == "local" and not args.history_root:
        parser.error("Local re-execution needs the private source root for fixed-coordinate controls")
    client = None
    if args.phase == "transfer":
        from openai import DefaultHttpxClient, OpenAI

        if not args.calibration:
            parser.error("New target needs separate calibration evidence")
        check_calibration(args.calibration)
        receipt = json.loads(args.calibration.with_name("binding.json").read_bytes())
        if receipt.get("phase") != "calibration" or receipt["manifest_sha256"] != file_hash(args.manifest):
            raise ValueError("Unrelated calibration evidence")
        transport = DefaultHttpxClient(trust_env=False)
        health = transport.get("http://127.0.0.1:8126/health", timeout=10).json()
        if (health["model_id"] != "autosearch-local-qwen3b" or health["precision"] != "bfloat16"
                or health.get("quantization", "none") != "none" or health["revision"] != "66285546d2b821cf421d4f5eb2576359d3770cd3"):
            raise ValueError("Unexpected teacher")
        client = OpenAI(base_url="http://127.0.0.1:8126/v1", api_key="local", max_retries=0,
                        timeout=80, http_client=transport)
    args.output.mkdir()
    write_json(args.output / "binding.json", {"phase": args.phase, "manifest_sha256": file_hash(args.manifest),
               "smoke_sha256": file_hash(args.smoke_proof), "source_sha256": hashes,
               "calibration_sha256": file_hash(args.calibration) if args.calibration else None})
    env = load_pilot_env(args.sdk / "platform-tools/adb.exe")
    plans = design[args.phase]
    records = []
    for index, plan in enumerate(plans, 1):
        row = run_case(env, plan, args.output / f"case_{index:03d}", args, design["limits"], client)
        records.append(row)
        write_json(args.output / "records.json", records)
        write_json(args.output / "summary.json", summarize(plans, records))
        print(index, row["task"], row["mode"], row["status"], row["final"], flush=True)
        if row["teardown"] != "completed":
            raise RuntimeError("Invalid reset lifecycle")
    if args.phase == "calibration":
        check_calibration(args.output / "records.json")
    write_json(args.output / "completed.json", {"phase": args.phase, "attempts": len(records)})


if __name__ == "__main__":
    main()
