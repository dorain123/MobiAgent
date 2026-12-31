"""Exercise real AndroidWorld observations, task reset and positive/negative oracles."""

import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path
import random
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--repair-contacts-setup", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous smoke attempts")
    args.output.mkdir(parents=True)
    from collect.androidworld_compat import launch_pilot_app, load_pilot_env, prepare_local_androidworld, repair_contacts_setup

    prepare_local_androidworld()
    adb = args.sdk / "platform-tools/adb.exe"
    name = subprocess.check_output([str(adb), "-s", "emulator-5584", "emu", "avd", "name"], text=True).splitlines()[0].strip()
    if name != "AutoSearchAndroidWorldAPI33":
        raise RuntimeError("Device ownership mismatch")

    from PIL import Image
    from android_world.env import adb_utils, device_constants, env_launcher, json_action
    from android_world.env.setup_device import apps, setup
    from android_world.task_evals.single import clock, contacts, markor
    from android_world.utils import contacts_utils, file_utils

    report = {"status": "connecting", "checks": [], "task_modes": "scripted_environment_checks_not_model_evaluation"}
    path = args.output / "report.json"

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    env = load_pilot_env(adb)
    # Keep preflight observations consistent with collection after emulator resets.
    adb_utils.issue_generic_request("shell settings put system pointer_location 0", env.controller)
    adb_utils.issue_generic_request("shell settings put system show_touches 0", env.controller)
    report["status"] = "connected"
    save()
    if args.setup:
        setup.setup_apps(env, app_list=(apps.AndroidWorldApp, apps.ClipperApp, apps.ClockApp, apps.ContactsApp, apps.MarkorApp))
        report["apps_setup"] = "completed_selected_pilot_apps"
        save()
    if args.repair_contacts_setup:
        repair_contacts_setup(env)
        report["contacts_onboarding_repair"] = "explicit_activity_skip_account_onboarding_notifications_denied_with_pm_user_fixed"
        save()

    def observe(label):
        from auto_explore.adapters.androidworld import AndroidWorldDevice

        app_name = "clock" if label.lower().startswith("clock") else ("contacts" if label.startswith("Contacts") else "markor")
        device = AndroidWorldDevice(env, adb_path=adb, output=args.output / "readiness", app_name=app_name)
        device.wait_for_interactive_state()
        state = env.get_state(wait_to_stabilize=True)
        Image.fromarray(state.pixels).save(args.output / (label + ".png"))
        (args.output / (label + "_elements.json")).write_text(
            json.dumps([dataclasses.asdict(element) for element in state.ui_elements], ensure_ascii=False) + "\n", encoding="utf-8")
        return state

    def tap(label):
        state = env.get_state(wait_to_stabilize=True)
        matches = [(index, element) for index, element in enumerate(state.ui_elements)
                   if label in [element.text, element.content_description] and element.bbox_pixels]
        if not matches:
            raise RuntimeError(f"Scripted smoke control not found: {label}")
        matches.sort(key=lambda pair: (not pair[1].is_clickable, pair[1].bbox_pixels.area))
        x, y = matches[0][1].bbox_pixels.center
        env.execute_action(json_action.JSONAction(action_type="click", x=int(x), y=int(y)))

    task = clock.ClockStopWatchRunning({})
    task.initialize_task(env)
    launch_pilot_app("clock", env.controller)
    observe("clock_initial")
    negative = task.is_successful(env)
    tap("Stopwatch")
    observe("clock_stopped")
    tap("Start")
    observe("clock_started")
    positive = task.is_successful(env)
    report["checks"].append({"task": "ClockStopWatchRunning", "negative": negative, "positive": positive})
    save()
    if negative != 0 or positive != 1:
        raise RuntimeError("Clock oracle failed its intended negative/positive check")
    task.tear_down(env)
    replacement = clock.ClockStopWatchRunning({})
    replacement.initialize_task(env)
    launch_pilot_app("clock", env.controller)
    reset = replacement.is_successful(env)
    report["checks"].append({"task": "ClockStopWatchRunning", "after_teardown_and_reinitialize": reset})
    save()
    if reset != 0:
        raise RuntimeError("Clock state survived task reinitialization")
    replacement.tear_down(env)

    for task_type in [contacts.ContactsAddContact, markor.MarkorCreateNote]:
        random.seed(20261231)
        parameters = task_type.generate_random_params()
        parameters["seed"] = 20261231
        task = task_type(parameters)
        task.initialize_task(env)
        launch_pilot_app(task.app_names[0], env.controller)
        observe(task_type.__name__ + "_initial")
        negative = task.is_successful(env)
        check = {"task": task_type.__name__, "parameters": parameters, "negative": negative}
        report["checks"].append(check)
        save()
        if negative != 0:
            raise RuntimeError("Fresh generated task unexpectedly already successful")
        if task_type is contacts.ContactsAddContact:
            check["positive_method"] = "scripted_contact_intent_prefill_and_UI_save_not_model"
            contacts_utils.add_contact(parameters["name"], parameters["number"], env.controller)
        else:
            check["positive_method"] = "privileged_file_creation_validator_calibration_not_UI_success"
            file_utils.create_file(parameters["file_name"], device_constants.MARKOR_DATA,
                                   env.controller, content=parameters["text"])
        check["positive"] = float(task.is_successful(env))
        save()
        if check["positive"] != 1:
            raise RuntimeError("Known correct calibration state was not accepted by oracle")
        task.tear_down(env)
        replacement = task_type(dict(parameters))
        replacement.initialize_task(env)
        check["after_teardown_and_reinitialize"] = float(replacement.is_successful(env))
        save()
        if check["after_teardown_and_reinitialize"] != 0:
            raise RuntimeError("Positive target state survived task reset")
        replacement.tear_down(env)
    report["continuous_reset_readiness_checks"] = []
    for index, task_type in enumerate([contacts.ContactsAddContact, contacts.ContactsAddContact,
                                       markor.MarkorCreateNote, markor.MarkorCreateNote,
                                       clock.ClockStopWatchRunning, clock.ClockStopWatchRunning], 1):
        random.seed(20261231 + index)
        parameters = task_type.generate_random_params()
        parameters["seed"] = 20261231 + index
        task = task_type(parameters)
        task.initialize_task(env)
        launch_pilot_app(task.app_names[0], env.controller)
        observe(task_type.__name__ + f"_continuous_reset_{index}")
        initial = float(task.is_successful(env))
        task.tear_down(env)
        if initial != 0:
            raise RuntimeError("Repeated reset was already successful")
        report["continuous_reset_readiness_checks"].append({"task": task_type.__name__, "initial_oracle": initial})
        save()
    report["observation_backend"] = "upstream_UIAUTOMATOR_with_uiautomator2_fresh_xml"
    report["status"] = "all_three_task_oracle_and_reset_checks_passed"
    report["limits"] = ["Clock positive was UI-driven; Contacts used scripted intent prefill/UI save; Markor used privileged file creation. None are model-success episodes.",
                        "These checks are not collection data or model task-success measurements."]
    save()
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
