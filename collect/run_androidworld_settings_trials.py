"""Run read-only, single-tap Settings trials on the dedicated pilot AVD."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import time

from collect import androidworld_settings as ui
from collect.grounding_dataset import file_hash, write_json


def verify_device(adb):
    if (adb("emu", "avd", "name").splitlines()[0].strip() != "AutoSearchAndroidWorldAPI33"
            or adb("shell", "getprop", "ro.build.version.sdk").strip() != "33"
            or adb("shell", "wm", "size").strip() != "Physical size: 1080x2400"):
        raise RuntimeError("Expected the dedicated API 33 pilot AVD")


def check_focus(adb, *, settling=False):
    for attempt_index in range(9):
        focus = adb("shell", "dumpsys", "window")
        windows = re.findall(r"mCurrentFocus=([^\r\n]+)", focus)
        if len(windows) == 1 and re.match(r"Window\{[^}\n]*\scom\.android\.settings/", windows[0]):
            return
        if not settling or windows != ["null"]:
            raise RuntimeError("Settings does not own the foreground")
        if attempt_index < 8:
            time.sleep(.25)
    raise RuntimeError("Focus remained null after navigation")


def capture(adb, folder, name):
    check_focus(adb, settling=name in {"home", "after_one", "reset"})
    dump = adb("exec-out", "uiautomator", "dump", "/dev/tty")
    check_focus(adb)
    start, end = dump.find("<hierarchy"), dump.find("</hierarchy>")
    if start < 0 or end < start:
        raise RuntimeError("No UI hierarchy")
    xml = dump[start:end + len("</hierarchy>")]
    (folder / (name + ".xml")).write_bytes(xml.encode())
    return xml


def reveal_sections(adb, folder, name, xml):
    if not ui.needs_home_scroll(xml):
        return xml, 0
    check_focus(adb)
    adb("shell", "input", "swipe", "540", "1850", "540", "1350", "700")
    time.sleep(.8)
    return capture(adb, folder, name), 1


def attempt(adb, client, folder, section, mode):
    row = dict(section=section, mode=mode, goal=ui.GOALS[section], taps=0, model_calls=0, success=False)
    write_json(folder / "planned.json", row)
    verify_device(adb)
    adb("shell", "am", "start", "-W", "-n", "com.android.settings/.Settings")
    time.sleep(1)
    home = capture(adb, folder, "home")
    home, row["setup_swipes"] = reveal_sections(adb, folder, "home_scrolled", home)
    visible = ui.visible_sections(home)
    row["visible"] = visible
    if section not in visible or ui.page_matches(home, section):
        return dict(row, status="ineligible_start")
    row["model_calls"] = int(mode == "model")
    try:
        label, = ui.make_plan(row["goal"], mode, client, visible=visible)
    except ValueError:
        return dict(row, status="planner_rejected")
    row["label"] = label
    initial = capture(adb, folder, "initial")
    if ui.visible_sections(initial) != visible or ui.page_matches(initial, section):
        return dict(row, status="start_changed")
    x, y = ui.resolve_label(initial, label)
    if not (0 <= x < 1080 and 0 <= y < 2400):
        raise ValueError("Out-of-frame click")
    row.update(point=[x, y], before_sha256=file_hash(folder / "initial.xml"))
    write_json(folder / "decision.json", row)
    check_focus(adb)
    adb("shell", "input", "tap", str(x), str(y))
    row["taps"] = 1
    time.sleep(.8)
    first = capture(adb, folder, "after_one")
    time.sleep(.5)
    second = capture(adb, folder, "after_two")
    check_focus(adb)
    adb("shell", "input", "keyevent", "KEYCODE_BACK")
    time.sleep(.8)
    reset = capture(adb, folder, "reset")
    reset, row["reset_swipes"] = reveal_sections(adb, folder, "reset_scrolled", reset)
    checks = ui.assess(section, initial, first, second, reset)
    return dict(row, status="returned", **checks)


def run(adb, output, *, client=None):
    output.mkdir(parents=True)
    plans = []
    for index, section in enumerate(ui.SECTIONS):
        modes = ["script"] if client is None else (["script", "model"] if index % 2 == 0 else ["model", "script"])
        plans.extend((section, mode) for mode in modes)
    write_json(output / "manifest.json", dict(plans=plans, goals=ui.GOALS,
               phase="calibration" if client is None else "paired",
               runner=file_hash(__file__), checker=file_hash(ui.__file__)))
    records = []
    for i, (section, mode) in enumerate(plans, 1):
        folder = output / f"case_{i:03d}"
        folder.mkdir()
        try:
            row = attempt(adb, client, folder, section, mode)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            write_json(folder / "failure.json", dict(error=type(error).__name__, section=section, mode=mode))
            raise
        row["files"] = {p.name: file_hash(p) for p in sorted(folder.iterdir())}
        records.append(row)
        write_json(output / "records.json", records)
        print(section, mode, row["status"], row["success"], flush=True)
    write_json(output / "summary.json", dict(
        planned=len(plans), observed=len(records), by_status=Counter(r["status"] for r in records),
        by_mode=Counter(r["mode"] for r in records), positive=Counter(r["mode"] for r in records if r["success"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, help="Pass a completed calibration to run paired trials")
    args = parser.parse_args()

    def adb(*parts):
        return subprocess.check_output([args.sdk / "platform-tools/adb.exe", "-s", "emulator-5584", *parts],
                                       timeout=30, encoding="utf-8", errors="strict")
    client = None
    if args.calibration:
        from openai import DefaultHttpxClient, OpenAI

        manifest = json.loads((args.calibration / "manifest.json").read_bytes())
        rows = json.loads((args.calibration / "records.json").read_bytes())
        if (manifest["phase"] != "calibration" or manifest["checker"] != file_hash(ui.__file__)
                or manifest["runner"] != file_hash(__file__)
                or [(r["section"], r["mode"], r["success"]) for r in rows]
                != [(name, "script", True) for name in ui.SECTIONS]):
            raise ValueError("Calibrate all six sections using the current code before paired execution")
        transport = DefaultHttpxClient(trust_env=False)
        health = transport.get("http://127.0.0.1:8126/health", timeout=10).json()
        if (health["model_id"] != "autosearch-local-qwen3b" or health["precision"] != "bfloat16"
                or health.get("quantization", "none") != "none"
                or health["revision"] != "66285546d2b821cf421d4f5eb2576359d3770cd3"):
            raise ValueError("Unexpected teacher")
        client = OpenAI(base_url="http://127.0.0.1:8126/v1", api_key="local",
                        max_retries=0, timeout=80, http_client=transport)
    run(adb, args.output, client=client)


if __name__ == "__main__":
    main()
