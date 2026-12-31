"""Single-device AndroidWorld adapter with durable pre/post action observations."""

from contextlib import contextmanager
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import time


class PilotBudgetExceeded(BaseException):
    """End the episode without being swallowed by per-action model retries."""


class UIActionRejected(RuntimeError):
    """An optional deterministic UI rule rejected a recorded action attempt."""


class PilotBudget:
    def __init__(self, *, seconds=240, model_calls=16, actions=16):
        self.started = time.monotonic()
        self.seconds = seconds
        self.max_model_calls = model_calls
        self.max_actions = actions
        self.model_calls = 0
        self.actions = 0

    def check(self):
        if time.monotonic() - self.started >= self.seconds:
            raise PilotBudgetExceeded("episode_wall_budget")

    def take_model_call(self):
        self.check()
        if self.model_calls >= self.max_model_calls:
            raise PilotBudgetExceeded("episode_model_call_budget")
        self.model_calls += 1

    def take_action(self):
        self.check()
        if self.actions >= self.max_actions:
            raise PilotBudgetExceeded("episode_physical_action_budget")
        self.actions += 1


class AndroidWorldDevice:
    def __init__(self, env, *, adb_path, output, app_name, budget=None, ui_rules=False):
        from android_world.env import adb_utils

        self.env = env
        self.adb_path = str(adb_path)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.app_name = app_name
        self.budget = budget
        self.ui_rules = ui_rules
        self.d = self
        self.app_package_names = {app_name: adb_utils.extract_package_name(adb_utils.get_adb_activity(app_name))}
        self.action_count = 0
        self.assert_owned()

    def assert_owned(self):
        result = subprocess.check_output([self.adb_path, "-s", "emulator-5584", "emu", "avd", "name"], text=True)
        if result.splitlines()[0].strip() != "AutoSearchAndroidWorldAPI33":
            raise RuntimeError("Refusing to operate on an unowned AVD")
        if self.env.logical_screen_size != self.env.device_screen_size:
            raise RuntimeError("Pilot requires matching logical and physical coordinates")

    def app_current(self):
        from android_world.env import adb_utils

        activity, _ = adb_utils.get_current_activity(self.env.controller)
        return {"package": activity.split("/")[0] if activity else "", "activity": activity or ""}

    def window_size(self):
        return self.env.logical_screen_size

    def wait_for_interactive_state(self, timeout=30):
        deadline = time.monotonic() + timeout
        package = self.app_package_names[self.app_name]
        state = None
        while time.monotonic() < deadline:
            state = self.env.get_state()
            for element in state.ui_elements:
                box = element.bbox_pixels
                if (element.package_name == package and element.is_enabled is not False and element.is_visible is not False
                        and (element.is_clickable or element.is_editable) and box and box.width > 0 and box.height > 0):
                    return state
            time.sleep(.5)
        if state is not None:
            folder = self.output / "readiness_timeout"
            folder.mkdir()
            self._observe(folder, "last", state=state)
        raise TimeoutError("Target app did not expose an interactive element before readiness deadline")

    def dump_hierarchy(self):
        from android_world.env import adb_utils

        return adb_utils.uiautomator_dump(self.env.controller)

    def screenshot(self, path):
        from PIL import Image

        Image.fromarray(self.env.get_state().pixels).save(path)

    def _observe(self, folder, name, state=None):
        from PIL import Image, ImageStat

        if state is None:
            state = self.env.get_state()
        image = Image.fromarray(state.pixels).convert("RGB")
        interior = image.crop((int(.1 * image.width), int(.1 * image.height), int(.9 * image.width), int(.9 * image.height)))
        interior_stddev = max(ImageStat.Stat(interior).stddev)
        image.save(folder / f"{name}.png")
        elements = [dataclasses.asdict(element) for element in state.ui_elements]
        serialized = json.dumps(elements, ensure_ascii=False) + "\n"
        (folder / f"{name}_elements.json").write_bytes(serialized.encode("utf-8"))
        return {"image": f"{name}.png", "elements": f"{name}_elements.json", "element_count": len(elements),
                "image_size": list(image.size), "pixel_sha256": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
                "elements_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
                "interior_rgb_max_stddev": interior_stddev, "near_uniform_interior_flag": interior_stddev < .5}

    @contextmanager
    def decision(self, intent, *, history, checker=None, frontier=None):
        """Bind all physical attempts for one decision, even when no DFS step survives."""
        if getattr(self, "_decision", None) is not None:
            raise RuntimeError("Nested physical decisions are ambiguous")
        folder = self.output / "decisions"
        folder.mkdir(exist_ok=True)
        self._decision_count = getattr(self, "_decision_count", 0) + 1
        index = self._decision_count
        data = {"id": index, "app": self.app_name, "intent": intent, "history": list(history),
                "checker": checker, "created_unix_ns": time.time_ns()}
        if frontier is not None:
            data["frontier"] = frontier
        raw = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
        with (folder / f"decision_{index:04d}.json").open("xb") as stream:
            stream.write(raw)
        self._decision = {"id": index, "sha256": hashlib.sha256(raw).hexdigest()}
        try:
            yield
        finally:
            self._decision = None

    def _execute(self, action, *, explicit_swipe=None):
        from android_world.env import adb_utils, json_action

        if self.budget:
            self.budget.take_action()
        self.action_count += 1
        folder = self.output / f"action_{self.action_count:04d}"
        folder.mkdir()
        record = {"index": self.action_count, "action": action, "status": "pending", "semantic_completion": "unverified",
                  "observation_started_unix_ns": time.time_ns()}
        if getattr(self, "_decision", None) is not None:
            record["decision"] = self._decision
        record_path = folder / "action.json"
        record_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        started = time.perf_counter()
        try:
            record["before"] = self._observe(folder, "before")
            if getattr(self, "ui_rules", False) and action["action_type"] == "click":
                from collect.androidworld_ui_rules import check_ui_action

                hierarchy = self.dump_hierarchy()
                (folder / "ui_rule.xml").write_bytes(hierarchy.encode("utf-8"))
                allowed, reason = check_ui_action(hierarchy, action)
                record["ui_rule"] = {"allowed": allowed, "reason": reason, "hierarchy_file": "ui_rule.xml",
                                     "hierarchy_sha256": hashlib.sha256(hierarchy.encode("utf-8")).hexdigest()}
                if not allowed:
                    raise UIActionRejected(reason)
            record["execution_started_unix_ns"] = time.time_ns()
            if action["action_type"] == "open_app":
                from collect.androidworld_compat import launch_pilot_app

                launch_pilot_app(action["app_name"], self.env.controller)
            elif explicit_swipe is None:
                self.env.execute_action(json_action.JSONAction(**action))
            else:
                command = adb_utils.generate_swipe_command(*explicit_swipe, 500)
                response = adb_utils.issue_generic_request(command, self.env.controller)
                if response.status != response.Status.OK:
                    raise RuntimeError("ADB rejected explicit swipe")
            time.sleep(.6)
            record["status"] = "executed"
            record["after"] = self._observe(folder, "after")
        except Exception as error:
            record.update(status="rejected_by_ui_rule" if isinstance(error, UIActionRejected) else "failed",
                          error_type=type(error).__name__, error=str(error))
            raise
        finally:
            record["finished_unix_ns"] = time.time_ns()
            record["elapsed_seconds"] = time.perf_counter() - started
            record_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    def start_app(self, app):
        if app != self.app_name:
            raise ValueError("Pilot app is fixed for this episode")
        self._execute({"action_type": "open_app", "app_name": app})

    def app_start(self, package_name):
        if package_name != self.app_package_names[self.app_name]:
            raise ValueError("Unexpected package")
        self.start_app(self.app_name)

    def app_stop(self, package_name):
        raise RuntimeError("App stopping belongs to task lifecycle, not collector actions")

    def click(self, x, y):
        width, height = self.env.logical_screen_size
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Click lies outside logical screen")
        self._execute({"action_type": "click", "x": int(x), "y": int(y)})

    def input(self, text):
        self._execute({"action_type": "input_text", "text": text, "clear_text": True})

    def clear_input(self):
        raise RuntimeError("Use the explicit AndroidWorld input action")

    def swipe(self, direction, scale=.5):
        width, height = self.env.logical_screen_size
        points = {"up": (.5, .7, .5, .3), "down": (.5, .3, .5, .7),
                  "left": (.7, .5, .3, .5), "right": (.3, .5, .7, .5)}[direction.lower()]
        self.swipe_with_coords(int(points[0] * width), int(points[1] * height), int(points[2] * width), int(points[3] * height))

    def swipe_with_coords(self, start_x, start_y, end_x, end_y):
        width, height = self.env.logical_screen_size
        if not all(0 <= x < width and 0 <= y < height for x, y in [(start_x, start_y), (end_x, end_y)]):
            raise ValueError("Swipe lies outside logical screen")
        coordinates = [int(start_x), int(start_y), int(end_x), int(end_y)]
        self._execute({"action_type": "explicit_swipe", "coordinates": coordinates}, explicit_swipe=coordinates)

    def keyevent(self, key):
        action = {"back": "navigate_back", "home": "navigate_home", "enter": "keyboard_enter"}.get(str(key).lower())
        if action is None:
            raise ValueError("Unsupported pilot key event")
        self._execute({"action_type": action})
