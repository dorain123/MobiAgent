"""Narrow, recorded Windows compatibility hooks for AndroidEnv pilot execution."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def enable_fresh_hierarchy(adb_path):
    """Use fresh XML on animated screens; never read an old shell-dump file."""
    import uiautomator2
    from android_world.env import adb_utils

    name = subprocess.check_output([str(adb_path), "-s", "emulator-5584", "emu", "avd", "name"], text=True)
    if name.splitlines()[0].strip() != "AutoSearchAndroidWorldAPI33":
        raise RuntimeError("Refusing hierarchy service setup on an unowned AVD")
    os.environ["ADBUTILS_ADB_PATH"] = str(adb_path)
    device = uiautomator2.connect_usb("emulator-5584")
    device.jsonrpc.setConfigurator({"waitForIdleTimeout": 0, "waitForSelectorTimeout": 0})

    def fresh_dump(controller, timeout_sec=30):
        xml = device.dump_hierarchy(compressed=False)
        if ET.fromstring(xml).tag != "hierarchy":
            raise RuntimeError("Unexpected fresh UI hierarchy root")
        return xml

    adb_utils.uiautomator_dump = fresh_dump


def load_pilot_env(adb_path):
    from android_world.env import android_world_controller, env_launcher, interface

    enable_fresh_hierarchy(adb_path)
    controller = android_world_controller.get_controller(console_port=5584, grpc_port=8556, adb_path=str(adb_path),
                                                        a11y_method=android_world_controller.A11yMethod.UIAUTOMATOR)
    controller.reset()
    env = interface.AsyncAndroidEnv(controller)
    env_launcher.setup_env(env, emulator_setup=False)
    return env


def launch_pilot_app(app_name, controller):
    from android_world.env import adb_utils
    from android_env.proto import adb_pb2

    # A default VIEW URI can resolve to Messaging instead of Contacts on API33.
    activity = adb_utils.get_adb_activity(app_name)
    if not activity:
        raise ValueError("Pilot app must have an explicit upstream activity")
    response = adb_utils.start_activity(activity, extra_args=[], env=controller)
    if response.status != adb_pb2.AdbResponse.Status.OK:
        raise RuntimeError("Explicit pilot app activity launch failed")
    return response


def repair_contacts_setup(env):
    """Skip account onboarding and deny notifications on the owned API33 AVD."""
    from android_env.proto import adb_pb2
    from android_world.env import adb_utils, tools
    from android_world.utils import app_snapshot

    package = "com.google.android.contacts"
    permission = "android.permission.POST_NOTIFICATIONS"
    adb_utils.clear_app_data(package, env.controller)
    launch_pilot_app("contacts", env.controller)
    try:
        tools.AndroidToolController(env.controller).click_element("Skip")
        # API33 can defer this prompt until the next launch. Match upstream's
        # intended denial deterministically rather than guessing a missing UI.
        for command in [["shell", "pm", "revoke", package, permission],
                        ["shell", "pm", "set-permission-flags", package, permission, "user-set", "user-fixed"]]:
            response = adb_utils.issue_generic_request(command, env.controller)
            if response.status != adb_pb2.AdbResponse.Status.OK:
                raise RuntimeError("Contacts notification denial policy failed")
    finally:
        adb_utils.close_app("contacts", env.controller)
    app_snapshot.save_snapshot("contacts", env.controller)


class _EnvironmentDumpFilter(logging.Filter):
    def filter(self, record):
        if str(record.msg).startswith("self._os_env_vars:"):
            record.msg = "[REDACTED upstream environment-variable dump]"
            record.args = ()
        return True


def prepare_local_androidworld():
    """Prepare the isolated pilot process before constructing AndroidEnv."""
    for name in list(os.environ):
        if any(marker in name.upper() for marker in ["API_KEY", "TOKEN", "PASSWORD", "SECRET"]):
            os.environ.pop(name)
    loggers = [logging.getLogger()]
    loggers.extend(value for value in logging.Logger.manager.loggerDict.values() if isinstance(value, logging.Logger))
    for logger in loggers:
        for handler in logger.handlers:
            if not any(isinstance(item, _EnvironmentDumpFilter) for item in handler.filters):
                handler.addFilter(_EnvironmentDumpFilter())

    if sys.platform != "win32":
        return
    from android_env.components import adb_call_parser
    from android_env.proto import adb_pb2

    original = adb_call_parser.AdbCallParser._install_apk
    if getattr(original, "_autosearch_windows_blob_fix", False):
        return

    def install_apk(parser, request, timeout=None):
        if request.install_apk.WhichOneof("location") != "blob":
            return original(parser, request, timeout=timeout)
        # ADB is another process: close the file before passing its path.
        # Windows NamedTemporaryFile(delete=True) denies that process access.
        with tempfile.TemporaryDirectory(prefix="androidworld-apk-") as directory:
            path = Path(directory) / "payload.apk"
            path.write_bytes(request.install_apk.blob.contents)
            translated = adb_pb2.AdbRequest()
            translated.CopyFrom(request)
            translated.install_apk.filesystem.path = str(path)
            return original(parser, translated, timeout=timeout)

    install_apk._autosearch_windows_blob_fix = True
    adb_call_parser.AdbCallParser._install_apk = install_apk
