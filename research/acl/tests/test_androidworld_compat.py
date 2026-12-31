"""Protect APK lifetime across the Python/ADB process boundary and log secrecy."""

import logging
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from android_env.components import adb_call_parser
from android_env.proto import adb_pb2
from collect.androidworld_compat import enable_fresh_hierarchy, launch_pilot_app, load_pilot_env, prepare_local_androidworld, repair_contacts_setup


class AndroidWorldCompatibilityTests(unittest.TestCase):
    def test_dynamic_screen_cannot_reuse_an_old_shell_dump(self):
        import os
        import uiautomator2
        from android_world.env import adb_utils

        device = mock.Mock()
        device.dump_hierarchy.side_effect = ['<hierarchy><node content-desc="Start"/></hierarchy>', '<hierarchy><node content-desc="Pause"/></hierarchy>']
        with mock.patch.dict(os.environ), mock.patch("subprocess.check_output", return_value="AutoSearchAndroidWorldAPI33\nOK\n"), mock.patch.object(uiautomator2, "connect_usb", return_value=device), mock.patch.object(adb_utils, "uiautomator_dump", side_effect=RuntimeError("legacy shell cannot reach idle")):
            enable_fresh_hierarchy("owned-adb")
            self.assertIn("Start", adb_utils.uiautomator_dump(object()))
            self.assertIn("Pause", adb_utils.uiautomator_dump(object()))
        device.jsonrpc.setConfigurator.assert_called_once_with({"waitForIdleTimeout": 0, "waitForSelectorTimeout": 0})

    def test_pilot_uses_supported_uiautomator_backend_and_resets_controller(self):
        from android_world.env import android_world_controller, env_launcher, interface

        controller, env = mock.Mock(), mock.Mock()
        with mock.patch("collect.androidworld_compat.enable_fresh_hierarchy"), mock.patch.object(env_launcher, "load_and_setup_env"), mock.patch.object(env_launcher, "setup_env") as setup, mock.patch.object(android_world_controller, "get_controller", return_value=controller) as create, mock.patch.object(interface, "AsyncAndroidEnv", return_value=env):
            self.assertIs(load_pilot_env("owned-adb"), env)
        create.assert_called_once_with(console_port=5584, grpc_port=8556, adb_path="owned-adb", a11y_method=android_world_controller.A11yMethod.UIAUTOMATOR)
        controller.reset.assert_called_once()
        setup.assert_called_once_with(env, emulator_setup=False)

    def test_contacts_onboarding_explicitly_denies_notifications_before_snapshot(self):
        from types import SimpleNamespace
        from android_world.env import adb_utils, tools
        from android_world.env.setup_device import apps
        from android_world.utils import app_snapshot

        env = SimpleNamespace(controller=object(), execute_action=mock.Mock())
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.OK)
        with mock.patch.object(apps.ContactsApp, "setup"), mock.patch.object(tools.AndroidToolController, "click_element"), mock.patch.object(app_snapshot, "save_snapshot") as save, mock.patch.object(adb_utils, "clear_app_data"), mock.patch.object(adb_utils, "close_app"), mock.patch("collect.androidworld_compat.launch_pilot_app"), mock.patch.object(adb_utils, "issue_generic_request", return_value=response) as issue:
            repair_contacts_setup(env)
        commands = [call.args[0] for call in issue.call_args_list]
        self.assertEqual(commands, [["shell", "pm", "revoke", "com.google.android.contacts", "android.permission.POST_NOTIFICATIONS"],
                                    ["shell", "pm", "set-permission-flags", "com.google.android.contacts", "android.permission.POST_NOTIFICATIONS", "user-set", "user-fixed"]])
        save.assert_called_once_with("contacts", env.controller)

    def test_failed_onboarding_cannot_be_silently_saved_as_a_valid_snapshot(self):
        from types import SimpleNamespace
        from android_world.env import adb_utils
        from android_world.env import tools
        from android_world.utils import app_snapshot

        original = adb_utils.launch_app
        with mock.patch.object(tools.AndroidToolController, "click_element", side_effect=ValueError("missing onboarding control")), mock.patch.object(adb_utils, "clear_app_data"), mock.patch.object(adb_utils, "close_app"), mock.patch("collect.androidworld_compat.launch_pilot_app"), mock.patch.object(app_snapshot, "save_snapshot") as save:
            with self.assertRaises(ValueError):
                repair_contacts_setup(SimpleNamespace(controller=object()))
        save.assert_not_called()
        self.assertIs(adb_utils.launch_app, original)

    def test_contacts_launch_cannot_be_redirected_by_default_uri_handler(self):
        from android_world.env import adb_utils

        controller = object()
        activity = "com.google.android.contacts/com.android.contacts.activities.PeopleActivity"
        with mock.patch.object(adb_utils, "launch_app"), mock.patch.object(adb_utils, "start_activity", return_value=adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.OK)) as start:
            launch_pilot_app("contacts", controller)
        start.assert_called_once_with(activity, extra_args=[], env=controller)

    def test_adb_child_can_read_complete_blob_apk_during_install(self):
        payload = b"small-apk-payload-that-must-be-flushed"
        request = adb_pb2.AdbRequest(install_apk=adb_pb2.AdbRequest.InstallApk(
            blob=adb_pb2.AdbRequest.InstallApk.Blob(contents=payload)))
        observed_paths = []

        def execute(arguments, timeout=None):
            path = Path(arguments[-1])
            observed_paths.append(path)
            result = subprocess.run([sys.executable, "-c", "from pathlib import Path; import sys; sys.stdout.buffer.write(Path(sys.argv[1]).read_bytes())", str(path)],
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, "ADB is a separate process and must be able to open the APK")
            self.assertEqual(result.stdout, payload, "Buffered/unflushed APK bytes cannot be installed")
            return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK), b""

        parser = object.__new__(adb_call_parser.AdbCallParser)
        parser._execute_command = execute
        with mock.patch.object(adb_call_parser.AdbCallParser, "_install_apk", adb_call_parser.AdbCallParser._install_apk):
            prepare_local_androidworld()
            response = parser._install_apk(request, timeout=10)
        self.assertEqual(response.status, adb_pb2.AdbResponse.Status.OK)
        self.assertTrue(observed_paths)
        self.assertTrue(all(not path.exists() for path in observed_paths), "Temporary APKs must be removed after the synchronous install")

    def test_upstream_environment_dump_cannot_format_credentials(self):
        import io

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("androidworld_compat_regression")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            prepare_local_androidworld()
            logger.info("self._os_env_vars: %r", {"EXAMPLE_API_KEY": "test-secret-must-not-be-logged"})
            self.assertNotIn("test-secret-must-not-be-logged", stream.getvalue())
        finally:
            logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
