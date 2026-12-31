"""Synthetic Settings screens check the protocol, not the target image's UI."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.sax.saxutils import escape

from collect import androidworld_settings as settings
from collect.run_androidworld_settings_trials import attempt, check_focus, verify_device


def node(text, y, **attrs):
    attributes = {"package": settings.PACKAGE, "bounds": f"[10,{y}][90,{y + 12}]",
                  "text": text, "enabled": "true", **attrs}
    return "<node " + " ".join(f'{k}="{escape(v)}"' for k, v in attributes.items()) + "/>"


def row(text, y, extra=""):
    title = node(text, y, **{"resource-id": "android:id/title"})
    return (f'<node package="{settings.PACKAGE}" clickable="true" enabled="true" '
            f'bounds="[0,{y}][200,{y + 16}]">{title}{extra}</node>')


def screen(*items):
    return "<hierarchy>" + "".join(items) + "</hierarchy>"


HOME = screen(row("Battery", 10), row("Storage", 30), row("Display", 50))
DISPLAY = screen(node("Display", 10), node("Brightness level", 30), node("Adaptive brightness", 50))


def client(reply, finish="stop"):
    choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=reply))
    api = Mock()
    api.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return api


class SettingsTests(unittest.TestCase):
    def test_wrong_device_or_foreground_cannot_receive_a_tap(self):
        for guard in (verify_device, check_focus):
            adb = Mock(return_value="mCurrentFocus=Window{3 u0 com.android.settings.fake/.Activity}")
            with self.assertRaises(RuntimeError):
                guard(adb)
            self.assertFalse(any("tap" in call.args for call in adb.call_args_list))

    def test_stale_home_abstains_and_wrong_destination_is_scored_against_original_goal(self):
        module = "collect.run_androidworld_settings_trials."
        with tempfile.TemporaryDirectory() as tmp, patch(module + "verify_device"), patch(module + "check_focus"), \
                patch(module + "time.sleep"), patch(module + "capture") as capture:
            adb = Mock()
            capture.side_effect = [HOME, DISPLAY]
            row = attempt(adb, None, Path(tmp), "Battery", "script")
            self.assertEqual(row["status"], "start_changed")
            self.assertFalse(any("tap" in call.args for call in adb.call_args_list))
            capture.side_effect = [HOME, HOME, DISPLAY, DISPLAY, HOME]
            (Path(tmp) / "initial.xml").write_text(HOME, encoding="utf-8")
            row = attempt(adb, client('{"section":"Display"}'), Path(tmp), "Battery", "model")
            self.assertFalse(row["success"])
            self.assertEqual(row["label"], "Display")
            self.assertEqual(row["taps"], 1)

    def test_single_visible_parent_binds_to_title_center_without_touching_sidebar(self):
        self.assertEqual(settings.resolve_label(HOME, "Display"), (50, 56))
        self.assertEqual(settings.visible_sections(HOME), ["Battery", "Storage", "Display"])
        with self.assertRaises(ValueError):
            settings.resolve_label(DISPLAY, "Display")

    def test_duplicate_disabled_switch_and_overlay_abstain(self):
        for unsafe in [row("Display", 50) + row("Display", 70),
                       row("Display", 50).replace('enabled="true"', 'enabled="false"'),
                       row("Display", 50, node("", 80, checkable="true")),
                       row("Display", 50) + node("", 50, clickable="true", package="other")]:
            xml = screen(row("Battery", 10), row("Storage", 30), unsafe)
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                settings.resolve_label(xml, "Display")

    def test_wrong_but_visible_prediction_is_never_corrected(self):
        api = client('{"section":"Battery"}')
        goal = settings.GOALS["Display"]
        visible = settings.visible_sections(HOME)
        self.assertEqual(settings.make_plan(goal, "model", api, visible=visible), ["Battery"])
        self.assertEqual(settings.make_plan(goal, "script", visible=visible), ["Display"])
        call = api.chat.completions.create
        call.assert_called_once()
        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[-1]["content"], goal)
        self.assertNotIn("Brightness level", messages[0]["content"])
        self.assertNotIn("Notifications", messages[0]["content"])

    def test_no_fallback_on_invalid_or_invisible_predictions(self):
        for reply in ['{"section":"Apps"}', '{"section":"Battery","section":"Display"}',
                      '{"section":"Display","action":"toggle"}', '["Display"]', '{"section":true}',
                      '{"section":{"section":"Display"}}', 'Display']:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                settings.make_plan(settings.GOALS["Display"], "model", client(reply),
                                   visible=settings.visible_sections(HOME))

    def test_both_post_frames_and_real_return_to_home_required(self):
        self.assertEqual(settings.assess("Display", HOME, DISPLAY, DISPLAY, HOME),
                         dict(initial=False, after_one=True, after_two=True, reset=False, success=True))
        incomplete = screen(node("Display", 10), node("Brightness level", 30))
        other = DISPLAY.replace(settings.PACKAGE, "other")
        for frames in [(HOME, DISPLAY, incomplete, HOME), (HOME, other, DISPLAY, HOME),
                       (HOME, DISPLAY, DISPLAY, incomplete), (DISPLAY, DISPLAY, DISPLAY, HOME)]:
            self.assertFalse(settings.assess("Display", *frames)["success"])
        self.assertFalse(settings.assess("Battery", HOME, DISPLAY, DISPLAY, HOME)["success"])
