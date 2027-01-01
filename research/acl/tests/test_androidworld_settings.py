"""Synthetic Settings screens check the protocol, not the target image's UI."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.sax.saxutils import escape

from collect import androidworld_settings as settings
from collect.run_androidworld_settings_trials import attempt, check_focus, reveal_sections, verify_device
from research.acl.scripts.audit_androidworld_settings import replay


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
def toolbar(title):
    return node("", 10, **{"resource-id": settings.PACKAGE + ":id/collapsing_toolbar", "content-desc": title})


DISPLAY = screen(toolbar("Display"), node("Brightness level", 30), node("Screen timeout", 50))


def client(reply, finish="stop"):
    choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=reply))
    api = Mock()
    api.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return api


class SettingsTests(unittest.TestCase):
    def test_offline_replay_rejects_changed_click_and_rechecks_wrong_destinations(self):
        def capture(adb, folder, name):
            xml = DISPLAY if name.startswith("after_") else HOME
            (folder / (name + ".xml")).write_text(xml, encoding="utf-8")
            return xml

        module = "collect.run_androidworld_settings_trials."
        with tempfile.TemporaryDirectory() as tmp, patch(module + "verify_device"), patch(module + "check_focus"), \
                patch(module + "time.sleep"), patch(module + "capture", side_effect=capture):
            folder = Path(tmp)
            row = attempt(Mock(), None, folder, "Battery", "script")
            self.assertFalse(row["success"])
            # A wrong page can satisfy another predicate. It cannot pass the requested one.
            self.assertEqual(replay(folder, "Battery", "script"), row)
            decision = folder / "decision.json"
            info = json.loads(decision.read_bytes())
            info["point"] = [50, 56]
            decision.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay(folder, "Battery", "script")

    def test_replay_binds_the_actual_request_and_does_not_repair_a_wrong_prediction(self):
        module = "collect.run_androidworld_settings_trials."
        def capture(adb, folder, name):
            xml = DISPLAY if name.startswith("after_") else HOME
            (folder / (name + ".xml")).write_text(xml, encoding="utf-8")
            return xml

        with tempfile.TemporaryDirectory() as tmp, patch(module + "verify_device"), patch(module + "check_focus"), \
                patch(module + "time.sleep"), patch(module + "capture", side_effect=capture):
            reply = '{"section":"Display"}'
            api = client(reply)
            folder = Path(tmp)
            row = attempt(Mock(), api, folder, "Battery", "model")
            request = api.chat.completions.create.call_args.kwargs
            response = dict(model=request["model"], choices=[dict(message=dict(content=reply), finish_reason="stop")])
            self.assertEqual(replay(folder, "Battery", "model", request, response), row)
            request["messages"][-1]["content"] = settings.GOALS["Display"]
            with self.assertRaises(ValueError):
                replay(folder, "Battery", "model", request, response)

    def test_api33_title_is_the_toolbar_description_not_a_matching_list_entry(self):
        self.assertTrue(settings.page_matches(DISPLAY, "Display"))
        self.assertFalse(settings.page_matches(DISPLAY.replace("Screen timeout", "Dark theme"), "Display"))
        self.assertFalse(settings.page_matches(DISPLAY.replace("collapsing_toolbar", "title"), "Display"))
        self.assertTrue(settings.page_matches(screen(toolbar("Notifications"), node("App settings", 30),
                                                    node("Notification history", 50)), "Notifications"))
        self.assertTrue(settings.page_matches(screen(toolbar("Storage"), node("Free up space", 30),
                                                    node("Documents & other", 50)), "Storage"))

    def test_single_setup_scroll_only_on_known_home_and_never_on_a_detail_page(self):
        module = "collect.run_androidworld_settings_trials."
        bounded = node("", 10, **{"resource-id": settings.PACKAGE + ":id/main_content_scrollable_container",
                                   "scrollable": "true", "bounds": "[0,770][1080,2400]"})
        top = screen(bounded, *[row(name, 30 + 20*i) for i, name in enumerate(settings.SECTIONS[:5])])
        with patch(module + "time.sleep"), patch(module + "check_focus"), patch(module + "capture") as capture:
            adb = Mock()
            capture.return_value = HOME
            for other in (DISPLAY, HOME, top.replace("main_content_scrollable_container", "unknown")):
                self.assertEqual(reveal_sections(adb, None, "test", other), (other, 0))
            adb.assert_not_called()
            self.assertEqual(reveal_sections(adb, None, "test", top), (HOME, 1))
            self.assertEqual(adb.call_count, 1)
            self.assertIn("swipe", adb.call_args.args)
            self.assertNotIn("tap", adb.call_args.args)

    def test_wrong_device_or_foreground_cannot_receive_a_tap(self):
        for guard in (verify_device, check_focus):
            adb = Mock(return_value="mCurrentFocus=Window{3 u0 com.android.settings.fake/.Activity}")
            with self.assertRaises(RuntimeError):
                guard(adb)
            self.assertFalse(any("tap" in call.args for call in adb.call_args_list))

    def test_after_navigation_only_a_transient_null_focus_can_be_polled(self):
        pending = "mCurrentFocus=null"
        active = "mCurrentFocus=Window{ab u0 com.android.settings/.SubSettings}"
        foreign = "mCurrentFocus=Window{ab u0 other/.Activity}"
        with patch("collect.run_androidworld_settings_trials.time.sleep"):
            adb = Mock(side_effect=[pending, pending, active])
            check_focus(adb, settling=True)
            self.assertEqual(adb.call_count, 3)
            for status, settling in [(foreign, True), (pending, False), ("", True)]:
                adb = Mock(side_effect=[status, active])
                with self.assertRaises(RuntimeError):
                    check_focus(adb, settling=settling)
                self.assertEqual(adb.call_count, 1)
            adb = Mock(return_value=pending)
            with self.assertRaises(RuntimeError):
                check_focus(adb, settling=True)
            self.assertLessEqual(adb.call_count, 10)
            self.assertTrue(all(call.args == ("shell", "dumpsys", "window") for call in adb.call_args_list))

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
