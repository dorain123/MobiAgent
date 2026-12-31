"""Clock plans must stay in the public goal's action domain."""

import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from collect.androidworld_timer_transfer import make_plan, resolve_label


TIMER = "Create a timer with {} hours, {} minutes, and {} seconds. Do not start the timer."
STOPWATCH = "Run the stopwatch."
CLOCK = "com.google.android.deskclock"


def element(label, resource, **kwargs):
    return {"package_name": CLOCK, "resource_id": f"{CLOCK}:id/{resource}",
            "content_description": label, "is_visible": True, "is_enabled": True,
            "is_clickable": True, "bbox_pixels": {"x_min": 5, "x_max": 20, "y_min": 14, "y_max": 30},
            **kwargs}


def client_for(content):
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
    api = Mock(return_value=SimpleNamespace(choices=[choice]))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api)))


class TimerTransferTests(unittest.TestCase):
    def test_only_predicted_time_drives_the_keypad_and_no_second_chance(self):
        goal = TIMER.format(8, 0, 9)
        client = client_for('{"seconds":5,"hours":0,"minutes":3}')
        plan = make_plan(goal, "model", client, examples=True, structured=True)
        self.assertEqual(plan, ["Timer", "3", "0", "5"])
        self.assertNotEqual(plan, make_plan(goal, "script"))
        call = client.chat.completions.create
        call.assert_called_once()
        turns = call.call_args.kwargs["messages"]
        self.assertEqual(turns[-1]["content"], goal)
        self.assertEqual(sum(t["role"] == "assistant" for t in turns), 2)
        self.assertFalse(any(goal in t["content"] for t in turns[:-1]))

    def test_structured_time_rejects_ambiguous_or_unsafe_outputs(self):
        for reply in ['{"hours":0,"minutes":1}', '{"hours":0,"minutes":1,"seconds":5,"start":true}',
                      '{"hours":0,"minutes":60,"seconds":1}', '{"hours":24,"minutes":0,"seconds":0}',
                      '{"hours":1,"minutes":2,"seconds":-1}', '{"hours":true,"minutes":0,"seconds":0}',
                      '{"hours":1,"minutes":0,"seconds":1.0}', '{"hours":1,"hours":2,"minutes":0,"seconds":3}',
                      '["Timer","1"]']:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                make_plan(TIMER.format(0, 2, 3), "model", client_for(reply), structured=True)

    def test_demonstrations_illustrate_the_contract_without_relaxing_validation(self):
        goal = TIMER.format(8, 0, 9)
        client = client_for('["Timer","8","0","0","0","9"]')
        plan = make_plan(goal, "model", client, examples=True)
        self.assertEqual(plan, ["Timer", "8", "0", "0", "0", "9"])
        turns = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(turns[-1], {"role": "user", "content": goal})
        self.assertTrue(any(t["role"] == "assistant" for t in turns))
        self.assertFalse(any(goal in t["content"] for t in turns[:-1]))
        with self.assertRaises(ValueError):
            make_plan(goal, "model", client_for('["08","00","09"]'), examples=True)

    def test_hundred_public_timer_goals_preserve_keypad_place_values(self):
        rng = random.Random(1202)
        cases = [(0, 0, 0), (0, 0, 5), (0, 1, 0), (1, 0, 0), (23, 59, 59)]
        cases.extend((rng.randrange(24), rng.randrange(60), rng.randrange(60)) for _ in range(95))
        for h, m, s in cases:
            plan = make_plan(TIMER.format(h, m, s), "script")
            self.assertEqual(plan[0], "Timer")
            self.assertTrue(all(len(key) == 1 for key in plan[1:]))
            self.assertEqual("".join(plan[1:]), str(h * 10000 + m * 100 + s))
        self.assertEqual(make_plan(STOPWATCH, "script"), ["Stopwatch", "Start"])

    def test_invalid_public_goal_never_calls_model(self):
        client = client_for('["Timer","1"]')
        for goal in [TIMER.format(24, 1, 2), TIMER.format(0, 60, 1), TIMER.format(1, 0, 60),
                     STOPWATCH + " Then start the timer.", "Pause the stopwatch."]:
            with self.assertRaises(ValueError):
                make_plan(goal, "model", client)
        client.chat.completions.create.assert_not_called()

    def test_model_mistake_is_not_repaired_or_retried(self):
        goal = TIMER.format(1, 2, 3)
        client = client_for('["Timer","9"]')
        self.assertEqual(make_plan(goal, "model", client), ["Timer", "9"])
        api = client.chat.completions.create
        api.assert_called_once()
        self.assertEqual(api.call_args.kwargs["temperature"], 0)
        self.assertEqual(api.call_args.kwargs["messages"][-1], {"role": "user", "content": goal})
        self.assertEqual(make_plan(STOPWATCH, "model", client_for('["Stopwatch","Start"]')), ["Stopwatch", "Start"])

    def test_no_cross_task_or_unstructured_plan(self):
        for reply in ['["Timer","Start"]', '["Stopwatch","Start"]', '["Timer",3]', '["Timer","00"]',
                      '["Timer","１"]', '["Timer"]', '["Timer","0","0","0","0","0","0","0"]',
                      '{"plan":["Timer","1"]}', 'Plan: ["Timer","2"]']:
            client = client_for(reply)
            with self.assertRaises(ValueError):
                make_plan(TIMER.format(0, 1, 0), "model", client)
            client.chat.completions.create.assert_called_once()
        with self.assertRaises(ValueError):
            make_plan(STOPWATCH, "model", client_for('["Timer","2"]'))

    def test_unique_enabled_clock_control_only(self):
        tab = element("Timer", "tab_menu_timer")
        self.assertEqual(resolve_label([tab, dict(tab, is_clickable=False)], "Timer"), (12, 22))
        for nodes in [[], [tab, tab], [dict(tab, package_name="other")], [dict(tab, is_visible=False)],
                      [dict(tab, is_enabled=False)], [dict(tab, bbox_pixels={})], [dict(tab, is_clickable=False)]]:
            with self.assertRaises(ValueError):
                resolve_label(nodes, "Timer")

    def test_start_cannot_trigger_timer_even_with_identical_label(self):
        timer = element("Timer", "tab_menu_timer", is_selected=True, is_clickable=False)
        stopwatch = element("Stopwatch", "tab_menu_stopwatch", is_selected=True, is_clickable=False)
        start = element("Start", "fab")
        digit = element("", "key_2", text="2")
        self.assertEqual(resolve_label([timer, digit], "2"), (12, 22))
        self.assertEqual(resolve_label([stopwatch, start], "Start"), (12, 22))
        for nodes, key in [([timer, start], "Start"), ([start], "Start"), ([stopwatch, digit], "2"),
                           ([timer, stopwatch, start], "Start"), ([timer, element("Delete", "delete")], "Delete")]:
            with self.assertRaises(ValueError):
                resolve_label(nodes, key)
