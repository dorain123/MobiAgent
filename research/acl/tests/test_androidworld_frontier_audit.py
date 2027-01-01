"""Synthetic post-filter evidence. No emulator, model or experiment logs."""

import json
from pathlib import Path
import tempfile
import time
import unittest

from PIL import Image

from auto_explore.adapters.androidworld import AndroidWorldDevice
from collect.androidworld_frontier import FrontierRecorder, _digest
from collect.androidworld_frontier_audit import audit_frontiers
from collect.grounding_dataset import file_hash, screenshot_hash, write_json


def change(path, **fields):
    write_json(path, {**json.loads(path.read_bytes()), **fields})


class FrontierAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.batch = Path(temp.name) / "batch"
        self.manifest = Path(temp.name) / "manifest.json"
        case = dict(episode_id="episode_001", app="clock", hidden_task_goal="PRIVATE_GOAL")
        write_json(self.manifest, dict(record_frontiers=True, episodes=[case], budget=dict(depth=2, breadth=2)))
        write_json(self.batch / "input_binding.json", dict(manifest_sha256=file_hash(self.manifest), warmup=False))
        write_json(self.batch / "completed.json", dict(status="all_planned_attempts_terminal", attempts=1, warmup=False))
        episode = self.batch / "episode_001"
        record = dict(**case, record_frontiers=True, ui_rules_enabled=False, physical_action_attempts=2,
                      observed_action_records=2, status="collector_returned", teardown="completed")
        write_json(episode / "episode.json", record)
        write_json(self.batch / "progress.json", dict(planned=1, attempted=1, records=[record]))
        self.root = episode / "observed_actions"
        self.root.mkdir()
        device = AndroidWorldDevice.__new__(AndroidWorldDevice)
        device.output, device.app_name = self.root, "clock"
        recorder = FrontierRecorder(self.root)
        tasks = ["Open 'Alarm'", "Open 'Clock'"]
        xml = '<hierarchy><node clickable="true" text="Alarm" bounds="[0,0][4,4]"/>' \
              '<node clickable="true" text="Clock" bounds="[4,0][8,4]"/></hierarchy>'
        options = dict(app="clock", depth=0, stage="initial", offset=0, screenshot_b64="YWJj", hierarchy=xml, history=[])
        refs = recorder.record([dict(single_step_task=t, action_kind="navigation") for t in tasks], **options)
        with device.decision(tasks[0], history=[], frontier=refs[0]):
            self.action(1, device._decision)
        with device.decision(tasks[1], history=[], frontier=refs[1]):
            pass
        self.action(2, None)
        recorder.record([], **options)
        self.frontier = self.root / "frontiers/frontier_0001.json"
        self.decision = self.root / "decisions/decision_0001.json"
        self.first = self.root / "action_0001/action.json"

    def action(self, i, decision):
        folder = self.root / f"action_{i:04d}"
        folder.mkdir()
        now = time.time_ns()
        row = dict(index=i, status="executed", action=dict(action_type="click", x=2, y=2),
                   observation_started_unix_ns=now, execution_started_unix_ns=now, finished_unix_ns=now)
        if decision:
            row["decision"] = decision
        for side in ("before", "after"):
            image = Image.new("RGB", (8, 8), "blue" if side == "before" else "green")
            image.save(folder / f"{side}.png")
            node = dict(is_visible=True, is_enabled=True, is_clickable=True, text="Alarm",
                        bbox_pixels=dict(x_min=0, y_min=0, x_max=4, y_max=4),
                        package_name="com.google.android.deskclock", is_selected=side == "after",
                        resource_id="com.google.android.deskclock:id/tab_menu_alarm")
            nodes = [node]
            if side == "after":
                nodes.append(dict(node, is_clickable=False, resource_id="com.google.android.deskclock:id/alarm_recycler_view"))
            path = folder / f"{side}_elements.json"
            write_json(path, nodes)
            row[side] = dict(pixel_sha256=screenshot_hash(image), image_size=[8, 8],
                             elements_sha256=file_hash(path), element_count=len(nodes))
        write_json(folder / "action.json", row)

    def audit(self):
        return audit_frontiers(self.manifest, self.batch)

    def test_unbound_clicks_can_show_effect_but_cannot_prove_a_prior_intent(self):
        result = self.audit()
        counts = result["counts"]
        self.assertEqual([counts[k] for k in ("frontiers", "two_or_more_candidates", "two_or_more_distinct_controls",
                                               "frontiers_without_decision")], [2, 1, 1, 1])
        self.assertEqual([counts[k] for k in ("decisions", "decisions_without_attempt", "clicks",
                                               "clicks_without_decision", "matched_intent_clicks")], [2, 1, 2, 1, 1])
        self.assertEqual(result["all_click_effects"]["observed"], 2)
        self.assertEqual(result["matched_intent_effects"]["observed"], 1)
        self.assertEqual(len(result["observed_targets"]), 1)
        self.assertFalse(result["observed_targets"][0]["verb_alias"])
        self.assertNotIn("PRIVATE_GOAL", json.dumps(result))
        self.assertNotIn("Alarm", json.dumps(result))

    def test_verb_sensitivity_never_changes_the_primary_count_or_rescues_wrong_targets(self):
        original = self.audit()["observed_targets"][0]
        for intent, extra in [("Tap 'Alarm'", 1), ("click 'Alarm'", 1), ("Tap 'Clock'", 0),
                              ("Tap Alarm", 0), ("Tap 'Alarm' then edit it", 0)]:
            with self.subTest(intent=intent):
                items = json.loads(self.frontier.read_bytes())["candidates"]
                items[0]["task_sha256"] = _digest(intent)
                change(self.frontier, candidates=items)
                for index, path in enumerate(sorted(self.decision.parent.glob("decision_*.json")), 1):
                    info = json.loads(path.read_bytes())
                    info["frontier"]["sha256"] = file_hash(self.frontier)
                    change(path, frontier=info["frontier"], intent=intent if index == 1 else info["intent"])
                change(self.first, decision=dict(id=1, sha256=file_hash(self.decision)))
                result = self.audit()
                self.assertEqual(result["matched_intent_effects"]["observed"], 0)
                self.assertEqual(len(result["observed_targets"]), extra)
                if extra:
                    self.assertEqual(result["observed_targets"][0], dict(original, verb_alias=True))

    def test_frontier_digest_covers_unselected_candidate(self):
        items = json.loads(self.frontier.read_bytes())["candidates"]
        items[1]["rank"] = 99
        change(self.frontier, candidates=items)
        with self.assertRaises(ValueError):
            self.audit()

    def test_failed_attempt_is_not_a_click_or_a_missing_decision_attempt(self):
        change(self.first, status="failed")
        report = self.audit()
        counts = report["counts"]
        self.assertEqual(counts["attempts"], 2)
        self.assertEqual(counts["decisions_without_attempt"], 1)
        self.assertEqual(counts["decisions_without_execution"], 2)
        self.assertEqual(counts["clicks"], 1)
        self.assertEqual(report["matched_intent_effects"]["observed"], 0)

    def test_damaged_observation_cannot_be_counted_as_an_effect(self):
        write_json(self.first.parent / "after_elements.json", [])
        with self.assertRaises(ValueError):
            self.audit()

    def test_even_rehashed_selection_must_match_intent(self):
        ref = json.loads(self.decision.read_bytes())["frontier"]
        change(self.decision, frontier=dict(ref, position=2))
        change(self.first, decision=dict(id=1, sha256=file_hash(self.decision)))
        with self.assertRaises(ValueError):
            self.audit()

    def test_changed_decision_and_late_binding_are_rejected(self):
        change(self.decision, extra="changed")
        with self.assertRaises(ValueError):
            self.audit()
        change(self.first, decision=dict(id=1, sha256=file_hash(self.decision)), observation_started_unix_ns=1)
        with self.assertRaises(ValueError):
            self.audit()

    def test_missing_or_uninstrumented_batch_is_not_an_empty_result(self):
        change(self.manifest, record_frontiers=False)
        change(self.batch / "input_binding.json", manifest_sha256=file_hash(self.manifest))
        with self.assertRaises(ValueError):
            self.audit()
        change(self.manifest, record_frontiers=True)
        change(self.batch / "input_binding.json", manifest_sha256=file_hash(self.manifest))
        change(self.batch / "completed.json", attempts=2)
        with self.assertRaises(ValueError):
            self.audit()
