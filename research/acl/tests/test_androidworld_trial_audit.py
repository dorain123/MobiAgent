"""Synthetic trial evidence checks. No device or model required."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.androidworld_trial_audit import audit_trials, replay_plan


def write(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def frame(folder, side, nodes):
    image = Image.new("RGB", (8, 8), "green")
    image.save(folder / f"{side}.png")
    digest = write(folder / f"{side}_elements.json", nodes)
    return dict(image_size=[8, 8], elements_sha256=digest, element_count=len(nodes),
                pixel_sha256=hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest())


class TrialAuditTests(unittest.TestCase):
    def test_replay_rejects_a_different_prompt_even_when_the_model_output_is_invalid(self):
        goal = "Run the stopwatch."
        choice = dict(finish_reason="stop", message=dict(content="bad input"))
        response = dict(choices=[choice], model="autosearch-local-qwen3b")
        request = dict(model=response["model"], temperature=0, max_tokens=96, messages=[])
        with self.assertRaisesRegex(ValueError, "request"):
            replay_plan(goal, 2, request, response)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.manifest = root / "manifest.json"
        self.phase = root / "calibration"
        self.case = self.phase / "case_001"
        self.actions = self.case / "observed_actions"
        decisions = self.actions / "decisions"
        decisions.mkdir(parents=True)
        task = "ClockTimerEntry"
        plan = dict(task=task, mode="script", app="clock", params=dict(hours=0, minutes=0, seconds=2),
                    goal="Create a timer with 0 hours, 0 minutes, and 2 seconds. Do not start the timer.")
        source = {"example.py": "a" * 64}
        digest = write(self.manifest, dict(calibration=[plan], source_sha256=source,
                                           limits=dict(actions=8, model_calls=1)))
        write(self.phase / "binding.json", dict(phase="calibration", source_sha256=source,
                                                smoke_sha256="b" * 64, manifest_sha256=digest))
        write(self.phase / "completed.json", dict(phase="calibration", attempts=1))
        write(self.case / "case.json", plan)
        labels = ["Timer", "2"]
        write(self.case / "plan.json", dict(labels=labels, created_unix_ns=1))
        tab = dict(package_name="com.google.android.deskclock", is_visible=True, is_enabled=True,
                   is_clickable=True, text="Timer", resource_id="com.google.android.deskclock:id/tab_menu_timer",
                   bbox_pixels=dict(x_min=0, x_max=6, y_min=0, y_max=6))
        states = [[tab], [dict(tab, is_selected=True, is_clickable=False), dict(tab, text="2", resource_id="key")],
                  [{"text": "00h 00m 02s"}]]
        for i, label in enumerate(labels, 1):
            folder = self.actions / f"action_{i:04d}"
            folder.mkdir()
            digest = write(decisions / f"decision_{i:04d}.json", dict(id=i, app="clock", history=labels[:i-1],
                           checker=task, intent=f"Press '{label}'", created_unix_ns=10*i))
            write(folder / "action.json", dict(index=i, status="executed", decision=dict(id=i, sha256=digest),
                  observation_started_unix_ns=10*i+1, execution_started_unix_ns=10*i+2, finished_unix_ns=10*i+3,
                  action=dict(action_type="click", x=3, y=3), before=frame(folder, "before", states[i-1]),
                  after=frame(folder, "after", states[i])))
        self.row = dict(task=task, mode="script", app="clock", initial=0, final=1, reset=0, status="returned",
                        physical_attempts=2, model_calls=0, teardown="completed", initial_obs=frame(self.case, "initial", states[0]),
                        final_obs=frame(self.case, "final", states[-1]))
        self.save()

    def save(self):
        write(self.case / "receipt.json", self.row)
        write(self.phase / "records.json", [self.row])
        write(self.phase / "summary.json", {"ClockTimerEntry/script": dict(planned=1, attempted=1,
              observed=1, positive=self.row["final"], returned=1, physical_attempts=2, model_calls=0)})

    def audit(self):
        return audit_trials(self.manifest, self.phase)

    def test_calibration_is_separate_and_checks_full_plan(self):
        result = self.audit()
        self.assertEqual(result["phase"], "calibration")
        group = result["groups"]["ClockTimerEntry/script"]
        self.assertEqual(group["plan_completed"], 1)
        self.assertEqual(group["final_element_match"], 1)
        self.assertEqual(group["positive"], 1)

    def test_later_observation_disagreement_does_not_replace_oracle(self):
        self.row["final_obs"] = frame(self.case, "final", [])
        self.save()
        group = self.audit()["groups"]["ClockTimerEntry/script"]
        self.assertEqual(group["positive"], 1)
        self.assertEqual(group["element_disagreement"], 1)

    def test_missing_or_tampered_evidence_fails_closed(self):
        for path in [self.manifest, self.phase / "records.json", self.case / "receipt.json", self.case / "case.json",
                     self.case / "initial.png", self.case / "plan.json", self.actions / "action_0001/after_elements.json",
                     self.actions / "action_0002/before.png", self.actions / "decisions/decision_0002.json"]:
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.audit()
                path.write_bytes(original)
        (self.actions / "action_0001/after_elements.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            self.audit()

    def test_wrong_click_and_late_decision_cannot_verify(self):
        path = self.actions / "action_0001/action.json"
        record = json.loads(path.read_bytes())
        record["action"]["x"] = 6
        write(path, record)
        with self.assertRaises(ValueError):
            self.audit()
        record["action"]["x"] = 3
        record["observation_started_unix_ns"] = 9
        write(path, record)
        with self.assertRaises(ValueError):
            self.audit()

    def new_phase(self, phase, case, row):
        design = json.loads(self.manifest.read_bytes())
        design[phase] = [case]
        digest = write(self.manifest, design)
        binding = json.loads((self.phase / "binding.json").read_bytes())
        binding["manifest_sha256"] = digest
        write(self.phase / "binding.json", binding)
        folder = self.phase.parent / phase
        directory = folder / "case_001"
        (directory / "observed_actions").mkdir(parents=True)
        if phase == "transfer":
            binding["calibration_sha256"] = hashlib.sha256((self.phase / "records.json").read_bytes()).hexdigest()
        write(folder / "binding.json", dict(binding, phase=phase))
        write(folder / "completed.json", dict(phase=phase, attempts=1))
        write(directory / "case.json", case)
        row["initial_obs"] = frame(directory, "initial", [])
        row["final_obs"] = frame(directory, "final", [])
        write(directory / "receipt.json", row)
        write(folder / "records.json", [row])
        write(folder / "summary.json", {case["task"] + "/" + case["mode"]: {
            "planned": 1, "attempted": 1, "observed": int(row["final"] is not None), "positive": 0,
            row["status"]: 1, "physical_attempts": 0, "model_calls": row["model_calls"]}})
        return folder

    def test_rejected_transfer_retains_negative_and_requires_bound_calibration(self):
        case = dict(json.loads((self.case / "case.json").read_bytes()), mode="model")
        row = dict(self.row, mode="model", status="planner_rejected", final=0, model_calls=1, physical_attempts=0)
        folder = self.new_phase("transfer", case, row)
        group = audit_trials(self.manifest, folder)["groups"]["ClockTimerEntry/model"]
        self.assertEqual((group["observed"], group["failed"], group["plan_completed"]), (1, 1, 0))
        write(self.phase / "records.json", [])
        with self.assertRaises(ValueError):
            audit_trials(self.manifest, folder)

    def test_local_abstention_is_unobserved_and_still_consumes_an_attempt(self):
        case = dict(task="LocalOpen", app="clock", label="Alarm", prelude=None, goal="Open 'Alarm'", mode="fixed")
        row = dict(task="LocalOpen", app="clock", mode="fixed", status="unsafe_replay_abstained",
                   initial=0, final=None, physical_attempts=0, model_calls=0, teardown="completed")
        folder = self.new_phase("local", case, row)
        decisions = folder / "case_001/observed_actions/decisions"
        decisions.mkdir()
        write(decisions / "decision_0001.json", dict(id=1, app="clock", intent=case["goal"], history=[],
                                                    checker="local_open_v1", created_unix_ns=1))
        group = audit_trials(self.manifest, folder)["groups"]["LocalOpen/fixed"]
        self.assertEqual((group["attempted"], group["observed"], group["unobserved"]), (1, 0, 1))
        self.assertEqual(group["unexecuted_decisions"], 1)

    def test_failed_lookup_can_have_a_decision_without_a_click_or_final_frame(self):
        case = dict(task="LocalOpen", app="contacts", label="Highlights", prelude=None,
                    goal="Open 'Highlights'", mode="live")
        row = dict(task="LocalOpen", app="contacts", mode="live", status="technical_error", error_type="ValueError",
                   initial=0, final=None, physical_attempts=0, model_calls=0, teardown="completed")
        folder = self.new_phase("local", case, row)
        row.pop("final_obs")
        write(folder / "records.json", [row])
        write(folder / "case_001/receipt.json", row)
        decisions = folder / "case_001/observed_actions/decisions"
        decisions.mkdir()
        write(decisions / "decision_0001.json", dict(id=1, app="contacts", intent=case["goal"],
                                                    history=[], checker="local_open_v1", created_unix_ns=2))
        group = audit_trials(self.manifest, folder)["groups"]["LocalOpen/live"]
        self.assertEqual(group["unexecuted_decisions"], 1)
        self.assertEqual(group["failed_without_final_frame"], 1)
        self.assertEqual(group["positive"], 0)
        write(folder / "records.json", [dict(row, final=1)])
        write(folder / "case_001/receipt.json", dict(row, final=1))
        with self.assertRaises(ValueError):
            audit_trials(self.manifest, folder)
