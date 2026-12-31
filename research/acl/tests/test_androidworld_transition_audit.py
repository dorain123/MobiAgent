"""Audit the adapter's evidence, never infer task success from pixels."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.androidworld_transition_audit import audit_transitions, main


class TransitionAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def record(self, index, episode=1, action=None, status="executed", after_color="red",
               after_elements=b"[]\n", windows=False):
        folder = self.root / f"episode_{episode:03d}/observed_actions/action_{index:04d}"
        folder.mkdir(parents=True)
        record = {"index": index, "status": status, "action": action or {"action_type": "click", "x": 1, "y": 2}}
        for side, color, elements in [("before", "red", b"[]\n"), ("after", after_color, after_elements)]:
            image = Image.new("RGB", (5, 6), color)
            image.save(folder / f"{side}.png")
            (folder / f"{side}_elements.json").write_bytes(elements.replace(b"\n", b"\r\n") if windows else elements)
            record[side] = {
                "image_size": list(image.size),
                "pixel_sha256": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
                "elements_sha256": hashlib.sha256(elements).hexdigest(),
            }
        (folder / "action.json").write_text(json.dumps(record), encoding="utf-8")
        return folder

    def test_repeat_requires_same_episode_action_and_both_observations(self):
        self.record(1, after_color="blue")
        self.record(2, after_color="green")
        self.record(3, after_color="blue", action={"action_type": "click", "x": 2, "y": 2})
        self.record(4, after_color="blue")
        self.record(1, episode=2, after_color="blue")
        report = audit_transitions(self.root)
        self.assertEqual(report["counts"]["verified"], 5)
        self.assertEqual(report["counts"]["repeated_transition"], 1)
        self.assertEqual(report["review_queue"][0]["first_index"], 1)
        self.assertEqual(report["review_queue"][0]["index"], 4)

    def test_same_screen_input_is_review_only_and_never_reveals_content(self):
        for index, value in enumerate(["privateA", "privateB", "privateA"], 1):
            self.record(index, action={"action_type": "input_text", "text": value}, windows=True)
        self.record(4, after_elements=b'[{"focused": true}]\n')
        report = audit_transitions(self.root)
        self.assertEqual(report["counts"]["no_observed_change"], 3)
        self.assertEqual(report["counts"]["repeated_transition"], 1)
        self.assertEqual(report["counts"]["verified_with_crlf"], 3)
        self.assertNotIn("private", json.dumps(report))

    def test_missing_tampered_and_failed_records_never_supply_transition_keys(self):
        (self.record(1) / "after.png").unlink()
        (self.record(2) / "before_elements.json").write_bytes(b"[ ]\n")
        Image.new("RGB", (5, 6), "green").save(self.record(3) / "after.png")
        (self.record(4, status="failed") / "after.png").unlink()
        self.record(5)
        (self.record(6) / "action.json").unlink()
        (self.record(7) / "after.png").write_bytes(b"broken")
        counts = audit_transitions(self.root)["counts"]
        self.assertEqual(counts["missing_evidence"], 2)
        self.assertEqual(counts["hash_mismatch"], 2)
        self.assertEqual(counts["not_executed"], 1)
        self.assertEqual(counts["invalid_evidence"], 1)
        self.assertEqual(counts["verified"], 1)
        self.assertEqual(counts["repeated_transition"], 0)

    def test_cli_refuses_existing_report(self):
        self.record(1)
        output = self.root / "report.json"
        output.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            main(["--episodes", str(self.root), "--output", str(output)])
        self.assertEqual(output.read_bytes(), b"original")

    def test_only_serializer_final_newline_can_be_translated(self):
        self.record(1)
        self.record(2, windows=True)
        self.record(3, after_elements=b"[\n]\n", windows=True)
        counts = audit_transitions(self.root)["counts"]
        self.assertEqual(counts["verified_raw_bytes"], 1)
        self.assertEqual(counts["verified_with_crlf"], 1)
        self.assertEqual(counts["hash_mismatch"], 1)
        self.assertEqual(counts["repeated_transition"], 1)

    def test_numeric_order_preserves_first_occurrence_across_padding_boundary(self):
        self.record(9999)
        self.record(10000)
        queue = audit_transitions(self.root)["review_queue"]
        self.assertEqual(queue[-1]["first_index"], 9999)
