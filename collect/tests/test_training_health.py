import unittest

from collect.audit_training_health import verify_losses


class TrainingHealthTests(unittest.TestCase):
    def setUp(self):
        self.completed = {"status": "completed", "steps": 2, "step": 2, "examples_seen": 8,
                          "accumulation": 4, "batch_size": 1, "loss": 0.3}
        self.records = [{"step": 1, "examples_seen": 4, "loss": 0.5},
                        {"step": 2, "examples_seen": 8, "loss": 0.3}]

    def test_completion_marker_does_not_hide_a_nonfinite_earlier_update(self):
        verify_losses(self.records, self.completed, 2, 8)
        self.records[0]["loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            verify_losses(self.records, self.completed, 2, 8)

    def test_equal_log_length_does_not_hide_a_duplicated_optimizer_step(self):
        self.records[0]["step"] = 2
        with self.assertRaisesRegex(ValueError, "optimizer steps"):
            verify_losses(self.records, self.completed, 2, 8)


if __name__ == "__main__":
    unittest.main()
