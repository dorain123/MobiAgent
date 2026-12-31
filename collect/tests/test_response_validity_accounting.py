import unittest

from collect.audit_grounding_response_validity import account_transitions, response_reason


class ResponseValidityAccountingTests(unittest.TestCase):
    def test_numeric_bounds_failure_is_not_described_as_a_syntax_failure(self):
        row = {"point": None, "raw_output": '{"point":[120,20]}', "input_size": [100, 100]}
        self.assertEqual(response_reason(row), "outside_actual_input_bounds")

    def test_accounting_retains_correct_to_wrong_changes_in_the_total(self):
        before = [{"id": "invalid", "point": None, "raw_output": "unparsed", "correct": False},
                  {"id": "valid_wrong", "point": [0, 0], "correct": False},
                  {"id": "lost", "point": [0.5, 0.5], "correct": True}]
        after = [{"id": "invalid", "point": [0.5, 0.5], "correct": True},
                 {"id": "valid_wrong", "point": [0.5, 0.5], "correct": True},
                 {"id": "lost", "point": [0, 0], "correct": False}]
        report = account_transitions(before, after)
        self.assertEqual(report["net_correct_change"], 1)
        self.assertEqual(report["new_wrong_on_base_correct"], 1)
        self.assertEqual(report["new_correct_on_base_invalid_by_reason"], {"no_supported_complete_point_array": 1})

    def test_missing_evaluation_rows_cannot_silently_bias_the_accounting(self):
        with self.assertRaisesRegex(ValueError, "same unique"):
            account_transitions([{"id": "a"}], [])


if __name__ == "__main__":
    unittest.main()
