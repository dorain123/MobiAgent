import unittest

from collect.grounding_variants import coordinate_hint, create_variant, serialized_intents


class InstructionVariantTests(unittest.TestCase):
    def payload(self, description):
        return {"app_name": "Fixture", "actions": [{"type": "click"}, {"type": "click"}, {"type": "done"}],
                "task_description": description}

    def test_legacy_numbered_intents_keep_action_alignment_and_ignore_stop(self):
        intents, origin = serialized_intents(self.payload("Open Fixture, Step 1: Open settings; Step 2: Choose privacy; Step 3: Stop"))
        self.assertEqual(intents, {1: "Open settings", 2: "Choose privacy"})
        self.assertEqual(origin, "legacy_serialized:task_description")

    def test_free_posthoc_summary_is_not_relabelled_as_an_original_intent(self):
        self.assertEqual(serialized_intents(self.payload("The task was completed successfully"))[0], {})

    def test_gaps_or_missing_steps_cannot_shift_the_target_instruction(self):
        for text in ["Open Fixture, Step 1: Open settings", "Open Fixture, Step 1: Open settings; Step 3: Privacy"]:
            self.assertEqual(serialized_intents(self.payload(text))[0], {})

    def test_original_serialization_precedes_a_rewritten_summary(self):
        payload = self.payload("Open Fixture, Step 1: Incorrect rewrite; Step 2: Incorrect ending")
        payload["old_task_description"] = "Open Fixture, Step 1: Original first; Step 2: Original second"
        self.assertEqual(serialized_intents(payload)[0][1], "Original first")

    def test_structured_intent_provenance_rejects_ambiguous_indices(self):
        payload = self.payload("")
        payload["step_intents"] = [{"action_index": 1, "text": "A", "source": "pre_action"}] * 2
        with self.assertRaises(ValueError):
            serialized_intents(payload)

    def test_coordinate_answers_are_not_added_as_language_supervision(self):
        self.assertTrue(coordinate_hint("Click coordinates (120, 300)"))
        self.assertFalse(coordinate_hint("Choose the second tab"))

    def test_template_condition_does_not_change_any_click_or_image(self):
        row = {"id": "one", "instruction": "Settings", "point_pixels": [10, 20], "image_sha256": "same"}
        rows, _ = create_variant([row], "target_template")
        self.assertEqual(rows[0]["point_pixels"], row["point_pixels"])
        self.assertEqual(rows[0]["image_sha256"], row["image_sha256"])
        self.assertEqual(row["instruction"], "Settings")


if __name__ == "__main__":
    unittest.main()
