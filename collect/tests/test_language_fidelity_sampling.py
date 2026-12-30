from collections import Counter
import unittest

from collect.prepare_language_fidelity_audit import blind_item, sample_cases


class LanguageFidelityTests(unittest.TestCase):
    def rows(self):
        targets = [{"id": str(i), "app": "large" if i < 12 else "rare", "image_sha256": str(i),
                    "image_size": [100, 200], "point_pixels": [10, 20], "bbox": [0, 0, 0.5, 0.5]} for i in range(16)]
        intents = [{**row, "instruction_origin": "retained"} for row in targets]
        return targets, intents

    def test_sampling_covers_rare_provenance_strata_with_known_probabilities(self):
        targets, intents = self.rows()
        selected, strata = sample_cases(targets, intents, 8, 42)
        self.assertEqual(len({i for i, _, _ in selected}), 8)
        self.assertEqual(sorted(Counter(targets[i]["app"] for i, _, _ in selected).values()), [2, 6])
        self.assertTrue(all(p == 0.5 for _, _, p in selected))
        self.assertEqual(sum(s["population"] for s in strata), 16)
        self.assertEqual(selected, sample_cases(targets, intents, 8, 42)[0])

    def test_misaligned_clicked_evidence_cannot_enter_a_paired_language_audit(self):
        targets, intents = self.rows()
        intents[0] = {**intents[0], "point_pixels": [90, 190]}
        with self.assertRaisesRegex(ValueError, "same visual/action"):
            sample_cases(targets, intents, 8, 42)

    def test_viewing_items_have_no_gold_action_box_source_or_condition(self):
        public = blind_item("opaque", "images/screen.jpg", [100, 200], "Open settings")
        self.assertEqual(set(public), {"id", "image", "image_size", "instruction"})
        self.assertTrue({"point_pixels", "bbox", "source_id", "condition"}.isdisjoint(public))


if __name__ == "__main__":
    unittest.main()
