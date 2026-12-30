import csv
from pathlib import Path
import tempfile
import unittest

from collect.grounding_dataset import file_hash, write_json
from collect.summarize_language_fidelity import material_fingerprints, nominal_agreement, read_rater, summarize, verify_material_binding


class LanguageFidelityScoringTests(unittest.TestCase):
    def test_changed_viewing_materials_cannot_be_analyzed_as_the_frozen_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "rater_slot_1/images"
            image_dir.mkdir(parents=True)
            write_json(root / "preparation_manifest.json", {"planned_rater_slots": 1})
            write_json(root / "assignment_key_private.json", [])
            write_json(root / "protocol.json", {})
            page = root / "rater_slot_1/index.html"
            page.write_text("test-only original", encoding="utf-8")
            binding = {"protocol_sha256": file_hash(root / "protocol.json"), "material_fingerprints": material_fingerprints(root)}
            verify_material_binding(root, root / "protocol.json", binding)
            page.write_text("test-only changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pre-rating freeze"):
                verify_material_binding(root, root / "protocol.json", binding)

    def test_unfinished_labels_cannot_be_imputed_into_completed_human_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture_not_real_ratings.csv"
            row = {"item_id": "a", "rater_id": "unit-test-fixture", "rater_is_author": "undisclosed",
                   "supported": "", "unique": "", "human_x": "", "human_y": ""}
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "Unfinished"):
                read_rater(path, [{"slot": 1, "item_id": "a"}])

    def test_constant_agreement_does_not_invent_a_defined_kappa(self):
        result = nominal_agreement(["yes"] * 4, ["yes"] * 4)
        self.assertEqual(result["observed_agreement"], 1)
        self.assertIsNone(result["cohen_kappa"])

    def test_disproportionate_sample_is_weighted_by_source_stratum_not_raw_votes(self):
        assignments = [{"source_id": c, "stratum": s} for c, s in [("a", "large"), ("b", "rare")]]
        strata = [{"stratum": "large", "population": 90, "sample": 1}, {"stratum": "rare", "population": 10, "sample": 1}]
        items = {(case, condition): {"confirmed": case == "a", "supported": "yes", "unique": "yes",
                  "point_provided": True, "point_in_source_box": case == "a"} for case in ["a", "b"] for condition in ["target", "intent"]}
        raters = [{"slot": i, "private_rater_id": f"unit-test-fixture-{i}", "self_reported_author": "undisclosed",
                   "file_sha256": "fixture-only", "items": items} for i in [1, 2]]
        result = summarize(assignments, strata, raters)
        self.assertEqual(result["conditions"]["target"]["population_weighted_two_rater_confirmation"], 0.9)
        self.assertEqual(result["conditions"]["target"]["unweighted_sample_two_rater_confirmation"], 0.5)


if __name__ == "__main__":
    unittest.main()
