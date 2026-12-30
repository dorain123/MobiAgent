import unittest

from collect.analyze_grounding_subgroups import analyze_cells, annotation_strata, hit_counts


def row(identifier, image, point, kind="text"):
    return {"id": identifier, "image_sha256": image, "instruction_sha256": identifier,
            "bbox": [0, 0, 0.5, 0.5], "point": point, "element_type": kind}


class GroundingSubgroupTests(unittest.TestCase):
    def test_tied_areas_stay_together_and_empty_quartile_bins_are_reported(self):
        rows = [row(str(i), str(i), None) for i in range(4)]
        groups, cutoffs = annotation_strata(rows)
        self.assertEqual(cutoffs, [0.25, 0.25, 0.25])
        self.assertEqual(len(groups["area_q1"]), 4)
        self.assertEqual([len(groups[key]) for key in ["area_q2", "area_q3", "area_q4"]], [0, 0, 0])

    def test_invalid_responses_are_errors_and_repeated_images_do_not_multiply_clusters(self):
        rows = [row("a", "same", [0.2, 0.2]), row("b", "same", None), row("c", "other", [0.9, 0.9])]
        self.assertEqual(hit_counts(rows), {"same": (1, 2), "other": (0, 1)})

    def test_instruction_accuracy_remains_primary_when_cluster_sizes_differ(self):
        baseline = [row("a", "many", None), row("b", "many", None), row("c", "few", [0.2, 0.2])]
        adapted = [row("a", "many", [0.2, 0.2]), row("b", "many", [0.2, 0.2]), row("c", "few", None)]
        cells = {"base": baseline, **{f"target/{seed}": adapted for seed in [42, 43, 44]}}
        result = analyze_cells(cells, ["target"], draws=200)
        self.assertAlmostEqual(result["groups"]["all"]["conditions"]["target"]["mean_change_from_base"], 1 / 3)
        self.assertEqual(result["groups"]["all"]["screenshots"], 2)
        self.assertEqual(result["groups"]["area_q4"]["status"], "empty_annotation_stratum")

    def test_changed_type_labels_cannot_silently_move_examples_between_subgroups(self):
        baseline = [row("a", "first", None), row("b", "second", None)]
        cells = {"base": baseline, **{f"target/{seed}": [dict(item) for item in baseline] for seed in [42, 43, 44]}}
        cells["target/43"][0]["element_type"] = "icon"
        with self.assertRaisesRegex(ValueError, "subgroup labels differ"):
            analyze_cells(cells, ["target"], draws=200)

    def test_missing_seed_cannot_be_interpreted_as_a_complete_condition(self):
        with self.assertRaisesRegex(ValueError, "all three seeds"):
            analyze_cells({"base": [], "target/42": []}, ["target"], draws=200)

    def test_single_screenshot_strata_do_not_receive_degenerate_confidence_intervals(self):
        rows = [row("a", "single", None)]
        cells = {"base": rows, **{f"target/{seed}": rows for seed in [42, 43, 44]}}
        result = analyze_cells(cells, ["target"], draws=200)["groups"]["all"]["conditions"]["target"]
        self.assertIsNone(result["conditional_paired_screenshot_bootstrap_95_ci"])
        self.assertEqual(result["interval_status"], "insufficient_screenshot_clusters")


if __name__ == "__main__":
    unittest.main()
