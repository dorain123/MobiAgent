from pathlib import Path
import unittest

from collect.grounding_experiment import MODEL_REVISION
from research.acl.scripts.summarize_androidworld_small_transfer import check_evaluation, check_rescore, check_seeds


class TransferEvidenceTests(unittest.TestCase):
    def test_final_study_cannot_report_a_convenient_subset(self):
        check_seeds([42], initial=True)
        check_seeds([44, 42, 43])
        for seeds in ([42], [43, 44], [42, 43, 43], [42, 43, 44, 45]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                check_seeds(seeds)
        with self.assertRaises(ValueError):
            check_seeds([43], initial=True)

    def test_same_test_set_does_not_make_adapters_interchangeable(self):
        folder = Path("seed43/model/adapter")
        info = dict(seed=42, data_sha256="test", adapter=str(folder), revision=MODEL_REVISION,
                    coordinate_space="pixels", max_pixels=301056, precision="bfloat16", quantization=None)
        check_evaluation(info, "test", folder)
        for expected in (None, Path("seed43/script/adapter"), Path("seed44/model/adapter")):
            with self.assertRaises(ValueError):
                check_evaluation(info, "test", expected)
        for field, changed in (("seed", 43), ("max_pixels", 500), ("quantization", "nf4"), ("revision", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_evaluation(dict(info, **{field: changed}), "test", folder)

    def test_rescoring_changes_parsing_only_never_generation_or_coordinates_of_inputs(self):
        raw = [dict(id="example", raw_output="answer", point=None, correct=False, input_size=[2, 4])]
        updated = [dict(raw[0], point=[0.2, 0.3], correct=True)]
        check_rescore(raw, updated)
        for changed in ([], [dict(updated[0], input_size=[3, 5])], [dict(updated[0], raw_output="other")]):
            with self.assertRaises(ValueError):
                check_rescore(raw, changed)
