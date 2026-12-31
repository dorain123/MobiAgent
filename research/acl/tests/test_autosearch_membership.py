"""Distinguish selected-cohort disjointness from shared source directories."""

import json
from pathlib import Path
import tempfile
import unittest

from collect.audit_autosearch_membership import membership, sha
from collect.grounding_dataset import file_hash, write_json


class MembershipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root / "private_hashes.jsonl"
        self.overlap = self.root / "overlap.json"
        sessions = [{"session": s, "folder_sha256": sha(s)} for s in ("T", "V", "D")]
        frozen = {}
        for split, key, s, pixel in (("train", "train_target", "D", "a"),
                                    ("validation", "eval_internal", "V", "b")):
            path = self.root / (split + ".json")
            write_json(path, [dict(id=sha(pixel + ":x:1:2"), session=s, source=s + "/path_1", step=1,
                                   image_sha256=pixel, instruction="x", point_pixels=[1, 2])])
            frozen[key] = dict(rows=1, unique_recorded_pixel_hashes=1, manifest_sha256=file_hash(path))
        write_json(self.overlap, {"cohorts": frozen})
        with self.ledger.open("w") as stream:
            for s, pixels in (("D", "ab"), ("V", "ba"), ("T", "c")):
                clicks = [dict(id=sha(p + ":x:1:2"), rgb=p, step=i) for i, p in enumerate(pixels, 1)]
                stream.write(json.dumps(dict(session=s, path_sha256=sha(s + "/path_1"), clicks=clicks)) + "\n")
        write_json(self.root / "summary.json", dict(ledger_sha256=file_hash(self.ledger), sessions=sessions,
                   groups={"all": {"unique": {"id": 3, "rgb": 3}}}))

    def test_unselected_cross_folder_copies_are_excluded_despite_clean_selected_split(self):
        result = membership(self.root, self.root, self.overlap)
        self.assertEqual(result["selected_overlap"]["pixels"], 0)
        self.assertEqual(result["matched"]["train"]["ids_also_in_opposite_folders"], 1)
        self.assertEqual(result["matched"]["validation"]["ids_also_in_opposite_folders"], 1)
        self.assertEqual(result["outside_validation_folders"]["ids"], 3)
        self.assertEqual(result["additional_unlinked_unseen_pixels"], {"ids": 1, "pixels": 1})

    def test_matching_id_in_wrong_step_is_not_source_evidence(self):
        path = self.root / "train.json"
        rows = json.loads(path.read_bytes())
        rows[0]["step"] = 2
        write_json(path, rows)
        with self.assertRaisesRegex(ValueError, "Cohort hash"):
            membership(self.root, self.root, self.overlap)
        frozen = json.loads(self.overlap.read_bytes())
        frozen["cohorts"]["train_target"]["manifest_sha256"] = file_hash(path)
        write_json(self.overlap, frozen)
        with self.assertRaisesRegex(ValueError, "matching session"):
            membership(self.root, self.root, self.overlap)
