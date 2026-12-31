import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from research.acl.scripts.split_artifact import read_combined, split_archive


def combined(path, tamper=False):
    files = {"collect/scorer.py": b"source", "README.md": b"guide",
             "public_predictions/test.jsonl": b"points", "state_probe_results/test.xml": b"owned"}
    manifest = {"status": "working_draft_incomplete_research", "excluded": ["private data"],
                "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    with zipfile.ZipFile(path, "x") as archive:
        archive.writestr("artifact_manifest.json", json.dumps(manifest))
        for name, data in files.items():
            archive.writestr(name, b"changed" if tamper and name.endswith(".jsonl") else data)
    return files


class SplitArtifactTests(unittest.TestCase):
    def test_split_preserves_bytes_status_and_disjoint_paths_for_joint_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = combined(root / "combined.zip")
            result = split_archive(root / "combined.zip", root / "software.zip", root / "data.zip")
            contents, manifests = {}, []
            for component in ["software", "data"]:
                with zipfile.ZipFile(root / f"{component}.zip") as archive:
                    self.assertFalse(set(contents).intersection(archive.namelist()))
                    current = {name: archive.read(name) for name in archive.namelist()}
                    manifest = json.loads(current[f"{component}_manifest.json"])
                    for name, digest in manifest["files_sha256"].items():
                        self.assertEqual(hashlib.sha256(current[name]).hexdigest(), digest)
                    manifests.append(manifest)
                    contents.update(current)
            for name, data in original.items():
                self.assertEqual(contents[name], data)
            self.assertEqual(manifests[0]["combined_archive_sha256"], manifests[1]["combined_archive_sha256"])
            self.assertEqual(result["status"], "working_draft_incomplete_research")
            self.assertTrue(all(item["status"] == result["status"] for item in manifests))

    def test_tampered_public_data_cannot_enter_an_otherwise_valid_software_data_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "combined.zip"
            combined(path, tamper=True)
            with self.assertRaisesRegex(ValueError, "recorded hash"):
                read_combined(path)

    def test_an_existing_companion_prevents_either_output_from_being_written(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            combined(root / "combined.zip")
            (root / "data.zip").write_bytes(b"previous version")
            with self.assertRaises(FileExistsError):
                split_archive(root / "combined.zip", root / "software.zip", root / "data.zip")
            self.assertFalse((root / "software.zip").exists())
            self.assertEqual((root / "data.zip").read_bytes(), b"previous version")


if __name__ == "__main__":
    unittest.main()
