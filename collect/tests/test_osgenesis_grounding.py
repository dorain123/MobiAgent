import io
import tempfile
import unittest
from pathlib import Path
import zipfile

from PIL import Image

from collect.osgenesis_grounding import click_candidate, convert_candidate, read_member


class PublicReferenceTests(unittest.TestCase):
    def test_action_coordinates_are_labels_and_never_instruction_text(self):
        record = {"id": "source", "image": "screenshots/a.png", "conversations": [
            {"from": "gpt", "value": 'Low-level thought: Open settings.\nAction: {"action_type":"click","x":4,"y":8}'}]}
        row, reason = click_candidate(record, 10)
        self.assertIsNone(reason)
        self.assertEqual(row["instruction"], "Open settings.")
        self.assertEqual(row["point_pixels"], [4, 8])

    def test_coordinate_bounds_and_public_test_overlap_exclude_training_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (10, 20)).save(path)
            candidate = {"source_line": 1, "source_id": "x", "instruction": "Settings", "point_pixels": [4, 8]}
            row, reason = convert_candidate(candidate, path, set())
            self.assertIsNone(reason)
            self.assertEqual(convert_candidate(candidate, path, {row["image_sha256"]})[1], "excluded_evaluation_screenshot")
            self.assertEqual(convert_candidate({**candidate, "point_pixels": [10, 8]}, path, set())[1], "click_outside_image")
            self.assertNotIn("bbox", row)  # A click label is not a fabricated ground-truth box.

    def test_sparse_zip_fetch_checks_the_member_checksum(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("screenshots/image.png", b"image-content")
        with zipfile.ZipFile(buffer) as archive:
            item = archive.infolist()[0]
        entry = {"filename": item.filename, "size": item.file_size, "compressed_size": item.compress_size,
                 "header_offset": item.header_offset, "crc32": item.CRC, "compression": item.compress_type}
        self.assertEqual(read_member(buffer, entry), b"image-content")
        with self.assertRaises(ValueError):
            read_member(buffer, {**entry, "crc32": 0})


if __name__ == "__main__":
    unittest.main()
