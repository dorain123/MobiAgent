from pathlib import Path
import tempfile
import unittest

from PIL import Image

from collect.audit_grounding_overlap import difference_hash, image_features, summarize_overlap
from collect.grounding_dataset import screenshot_hash


class VisualOverlapTests(unittest.TestCase):
    def test_perceptual_collision_is_not_reported_as_exact_pixel_overlap(self):
        first, second = Image.new("RGB", (20, 20), "black"), Image.new("RGB", (20, 20), "white")
        a, b = screenshot_hash(first), screenshot_hash(second)
        summary = summarize_overlap([{"image_sha256": a}], [{"image_sha256": b}],
            {a: difference_hash(first), b: difference_hash(second)}, [0, 4, 8])
        self.assertEqual(summary["exact_decoded_overlap_screenshots"], 0)
        self.assertEqual(summary["thresholds_inclusive"]["0"]["screenshots"], 1)

    def test_repeated_instructions_do_not_inflate_unique_screenshot_counts(self):
        summary = summarize_overlap([{"image_sha256": "train"}],
            [{"image_sha256": "near"}] * 3 + [{"image_sha256": "far"}],
            {"train": 0, "near": 1, "far": 255}, [0, 4, 8])
        self.assertEqual(summary["evaluation_unique_screenshots"], 2)
        self.assertEqual(summary["thresholds_inclusive"]["4"], {"screenshots": 1, "instructions": 3})

    def test_changed_source_image_stops_the_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (10, 10), "black").save(path)
            with self.assertRaisesRegex(ValueError, "changed"):
                image_features([{"image": str(path), "image_sha256": "not-the-registered-image"}], {})


if __name__ == "__main__":
    unittest.main()
