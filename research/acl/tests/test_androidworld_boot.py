"""Prevent accidentally using an AOSP image for Google-app benchmark tasks."""

from pathlib import Path
import tempfile
import unittest

from research.acl.scripts.boot_androidworld_pilot import validate_image


class AndroidWorldBootTests(unittest.TestCase):
    def test_default_aosp_image_is_rejected_before_boot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "source.properties").write_text("AndroidVersion.ApiLevel=33\nSystemImage.Abi=x86_64\nSystemImage.TagId=default\n")
            with self.assertRaisesRegex(ValueError, "google_apis"):
                validate_image(path)


if __name__ == "__main__":
    unittest.main()
