import unittest

from auto_explore.core.fingerprints import _detect_countdown


class FingerprintsCountdownTests(unittest.TestCase):
    def test_detects_single_snapshot_countdown(self):
        hierarchy = '{"text": "跳过 5 秒", "bounds": "[900,20][1000,80]"}'

        self.assertEqual(_detect_countdown(hierarchy), 5)

    def test_detects_decreasing_countdown_between_snapshots(self):
        before = '{"text": "5", "bounds": "[900,20][1000,80]"}'
        after = '{"text": "4", "bounds": "[900,20][1000,80]"}'

        self.assertEqual(_detect_countdown(before, after), 4)

    def test_ignores_numeric_bounds_without_text_label(self):
        hierarchy = '{"bounds": "[0,0][1080,2400]"}'

        self.assertIsNone(_detect_countdown(hierarchy))


if __name__ == "__main__":
    unittest.main()
