"""English UI labels must survive the collector's target extraction."""

import unittest

from auto_explore.core.decider import _extract_click_target_text
from auto_explore.core.dfs import _extract_repeat_target_key
from auto_explore.core.explorer import _extract_candidate_target_key


class TargetQuoteTests(unittest.TestCase):
    def test_single_quoted_label_has_same_identity_across_collection_stages(self):
        task = "点击底部导航栏中的'Clock'标签进入时钟页面"
        self.assertEqual(_extract_candidate_target_key(task), "clock")
        self.assertEqual(_extract_click_target_text(task), "Clock")
        self.assertEqual(_extract_repeat_target_key(task), "clock")

    def test_apostrophe_inside_english_contraction_is_not_an_opening_quote(self):
        task = "click Don't repeat the 'Clock' tab"
        self.assertEqual(_extract_click_target_text(task), "Clock")
        self.assertEqual(_extract_candidate_target_key(task), "clock")


if __name__ == "__main__":
    unittest.main()
