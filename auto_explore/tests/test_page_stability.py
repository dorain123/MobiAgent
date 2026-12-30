from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core import explorer, settings


class PageStabilityTests(TestCase):
    def test_waits_for_configured_delay_and_stable_hierarchy(self):
        with settings.runtime_settings(PAGE_LOAD_WAIT_SEC=0.1, PAGE_LOAD_STABLE_MAX_POLLS=3), \
                mock.patch.object(explorer.time, 'sleep') as sleep, \
                mock.patch.object(explorer, 'get_hierarchy_text', side_effect=['<loading/>', '<detail/>', '<detail/>']):
            self.assertEqual(explorer.wait_for_stable_page(object()), '<detail/>')
        self.assertEqual(sleep.call_args_list[0], mock.call(0.1))
        self.assertEqual(len(sleep.call_args_list), 3)

    def test_empty_hierarchies_are_not_considered_stable(self):
        with settings.runtime_settings(PAGE_LOAD_WAIT_SEC=0, PAGE_LOAD_STABLE_MAX_POLLS=2), \
                mock.patch.object(explorer.time, 'sleep'), \
                mock.patch.object(explorer, 'get_hierarchy_text', return_value=''):
            with self.assertRaisesRegex(RuntimeError, 'hierarchy'):
                explorer.wait_for_stable_page(object())
