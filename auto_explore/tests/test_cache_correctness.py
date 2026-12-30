from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core import explorer


class CacheCorrectnessTests(TestCase):
    def test_capture_reuses_unchanged_state_until_invalidated(self):
        cache = explorer.ScreenStateCache(staleness_sec=100)
        device = object()
        with mock.patch.object(explorer, 'get_screenshot', return_value='image') as capture, \
                mock.patch.object(explorer, 'get_hierarchy_text', return_value='<hierarchy/>'):
            explorer._capture_screen(device, 'Android', cache)
            explorer._capture_screen(device, 'Android', cache)
            self.assertEqual(capture.call_count, 1)
            cache.invalidate()
            explorer._capture_screen(device, 'Android', cache)
            self.assertEqual(capture.call_count, 2)

    def test_screen_cache_does_not_cross_devices(self):
        cache = explorer.ScreenStateCache(staleness_sec=100)
        with mock.patch.object(explorer, 'get_screenshot', side_effect=['a', 'b']), \
                mock.patch.object(explorer, 'get_hierarchy_text', return_value='<hierarchy/>'):
            a = explorer._capture_screen(object(), 'Android', cache)
            b = explorer._capture_screen(object(), 'Android', cache)
        self.assertNotEqual(a[0], b[0])

    def test_explorer_state_key_covers_content_history_and_model(self):
        key = explorer.explorer_state_key('image-a', '<h/>', [], 'profile', 'model-a')
        self.assertNotEqual(key, explorer.explorer_state_key('image-b', '<h/>', [], 'profile', 'model-a'))
        self.assertNotEqual(key, explorer.explorer_state_key('image-a', '<h/>', [{'type': 'click'}], 'profile', 'model-a'))
        self.assertNotEqual(key, explorer.explorer_state_key('image-a', '<h/>', [], 'profile', 'model-b'))

    def test_cached_candidates_cannot_be_modified_by_a_caller(self):
        cache = explorer.ExplorerCache()
        cache.put('screen', 0, 1, [], [{'single_step_task': 'open coffee', 'meta': {'rank': 1}}])
        first = cache.get('screen', 0, 1, [])
        first[0]['meta']['rank'] = 99
        self.assertEqual(cache.get('screen', 0, 1, [])[0]['meta']['rank'], 1)
