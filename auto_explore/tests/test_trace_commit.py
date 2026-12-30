from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()


class TraceCommitTests(TestCase):
    def test_failed_final_write_does_not_publish_a_complete_path(self):
        from auto_explore.core import trace_store

        root = make_workspace_tempdir('trace_commit')
        try:
            step = root / 'steps' / 'step_0001'
            step.mkdir(parents=True)
            (step / '1.jpg').write_bytes(b'image')
            (step / '1.xml').write_text('<h/>', encoding='utf-8')
            paths = root / 'paths'
            paths.mkdir()
            with mock.patch.object(trace_store, 'get_screenshot'), \
                    mock.patch.object(trace_store, 'save_raw_screenshot'), \
                    mock.patch.object(trace_store, 'save_hierarchy'), \
                    mock.patch.object(trace_store, '_persist_outputs_safe', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    trace_store.save_complete_trace(
                        paths_dir=str(paths), path_id=1, steps_dir=str(root / 'steps'),
                        actions=[{'type': 'click', 'action_index': 1}], reacts=[{}],
                        device=object(), device_type='Android', app_name='Demo', metrics=mock.Mock(),
                        collection_mode='free_explore', app_profile_path=None)
            self.assertFalse((paths / 'path_0001').exists())
            self.assertEqual(list(paths.iterdir()), [])
        finally:
            remove_workspace_tempdir(root)
