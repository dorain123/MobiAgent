import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.cli import auto_search
from auto_explore.core import settings
from auto_explore.core.artifacts import ArtifactWriteError


class RunLifecycleTests(TestCase):
    def setUp(self):
        self.root = make_workspace_tempdir('run_lifecycle')
        self.addCleanup(remove_workspace_tempdir, self.root)

    def args(self, *extra):
        return auto_search.parse_args(['--app_name', 'Demo', '--depth', '1', '--breadth', '1',
                                      '--openrouter_api_key', 'dummy-key', '--data_dir', str(self.root / 'run'), *extra])

    def test_existing_output_is_preserved_before_connecting_device(self):
        directory = self.root / 'run'
        directory.mkdir()
        evidence = directory / 'old.json'
        evidence.write_text('original', encoding='utf-8')
        with mock.patch.object(auto_search, '_init_device') as connect:
            with self.assertRaises(FileExistsError):
                auto_search.run(self.args())
        connect.assert_not_called()
        self.assertEqual(evidence.read_text(encoding='utf-8'), 'original')

    def test_sync_ui_collection_is_rejected_instead_of_silently_disabled(self):
        with self.assertRaisesRegex(ValueError, 'ui_collect_async'):
            auto_search._validate_args(self.args('--enable_ui_semantic_collect', 'on', '--ui_collect_async', 'off'))

    def test_failed_collection_does_not_start_postprocessing(self):
        with mock.patch.object(auto_search, '_init_device'), \
                mock.patch.object(auto_search, 'init_decider_client'), \
                mock.patch.object(auto_search, 'init_explorer_client'), \
                mock.patch.object(auto_search.time, 'sleep'), \
                mock.patch.object(auto_search, 'explore_dfs', side_effect=RuntimeError('device lost')), \
                mock.patch('auto_explore.cli.postprocess_traces.run', return_value={}) as postprocess:
            with self.assertRaisesRegex(RuntimeError, 'device lost'):
                auto_search.run(self.args())
        postprocess.assert_not_called()
        state = json.loads((self.root / 'run' / 'run_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'failed')

    def test_runtime_settings_are_isolated_and_restored(self):
        initial = settings.current()
        barrier = threading.Barrier(2)

        def read(value):
            with settings.runtime_settings(BBOX_REFINE_IOU_THRESHOLD=value):
                barrier.wait(timeout=3)
                return settings.current().BBOX_REFINE_IOU_THRESHOLD

        with ThreadPoolExecutor(max_workers=2) as executor:
            a = executor.submit(read, 0.2)
            b = executor.submit(read, 0.8)
            self.assertEqual((a.result(), b.result()), (0.2, 0.8))
        self.assertEqual(settings.current(), initial)

    def test_interruption_cancels_ui_work_without_waiting_for_graceful_drain(self):
        def interrupt(**kwargs):
            kwargs['collect_queue'].put({'fingerprint': 'pending'})
            raise KeyboardInterrupt()

        thread = mock.Mock()
        thread.is_alive.return_value = False
        with mock.patch.object(auto_search, '_init_device'), \
                mock.patch.object(auto_search, 'init_decider_client'), \
                mock.patch.object(auto_search, 'init_explorer_client'), \
                mock.patch.object(auto_search.threading, 'Thread', return_value=thread), \
                mock.patch.object(auto_search.time, 'sleep') as sleep, \
                mock.patch.object(auto_search, 'explore_dfs', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                auto_search.run(self.args('--enable_ui_semantic_collect', 'on', '--ui_collect_drain_timeout_sec', '1'))
        self.assertFalse(any(call == mock.call(0.2) for call in sleep.call_args_list), 'interrupted collection was drained')
        thread.join.assert_called_once()

    def test_final_evidence_failure_reaches_run_status_and_skips_postprocessing(self):
        from auto_explore.core import dfs

        step = {'action_record': {'type': 'click', 'action_index': 1},
                'react_item': {}, 'post_hierarchy_text': '<detail/>'}
        with mock.patch.object(auto_search, '_init_device'), \
                mock.patch.object(auto_search, 'init_decider_client'), \
                mock.patch.object(auto_search, 'init_explorer_client'), \
                mock.patch.object(auto_search.time, 'sleep'), \
                mock.patch.object(dfs, '_capture_screen', return_value=('image', '<home/>')), \
                mock.patch.object(dfs, 'call_explorer_model', return_value=([{'rank': 1, 'single_step_task': 'open detail'}], None)), \
                mock.patch.object(dfs, 'get_hierarchy_text', return_value='<home/>'), \
                mock.patch.object(dfs, 'get_screenshot'), \
                mock.patch.object(dfs, '_current_screenshot_path', return_value='unused.jpg'), \
                mock.patch.object(dfs, 'compute_fingerprints', return_value=('page', 'structure', '0' * 16)), \
                mock.patch.object(dfs, 'execute_decider_one_step', return_value=step), \
                mock.patch.object(dfs, '_classify_progress', return_value=('strong_progress', {})), \
                mock.patch.object(dfs, 'save_complete_trace', side_effect=ArtifactWriteError('disk full')), \
                mock.patch('auto_explore.cli.postprocess_traces.run', return_value={}) as postprocess:
            with self.assertRaisesRegex(ArtifactWriteError, 'disk full'):
                auto_search.run(self.args('--enable_popup_auto_dismiss', 'off'))
        postprocess.assert_not_called()
        state = json.loads((self.root / 'run' / 'run_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'failed')

    def test_parallel_launcher_leaves_each_child_data_directory_empty(self):
        from auto_explore.cli import parallel_runner

        simulator = parallel_runner.SimulatorConfig('one', 'http://localhost', 'localhost:5555', 'emulator-5554')

        def start(command, **kwargs):
            from pathlib import Path
            directory = Path(command[command.index('--data_dir') + 1])
            self.assertFalse(directory.exists() and any(directory.iterdir()), 'launcher wrote logs into child data')
            return mock.Mock()

        with mock.patch.object(parallel_runner.subprocess, 'Popen', side_effect=start):
            parallel_runner.start_auto_search_processes([simulator], 'Demo', 1, 1, [], self.root / 'parallel')

    def test_postprocessing_can_read_collection_metrics_first(self):
        from pathlib import Path
        observed = []

        def postprocess(args):
            path = Path(args.input_path) / 'metrics.json'
            observed.append(path.exists())
            return {}

        with mock.patch.object(auto_search, '_init_device'), \
                mock.patch.object(auto_search, 'init_decider_client'), \
                mock.patch.object(auto_search, 'init_explorer_client'), \
                mock.patch.object(auto_search.time, 'sleep'), \
                mock.patch.object(auto_search, 'explore_dfs'), \
                mock.patch('auto_explore.cli.postprocess_traces.run', side_effect=postprocess):
            auto_search.run(self.args('--metrics_output_path', str(self.root / 'outside-metrics.json')))
        self.assertEqual(observed, [True])

    def test_unverified_mutations_do_not_execute_another_sibling(self):
        from auto_explore.core import dfs
        from auto_explore.core.decider import InputFailed

        step = {'action_record': {'type': 'click', 'action_index': 1},
                'react_item': {}, 'post_hierarchy_text': '<changed/>'}
        details = dict(similarity=1.0, adaptive_threshold=0.9, stable_text_changed=False,
                       struct_changed=False, dhash_distance=0)
        for index, outcome in enumerate((step, InputFailed('input failed'))):
            with self.subTest(outcome=type(outcome).__name__):
                args = self.args('--enable_popup_auto_dismiss', 'off', '--postprocess_traces', 'off')
                args.data_dir = str(self.root / f'case-{index}')
                with mock.patch.object(auto_search, '_init_device'), \
                        mock.patch.object(auto_search, 'init_decider_client'), \
                        mock.patch.object(auto_search, 'init_explorer_client'), \
                        mock.patch.object(auto_search.time, 'sleep'), \
                        mock.patch.object(dfs, '_capture_screen', return_value=('image', '<home/>')), \
                        mock.patch.object(dfs, 'call_explorer_model', return_value=([
                            {'rank': 1, 'single_step_task': 'open detail'},
                            {'rank': 2, 'single_step_task': 'open other'},
                        ], None)), \
                        mock.patch.object(dfs, 'get_hierarchy_text', return_value='<home/>'), \
                        mock.patch.object(dfs, 'get_screenshot'), \
                        mock.patch.object(dfs, '_current_screenshot_path', return_value='unused.jpg'), \
                        mock.patch.object(dfs, 'compute_fingerprints', return_value=('page', 'structure', '0' * 16)), \
                        mock.patch.object(dfs, '_classify_progress', return_value=('no_progress', details)), \
                        mock.patch.object(dfs, '_states_equivalent', return_value=False), \
                        mock.patch.object(dfs, 'recover_parent', return_value=False) as recover, \
                        mock.patch.object(dfs, 'execute_decider_one_step') as execute:
                    args.breadth = 2
                    if isinstance(outcome, Exception):
                        execute.side_effect = outcome
                    else:
                        execute.return_value = outcome
                    auto_search.run(args)
                self.assertEqual(execute.call_count, 1)
                recover.assert_called_once()
