import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.core import ui_collect


class WorkerLifecycleTests(TestCase):
    def test_interrupted_parallel_wait_stops_all_collectors(self):
        from auto_explore.cli import parallel_runner

        first, second = mock.Mock(), mock.Mock()
        first.wait.side_effect = [KeyboardInterrupt(), 0]
        first.poll.return_value = None
        second.poll.return_value = None
        with self.assertRaises(KeyboardInterrupt):
            parallel_runner.wait_for_processes([(mock.Mock(), first), (mock.Mock(), second)])
        first.terminate.assert_called_once()
        second.terminate.assert_called_once()

    def test_parallel_start_failure_stops_collectors_already_started(self):
        from auto_explore.cli import parallel_runner

        root = make_workspace_tempdir('parallel_start_failure')
        child = mock.Mock()
        child.poll.return_value = None
        simulators = [parallel_runner.SimulatorConfig(name, 'http://localhost', 'localhost:5555', 'device')
                      for name in ('one', 'two')]
        try:
            with mock.patch.object(parallel_runner.subprocess, 'Popen', side_effect=[child, OSError('spawn failed')]):
                with self.assertRaisesRegex(OSError, 'spawn failed'):
                    parallel_runner.start_auto_search_processes(simulators, 'Demo', 1, 1, [], root)
            child.terminate.assert_called_once()
        finally:
            remove_workspace_tempdir(root)

    def test_timeout_terminates_real_child(self):
        started = time.monotonic()
        status, error = ui_collect._run_collect_process(
            [sys.executable, '-c', 'import time; time.sleep(30)'], threading.Event(), 0.2)
        self.assertEqual(status, 'failed')
        self.assertIn('timeout', error)
        self.assertLess(time.monotonic() - started, 5)

    def test_shutdown_terminates_running_child(self):
        root = make_workspace_tempdir('worker_shutdown')
        event = threading.Event()
        try:
            marker = root / 'started'
            code = 'import pathlib,time; pathlib.Path(' + repr(str(marker)) + ').touch(); time.sleep(30)'
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(ui_collect._run_collect_process,
                                         [sys.executable, '-c', code], event, 20)
                try:
                    deadline = time.monotonic() + 3
                    while not marker.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(marker.exists())
                finally:
                    event.set()
                status, _ = future.result(timeout=5)
            self.assertEqual(status, 'cancelled')
        finally:
            event.set()
            remove_workspace_tempdir(root)

    def test_cancelled_queue_task_does_not_start_a_child(self):
        event = threading.Event()
        event.set()
        with mock.patch.object(ui_collect.subprocess, 'Popen') as start:
            self.assertEqual(ui_collect._run_collect_process(['unused'], event, 1)[0], 'cancelled')
        start.assert_not_called()
