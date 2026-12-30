import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from unittest import TestCase, mock

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.core import artifacts


class ArtifactCompletionTests(TestCase):
    def test_copy_waits_for_step_evidence_and_renumbers_it(self):
        root = make_workspace_tempdir('artifact_completion')
        started, release = threading.Event(), threading.Event()
        try:
            step = root / 'steps' / 'step_0007'
            step.mkdir(parents=True)
            (step / '7.jpg').write_bytes(b'image')

            def delayed_write():
                started.set()
                self.assertTrue(release.wait(3))
                (step / '7.xml').write_text('<hierarchy/>', encoding='utf-8')

            pending = artifacts.submit_artifact_task(delayed_write)
            self.assertTrue(started.wait(1))
            destination = root / 'paths' / 'path_0001'
            with ThreadPoolExecutor(max_workers=1) as executor:
                copy = executor.submit(artifacts.copy_step_artifacts_to_path, str(root / 'steps'), str(destination), [7])
                try:
                    # A blocked writer is not a completed trajectory.
                    with self.assertRaises(TimeoutError):
                        copy.result(timeout=0.05)
                finally:
                    release.set()
                pending.result(timeout=3)
                copy.result(timeout=3)
            self.assertEqual((destination / '1.xml').read_text(encoding='utf-8'), '<hierarchy/>')
        finally:
            release.set()
            artifacts.flush_artifact_tasks(timeout=3)
            remove_workspace_tempdir(root)

    def test_failed_background_write_is_reported_even_after_it_finishes(self):
        def fail():
            raise OSError('disk full')

        future = artifacts.submit_artifact_task(fail)
        with self.assertRaisesRegex(OSError, 'disk full'):
            future.result(timeout=3)
        with self.assertRaisesRegex(OSError, 'disk full'):
            artifacts.flush_artifact_tasks(timeout=3)

    def test_missing_step_is_not_silently_accepted(self):
        root = make_workspace_tempdir('missing_step')
        try:
            with self.assertRaises(FileNotFoundError):
                artifacts.copy_step_artifacts_to_path(str(root / 'steps'), str(root / 'path'), [1])
        finally:
            remove_workspace_tempdir(root)

    def test_required_json_write_failure_propagates(self):
        with mock.patch.object(artifacts, 'persist_outputs', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                artifacts._persist_outputs_safe('unused', 'Demo', [], [])

    def test_discard_finishes_its_writers_before_reusing_step_id(self):
        from auto_explore.core.dfs import _discard_uncommitted_step

        root = make_workspace_tempdir('discard_step')
        release = threading.Event()
        try:
            step = root / 'steps' / 'step_0001'
            step.mkdir(parents=True)

            def write_old_state():
                self.assertTrue(release.wait(3))
                (step / '1.xml').write_text('<old/>', encoding='utf-8')

            pending = artifacts.submit_artifact_task(write_old_state, artifact_dir=str(step))
            counter = [1]
            with ThreadPoolExecutor(max_workers=1) as executor:
                discarded = executor.submit(_discard_uncommitted_step, str(step), counter)
                try:
                    with self.assertRaises(TimeoutError):
                        discarded.result(timeout=0.05)
                finally:
                    release.set()
                discarded.result(timeout=3)
            step.mkdir()
            (step / '1.xml').write_text('<new/>', encoding='utf-8')
            pending.result(timeout=3)
            self.assertEqual(counter, [0])
            self.assertEqual((step / '1.xml').read_text(encoding='utf-8'), '<new/>')
        finally:
            release.set()
            artifacts.flush_artifact_tasks(timeout=3)
            remove_workspace_tempdir(root)
