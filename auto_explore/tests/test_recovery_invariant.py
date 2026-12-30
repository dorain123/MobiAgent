from types import SimpleNamespace
from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.core import fingerprints


class RecoveryInvariantTests(TestCase):
    def test_changed_selected_tab_cannot_be_accepted_as_parent(self):
        def hierarchy(selected):
            return '<hierarchy>' + ''.join(
                f'<node text="{label}" resource-id="demo:id/tab_{label}" selected="{str(label == selected).lower()}"/>'
                for label in ('Home', 'Search', 'Profile')) + '</hierarchy>'

        with mock.patch.object(fingerprints, 'compute_fingerprints', return_value=('', 'same-structure', '0' * 16)):
            self.assertFalse(fingerprints._relaxed_verify(
                hierarchy('Home'), 'same-structure', '0' * 16, hierarchy('Search'), 'unused.jpg'))

    def test_shared_labels_alone_cannot_override_conflicting_evidence(self):
        hierarchy = '<hierarchy><node text="Home" resource-id="demo:id/tab_home"/></hierarchy>'
        with mock.patch.object(fingerprints, 'compute_fingerprints', return_value=('', 'different', 'f' * 16)):
            self.assertFalse(fingerprints._relaxed_verify(hierarchy, 'original', '0' * 16, hierarchy, 'unused.jpg'))

    def test_container_tabs_with_reused_ids_are_distinguished_by_position(self):
        def screen(selected):
            return '<hierarchy>' + ''.join(
                f'<node resource-id="app:id/tab" selected="{str(index == selected).lower()}" bounds="[{index*100},0][{index*100+90},50]">'
                f'<node text="{label}"/></node>' for index, label in enumerate(('Home', 'Search', 'Profile'))) + '</hierarchy>'
        with mock.patch.object(fingerprints, 'compute_fingerprints', return_value=('', 'same', '0' * 16)):
            self.assertFalse(fingerprints._relaxed_verify(screen(0), 'same', '0' * 16, screen(1), 'unused.jpg'))

    def test_missing_hierarchies_are_not_equivalent_even_if_fingerprints_match(self):
        from auto_explore.core.dfs import _states_equivalent

        self.assertFalse(_states_equivalent('', '', '0' * 16, '', '', 'f' * 16))

    def test_root_replay_requires_parent_verification_even_when_app_is_foreground(self):
        from auto_explore.core import recovery

        runtime = SimpleNamespace(features=SimpleNamespace(triple_verify=True, replay_recovery=True, concurrent_fingerprint=False),
                                  metrics=mock.Mock())
        with mock.patch.object(recovery, 'semantic_backtrack_action'), \
                mock.patch.object(recovery, 'get_hierarchy_text', return_value='<wrong/>'), \
                mock.patch.object(recovery, 'get_screenshot'), \
                mock.patch.object(recovery, 'get_current_screenshot_path', return_value='unused.jpg'), \
                mock.patch.object(recovery, '_is_app_in_foreground', return_value=True), \
                mock.patch.object(recovery, '_relaxed_verify', return_value=False) as verify, \
                mock.patch.object(recovery, '_safe_start_app', return_value=True), \
                mock.patch.object(recovery.time, 'sleep'):
            self.assertFalse(recovery.recover_parent(
                device=mock.Mock(), device_type='Android', app_name='Demo', action_record={'type': 'click'},
                parent_actions=[], parent_hierarchy='<parent/>', parent_struct_fp='parent', parent_dhash='0' * 16,
                runtime=runtime))
        self.assertGreaterEqual(verify.call_count, 3)
