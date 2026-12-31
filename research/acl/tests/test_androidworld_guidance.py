"""Collection guidance must be reproducible and leave baseline prompts isolated."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from auto_explore.core import prompting
from collect.run_androidworld_collection import collect_episode, prepare


FIELDS = ('profile_text', 'breadth', 'already_explored_text', 'refill_text', 'depth',
          'profile_coverage_text', 'history_text', 'repeat_guard_text')
TEMPLATE = 'GUIDANCE_ONLY\n' + '\n'.join('{' + field + '}' for field in FIELDS)


class GuidanceTests(unittest.TestCase):
    def test_frontier_evidence_is_opt_in_without_changing_the_policy(self):
        from collect.run_androidworld_collection import frozen_explorer_template
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare(root / 'old.json')
            prepare(root / 'new.json', record_frontiers=True)
            old = json.loads((root / 'old.json').read_bytes())
            new = json.loads((root / 'new.json').read_bytes())
        self.assertIs(new.pop('record_frontiers'), True)
        self.assertEqual(old, new)
        with self.assertRaises(ValueError):
            frozen_explorer_template({**old, 'record_frontiers': "false"})

    def render(self):
        return prompting.build_explorer_prompt(1, 2, '', [{'source_task': 'Open form', 'type': 'click'}])

    def test_template_scope_restores_baseline_even_after_a_failed_collection(self):
        baseline = self.render()
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            with prompting.explorer_prompt_template(TEMPLATE):
                self.assertIn('GUIDANCE_ONLY', self.render())
                self.assertIn('Open form', self.render())
                raise RuntimeError('fixture failure')
        self.assertEqual(self.render(), baseline)

    def test_template_cannot_discard_history_or_use_unsupported_format_fields(self):
        for template in [TEMPLATE.replace('{history_text}', ''), TEMPLATE + '{unknown}', '', TEMPLATE + '{depth.real}']:
            with self.subTest(template=template), self.assertRaises(ValueError):
                with prompting.explorer_prompt_template(template):
                    self.render()

    def test_manifest_freezes_template_without_changing_instances_or_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'guidance.md'
            source.write_text(TEMPLATE, encoding='utf-8')
            prepare(root / 'baseline.json')
            prepare(root / 'guided.json', explorer_prompt=source)
            baseline = json.loads((root / 'baseline.json').read_text(encoding='utf-8'))
            guided = json.loads((root / 'guided.json').read_text(encoding='utf-8'))
            source.write_text('CHANGED_AFTER_FREEZE', encoding='utf-8')
        self.assertEqual(guided['episodes'], baseline['episodes'])
        self.assertEqual(guided['budget'], baseline['budget'])
        self.assertEqual(guided['explorer_prompt_template'], TEMPLATE)
        self.assertEqual(guided['explorer_prompt_sha256'], hashlib.sha256(TEMPLATE.encode()).hexdigest())

    def test_frozen_guidance_reaches_dfs_without_hidden_task_leakage(self):
        task = mock.Mock()
        task.is_successful.side_effect = [0.0, 0.0]
        device = mock.Mock(action_count=0)
        device._observe.return_value = {"fixture": True}
        episode = {'episode_id': 'fixture', 'task': 'FixtureTask', 'app': 'contacts', 'seed': 42,
                   'parameters': {'name': 'SEALED_NAME'}, 'hidden_task_goal': 'SEALED_GOAL'}
        configuration = {'mode': 'free_exploration', 'model': 'fixture', 'app_profiles': {'contacts': 'GENERIC_PROFILE'},
                         'budget': {'depth': 2, 'breadth': 2, 'seconds': 240, 'model_calls': 16, 'physical_actions': 16},
                         'explorer_prompt_template': TEMPLATE,
                         'explorer_prompt_sha256': hashlib.sha256(TEMPLATE.encode()).hexdigest()}
        captured = []
        def explore(**kwargs):
            captured.append(prompting.build_explorer_prompt(1, 2, '', [], app_profile=kwargs['app_profile_content']))
        baseline = self.render()
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch('collect.run_androidworld_collection.task_types', return_value={'FixtureTask': lambda params: task}), mock.patch('collect.androidworld_compat.launch_pilot_app'), mock.patch('android_world.env.adb_utils.issue_generic_request'), mock.patch('auto_explore.adapters.androidworld.AndroidWorldDevice', return_value=device), mock.patch('auto_explore.core.dfs.explore_dfs', side_effect=explore):
                record = collect_episode(SimpleNamespace(controller=object()), episode, Path(directory) / 'fixture', object(), Path(directory), configuration)
        self.assertEqual(record['status'], 'collector_returned')
        self.assertIn('GUIDANCE_ONLY', captured[0])
        self.assertIn('GENERIC_PROFILE', captured[0])
        self.assertNotIn('SEALED_NAME', captured[0])
        self.assertNotIn('SEALED_GOAL', captured[0])
        self.assertEqual(self.render(), baseline)

    def test_tampered_guidance_fails_before_task_initialization(self):
        configuration = {'explorer_prompt_template': TEMPLATE, 'explorer_prompt_sha256': 'incorrect'}
        with tempfile.TemporaryDirectory() as directory, mock.patch('collect.run_androidworld_collection.task_types') as registry:
            with self.assertRaises(ValueError):
                collect_episode(None, {}, Path(directory) / 'fixture', None, Path(directory), configuration)
        registry.assert_not_called()

    def test_revision_six_cannot_silently_fall_back_when_its_template_is_lost(self):
        from collect.run_androidworld_collection import frozen_explorer_template
        with self.assertRaises(ValueError):
            frozen_explorer_template({'protocol_revision': 6})

    def test_rule_protocol_cannot_silently_disable_its_intervention(self):
        from collect.run_androidworld_collection import frozen_explorer_template
        for config in [
            {'protocol_revision': 7, 'explorer_prompt_required': False},
            {'protocol_revision': 7, 'explorer_prompt_required': False, 'ui_rules': False},
            {'protocol_revision': 7, 'explorer_prompt_required': False, 'ui_rules': True,
             'explorer_prompt_template': TEMPLATE, 'explorer_prompt_sha256': hashlib.sha256(TEMPLATE.encode()).hexdigest()},
            {'protocol_revision': 2, 'ui_rules': True},
        ]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                frozen_explorer_template(config)

    def test_example_source_identity_must_match_the_executed_example_text(self):
        from collect.run_androidworld_collection import frozen_explorer_template
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'template.md').write_text(TEMPLATE, encoding='utf-8')
            (root / 'examples.md').write_text('A designed example', encoding='utf-8')
            prepare(root / 'manifest.json', explorer_prompt=root / 'template.md', collection_examples=root / 'examples.md')
            data = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        data['collection_examples_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            frozen_explorer_template(data)

    def test_new_parameter_seeds_are_explicit_and_keep_task_counts_and_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare(root / 'old.json')
            prepare(root / 'new.json', seed_start=20270110)
            old = json.loads((root / 'old.json').read_text(encoding='utf-8'))
            new = json.loads((root / 'new.json').read_text(encoding='utf-8'))
        self.assertEqual([r['task'] for r in old['episodes']], [r['task'] for r in new['episodes']])
        self.assertEqual(new['episodes'][0]['seed'], 20270111)
        self.assertNotEqual({k: v for k, v in old['episodes'][0]['parameters'].items() if k != 'seed'},
                            {k: v for k, v in new['episodes'][0]['parameters'].items() if k != 'seed'})
        self.assertEqual(old['budget'], new['budget'])

    def test_examples_are_frozen_as_literal_text_without_becoming_format_fields(self):
        example = 'Designed example: {"visible": "Demo button"}'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'template.md').write_text(TEMPLATE, encoding='utf-8')
            (root / 'examples.md').write_text(example, encoding='utf-8')
            prepare(root / 'manifest.json', explorer_prompt=root / 'template.md', collection_examples=root / 'examples.md')
            data = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        with prompting.explorer_prompt_template(data['explorer_prompt_template']):
            self.assertIn(example, self.render())
        self.assertEqual(data['collection_examples_sha256'], hashlib.sha256(example.encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
