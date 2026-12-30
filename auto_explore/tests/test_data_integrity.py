from unittest import TestCase, mock

from test_support import install_test_stubs

install_test_stubs()

from auto_explore.cli.postprocess_traces import _call_postprocess_model
from auto_explore.eval.judge import _normalize_judge_payload


class DataIntegrityTests(TestCase):
    def test_unconfigured_postprocessor_does_not_invent_accepted_prefixes(self):
        with self.assertRaisesRegex(ValueError, 'model'):
            _call_postprocess_model(client=None, model='', actions_payload={'actions': [{'type': 'click'}, {'type': 'click'}]}, reacts=[])

    def test_failed_postprocessor_does_not_fall_back_to_success_labels(self):
        client = mock.Mock()
        client.chat.completions.create.side_effect = RuntimeError('service unavailable')
        with self.assertRaisesRegex(RuntimeError, 'postprocess'):
            _call_postprocess_model(client=client, model='model', actions_payload={'actions': []}, reacts=[])

    def test_missing_judge_scores_are_an_error_instead_of_low_quality_data(self):
        with self.assertRaisesRegex(ValueError, 'required'):
            _normalize_judge_payload({'summary': 'no scores'}, judge_mode='path_multimodal')
