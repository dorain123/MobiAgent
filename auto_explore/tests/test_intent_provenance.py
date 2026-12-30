import json
from unittest import TestCase

from test_support import install_test_stubs, make_workspace_tempdir, remove_workspace_tempdir

install_test_stubs()

from auto_explore.core.artifacts import persist_outputs


class IntentProvenanceTests(TestCase):
    def test_pre_action_intents_survive_legacy_action_normalization(self):
        root = make_workspace_tempdir("intent_provenance")
        try:
            actions = [
                {"type": "click", "source_task": "Open the account tab"},
                {"type": "click", "source_task": "Choose account settings"},
                {"type": "done", "status": "success", "source_task": "Synthetic controller stop"},
            ]
            reacts = [{"source_task": item["source_task"]} for item in actions]
            persist_outputs(str(root), "Fixture", actions, reacts)
            payload = json.loads((root / "actions.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["step_intents"], [
                {"action_index": 1, "text": "Open the account tab", "source": "pre_action"},
                {"action_index": 2, "text": "Choose account settings", "source": "pre_action"},
            ])
            self.assertNotIn("source_task", payload["actions"][0])
            self.assertEqual(actions[0]["source_task"], "Open the account tab")
        finally:
            remove_workspace_tempdir(root)
