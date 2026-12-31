"""Keep raw model provenance separate from UI-assisted point normalization."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from auto_explore.adapters.androidworld import PilotBudget
from collect.androidworld_point_adapter import POINT_CONTRACT
from collect.run_androidworld_collection import budgeted_client


class PointClientTests(unittest.TestCase):
    def fixture(self):
        raw = {"action": "click", "parameters": {"target_element": "Add", "point": [300, 400]}}
        response = SimpleNamespace(id="chatcmpl-local-000001", choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(raw)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock.Mock(return_value=response))))
        device = mock.Mock()
        device.window_size.return_value = (1000, 2000)
        device.dump_hierarchy.return_value = '<hierarchy><node text="Add" clickable="true" enabled="true" bounds="[100,700][500,900]"/></hierarchy>'
        return client, device

    def test_accepted_point_saves_the_actual_tree_and_normalization_evidence(self):
        client, device = self.fixture()
        budget = PilotBudget()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            proxy = budgeted_client(client, budget, folder, "decider", coordinate_contract=POINT_CONTRACT, device=device)
            result = proxy.chat.completions.create(messages=[{"role": "system", "content": "old"}], model="fixture")
            normalized = json.loads(result.choices[0].message.content)
            record = json.loads((folder / "model_call_001.json").read_text(encoding="utf-8"))
            self.assertEqual(normalized["parameters"]["bbox"], [100, 350, 500, 450])
            self.assertEqual(record["point_adapter_status"], "accepted")
            self.assertTrue(record["model_response_received"])
            self.assertTrue((folder / record["point_hierarchy_file"]).is_file())
            self.assertTrue((folder / "normalized/model_call_001.json").is_file())
        device.click.assert_not_called()
        self.assertEqual(budget.model_calls, 1)

    def test_rejected_point_is_distinguished_from_a_model_transport_failure(self):
        client, device = self.fixture()
        device.dump_hierarchy.return_value = "<hierarchy/>"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            proxy = budgeted_client(client, PilotBudget(), folder, "decider", coordinate_contract=POINT_CONTRACT, device=device)
            with self.assertRaises(ValueError):
                proxy.chat.completions.create(messages=[{"role": "system", "content": "old"}], model="fixture")
            record = json.loads((folder / "model_call_001.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["point_adapter_status"], "rejected")
            self.assertTrue(record["model_response_received"])
            self.assertEqual(record["server_request_id"], "chatcmpl-local-000001")
            self.assertFalse((folder / "normalized/model_call_001.json").exists())

    def test_legacy_contract_does_not_reinterpret_two_coordinates(self):
        client, device = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            proxy = budgeted_client(client, PilotBudget(), Path(directory), "decider")
            result = proxy.chat.completions.create(messages=[{"role": "system", "content": "old"}], model="fixture")
            self.assertNotIn("bbox", json.loads(result.choices[0].message.content)["parameters"])
        device.dump_hierarchy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
