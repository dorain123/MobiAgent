"""Every Grounder inference must consume budget and retain its own provenance."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from auto_explore.adapters.androidworld import PilotBudget, PilotBudgetExceeded
from collect.androidworld_point_adapter import POINT_CONTRACT
from collect.run_androidworld_collection import budgeted_client


class NativeClientTests(unittest.TestCase):
    def fixture(self, grounder_text='{"point":[30,80]}'):
        def create(**kwargs):
            native = bool(kwargs.get("extra_body", {}).get("grounding"))
            content = grounder_text if native else '{"action":"click","parameters":{"target_element":"Add"}}'
            response = SimpleNamespace(id="chatcmpl-local-000002" if native else "chatcmpl-local-000001",
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))])
            if native:
                response.grounding = {"coordinate_space": "pixels", "input_size": [100, 200]}
            return response
        call = mock.Mock(side_effect=create)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
        device = mock.Mock()
        device.window_size.return_value = (1000, 2000)
        device.dump_hierarchy.return_value = '<hierarchy><node text="Add" clickable="true" enabled="true" bounds="[100,700][500,900]"/></hierarchy>'
        device.screenshot.side_effect = lambda path: Image.new("RGB", (1000, 2000), "white").save(path)
        return client, device, call

    def test_nested_grounder_call_has_a_distinct_index_and_shared_budget(self):
        client, device, api = self.fixture()
        budget = PilotBudget()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            proxy = budgeted_client(client, budget, folder, "decider", coordinate_contract=POINT_CONTRACT,
                                    device=device, native_grounder=True)
            response = proxy.chat.completions.create(messages=[{"role":"system","content":"old"}], model="fixture")
            parent = json.loads((folder / "model_call_001.json").read_text(encoding="utf-8"))
            child = json.loads((folder / "model_call_002.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(response.choices[0].message.content)["parameters"]["bbox"], [100,350,500,450])
            self.assertEqual(parent["grounder_call_index"], 2)
            self.assertEqual(child["parent_call_index"], 1)
            self.assertEqual(child["role"], "grounder")
            self.assertEqual(parent["server_request_id"], "chatcmpl-local-000001")
            self.assertTrue((folder / "normalized/model_call_001.json").exists())
            self.assertFalse((folder / "normalized/model_call_002.json").exists())
        self.assertEqual(budget.model_calls, 2)
        self.assertEqual(api.call_count, 2)
        device.click.assert_not_called()

    def test_grounder_is_not_called_after_the_model_budget_is_exhausted(self):
        client, device, api = self.fixture()
        budget = PilotBudget(model_calls=1)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            proxy = budgeted_client(client, budget, folder, "decider", coordinate_contract=POINT_CONTRACT,
                                    device=device, native_grounder=True)
            with self.assertRaises(PilotBudgetExceeded):
                proxy.chat.completions.create(messages=[{"role":"system","content":"old"}], model="fixture")
            parent = json.loads((folder / "model_call_001.json").read_text(encoding="utf-8"))
            self.assertTrue(parent["model_response_received"])
            self.assertEqual(parent["point_adapter_status"], "budget_exhausted")
            self.assertFalse((folder / "model_call_002.json").exists())
        self.assertEqual(api.call_count, 1)

    def test_invalid_grounder_point_cannot_be_replaced_with_a_default_click(self):
        client, device, api = self.fixture('{"point":[101,80]}')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            proxy = budgeted_client(client, PilotBudget(), folder, "decider", coordinate_contract=POINT_CONTRACT,
                                    device=device, native_grounder=True)
            with self.assertRaises(ValueError):
                proxy.chat.completions.create(messages=[{"role":"system","content":"old"}], model="fixture")
            self.assertFalse((folder / "normalized/model_call_001.json").exists())
        self.assertEqual(api.call_count, 2)
        device.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
