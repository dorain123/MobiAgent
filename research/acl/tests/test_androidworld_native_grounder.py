"""Preserve the tested native-pixel recipe and reject guessed coordinate scales."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from collect.androidworld_native_grounder import native_grounder_point, prepare_native_grounding_inputs, semantic_click_target
from collect.grounding_experiment import prompt


class NativeGrounderTests(unittest.TestCase):
    def response(self, text='{"point":[30,80]}', metadata=None):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               grounding={"coordinate_space": "pixels", "input_size": [100, 200]} if metadata is None else metadata)

    def test_native_pixel_point_uses_declared_model_input_size(self):
        point, evidence = native_grounder_point(self.response())
        self.assertEqual(point, [300, 400])
        self.assertEqual(evidence["grounder_input_size"], [100, 200])

    def test_missing_scale_or_out_of_range_points_cannot_be_repaired(self):
        for response in [self.response(metadata={}), self.response('{"point":[101,80]}'), self.response('{"point":[true,80]}'), self.response('no point')]:
            with self.subTest(response=response), self.assertRaises(ValueError):
                native_grounder_point(response)

    def test_semantic_click_requires_model_target_not_a_posthoc_label(self):
        with self.assertRaises(ValueError):
            semantic_click_target({"action": "click", "parameters": {"point": [300, 400]}})
        self.assertEqual(semantic_click_target({"action": "click", "parameters": {"target_element": "Add"}}), "Add")

    def test_conflicting_point_fields_are_not_silently_averaged_or_selected(self):
        with self.assertRaises(ValueError):
            native_grounder_point(self.response('{"point":[30,80],"point_2d":[80,30]}'))

    def test_preparation_delegates_to_the_frozen_native_recipe(self):
        image = Image.new("RGB", (1000, 2000), "white")
        inputs = {"image_grid_thw": np.array([[1, 58, 26]])}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            with mock.patch("collect.grounding_experiment.make_inputs", return_value=inputs) as prepare:
                actual, evidence = prepare_native_grounding_inputs(object(), image, "Add", source)
            self.assertTrue(source.is_file())
            self.assertIs(actual, inputs)
            self.assertEqual(prepare.call_args.kwargs, {"coordinate_space": "pixels"})
            self.assertEqual(prepare.call_args.args[1]["instruction"], "Add")
            self.assertEqual(evidence["input_size"], [364, 812])
            self.assertEqual(evidence["prompt"], prompt("Add", [364, 812]))


if __name__ == "__main__":
    unittest.main()
