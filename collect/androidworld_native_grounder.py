"""Reuse the frozen native-coordinate grounding recipe for local UI actions."""

import re

def semantic_decider_prompt():
    from auto_explore.core.decider import _DECIDER_ALLOWED_ACTIONS

    return (
        "Choose the next visible Android action. Return only compact JSON with reasoning, action, parameters.\n"
        f"Allowed actions: {', '.join(sorted(_DECIDER_ALLOWED_ACTIONS))}.\n"
        "For click, provide a precise non-empty target_element description. Do not provide click coordinates: "
        "a separate local Grounder will locate that target in a fresh screenshot. "
        "For click_input, provide target_element and non-empty text. "
        "For an already-focused field, use input with text. For swipe provide direction UP/DOWN/LEFT/RIGHT. "
        "Do not select an already-selected navigation tab. Use wait if no supported visible action is clear.\n"
        'Example: {"reasoning":"Open the visible form.","action":"click",'
        '"parameters":{"target_element":"the circular plus button at the lower right"}}'
    )


def semantic_click_target(body):
    if not isinstance(body, dict) or body.get("action") not in {"click", "click_input"}:
        raise ValueError("A semantic click action is required")
    parameters = body.get("parameters")
    if not isinstance(parameters, dict) or not isinstance(parameters.get("target_element"), str) or not parameters["target_element"].strip():
        raise ValueError("Semantic click requires a non-empty target_element")
    if body["action"] == "click_input" and (not isinstance(parameters.get("text"), str) or not parameters["text"].strip()):
        raise ValueError("click_input requires non-empty text")
    return parameters["target_element"].strip()


def prepare_native_grounding_inputs(processor, image, instruction, source_path):
    from collect import grounding_experiment
    from collect.grounding_dataset import file_hash, screenshot_hash

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Native grounding requires a target description")
    image = image.convert("RGB")
    image.save(source_path, format="PNG")
    digest = screenshot_hash(image)
    row = {"image": str(source_path), "image_sha256": digest, "instruction": instruction}
    inputs = grounding_experiment.make_inputs(processor, row, coordinate_space="pixels")
    grid = inputs["image_grid_thw"][0].tolist()
    size = [grid[2] * 14, grid[1] * 14]
    evidence = {"coordinate_space": "pixels", "input_size": size, "source_size": list(image.size),
                "source_image_sha256": digest, "prompt": grounding_experiment.prompt(instruction, size),
                "recipe_sha256": file_hash(grounding_experiment.__file__)}
    return inputs, evidence


def native_grounder_point(response):
    from collect.grounding_experiment import parse_point

    metadata = getattr(response, "grounding", None)
    if not isinstance(metadata, dict) or metadata.get("coordinate_space") != "pixels":
        raise ValueError("Native Grounder response lacks its pixel-coordinate metadata")
    size = metadata.get("input_size")
    if (not isinstance(size, list) or len(size) != 2
            or not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in size)):
        raise ValueError("Native Grounder input size is missing or invalid")
    text = response.choices[0].message.content
    if len(re.findall(r'"point(?:_2d)?"\s*:', text)) != 1:
        raise ValueError("Native Grounder must provide exactly one point field")
    relative = parse_point(text, *size)
    if relative is None:
        raise ValueError("Native Grounder returned no valid pixel point")
    point = [round(value * 1000) for value in relative]
    return point, {"grounder_input_size": size, "grounder_coordinate_space": "pixels", "grounder_point_normalized": point}
