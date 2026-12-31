"""Ground explicitly requested click points in observed UI component bounds."""

import hashlib
import re
import xml.etree.ElementTree as ET

POINT_CONTRACT = "normalized_point2_with_observed_ui_bounds_v1"


def point_decider_prompt():
    from auto_explore.core.decider import _DECIDER_ALLOWED_ACTIONS

    return (
        "Execute one visible Android step. Return only one compact JSON object with reasoning, action, parameters.\n"
        f"Allowed actions: {', '.join(sorted(_DECIDER_ALLOWED_ACTIONS))}.\n"
        "For click and click_input, prefer point:[x,y], TWO integers with 0 <= x,y < 1000, normalized to the screenshot. "
        "Use exactly one coordinate key. In this POINT interface, coordinate, bbox and bbox_2d with TWO integers are point aliases. "
        "An explicit FOUR-integer bbox [left,top,right,bottom] is also accepted, but a point is preferred.\n"
        "A point must touch a visible interactive control. Include target_element. click_input requires both point and non-empty text. "
        "Use input with non-empty text when a text field is already focused; input needs no click coordinates. "
        "For swipe use direction UP/DOWN/LEFT/RIGHT, optionally start_coords and end_coords. "
        "Use wait when no supported visible action is clear. Never invent controls or missing coordinates.\n"
        'Example: {"reasoning":"Select the visible control.","action":"click",'
        '"parameters":{"target_element":"Add","point":[300,400]}}'
    )


def canonicalize_point_action(response, hierarchy_xml, image_size):
    from auto_explore.core.decider import sanitize_decider_response

    if not isinstance(response, dict) or not isinstance(response.get("parameters"), dict):
        raise ValueError("Action and parameters must be JSON objects")
    if response.get("action") not in {"click", "click_input"}:
        return sanitize_decider_response(response), {"resolution_kind": "no_click_point_required"}
    parameters = dict(response["parameters"])
    keys = [key for key in ["point", "coordinate", "bbox_2d", "bbox"] if key in parameters]
    if len(keys) != 1:
        raise ValueError("Exactly one coordinate representation is required")
    key = keys[0]
    value = parameters[key]
    if not isinstance(value, list) or not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise ValueError("Coordinates must be a list of integers")
    if key in {"bbox", "bbox_2d"} and len(value) == 4:
        left, top, right, bottom = value
        if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
            raise ValueError("Explicit model box is outside the normalized image")
        parameters["bbox"] = list(value)
        result = sanitize_decider_response({**response, "parameters": parameters})
        return result, {"resolution_kind": "explicit_model_bbox4", "coordinate_key": key}
    if len(value) != 2 or not all(0 <= item < 1000 for item in value):
        raise ValueError("A normalized click point requires two integers in [0,1000)")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    x, y = round(value[0] * width / 1000), round(value[1] * height / 1000)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Point conversion falls outside the image")
    root = ET.fromstring(hierarchy_xml)
    if root.tag != "hierarchy":
        raise ValueError("A fresh UIAutomator hierarchy is required")
    boxes = {}
    for node in root.iter("node"):
        if (node.get("enabled", "true") != "true" or node.get("visible-to-user", "true") != "true"
                or node.get("displayed", "true") != "true"):
            continue
        editable = node.get("editable") == "true" or node.get("class", "").endswith("EditText")
        if node.get("clickable") != "true" and not editable:
            continue
        match = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", node.get("bounds", ""))
        if not match:
            continue
        box = tuple(map(int, match.groups()))
        left, top, right, bottom = box
        if not (0 <= left <= x < right <= width and 0 <= top <= y < bottom <= height):
            continue
        boxes.setdefault(box, set()).add(node.get("resource-id", ""))
    if not boxes:
        raise ValueError("Point does not touch an eligible observed control")
    chosen = min(boxes, key=lambda box: ((box[2] - box[0]) * (box[3] - box[1]), box))
    if any(not (box[0] <= chosen[0] and box[1] <= chosen[1] and box[2] >= chosen[2] and box[3] >= chosen[3]) for box in boxes):
        raise ValueError("Point overlaps ambiguous non-nested controls")
    left, top, right, bottom = chosen
    bbox = [round(left / width * 1000), round(top / height * 1000), round(right / width * 1000), round(bottom / height * 1000)]
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ValueError("Observed control is too small for the normalized box format")
    parameters["bbox"] = bbox
    result = sanitize_decider_response({**response, "parameters": parameters})
    evidence = {"resolution_kind": "point_to_observed_ui_bounds", "coordinate_key": key, "model_point": list(value),
                "point_pixels": [x, y], "image_size": list(image_size), "observed_bounds_pixels": list(chosen),
                "ui_resource_ids": sorted(boxes[chosen]), "eligible_distinct_boxes": len(boxes),
                "hierarchy_sha256": hashlib.sha256(hierarchy_xml.encode("utf-8")).hexdigest()}
    return result, evidence
