"""Optional pre-execution checks for AndroidWorld device actions."""

import re
import xml.etree.ElementTree as ET


def check_ui_action(hierarchy_xml: str, action: dict) -> tuple[bool, str]:
    """Return permission and reason. Permission includes abstention, not semantic validation."""
    try:
        root = ET.fromstring(hierarchy_xml)
    except ET.ParseError as error:
        raise ValueError("Malformed UIAutomator hierarchy") from error
    if root.tag != "hierarchy" or root.find("node") is None:
        raise ValueError("Expected a nonempty UIAutomator hierarchy")

    if action.get("action_type") != "click":
        return True, "not_device_click"
    x, y = action.get("x"), action.get("y")
    if type(x) is not int or type(y) is not int or min(x, y) < 0:
        return True, "missing_pixel_coordinates"

    selected_hits = 0
    for node in root.iter("node"):
        if node.get("visible-to-user") == "false" or node.get("displayed") == "false":
            continue
        interactive = (node.get("clickable") == "true" or node.get("editable") == "true"
                       or node.get("long-clickable") == "true" or node.get("class", "").endswith("EditText"))
        selected_tab = (node.get("selected") == "true" and node.get("clickable") == "false"
                        and node.get("enabled") == "true" and any(
                            child.get("resource-id", "").endswith(":id/navigation_bar_item_icon_container")
                            for child in node.findall("node")
                        ))
        if not interactive and not selected_tab:
            continue
        match = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", node.get("bounds", ""))
        if not match:
            return True, "unknown_control_bounds"
        left, top, right, bottom = map(int, match.groups())
        if left <= x < right and top <= y < bottom:
            if interactive:
                return True, "interactive_control_at_point"
            selected_hits += 1

    if selected_hits == 1:
        return False, "already_selected_navigation"
    return True, "no_unique_selected_navigation"
