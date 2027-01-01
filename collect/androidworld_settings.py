"""Read-only Settings navigation for English API 33. No device access."""

import json
import re
import xml.etree.ElementTree as ET


PACKAGE = "com.android.settings"
SECTIONS = ("Apps", "Notifications", "Battery", "Storage", "Sound & vibration", "Display")
GOALS = {section: f"Open the {section} section in Settings. Do not change any settings."
         for section in SECTIONS}
# Development hypotheses: calibrate against the target image before freezing trials.
_MARKERS = {
    "Apps": ("Recently opened apps", "Default apps"),
    "Notifications": ("App settings", "Notification history"),
    "Battery": ("Battery usage", "Battery Saver"),
    "Storage": ("Free up space", "Documents & other"),
    "Sound & vibration": ("Media volume", "Call volume"),
    "Display": ("Brightness level", "Adaptive brightness"),
}


def _parse(xml):
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise ValueError("Malformed Settings hierarchy") from error
    if root.tag != "hierarchy" or root.find("node") is None:
        raise ValueError("Nonempty UIAutomator hierarchy required")
    return root


def _bounds(node):
    match = re.fullmatch(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", node.get("bounds", ""))
    if match:
        left, top, right, bottom = map(int, match.groups())
        if left < right and top < bottom:
            return left, top, right, bottom
    return None


def _visible(node):
    return node.get("visible-to-user") != "false" and node.get("displayed") != "false"


def _toggle(node):
    return (node.get("checkable") == "true" or "switch" in node.get("resource-id", "").lower()
            or node.get("class", "").endswith(("Switch", "SwitchCompat", "CheckBox", "RadioButton",
                                              "ToggleButton", "SeekBar", "EditText")))


def _entries(xml):
    root = _parse(xml)
    parent = {child: node for node in root.iter() for child in node}
    nodes = [n for n in root.iter("node") if _visible(n)]
    titles = [n for n in nodes if n.get("package") == PACKAGE and n.get("text") in SECTIONS
              and n.get("resource-id") in ("android:id/title", PACKAGE + ":id/title",
                                           PACKAGE + ":id/homepage_title")]
    entries = {}
    for section in SECTIONS:
        matches = [n for n in titles if n.get("text") == section]
        if len(matches) != 1:
            continue
        title = row = matches[0]
        while row is not root and row.get("clickable") != "true":
            row = parent[row]
        if (row is root or row.get("package") != PACKAGE or not _visible(row)
                or row.get("enabled") != "true" or title.get("enabled") != "true"
                or row.get("selected") == "true" or any(_toggle(n) for n in row.iter())
                or sum(n in titles for n in row.iter()) != 1):
            continue
        box = _bounds(title)
        if box is None:
            continue
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        hits = []
        for node in nodes:
            if node.get("clickable") != "true" and not _toggle(node):
                continue
            rect = _bounds(node)
            if rect is None or (rect[0] <= x < rect[2] and rect[1] <= y < rect[3]):
                hits.append(node)
        if hits == [row] and _bounds(row):
            entries[section] = (x, y)
    # A lone matching preference on a detail page cannot establish the home screen.
    return entries if len(entries) >= 2 else {}


def visible_sections(xml: str) -> list[str]:
    return list(_entries(xml))


def needs_home_scroll(xml: str) -> bool:
    """Recognize the unscrolled API 33 home viewport independently of the requested goal."""
    if visible_sections(xml) != list(SECTIONS[:5]):
        return False
    containers = [n for n in _parse(xml).iter("node") if _visible(n) and n.get("package") == PACKAGE
                  and n.get("resource-id") == PACKAGE + ":id/main_content_scrollable_container"
                  and n.get("scrollable") == "true" and _bounds(n) == (0, 770, 1080, 2400)]
    return len(containers) == 1


def resolve_label(xml: str, label: str) -> tuple[int, int]:
    entries = _entries(xml)
    if label not in entries:
        raise ValueError("No unique safe Settings row")
    return entries[label]


def _slot(pairs):
    if len(pairs) != 1 or pairs[0][0] != "section" or not isinstance(pairs[0][1], str):
        raise ValueError("Expected a single string section")
    return dict(pairs)


def make_plan(goal: str, mode: str, client=None, *, visible) -> list[str]:
    if (goal not in GOALS.values() or len(visible) < 2 or len(set(visible)) != len(visible)
            or any(label not in SECTIONS for label in visible)):
        raise ValueError("Expected a supported public goal and distinct visible sections")
    if mode == "script":
        label = next(name for name in SECTIONS if GOALS[name] == goal)
    elif mode == "model" and client is not None:
        prompt = ("Extract the requested Settings section. Return only a JSON object with exactly "
                  "one key called section and a string value copied from this list: " + json.dumps(list(visible)))
        response = client.chat.completions.create(
            model="autosearch-local-qwen3b", temperature=0, max_tokens=96,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": goal}],
        )
        if len(response.choices) != 1 or response.choices[0].finish_reason != "stop":
            raise ValueError("Expected one complete response")
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("Expected JSON text")
        prediction = json.loads(content, object_pairs_hook=_slot)
        if not isinstance(prediction, dict):
            raise ValueError("Expected a section object")
        label = prediction["section"]
    else:
        raise ValueError("Expected script or model with a local chat client")
    if label not in visible:
        raise ValueError("Section unavailable")
    return [label]


def page_matches(xml: str, section: str) -> bool:
    if section not in SECTIONS:
        raise ValueError("Unknown section")
    visible = [node for node in _parse(xml).iter("node")
               if node.get("package") == PACKAGE and _visible(node) and _bounds(node)]
    titles = [node.get("content-desc") for node in visible
              if node.get("resource-id") == PACKAGE + ":id/collapsing_toolbar"]
    texts = {node.get("text", "") for node in visible}
    return titles == [section] and all(marker in texts for marker in _MARKERS[section])


def assess(section: str, initial: str, after_one: str, after_two: str, reset: str) -> dict:
    frames = dict(initial=initial, after_one=after_one, after_two=after_two, reset=reset)
    result = {name: page_matches(xml, section) for name, xml in frames.items()}
    result["success"] = (not result["initial"] and result["after_one"] and result["after_two"]
                         and not result["reset"] and section in visible_sections(initial)
                         and section in visible_sections(reset))
    return result
