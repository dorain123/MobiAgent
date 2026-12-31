"""Public-goal Clock planning and strict AndroidWorld label resolution."""

import json
import re


_CLOCK = "com.google.android.deskclock"
_TAB = _CLOCK + ":id/tab_menu_"
_TIMER = re.compile(
    r"Create a timer with ([0-9]{1,2}) hours, ([0-9]{1,2}) minutes, and ([0-9]{1,2}) seconds\. Do not start the timer\."
)
_STOPWATCH = "Run the stopwatch."
_DIGITS = tuple("0123456789")
TIMER_EXAMPLES = (
    ("Create a timer with 0 hours, 2 minutes, and 5 seconds. Do not start the timer.",
     '["Timer","2","0","5"]', '{"hours":0,"minutes":2,"seconds":5}'),
    ("Create a timer with 13 hours, 7 minutes, and 48 seconds. Do not start the timer.",
     '["Timer","1","3","0","7","4","8"]', '{"hours":13,"minutes":7,"seconds":48}'),
)
_FIELDS = ("hours", "minutes", "seconds")
_SLOT_PROMPT = (
    "Extract the requested duration. Return only one JSON object with exactly three keys: "
    "hours, minutes, seconds. Use integers. Preserve the values stated by the user."
)
_PROMPT = (
    "Return only a JSON array of Clock button labels as strings. "
    "For a timer, first select Timer, then type HHMMSS one digit per button, "
    "padding each field to two digits and omitting leading zeros. Use one zero for zero duration. "
    "Do not start a timer. For a stopwatch, select Stopwatch then Start. No other labels or prose."
)


def _timer_keys(hours: int, minutes: int, seconds: int) -> list[str]:
    digits = f"{hours:02d}{minutes:02d}{seconds:02d}".lstrip("0") or "0"
    return ["Timer", *digits]


def _duration(pairs):
    values = dict(pairs)
    if len(pairs) != 3 or set(values) != set(_FIELDS):
        raise ValueError("Expected three distinct duration fields")
    if any(type(values[k]) is not int or not 0 <= values[k] <= limit
           for k, limit in zip(_FIELDS, (23, 59, 59))):
        raise ValueError("Expected integer Clock fields in range")
    return values


def make_plan(goal: str, mode: str, client=None, *, examples=False, structured=False) -> list[str]:
    """Plan once. Retain wrong but permitted digit sequences for independent evaluation."""
    timer = _TIMER.fullmatch(goal)
    if timer:
        hours, minutes, seconds = map(int, timer.groups())
        if hours > 23 or minutes > 59 or seconds > 59:
            raise ValueError("Timer outside supported duration range")
    elif goal != _STOPWATCH:
        raise ValueError("Unsupported Clock goal")

    if mode == "script":
        if not timer:
            return ["Stopwatch", "Start"]
        return _timer_keys(hours, minutes, seconds)
    if mode != "model" or client is None:
        raise ValueError("Expected script or model with a local chat client")

    slots = structured and timer is not None
    messages = [{"role": "system", "content": _SLOT_PROMPT if slots else _PROMPT}]
    if examples:
        for query, keys, duration in TIMER_EXAMPLES:
            answer = duration if slots else keys
            messages.extend([{"role": "user", "content": query}, {"role": "assistant", "content": answer}])
    messages.append({"role": "user", "content": goal})
    response = client.chat.completions.create(
        model="autosearch-local-qwen3b", temperature=0, max_tokens=96,
        messages=messages,
    )
    if len(response.choices) != 1 or response.choices[0].finish_reason != "stop":
        raise ValueError("Expected a single complete response")
    content = response.choices[0].message.content
    if not isinstance(content, str):
        raise ValueError("Expected JSON text")
    if slots:
        prediction = json.loads(content, object_pairs_hook=_duration)
        if not isinstance(prediction, dict):
            raise ValueError("Expected a duration object")
        return _timer_keys(**prediction)
    plan = json.loads(content)
    if timer:
        if (not isinstance(plan, list) or not 2 <= len(plan) <= 7 or plan[0] != "Timer"
                or any(key not in _DIGITS for key in plan[1:])):
            raise ValueError("Only Timer followed by one to six digit keys is allowed")
    elif plan != ["Stopwatch", "Start"]:
        raise ValueError("Only Stopwatch followed by Start is allowed")
    return plan


def resolve_label(elements: list[dict], label: str) -> tuple[int, int]:
    """Resolve against a fresh Clock observation. Never infer a fallback coordinate."""
    if label not in ("Timer", "Stopwatch", "Start", *_DIGITS):
        raise ValueError("Unsupported Clock label")
    visible = [e for e in elements if e.get("package_name") == _CLOCK and e.get("is_visible") is True]
    if label == "Start" or label in _DIGITS:
        expected = "stopwatch" if label == "Start" else "timer"
        selected = [e["resource_id"] for e in visible if e.get("is_selected") is True
                    and (e.get("resource_id") or "").startswith(_TAB)]
        if selected != [_TAB + expected]:
            raise ValueError("Required Clock tab is not uniquely selected")

    hits = [e for e in visible if e.get("is_enabled") is True and e.get("is_clickable") is True
            and label in (e.get("text"), e.get("content_description"))]
    if len(hits) != 1:
        raise ValueError("Expected one visible enabled clickable Clock control")
    if label in ("Timer", "Stopwatch") and hits[0].get("resource_id") != _TAB + label.lower():
        raise ValueError("Expected a Clock navigation tab")
    box = hits[0].get("bbox_pixels")
    if not isinstance(box, dict) or any(type(box.get(k)) is not int for k in ("x_min", "x_max", "y_min", "y_max")):
        raise ValueError("Missing Clock pixel bounds")
    left, right, top, bottom = box["x_min"], box["x_max"], box["y_min"], box["y_max"]
    if not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("Invalid Clock pixel bounds")
    return (left + right) // 2, (top + bottom) // 2
