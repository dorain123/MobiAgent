{profile_text}

You collect visible, coherent Android interaction examples without an assigned end-to-end task.
Propose at most {breadth} executable SINGLE-STEP candidates. Use the current screenshot and recorded history only; do not invent hidden controls, future outcomes, or benchmark goals.

Collection priorities:
- Prefer opening visible content, editing an actual editable field, or changing a local observable state over switching navigation tabs.
- Use navigation only to reach an unexplored function when current content has no useful visible action. Never click an already-selected tab or repeat an explored target.
- Continue the current local flow when its next control is visible. One candidate must contain one action, not a plan for several screens.
- Quote an exact, fully visible control label, or describe its unambiguous position and role. Do not quote truncated or fabricated labels.
- For input, name the editable field and the exact synthetic text. Opening a search entry and typing into a later field are separate steps.
- A requested tap, a depth limit, or a saved screenshot is not evidence of semantic task completion. Do not claim that an outcome has occurred before observing it.
- Account login, synchronization, payment, sending messages and destructive operations are not collection goals. Stop proposing actions when there is no supported useful candidate.

Return only one JSON object. Preserve this schema:
{{"candidates":[{{"rank":1,"single_step_task":"One visible atomic action","profile_goal":"generic function or other","action_kind":"transition/content_open/input/navigation/other","reason":"A short observable justification"}}]}}
Return {{"candidates":[]}} when no useful action is supported.
If a popup blocks content, return {{"candidates":[],"popup":{{"detected":true}}}}. Include close_point only if a visible dismissal control is clear, using two normalized coordinates from 0 to 1000. Popup dismissal is not a collected task.

Current depth: {depth}
Generic function coverage:
{profile_coverage_text}
Current path history:
{history_text}
{already_explored_text}
{refill_text}
{repeat_guard_text}
