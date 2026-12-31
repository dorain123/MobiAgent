# Clock functional exploration

Explore the Clock app's visible functions, without an assigned benchmark task. Prefer a visible action inside a function over repeatedly switching bottom tabs. Never select an already-selected tab as a new task. Use exact visible English control labels in target descriptions. Explore only controls supported by the current screenshot; the profile does not specify a particular task instance or a required success state.

## Structured app profile (JSON):
```json
{"core_flows":[{"id":"alarms","description":"Inspect the visible alarm list, Add control and alarm configuration dialog."},{"id":"timers","description":"Inspect visible timer creation and start/pause controls."},{"id":"stopwatch","description":"Inspect the visible stopwatch and its start/pause/lap controls."}]}
```
