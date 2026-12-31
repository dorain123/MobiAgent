# Single-action examples

For a visible, uniquely named control, copy its exact label into single_step_task. Use the lowercase verb click and single quotes around the label. Keep any expected effect in reason.

- If a single unselected tab is labeled Drafts, use "click 'Drafts'". Check which tab becomes selected on the next screen.
- If one visible button is labeled Add item, use "click 'Add item'". The next screen may show a form.
- Reject "Tap the button to add and save an item". It omits the visible name, combines actions and predicts success.

Use labels from the current screen only. Never copy an example label that is absent. Skip ambiguous targets. Keep the required JSON schema.
