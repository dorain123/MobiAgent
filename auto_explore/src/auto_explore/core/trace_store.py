"""Publish a path only after its required evidence and metadata are complete."""

import os
import tempfile
from contextlib import contextmanager

from auto_explore.adapters.device import get_screenshot
from auto_explore.core.artifacts import (
    ArtifactWriteError,
    _compute_task_description, _persist_outputs_safe, copy_step_artifacts_to_path,
    save_hierarchy, save_raw_screenshot, write_trace_meta,
    save_named_hierarchy, save_named_raw_screenshot,
)
from auto_explore.core.prompting import append_done_to_path


@contextmanager
def _staged_trace(paths_dir, path_id):
    destination = os.path.join(paths_dir, f"path_{path_id:04d}")
    if os.path.exists(destination):
        raise FileExistsError(f"Path already exists: {destination}")
    try:
        with tempfile.TemporaryDirectory(prefix=".path-", dir=paths_dir) as staging:
            yield staging
            os.replace(staging, destination)
    except Exception as exc:
        raise ArtifactWriteError(f"Could not publish trajectory: {exc}") from exc


def save_complete_trace(*, paths_dir, path_id, steps_dir, actions, reacts, device,
                        device_type, app_name, metrics, collection_mode, app_profile_path):
    with _staged_trace(paths_dir, path_id) as staging:
        indices = [item["action_index"] for item in actions if item.get("action_index")]
        copy_step_artifacts_to_path(steps_dir, staging, indices, metrics=metrics)
        description = _compute_task_description(actions=actions, app_name=app_name)
        full_actions, full_reacts = append_done_to_path(actions, reacts, description)
        terminal_index = len(full_actions)
        get_screenshot(device, device_type)
        save_raw_screenshot(staging, terminal_index, device_type, metrics=metrics)
        save_hierarchy(device, device_type, staging, terminal_index, async_enabled=False, metrics=metrics)
        _persist_outputs_safe(staging, app_name, full_actions, full_reacts, metrics,
                              collection_mode, app_profile_path)
        write_trace_meta(staging, {"status": "depth_complete", "termination_reason": "depth_limit",
                                  "semantic_completion": "unknown", "done_label_source": "controller",
                                  "path_length": len(actions)}, metrics=metrics)


def save_partial_trace(*, paths_dir, path_id, steps_dir, actions, reacts, device,
                       device_type, app_name, metrics, collection_mode, app_profile_path,
                       reason, terminal_depth):
    with _staged_trace(paths_dir, path_id) as staging:
        indices = [item["action_index"] for item in actions if item.get("action_index")]
        copy_step_artifacts_to_path(steps_dir, staging, indices, metrics=metrics)
        get_screenshot(device, device_type)
        save_named_raw_screenshot(staging, "terminal.jpg", device_type, metrics=metrics)
        save_named_hierarchy(device, device_type, staging, "terminal", async_enabled=False, metrics=metrics)
        _persist_outputs_safe(staging, app_name, list(actions), list(reacts), metrics,
                              collection_mode, app_profile_path)
        write_trace_meta(staging, {"status": "partial", "saved_reason": reason,
                                  "path_length": len(actions), "terminal_depth": terminal_depth,
                                  "collection_mode": collection_mode, "app_profile_path": app_profile_path},
                         metrics=metrics)
