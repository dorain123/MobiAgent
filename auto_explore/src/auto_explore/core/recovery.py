"""Check observable parent restoration before another DFS sibling is executed."""

import logging
import time

from auto_explore.adapters.device import get_screenshot
from auto_explore.core import settings
from auto_explore.core.explorer import get_hierarchy_text
from auto_explore.core.fingerprints import _relaxed_verify, _simple_verify
from auto_explore.core.navigation import _is_app_in_foreground, navigate_back, replay_action_record, semantic_backtrack_action
from utils.screen_capture import get_current_screenshot_path


def _safe_start_app(device, app_name):
    try:
        device.start_app(app_name)
        return True
    except Exception as exc:
        logging.warning("Failed to restart app %s: %s", app_name, exc)
        return False


def recover_parent(*, device, device_type, app_name, action_record, parent_actions,
                   parent_hierarchy, parent_struct_fp, parent_dhash, runtime):
    started = time.perf_counter()

    def verify():
        hierarchy = get_hierarchy_text(device)
        if not _is_app_in_foreground(device, device_type, app_name, hierarchy):
            navigate_back(device, device_type)
            hierarchy = get_hierarchy_text(device)
        if not hierarchy or not _is_app_in_foreground(device, device_type, app_name, hierarchy):
            return False
        get_screenshot(device, device_type)
        if runtime.features.triple_verify:
            return _relaxed_verify(parent_hierarchy, parent_struct_fp, parent_dhash, hierarchy,
                                   get_current_screenshot_path(device_type),
                                   concurrent_mode=runtime.features.concurrent_fingerprint)
        return _simple_verify(parent_hierarchy, hierarchy)

    strategy = semantic_backtrack_action(device, device_type, action_record, parent_hierarchy)
    verified = verify()
    if not verified and strategy == "semantic_tab":
        navigate_back(device, device_type)
        verified = verify()
    attempts, recovered = 0, False
    if not verified and runtime.features.replay_recovery:
        for _ in range(2):
            attempts += 1
            if not _safe_start_app(device, app_name):
                continue
            time.sleep(settings.DEVICE_WAIT_TIME * 2)
            replay_ok = True
            for action in parent_actions:
                if not replay_action_record(device, action):
                    replay_ok = False
                    break
                time.sleep(settings.DEVICE_WAIT_TIME)
            if replay_ok and verify():
                recovered = True
                break
    runtime.metrics.record_backtrack(verified_without_recovery=verified, recovery_attempts=attempts,
                                    recovery_succeeded=recovered, duration_sec=time.perf_counter() - started)
    if not verified and not recovered:
        logging.warning("Parent restoration remained unverified; stopping this DFS frame")
    return verified or recovered
