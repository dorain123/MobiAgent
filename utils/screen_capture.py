"""Run-owned screenshots for AutoSearch, independent of the working directory."""

import base64
import io
import os
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4


class _CaptureState:
    def __init__(self, directory, temporary=None):
        self.directory = Path(directory)
        self.temporary = temporary
        self.latest = {}


_CURRENT_CAPTURE = ContextVar("auto_explore_capture", default=None)


@contextmanager
def capture_session(directory):
    """Keep all transient screenshots inside this run and remove them on exit."""
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=directory) as temporary:
        token = _CURRENT_CAPTURE.set(_CaptureState(temporary))
        try:
            yield
        finally:
            _CURRENT_CAPTURE.reset(token)


def _capture_state():
    state = _CURRENT_CAPTURE.get()
    if state is None:
        temporary = tempfile.TemporaryDirectory(prefix="autosearch-capture-")
        state = _CaptureState(temporary.name, temporary)
        _CURRENT_CAPTURE.set(state)
    return state


def get_current_screenshot_path(device_type):
    state = _CURRENT_CAPTURE.get()
    if state is None or device_type not in state.latest:
        raise RuntimeError(f"No screenshot has been captured for {device_type} in this run")
    return str(state.latest[device_type])


def get_screenshot(device, device_type="Android"):
    from PIL import Image

    state = _capture_state()
    path = state.directory / f"{device_type}-{id(device)}.jpg"
    temporary = state.directory / f"{uuid4().hex}.jpg"
    try:
        device.screenshot(str(temporary))
        with Image.open(temporary) as image:
            resized = image.resize(
                (max(1, image.width // 2), max(1, image.height // 2)),
                Image.Resampling.LANCZOS,
            )
            buffered = io.BytesIO()
            resized.convert("RGB").save(buffered, format="JPEG")
        os.replace(temporary, path)
        state.latest[device_type] = path
        return base64.b64encode(buffered.getvalue()).decode("ascii")
    finally:
        temporary.unlink(missing_ok=True)
