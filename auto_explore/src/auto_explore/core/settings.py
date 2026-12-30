import concurrent.futures
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace


API_TIMEOUT = 180
EXPLORER_MAX_TOKENS = 4096
EXPLORER_TEMPERATURE = 0.2
MAX_RETRIES = 3
DEVICE_WAIT_TIME = 0.6
DECIDER_MODEL_PLACEHOLDER = ""

_ANNOTATION_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2)
_FP_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=3)


class WaitActionSkip(Exception):
    """Decider 返回 wait 动作时抛出，通知 DFS 跳过本候选、不计入步骤。"""


PAGE_LOAD_WAIT_SEC: float = 1.5
PAGE_LOAD_STABLE_MAX_POLLS: int = 6
PAGE_LOAD_STABLE_POLL_INTERVAL: float = 0.5

BBOX_REFINE_IOU_THRESHOLD = 0.3
BBOX_REFINE_CENTER_DIST_RATIO = 0.08
BBOX_REFINE_AREA_RATIO_MIN = 0.5
BBOX_REFINE_AREA_RATIO_MAX = 2.0


@dataclass(frozen=True)
class RunSettings:
    PAGE_LOAD_WAIT_SEC: float = PAGE_LOAD_WAIT_SEC
    PAGE_LOAD_STABLE_MAX_POLLS: int = PAGE_LOAD_STABLE_MAX_POLLS
    BBOX_REFINE_IOU_THRESHOLD: float = BBOX_REFINE_IOU_THRESHOLD
    BBOX_REFINE_CENTER_DIST_RATIO: float = BBOX_REFINE_CENTER_DIST_RATIO
    BBOX_REFINE_AREA_RATIO_MIN: float = BBOX_REFINE_AREA_RATIO_MIN
    BBOX_REFINE_AREA_RATIO_MAX: float = BBOX_REFINE_AREA_RATIO_MAX


_CURRENT_SETTINGS = ContextVar("auto_explore_settings", default=RunSettings())


def current() -> RunSettings:
    return _CURRENT_SETTINGS.get()


@contextmanager
def runtime_settings(**overrides):
    token = _CURRENT_SETTINGS.set(replace(current(), **overrides))
    try:
        yield current()
    finally:
        _CURRENT_SETTINGS.reset(token)
