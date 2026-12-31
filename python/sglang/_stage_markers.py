"""Import-time lifecycle markers shared by the engine and kernel infrastructure."""

import enum
from pathlib import Path


class Stage(str, enum.Enum):
    """Lifecycle stages in startup order, followed by serving stages."""

    BOOT = "boot"
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    WORKER_STATE = "worker_state"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"
    # Ranks enter serving only at event-loop dispatch, after one-time setup.
    SERVE = "serve"
    FWD = "fwd"


_PACKAGE_ROOT = Path(__file__).parent

STAGE_MARKERS: dict[tuple[str, str], Stage] = {}


def mark_stage(stage: Stage):
    """Register a synchronous stage entry without wrapping the function.

    Place this closest to the definition, inside any other decorators. The
    recorder uses the same source key when a live edit replaces the code.
    """

    def register(fn):
        code = fn.__code__
        path = Path(code.co_filename).relative_to(_PACKAGE_ROOT).as_posix()
        STAGE_MARKERS[path, fn.__qualname__] = stage
        return fn

    return register
