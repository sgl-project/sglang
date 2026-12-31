"""Engine lifecycle contract shared by production SGLang and the optional development tool."""

import enum
from pathlib import Path

API_VERSION = 3

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"
    DETOKENIZER = "detokenizer"
    RANK = "rank"
    WEIGHT_DAEMON = "weight_daemon"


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
    SERVE = "serve"
    FWD = "fwd"


_PACKAGE_ROOT = Path(__file__).parents[2]

STAGE_MARKERS: dict[tuple[str, str], Stage] = {}


def mark_stage(stage: Stage):
    """Register a synchronous stage entry without wrapping the function.

    Place this closest to the definition, inside any other decorators. The
    recorder uses the same source key when a live edit replaces the code.
    """

    def register(fn):
        code = fn.__code__
        path = Path(code.co_filename).relative_to(_PACKAGE_ROOT).as_posix()
        STAGE_MARKERS[path, code.co_qualname] = stage
        return fn

    return register


# A nested marker can also contribute to its enclosing resource.
RESOURCE_OWNERS = (Stage.WEIGHTS, Stage.POOLS, Stage.BACKENDS, Stage.GRAPHS)
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")


class Level(str, enum.Enum):
    """Update intensity, lightest first."""

    SWAP_ONLY = "swap only"
    RUNTIME = "Runtime"
    MODEL_FORWARD = "Model Forward"
    WARM_RESTART = "warm restart"
    FULL_RESTART = "full restart"


class Resource(str, enum.Enum):
    RUNTIME = "runtime"
    GRAPHS = "graphs"
    BACKENDS = "backends"
    WORKER = "worker"
    WEIGHTS = "weights"


STAGE_RESOURCES = {
    Stage.SERVE: (Resource.RUNTIME,),
    Stage.FWD: (Resource.GRAPHS,),
    Stage.GRAPHS: (Resource.GRAPHS,),
    Stage.BACKENDS: (Resource.BACKENDS, Resource.GRAPHS),
    # The worker restarts. The plan carries a separate request to refresh weights.
    Stage.WEIGHTS: (Resource.WEIGHTS, Resource.WORKER),
    Stage.BOOT: (Resource.WORKER,),
    Stage.LOAD_OTHER: (Resource.WORKER,),
    Stage.CONSTRUCT: (Resource.WORKER,),
    Stage.POOLS: (Resource.WORKER,),
    Stage.WORKER_STATE: (Resource.WORKER,),
    Stage.POST_CAPTURE: (Resource.WORKER,),
    Stage.SCHED_INIT: (Resource.WORKER,),
}


def _level(resources):
    if Resource.WORKER in resources:
        return Level.WARM_RESTART
    if Resource.GRAPHS in resources:
        return Level.MODEL_FORWARD
    return Level.RUNTIME


STAGE_LEVEL = {stage: _level(resources) for stage, resources in STAGE_RESOURCES.items()}
