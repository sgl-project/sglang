"""Engine lifecycle contract shared by production SGLang and the optional development tool."""

import enum

if __package__:
    from sglang._stage_markers import STAGE_MARKERS as STAGE_MARKERS
    from sglang._stage_markers import Stage as Stage
    from sglang._stage_markers import mark_stage as mark_stage
else:
    # The recorder reads the contract by path before importing sglang.
    import runpy
    from pathlib import Path

    _markers = runpy.run_path(str(Path(__file__).parents[2] / "_stage_markers.py"))
    Stage = _markers["Stage"]
    STAGE_MARKERS = _markers["STAGE_MARKERS"]
    mark_stage = _markers["mark_stage"]

API_VERSION = 3


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"
    DETOKENIZER = "detokenizer"
    RANK = "rank"
    WEIGHT_DAEMON = "weight_daemon"


# A nested marker can also contribute to its enclosing resource.
RESOURCE_OWNERS = (Stage.WEIGHTS, Stage.POOLS, Stage.BACKENDS, Stage.GRAPHS)


class Level(str, enum.Enum):
    """Update intensity, lightest first."""

    SWAP_ONLY = "swap only"
    RUNTIME = "runtime"
    MODEL_FORWARD = "model forward"
    WARM_RESTART = "warm restart"
    FULL_RESTART = "full restart"


class Resource(str, enum.Enum):
    RUNTIME = "runtime"
    GRAPHS = "graphs"
    BACKENDS = "backends"
    WORKER = "worker"
    WEIGHTS = "weights"


# An edit affects the union of resources for every stage that ran the changed code.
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
