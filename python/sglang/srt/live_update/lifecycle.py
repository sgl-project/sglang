"""Engine lifecycle contract shared by production SGLang and the optional development tool."""

import enum
from pathlib import Path

API_VERSION = 3

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
SNAPSHOT_LOADER = "srt/weight_cache/snapshot_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"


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

# Fixed engine boundaries. Modules add their own markers when imported.
STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): Stage.WEIGHTS,
    (SNAPSHOT_LOADER, "WeightSnapshotLoader.load_model"): Stage.WEIGHTS,
    (WEIGHT_DAEMON, "WeightCacheDaemon.load"): Stage.WEIGHTS,
    (LOADER, "*.load_weights_and_postprocess"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.start_startup_weight_load"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.finalize_startup_weight_load"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (SCHED, "Scheduler.init_model_worker"): Stage.POST_CAPTURE,
    (SCHED, "Scheduler.__init__"): Stage.SCHED_INIT,
    (RUNNER, "ModelRunner.init_decode_cuda_graph"): Stage.GRAPHS,
    (RUNNER, "ModelRunner.init_prefill_cuda_graph"): Stage.GRAPHS,
    (RUNNER, "ModelRunner.forward"): Stage.FWD,
    ("kernels/jit/cute_aot_cache.py", "get_jit_cache"): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/base_runner.py",
        "BaseRunner._warmup",
    ): Stage.WORKER_STATE,
    ("srt/model_executor/runner/base_runner.py", "BaseRunner._dummy_run"): Stage.GRAPHS,
    (
        "srt/model_executor/model_runner_components/attention_backend_setup.py",
        "build_attention_backends",
    ): Stage.BACKENDS,
    **{
        ("srt/model_executor/runner/" + module + ".py", name): Stage.GRAPHS
        for module, name in (
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture"),
            ("row_bucket_graph_runner", "RowBucketGraphRunner._capture"),
        )
    },
}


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
