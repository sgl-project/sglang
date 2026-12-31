"""Engine lifecycle contract shared by production SGLang and the optional development tool."""

import enum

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


# Paths are relative to the running SGLang package. A wildcard matches any class.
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
    (
        "srt/model_executor/runner/eager_runner.py",
        "EagerRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    ("srt/model_executor/runner/base_runner.py", "BaseRunner._dummy_run"): Stage.GRAPHS,
    **{
        (
            "srt/distributed/device_communicators/triton_symm_mem_ag.py",
            "MultimemAllGatherer." + name,
        ): Stage.WORKER_STATE
        for name in ("_build", "_create_state", "prebuild")
    },
    ("srt/layers/cp/base.py", "init_cp_strategy"): Stage.CONSTRUCT,
    (
        "srt/layers/moe/token_dispatcher/standard.py",
        "StandardDispatcher._build_local_expert_mapping",
    ): Stage.CONSTRUCT,
    (
        "srt/layers/moe/flashinfer_megamoe.py",
        "_ensure_flashinfer_megamoe_layer",
    ): Stage.CONSTRUCT,
    ("srt/layers/moe/topk.py", "TopKConfig.correction_bias_for_dtype"): Stage.WEIGHTS,
    (
        "srt/model_executor/model_runner_components/attention_backend_setup.py",
        "build_attention_backends",
    ): Stage.BACKENDS,
    **{
        (
            "srt/model_executor/model_runner_components/weight_updater.py",
            "WeightUpdater." + method,
        ): Stage.WEIGHTS
        for method in (
            "update_weights_from_disk",
            "begin_weight_update",
            "end_weight_update",
            "load_weights_from_distributed",
            "update_weights_from_tensor",
            "update_weights_from_ipc",
        )
    },
    **{
        ("srt/model_executor/runner/" + module + ".py", name): Stage.GRAPHS
        for module, name in (
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture"),
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture_one_shape"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture_one_shape"),
            ("row_bucket_graph_runner", "RowBucketGraphRunner._capture"),
        )
    },
}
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
