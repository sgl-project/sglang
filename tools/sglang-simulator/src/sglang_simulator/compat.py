"""Early compatibility checks for the SGLang surfaces used by the simulator."""

import importlib
import inspect
import json
import os
from importlib import metadata
from importlib.util import find_spec

SIMULATOR_SERVER_ARG_OVERRIDES = {
    "disable_decode_cuda_graph": True,
    "disable_prefill_cuda_graph": True,
}

# Explicit CUDA graph JSON and per-phase backend selectors override
# disable_*_cuda_graph in SGLang's cuda_graph_hook, so clear them on the mock
# worker after capture.
SIMULATOR_CUDA_GRAPH_BACKEND_OVERRIDES = {
    "cuda_graph_config": None,
    "cuda_graph_backend_decode": None,
    "cuda_graph_backend_prefill": None,
}

CPU_ATTENTION_OVERRIDES = {
    "attention_backend": "torch_native",
    "prefill_attention_backend": "torch_native",
    "decode_attention_backend": "torch_native",
}

# DeepSeek-V4.1 attention backends that require CUDA GPUs.
_CUDA_ONLY_DSV4_ATTN_BACKENDS = frozenset(("flashmla_mega", "trtllm"))

# DeepSeek-V4.1 Engram lookup modes that require CUDA in deepseek_v4_hook.
_CUDA_ONLY_ENGRAM_LOOKUPS = frozenset(("peer_read", "reduce_scatter", "all_to_all"))

# GPU-only MoE runner / A2A / EPLB / Waterfill runtime options are neutralized
# as a cohesive group on the local CPU mock worker while their original target
# values remain preserved on ServerArgs._simulator_execution.
CPU_MOE_OVERRIDES = {
    "moe_runner_backend": "auto",
    "moe_a2a_backend": "none",
    "enable_waterfill": False,
    "enable_eplb": False,
    "ep_num_redundant_experts": 0,
    "ep_dispatch_algorithm": None,
    "init_expert_location": "trivial",
    "expert_distribution_recorder_mode": None,
    "expert_balancedness_report_mode": "off",
    "flashinfer_a2a_dispatch_type": None,
}

CPU_SAMPLING_OVERRIDES = {
    "sampling_backend": "pytorch",
}


# SGLang validates the production backend on prefill. Simulator hooks select
# its sender at runtime. Decode uses the fake backend for synthetic KV metadata.
SIMULATOR_DECODE_OVERRIDES = {
    "disaggregation_transfer_backend": "fake",
}


class SGLangCompatibilityError(RuntimeError):
    pass


def _sglang_version() -> str:
    for dist_name in ("sglang", "sglang-cpu"):
        try:
            return metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            continue
    return "source-checkout"


def resolved_server_arg(server_args, name, default=None):
    """Read the effective value of one native field without serializing ServerArgs."""
    if callable(getattr(server_args, "resolved_dict", None)):
        from sglang.srt.arg_groups.overrides import resolution_result

        value = resolution_result(server_args, name)
    else:
        # Older releases resolve configuration in place on ServerArgs.
        value = getattr(server_args, name, None)
    return default if value is None else value


def is_cpu_engine_enabled() -> bool:
    """Return whether CPU simulation mode is active via env var or sglang-cpu."""
    if os.getenv("SGLANG_USE_CPU_ENGINE") == "1":
        return True
    if os.getenv("SGLANG_PLATFORM"):
        return False
    try:
        # Must match [project].name in python/pyproject_cpu.toml.
        metadata.distribution("sglang-cpu")
    except metadata.PackageNotFoundError:
        return False
    return True


def _require_parameters(function, required: set[str], surface: str) -> None:
    parameters = set(inspect.signature(function).parameters)
    missing = required - parameters
    if missing:
        raise SGLangCompatibilityError(
            f"SGLang {_sglang_version()} is missing {surface} parameters: "
            f"{', '.join(sorted(missing))}. The simulator must be adapted to "
            "this SGLang revision before it can run."
        )


def _server_option(target, name):
    if isinstance(target, dict):
        return target.get(name)
    return getattr(target, name, None)


def validate_pd_simulation_mode() -> None:
    """The two-pass benchmark replays request timestamps on the OFFLINE clock."""
    from sglang_simulator.simulation.manager.env import Envs

    if Envs.simulation_mode() != "OFFLINE":
        raise ValueError(
            "The two-pass PD benchmark requires OFFLINE mode. "
            "For BLOCKING, launch PD workers behind sgl-router."
        )


# Fallback mirror of sglang.srt.arg_groups.overrides._A2A_EP_SPANNING_BACKENDS
# used only when running against older SGLang checkouts without that module.
_FALLBACK_A2A_EP_SPANNING_BACKENDS = frozenset(
    "megamoe deepep deepep_v2 mooncake nixl ascend_fuseep "
    "flashinfer_nvlink_one_sided flashinfer_megamoe mori pplx ascend_ops".split()
)

_STR_EXECUTION_FIELDS = (
    "attention_backend prefill_attention_backend decode_attention_backend dsv4_attn_backend "
    "sampling_backend moe_runner_backend deepep_mode quantization kv_cache_dtype "
    "ep_dispatch_algorithm dcp_comm_backend "
    "cuda_graph_backend_prefill cuda_graph_backend_decode"
).split()
_BOOL_EXECUTION_FIELDS = (
    "enable_waterfill enable_eplb "
    "disable_cuda_graph disable_prefill_cuda_graph disable_decode_cuda_graph"
).split()
_FALLBACK_CUDA_GRAPH_BACKENDS = frozenset(("full", "breakable", "disabled"))


def _a2a_ep_spanning_backends() -> frozenset[str]:
    try:
        from sglang.srt.arg_groups.overrides import _A2A_EP_SPANNING_BACKENDS

        return _A2A_EP_SPANNING_BACKENDS
    except ImportError:
        return _FALLBACK_A2A_EP_SPANNING_BACKENDS


def _allowed_cuda_graph_backends(phase: str) -> frozenset[str]:
    try:
        from sglang.srt.model_executor.cuda_graph_config import (
            ALLOWED_BACKENDS_PER_PHASE,
        )

        allowed = ALLOWED_BACKENDS_PER_PHASE.get(phase)
        if allowed is not None:
            return frozenset(allowed)
    except ImportError:
        pass
    return _FALLBACK_CUDA_GRAPH_BACKENDS


def _effective_moe_a2a_backend(target):
    raw = _server_option(target, "moe_a2a_backend")
    if bool(_server_option(target, "enable_waterfill")) and raw in (None, "none"):
        return "deepep"
    return raw


def _validate_target_moe_args(target, effective_a2a, target_ep_size: int) -> None:
    """Validate structural MoE/EPLB flag invariants before CPU neutralization.

    Hardware/kernel compatibility matrices (e.g., per-A2A runner allowlists)
    are intentionally left to real GPU runtimes or target-SKU predictors rather
    than duplicated here.
    """
    enable_eplb = bool(_server_option(target, "enable_eplb") or False)
    recorder = _server_option(target, "expert_distribution_recorder_mode")
    dispatch = _server_option(target, "ep_dispatch_algorithm")
    fi_dispatch = _server_option(target, "flashinfer_a2a_dispatch_type")
    if enable_eplb and recorder in ("per_pass", "per_token"):
        raise ValueError(
            f"--enable-eplb is incompatible with recorder mode {recorder}."
        )
    if effective_a2a in (None, "none") and dispatch in ("static", "lp"):
        raise ValueError(
            f"--ep-dispatch-algorithm {dispatch} requires a non-'none' A2A backend."
        )
    if effective_a2a != "flashinfer_nvlink_one_sided" and fi_dispatch not in (
        None,
        "auto",
    ):
        raise ValueError(
            "--flashinfer-a2a-dispatch-type requires flashinfer_nvlink_one_sided."
        )
    if (
        enable_eplb
        and _server_option(target, "ep_join_mode") is None
        and target_ep_size <= 1
    ):
        raise ValueError(f"--enable-eplb requires ep_size > 1 (got {target_ep_size}).")


def _extract_cuda_graph_config_backends(raw_input):
    """Extract and validate explicit prefill/decode backends from --cuda-graph-config."""
    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except (TypeError, ValueError):
            return None, None
    elif hasattr(raw_input, "to_dict") and callable(raw_input.to_dict):
        raw_input = raw_input.to_dict()
    if not isinstance(raw_input, dict):
        return None, None
    backends = []
    for phase in ("prefill", "decode"):
        cfg = raw_input.get(phase)
        val = cfg.get("backend") if isinstance(cfg, dict) else None
        if val is not None:
            val = str(val)
            allowed = _allowed_cuda_graph_backends(phase)
            if val not in allowed:
                raise ValueError(
                    f"--cuda-graph-config[{phase}].backend={val!r} not allowed; "
                    f"allowed: {sorted(allowed)}"
                )
        backends.append(val)
    return tuple(backends)


def _supported_server_args_fields() -> frozenset[str] | None:
    try:
        from sglang.srt.server_args import ServerArgs
    except ImportError:
        return None
    fields = getattr(ServerArgs, "__struct_fields__", None)
    if fields is None:
        fields = getattr(ServerArgs, "__dataclass_fields__", None)
    return frozenset(fields) if fields is not None else None


def _has_server_option(
    target, name: str, supported: frozenset[str] | None = None
) -> bool:
    if isinstance(target, dict):
        return name in target or (supported is not None and name in supported)
    return hasattr(target, name)


def capture_target_execution_config(target):
    """Snapshot native SGLang execution flags before simulator CPU overrides."""
    from sglang_simulator.simulation.types import TargetExecutionConfig

    existing = (
        None
        if isinstance(target, dict)
        else getattr(target, "_simulator_execution", None)
    )
    if existing is not None:
        return existing

    redundant = _server_option(target, "ep_num_redundant_experts")
    dcp_rep = _server_option(target, "dcp_replicate_q_proj")
    effective_a2a = _effective_moe_a2a_backend(target)
    cfg_prefill, cfg_decode = _extract_cuda_graph_config_backends(
        _server_option(target, "cuda_graph_config")
    )
    values = {
        name: None if (val := _server_option(target, name)) is None else str(val)
        for name in _STR_EXECUTION_FIELDS
    }
    values.update(
        {
            name: bool(_server_option(target, name) or False)
            for name in _BOOL_EXECUTION_FIELDS
        }
    )
    return TargetExecutionConfig(
        **values,
        moe_a2a_backend=None if effective_a2a is None else str(effective_a2a),
        ep_num_redundant_experts=int(redundant) if redundant is not None else 0,
        dcp_replicate_q_proj=None if dcp_rep is None else bool(dcp_rep),
        cuda_graph_config_prefill_backend=cfg_prefill,
        cuda_graph_config_decode_backend=cfg_decode,
    )


def attach_target_execution_config(server_args, execution) -> None:
    """Attach preserved native execution intent to a ServerArgs instance."""
    if execution is not None:
        server_args._simulator_execution = execution


def _neutralize_engram_config(raw):
    """Replace CUDA-only Engram lookup modes with auto on CPU, preserving placement."""
    if raw is None:
        return None
    was_str = isinstance(raw, str)
    if was_str:
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return raw
    elif isinstance(raw, dict):
        parsed = dict(raw)
    else:
        return raw
    if not isinstance(parsed, dict):
        return raw
    if parsed.get("lookup") in _CUDA_ONLY_ENGRAM_LOOKUPS:
        parsed["lookup"] = "auto"
        return json.dumps(parsed) if was_str else parsed
    return raw


def apply_simulator_server_args(target) -> None:
    """Apply simulator-owned values before constructing the final ServerArgs."""
    mode = _server_option(target, "disaggregation_mode")
    execution = capture_target_execution_config(target)
    supported = _supported_server_args_fields() if isinstance(target, dict) else None
    overrides = SIMULATOR_SERVER_ARG_OVERRIDES.copy()
    for name, value in SIMULATOR_CUDA_GRAPH_BACKEND_OVERRIDES.items():
        if _has_server_option(target, name, supported):
            overrides[name] = value
    if _server_option(target, "device") == "cpu" or is_cpu_engine_enabled():
        effective_a2a = _effective_moe_a2a_backend(target)
        tp_size = _server_option(target, "tp_size")
        ep_size = _server_option(target, "ep_size")
        target_ep_size = int(ep_size) if ep_size is not None else 1
        if (
            effective_a2a in _a2a_ep_spanning_backends()
            and tp_size is not None
            and int(tp_size) > 0
        ):
            target_ep_size = int(tp_size)
            if (
                isinstance(target, dict) or _has_server_option(target, "ep_size")
            ) and ep_size != target_ep_size:
                overrides["ep_size"] = target_ep_size
        _validate_target_moe_args(target, effective_a2a, target_ep_size)
        overrides.update(CPU_ATTENTION_OVERRIDES)
        if execution.dsv4_attn_backend in _CUDA_ONLY_DSV4_ATTN_BACKENDS:
            overrides["dsv4_attn_backend"] = "flashmla"
        raw_engram = _server_option(target, "engram_config")
        if raw_engram is not None:
            neut_engram = _neutralize_engram_config(raw_engram)
            if neut_engram != raw_engram:
                overrides["engram_config"] = neut_engram
        for mapping in (CPU_MOE_OVERRIDES, CPU_SAMPLING_OVERRIDES):
            for name, value in mapping.items():
                if _has_server_option(target, name, supported):
                    overrides[name] = value
    if mode == "decode":
        overrides.update(SIMULATOR_DECODE_OVERRIDES)

    if isinstance(target, dict):
        target.update(overrides)
        return

    attach_target_execution_config(target, execution)
    for name, value in overrides.items():
        setattr(target, name, value)


def validate_simulator_server_args(server_args) -> None:
    """Fail early if a process bypassed a simulator-owned launch entry point."""
    mismatches = [
        f"{name}={getattr(server_args, name, None)!r} (expected {expected!r})"
        for name, expected in SIMULATOR_SERVER_ARG_OVERRIDES.items()
        if getattr(server_args, name, None) != expected
    ]
    if mismatches:
        raise SGLangCompatibilityError(
            "SGLang Simulator server arguments were not prepared by a supported "
            f"entry point: {', '.join(mismatches)}"
        )


def validate_launch_runtime() -> None:
    from sglang.srt.entrypoints.http_server import launch_server

    _require_parameters(
        launch_server,
        {"server_args", "run_scheduler_process_func", "run_detokenizer_process_func"},
        "launch_server",
    )


def serving_benchmark_module_name() -> str:
    """The serving benchmark client: `server_traffic`, named `serving` in
    releases before it was renamed."""
    if find_spec("sglang.benchmark.server_traffic") is not None:
        return "sglang.benchmark.server_traffic"
    return "sglang.benchmark.serving"


def serving_benchmark_takes_hooks(server_traffic) -> bool:
    """Whether `run_benchmark` takes the `get_request` and `calculate_metrics`
    hooks; older releases need them swapped on the module instead."""
    run_benchmark = getattr(server_traffic, "run_benchmark", None)
    return run_benchmark is not None and {
        "get_request",
        "calculate_metrics",
    } <= set(inspect.signature(run_benchmark).parameters)


def validate_benchmark_runtime() -> None:
    server_traffic = importlib.import_module(serving_benchmark_module_name())

    if serving_benchmark_takes_hooks(server_traffic):
        traffic_metrics = importlib.import_module("sglang.benchmark.traffic_metrics")
        surfaces = [
            (server_traffic, "get_request"),
            (server_traffic, "parse_cli_args"),
            (traffic_metrics, "BenchmarkMetrics"),
            (traffic_metrics, "calculate_metrics"),
        ]
    else:
        surfaces = [
            (server_traffic, name)
            for name in (
                "ArgumentParser",
                "BenchmarkMetrics",
                "calculate_metrics",
                "cli_main",
                "get_request",
                "run_benchmark",
            )
        ]
    missing = [name for module, name in surfaces if not hasattr(module, name)]
    if missing:
        raise SGLangCompatibilityError(
            f"SGLang {_sglang_version()} is missing benchmark surfaces: "
            f"{', '.join(missing)}. The simulator must be adapted to this "
            "SGLang revision before it can run."
        )
