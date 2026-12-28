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

CPU_ATTENTION_OVERRIDES = {
    "attention_backend": "torch_native",
    "prefill_attention_backend": "torch_native",
    "decode_attention_backend": "torch_native",
}

# DeepSeek-V4.1 attention backends that require CUDA GPUs.
_CUDA_ONLY_DSV4_ATTN_BACKENDS = frozenset(("flashmla_mega", "trtllm"))

# DeepSeek-V4.1 Engram lookup modes that require CUDA in deepseek_v4_hook.
_CUDA_ONLY_ENGRAM_LOOKUPS = frozenset(("peer_read", "reduce_scatter", "all_to_all"))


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


def capture_dsv4_attn_backend(target):
    """Return the target CUDA-only DeepSeek-V4.1 attention backend before CPU neutralization."""
    backend = _server_option(target, "dsv4_attn_backend")
    if backend in _CUDA_ONLY_DSV4_ATTN_BACKENDS:
        return backend
    return None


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
    overrides = SIMULATOR_SERVER_ARG_OVERRIDES.copy()
    device = (
        target.get("device")
        if isinstance(target, dict)
        else getattr(target, "device", None)
    )
    if device == "cpu" or is_cpu_engine_enabled():
        overrides.update(CPU_ATTENTION_OVERRIDES)
        target_dsv4_backend = capture_dsv4_attn_backend(target)
        if target_dsv4_backend is not None:
            overrides["dsv4_attn_backend"] = "flashmla"
            if not isinstance(target, dict):
                setattr(target, "_simulator_dsv4_attn_backend", target_dsv4_backend)
        raw_engram = _server_option(target, "engram_config")
        if raw_engram is not None:
            neut_engram = _neutralize_engram_config(raw_engram)
            if neut_engram != raw_engram:
                overrides["engram_config"] = neut_engram
    if mode == "decode":
        overrides.update(SIMULATOR_DECODE_OVERRIDES)

    if isinstance(target, dict):
        target.update(overrides)
        return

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
