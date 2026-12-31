"""Stage hints for diagnostics. A hint cannot authorize a live update."""

from __future__ import annotations

from pathlib import PurePosixPath

from sglang.srt.live_update.lifecycle import Stage

# Paths are relative to python/sglang. A trailing slash denotes a directory.
_DEFAULTS = {
    "srt/models/": Stage.FWD,
    "srt/layers/": Stage.FWD,
    "kernels/ops/": Stage.FWD,
    "kernels/kda_kernels/": Stage.FWD,
    "kernels/plugin_kernels/": Stage.FWD,
    "srt/batch_invariant_ops/": Stage.FWD,
    "srt/monokernels/": Stage.FWD,
    "srt/layers/sampler.py": Stage.SERVE,
    "srt/sampling/": Stage.SERVE,
    "srt/constrained/": Stage.SERVE,
    "srt/parser/": Stage.SERVE,
    "srt/function_call/": Stage.SERVE,
    "srt/beam_search/": Stage.SERVE,
    "srt/managers/": Stage.SERVE,
    "srt/entrypoints/": Stage.SERVE,
    "srt/mem_cache/": Stage.SERVE,
    "srt/disaggregation/": Stage.SERVE,
    "srt/observability/": Stage.SERVE,
    "srt/layers/quantization/": Stage.WEIGHTS,
    "srt/mem_cache/memory_pool.py": Stage.POOLS,
    "srt/mem_cache/kv/alloc/": Stage.POOLS,
    "srt/entrypoints/engine.py": Stage.BOOT,
    "srt/session/": Stage.SERVE,
}

INITIALIZERS = {
    "__init__",
    "__new__",
    "__post_init__",
    "load_weights",
    "create_weights",
    "process_weights_after_loading",
}
_STARTUP_PREFIXES = (
    "initialize_",
    "weight_loader",
    "init_",
    "create_",
    "build",
    "setup",
    "load_",
    "process_weights",
    "register_",
    "launch_",
    "start_",
)


def default_stage(path: str) -> Stage | None:
    """Try the exact package-relative path, then its parents, nearest first."""
    if path in _DEFAULTS:
        return _DEFAULTS[path]
    for parent in PurePosixPath(path).parents:
        if stage := _DEFAULTS.get(f"{parent}/"):
            return stage
    return None


def unobserved_stage(path: str, name: str) -> Stage | None:
    """Distinguish initialization and quantized forward methods from file defaults."""
    method = name.rsplit(".", 1)[-1]
    leaf = method.lstrip("_")
    if (
        method in INITIALIZERS
        or leaf in ("initialize", "init", "setup", "register")
        or leaf.startswith(_STARTUP_PREFIXES)
    ):
        return Stage.BOOT
    stage = default_stage(path)
    if (
        stage == Stage.WEIGHTS
        and "." in name
        and (
            leaf.startswith("forward")
            or leaf in ("apply", "apply_weights", "apply_moe_weights")
        )
    ):
        return Stage.FWD
    return stage
