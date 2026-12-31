"""Process boundaries and lifecycle stages for Live Update."""

from __future__ import annotations

from pathlib import Path

from sglang.srt.live_update.lifecycle import STAGE_LEVEL, Level, Stage

FRAMEWORK_SELF_PREFIXES = ("srt/live_update/",)
STARTUP_ONLY_PREFIXES = (
    "__init__.py",
    "launch_server.py",
    "cli/",
    "rust_server/",
    "srt/rust_server/",
    "srt/server_args.py",
    "srt/arg_groups/",
    "srt/environ.py",
    "kernels/aot/",
)
# Multimodal processors and image/video helpers can run inside persistent
# multiprocessing worker pools outside HTTP/Detokenizer/Rank.
MULTIMODAL_POOL_PREFIXES = (
    "srt/multimodal/",
    "srt/managers/multimodal_",
    "srt/managers/mm_utils.py",
    "kernels/ops/mm/",
)
DEVELOPMENT_PREFIXES = ("test/", "benchmark/")

FORWARD_BOUNDARY_PREFIXES = ("srt/", "kernels/")


# Paths are relative to python/sglang. A trailing slash denotes a directory.
STAGE_DEFAULTS = {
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


def default_stage(path: str) -> Stage | None:
    if path in STAGE_DEFAULTS:
        return STAGE_DEFAULTS[path]
    for parent in Path(path).parents:
        if stage := STAGE_DEFAULTS.get(parent.as_posix() + "/"):
            return stage
    return None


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


def unobserved_stage(path: str, name: str) -> Stage | None:
    leaf = name.rsplit(".", 1)[-1].lstrip("_")
    if leaf in ("initialize", "init", "setup", "register") or leaf.startswith(
        _STARTUP_PREFIXES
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


INITIALIZERS = frozenset(
    {
        "__init__",
        "__new__",
        "__post_init__",
        "load_weights",
        "create_weights",
        "process_weights_after_loading",
    }
)
FORWARD_STAGES = frozenset(
    s for s, level in STAGE_LEVEL.items() if level == Level.MODEL_FORWARD
)
STARTUP_STAGES = frozenset(
    s for s, level in STAGE_LEVEL.items() if level == Level.WARM_RESTART
)


def is_startup_only(path: str) -> bool:
    return path.startswith(FRAMEWORK_SELF_PREFIXES) or path.startswith(
        STARTUP_ONLY_PREFIXES
    )


def is_multimodal_pool_module(path: str) -> bool:
    return path.startswith(MULTIMODAL_POOL_PREFIXES)
