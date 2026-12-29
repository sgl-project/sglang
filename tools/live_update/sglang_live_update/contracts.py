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
    "srt/layers/sampler.py": Stage.SERVE,
    "srt/managers/schedule_policy.py": Stage.SERVE,
    "srt/models/": Stage.FWD,
    "srt/layers/attention/": Stage.FWD,
    "srt/layers/moe/": Stage.FWD,
    "kernels/ops/": Stage.FWD,
}


def default_stage(path: str) -> Stage | None:
    if path in STAGE_DEFAULTS:
        return STAGE_DEFAULTS[path]
    for parent in Path(path).parents:
        if stage := STAGE_DEFAULTS.get(parent.as_posix() + "/"):
            return stage
    return None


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
