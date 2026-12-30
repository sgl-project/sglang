# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from sglang._lazy_import import LazyImport

# Workaround for imageio/imageio-ffmpeg#58; drop once it stops passing preexec_fn.
# Python in a forked child can hang a threaded process; ffmpeg now shares our SIGINT.
os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

if TYPE_CHECKING:
    from sglang.multimodal_gen.configs.pipeline_configs import PipelineConfig
    from sglang.multimodal_gen.configs.sample import SamplingParams

__all__ = ["DiffGenerator", "PipelineConfig", "SamplingParams"]

DiffGenerator = LazyImport(
    "sglang.multimodal_gen.runtime.entrypoints.diffusion_generator",
    "DiffGenerator",
)


def __getattr__(name: str) -> Any:
    if name == "PipelineConfig":
        from sglang.multimodal_gen.configs.pipeline_configs import PipelineConfig

        value = PipelineConfig
    elif name == "SamplingParams":
        from sglang.multimodal_gen.configs.sample import SamplingParams

        value = SamplingParams
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


# Trigger multimodal CI tests
