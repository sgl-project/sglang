from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    register_model_override,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform


@register_model_override("NemotronLabsDiffusionModel")
def _nemotron_labs_diffusion_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    # A supported default keeps dLLM validation from replacing split backends.
    platform = get_platform()
    if (
        cfg.dllm_algorithm in ("NemotronFastDiffuser", "NemotronLinearSpec")
        and cfg.attention_backend is None
        and (platform.is_cuda or (cfg.use_ray and cfg.device == "cuda"))
        and not platform.is_hip
        and not platform.is_sail
    ):
        return {"attention_backend": "flashinfer"}
    return {}
