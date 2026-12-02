"""Config-time override declarations for pplx-embed.

Architectures: PPLXQwen3Model.
Defaults dtype to bfloat16 and rejects ROCm.
"""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import get_platform


@_register_for("PPLXQwen3Model")
def _pplx_qwen3_overrides(server_args: Any, hf_config: Any) -> dict:
    if get_platform().is_hip:
        # aiter prefill is always causal, which would silently return causal
        # embeddings; no ROCm backend has been validated for this model.
        raise ValueError("pplx-embed is not supported on ROCm.")
    if resolving_view(server_args).dtype == "auto":
        # The checkpoint is float32, which "auto" casts to float16, and float16
        # activations overflow to NaN embeddings.
        return {"dtype": "bfloat16"}
    return {}
