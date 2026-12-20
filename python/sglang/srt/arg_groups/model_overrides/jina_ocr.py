"""Config-time override declarations for Jina-OCR."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import attn_dp_enabled_of


@_register_for("JinaOCRForCausalLM")
def _jina_ocr_overrides(server_args: Any, hf_config: Any) -> dict:
    # lazy: arg_groups stays torch/model_config-free at import time
    import torch

    from sglang.srt.configs.model_config import _get_and_verify_dtype
    from sglang.srt.hf_transformers.common import get_hf_text_config

    cfg = resolving_view(server_args)
    if attn_dp_enabled_of(cfg):
        raise ValueError(
            "Jina-OCR does not support DP attention: its target and draft "
            "embeddings reduce across the whole TP group."
        )
    from sglang.srt.model_executor.model_runner_components.load_model_utils import (
        legacy_gpu_dtype,
    )

    requested = _get_and_verify_dtype(get_hf_text_config(hf_config), cfg.dtype)
    effective = legacy_gpu_dtype(cfg.device) or requested
    if effective != torch.bfloat16:
        hint = " GPUs below sm80 run float16." if effective != requested else ""
        raise ValueError(
            "Jina-OCR requires bfloat16 dtype; "
            f"got {effective} (from --dtype {cfg.dtype!r}, resolved to {requested})."
            + hint
        )
    return {}
