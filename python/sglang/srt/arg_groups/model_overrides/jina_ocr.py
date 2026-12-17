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
    # The inherited DeepSeek-OCR encoder casts local crops to bfloat16. Resolve the
    # dtype from the text config, as ModelConfig does.
    dtype = _get_and_verify_dtype(get_hf_text_config(hf_config), cfg.dtype)
    if dtype != torch.bfloat16:
        raise ValueError(
            "Jina-OCR requires bfloat16 dtype; "
            f"got {dtype} (from --dtype {cfg.dtype!r})."
        )
    return {}
