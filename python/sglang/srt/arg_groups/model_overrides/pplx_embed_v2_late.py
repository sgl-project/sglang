"""Config-time override declarations for pplx-embed-v2-late.

Architectures: PplxEmbedV2LateModel.
Defaults dtype to bfloat16 and, on ROCm, the attention backend to triton;
rejects causal-only prefill backends and pipeline parallelism.
"""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    attention_backends_of,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

# Their prefill passes causal=True whatever the layer's attn_type, which would
# silently make the bidirectional full attention causal.
_CAUSAL_PREFILL_BACKENDS = ("aiter", "wave")


@_register_for("PplxEmbedV2LateModel")
def _pplx_embed_v2_late_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if cfg.pp_size != 1:
        # The late-interaction head reads every token's final hidden state.
        raise ValueError("pplx-embed-v2-late is served with --pp-size 1.")
    overrides = {}
    prefill_backend = attention_backends_of(cfg)[0]
    if prefill_backend in _CAUSAL_PREFILL_BACKENDS:
        raise ValueError(
            "pplx-embed-v2-late needs bidirectional attention, which the "
            f"{prefill_backend} backend does not run; use --attention-backend triton."
        )
    if prefill_backend is None and get_platform().is_hip:
        # ROCm's default backend is aiter.
        overrides["attention_backend"] = "triton"
    if cfg.dtype == "auto":
        # The checkpoint is FP32, which auto would serve in FP16, where
        # pplx-embed-v1 returns NaN embeddings.
        logger.info(
            "pplx-embed-v2-late: serving in bfloat16; pass --dtype to change it."
        )
        overrides["dtype"] = "bfloat16"
    return overrides
