"""The attention backend that serves the current forward."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor.forward_context import get_attn_backend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def resolve_attn_backend(forward_batch: ForwardBatch):
    backend = get_attn_backend()
    while True:
        if isinstance(backend, TboAttnBackend):
            backend = backend.primary
            continue
        # Hybrid KDA/MLA models route full-attention calls through an outer
        # HybridLinearAttnBackend. Model-side MHA preparation hooks belong to
        # its full-attention child.
        if hasattr(backend, "full_attn_backend"):
            backend = backend.full_attn_backend
            continue
        # A split prefill/decode HybridAttnBackend may itself be the full-attn
        # child. Resolve the backend serving this forward mode as well.
        if (
            hasattr(backend, "prefill_backend")
            and hasattr(backend, "decode_backend")
            and hasattr(backend, "_select_backend")
        ):
            backend = backend._select_backend(forward_batch.forward_mode)
            continue
        return backend
