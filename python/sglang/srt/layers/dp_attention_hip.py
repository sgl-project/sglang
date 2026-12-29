"""Write DP attention and MoE outputs directly to the AITER collective input pool."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.distributed.parallel_state_rocm import aiter_input_pool_view
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    get_global_dp_buffer_len,
    is_dp_attention_enabled,
    is_dp_max_padding,
    world_dp_gather_enabled,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_norm_output: ContextVar[Optional[torch.Tensor]] = ContextVar(
    "aiter_norm_output", default=None
)


@contextmanager
def norm_output_into(out: Optional[torch.Tensor]):
    """Offer the next AITER add + RMSNorm a single-use output buffer in this context."""
    token = _norm_output.set(out)
    try:
        yield
    finally:
        _norm_output.reset(token)


def take_norm_output(x: torch.Tensor) -> torch.Tensor:
    out = _norm_output.get()
    if out is not None:
        _norm_output.set(None)
        if out.shape == x.shape and out.dtype == x.dtype and out.device == x.device:
            return out
    return torch.empty_like(x)


def _dp_pool_input_topology() -> bool:
    """ROCm DP attention with one rank per
    attention group, so the MoE-side collectives run over the whole TP group."""
    if not is_gfx95_supported():
        return False
    if not is_dp_attention_enabled():
        return False
    parallel = get_parallel()
    return (
        parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.tp_size == parallel.attn_dp_size
    )


def dp_gather_pool_view(
    local_tokens: torch.Tensor, forward_batch: ForwardBatch
) -> Optional[torch.Tensor]:
    """A view of aiter's registered input pool for ``local_tokens``' producer to
    write into when the next step is the equal-chunk (MAX_LEN) aiter all-gather
    over the TP group, so that gather needs no staging copy; None otherwise."""
    padding_mode = getattr(forward_batch, "dp_padding_mode", None)
    if not isinstance(padding_mode, DpPaddingMode) or not padding_mode.is_max_len():
        return None
    if not _dp_pool_input_topology():
        return None
    parallel = get_parallel()
    if (
        world_dp_gather_enabled()
        or not envs.SGLANG_USE_AITER_AG.get()
        or local_tokens.dim() != 2
        or local_tokens.dtype != torch.bfloat16
        or local_tokens.shape[0] == 0
        or local_tokens.shape[0] * parallel.tp_size != get_global_dp_buffer_len()
    ):
        return None
    return aiter_input_pool_view(
        parallel.tp_group.ca_comm, tuple(local_tokens.shape), local_tokens.dtype
    )


def dp_reduce_scatter_pool_view(
    routed: torch.Tensor, shared: torch.Tensor
) -> Optional[torch.Tensor]:
    """A view of aiter's registered input pool for the MoE output ``routed +
    shared`` when the next step is the equal-chunk (MAX_LEN) aiter reduce-scatter
    over the TP group, so that reduce-scatter needs no staging copy; None
    otherwise."""
    if not _dp_pool_input_topology():
        return None
    parallel = get_parallel()
    if not (
        envs.SGLANG_DP_USE_REDUCE_SCATTER.get()
        and is_dp_max_padding()
        and routed.is_cuda
        and routed.dim() == 2
        and routed.shape == shared.shape
        and routed.dtype == shared.dtype == torch.bfloat16
        and routed.is_contiguous()
        and shared.is_contiguous()
        and routed.shape[0] == get_global_dp_buffer_len()
        and routed.shape[0] % parallel.tp_size == 0
    ):
        return None
    return aiter_input_pool_view(
        parallel.tp_group.ca_comm, tuple(routed.shape), routed.dtype
    )
