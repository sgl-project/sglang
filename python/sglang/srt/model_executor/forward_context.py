"""Per-forward-call control context.

Owns ForwardContext — a frozen dataclass holding control configs the model
layer reads at depth via get_forward_context(). The only mandatory field
today is attn_backend; pool refs are derived from attn_backend.*
(every backend caches them at __init__), so a published ForwardContext
is enough to resolve the active pools without a separate global.
The active batch lends its MoE bound getter so late preparation and TBO child
selection stay visible without retaining a parent tensor snapshot.

ModelRunner._forward_raw publishes a fresh ForwardContext for the
duration of each forward; callers that need a per-call override (frozen-KV
MTP draft loop, TBO per-child dispatch) use dataclasses.replace and wrap the
override scope with forward_context().

Distinct from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.TcPiecewiseForwardContext,
which collects compilation-time refs for the piecewise CUDA graph backend.

Concurrency: _current is a plain module-level global, not thread-local.
This matches the global_server_args precedent and is safe because each
forward runs synchronously on a single Python thread per worker process. If
worker threads ever share a process, migrate to contextvars.ContextVar.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode


@dataclass(frozen=True, slots=True)
class ForwardContext:
    """Per-forward-call control configs. Read via get_forward_context();
    extend by adding fields here. Frozen so accidental mutation raises at
    write time — use dataclasses.replace for per-call overrides."""

    attn_backend: AttentionBackend
    # Resolve after batch preparation; captured calls retain the static buffer.
    moe_num_token_non_padded: Optional[Callable[[], Optional[torch.Tensor]]] = None
    # Real rows per DP rank when the MoE input is a MAX_LEN DP gather; same
    # resolution rule as moe_num_token_non_padded.
    moe_dp_real_rows: Optional[Callable[[], Optional[torch.Tensor]]] = None
    # A TBO child's rows within its parent batch; None outside a TBO child.
    tbo_parent_token_range: Optional[tuple[int, int]] = None
    # This DP rank's first parent row when the child's MoE sees gathered rows.
    tbo_parent_dp_offset: Optional[int] = None
    # The active phase, including for eager forwards with prefill graphs disabled.
    forward_mode: Optional[ForwardMode] = None


_current: Optional[ForwardContext] = None


def set_forward_context(ctx: Optional[ForwardContext]) -> Optional[ForwardContext]:
    """Set the active context; return the previous one for explicit
    save/restore. Prefer the forward_context() context manager."""
    global _current
    prev, _current = _current, ctx
    return prev


def has_forward_context() -> bool:
    return _current is not None


def get_forward_context() -> ForwardContext:
    assert _current is not None, (
        "no forward context active — call forward_context(...) or set_forward_context(...) "
        "before reading get_forward_context()."
    )
    return _current


def get_attn_backend() -> AttentionBackend:
    return get_forward_context().attn_backend


def get_token_to_kv_pool() -> KVCache:
    return get_attn_backend().token_to_kv_pool


def get_kv_layers() -> KVLayerRouter:
    """The active pool's per-layer KV, as its layer router hands it out."""
    return get_token_to_kv_pool().layer_router


def get_req_to_token_pool() -> ReqToTokenPool:
    return get_attn_backend().req_to_token_pool


@contextmanager
def forward_context(
    ctx: ForwardContext, *, forward_batch: Optional[ForwardBatch] = None
):
    if forward_batch is not None:
        forward_mode = getattr(forward_batch, "forward_mode", None)
        ctx = replace(
            ctx,
            moe_num_token_non_padded=forward_batch.moe_num_token_non_padded,
            moe_dp_real_rows=forward_batch.moe_dp_real_rows,
            forward_mode=(
                forward_mode if forward_mode is not None else ctx.forward_mode
            ),
        )
    elif _current is not None:
        ctx = replace(
            ctx,
            moe_num_token_non_padded=(
                ctx.moe_num_token_non_padded
                if ctx.moe_num_token_non_padded is not None
                else _current.moe_num_token_non_padded
            ),
            moe_dp_real_rows=(
                ctx.moe_dp_real_rows
                if ctx.moe_dp_real_rows is not None
                else _current.moe_dp_real_rows
            ),
            forward_mode=(
                ctx.forward_mode
                if ctx.forward_mode is not None
                else _current.forward_mode
            ),
        )
    prev = set_forward_context(ctx)
    try:
        yield
    finally:
        set_forward_context(prev)
