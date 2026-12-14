"""Decode attention over the BF16 DeepSeek-V4 main KV.

FlashMLA's sparse decode kernel reads the FP8 layout only, so each query's
valid SWA rows and compressed rows are gathered into a BF16 workspace and
attended with ``flash_mla_sparse_fwd`` (the sparse prefill kernel): one softmax
over both sources plus the sink, as the FP8 decode call computes.
"""

from __future__ import annotations

from typing import Collection, Optional, Sequence

import torch

from sglang.kernels.ops.attention.dsv4.bf16_kv_gather import (
    HEAD_DIM,
    gather_bf16_decode_workspace,
)
from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    SPARSE_PREFILL_TOPK_ALIGNMENT,
)
from sglang.srt.utils import ceil_align, ceil_div

_INT32_BYTES = 4


def bf16_decode_index_width(*, swa_width: int, extra_width: int) -> int:
    """Per-query workspace width: the ``topk`` of ``flash_mla_sparse_fwd``."""
    return ceil_align(swa_width + extra_width, SPARSE_PREFILL_TOPK_ALIGNMENT)


def bf16_decode_max_index_width(
    *,
    swa_window: int,
    index_align: int,
    index_topk: int,
    has_c4: bool,
    has_c128: bool,
    max_kv_len: int,
    page_size: int,
) -> int:
    """The widest decode workspace row at ``max_kv_len``.

    Mirrors the decode metadata widths: SWA (BuildCausalSwaPageIndices), c4
    (init_flashmla_related) and c128 (init_compression_metadata); a wider row
    only costs extra gather calls.
    """
    extra_width = 0
    if has_c4:
        extra_width = ceil_align(index_topk, index_align)
    if has_c128:
        num_pages = ceil_div(max_kv_len, page_size)
        c128_width = ceil_align(num_pages * (page_size // 128), index_align)
        extra_width = max(extra_width, c128_width)
    return bf16_decode_index_width(
        swa_width=ceil_align(swa_window, index_align), extra_width=extra_width
    )


def bf16_decode_workspace_shape(
    *,
    num_req_slots: int,
    decode_graph_bs: Optional[Sequence[int]],
    stage_ratios: Collection[int],
    swa_window: int,
    index_align: int,
    index_topk: int,
    max_kv_len: int,
    page_size: int,
) -> tuple[int, int]:
    """``(max_num_queries, max_index_width)`` of the decode workspace.

    DSV4PoolConfigurator budgets this shape and the attention backend allocates
    it, both through this function. Queries are capped at the largest decode
    graph bucket whether or not graphs are captured, and a larger batch is
    gathered in chunks; the width covers the compress ratios this stage owns.
    """
    max_num_queries = num_req_slots
    if decode_graph_bs:
        max_num_queries = min(max_num_queries, max(decode_graph_bs))
    max_index_width = bf16_decode_max_index_width(
        swa_window=swa_window,
        index_align=index_align,
        index_topk=index_topk,
        has_c4=4 in stage_ratios,
        has_c128=128 in stage_ratios,
        max_kv_len=max_kv_len,
        page_size=page_size,
    )
    return max_num_queries, max_index_width


def bf16_decode_workspace_bytes(
    *, max_num_queries: int, max_index_width: int, num_req_slots: int
) -> int:
    """Bytes a ``BF16DecodeWorkspace`` of this shape holds; the KV pool budget
    sets them aside, since the workspace is allocated outside the pool."""
    num_rows = max_num_queries * max_index_width
    kv_row_bytes = HEAD_DIM * torch.bfloat16.itemsize
    return num_rows * (kv_row_bytes + _INT32_BYTES) + num_req_slots * _INT32_BYTES


class BF16DecodeWorkspace:
    """Backend-owned gather buffers for the BF16 decode path, allocated once at
    the shape ``bf16_decode_workspace_shape`` resolves and never regrown.

    Graph-captured gathers bind these addresses. A batch whose rows do not fit
    is gathered in query chunks that do (``queries_per_call``); only a single
    query wider than every row gets scratch, which is not kept.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        max_num_queries: int,
        max_index_width: int,
        num_req_slots: int,
    ):
        self.max_num_queries = max_num_queries
        self.max_index_width = max_index_width
        self._kv, self._indices = _allocate_rows(
            num_rows=max_num_queries * max_index_width, device=device
        )
        # One entry per request slot, not per reserved query: the rows of a
        # narrow layer hold more queries than those of the widest layer.
        self._lengths = torch.empty(num_req_slots, dtype=torch.int32, device=device)

    @property
    def nbytes(self) -> int:
        return sum(
            buffer.numel() * buffer.element_size()
            for buffer in (self._kv, self._indices, self._lengths)
        )

    def queries_per_call(self, *, num_queries: int, index_width: int) -> int:
        """Queries one gather may hold; at least 1, which may need scratch."""
        held = min(self._kv.shape[0] // index_width, self._lengths.shape[0])
        return max(1, min(num_queries, held))

    def get(
        self, *, num_queries: int, index_width: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(kv [Q * W, 1, D], indices [Q, W], lengths [Q])``; contents undefined.

        ``num_queries`` must not exceed ``queries_per_call``.
        """
        assert num_queries <= self.queries_per_call(
            num_queries=num_queries, index_width=index_width
        ), f"{num_queries} queries of width {index_width} overflow the workspace"
        num_rows = num_queries * index_width
        kv, indices = self._kv, self._indices
        if num_rows > kv.shape[0]:
            # One query wider than every row the KV pool budget set aside.
            kv, indices = _allocate_rows(num_rows=num_rows, device=kv.device)
        return (
            kv[:num_rows],
            indices[:num_rows].view(num_queries, index_width),
            self._lengths[:num_queries],
        )


def _allocate_rows(
    *, num_rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((num_rows, 1, HEAD_DIM), dtype=torch.bfloat16, device=device),
        torch.empty(num_rows, dtype=torch.int32, device=device),
    )


def bf16_sparse_decode(
    *,
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_lengths: Optional[torch.Tensor],
    workspace: BF16DecodeWorkspace,
    softmax_scale: float,
    head_dim_v: int,
    attn_sink: torch.Tensor,
) -> torch.Tensor:
    """Sparse attention with sink over BF16 SWA + compressed rows.

    ``q`` is ``[T, H, D]``; the metadata tensors are already matched to ``T``.
    Returns ``[T, H, head_dim_v]``.
    """
    num_queries = q.shape[0]
    if num_queries == 0:
        return q.new_empty((0, q.shape[1], head_dim_v))
    extra_width = 0 if extra_indices is None else extra_indices.shape[1]
    index_width = bf16_decode_index_width(
        swa_width=swa_indices.shape[1], extra_width=extra_width
    )
    chunk = workspace.queries_per_call(num_queries=num_queries, index_width=index_width)
    if chunk == num_queries:
        return _gather_and_attend(
            q=q,
            swa_cache=swa_cache,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            workspace=workspace,
            index_width=index_width,
            softmax_scale=softmax_scale,
            head_dim_v=head_dim_v,
            attn_sink=attn_sink,
        )
    # Queries attend independently, so per-chunk outputs concatenate to one call's.
    outputs = []
    for start in range(0, num_queries, chunk):
        rows = slice(start, start + chunk)
        outputs.append(
            _gather_and_attend(
                q=q[rows],
                swa_cache=swa_cache,
                swa_indices=swa_indices[rows],
                swa_lengths=swa_lengths[rows],
                extra_cache=extra_cache,
                extra_indices=None if extra_indices is None else extra_indices[rows],
                extra_lengths=None if extra_lengths is None else extra_lengths[rows],
                workspace=workspace,
                index_width=index_width,
                softmax_scale=softmax_scale,
                head_dim_v=head_dim_v,
                attn_sink=attn_sink,
            )
        )
    return torch.cat(outputs, dim=0)


def _gather_and_attend(
    *,
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_lengths: Optional[torch.Tensor],
    workspace: BF16DecodeWorkspace,
    index_width: int,
    softmax_scale: float,
    head_dim_v: int,
    attn_sink: torch.Tensor,
) -> torch.Tensor:
    # The module imports the CUDA-only flash_mla wheel; the workspace and its
    # sizing helpers above must stay importable without it.
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd

    kv, indices, lengths = workspace.get(
        num_queries=q.shape[0], index_width=index_width
    )
    gather_bf16_decode_workspace(
        swa_cache=swa_cache,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        workspace=kv,
        out_indices=indices,
        out_lengths=lengths,
    )
    o, _, _ = flash_mla_sparse_fwd(
        q=q,
        kv=kv,
        indices=indices.unsqueeze(1),
        sm_scale=softmax_scale,
        d_v=head_dim_v,
        attn_sink=attn_sink,
        topk_length=lengths,
    )
    return o
