"""Decode attention over the BF16 DeepSeek-V4 main KV.

FlashMLA's sparse decode kernel reads the FP8 layout only, so each query's
valid SWA rows and compressed rows are gathered into a BF16 workspace and
attended with ``flash_mla_sparse_fwd`` (the sparse prefill kernel): one softmax
over both sources plus the sink, as the FP8 decode call computes.
"""

from __future__ import annotations

from typing import Optional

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
    (init_flashmla_related) and c128 (init_compression_metadata); a mismatch
    only costs eager scratch.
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


def bf16_decode_workspace_bytes(*, max_num_queries: int, max_index_width: int) -> int:
    """Bytes ``BF16DecodeWorkspace.reserve`` holds; the KV pool budget sets them
    aside, since the workspace is allocated outside the pool."""
    num_rows = max_num_queries * max_index_width
    kv_row_bytes = HEAD_DIM * torch.bfloat16.itemsize
    return num_rows * (kv_row_bytes + _INT32_BYTES) + max_num_queries * _INT32_BYTES


class BF16DecodeWorkspace:
    """Backend-owned gather buffers for the BF16 decode path.

    Graph-captured gathers bind these addresses, so ``reserve`` (called from
    ``init_cuda_graph_state``, before the graphs are captured) pins them: a later
    request larger than the reservation (eager only: capture batches never
    exceed it) gets fresh scratch that is not kept. Unpinned buffers (CUDA
    graphs disabled) grow to the largest request instead.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._kv: Optional[torch.Tensor] = None
        self._indices: Optional[torch.Tensor] = None
        self._lengths: Optional[torch.Tensor] = None
        self._pinned = False

    def reserve(self, *, max_num_queries: int, max_index_width: int) -> int:
        """Pin buffers for ``max_num_queries`` queries; returns the bytes held."""
        self._kv, self._indices, self._lengths = self._allocate(
            num_rows=max_num_queries * max_index_width, num_queries=max_num_queries
        )
        self._pinned = True
        return sum(
            buffer.numel() * buffer.element_size()
            for buffer in (self._kv, self._indices, self._lengths)
        )

    def get(
        self, *, num_queries: int, index_width: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(kv [Q * W, 1, D], indices [Q, W], lengths [Q])``; contents undefined."""
        num_rows = num_queries * index_width
        kv, indices, lengths = self._kv, self._indices, self._lengths
        if kv is None or num_rows > kv.shape[0] or num_queries > lengths.shape[0]:
            if not self._pinned and kv is not None:
                # Grow each extent, so alternating batch shapes settle on one buffer.
                num_rows_held = max(num_rows, kv.shape[0])
                num_queries_held = max(num_queries, lengths.shape[0])
            else:
                num_rows_held, num_queries_held = num_rows, num_queries
            kv, indices, lengths = self._allocate(
                num_rows=num_rows_held, num_queries=num_queries_held
            )
            if not self._pinned:
                self._kv, self._indices, self._lengths = kv, indices, lengths
        return (
            kv[:num_rows],
            indices[:num_rows].view(num_queries, index_width),
            lengths[:num_queries],
        )

    def _allocate(
        self, *, num_rows: int, num_queries: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (num_rows, 1, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
            torch.empty(num_rows, dtype=torch.int32, device=self.device),
            torch.empty(num_queries, dtype=torch.int32, device=self.device),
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
    # The module imports the CUDA-only flash_mla wheel; the workspace and its
    # sizing helpers above must stay importable without it.
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd

    num_queries = q.shape[0]
    if num_queries == 0:
        return q.new_empty((0, q.shape[1], head_dim_v))
    extra_width = 0 if extra_indices is None else extra_indices.shape[1]
    index_width = bf16_decode_index_width(
        swa_width=swa_indices.shape[1], extra_width=extra_width
    )
    kv, indices, lengths = workspace.get(
        num_queries=num_queries, index_width=index_width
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
