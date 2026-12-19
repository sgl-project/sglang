"""Intel XPU DSA attention routes, behind the ``intel_xpu`` dsa impl.

The sparse route calls sgl-kernel-xpu's ``flash_mla_sparse_fwd`` directly on the
KV pool, so prefill, decode and the HiSparse prefill all share one kernel call.
The dense route stays for prefill batches whose KV fits inside the indexer's
top-k, where full causal attention computes the same function for less time.

Under DCP every batch takes the sparse route: each rank attends the slots it
owns of the global top-k and hands the model a partial plus its LSE to merge.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_dcp import localize_dcp_page_table

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        DSAMetadata,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# flash_mla_sparse_fwd fuses 8 q heads per workgroup and rejects anything else,
# so a TP size that leaves a non-multiple (GLM-5's 96 heads over TP8 gives 12)
# has to pad.
_Q_HEAD_GRANULARITY = 8

# The only d_v the sparse and dense MLA kernels are instantiated for.
_SUPPORTED_V_HEAD_DIM = 512

# flash_mla_sparse_fwd reports a natural-log LSE; the DCP merge of DSA partials
# reads base 2 (is_mla_dcp_lse_base_on_e).
_LOG2_E = 1.0 / math.log(2.0)


def dense_prefill_eligible(
    backend: DeepseekSparseAttnBackend, forward_batch: Optional[ForwardBatch]
) -> bool:
    """True iff this batch's prefill may skip the top-k and attend densely.

    Dense attention equals sparse attention only while every row's causal
    prefix fits in the indexer's top-k, which is what the threshold tracks
    (``model_hook`` seeds it from the model's ``index_topk``). Above it the two
    compute different functions and only the sparse one is DSA.
    """
    if backend.hisparse_coordinator is not None:
        # HiSparse keeps only the swapped-in top-k rows in the device buffer, so
        # the dense route's page-indexed block table cannot address them.
        return False
    if backend.attn_dcp_size > 1:
        # A rank holds only its shard of the KV, and the cross-rank merge is
        # defined over owned top-k slots.
        return False
    if (
        forward_batch is None
        or not forward_batch.forward_mode.is_extend_without_speculative()
        or forward_batch.seq_lens_cpu is None
        or forward_batch.seq_lens_cpu.numel() == 0
    ):
        # Target-verify, draft-extend and graph-state init keep the dense route
        # they ship with: their expanded metadata has not been validated against
        # the sparse kernel's ragged indices.
        return True
    max_kv_len = int(forward_batch.seq_lens_cpu.max())
    return max_kv_len <= envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()


def _pad_q_heads(q_all: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Widen q to a head count the sparse kernel accepts, returning the original."""
    num_tokens, num_heads, head_dim = q_all.shape
    if num_heads % _Q_HEAD_GRANULARITY == 0:
        return q_all, num_heads
    padded_heads = -(-num_heads // _Q_HEAD_GRANULARITY) * _Q_HEAD_GRANULARITY
    q_padded = q_all.new_zeros((num_tokens, padded_heads, head_dim))
    q_padded[:, :num_heads, :] = q_all
    return q_padded, num_heads


def forward_sparse(
    backend: DeepseekSparseAttnBackend,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse MLA attention over the top-k slots, read straight from the pool.

    ``page_table_1`` already holds flat KV slot ids with -1 in the unused tail
    (page size 1), which is exactly the kernel's index contract, so no gather,
    no masking pass and no per-row valid count is needed.
    """
    if topk_length is not None and topk_length.shape[0] != q_all.shape[0]:
        # Padding helpers normally keep metadata rows aligned with q rows;
        # fall back to full-width compute if they ever diverge.
        topk_length = None
    if (
        topk_length is not None
        and backend.dsa_index_topk is not None
        and page_table_1.shape[-1] < backend.dsa_index_topk
    ):
        # A table narrower than index_topk would let the kernel read past its
        # own row; topk_length is seqlens clipped to index_topk, not to width.
        topk_length = topk_length.clamp(max=page_table_1.shape[-1])

    o, _ = _sparse_fwd(q_all, kv_cache, page_table_1, sm_scale, v_head_dim, topk_length)
    return o


def _sparse_fwd(
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel call with q-head padding: output and natural-log LSE."""
    from sgl_kernel.attention import flash_mla_sparse_fwd

    assert v_head_dim == _SUPPORTED_V_HEAD_DIM, (
        f"intel_xpu sparse MLA needs v_head_dim {_SUPPORTED_V_HEAD_DIM}, got {v_head_dim}"
    )
    q_input, num_heads = _pad_q_heads(q_all)
    o, _, lse = flash_mla_sparse_fwd(
        q=q_input,
        kv=kv_cache,
        indices=page_table_1.unsqueeze(1),
        sm_scale=sm_scale,
        d_v=v_head_dim,
        topk_length=topk_length,
    )
    if num_heads != q_input.shape[1]:
        o, lse = o[:, :num_heads, :], lse[:, :num_heads]
    return o, lse


def forward_dcp_partial(
    backend: DeepseekSparseAttnBackend,
    layer: RadixAttention,
    kv_cache: torch.Tensor,
    q_all: torch.Tensor,
    page_table_1: torch.Tensor,
    topk_indices: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's partial over the top-k slots it owns, and its base-2 LSE.

    The index-K cache is replicated, so every rank selects the same global
    top-k; the owner rule then leaves each rank a disjoint share of it. q
    already carries the whole group's heads, gathered by the model, which also
    owns the merge.
    """
    rows, heads = q_all.shape[0], q_all.shape[1]
    if rows == 0:
        return (
            q_all.new_empty((0, heads, layer.v_head_dim)),
            q_all.new_empty((0, heads), dtype=torch.float32),
        )
    local_page_table, owned_counts = localize_dcp_page_table(
        backend._dcp_page_table_cache,
        metadata=backend.forward_metadata,
        layer_id=layer.layer_id,
        topk_indices=topk_indices,
        page_table=page_table_1[:rows].contiguous(),
        dcp_size=backend.attn_dcp_size,
        dcp_rank=backend.attn_dcp_rank,
    )
    o, lse = _sparse_fwd(
        q_all, kv_cache, local_page_table, layer.scaling, layer.v_head_dim, owned_counts
    )
    # A row with no owned slot must merge as zero output and -inf LSE; the
    # kernel's +inf LSE there would hand this rank the whole merge.
    o.masked_fill_((owned_counts == 0).view(-1, 1, 1), 0.0)
    lse = (lse * _LOG2_E).masked_fill_((owned_counts == 0).unsqueeze(-1), -math.inf)
    return o, lse


def forward_dense_prefill(
    backend: DeepseekSparseAttnBackend,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    metadata: DSAMetadata,
) -> torch.Tensor:
    """Full causal MLA prefill over every KV position, for short-context batches."""
    from sgl_kernel import flash_mla_prefill, flash_mla_prefill_get_workspace_size

    assert v_head_dim == _SUPPORTED_V_HEAD_DIM, (
        f"intel_xpu dense MLA needs v_head_dim {_SUPPORTED_V_HEAD_DIM}, got {v_head_dim}"
    )

    # (N_tokens, 1, D_ckv) from MLATokenToKVPool -> (N_pages, page_size, D_ckv)
    kv_paged = kv_cache.view(-1, backend.physical_page_size, kv_cache.shape[-1])
    seq_lens_k = metadata.cache_seqlens_int32

    # metadata.max_seq_len_k already bounds every row and is a host int, so
    # sizing the workspace off it keeps the forward free of a D2H sync.
    ws_size = flash_mla_prefill_get_workspace_size(
        metadata.max_seq_len_k, seq_lens_k.shape[0]
    )
    if backend.workspace_buffer is None:
        backend.workspace_buffer = torch.empty(
            ws_size, device=q_nope.device, dtype=torch.uint8
        )
    elif backend.workspace_buffer.numel() < ws_size:
        backend.workspace_buffer.resize_(ws_size)

    return flash_mla_prefill(
        q_nope,
        q_rope,
        kv_paged,
        metadata.cu_seqlens_q,
        seq_lens_k,
        metadata.max_seq_len_q,
        metadata.real_page_table,
        backend.workspace_buffer,
        sm_scale,
        causal=True,
        num_kv_splits=1,
    )


def forward_extend(
    backend: DeepseekSparseAttnBackend,
    layer: RadixAttention,
    metadata: DSAMetadata,
    kv_cache: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    q_all: Optional[torch.Tensor],
    page_table_1: Optional[torch.Tensor],
    topk_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if backend.xpu_dense_prefill_eligible:
        return forward_dense_prefill(
            backend,
            q_nope=q_nope,
            q_rope=q_rope,
            kv_cache=kv_cache,
            sm_scale=layer.scaling,
            v_head_dim=layer.v_head_dim,
            metadata=metadata,
        )
    assert page_table_1 is not None, "intel_xpu sparse prefill needs a top-k page table"
    if q_all is None:
        q_all = concat_mla_absorb_q_general(q_nope, q_rope)
    if backend.attn_dcp_size > 1:
        return forward_dcp_partial(
            backend, layer, kv_cache, q_all, page_table_1, topk_indices
        )
    return forward_sparse(
        backend,
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        sm_scale=layer.scaling,
        v_head_dim=layer.v_head_dim,
        topk_length=metadata.dsa_cache_seqlens_int32,
    )


def forward_decode(
    backend: DeepseekSparseAttnBackend,
    layer: RadixAttention,
    metadata: DSAMetadata,
    kv_cache: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    q_all: Optional[torch.Tensor],
    page_table_1: torch.Tensor,
    topk_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if q_all is None:
        q_all = concat_mla_absorb_q_general(q_nope, q_rope)
    if backend.attn_dcp_size > 1:
        return forward_dcp_partial(
            backend, layer, kv_cache, q_all, page_table_1, topk_indices
        )
    return forward_sparse(
        backend,
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        sm_scale=layer.scaling,
        v_head_dim=layer.v_head_dim,
        topk_length=metadata.dsa_cache_seqlens_int32,
    )
