"""Intel XPU DSA attention routes, behind the ``intel_xpu`` dsa impl.

The sparse route calls sgl-kernel-xpu's ``flash_mla_sparse_fwd`` directly on the
KV pool, so prefill, decode and the HiSparse prefill all share one kernel call.
The dense route stays for prefill batches whose KV fits inside the indexer's
top-k, where full causal attention computes the same function for less time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.srt.environ import envs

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
    from sgl_kernel.attention import flash_mla_sparse_fwd

    assert v_head_dim == _SUPPORTED_V_HEAD_DIM, (
        f"intel_xpu sparse MLA needs v_head_dim {_SUPPORTED_V_HEAD_DIM}, got {v_head_dim}"
    )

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

    q_input, num_heads = _pad_q_heads(q_all)
    o, _, _ = flash_mla_sparse_fwd(
        q=q_input,
        kv=kv_cache,
        indices=page_table_1.unsqueeze(1),
        sm_scale=sm_scale,
        d_v=v_head_dim,
        topk_length=topk_length,
    )
    return o[:, :num_heads, :] if num_heads != q_input.shape[1] else o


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
    forward_batch: ForwardBatch,
    metadata: DSAMetadata,
    kv_cache: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    q_all: Optional[torch.Tensor],
    page_table_1: Optional[torch.Tensor],
) -> torch.Tensor:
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
) -> torch.Tensor:
    if q_all is None:
        q_all = concat_mla_absorb_q_general(q_nope, q_rope)
    return forward_sparse(
        backend,
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=page_table_1,
        sm_scale=layer.scaling,
        v_head_dim=layer.v_head_dim,
        topk_length=metadata.dsa_cache_seqlens_int32,
    )
