# Copyright 2025 XunhaoLai. All rights reserved.

import logging
from typing import Callable, List, Optional, Tuple, Union

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.index import topk_index_reduce
from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.common.utils import get_cu_seqblocks
from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
    flash_decode_with_topk_idx,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.grouped_verify_fp8_sm90 import (
    grouped_verify_sparse_decode_fp8_sm90,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
    flash_decode_with_gqa_share_sparse,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.verify_topk_idx import (
    verify_topk_idx,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.flash_with_topk_idx import (
    flash_prefill_with_topk_index,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse import (
    flash_prefill_with_gqa_share_sparse,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    UnionTileFp8Plan,
    flash_prefill_union_tile_fp8_sm90,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse_ops.sm90_sparse_attn import (
    NUM_DRAFT as SM90_VERIFY_NUM_DRAFT,
)
from sglang.srt.layers.attention.minimax_sparse_ops.sm90_sparse_attn import (
    Sm90Fp8PrefillWorkspace,
    Sm90VerifyWorkspace,
)
from sglang.srt.utils import is_gfx95_supported, is_hip

_use_aiter_gfx95 = envs.SGLANG_USE_AITER.get() and is_hip() and is_gfx95_supported()

logger = logging.getLogger(__name__)
_msa_fallback_warned = False
_gluon_fallback_warned = False


def _num_kv_heads(k_cache) -> int:
    if isinstance(k_cache, Nvfp4Cache):
        return k_cache.num_heads
    return k_cache.shape[1]


def _warn_msa_fallback(err: Exception) -> None:
    global _msa_fallback_warned
    if _msa_fallback_warned:
        return
    logger.warning(
        "MiniMax MSA backend is unavailable (%s); falling back to Triton sparse attention.",
        err,
    )
    _msa_fallback_warned = True


def _warn_gluon_fallback(msg: str) -> None:
    global _gluon_fallback_warned
    if _gluon_fallback_warned:
        return
    logger.warning(
        "MiniMax Gluon sparse prefill is unavailable (%s); falling back to Triton "
        "sparse attention.",
        msg,
    )
    _gluon_fallback_warned = True


def _all_unit_scales(*scales: Optional[float]) -> bool:
    return all(s is None or s == 1.0 for s in scales)


def _is_fp8_e4m3(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.float8_e4m3fn for t in tensors)


def _is_bf16(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.bfloat16 for t in tensors)


def _sm90_cache_layout_ok(*caches: torch.Tensor) -> bool:
    # [slots, 1 head, 128] with contiguous slots: what the SM90 kernels index
    return all(
        c.dim() == 3 and c.shape[1:] == (1, 128) and c.is_contiguous() for c in caches
    )


def _sm90_prefill_route(
    *,
    workspace: Optional[Sm90Fp8PrefillWorkspace],
    q: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_cache: torch.Tensor,
    cached_topk_idx: Optional[torch.Tensor],
    disable_index_value: bool,
    sink: Optional[torch.Tensor],
    idx_sink: Optional[torch.Tensor],
    loc_mapping: Optional[torch.Tensor],
    use_msa: bool,
    cu_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scales: tuple,
) -> Optional[UnionTileFp8Plan]:
    """The SM90 kernels' plan for this call, or None for the generic path.

    The config-level gate ran at backend init; these vary per layer or per batch.
    """
    if not (
        cached_topk_idx is None
        and not use_msa
        and disable_index_value
        and sink is None
        and idx_sink is None
        and loc_mapping is None
    ):
        return None
    if not _all_unit_scales(*scales):
        return None
    if not _is_bf16(q, idx_q):
        return None
    if not _sm90_cache_layout_ok(k_cache, v_cache, idx_k_cache):
        return None
    if not _is_fp8_e4m3(k_cache, v_cache, idx_k_cache):
        return None
    if workspace is None:
        return None
    return workspace.plan(
        num_tokens=q.shape[0],
        batch=cu_seqlens.shape[0] - 1,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )


def _sm90_verify_call_ok(
    *,
    num_rows: int,
    packed_queries: int,
    cached_topk_idx: Optional[torch.Tensor],
    topk_out: Optional[torch.Tensor],
    dense_main_attn_fn: Optional[Callable],
    hisparse_swap_in_fn: Optional[Callable],
    indexer_cp,
    verify_num_draft: Optional[int],
    use_msa: bool,
    disable_index_value: bool,
    sink: Optional[torch.Tensor],
    idx_sink: Optional[torch.Tensor],
    scales: tuple,
    q: torch.Tensor,
    idx_q: torch.Tensor,
    caches: tuple,
    seq_lens: torch.Tensor,
) -> bool:
    # Shape, dtype and flag checks only (no tensor values): safe under CUDA-graph capture.
    return (
        _is_fp8_e4m3(*caches)
        and _sm90_cache_layout_ok(*caches)
        and _is_bf16(q, idx_q)
        and seq_lens.is_contiguous()
        and packed_queries == SM90_VERIFY_NUM_DRAFT
        and num_rows % SM90_VERIFY_NUM_DRAFT == 0
        and cached_topk_idx is None
        and topk_out is None
        and dense_main_attn_fn is None
        and hisparse_swap_in_fn is None
        and indexer_cp is None
        and verify_num_draft is None
        and not use_msa
        and disable_index_value
        and sink is None
        and idx_sink is None
        and _all_unit_scales(*scales)
    )


def minimax_sparse_prefill(
    q: torch.Tensor,  # [total_extend_tokens, num_q_heads, qk_head_dim]
    k_cache: torch.Tensor,  # [max_slots, num_kv_heads, head_dim] (paged main)
    v_cache: torch.Tensor,  # [max_slots, num_kv_heads, head_dim] (paged main)
    sink: Optional[torch.Tensor],  # [num_q_heads, qk_head_dim]
    idx_q: torch.Tensor,  # [total_extend_tokens, num_idx_heads, idx_head_dim]
    idx_k_cache: torch.Tensor,  # [max_slots, 1, idx_head_dim] (paged index)
    idx_v_cache: Optional[
        torch.Tensor
    ],  # [max_slots, 1, idx_head_dim] (paged index); None when disable_index_value
    idx_sink: Optional[torch.Tensor],  # [num_idx_heads, idx_head_dim]
    req_to_token: torch.Tensor,  # [max_reqs, max_kv_len]
    slot_ids: torch.Tensor,  # [batch_size, ]
    cu_seqlens: torch.Tensor,  # [batch_size + 1, ] (Q-side cumulative)
    seq_lens: torch.Tensor,  # [batch_size, ] total K length (prefix + chunk)
    prefix_lens: torch.Tensor,  # [batch_size, ]
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_size_q: int,
    block_size_k: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: Optional[float] = None,
    idx_sm_scale: Optional[float] = None,
    score_type: str = "max",
    disable_index_value: bool = False,
    use_msa: bool = False,
    cu_seqblocks_q: Optional[torch.Tensor] = None,
    max_seqblock_q: Optional[int] = None,
    all_seqblock_q: Optional[int] = None,
    seqlens_cpu: Optional[List[int]] = None,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    idx_q_scale: Optional[float] = None,
    idx_k_scale: Optional[float] = None,
    idx_v_scale: Optional[float] = None,
    cached_topk_idx: Optional[torch.Tensor] = None,
    return_topk_idx: bool = False,
    loc_mapping: Optional[torch.Tensor] = None,
    page_size: int = 1,
    seq_lens_cpu: Optional[torch.Tensor] = None,
    # The o_proj's fp8_input_quant_format: Gluon may return O as (fp8, scale) for it.
    out_quant: str = "",
    # Backend-resolved SM90 config gate (sm90_sparse_attn.resolve_sm90_sparse_attn).
    sm90_union_prefill: bool = False,
    # Scratch of the fp8-cache SM90 prefill; None keeps fp8 caches on the generic path.
    sm90_prefill_workspace: Optional[Sm90Fp8PrefillWorkspace] = None,
):
    """Run MiniMax-M3 sparse prefill.

    Index cache: when ``cached_topk_idx`` is given, skip Step 1
    (the flash-index attention + top-k selection) and reuse the provided top-k
    indices for Step 3's sparse attention. When ``return_topk_idx`` is True, the
    reduced top-k tensor is returned as a third element so the caller can cache
    it for later skip layers. Only valid for ``disable_index_value`` layers
    (idx_o is None there, so skipping the indexer has no output side effect).

    ``cu_seqblocks_q``, ``max_seqblock_q``, and ``all_seqblock_q`` are optional
    precomputed query-block metadata shared by the index and value sparse
    kernels. Supplying them avoids recomputing the same block layout twice.
    ``seqlens_cpu`` (host copy of ``torch.diff(cu_seqlens)``) is forwarded to
    ``get_cu_seqblocks`` to avoid a per-layer device sync when it recomputes.

    ``seq_lens_cpu`` (host copy of ``seq_lens``, i.e. prefix + current chunk
    per request) is only consumed by the env-gated Gluon prefill path for
    sync-free scratch-page sizing; ``None`` disables that path.
    """
    fp8_plan = None
    if sm90_union_prefill:
        fp8_plan = _sm90_prefill_route(
            workspace=sm90_prefill_workspace,
            q=q,
            idx_q=idx_q,
            k_cache=k_cache,
            v_cache=v_cache,
            idx_k_cache=idx_k_cache,
            cached_topk_idx=cached_topk_idx,
            disable_index_value=disable_index_value,
            sink=sink,
            idx_sink=idx_sink,
            loc_mapping=loc_mapping,
            use_msa=use_msa,
            cu_seqlens=cu_seqlens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            scales=(q_scale, k_scale, v_scale, idx_q_scale, idx_k_scale),
        )
    if fp8_plan is not None:
        o, topk_idx = flash_prefill_union_tile_fp8_sm90(
            q=q,
            idx_q=idx_q,
            k_cache=k_cache,
            v_cache=v_cache,
            idx_k_cache=idx_k_cache,
            req_to_token=req_to_token,
            slot_ids=slot_ids,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            sm_scale=sm_scale if sm_scale is not None else q.shape[-1] ** -0.5,
            scratch=sm90_prefill_workspace.scratch,
            plan=fp8_plan,
        )
        if return_topk_idx:
            return None, o, topk_idx
        return None, o

    if cu_seqblocks_q is None or max_seqblock_q is None or all_seqblock_q is None:
        cu_seqblocks_q, max_seqblock_q, all_seqblock_q, _, _, _ = get_cu_seqblocks(
            cu_seqlens, max_seqlen_q, block_size_q, block_size_k, seqlens_cpu
        )

    # All seqlen is less than topk, use full attention
    if cached_topk_idx is not None:
        # Index cache hit: reuse a prior sparse layer's reduced
        # top-k, skipping Step 1 (flash-index attention + top-k) and Step 2
        # (reduce). idx_o is unused downstream for disable_index_value layers.
        idx_o = None
        topk_idx = cached_topk_idx
    else:
        # Step 1: Flash attention with topk index (using index head)
        idx_o, topk_idx = flash_prefill_with_topk_index(
            q=idx_q,
            k_cache=idx_k_cache,
            v_cache=idx_v_cache,
            sink=idx_sink,
            req_to_token=req_to_token,
            slot_ids=slot_ids,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            block_size_q=block_size_q,
            block_size_k=block_size_k,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm_scale=idx_sm_scale,
            score_type=score_type,
            disable_index_value=disable_index_value,
            cu_seqblocks_q=cu_seqblocks_q,
            max_seqblock_q=max_seqblock_q,
            all_seqblock_q=all_seqblock_q,
            page_size=page_size,
            q_scale=idx_q_scale,
            k_scale=idx_k_scale,
            v_scale=idx_v_scale,
        )
        # Step 2: Reduce topk idx if num_idx_heads > num_kv_heads
        num_idx_heads = idx_q.shape[1]
        num_kv_heads = _num_kv_heads(k_cache)
        idx_group_size = num_idx_heads // num_kv_heads
        if idx_group_size > 1:
            topk_idx = topk_index_reduce(
                topk_idx.view(num_kv_heads, idx_group_size, -1, topk), dim=1
            )

    # Reduced top-k cached by the caller for subsequent skip layers.
    reduced_topk_idx = topk_idx
    # Step 3: Sparse attention using topk index (main head). The Gluon and
    # MSA paths only replace this step; the indexer above is unchanged. MSA has
    # no attn-sink input, so keep the Triton path when sink is present.
    o = None
    if (
        _use_aiter_gfx95
        and envs.SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL.get()
        # the scratch gather reads pool slots without the HiSparse remap
        and loc_mapping is None
    ):
        from sglang.kernels.ops.attention.minimax_sparse.prefill.gluon_prefill import (
            GluonPrefillUnavailableError,
            can_use_gluon_prefill,
            gluon_sparse_prefill,
        )

        if can_use_gluon_prefill(
            q,
            k_cache,
            v_cache,
            sink,
            block_size_k,
            seq_lens_cpu,
            q_scale,
            k_scale,
            v_scale,
        ):
            try:
                o = gluon_sparse_prefill(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    topk_idx=topk_idx,
                    req_to_token=req_to_token,
                    req_pool_indices=slot_ids,
                    cu_seqlens=cu_seqlens,
                    seq_lens=seq_lens,
                    prefix_lens=prefix_lens,
                    seq_lens_cpu=seq_lens_cpu,
                    block_size_k=block_size_k,
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    out_quant=out_quant,
                    q_lens_cpu=seqlens_cpu,
                )
            except GluonPrefillUnavailableError as err:
                if isinstance(k_cache, Nvfp4Cache):
                    raise
                _warn_gluon_fallback(str(err))
        elif not isinstance(k_cache, Nvfp4Cache):
            _warn_gluon_fallback("unsupported batch/cache layout or dtype")
    if o is None and isinstance(k_cache, Nvfp4Cache):
        raise NotImplementedError(
            "NVFP4 KV sparse prefill runs only on the gfx950 Gluon path (SGLANG_USE_AITER=1, "
            "SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL=1, no HiSparse); otherwise serve with "
            "SGLANG_MINIMAX_M3_AMD_KV_FORMAT=fp8"
        )
    if o is None and use_msa and sink is None and loc_mapping is None:
        from .msa import MSAUnavailableError, msa_sparse_prefill_main

        try:
            o = msa_sparse_prefill_main(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                topk_idx=topk_idx,
                req_to_token=req_to_token,
                slot_ids=slot_ids,
                cu_seqlens=cu_seqlens,
                seq_lens=seq_lens,
                prefix_lens=prefix_lens,
                block_size_k=block_size_k,
                sm_scale=sm_scale,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
            )
        except MSAUnavailableError as err:
            _warn_msa_fallback(err)
            o = flash_prefill_with_gqa_share_sparse(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                sink=sink,
                req_to_token=req_to_token,
                slot_ids=slot_ids,
                topk_idx=topk_idx,
                block_size_q=block_size_q,
                block_size_k=block_size_k,
                cu_seqlens=cu_seqlens,
                seq_lens=seq_lens,
                prefix_lens=prefix_lens,
                max_seqlen_q=max_seqlen_q,
                sm_scale=sm_scale,
                cu_seqblocks_q=cu_seqblocks_q,
                max_seqblock_q=max_seqblock_q,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                loc_mapping=loc_mapping,
            )
    elif o is None:
        o = flash_prefill_with_gqa_share_sparse(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            sink=sink,
            req_to_token=req_to_token,
            slot_ids=slot_ids,
            topk_idx=topk_idx,
            block_size_q=block_size_q,
            block_size_k=block_size_k,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            max_seqlen_q=max_seqlen_q,
            sm_scale=sm_scale,
            cu_seqblocks_q=cu_seqblocks_q,
            max_seqblock_q=max_seqblock_q,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            loc_mapping=loc_mapping,
        )
    if return_topk_idx:
        return idx_o, o, reduced_topk_idx
    return idx_o, o


def minimax_sparse_decode(
    q: torch.Tensor,  # [batch_size, num_q_heads, qk_head_dim]
    sink: Optional[torch.Tensor],  # [num_q_heads, qk_head_dim]
    k_cache: torch.Tensor,  # [max_slots, num_kv_heads, head_dim] (paged)
    v_cache: torch.Tensor,  # [max_slots, num_kv_heads, head_dim] (paged)
    idx_q: torch.Tensor,  # [batch_size, num_idx_heads, idx_head_dim], num_idx_heads >= num_kv_heads
    idx_sink: Optional[torch.Tensor],  # [num_idx_heads, idx_head_dim]
    idx_k_cache: torch.Tensor,  # [max_slots, 1, idx_head_dim] (paged)
    idx_v_cache: Optional[
        torch.Tensor
    ],  # [max_slots, 1, idx_head_dim] (paged); None when disable_index_value
    req_to_token: torch.Tensor,  # [max_reqs, max_kv_len]
    slot_ids: torch.Tensor,  # [batch_size, ]
    seq_lens: torch.Tensor,  # [batch_size, ]
    max_seqlen: int,  # max of seq_lens, passed from caller to avoid sync during CUDA graph capture
    block_size_q: int,  # useless for now, will always be 1
    block_size_k: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: Optional[float] = None,
    idx_sm_scale: Optional[float] = None,
    score_type: str = "max",
    disable_index_value: bool = False,
    dense_main_attn_fn: Optional[Callable] = None,
    page_size: int = 1,
    use_msa: bool = False,
    msa_kv_indices: Optional[
        torch.Tensor
    ] = None,  # per-forward MSA page table (cached)
    msa_plan=None,  # per-forward MSA fmha_sm100 plan (cached)
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    idx_q_scale: Optional[float] = None,
    idx_k_scale: Optional[float] = None,
    idx_v_scale: Optional[float] = None,
    cached_topk_idx: Optional[torch.Tensor] = None,
    topk_out: Optional[torch.Tensor] = None,
    hisparse_swap_in_fn: Optional[Callable] = None,
    indexer_cp=None,
    packed_queries: int = 1,  # consecutive rows sharing one request (EAGLE verify)
    verify_num_draft: Optional[int] = None,  # rows = reqs x num_draft, one slot per req
    # The o_proj's fp8_input_quant_format: O may come back as (fp8, scale) for it.
    out_quant: str = "",
    # Set by the backend when its config passed the SM90 grouped-verify gate.
    sm90_verify_workspace: Optional[Sm90VerifyWorkspace] = None,
) -> Tuple[
    Optional[torch.Tensor], Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
]:
    # Index top-k sharing for DECODE. A group's source layer passes ``topk_out``
    # (a persistent buffer) and publishes its reduced top-k there; the group's
    # skip layers pass that buffer back as ``cached_topk_idx`` and skip Step 1
    # (flash-index decode + top-k) and Step 2 (reduce) entirely, never reading
    # idx_k_cache. Only valid for disable_index_value layers on the
    # non-dense-main path (idx_o is None there). All-device: CUDA-graph safe.

    use_sm90 = sm90_verify_workspace is not None and _sm90_verify_call_ok(
        num_rows=q.shape[0],
        packed_queries=packed_queries,
        cached_topk_idx=cached_topk_idx,
        topk_out=topk_out,
        dense_main_attn_fn=dense_main_attn_fn,
        hisparse_swap_in_fn=hisparse_swap_in_fn,
        indexer_cp=indexer_cp,
        verify_num_draft=verify_num_draft,
        use_msa=use_msa,
        disable_index_value=disable_index_value,
        sink=sink,
        idx_sink=idx_sink,
        scales=(q_scale, k_scale, v_scale, idx_q_scale, idx_k_scale),
        q=q,
        idx_q=idx_q,
        caches=(k_cache, v_cache, idx_k_cache),
        seq_lens=seq_lens,
    )
    if use_sm90:
        return None, _sm90_grouped_verify(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            idx_q=idx_q,
            idx_k_cache=idx_k_cache,
            req_to_token=req_to_token,
            slot_ids=slot_ids,
            seq_lens=seq_lens,
            max_seqlen=max_seqlen,
            block_size_k=block_size_k,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm_scale=sm_scale,
            idx_sm_scale=idx_sm_scale,
            page_size=page_size,
            workspace=sm90_verify_workspace,
        )

    # Without a head reduction the verify indexer's top-k is the published one.
    topk_direct_out = (
        topk_out
        if dense_main_attn_fn is None and idx_q.shape[1] == _num_kv_heads(k_cache)
        else None
    )
    if cached_topk_idx is not None:
        idx_o = None
        real_seq_lens = None
        topk_idx = cached_topk_idx
        _skip_reduce = True
    elif (
        indexer_cp is not None
        and disable_index_value
        and idx_sink is None
        and score_type == "max"
        and block_size_k == 128
        and topk == 16
        and dense_main_attn_fn is None
        and indexer_cp.supports(
            idx_q,
            idx_k_cache,
            max_seqlen,
            req_to_token,
            packed_queries=packed_queries,
            local_blocks=local_blocks,
        )
    ):
        idx_o = real_seq_lens = None
        topk_idx = indexer_cp(
            idx_q,
            idx_k_cache,
            req_to_token,
            slot_ids,
            seq_lens,
            max_seqlen,
            init_blocks,
            local_blocks,
            idx_sm_scale,
            idx_q_scale,
            idx_k_scale,
            packed_queries=packed_queries,
        )
        _skip_reduce = True
    elif (
        verify_num_draft is not None
        and idx_q.shape[0] % verify_num_draft == 0
        and idx_sink is None
        and disable_index_value
        and dense_main_attn_fn is None
        and score_type == "max"
    ):
        _skip_reduce = False
        idx_o = None
        topk_idx = verify_topk_idx(
            q=idx_q,
            k_cache=idx_k_cache,
            req_to_token=req_to_token,
            seq_lens=seq_lens,
            max_seqlen=max_seqlen,
            slot_ids=slot_ids,
            num_draft=verify_num_draft,
            block_size=block_size_k,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm_scale=idx_sm_scale,
            q_scale=idx_q_scale,
            k_scale=idx_k_scale,
            topk_idx_out=topk_direct_out,
            page_size=page_size,
        )
    else:
        _skip_reduce = False
        # Step 1: Flash decode with topk index (using index head). When the dense main
        # attention is used, the indexer emits the page table directly (fused
        # transform) instead of block ids, plus the per-query effective KV length.
        idx_o, topk_idx, real_seq_lens = flash_decode_with_topk_idx(
            q=idx_q,
            sink=idx_sink,
            k_cache=idx_k_cache,
            v_cache=idx_v_cache,
            req_to_token=req_to_token,
            seq_lens=seq_lens,
            max_seqlen=max_seqlen,
            slot_ids=slot_ids,
            block_size=block_size_k,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm_scale=idx_sm_scale,
            score_type=score_type,
            disable_index_value=disable_index_value,
            use_dense_main_attn=dense_main_attn_fn is not None,
            page_size=page_size,
            q_scale=idx_q_scale,
            k_scale=idx_k_scale,
            v_scale=idx_v_scale,
        )
    num_idx_heads = idx_q.shape[1]
    num_kv_heads = _num_kv_heads(k_cache)
    idx_group_size = num_idx_heads // num_kv_heads
    assert dense_main_attn_fn is None or (
        cached_topk_idx is None and topk_out is None
    ), "index top-k sharing is not available on the dense main-attention path"
    if dense_main_attn_fn is not None:
        # topk_idx is the page table; real_seq_lens is the per-query cache_seqlens
        assert idx_group_size == 1
        o = dense_main_attn_fn(q, topk_idx, real_seq_lens)
    else:
        # Step 2: Reduce topk idx if num_idx_heads > num_kv_heads
        if idx_group_size > 1 and not _skip_reduce:
            topk_idx = topk_index_reduce(
                topk_idx.view(num_kv_heads, idx_group_size, -1, topk), dim=1
            )
        if topk_out is not None:
            # Publish the group's selection to the persistent buffer the skip
            # layers read (fixed address -> CUDA-graph safe).
            if topk_out.shape != topk_idx.shape:
                raise ValueError(
                    f"topk_out shape {tuple(topk_out.shape)} does not match "
                    f"reduced top-k shape {tuple(topk_idx.shape)}"
                )
            if topk_idx is not topk_out:
                topk_out.copy_(topk_idx)
        hisparse_slots = (
            hisparse_swap_in_fn(topk_idx) if hisparse_swap_in_fn is not None else None
        )
        # Step 3: Sparse attention using topk index (main head). The MSA path
        # only replaces this step; keep the Triton path when sink is present.
        if use_msa and sink is None and hisparse_slots is None:
            from .msa import MSAUnavailableError, msa_sparse_decode_main

            try:
                o = msa_sparse_decode_main(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    topk_idx=topk_idx,
                    req_to_token=req_to_token,
                    slot_ids=slot_ids,
                    seq_lens=seq_lens,
                    block_size_k=block_size_k,
                    sm_scale=sm_scale,
                    kv_indices=msa_kv_indices,
                    plan=msa_plan,
                    q_scale=q_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
            except MSAUnavailableError as err:
                _warn_msa_fallback(err)
                o = flash_decode_with_gqa_share_sparse(
                    q=q,
                    sink=sink,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    req_to_token=req_to_token,
                    seq_lens=seq_lens,
                    slot_ids=slot_ids,
                    block_size=block_size_k,
                    topk_idx=topk_idx,
                    sm_scale=sm_scale,
                    page_size=page_size,
                    q_scale=q_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    hisparse_slots=hisparse_slots,
                    out_quant=out_quant,
                )
        else:
            o = flash_decode_with_gqa_share_sparse(
                q=q,
                sink=sink,
                k_cache=k_cache,
                v_cache=v_cache,
                req_to_token=req_to_token,
                seq_lens=seq_lens,
                slot_ids=slot_ids,
                block_size=block_size_k,
                topk_idx=topk_idx,
                sm_scale=sm_scale,
                page_size=page_size,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                hisparse_slots=hisparse_slots,
                out_quant=out_quant,
            )
    return idx_o, o


def _sm90_grouped_verify(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    slot_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seqlen: int,
    block_size_k: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: Optional[float],
    idx_sm_scale: Optional[float],
    page_size: int,
    workspace: Sm90VerifyWorkspace,
) -> torch.Tensor:
    o, _ = grouped_verify_sparse_decode_fp8_sm90(
        q=q,
        idx_q=idx_q,
        k_cache=k_cache,
        v_cache=v_cache,
        idx_k_cache=idx_k_cache,
        req_to_token=req_to_token,
        seq_lens=seq_lens,
        slot_ids=slot_ids,
        max_seqlen=max_seqlen,
        sm_scale=sm_scale if sm_scale is not None else q.shape[-1] ** -0.5,
        buffers=workspace.buffers(q.shape[0]),
    )
    return o
