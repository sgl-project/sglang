"""Fused replay-metadata refresh for the draft steps of the DSA multi-step backend.

``DeepseekSparseAttnMultiStepBackend`` refreshes the replay metadata of draft steps
2..K-1 from step 1 with ``_copy_replay_metadata_from_sibling``: one base copy plus
about ten small copies per step, each a CUDA-graph memcpy node. ``fused_sibling_copy``
writes the same bytes to the same places with one ``fused_metadata_copy_multi`` launch
per three steps plus one ``try_small_copy`` launch for all the derived copies.

Opt-in with ``SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY``; any precondition that
does not hold leaves the original per-step path in charge.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from sglang.srt.environ import envs


def _derived_pairs(
    backend, metadata, src_metadata, bs
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """The (dst, src) copies ``_copy_replay_metadata_from_sibling`` issues after the
    base copy, in its order (CUDA, decode)."""
    pairs = []
    if metadata.paged_mqa_schedule_metadata is not None:
        pairs.append(
            (
                metadata.paged_mqa_schedule_metadata,
                src_metadata.paged_mqa_schedule_metadata,
            )
        )
    if metadata.topk_v2_plan is not None:
        pairs.append((metadata.topk_v2_plan, src_metadata.topk_v2_plan))
    seqlens_32_2d = metadata.cache_seqlens_int32.contiguous().view(bs, 1)
    if metadata.paged_mqa_ctx_lens_2d is None:
        object.__setattr__(metadata, "paged_mqa_ctx_lens_2d", seqlens_32_2d)
    else:
        pairs.append((metadata.paged_mqa_ctx_lens_2d, seqlens_32_2d))
    if backend.dsa_index_kpool <= 1:
        return pairs
    for name in (
        "pooled_cache_seqlens_int32",
        "pooled_real_page_table",
        "pooled_paged_mqa_schedule_metadata",
        "pooled_topk_v2_plan",
    ):
        dst = getattr(metadata, name)
        if dst is not None:
            pairs.append((dst, getattr(src_metadata, name)))
    dst_plan, src_plan = metadata.kpool_write_plan, src_metadata.kpool_write_plan
    if dst_plan is None:
        return pairs
    for name in ("req", "write_start", "tail_logical_start", "write_loc"):
        pairs.append((getattr(dst_plan, name), getattr(src_plan, name)))
    for name in (
        "pool_seqlens_per_q",
        "seqlens_per_q",
        "pool_schedule_metadata",
        "effective_n_per_batch",
        "pool_topk_v2_plan",
    ):
        dst = getattr(dst_plan, name)
        if dst is not None:
            pairs.append((dst, getattr(src_plan, name)))
    return pairs


def _base_dsts(metadata, precomputed):
    return (
        metadata.cache_seqlens_int32,
        metadata.cu_seqlens_k,
        metadata.page_table_1,
        metadata.dsa_cache_seqlens_int32,
        metadata.dsa_cu_seqlens_k,
        metadata.real_page_table if precomputed.real_page_table is not None else None,
        None,
        None,
    )


def fused_sibling_copy(
    first, siblings: Sequence, bs: int, precomputed, forward_mode
) -> bool:
    """Refresh the replay metadata of ``siblings`` from ``first`` (already refreshed
    for this replay) in two launches.

    Returns False, having done nothing, when any precondition of the original fast
    path or of the fused kernels does not hold; the caller then runs the original
    per-sibling path.
    """
    if not envs.SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY.get() or not siblings:
        return False
    from sglang.srt.utils import is_cuda, is_hip

    if not is_cuda() or is_hip() or not forward_mode.is_decode_or_idle():
        return False
    if precomputed.flashmla_metadata is not None:
        return False
    src_md = first.decode_cuda_graph_metadata.get(bs)
    if src_md is None or first.forward_metadata is not src_md:
        return False
    mds = []
    for b in siblings:
        md = b.decode_cuda_graph_metadata.get(bs)
        if md is None or not b._sibling_replay_metadata_compatible(md, src_md):
            return False
        mds.append(md)
    # One geometry per launch in the multi kernel: every destination must share it.
    has_pt1 = {md.page_table_1 is not None for md in mds}
    if len(has_pt1) != 1:
        return False
    if has_pt1.pop():
        if precomputed.page_indices is None:
            return False
        if len({md.page_table_1.shape[1] for md in mds}) != 1 or any(
            md.page_table_1.stride(1) != 1 for md in mds
        ):
            return False
    elif precomputed.page_indices is not None:
        return False
    if precomputed.real_page_table is not None:
        if any(md.real_page_table is None for md in mds):
            return False
        if len({md.real_page_table.stride(0) for md in mds}) != 1:
            return False

    from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
        fused_metadata_copy_multi_cuda,
    )
    from sglang.kernels.ops.memory.small_copy import try_small_copy

    for b in siblings:
        b.set_dsa_prefill_impl(forward_batch=None)
    # Base buffers: three destinations per launch (a short last group repeats its
    # last destination: same thread, same value, same address).
    for i in range(0, len(mds), 3):
        group = list(mds[i : i + 3])
        while len(group) < 3:
            group.append(group[-1])
        dst_args = []
        for md in group:
            dst_args += list(_base_dsts(md, precomputed))
        fused_metadata_copy_multi_cuda(
            precomputed.cache_seqlens,
            precomputed.cu_seqlens_k,
            precomputed.page_indices,
            precomputed.dsa_cache_seqlens,
            precomputed.dsa_cu_seqlens_k,
            precomputed.real_page_table,
            None,
            None,
            *dst_args,
            bs,
            precomputed.max_len,
            precomputed.seqlens_expanded_size,
        )
    pairs = []
    for b, md in zip(siblings, mds):
        pairs += _derived_pairs(b, md, src_md, bs)
    if pairs and not try_small_copy([d for d, _ in pairs], [s for _, s in pairs]):
        for d, s in pairs:
            d.copy_(s)
    for b, md in zip(siblings, mds):
        b.forward_metadata = md
    return True
