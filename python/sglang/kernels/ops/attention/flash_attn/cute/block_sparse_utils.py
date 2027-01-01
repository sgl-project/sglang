"""
Block-sparse runtime utilities for CUTE DSL kernels.

This module contains runtime execution functions for block-sparse attention kernels.
These utilities are used by CUTE DSL kernels to produce and consume block-sparse loads.
"""

from typing import Callable, Optional, Tuple
from functools import partial
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr

from quack import copy_utils

# Import data structures from block_sparsity
from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import BlockSparseTensors
from sglang.kernels.ops.attention.flash_attn.cute.named_barrier import NamedBarrierBwd
from sglang.kernels.ops.attention.flash_attn.cute.seqlen_info import SeqlenInfoQK
from sglang.kernels.ops.attention.flash_attn.cute.softmax import apply_learnable_sink, load_learnable_sink
from sglang.kernels.ops.attention.flash_attn.cute.utils import AuxData


@cute.jit
def _get_curr_blocksparse_tensors_varlen(
    head_idx: cutlass.Int32,
    m_block: cutlass.Int32,
    blocksparse_tensors: BlockSparseTensors,
    seqlen_info: SeqlenInfoQK,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
) -> Tuple[cutlass.Int32, cute.Tensor, cutlass.Int32, Optional[cute.Tensor]]:
    """Varlen path: tensors are 2D [nheads, total_m_blocks] / [nheads, total_n_blocks]."""
    mask_block_cnt, mask_block_idx, full_block_cnt, full_block_idx, *_ = blocksparse_tensors
    curr_m_block = seqlen_info.m_block_offset + m_block
    sparse_num_n_blocks = (
        seqlen_info.num_n_blocks
        if const_expr(kv_subtile_factor == 1)
        else (seqlen_info.num_n_blocks + kv_subtile_factor - 1) // kv_subtile_factor
    )
    batch_block_idx_offset = (
        seqlen_info.block_idx_offset
        if const_expr(seqlen_info.has_cu_block_idx_offsets)
        else seqlen_info.m_block_offset * sparse_num_n_blocks
    )
    curr_block_idx_offset = batch_block_idx_offset + m_block * sparse_num_n_blocks
    curr_mask_block_cnt = mask_block_cnt[head_idx, curr_m_block]
    curr_mask_block_idx = cute.domain_offset(curr_block_idx_offset, mask_block_idx[head_idx, None])
    if const_expr(full_block_cnt is not None):
        curr_full_block_cnt = full_block_cnt[head_idx, curr_m_block]
        curr_full_block_idx = cute.domain_offset(
            curr_block_idx_offset, full_block_idx[head_idx, None]
        )
    else:
        curr_full_block_cnt = Int32(0)
        curr_full_block_idx = None
    return (curr_mask_block_cnt, curr_mask_block_idx, curr_full_block_cnt, curr_full_block_idx)


@cute.jit
def _get_curr_blocksparse_tensors(
    batch_idx: cutlass.Int32,
    head_idx: cutlass.Int32,
    m_block: cutlass.Int32,
    blocksparse_tensors: BlockSparseTensors,
) -> Tuple[cutlass.Int32, cute.Tensor, cutlass.Int32, Optional[cute.Tensor]]:
    """Fixed-length path: tensors are 4D [batch, nheads, m_block, n_block]."""
    mask_block_cnt, mask_block_idx, full_block_cnt, full_block_idx, *_ = blocksparse_tensors
    curr_mask_block_cnt = mask_block_cnt[batch_idx, head_idx, m_block]
    curr_mask_block_idx = mask_block_idx[batch_idx, head_idx, m_block, None]
    if const_expr(full_block_cnt is not None):
        curr_full_block_cnt = full_block_cnt[batch_idx, head_idx, m_block]
        curr_full_block_idx = full_block_idx[batch_idx, head_idx, m_block, None]
    else:
        curr_full_block_cnt = Int32(0)
        curr_full_block_idx = None
    return (curr_mask_block_cnt, curr_mask_block_idx, curr_full_block_cnt, curr_full_block_idx)


@cute.jit
def get_curr_blocksparse_tensors(
    batch_idx: cutlass.Int32,
    head_idx: cutlass.Int32,
    m_block: cutlass.Int32,
    blocksparse_tensors: BlockSparseTensors,
    seqlen_info: SeqlenInfoQK,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
) -> Tuple[cutlass.Int32, cute.Tensor, cutlass.Int32, Optional[cute.Tensor]]:
    """Extract head, m_block, and batch-local blocksparsity data from blocksparse_tensors"""
    if const_expr(len(blocksparse_tensors.mask_block_cnt.shape) == 2):
        (
            curr_mask_block_cnt,
            curr_mask_block_idx,
            curr_full_block_cnt,
            curr_full_block_idx,
        ) = _get_curr_blocksparse_tensors_varlen(
            head_idx, m_block, blocksparse_tensors, seqlen_info, kv_subtile_factor
        )
    else:
        (
            curr_mask_block_cnt,
            curr_mask_block_idx,
            curr_full_block_cnt,
            curr_full_block_idx,
        ) = _get_curr_blocksparse_tensors(
            batch_idx, head_idx, m_block, blocksparse_tensors
        )
    empty_seq = (
        seqlen_info.seqlen_q <= cutlass.Int32(0)
        or seqlen_info.seqlen_k <= cutlass.Int32(0)
    )
    curr_mask_block_cnt = cutlass.Int32(0) if empty_seq else curr_mask_block_cnt
    curr_full_block_cnt = cutlass.Int32(0) if empty_seq else curr_full_block_cnt
    return (
        curr_mask_block_cnt,
        curr_mask_block_idx,
        curr_full_block_cnt,
        curr_full_block_idx,
    )


# NOTE [SM100 block-sparse empty tiles: mbarrier contract]
#
# For block-sparse SM100 forward, a given (m_block, stage) Q tile can have zero active
# KV blocks (total_block_cnt == 0). In that case there is no seqlen_kv iteration, so
# the softmax warp-group has no row stats to publish.
#
# The correction warp-group seeds fully-masked-row stats and runs the usual correction
# epilogue so output/LSE have well-defined values. Both warp-groups must still perform
# the softmax<->correction mbarrier handshake so phases advance correctly across
# empty->empty and empty->non-empty tile sequences.
#
# In the no-sink case, this corresponds to the usual fully-masked-row convention:
# output is zero and LSE is -inf.
#
# Barrier contract (each is `mbar_ptr + <offset> + stage`):
#
# Producer/consumer pairs:
# - `mbar_softmax_corr_full`    : softmax arrive        -> correction wait
# - `mbar_softmax_corr_empty`   : correction arrive     -> softmax wait
# - `mbar_P_full_O_rescaled`    : softmax arrive (+ correction arrive) -> MMA wait
# - `mbar_P_full_2`             : softmax arrive        -> MMA wait
# - `mbar_corr_epi_full_/empty` : correction <-> epilogue (only when epilogue is separate)
#
# Empty tile (`total_block_cnt == 0`):
# - Softmax: skips the seqlen_kv softmax path entirely (no P stores, no `mbar_P_full_*`).
#   It only arrives `mbar_softmax_corr_full` once per stage as a synthetic "no work" signal.
#   At the `softmax_loop` level, softmax unconditionally waits `mbar_softmax_corr_empty`
#   before each tile (when block-sparse) to drain a prior correction arrival and keep
#   phases aligned across non-empty -> empty transitions.
# - Correction: waits `mbar_softmax_corr_full`, seeds stats + runs `correction_epilogue(scale=0)`,
#   and arrives `mbar_softmax_corr_empty` (and `mbar_corr_epi_full_/empty` when applicable).
# - No `mbar_P_full_*` barriers are arrived (no P, no MMA O); only the softmax<->correction
#   (and correction<->epilogue) handshakes advance phases.
#
# Non-empty tile:
# - Softmax: runs `softmax_step` (produces P) and uses `mbar_softmax_corr_full/empty` to
#   publish row_max (during seqlen_kv) and final row stats (once per tile), and to advance phases;
#   arrives `mbar_P_full_*` when P is stored.
# - Correction: waits `mbar_softmax_corr_full`, may rescale/release O, arrives `mbar_softmax_corr_empty`
#   to ack/advance, and arrives `mbar_P_full_O_rescaled` when MMA can proceed.
#
# Backward (SM100):
# - Empty KV tile: for a given sparse `n_block`, `loop_count == 0` means no Q tiles contribute.
# - Load helpers guard their prologue/mainloop/tail on `loop_count > 0`; MMA/softmax/relay use
#   the same block-sparse count as `process_tile`. Empty tiles therefore skip both producer and
#   consumer operations entirely, with no synthetic per-tile mbarrier handshake like forward.
# - For non-empty tiles, producer tails are part of the non-empty load contract: the load warp emits
#   exactly the Q/dO/LSE/dPsum/Qt/Kt items that the MMA and softmax consumers wait on, then tails the
#   advanced producer states. Empty tiles leave producer and consumer states unchanged for the next tile.
# - In the `not dKV_postprocess` path, dK/dV for empty KV tiles are explicitly written as zeros
#   even when `process_tile == False` (see `flash_bwd_sm100.py` `should_zero_dKV`).


@cute.jit
def sparse_physical_n_block_forward(
    block_indices: cute.Tensor,
    offset,
    kv_subtile_factor: cutlass.Constexpr[int],
):
    """Map forward physical N offsets to physical N tile indices."""
    sparse_offset = offset // kv_subtile_factor
    subtile_offset = offset - sparse_offset * kv_subtile_factor
    coarse_block = block_indices[sparse_offset]
    return coarse_block * kv_subtile_factor + subtile_offset


@cute.jit
def load_block_list(
    block_indices: cute.Tensor,
    block_count,
    first_block_preloaded: cutlass.Constexpr,
    kv_producer_state,
    load_K,
    load_V,
    pipeline_k,
    pipeline_v,
    intra_wg_overlap: cutlass.Constexpr,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """Iterate over the sparse blocks and load K, V into the pipeline.
    For the intra_wg_overlap case, we overlap the loads of K and V. And this
    means we need to pipeline the last V load from the partial block case,
    with the loads for the full blocks. Set first_block_preloaded when the
    caller has already issued the first K load for the list.

    Q is loaded separately on its own mbarrier before this function is called.

    Note:
        we iterate along the block_n indices in reverse.

    Returns:
        Updated kv_producer_state after processing the block list.

    """
    if block_count > 0:
        total_blocks = block_count * kv_subtile_factor
        if const_expr(not intra_wg_overlap):
            for offset in cutlass.range(total_blocks):
                n_block = sparse_physical_n_block_forward(
                    block_indices,
                    total_blocks - 1 - offset,
                    kv_subtile_factor,
                )
                pipeline_k.producer_acquire(kv_producer_state)
                load_K(src_idx=n_block, producer_state=kv_producer_state)
                pipeline_v.producer_acquire(kv_producer_state)
                load_V(src_idx=n_block, producer_state=kv_producer_state)
                kv_producer_state.advance()
        else:
            n_block_first = sparse_physical_n_block_forward(
                block_indices,
                total_blocks - 1,
                kv_subtile_factor,
            )
            if const_expr(not first_block_preloaded):
                pipeline_k.producer_acquire(kv_producer_state)
                load_K(src_idx=n_block_first, producer_state=kv_producer_state)

            for idx in cutlass.range(total_blocks - 1, unroll=1):
                n_block_prev = sparse_physical_n_block_forward(
                    block_indices,
                    total_blocks - 1 - idx,
                    kv_subtile_factor,
                )
                n_block = sparse_physical_n_block_forward(
                    block_indices,
                    total_blocks - 1 - (idx + 1),
                    kv_subtile_factor,
                )
                kv_producer_state_prev = kv_producer_state.clone()
                kv_producer_state.advance()
                pipeline_k.producer_acquire(kv_producer_state)
                load_K(src_idx=n_block, producer_state=kv_producer_state)
                pipeline_v.producer_acquire(kv_producer_state_prev)
                load_V(src_idx=n_block_prev, producer_state=kv_producer_state_prev)

    return kv_producer_state


@cute.jit
def finish_overlap_v_load(
    block_indices: cute.Tensor,
    block_count,
    load_V,
    pipeline_v,
    kv_producer_state,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """Load the final V block after overlapped K/V loads."""
    if block_count > 0:
        n_block_last = block_indices[0] * kv_subtile_factor
        pipeline_v.producer_acquire(kv_producer_state)
        load_V(src_idx=n_block_last, producer_state=kv_producer_state)
        kv_producer_state.advance()

    return kv_producer_state


@cute.jit
def sparse_tensor_m_block(
    m_block,
    qhead_per_kvhead: cutlass.Constexpr[int],
    q_subtile_factor: cutlass.Constexpr[int],
):
    """Map packed m_block indices to block-sparse tensor indices."""
    block = m_block
    if const_expr(qhead_per_kvhead != 1):
        block = block // qhead_per_kvhead
    if const_expr(q_subtile_factor != 1):
        block = block // q_subtile_factor
    return block


@cute.jit
def produce_block_sparse_loads(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    m_block,
    seqlen_info: SeqlenInfoQK,
    kv_producer_state,
    load_K,
    load_V,
    pipeline_k,
    pipeline_v,
    intra_wg_overlap: cutlass.Constexpr,
    qhead_per_kvhead: cutlass.Constexpr[int] = 1,
    q_subtile_factor: cutlass.Constexpr[int] = 1,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """Iterate over the mask and full block lists for a single tile.

    Q is loaded separately on its own mbarrier before this function is called.

    The masked (partial) list may leave the last V load pending when intra-warp-group
    overlap is enabled. The first full block must consume that pending V while
    issuing its own K load on the next pipeline stage.

    In the intra-wg-overlap path, the last masked block leaves its V copy in flight
    while we advance the producer state to start the next full K. Either the full list
    overlaps that pending V load, or, if no full blocks exist, we explicitly drain it.

    Args:
        qhead_per_kvhead: Pack-GQA factor. When > 1, m_block is in packed space and
            must be converted to unpacked for sparse tensor indexing.
    """
    # The SM90 consumer (consume_block_sparse_loads) has no kv_subtile support yet.
    assert kv_subtile_factor == 1, (
        "Coarse KV blocks (kv_subtile_factor > 1) are not supported on the SM90 forward path yet."
    )
    m_block_sparse = sparse_tensor_m_block(m_block, qhead_per_kvhead, q_subtile_factor)

    (
        curr_mask_block_cnt,
        curr_mask_block_idx,
        curr_full_block_cnt,
        curr_full_block_idx,
    ) = get_curr_blocksparse_tensors(
        batch_idx,
        head_idx,
        m_block_sparse,
        blocksparse_tensors,
        seqlen_info,
        kv_subtile_factor,
    )

    mask_empty = curr_mask_block_cnt == 0
    full_empty = curr_full_block_cnt == 0

    # Mask-only block lists: CuTe traces both runtime branches below and the full-list side
    # would index None, so specialize at compile time.
    if const_expr(blocksparse_tensors.full_block_cnt is None):
        kv_producer_state = load_block_list(
            curr_mask_block_idx,
            curr_mask_block_cnt,
            first_block_preloaded=False,
            kv_producer_state=kv_producer_state,
            load_K=load_K,
            load_V=load_V,
            pipeline_k=pipeline_k,
            pipeline_v=pipeline_v,
            intra_wg_overlap=intra_wg_overlap,
            kv_subtile_factor=kv_subtile_factor,
        )
        if const_expr(intra_wg_overlap) and not mask_empty:
            kv_producer_state = finish_overlap_v_load(
                curr_mask_block_idx,
                curr_mask_block_cnt,
                load_V,
                pipeline_v,
                kv_producer_state,
                kv_subtile_factor=kv_subtile_factor,
            )
        return kv_producer_state

    if mask_empty:
        # No masked blocks: the full list owns the initial K load.
        kv_producer_state = load_block_list(
            curr_full_block_idx,
            curr_full_block_cnt,
            first_block_preloaded=False,
            kv_producer_state=kv_producer_state,
            load_K=load_K,
            load_V=load_V,
            pipeline_k=pipeline_k,
            pipeline_v=pipeline_v,
            intra_wg_overlap=intra_wg_overlap,
            kv_subtile_factor=kv_subtile_factor,
        )

        if const_expr(intra_wg_overlap) and curr_full_block_cnt > 0:
            kv_producer_state = finish_overlap_v_load(
                curr_full_block_idx,
                curr_full_block_cnt,
                load_V,
                pipeline_v,
                kv_producer_state,
                kv_subtile_factor=kv_subtile_factor,
            )
    else:
        # Masked blocks present. When overlap is disabled this fully drains the list.
        kv_producer_state = load_block_list(
            curr_mask_block_idx,
            curr_mask_block_cnt,
            first_block_preloaded=False,
            kv_producer_state=kv_producer_state,
            load_K=load_K,
            load_V=load_V,
            pipeline_k=pipeline_k,
            pipeline_v=pipeline_v,
            intra_wg_overlap=intra_wg_overlap,
            kv_subtile_factor=kv_subtile_factor,
        )

        if full_empty:
            if const_expr(intra_wg_overlap):
                kv_producer_state = finish_overlap_v_load(
                    curr_mask_block_idx,
                    curr_mask_block_cnt,
                    load_V,
                    pipeline_v,
                    kv_producer_state,
                    kv_subtile_factor=kv_subtile_factor,
                )
        else:
            if const_expr(intra_wg_overlap):
                # Bridge the masked list to the full list by overlapping the pending masked V
                # with the first full K load.
                n_block_mask_last = curr_mask_block_idx[0] * kv_subtile_factor
                n_block_full_first = sparse_physical_n_block_forward(
                    curr_full_block_idx,
                    curr_full_block_cnt * kv_subtile_factor - 1,
                    kv_subtile_factor,
                )
                kv_producer_state_prev = kv_producer_state.clone()
                kv_producer_state.advance()
                pipeline_k.producer_acquire(kv_producer_state)
                load_K(src_idx=n_block_full_first, producer_state=kv_producer_state)
                pipeline_v.producer_acquire(kv_producer_state_prev)
                load_V(src_idx=n_block_mask_last, producer_state=kv_producer_state_prev)

                kv_producer_state = load_block_list(
                    curr_full_block_idx,
                    curr_full_block_cnt,
                    first_block_preloaded=True,
                    kv_producer_state=kv_producer_state,
                    load_K=load_K,
                    load_V=load_V,
                    pipeline_k=pipeline_k,
                    pipeline_v=pipeline_v,
                    intra_wg_overlap=intra_wg_overlap,
                    kv_subtile_factor=kv_subtile_factor,
                )

                kv_producer_state = finish_overlap_v_load(
                    curr_full_block_idx,
                    curr_full_block_cnt,
                    load_V,
                    pipeline_v,
                    kv_producer_state,
                    kv_subtile_factor=kv_subtile_factor,
                )
            else:
                # Non-overlap path with both lists: run the full list normally.
                kv_producer_state = load_block_list(
                    curr_full_block_idx,
                    curr_full_block_cnt,
                    first_block_preloaded=False,
                    kv_producer_state=kv_producer_state,
                    load_K=load_K,
                    load_V=load_V,
                    pipeline_k=pipeline_k,
                    pipeline_v=pipeline_v,
                    intra_wg_overlap=intra_wg_overlap,
                    kv_subtile_factor=kv_subtile_factor,
                )

    return kv_producer_state


@cute.jit
def consume_block_sparse_loads(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    m_block,
    seqlen_info,
    kv_consumer_state,
    mma_pv_fn,
    mma_one_n_block,
    process_first_half_block,
    process_last_half_block,
    mask_fn,
    score_mod_fn,
    O_should_accumulate,
    mask_mod,
    intra_wg_overlap: cutlass.Constexpr,
    warp_scheduler_barrier_sync: Callable,
    warp_scheduler_barrier_arrive: Callable,
    qhead_per_kvhead: cutlass.Constexpr[int] = 1,
    q_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """Consume the mask and full block lists for a single tile on the consumer side.

    Mirrors `produce_block_sparse_loads` so that the consumer pipeline uses
    the same sparse tensor indexing.

    Args:
        qhead_per_kvhead: Pack-GQA factor. When > 1, m_block is in packed space and
            must be converted to unpacked for sparse tensor indexing.
    """
    m_block_sparse = sparse_tensor_m_block(m_block, qhead_per_kvhead, q_subtile_factor)

    (
        curr_mask_block_cnt,
        curr_mask_block_idx,
        curr_full_block_cnt,
        curr_full_block_idx,
    ) = get_curr_blocksparse_tensors(
        batch_idx,
        head_idx,
        m_block_sparse,
        blocksparse_tensors,
        seqlen_info,
    )

    processed_any = curr_mask_block_cnt + curr_full_block_cnt > 0

    if const_expr(not intra_wg_overlap):
        if curr_mask_block_cnt > 0:
            mask_n_block = curr_mask_block_idx[curr_mask_block_cnt - 1]
            warp_scheduler_barrier_sync()
            kv_consumer_state = mma_one_n_block(
                kv_consumer_state,
                n_block=mask_n_block,
                mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                mask_fn=partial(
                    mask_fn,
                    mask_mod=mask_mod,
                    mask_seqlen=True,
                ),
                is_first_n_block=True,
            )
            O_should_accumulate = True
            for i in cutlass.range(1, curr_mask_block_cnt):
                mask_n_block = curr_mask_block_idx[curr_mask_block_cnt - 1 - i]
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=mask_n_block,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_mod=mask_mod, mask_seqlen=False),
                    is_first_n_block=False,
                )
                O_should_accumulate = True
            if curr_full_block_cnt == 0:
                warp_scheduler_barrier_arrive()

        if (
            const_expr(blocksparse_tensors.full_block_cnt is not None)
            and curr_full_block_cnt > 0
        ):
            full_n_block = curr_full_block_idx[curr_full_block_cnt - 1]
            if curr_mask_block_cnt == 0:
                warp_scheduler_barrier_sync()
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=full_n_block,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_seqlen=True),
                    is_first_n_block=True,
                )
                O_should_accumulate = True
                for i in cutlass.range(1, curr_full_block_cnt):
                    full_n_block = curr_full_block_idx[curr_full_block_cnt - 1 - i]
                    kv_consumer_state = mma_one_n_block(
                        kv_consumer_state,
                        n_block=full_n_block,
                        mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                        mask_fn=partial(mask_fn, mask_seqlen=False),
                        is_first_n_block=False,
                    )
                    O_should_accumulate = True
            else:
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=full_n_block,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_mod=None, mask_seqlen=True),
                    is_first_n_block=False,
                )
                O_should_accumulate = True
                for i in cutlass.range(1, curr_full_block_cnt):
                    full_n_block = curr_full_block_idx[curr_full_block_cnt - 1 - i]
                    kv_consumer_state = mma_one_n_block(
                        kv_consumer_state,
                        n_block=full_n_block,
                        mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                        mask_fn=partial(mask_fn, mask_mod=None, mask_seqlen=False),
                        is_first_n_block=False,
                    )
                    O_should_accumulate = True
            warp_scheduler_barrier_arrive()
    else:
        if curr_mask_block_cnt > 0:
            mask_n_block = curr_mask_block_idx[curr_mask_block_cnt - 1]
            kv_consumer_state = process_first_half_block(
                n_block=mask_n_block,
                seqlen=seqlen_info,
                kv_consumer_state=kv_consumer_state,
                mask_fn=partial(
                    mask_fn,
                    mask_mod=mask_mod,
                    mask_seqlen=True,
                ),
                score_mod_fn=score_mod_fn,
                is_first_block=True,
            )
            for i in cutlass.range(1, curr_mask_block_cnt):
                mask_n_block = curr_mask_block_idx[curr_mask_block_cnt - 1 - i]
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=mask_n_block,
                    seqlen=seqlen_info,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_mod=mask_mod, mask_seqlen=False),
                )
                O_should_accumulate = True

        if (
            const_expr(blocksparse_tensors.full_block_cnt is not None)
            and curr_full_block_cnt > 0
        ):
            full_n_block = curr_full_block_idx[curr_full_block_cnt - 1]
            if curr_mask_block_cnt == 0:
                kv_consumer_state = process_first_half_block(
                    n_block=full_n_block,
                    seqlen=seqlen_info,
                    kv_consumer_state=kv_consumer_state,
                    mask_fn=partial(mask_fn, mask_mod=None, mask_seqlen=True),
                    score_mod_fn=score_mod_fn,
                    is_first_block=True,
                )
            else:
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=full_n_block,
                    seqlen=seqlen_info,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_mod=None, mask_seqlen=True),
                )
                O_should_accumulate = True
            for i in cutlass.range(1, curr_full_block_cnt):
                full_n_block = curr_full_block_idx[curr_full_block_cnt - 1 - i]
                kv_consumer_state = mma_one_n_block(
                    kv_consumer_state,
                    n_block=full_n_block,
                    seqlen=seqlen_info,
                    mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_accumulate),
                    mask_fn=partial(mask_fn, mask_mod=None, mask_seqlen=False),
                )
                O_should_accumulate = True

        if curr_mask_block_cnt + curr_full_block_cnt > 0:
            kv_consumer_state = process_last_half_block(
                kv_consumer_state=kv_consumer_state,
                zero_init=not O_should_accumulate,
            )
            O_should_accumulate = True

    return kv_consumer_state, O_should_accumulate, processed_any


@cute.jit
def split_block_range(block_count, split_idx: Int32, num_splits: Int32):
    """Return the half-open block-list range assigned to one SplitKV partition."""
    blocks_per_split = cute.ceil_div(block_count, num_splits)
    block_begin = cutlass.min(split_idx * blocks_per_split, block_count)
    block_end = cutlass.min(block_begin + blocks_per_split, block_count)
    return block_begin, block_end


@cute.jit
def load_block_list_sm100(
    block_indices: cute.Tensor,
    block_begin,
    block_end,
    load_q_with_first: cutlass.Constexpr,
    q_stage: cutlass.Constexpr,
    kv_producer_state,
    load_Q,
    load_K,
    load_V,
    pipeline_kv,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """SM100 sparse load loop over physical N tiles from coarse metadata."""
    physical_n_block = partial(
        sparse_physical_n_block_forward, block_indices, kv_subtile_factor=kv_subtile_factor
    )
    physical_block_count = block_end - block_begin
    if physical_block_count > 0:
        # First iteration: load Q alongside K if requested
        n_block_first = physical_n_block(block_end - 1)

        if const_expr(load_q_with_first):
            # SM100 loads Q0 and optionally Q1
            load_Q(block=0, stage=0)
            if const_expr(q_stage == 2):
                load_Q(block=1, stage=1)

        # SM100 doesn't use producer_acquire for pipeline_kv in load path
        # The pipeline barriers are handled inside load_KV
        load_K(block=n_block_first, producer_state=kv_producer_state, page_idx=None)
        kv_producer_state.advance()
        load_V(block=n_block_first, producer_state=kv_producer_state, page_idx=None)
        kv_producer_state.advance()

        # Remaining blocks
        for offset in cutlass.range(1, physical_block_count):
            n_block = physical_n_block(block_end - 1 - offset)
            load_K(block=n_block, producer_state=kv_producer_state, page_idx=None)
            kv_producer_state.advance()
            load_V(block=n_block, producer_state=kv_producer_state, page_idx=None)
            kv_producer_state.advance()

    return kv_producer_state


# SM100-specific tile processor using SM100 helpers
@cute.jit
def produce_block_sparse_loads_sm100(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    m_block,
    seqlen_info: SeqlenInfoQK,
    split_idx: Int32,
    num_splits: Int32,
    kv_producer_state,
    load_Q,
    load_K,
    load_V,
    pipeline_kv,
    q_stage: cutlass.Constexpr,
    q_producer_phase: Int32,
    qhead_per_kvhead: cutlass.Constexpr,
    q_subtile_factor: cutlass.Constexpr,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    """SM100 entry point for sparse block iteration.

    SM100 uses PipelineTmaUmma which doesn't support extra_tx_count, so we use
    simplified block processing that just calls producer_acquire without extras.

    Args:
        m_block: which tile of m we are processing
        qhead_per_kvhead: Constexpr pack factor
    """
    m_block_sparse = sparse_tensor_m_block(m_block, qhead_per_kvhead, q_subtile_factor)

    (
        curr_mask_block_cnt,
        curr_mask_block_idx,
        curr_full_block_cnt,
        curr_full_block_idx,
    ) = get_curr_blocksparse_tensors(
        batch_idx,
        head_idx,
        m_block_sparse,
        blocksparse_tensors,
        seqlen_info,
        kv_subtile_factor,
    )

    mask_begin, mask_end = split_block_range(
        curr_mask_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    full_begin, full_end = split_block_range(
        curr_full_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    mask_empty = mask_begin == mask_end
    full_empty = full_begin == full_end

    q_phase_flipped = False

    if mask_empty:
        # No masked blocks: process full list with Q loading
        kv_producer_state = load_block_list_sm100(
            curr_full_block_idx,
            full_begin,
            full_end,
            load_q_with_first=True,
            q_stage=q_stage,
            kv_producer_state=kv_producer_state,
            load_Q=load_Q,
            load_K=load_K,
            load_V=load_V,
            pipeline_kv=pipeline_kv,
            kv_subtile_factor=kv_subtile_factor,
        )
        q_phase_flipped = not full_empty
    else:
        # Process masked blocks with Q loading
        kv_producer_state = load_block_list_sm100(
            curr_mask_block_idx,
            mask_begin,
            mask_end,
            load_q_with_first=True,
            q_stage=q_stage,
            kv_producer_state=kv_producer_state,
            load_Q=load_Q,
            load_K=load_K,
            load_V=load_V,
            pipeline_kv=pipeline_kv,
            kv_subtile_factor=kv_subtile_factor,
        )
        q_phase_flipped = True

        if not full_empty:
            # Process full blocks without Q loading
            kv_producer_state = load_block_list_sm100(
                curr_full_block_idx,
                full_begin,
                full_end,
                load_q_with_first=False,
                q_stage=q_stage,
                kv_producer_state=kv_producer_state,
                load_Q=load_Q,
                load_K=load_K,
                load_V=load_V,
                pipeline_kv=pipeline_kv,
                kv_subtile_factor=kv_subtile_factor,
            )

    if q_phase_flipped:
        q_producer_phase ^= 1

    return kv_producer_state, q_producer_phase


@cute.jit
def get_total_block_count(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    m_block,
    split_idx: Int32,
    num_splits: Int32,
    qhead_per_kvhead: cutlass.Constexpr,
    q_subtile_factor: cutlass.Constexpr,
    seqlen_info: SeqlenInfoQK,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    m_block_sparse = sparse_tensor_m_block(m_block, qhead_per_kvhead, q_subtile_factor)
    (
        curr_mask_block_cnt,
        _,
        curr_full_block_cnt,
        _,
    ) = get_curr_blocksparse_tensors(
        batch_idx,
        head_idx,
        m_block_sparse,
        blocksparse_tensors,
        seqlen_info,
        kv_subtile_factor,
    )

    mask_begin, mask_end = split_block_range(
        curr_mask_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    full_begin, full_end = split_block_range(
        curr_full_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    return mask_end - mask_begin + full_end - full_begin


@cute.jit
def handle_block_sparse_empty_tile_correction_sm100(
    tidx: Int32,
    q_stage: cutlass.Constexpr,
    m_block_size: cutlass.Constexpr,
    qhead_per_kvhead,
    pack_gqa: cutlass.Constexpr,
    is_split_kv: cutlass.Constexpr,
    learnable_sink,
    mLSE,
    seqlen_info,
    m_block: Int32,
    head_idx: Int32,
    batch_idx: Int32,
    split_idx: Int32,
    sScale: cute.Tensor,
    stats: list,
    correction_epilogue: Callable,
    thr_mma_pv: cute.ThrMma,
    tOtO: cute.Tensor,
    sO: cute.Tensor,
    pipeline_sm_stats: cutlass.pipeline.PipelineAsync,
    sm_stats_barrier: cutlass.pipeline.NamedBarrier,
    pipeline_o_epi: cutlass.pipeline.PipelineAsync,
    sm_stats_consumer_phase: Int32,
    o_corr_consumer_phase: Int32,
    corr_epi_producer_phase: Int32,
    max_offset: Float32,
    max_offset_scale: Float32,
    mO_cur: Optional[cute.Tensor] = None,
    gO: Optional[cute.Tensor] = None,
    gmem_tiled_copy_O: Optional[cute.TiledCopy] = None,
):
    """Handle SM100 forward block-sparse tiles with no active KV blocks.

    This path is taken when `total_block_cnt == 0`. The softmax warp-group still
    arrives `mbar_softmax_corr_full` (synthetic "no work") so the correction
    warp-group can:

    - seed fully-masked-row stats (scaled log2 max and sum) for LSE
    - run `correction_epilogue` with `scale=0` so the output tile is written as zeros
      (independent of any prior tmem contents)
    - wait on `mbar_softmax_corr_full` and arrive `mbar_softmax_corr_empty`
      (and `mbar_corr_epi_*` when applicable) so phases stay aligned across tiles

    This helper intentionally does not touch `mbar_P_full_*` since no P is produced.
    See NOTE [SM100 block-sparse empty tiles: mbarrier contract].
    """
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4

    for stage in cutlass.range_constexpr(q_stage):
        row_sum_value = Float32(1.0)
        row_max_log2 = (
            -Float32.inf if const_expr(mLSE is not None or learnable_sink is not None) else None
        )
        # Threads >= m_block_size hold no row; their stats are never stored.
        if const_expr(learnable_sink is not None):
            if (const_expr(not pack_gqa) or tidx < m_block_size) and (
                const_expr(not is_split_kv) or split_idx == 0
            ):
                sink_val = load_learnable_sink(
                    learnable_sink,
                    head_idx,
                    (q_stage * m_block + stage) * m_block_size + tidx,
                    qhead_per_kvhead,
                    pack_gqa,
                )
                row_max_log2, row_sum_value, _ = apply_learnable_sink(
                    row_max_log2,
                    Float32(0.0),
                    sink_val,
                    max_offset=max_offset,
                    empty_row_sum=max_offset_scale,
                )
        if tidx < m_block_size:
            scale_row_idx = tidx + stage * m_block_size
            sScale[scale_row_idx] = row_sum_value
            if const_expr(mLSE is not None or learnable_sink is not None):
                sScale[scale_row_idx + q_stage * m_block_size] = row_max_log2
        acc_flag = row_sum_value == Float32(0.0) or row_sum_value != row_sum_value
        stats[stage] = (row_sum_value, row_max_log2, acc_flag)

        # See NOTE [SM100 block-sparse empty tiles: mbarrier contract].
        # pipeline_sm_stats.consumer_wait_w_index_phase(stage, sm_stats_consumer_phase)
        sm_stats_barrier.arrive_and_wait_w_index(index=stage * 4 + warp_idx)
        pipeline_sm_stats.consumer_release_w_index(stage)

        if const_expr(gmem_tiled_copy_O is None):
            pipeline_o_epi.producer_acquire_w_index_phase(stage, corr_epi_producer_phase)

        gO_stage = gO[None, None, stage] if const_expr(gO is not None) else None
        correction_epilogue(
            thr_mma_pv,
            tOtO[None, None, None, stage],
            tidx,
            stage,
            m_block,
            seqlen_info.seqlen_q,
            Float32(0.0),  # zero scale ensures empty tile writes zeros into staged outputs
            sO[None, None, stage],
            mO_cur,
            gO_stage,
            gmem_tiled_copy_O,
            # SM100 only: SM90 has no equivalent flag, it zeroes acc_O inline in the
            # mainloop because its O accumulator lives in registers, not TMEM.
            zero_fill=True,
        )
        if const_expr(gmem_tiled_copy_O is None):
            pipeline_o_epi.producer_commit_w_index(stage)

    sm_stats_consumer_phase ^= 1
    corr_epi_producer_phase ^= 1

    return (
        sm_stats_consumer_phase,
        o_corr_consumer_phase,
        corr_epi_producer_phase,
    )


@cute.jit
def softmax_block_sparse_sm100_list(
    block_indices: cute.Tensor,
    block_end,
    split_block_cnt,
    kv_subtile_factor: cutlass.Constexpr[int],
    softmax_step: Callable,
    mask_fn_base: Callable,
    mma_si_consumer_phase: Int32,
    si_corr_producer_phase: Int32,
    s0_s1_sequence_phase: Int32,
    check_m_boundary: bool,
    is_first_block: bool,
    allow_unmasked_inner_blocks: cutlass.Constexpr[bool],
):
    """Run one reverse sparse list while masking only the first coarse KV fragment."""
    mask_fn_seqlen = partial(mask_fn_base, mask_seqlen=True, check_q_boundary=check_m_boundary)
    physical_n_block = partial(
        sparse_physical_n_block_forward, block_indices, kv_subtile_factor=kv_subtile_factor
    )

    n_block = physical_n_block(block_end - 1)
    if is_first_block:
        (
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
        ) = softmax_step(
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
            n_block,
            is_first=True,
            mask_fn=mask_fn_seqlen,
        )
    else:
        (
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
        ) = softmax_step(
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
            n_block,
            is_first=False,
            mask_fn=mask_fn_seqlen,
        )

    first_fragment_count = cutlass.min(
        split_block_cnt,
        (block_end - 1) % kv_subtile_factor + 1,
    )
    for j in cutlass.range_constexpr(1, kv_subtile_factor):
        if j < first_fragment_count:
            (
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
            ) = softmax_step(
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
                physical_n_block(block_end - 1 - j),
                mask_fn=mask_fn_seqlen,
            )
    for i in cutlass.range(first_fragment_count, split_block_cnt):
        (
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
        ) = softmax_step(
            mma_si_consumer_phase,
            si_corr_producer_phase,
            s0_s1_sequence_phase,
            physical_n_block(block_end - 1 - i),
            mask_fn=None
            if const_expr(allow_unmasked_inner_blocks and check_m_boundary is False)
            else partial(
                mask_fn_base,
                mask_seqlen=False,
                check_q_boundary=check_m_boundary,
            ),
        )

    return mma_si_consumer_phase, si_corr_producer_phase, s0_s1_sequence_phase


@cute.jit
def softmax_block_sparse_sm100(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    m_block,
    seqlen_info: SeqlenInfoQK,
    split_idx: Int32,
    num_splits: Int32,
    softmax_step: Callable,
    mask_fn: Callable,
    mask_fn_none: Callable,
    mma_si_consumer_phase: Int32,
    si_corr_producer_phase: Int32,
    s0_s1_sequence_phase: Int32,
    pipeline_sm_stats: cutlass.pipeline.PipelineAsync,
    sm_stats_barrier: cutlass.pipeline.NamedBarrier,
    q_stage: cutlass.Constexpr,
    stage_idx: Int32,
    check_m_boundary: bool,
    qhead_per_kvhead: cutlass.Constexpr,
    q_subtile_factor: cutlass.Constexpr[int] = 1,
    kv_subtile_factor: cutlass.Constexpr[int] = 1,
):
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
    m_block_sparse = sparse_tensor_m_block(m_block, qhead_per_kvhead, q_subtile_factor)

    (
        curr_mask_block_cnt,
        curr_mask_block_idx,
        curr_full_block_cnt,
        curr_full_block_idx,
    ) = get_curr_blocksparse_tensors(
        batch_idx,
        head_idx,
        m_block_sparse,
        blocksparse_tensors,
        seqlen_info,
        kv_subtile_factor,
    )

    mask_begin, mask_end = split_block_range(
        curr_mask_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    full_begin, full_end = split_block_range(
        curr_full_block_cnt * kv_subtile_factor,
        split_idx,
        num_splits,
    )
    split_mask_block_cnt = mask_end - mask_begin
    split_full_block_cnt = full_end - full_begin
    total_block_cnt = split_mask_block_cnt + split_full_block_cnt

    if total_block_cnt == 0:
        sm_stats_barrier.arrive_w_index(index=stage_idx * 4 + warp_idx)
    else:
        if split_mask_block_cnt > 0:
            (
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
            ) = softmax_block_sparse_sm100_list(
                curr_mask_block_idx,
                mask_end,
                split_mask_block_cnt,
                kv_subtile_factor,
                softmax_step,
                mask_fn,
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
                check_m_boundary,
                True,
                False,
            )

        if split_full_block_cnt > 0:
            # Full blocks use mask_fn_none (mask_mod=None) and never access aux_tensors;
            # passing compile-time False restores mask_fn=None on interior full blocks.
            (
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
            ) = softmax_block_sparse_sm100_list(
                curr_full_block_idx,
                full_end,
                split_full_block_cnt,
                kv_subtile_factor,
                softmax_step,
                mask_fn_none,
                mma_si_consumer_phase,
                si_corr_producer_phase,
                s0_s1_sequence_phase,
                False,
                split_mask_block_cnt == 0,
                True,
            )

    return (
        mma_si_consumer_phase,
        si_corr_producer_phase,
        s0_s1_sequence_phase,
        total_block_cnt == 0,
    )


# =============================================================================
# Backward-specific block-sparse helpers (SM100)
# =============================================================================
#
# In backward, iteration is transposed compared to forward:
# - Forward: outer loop over m_blocks (Q tiles), inner loop over n_blocks (KV tiles)
# - Backward: outer loop over n_blocks (KV tiles), inner loop over m_blocks (Q tiles)
#
# The backward block-sparse tensors use "Q direction" indexing:
# - q_block_cnt[batch, head, n_block] → count of m_blocks to process for this KV tile
# - q_block_idx[batch, head, n_block, :] → indices of m_blocks to process
#


@cute.jit
def get_total_q_block_count_bwd(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
):
    """Count total tile iterations for given n_block (KV tile) in backward."""
    q_block_cnt, _, full_block_cnt, _, *_ = blocksparse_tensors
    total = q_block_cnt[batch_idx, head_idx, n_block]
    if const_expr(full_block_cnt is not None):
        total = total + full_block_cnt[batch_idx, head_idx, n_block]
    return total * q_subtile_factor


@cute.jit
def produce_block_sparse_q_loads_bwd_sm100_default(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    # Pipeline states returned after advancing
    producer_state_Q_LSE,
    producer_state_dO_dPsum,
    # Pipelines
    pipeline_Q,
    pipeline_LSE,
    pipeline_dO,
    pipeline_dPsum,
    # Load functions
    load_K,
    load_V,
    load_Q,
    load_dO,
    copy_stats,
    # Global tensors for LSE/dPsum
    gLSE,
    sLSE,
    gdPsum,
    sdPsum,
    # TMA copy bytes for extra_tx_count
    tma_copy_bytes_K,
    tma_copy_bytes_V,
    # Flags for which loads to perform
    should_load_Q: cutlass.Constexpr,
    should_load_dO: cutlass.Constexpr,
    # Subtiling factor and bounds
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
    # Optional 2CTA state for hdim <= 128
    use_2cta_instrs: cutlass.Constexpr = False,
    producer_state_Qt=None,
    producer_state_Kt=None,
    pipeline_Qt=None,
    pipeline_Kt=None,
    load_Qt=None,
    load_Kt=None,
    load_dOt=None,
    tma_copy_bytes_dO=0,
):
    """Produce SM100 backward block-sparse Q/dO loads for 1CTA and non-hdim192 2CTA."""
    (
        curr_q_cnt,
        curr_q_idx,
        curr_full_cnt,
        curr_full_idx,
        loop_count,
    ) = get_block_sparse_iteration_info_bwd(
        blocksparse_tensors, batch_idx, head_idx, n_block, q_subtile_factor, m_block_max
    )
    # 2 cta peels the first loop for Qt path; so we guard the whole block if loopcount == 0
    if loop_count > Int32(0):
        first_m_block, _ = get_m_block_from_iter_bwd(
            Int32(0),
            curr_q_cnt,
            curr_q_idx,
            curr_full_cnt,
            curr_full_idx,
            q_subtile_factor=q_subtile_factor,
            m_block_max=m_block_max,
        )
        # with q_subtile > 1 we need to guard against fully OOB regions
        if m_block_max > 0:
            first_m_block = cutlass.min(first_m_block, m_block_max - 1)

        if const_expr(should_load_Q):
            pipeline_Q.producer_acquire(producer_state_Q_LSE, extra_tx_count=tma_copy_bytes_K)
            load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_LSE))
            load_Q(first_m_block, producer_state=producer_state_Q_LSE)
            pipeline_Q.producer_commit(producer_state_Q_LSE)

            pipeline_LSE.producer_acquire(producer_state_Q_LSE)
            with cute.arch.elect_one():
                copy_stats(
                    gLSE[None, first_m_block],
                    sLSE[None, producer_state_Q_LSE.index],
                    mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_Q_LSE),
                )
            producer_state_Q_LSE.advance()

        if const_expr(should_load_dO):
            pipeline_dO.producer_acquire(
                producer_state_dO_dPsum,
                extra_tx_count=tma_copy_bytes_V + tma_copy_bytes_dO
                if const_expr(load_dOt is not None)
                else tma_copy_bytes_V,
            )
            load_V(tma_bar_ptr=pipeline_dO.producer_get_barrier(producer_state_dO_dPsum))
            load_dO(first_m_block, producer_state=producer_state_dO_dPsum)
            if const_expr(load_dOt is not None):
                load_dOt(first_m_block, producer_state=producer_state_dO_dPsum)
            pipeline_dO.producer_commit(producer_state_dO_dPsum)

            pipeline_dPsum.producer_acquire(producer_state_dO_dPsum)
            with cute.arch.elect_one():
                copy_stats(
                    gdPsum[None, first_m_block],
                    sdPsum[None, producer_state_dO_dPsum.index],
                    mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dO_dPsum),
                )
            producer_state_dO_dPsum.advance()

        if const_expr(use_2cta_instrs):
            assert load_Kt is not None and pipeline_Kt is not None
            assert producer_state_Kt is not None
            pipeline_Kt.producer_acquire(producer_state_Kt)
            load_Kt(tma_bar_ptr=pipeline_Kt.producer_get_barrier(producer_state_Kt))
            pipeline_Kt.producer_commit(producer_state_Kt)
            producer_state_Kt.advance()

        prev_m_block = first_m_block
        for iter_idx in cutlass.range(Int32(1), loop_count, unroll=1):
            m_block, _ = get_m_block_from_iter_bwd(
                iter_idx,
                curr_q_cnt,
                curr_q_idx,
                curr_full_cnt,
                curr_full_idx,
                q_subtile_factor=q_subtile_factor,
                m_block_max=m_block_max,
            )
            if m_block_max > 0:
                m_block = cutlass.min(m_block, m_block_max - 1)
            if const_expr(should_load_Q):
                if const_expr(load_Qt is not None):
                    assert pipeline_Qt is not None and producer_state_Qt is not None
                    pipeline_Qt.producer_acquire(producer_state_Qt)
                    load_Qt(prev_m_block, producer_state=producer_state_Qt)
                    pipeline_Qt.producer_commit(producer_state_Qt)
                    producer_state_Qt.advance()

                pipeline_Q.producer_acquire(producer_state_Q_LSE)
                load_Q(m_block, producer_state=producer_state_Q_LSE)
                pipeline_Q.producer_commit(producer_state_Q_LSE)

                pipeline_LSE.producer_acquire(producer_state_Q_LSE)
                with cute.arch.elect_one():
                    copy_stats(
                        gLSE[None, m_block],
                        sLSE[None, producer_state_Q_LSE.index],
                        mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_Q_LSE),
                    )
                producer_state_Q_LSE.advance()

            if const_expr(should_load_dO):
                pipeline_dO.producer_acquire(
                    producer_state_dO_dPsum,
                    extra_tx_count=tma_copy_bytes_dO if const_expr(load_dOt is not None) else 0,
                )
                load_dO(m_block, producer_state=producer_state_dO_dPsum)
                if const_expr(load_dOt is not None):
                    load_dOt(m_block, producer_state=producer_state_dO_dPsum)
                pipeline_dO.producer_commit(producer_state_dO_dPsum)

                pipeline_dPsum.producer_acquire(producer_state_dO_dPsum)
                with cute.arch.elect_one():
                    copy_stats(
                        gdPsum[None, m_block],
                        sdPsum[None, producer_state_dO_dPsum.index],
                        mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dO_dPsum),
                    )
                producer_state_dO_dPsum.advance()
            prev_m_block = m_block

        if const_expr(should_load_Q):
            if const_expr(load_Qt is not None):
                assert pipeline_Qt is not None and producer_state_Qt is not None
                pipeline_Qt.producer_acquire(producer_state_Qt)
                load_Qt(prev_m_block, producer_state=producer_state_Qt)
                pipeline_Qt.producer_commit(producer_state_Qt)
                producer_state_Qt.advance()

            pipeline_Q.producer_tail(producer_state_Q_LSE.clone())
            pipeline_LSE.producer_tail(producer_state_Q_LSE)
            if const_expr(load_Qt is not None):
                pipeline_Qt.producer_tail(producer_state_Qt)
        if const_expr(should_load_dO):
            pipeline_dO.producer_tail(producer_state_dO_dPsum.clone())
            pipeline_dPsum.producer_tail(producer_state_dO_dPsum)

    return producer_state_Q_LSE, producer_state_dO_dPsum, producer_state_Qt, producer_state_Kt


@cute.jit
def produce_block_sparse_q_loads_bwd_sm100_2cta_hdim192(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    # Pipeline states returned after advancing
    producer_state_Q_Qt,
    producer_state_O_Ot,
    producer_state_LSE,
    producer_state_dPsum,
    # Pipelines
    pipeline_Q,
    pipeline_LSE,
    pipeline_dO,
    pipeline_dPsum,
    pipeline_Qt,
    # Load functions
    load_K,
    load_V,
    load_Q,
    load_dO,
    load_Qt,
    load_Kt,
    load_dOt,
    copy_stats,
    # Global tensors for LSE/dPsum
    gLSE,
    sLSE,
    gdPsum,
    sdPsum,
    # TMA copy bytes for extra_tx_count
    tma_copy_bytes_K,
    tma_copy_bytes_V,
    # Subtiling factor and bounds
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
):
    """Produce SM100 backward block-sparse Q/dO loads for the hdim192 2CTA schedule."""
    (
        curr_q_cnt,
        curr_q_idx,
        curr_full_cnt,
        curr_full_idx,
        loop_count,
    ) = get_block_sparse_iteration_info_bwd(
        blocksparse_tensors, batch_idx, head_idx, n_block, q_subtile_factor, m_block_max
    )

    if loop_count > Int32(0):
        first_m_block, _ = get_m_block_from_iter_bwd(
            Int32(0),
            curr_q_cnt,
            curr_q_idx,
            curr_full_cnt,
            curr_full_idx,
            q_subtile_factor=q_subtile_factor,
            m_block_max=m_block_max,
        )

        # with q_subtile > 1 we need to guard against fully OOB regions
        if m_block_max > 0:
            first_m_block = cutlass.min(first_m_block, m_block_max - 1)

        # K & Q (for S)
        pipeline_Q.producer_acquire(
            producer_state_Q_Qt,
            extra_tx_count=tma_copy_bytes_K,
        )
        load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q_Qt))
        load_Q(first_m_block, producer_state=producer_state_Q_Qt)
        pipeline_Q.producer_commit(producer_state_Q_Qt)
        producer_state_Q_Qt.advance()

        # LSE
        pipeline_LSE.producer_acquire(producer_state_LSE)
        with cute.arch.elect_one():
            copy_stats(
                gLSE[None, first_m_block],
                sLSE[None, producer_state_LSE.index],
                mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_LSE),
            )
        producer_state_LSE.advance()

        # dOt + V, for dP.T = V @ dO.T
        pipeline_dO.producer_acquire(
            producer_state_O_Ot,
            extra_tx_count=tma_copy_bytes_V,
        )
        load_V(tma_bar_ptr=pipeline_dO.producer_get_barrier(producer_state_O_Ot))
        load_dOt(first_m_block, producer_state=producer_state_O_Ot)
        pipeline_dO.producer_commit(producer_state_O_Ot)
        producer_state_O_Ot.advance()

        # dPsum
        pipeline_dPsum.producer_acquire(producer_state_dPsum)
        with cute.arch.elect_one():
            copy_stats(
                gdPsum[None, first_m_block],
                sdPsum[None, producer_state_dPsum.index],
                mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dPsum),
            )
        producer_state_dPsum.advance()

        # Qt, for dK = dS.T @ Q
        pipeline_Qt.producer_acquire(
            producer_state_Q_Qt,
            extra_tx_count=tma_copy_bytes_K,
        )
        load_Qt(first_m_block, producer_state=producer_state_Q_Qt)
        load_Kt(tma_bar_ptr=pipeline_Qt.producer_get_barrier(producer_state_Q_Qt))
        pipeline_Qt.producer_commit(producer_state_Q_Qt)
        producer_state_Q_Qt.advance()

        # dO, for dV = P.T @ dO
        pipeline_dO.producer_acquire(producer_state_O_Ot)
        load_dO(first_m_block, producer_state=producer_state_O_Ot)
        pipeline_dO.producer_commit(producer_state_O_Ot)
        producer_state_O_Ot.advance()

        # 2CTA: [lse | Q | dOt | dPsum | Qt | dO]
        for iter_idx in cutlass.range(Int32(1), loop_count, unroll=1):
            m_block, _ = get_m_block_from_iter_bwd(
                iter_idx,
                curr_q_cnt,
                curr_q_idx,
                curr_full_cnt,
                curr_full_idx,
                q_subtile_factor=q_subtile_factor,
                m_block_max=m_block_max,
            )
            if m_block_max > 0:
                m_block = cutlass.min(m_block, m_block_max - 1)

            # LSE
            pipeline_LSE.producer_acquire(producer_state_LSE)
            with cute.arch.elect_one():
                copy_stats(
                    gLSE[None, m_block],
                    sLSE[None, producer_state_LSE.index],
                    mbar_ptr=pipeline_LSE.producer_get_barrier(producer_state_LSE),
                )
            producer_state_LSE.advance()

            # Q
            pipeline_Q.producer_acquire(producer_state_Q_Qt)
            load_Q(m_block, producer_state=producer_state_Q_Qt)
            pipeline_Q.producer_commit(producer_state_Q_Qt)
            producer_state_Q_Qt.advance()

            # dPsum
            pipeline_dPsum.producer_acquire(producer_state_dPsum)
            with cute.arch.elect_one():
                copy_stats(
                    gdPsum[None, m_block],
                    sdPsum[None, producer_state_dPsum.index],
                    mbar_ptr=pipeline_dPsum.producer_get_barrier(producer_state_dPsum),
                )
            producer_state_dPsum.advance()

            # dOt, for dP.T = V @ dO.T
            pipeline_dO.producer_acquire(producer_state_O_Ot)
            load_dOt(m_block, producer_state=producer_state_O_Ot)
            pipeline_dO.producer_commit(producer_state_O_Ot)
            producer_state_O_Ot.advance()

            # Qt, for dK = dS.T @ Q
            pipeline_Qt.producer_acquire(producer_state_Q_Qt)
            load_Qt(m_block, producer_state=producer_state_Q_Qt)
            pipeline_Qt.producer_commit(producer_state_Q_Qt)
            producer_state_Q_Qt.advance()

            # dO, for dV = P.T @ dO
            pipeline_dO.producer_acquire(producer_state_O_Ot)
            load_dO(m_block, producer_state=producer_state_O_Ot)
            pipeline_dO.producer_commit(producer_state_O_Ot)
            producer_state_O_Ot.advance()

        pipeline_Q.producer_tail(producer_state_Q_Qt)
        pipeline_LSE.producer_tail(producer_state_LSE)
        pipeline_dO.producer_tail(producer_state_O_Ot)
        pipeline_dPsum.producer_tail(producer_state_dPsum)

    return producer_state_Q_Qt, producer_state_O_Ot, producer_state_LSE, producer_state_dPsum


@cute.jit
def get_block_sparse_iteration_info_bwd(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
):
    """Extract block-sparse iteration info for backward pass.

    Returns (curr_q_cnt, curr_q_idx, curr_full_cnt, curr_full_idx, total_count).
    """
    q_cnt, q_idx, full_cnt, full_idx, *_ = blocksparse_tensors
    curr_q_cnt = q_cnt[batch_idx, head_idx, n_block]
    curr_q_idx = q_idx[batch_idx, head_idx, n_block, None]

    if const_expr(full_cnt is not None):
        curr_full_cnt = full_cnt[batch_idx, head_idx, n_block]
        curr_full_idx = full_idx[batch_idx, head_idx, n_block, None]
    else:
        curr_full_cnt = Int32(0)
        curr_full_idx = None

    sparse_block_count = curr_q_cnt
    if const_expr(full_cnt is not None):
        sparse_block_count = sparse_block_count + curr_full_cnt
    total_count = sparse_block_count * q_subtile_factor

    return curr_q_cnt, curr_q_idx, curr_full_cnt, curr_full_idx, total_count


@cute.jit
def get_m_block_from_iter_bwd(
    iter_idx,
    curr_q_cnt,
    curr_q_idx: cute.Tensor,
    curr_full_cnt,
    curr_full_idx: Optional[cute.Tensor],
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
):
    """Derive m_block index and is_full_block flag from iteration index.

    Returns (m_block, is_full_block):
        - m_block: The actual Q-tile block index
        - is_full_block: True if this is a full block (no mask_mod needed)
    """
    sparse_iter_idx = iter_idx // q_subtile_factor
    subtile_offset = iter_idx % q_subtile_factor

    sparse_m_block = Int32(0)
    is_full_block = False
    if const_expr(curr_full_idx is not None):
        if sparse_iter_idx < curr_q_cnt:
            sparse_m_block = curr_q_idx[sparse_iter_idx]
        else:
            sparse_m_block = curr_full_idx[sparse_iter_idx - curr_q_cnt]
            is_full_block = True
    else:
        sparse_m_block = curr_q_idx[sparse_iter_idx]

    return sparse_m_block * q_subtile_factor + subtile_offset, is_full_block


@cute.jit
def _load_q_do_block_sm90(
    m_block,
    producer_state_Q,
    producer_state_dO,
    pipeline_Q,
    pipeline_dO,
    load_K,
    load_V,
    load_Q,
    load_dO,
    load_LSE,
    load_dPsum,
    tma_copy_bytes_K,
    tma_copy_bytes_V,
    Q_stage_eq_dO_stage: cutlass.Constexpr,
    load_kv: bool,
):
    """Load one Q/dO block, optionally loading K/V on first iteration."""
    if load_kv:
        pipeline_Q.producer_acquire(producer_state_Q, extra_tx_count=tma_copy_bytes_K)
        load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q))
    else:
        pipeline_Q.producer_acquire(producer_state_Q)
    load_Q(m_block, producer_state=producer_state_Q)
    if load_kv:
        # Wait for bwd preprocess to finish writing LSE and dPsum, and zeroing dQaccum. Same
        # point in the load order as the dense arm's wait in flash_bwd_sm90.load(): after this
        # block's K/Q loads, before the first load that reads preprocess output.
        # load_kv is the tile's first-block marker -- the caller flips kv_loaded in the same
        # branch that loads a block -- so this runs once per tile, like the dense arm's.
        cute.arch.griddepcontrol_wait()
    load_LSE(m_block, producer_state=producer_state_Q)

    producer_state_dO_cur = (
        producer_state_dO if const_expr(not Q_stage_eq_dO_stage) else producer_state_Q
    )
    if load_kv:
        pipeline_dO.producer_acquire(producer_state_dO_cur, extra_tx_count=tma_copy_bytes_V)
        load_V(tma_bar_ptr=pipeline_dO.producer_get_barrier(producer_state_dO_cur))
    else:
        pipeline_dO.producer_acquire(producer_state_dO_cur)
    load_dO(m_block, producer_state=producer_state_dO_cur)
    load_dPsum(m_block, producer_state=producer_state_dO_cur)

    producer_state_Q.advance()
    producer_state_dO.advance()
    return producer_state_Q, producer_state_dO


@cute.jit
def produce_block_sparse_q_loads_bwd_sm90(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    producer_state_Q,
    producer_state_dO,
    pipeline_Q,
    pipeline_dO,
    load_K,
    load_V,
    load_Q,
    load_dO,
    load_LSE,
    load_dPsum,
    tma_copy_bytes_K,
    tma_copy_bytes_V,
    Q_stage_eq_dO_stage: cutlass.Constexpr,
    q_subtile_factor: cutlass.Constexpr,
    m_block_max: int,
):
    """SM90 backward block sparse loading with separate partial/full loops.

    K/V are loaded with the first valid block. Iterates partial blocks first,
    then full blocks, matching consumer order.

    Returns updated (producer_state_Q, producer_state_dO).
    """
    q_cnt, q_idx, full_cnt, full_idx, *_ = blocksparse_tensors
    curr_q_cnt = q_cnt[batch_idx, head_idx, n_block]
    curr_q_idx = q_idx[batch_idx, head_idx, n_block, None]

    if const_expr(full_cnt is not None):
        curr_full_cnt = full_cnt[batch_idx, head_idx, n_block]
        curr_full_idx = full_idx[batch_idx, head_idx, n_block, None]
    else:
        curr_full_cnt = Int32(0)
        curr_full_idx = None

    kv_loaded = False

    for iter_idx in cutlass.range(curr_q_cnt * q_subtile_factor, unroll=1):
        sparse_idx = iter_idx // q_subtile_factor
        subtile_offset = iter_idx % q_subtile_factor
        m_block = curr_q_idx[sparse_idx] * q_subtile_factor + subtile_offset

        if m_block < m_block_max:
            producer_state_Q, producer_state_dO = _load_q_do_block_sm90(
                m_block,
                producer_state_Q,
                producer_state_dO,
                pipeline_Q,
                pipeline_dO,
                load_K,
                load_V,
                load_Q,
                load_dO,
                load_LSE,
                load_dPsum,
                tma_copy_bytes_K,
                tma_copy_bytes_V,
                Q_stage_eq_dO_stage,
                load_kv=not kv_loaded,
            )
            kv_loaded = True

    if const_expr(full_cnt is not None):
        for iter_idx in cutlass.range(curr_full_cnt * q_subtile_factor, unroll=1):
            sparse_idx = iter_idx // q_subtile_factor
            subtile_offset = iter_idx % q_subtile_factor
            m_block = curr_full_idx[sparse_idx] * q_subtile_factor + subtile_offset

            if m_block < m_block_max:
                producer_state_Q, producer_state_dO = _load_q_do_block_sm90(
                    m_block,
                    producer_state_Q,
                    producer_state_dO,
                    pipeline_Q,
                    pipeline_dO,
                    load_K,
                    load_V,
                    load_Q,
                    load_dO,
                    load_LSE,
                    load_dPsum,
                    tma_copy_bytes_K,
                    tma_copy_bytes_V,
                    Q_stage_eq_dO_stage,
                    load_kv=not kv_loaded,
                )
                kv_loaded = True

    return producer_state_Q, producer_state_dO


@cute.jit
def consume_block_sparse_mma_bwd_sm90(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    consumer_state_Q,
    consumer_state_dO,
    mma_one_m_block_fn,
    mask,
    mask_mod,
    is_causal: cutlass.Constexpr,
    is_local: cutlass.Constexpr,
    thr_mma_SdP,
    score_mod_fn=None,
    score_mod_bwd_fn=None,
    q_subtile_factor: cutlass.Constexpr = 1,
    m_block_max: int = 0,
    aux_data: AuxData = AuxData(),
):
    """SM90 backward block sparse MMA consumption with separate partial/full loops.

    Partial blocks are processed first (with mask_mod applied), then full blocks
    (without mask_mod). This ensures mask_mod is only applied where needed.

    Returns updated (consumer_state_Q, consumer_state_dO).
    """
    q_cnt, q_idx, full_cnt, full_idx, *_ = blocksparse_tensors
    curr_q_cnt = q_cnt[batch_idx, head_idx, n_block]
    curr_q_idx = q_idx[batch_idx, head_idx, n_block, None]

    if const_expr(full_cnt is not None):
        curr_full_cnt = full_cnt[batch_idx, head_idx, n_block]
        curr_full_idx = full_idx[batch_idx, head_idx, n_block, None]
    else:
        curr_full_cnt = Int32(0)
        curr_full_idx = None

    dKV_accumulate = False

    mask_fn_partial = partial(
        mask.apply_mask,
        batch_idx=batch_idx,
        head_idx=head_idx,
        n_block=n_block,
        thr_mma=thr_mma_SdP,
        mask_seqlen=True,
        mask_causal=is_causal,
        mask_local=is_local,
        mask_mod=mask_mod,
        aux_data=aux_data,
    )

    mask_fn_full = partial(
        mask.apply_mask,
        batch_idx=batch_idx,
        head_idx=head_idx,
        n_block=n_block,
        thr_mma=thr_mma_SdP,
        mask_seqlen=True,
        mask_causal=is_causal,
        mask_local=is_local,
        aux_data=aux_data,
    )

    for iter_idx in cutlass.range(curr_q_cnt * q_subtile_factor, unroll=1):
        sparse_idx = iter_idx // q_subtile_factor
        subtile_offset = iter_idx % q_subtile_factor
        m_block = curr_q_idx[sparse_idx] * q_subtile_factor + subtile_offset

        if m_block < m_block_max:
            consumer_state_Q, consumer_state_dO = mma_one_m_block_fn(
                m_block,
                consumer_state_Q,
                consumer_state_dO,
                mask_fn=mask_fn_partial,
                score_mod_fn=score_mod_fn,
                score_mod_bwd_fn=score_mod_bwd_fn,
                dKV_accumulate=dKV_accumulate,
            )
            dKV_accumulate = True

    if const_expr(full_cnt is not None):
        for iter_idx in cutlass.range(curr_full_cnt * q_subtile_factor, unroll=1):
            sparse_idx = iter_idx // q_subtile_factor
            subtile_offset = iter_idx % q_subtile_factor
            m_block = curr_full_idx[sparse_idx] * q_subtile_factor + subtile_offset

            if m_block < m_block_max:
                consumer_state_Q, consumer_state_dO = mma_one_m_block_fn(
                    m_block,
                    consumer_state_Q,
                    consumer_state_dO,
                    mask_fn=mask_fn_full,
                    score_mod_fn=score_mod_fn,
                    score_mod_bwd_fn=score_mod_bwd_fn,
                    dKV_accumulate=dKV_accumulate,
                )
                dKV_accumulate = True

    return consumer_state_Q, consumer_state_dO


@cute.jit
def _store_one_dQaccum_sm90(
    m_block,
    sdQaccum: cute.Tensor,
    gdQaccum: cute.Tensor,
    num_dQ_warp_groups: cutlass.Constexpr,
    num_threads_per_warp_group: cutlass.Constexpr,
    tma_copy_bytes_dQ,
):
    """Store dQaccum for a single m_block."""
    for warp_group_idx in cutlass.range_constexpr(num_dQ_warp_groups):
        cute.arch.cp_async_bulk_wait_group(num_dQ_warp_groups - 1 - warp_group_idx, read=True)
        cute.arch.barrier_arrive(
            barrier_id=int(NamedBarrierBwd.dQEmptyWG0) + warp_group_idx,
            number_of_threads=num_threads_per_warp_group + cute.arch.WARP_SIZE,
        )
    for warp_group_idx in cutlass.range_constexpr(num_dQ_warp_groups):
        cute.arch.barrier(
            barrier_id=int(NamedBarrierBwd.dQFullWG0) + warp_group_idx,
            number_of_threads=num_threads_per_warp_group + cute.arch.WARP_SIZE,
        )
        with cute.arch.elect_one():
            copy_utils.cpasync_reduce_bulk_add_f32(
                sdQaccum[None, warp_group_idx].iterator,
                gdQaccum[(None, warp_group_idx), m_block].iterator,
                tma_copy_bytes_dQ,
            )
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def dQaccum_store_block_sparse_bwd_sm90(
    blocksparse_tensors: BlockSparseTensors,
    batch_idx,
    head_idx,
    n_block,
    sdQaccum: cute.Tensor,
    gdQaccum: cute.Tensor,
    q_subtile_factor: cutlass.Constexpr,
    m_block_max: int,
    num_dQ_warp_groups: cutlass.Constexpr,
    num_threads_per_warp_group: cutlass.Constexpr,
    tma_copy_bytes_dQ,
):
    """SM90 backward block sparse dQaccum store with separate partial/full loops.

    Iterates partial blocks first, then full blocks, matching producer/consumer order.
    """
    q_cnt, q_idx, full_cnt, full_idx, *_ = blocksparse_tensors
    curr_q_cnt = q_cnt[batch_idx, head_idx, n_block]
    curr_q_idx = q_idx[batch_idx, head_idx, n_block, None]

    if const_expr(full_cnt is not None):
        curr_full_cnt = full_cnt[batch_idx, head_idx, n_block]
        curr_full_idx = full_idx[batch_idx, head_idx, n_block, None]
    else:
        curr_full_cnt = Int32(0)
        curr_full_idx = None

    for iter_idx in cutlass.range(curr_q_cnt * q_subtile_factor, unroll=1):
        sparse_idx = iter_idx // q_subtile_factor
        subtile_offset = iter_idx % q_subtile_factor
        m_block = curr_q_idx[sparse_idx] * q_subtile_factor + subtile_offset

        if m_block < m_block_max:
            _store_one_dQaccum_sm90(
                m_block,
                sdQaccum,
                gdQaccum,
                num_dQ_warp_groups,
                num_threads_per_warp_group,
                tma_copy_bytes_dQ,
            )

    if const_expr(full_cnt is not None):
        for iter_idx in cutlass.range(curr_full_cnt * q_subtile_factor, unroll=1):
            sparse_idx = iter_idx // q_subtile_factor
            subtile_offset = iter_idx % q_subtile_factor
            m_block = curr_full_idx[sparse_idx] * q_subtile_factor + subtile_offset

            if m_block < m_block_max:
                _store_one_dQaccum_sm90(
                    m_block,
                    sdQaccum,
                    gdQaccum,
                    num_dQ_warp_groups,
                    num_threads_per_warp_group,
                    tma_copy_bytes_dQ,
                )
