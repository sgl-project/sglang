# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer v0.7.7 (https://github.com/flashinfer-ai/flashinfer, commit
# 7ac8e6a88583dbb9ca027ba25e1787a8305cfd08),
# flashinfer/attention/prims_ts/variants/decode/kernel/reduction.py. Changed by NVIDIA as
# described in the module docstring below. FlashInfer NOTICE (Apache License 2.0,
# section 4(d)):
#   FlashInfer
#   Copyright 2025-2026 NVIDIA
#   Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)
"""CuTe DSL kernel of the wide Prims-TS split-KV reducer (see
trtllm_mha_prims_ts_reducer.py). Imported only when the reducer is enabled.

The fold is a copy of FlashInfer's
``decode_gen_parallel_separate_reduction_kernel`` runtime-split, cluster-size-one
path (0.7.7: prims_ts/variants/decode/kernel/reduction.py) with three changes:
the fragment index spans the whole (batch, KV head) output instead of one 2 KiB
slice per CTA, the load batch is a parameter instead of 2, and an optional PDL
launch-dependents trigger at entry. Without that trigger, a family planned with
the early PDL release (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER) triggers
right after the reducer's own wait, as FlashInfer's reducer does with patch 0004.
Every arithmetic step, and its order, is FlashInfer's.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_drv
from cutlass import Float32, Int32, Int64
from cutlass.experimental import primitives as prims

from sglang.srt.layers.attention import trtllm_mha_prims_ts_early as _early
from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as _fi

# FlashInfer 0.7.7's Prims-TS decode internals (see trtllm_mha_prims_ts_fi).
_red = _fi.module("reduction")
_constants = _fi.module("constants")
_q_rows = _fi.module("q_rows")
_sparse = _fi.module("sparse_metadata")
_lse = _fi.module("lse_merge")

DirectSparseMetadataView = _sparse.DirectSparseMetadataView
HeadIndexedMetadataView = _sparse.HeadIndexedMetadataView
FmhaDecodeConfig = _fi.decode_config_class()
FP32_BYTES = _constants.FP32_BYTES
OUTPUT_VALUES_PER_THREAD = _constants.OUTPUT_VALUES_PER_THREAD
PACKED_OUTPUT_REGS_PER_THREAD = _constants.PACKED_OUTPUT_REGS_PER_THREAD
PACKED_REGISTER_BYTES = _constants.PACKED_REGISTER_BYTES
PARTIAL_O_ELEMENT_BYTES = _constants.PARTIAL_O_ELEMENT_BYTES
REDUCTION_BYTES_PER_SLICE = _constants.REDUCTION_BYTES_PER_SLICE
REDUCTION_BYTES_PER_THREAD = _constants.REDUCTION_BYTES_PER_THREAD
REDUCTION_THREADS_PER_CTA = _constants.REDUCTION_THREADS_PER_CTA
SEPARATE_REDUCTION_LSE_VALUES_PER_ROW = _constants.SEPARATE_REDUCTION_LSE_VALUES_PER_ROW
UniformQueryOffsets = _q_rows.UniformQueryOffsets
_attention_sink_head_stride = _q_rows.attention_sink_head_stride
_local_head_from_q_output_row = _q_rows.local_head_from_q_output_row
_q_logical_output_row_is_valid_for_seq = _q_rows.q_logical_output_row_is_valid_for_seq
_q_physical_output_row_from_logical = _q_rows.q_physical_output_row_from_logical
_q_seq_bounds = _q_rows.q_seq_bounds
merge_log2_lse = _lse.merge_log2_lse
unpack_normalized_vec8 = _lse.unpack_normalized_vec8
_reduction_active_splits_kv = _red.reduction_active_splits_kv
_separate_workspace_row_offset = _red.separate_workspace_row_offset
_store_parallel_reduction_output = _red.store_parallel_reduction_output

# FlashInfer's launch, captured at import (before any patching).
_stock_launch = _red.launch_separate_reduction
_stock_kernel = _red.decode_gen_parallel_separate_reduction_kernel


def wide_supported(cfg: FmhaDecodeConfig) -> bool:
    """The FlashInfer schedule this reducer replaces: the production
    runtime-split reducer with one CTA per cluster."""
    return bool(
        cfg.use_parallel_separate_reduction
        and cfg.runtime_split_kv
        and not cfg.use_compact_parallel_reduction
        and cfg.parallel_reduction_cluster_size == 1
    )


@cute.kernel
def wide_parallel_reduction_kernel(
    o_iter: cute.Pointer,
    g_seqlens_kv: cute.Pointer | DirectSparseMetadataView,
    g_cu_seqlens_q: cute.Pointer | UniformQueryOffsets,
    g_partial_o: cute.Pointer,
    g_partial_stats: cute.Pointer,
    g_attention_sinks: cute.Pointer,
    g_q_output_rows: Int32,
    cfg: cutlass.Constexpr[FmhaDecodeConfig],
    static_full_split_prefix: cutlass.Constexpr[bool],
    lse_ptr: cute.Pointer | None,
    requested_splits,
    threads_per_cta: cutlass.Constexpr[int],
    load_batch: cutlass.Constexpr[int],
    early_trigger: cutlass.Constexpr[bool],
) -> None:
    thread_idx, _, _ = cute.arch.thread_idx()
    block_idx_x, h_k_idx, b_idx = cute.arch.block_idx()
    _, grid_h_k, _ = cute.arch.grid_dim()
    if cutlass.const_expr(
        cfg.use_q_token_kv_block_sparse_route
        and not cfg.shares_sparse_pattern
        and not isinstance(g_seqlens_kv, DirectSparseMetadataView)
    ):
        g_seqlens_kv = HeadIndexedMetadataView(g_seqlens_kv, grid_h_k, h_k_idx)
    if cutlass.const_expr(early_trigger):
        prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)
    logical_kv_idx = Int64(b_idx) * Int64(grid_h_k) + Int64(h_k_idx)
    attention_sink_h_r = _attention_sink_head_stride(cfg, g_q_output_rows)

    bytes_per_output_row = Int32(cfg.headdim * PARTIAL_O_ELEMENT_BYTES)
    slot_lanes = cfg.parallel_reduction_slot_lanes
    fragments_per_cta = threads_per_cta // slot_lanes
    # Stock: slice_idx * 2 KiB + (thread_idx // slot_lanes) * 16 B with 128
    # fragments per CTA; here the CTA owns fragments_per_cta consecutive ones.
    fragment_idx = block_idx_x * Int32(fragments_per_cta) + thread_idx // Int32(
        slot_lanes
    )
    lane_slot = thread_idx % Int32(slot_lanes)
    reduce_base_offset = fragment_idx * Int32(REDUCTION_BYTES_PER_THREAD)
    reduce_row_idx = reduce_base_offset // bytes_per_output_row
    reduce_col_idx = (reduce_base_offset % bytes_per_output_row) // Int32(
        PARTIAL_O_ELEMENT_BYTES
    )
    q_token_offset, seq_len_q = _q_seq_bounds(cfg, g_cu_seqlens_q, b_idx)
    active_splits_kv = Int32(requested_splits)
    valid_reduce_row = _q_logical_output_row_is_valid_for_seq(
        cfg,
        g_q_output_rows,
        reduce_row_idx,
        seq_len_q,
    )
    output_row_idx = _q_physical_output_row_from_logical(
        cfg,
        g_q_output_rows,
        grid_h_k,
        b_idx,
        h_k_idx,
        reduce_row_idx,
        q_token_offset,
    )
    attention_sink_head_idx = _local_head_from_q_output_row(
        cfg,
        g_q_output_rows,
        reduce_row_idx,
    )

    output_vals = cutlass.Array(
        Float32, OUTPUT_VALUES_PER_THREAD, space=cutlass.AddressSpace.rmem
    )
    for elem_idx in cutlass.range_constexpr(OUTPUT_VALUES_PER_THREAD):
        output_vals[elem_idx] = Float32(0.0)
    global_lse = Float32(-Float32.inf)

    prims.griddepcontrol(kind=prims.GridDepAction.WAIT)
    if cutlass.const_expr(
        not early_trigger
        and (getattr(cfg, "early_launch_dependents", False) or _early.active())
    ):
        # As FlashInfer's reducer with patch 0004 (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_
        # EARLY_TRIGGER): release the next grid once the attention grid has
        # completed; its own wait still covers this reducer's stores.
        prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)

    if cutlass.const_expr(not static_full_split_prefix):
        active_splits_kv = _reduction_active_splits_kv(
            cfg,
            g_seqlens_kv,
            b_idx,
            g_q_output_rows,
            reduce_row_idx,
            seq_len_q,
            requested_splits=requested_splits,
        )
        valid_reduce_row = valid_reduce_row & (active_splits_kv > Int32(0))

    # Runtime splits: lane l folds slots l, l + slot_lanes, ... below the
    # row's live prefix, in increasing order (cluster size one).
    split_rounds = cute.ceil_div(active_splits_kv, slot_lanes)
    for split_base_i in cutlass.range(0, split_rounds, load_batch, unroll_full=False):
        partial_lse = cutlass.Array(
            Float32, load_batch, space=cutlass.AddressSpace.rmem
        )
        partial_regs = cutlass.Array(
            Int32,
            load_batch * PACKED_OUTPUT_REGS_PER_THREAD,
            space=cutlass.AddressSpace.rmem,
        )
        split_base = Int32(split_base_i)
        for jj in cutlass.range_constexpr(load_batch):
            split_idx = (split_base + Int32(jj)) * Int32(slot_lanes) + lane_slot
            if split_idx < active_splits_kv and valid_reduce_row:
                workspace_row = _separate_workspace_row_offset(
                    logical_kv_idx,
                    split_idx,
                    reduce_row_idx,
                    g_q_output_rows,
                    cfg,
                    requested_splits=requested_splits,
                )
                stats_offset = workspace_row * Int64(
                    SEPARATE_REDUCTION_LSE_VALUES_PER_ROW * FP32_BYTES
                )
                stats_src = cutlass.inttoptr(
                    g_partial_stats.toint() + stats_offset,
                    mem_space=1,
                    dtype=Float32,
                )
                partial_lse[jj] = stats_src.load()

                partial_o_offset = workspace_row * Int64(
                    cfg.headdim * PARTIAL_O_ELEMENT_BYTES
                ) + Int64(reduce_col_idx) * Int64(PARTIAL_O_ELEMENT_BYTES)
                partial_o_src = cutlass.inttoptr(
                    g_partial_o.toint() + partial_o_offset,
                    mem_space=1,
                    dtype=Int32,
                )
                loaded_partial_regs = partial_o_src.load(
                    count=PACKED_OUTPUT_REGS_PER_THREAD,
                    alignment=PACKED_OUTPUT_REGS_PER_THREAD * PACKED_REGISTER_BYTES,
                )
                regs_base = jj * PACKED_OUTPUT_REGS_PER_THREAD
                for reg_idx in cutlass.range_constexpr(PACKED_OUTPUT_REGS_PER_THREAD):
                    partial_regs[regs_base + reg_idx] = loaded_partial_regs[reg_idx]

        for jj in cutlass.range_constexpr(load_batch):
            split_idx = (split_base + Int32(jj)) * Int32(slot_lanes) + lane_slot
            if split_idx < active_splits_kv and valid_reduce_row:
                regs_base = jj * PACKED_OUTPUT_REGS_PER_THREAD
                loaded_partial_regs = (partial_regs.data_ptr() + Int32(regs_base)).load(
                    count=PACKED_OUTPUT_REGS_PER_THREAD,
                    alignment=PACKED_REGISTER_BYTES,
                )
                new_lse, old_weight, partial_weight = merge_log2_lse(
                    global_lse,
                    partial_lse[jj],
                )
                partial_vals = unpack_normalized_vec8(
                    loaded_partial_regs, cfg.use_bf16_separate_partial_o
                )
                for elem_idx in cutlass.range_constexpr(OUTPUT_VALUES_PER_THREAD):
                    output_vals[elem_idx] = (
                        output_vals[elem_idx] * old_weight
                        + partial_vals[elem_idx] * partial_weight
                    )
                global_lse = new_lse

    if cutlass.const_expr(slot_lanes > 1):
        for lane_level in cutlass.range_constexpr((slot_lanes - 1).bit_length()):
            lane_xor = 1 << lane_level
            lane_peer_lse = Float32(
                prims.shfl_sync(
                    thread_mask=0xFFFFFFFF,
                    val=global_lse,
                    offset=lane_xor,
                    mask_and_clamp=0x1F,
                    kind=prims.Shfl.BFLY,
                )
            )
            lane_peer_vals = cutlass.Array(
                Float32, OUTPUT_VALUES_PER_THREAD, space=cutlass.AddressSpace.rmem
            )
            for elem_idx in cutlass.range_constexpr(OUTPUT_VALUES_PER_THREAD):
                lane_peer_vals[elem_idx] = Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=output_vals[elem_idx],
                        offset=lane_xor,
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                )
            lane_merged_lse, lane_own_weight, lane_peer_weight = merge_log2_lse(
                global_lse, lane_peer_lse
            )
            for elem_idx in cutlass.range_constexpr(OUTPUT_VALUES_PER_THREAD):
                output_vals[elem_idx] = (
                    output_vals[elem_idx] * lane_own_weight
                    + lane_peer_vals[elem_idx] * lane_peer_weight
                )
            global_lse = lane_merged_lse
    if valid_reduce_row and lane_slot == Int32(0):
        _store_parallel_reduction_output(
            output_vals,
            global_lse,
            o_iter,
            g_attention_sinks,
            output_row_idx,
            reduce_col_idx,
            h_k_idx,
            attention_sink_h_r,
            grid_h_k,
            attention_sink_head_idx,
            cfg,
            lse_ptr=lse_ptr,
        )


@cute.jit
def _wide_launch(
    problem_shape: tuple[Int32, Int32, Int32, Int32, Int32],
    o_iter: cute.Pointer,
    seqlens_kv_iter: cute.Pointer | DirectSparseMetadataView,
    cu_seqlens_q_iter: cute.Pointer | UniformQueryOffsets,
    partial_o_iter: cute.Pointer,
    partial_stats_iter: cute.Pointer,
    attention_sinks_iter: cute.Pointer,
    stream: cuda_drv.CUstream,
    cfg: cutlass.Constexpr[FmhaDecodeConfig],
    static_full_split_prefix: cutlass.Constexpr[bool],
    lse_ptr: cute.Pointer | None,
    requested_splits: Int32,
    runtime_q_capacity_rows: Int32,
    threads_per_cta: cutlass.Constexpr[int],
    load_batch: cutlass.Constexpr[int],
    early_trigger: cutlass.Constexpr[bool],
) -> None:
    # Row geometry as in FlashInfer's fmha_decode_separate_reduction_launch.
    b, h_q, h_k, _, _ = problem_shape
    h_r = h_q // h_k
    q_output_rows = runtime_q_capacity_rows if not cfg.fixed_seqlen else h_r
    if cutlass.const_expr(cfg.fixed_seqlen and cfg.is_multi_token_q):
        q_output_rows = h_r * Int32(cfg.max_seq_len_q)
    grid_q_output_rows = q_output_rows
    if cutlass.const_expr(
        cfg.fixed_seqlen and cfg.is_multi_token_q and cfg.heads_q_per_kv != 0
    ):
        grid_q_output_rows = cfg.heads_q_per_kv * cfg.max_seq_len_q
    num_reduction_slices = cute.math.max(
        (
            grid_q_output_rows * cfg.headdim * PARTIAL_O_ELEMENT_BYTES
            + REDUCTION_BYTES_PER_SLICE
            - 1
        )
        // REDUCTION_BYTES_PER_SLICE,
        1,
    )
    bytes_per_cta = (
        threads_per_cta // cfg.parallel_reduction_slot_lanes
    ) * REDUCTION_BYTES_PER_THREAD
    num_ctas = cute.math.max(
        (grid_q_output_rows * cfg.headdim * PARTIAL_O_ELEMENT_BYTES + bytes_per_cta - 1)
        // bytes_per_cta,
        1,
    )
    if requested_splits <= Int32(4):
        # FlashInfer's compact schedule for short runtime fanouts.
        _stock_kernel(
            o_iter,
            seqlens_kv_iter,
            cu_seqlens_q_iter,
            partial_o_iter,
            partial_stats_iter,
            attention_sinks_iter,
            q_output_rows,
            cfg,
            static_full_split_prefix,
            lse_ptr=lse_ptr,
            requested_splits=requested_splits,
            compact_schedule=True,
        ).launch(
            grid=(num_reduction_slices, h_k, b),
            block=[REDUCTION_THREADS_PER_CTA, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=cfg.use_parallel_separate_reduction_pdl,
        )
    else:
        wide_parallel_reduction_kernel(
            o_iter,
            seqlens_kv_iter,
            cu_seqlens_q_iter,
            partial_o_iter,
            partial_stats_iter,
            attention_sinks_iter,
            q_output_rows,
            cfg,
            static_full_split_prefix,
            lse_ptr,
            requested_splits,
            threads_per_cta,
            load_batch,
            early_trigger,
        ).launch(
            grid=(num_ctas, h_k, b),
            block=[threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
        )


def make_launch(threads: int, batch: int, trigger: bool):
    """A drop-in for FlashInfer's launch_separate_reduction that runs the wide
    kernel for the schedule it replaces and FlashInfer's launch for every other
    one (FlashInfer 0.7.7's launch ABI: no softmax_scale / output_scale)."""

    def _launch(
        problem_shape,
        o_iter,
        seqlens_kv_iter,
        cu_seqlens_q_iter,
        partial_o_iter,
        partial_stats_iter,
        attention_sinks_iter,
        scales,
        stream,
        cfg,
        static_full_split_prefix,
        lse_ptr,
        requested_splits,
        runtime_q_capacity_rows,
    ):
        if cutlass.const_expr(wide_supported(cfg) and requested_splits is not None):
            _wide_launch(
                problem_shape,
                o_iter,
                seqlens_kv_iter,
                cu_seqlens_q_iter,
                partial_o_iter,
                partial_stats_iter,
                attention_sinks_iter,
                stream,
                cfg,
                static_full_split_prefix,
                lse_ptr,
                requested_splits,
                runtime_q_capacity_rows,
                threads,
                batch,
                trigger,
            )
        else:
            _stock_launch(
                problem_shape,
                o_iter,
                seqlens_kv_iter,
                cu_seqlens_q_iter,
                partial_o_iter,
                partial_stats_iter,
                attention_sinks_iter,
                *scales,
                stream,
                cfg,
                static_full_split_prefix,
                lse_ptr=lse_ptr,
                requested_splits=requested_splits,
                runtime_q_capacity_rows=runtime_q_capacity_rows,
            )

    @cute.jit
    def launch_separate_reduction(
        problem_shape: tuple[Int32, Int32, Int32, Int32, Int32],
        o_iter: cute.Pointer,
        seqlens_kv_iter: cute.Pointer | DirectSparseMetadataView,
        cu_seqlens_q_iter: cute.Pointer | UniformQueryOffsets,
        partial_o_iter: cute.Pointer,
        partial_stats_iter: cute.Pointer,
        attention_sinks_iter: cute.Pointer,
        stream: cuda_drv.CUstream,
        cfg: cutlass.Constexpr[FmhaDecodeConfig],
        static_full_split_prefix: cutlass.Constexpr[bool] = False,
        lse_ptr: cute.Pointer | None = None,
        requested_splits=None,
        runtime_q_capacity_rows: Int32 = 0,
    ) -> None:
        _launch(
            problem_shape,
            o_iter,
            seqlens_kv_iter,
            cu_seqlens_q_iter,
            partial_o_iter,
            partial_stats_iter,
            attention_sinks_iter,
            (),
            stream,
            cfg,
            static_full_split_prefix,
            lse_ptr,
            requested_splits,
            runtime_q_capacity_rows,
        )

    return launch_separate_reduction
