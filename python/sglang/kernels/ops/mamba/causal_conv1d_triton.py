# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
# and https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py

import functools
import logging
from typing import Callable, List, Optional, Union

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import guard_or_false

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.spec import CapabilityRequirement, KernelBackend
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

logger = logging.getLogger(__name__)

PAD_SLOT_ID = -1


# Tokens per program of _causal_conv1d_fwd_kernel; a block_table enumerates
# (sequence, chunk) pairs in these units.
CAUSAL_CONV1D_FWD_BLOCK_M = 16


@triton.jit(do_not_specialize=["total_tokens", "num_cache_lines"])
def _causal_conv1d_fwd_kernel(  # continuous batching
    # Pointers to matrices
    x_ptr,  # (dim, cu_seqlen) holding `batch` of actual sequences + padded sequences
    w_ptr,  # (dim, width)
    bias_ptr,
    initial_states_ptr,  # conv_states_ptr
    cache_indices_ptr,  # conv_state_indices_ptr
    has_initial_states_ptr,
    query_start_loc_ptr,
    o_ptr,  # (dim, seqlen) - actually pointing to x_ptr
    block_table_ptr,  # (num_blocks, 2) int32 (seq, chunk) rows; USE_BLOCK_TABLE only
    # Matrix dimensions
    dim: tl.constexpr,
    total_tokens: tl.int32,  # cu_seqlen
    # Runtime and unspecialized: a staged copy of the state pool is sized by the
    # batch, so a constexpr here recompiles for every batch size.
    num_cache_lines,
    # Strides
    stride_x_seq: tl.constexpr,  # stride to get to next sequence,
    stride_x_dim: tl.constexpr,  # stride to get to next feature-value,
    stride_x_token: tl.constexpr,  # stride to get to next token (same feature-index, same sequence-index)
    stride_w_dim: tl.constexpr,  # stride to get to next dim-axis value
    stride_w_width: tl.constexpr,  # stride to get to next width-axis value
    stride_istate_seq: tl.constexpr,
    stride_istate_dim: tl.constexpr,
    stride_istate_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_INITIAL_STATES: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr = False,
    OUTPUT_SPLIT_SIZE: tl.constexpr = 0,
):
    conv_states_ptr = initial_states_ptr
    conv_state_indices_ptr = cache_indices_ptr
    stride_conv_state_seq = stride_istate_seq
    stride_conv_state_dim = stride_istate_dim
    stride_conv_state_tok = stride_istate_token
    state_len = (
        KERNEL_WIDTH - 1
    )  # can be passed via argument if it's not the same as this value

    # one program handles one chunk in a single sequence
    # rather than mixing sequences - to make updating initial_states across sequences efficiently

    if USE_BLOCK_TABLE:
        # CUDA-graph safe launch: the grid is a fixed upper bound on the
        # (sequence, BLOCK_M-chunk) pairs of a token bucket and each program
        # reads its pair from the table; padded rows carry pad_slot_id.
        idx_block = tl.program_id(0)
        idx_seq = tl.load(block_table_ptr + idx_block * 2)
        chunk_offset = tl.load(block_table_ptr + idx_block * 2 + 1)
    else:
        # single-sequence id
        idx_seq = tl.program_id(0)
        chunk_offset = tl.program_id(1)

    # BLOCK_N elements along the feature-dimension (channel)
    idx_feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)

    if idx_seq == pad_slot_id:
        return

    sequence_start_index = tl.load(query_start_loc_ptr + idx_seq)
    sequence_end_index = tl.load(query_start_loc_ptr + idx_seq + 1)
    # find the actual sequence length
    seqlen = sequence_end_index - sequence_start_index

    token_offset = BLOCK_M * chunk_offset
    segment_len = min(BLOCK_M, seqlen - token_offset)

    if segment_len <= 0:
        return

    # base of the sequence
    x_base = (
        x_ptr
        + sequence_start_index.to(tl.int64) * stride_x_token
        + idx_feats * stride_x_dim
    )  # [BLOCK_N,]

    if IS_CONTINUOUS_BATCHING:
        # cache_idx
        conv_state_batch_coord = tl.load(conv_state_indices_ptr + idx_seq).to(tl.int64)
    else:
        # cache_idx
        conv_state_batch_coord = idx_seq
    if USE_PAD_SLOT:  # noqa
        if conv_state_batch_coord == pad_slot_id:
            # not processing as this is not the actual sequence, but its output
            # rows belong to the caller's `out` buffer and must not stay
            # uninitialized: zero them instead.
            for idx_token in tl.static_range(BLOCK_M):
                if idx_token < segment_len:
                    output_token = (sequence_start_index + token_offset + idx_token).to(
                        tl.int64
                    )
                    if OUTPUT_SPLIT_SIZE:
                        o_ptrs = (
                            o_ptr
                            + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                            * total_tokens
                            * OUTPUT_SPLIT_SIZE
                            + output_token * OUTPUT_SPLIT_SIZE
                            + (idx_feats % OUTPUT_SPLIT_SIZE).to(tl.int64)
                        )
                    else:
                        o_ptrs = (
                            o_ptr
                            + output_token * stride_o_token
                            + idx_feats.to(tl.int64) * stride_o_dim
                        )
                    tl.store(
                        o_ptrs,
                        tl.zeros((BLOCK_N,), dtype=o_ptr.dtype.element_ty),
                        mask=idx_feats < dim,
                    )
            return
    conv_states_base = (
        conv_states_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )  # [BLOCK_N,]

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]

    # Does 2 things:
    # 1. READ prior-block init-state data - [done by every Triton programs]
    # 2. update conv_state with new data [only by the Triton program handles chunk_offset=0]
    if chunk_offset == 0:
        # read from conv_states
        load_init_state = False
        if HAS_INITIAL_STATES:  # the new HAS_INITIAL_STATES
            load_init_state = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        if load_init_state:
            # load from conv_states. Cast to x's dtype so col* keep a single
            # dtype across the whole kernel: when x is fp16 but the conv-state
            # cache is bf16 (e.g. MiniCPM-V GDN prefill), the chunk_offset==0
            # branch would otherwise produce bf16 cols while the chunk_offset>0
            # else branch (and the sliding-window reassignment) produce fp16,
            # which trips Triton's if/else phi type check on col0.
            x_elem_ty = x_ptr.dtype.element_ty
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            mask_w = idx_feats < dim
            if KERNEL_WIDTH == 2:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 3:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 4:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 5:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col3 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 3 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
        else:
            # prior-tokens are zeros (same x dtype as every other col* source)
            if KERNEL_WIDTH >= 2:  # STRATEGY1
                # first chunk and does not have prior-token, so just set to 0
                col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 3:  # STRATEGY1
                col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 4:  # STRATEGY1
                col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 5:  # STRATEGY1
                col3 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

        # STEP 2:
        # here prepare data for updating conv_state
        if (
            state_len <= seqlen
        ):  # SMALL_CACHE=True (only move part of 'x' into conv_state cache)
            # just read from 'x'
            # copy 'x' data to conv_state
            # load only 'x' data (and set 0 before 'x' if seqlen < state_len)
            idx_tokens_last = (seqlen - state_len) + tl.arange(
                0, NP2_STATELEN
            )  # [BLOCK_M]
            x_ptrs = (
                x_ptr
                + (
                    (sequence_start_index + idx_tokens_last).to(tl.int64)
                    * stride_x_token
                )[:, None]
                + (idx_feats * stride_x_dim)[None, :]
            )  # [BLOCK_M,BLOCK_N,]
            mask_x = (
                (idx_tokens_last >= 0)[:, None]
                & (idx_tokens_last < seqlen)[:, None]
                & (idx_feats < dim)[None, :]
            )  # token-index  # token-index  # feature-index
            loaded_x = tl.load(x_ptrs, mask_x, 0.0)
            new_conv_state = tl.load(x_ptrs, mask_x, 0.0)
            idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]
            conv_states_ptrs_target = (
                conv_states_base[None, :]
                + (idx_tokens_conv * stride_conv_state_tok)[:, None]
            )

            mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[None, :]
            tl.debug_barrier()  #  NOTE: use this due to bug in Triton compiler
            tl.store(conv_states_ptrs_target, new_conv_state, mask)

        else:
            if load_init_state:
                # update conv_state by shifting left, i.e. take last few cols from conv_state + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                conv_states_ptrs_source = (
                    conv_states_ptr
                    + (conv_state_batch_coord * stride_conv_state_seq)
                    + (idx_feats * stride_conv_state_dim)[None, :]
                    + ((idx_tokens_conv + seqlen) * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (
                    (conv_state_batch_coord < num_cache_lines)
                    & ((idx_tokens_conv + seqlen) < state_len)[:, None]
                    & (idx_feats < dim)[None, :]
                )
                conv_state = tl.load(conv_states_ptrs_source, mask, other=0.0)

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                loaded_x = tl.load(x_ptrs, mask_x, 0.0)

                tl.debug_barrier()  # need this due to the bug in tl.where not enforcing this when data is the result of another tl.load
                new_conv_state = tl.where(
                    mask, conv_state, loaded_x
                )  # BUG in 'tl.where'  which requires a barrier before this
                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)
            else:  # load_init_state == False
                # update conv_state by shifting left, BUT
                # set cols prior to 'x' as zeros + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                new_conv_state = tl.load(x_ptrs, mask_x, 0.0)

                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)

    else:  # chunk_offset > 0
        # read prior-token data from `x`
        load_init_state = True
        prior_tokens = x_base + (token_offset - 1).to(tl.int64) * stride_x_token
        mask_w = idx_feats < dim
        if KERNEL_WIDTH == 2:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 3:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 4:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 5:
            # ruff: noqa: F841
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col3 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 3 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")

    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    x_base_1d = x_base + token_offset.to(tl.int64) * stride_x_token  # starting of chunk

    # PRE-LOAD WEIGHTS
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 5:
        w_col4 = tl.load(w_base + 4 * stride_w_width, mask_w, other=0.0)
    # x * w promotes x to fp32 when the weights are fp32: do it once per input
    # instead of once per tap. Other dtype pairs multiply as loaded.
    W_FP32: tl.constexpr = w_col0.dtype == tl.float32
    if W_FP32:
        col0 = col0.to(tl.float32)
        if KERNEL_WIDTH >= 3:
            col1 = col1.to(tl.float32)
        if KERNEL_WIDTH >= 4:
            col2 = col2.to(tl.float32)
        if KERNEL_WIDTH >= 5:
            col3 = col3.to(tl.float32)
    mask_x_1d = idx_feats < dim
    # Input rows are loaded 8 tokens ahead of use, from a ring the static unroll
    # turns into register renaming. The compiler cannot prove x and the output do
    # not alias, so it does not hoist a row's load above the previous token's store.
    r0 = tl.load(x_base_1d, mask=mask_x_1d, other=0.0)
    r1 = tl.load(
        x_base_1d + 1 * stride_x_token, mask=mask_x_1d & (1 < segment_len), other=0.0
    )
    r2 = tl.load(
        x_base_1d + 2 * stride_x_token, mask=mask_x_1d & (2 < segment_len), other=0.0
    )
    r3 = tl.load(
        x_base_1d + 3 * stride_x_token, mask=mask_x_1d & (3 < segment_len), other=0.0
    )
    r4 = tl.load(
        x_base_1d + 4 * stride_x_token, mask=mask_x_1d & (4 < segment_len), other=0.0
    )
    r5 = tl.load(
        x_base_1d + 5 * stride_x_token, mask=mask_x_1d & (5 < segment_len), other=0.0
    )
    r6 = tl.load(
        x_base_1d + 6 * stride_x_token, mask=mask_x_1d & (6 < segment_len), other=0.0
    )
    r7 = tl.load(
        x_base_1d + 7 * stride_x_token, mask=mask_x_1d & (7 < segment_len), other=0.0
    )
    for idx_token in tl.static_range(BLOCK_M):
        # Uniform per program: a short segment skips the rest of the unrolled tokens.
        if idx_token < segment_len:
            x_new = r0
            if W_FP32:
                x_new = r0.to(tl.float32)
            r0, r1, r2, r3, r4, r5, r6 = r1, r2, r3, r4, r5, r6, r7
            if idx_token + 8 < BLOCK_M:
                r7 = tl.load(
                    x_base_1d + (idx_token + 8) * stride_x_token,
                    mask=mask_x_1d & (idx_token + 8 < segment_len),
                    other=0.0,
                )
            # Taps accumulate oldest first.
            if KERNEL_WIDTH == 2:
                acc = acc_preload + col0 * w_col0 + x_new * w_col1
                col0 = x_new
            elif KERNEL_WIDTH == 3:
                acc = acc_preload + col0 * w_col0 + col1 * w_col1 + x_new * w_col2
                col0, col1 = col1, x_new
            elif KERNEL_WIDTH == 4:
                acc = (
                    acc_preload
                    + col0 * w_col0
                    + col1 * w_col1
                    + col2 * w_col2
                    + x_new * w_col3
                )
                col0, col1, col2 = col1, col2, x_new
            else:
                acc = (
                    acc_preload
                    + col0 * w_col0
                    + col1 * w_col1
                    + col2 * w_col2
                    + col3 * w_col3
                    + x_new * w_col4
                )
                col0, col1, col2, col3 = col1, col2, col3, x_new

            if SILU_ACTIVATION:
                acc = acc / (1 + tl.exp(-acc))
            output_token = (sequence_start_index + token_offset + idx_token).to(
                tl.int64
            )
            if OUTPUT_SPLIT_SIZE:
                # Store each channel group as a contiguous [tokens, channels] plane.
                # KDA can consume Q/K/V directly without three materialization copies.
                o_ptrs = (
                    o_ptr
                    + (idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64)
                    * total_tokens
                    * OUTPUT_SPLIT_SIZE
                    + output_token * OUTPUT_SPLIT_SIZE
                    + idx_feats % OUTPUT_SPLIT_SIZE
                )
            else:
                o_ptrs = (
                    o_ptr + output_token * stride_o_token + idx_feats * stride_o_dim
                )

            tl.store(o_ptrs, acc, mask=mask_x_1d)


def _token_major_conv_operands(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous ``(tokens, dim)`` input and output buffers for a channel-last ``x``.

    A compiled graph may copy a view operand into a contiguous buffer while the kernel
    keeps the strides read at trace time; contiguous operands keep the two in agreement.
    """
    x_tokens = x.t().contiguous()
    return x_tokens, torch.empty_like(x_tokens)


def _is_dense(t: torch.Tensor) -> bool:
    """Whether ``t`` is provably contiguous; a layout that depends on an unbacked
    size is not."""
    expected_stride = 1
    for size, stride in zip(t.shape[::-1], t.stride()[::-1]):
        if guard_or_false(size == 1):
            continue
        if not guard_or_false(stride == expected_stride):
            return False
        expected_stride = expected_stride * size
    return True


def _launch_storage(t: torch.Tensor) -> torch.Tensor:
    """The contiguous tensor that ``t``'s strides describe, or ``t`` if there is none.

    A compiled graph may copy a view operand into a contiguous buffer that the strides
    read at trace time do not describe. KDA passes conv states and conv windows, and
    GDN and Mamba pass verify inputs, as views that swap the last two dims of a
    contiguous tensor; the kernels launch on that tensor instead.
    """
    if not _is_dense(t):
        storage = t.transpose(-1, -2)
        if _is_dense(storage):
            return storage
    return t


def _causal_conv1d_fn_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Union[torch.Tensor, None],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: List[int],
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data=False,
    block_table: Optional[torch.Tensor] = None,
    output_split_size: int = 0,
    **kwargs,
):
    """support varlen + continuous batching when x is 2D tensor

    x: (dim,cu_seq_len)
        cu_seq_len = total tokens of all seqs in that batch
        sequences are concatenated from left to right for varlen
    weight: (dim, width)
    conv_states: (...,dim,width - 1) itype
        updated inplace if provided
        [it use `cache_indices` to get the index to the cache of conv_state for that sequence

        conv_state[cache_indices[i]] for seq-i - to be used as initial_state when has_initial_state[i] = True
             and after that conv_state[cache_indices[i]] need to be shift-left and updated with values from 'x'
        ]
    query_start_loc: (batch + 1) int32
        The cumulative sequence lengths of the sequences in
        the batch, used to index into sequence. prepended by 0.
        if
        x = [5, 1, 1, 1] <- continuous batching (batch=4)
        then
        query_start_loc = [0, 5, 6, 7, 8] <- the starting index of the next sequence; while the last value is
           the ending index of the last sequence
        [length(query_start_loc)-1 == batch]
        for example: query_start_loc = torch.Tensor([0,10,16,17]),
        x.shape=(dim,17)
    seq_lens_cpu: (batch) int32
        The sequence lengths of the sequences in the batch
    cache_indices: (batch)  int32
        indicates the corresponding state index,
        like so: conv_state = conv_states[cache_indices[batch_id]]
    has_initial_state: (batch) bool
        indicates whether should the kernel take the current state as initial
        state for the calculations
        [single boolean for each sequence in the batch: True or False]
    bias: (dim,)
    activation: either None or "silu" or "swish" or True
    pad_slot_id: int
        if cache_indices is passed, lets the kernel identify padded
        entries that will not be processed,
        for example: cache_indices = [pad_slot_id, 1, 20, pad_slot_id]
        in this case, the kernel will not process entries at
        indices 0 and 3

    output_split_size: channel width of each independently contiguous output
        plane, or zero for the original layout. Must divide dim.
    out: same shape as `x`, or (dim // output_split_size, cu_seq_len,
        output_split_size) when output_split_size is nonzero.
    """
    if isinstance(activation, bool) and activation:
        activation = "silu"

    compiling = torch.compiler.is_compiling()
    o_ptr = None
    if compiling and x.stride(0) == 1:
        x_ptr, o_ptr = _token_major_conv_operands(x)
        x = x_ptr.t()
    else:
        x_ptr = x

    is_channel_last = (x.stride(0) == 1) & (x.stride(1) > 1)
    dim, cu_seqlen = x.shape
    if output_split_size:
        if output_split_size < 0 or dim % output_split_size:
            raise ValueError("output_split_size must be positive and divide dim")
        out = o_ptr = torch.empty(
            (dim // output_split_size, cu_seqlen, output_split_size),
            dtype=x.dtype,
            device=x.device,
        )
    elif o_ptr is not None:
        out = o_ptr.t()
    else:
        out = o_ptr = torch.empty_like(x)
    _, width = weight.shape
    state_len = width - 1
    np2_statelen = triton.next_power_of_2(state_len)

    stride_x_seq = 0
    stride_x_dim = x.stride(0)
    stride_x_token = x.stride(1)
    stride_w_dim = weight.stride(0)
    stride_w_width = weight.stride(1)
    stride_istate_seq = 0
    stride_istate_dim = 0
    stride_istate_token = 0
    num_cache_lines = 0
    if conv_states is not None:
        # extensions to support vLLM:
        # 1. conv_states is used to replaced initial_states
        # 2. conv_states serve as a cache with num cache lines can be larger than batch size
        # 3. mapping from sequence x[idx] to a cache line at index as specified via cache_indices[idx]
        # 4. computation can be skipped if cache_indices[idx] == pad_slot_id
        num_cache_lines = conv_states.size(0)
        assert (
            num_cache_lines == conv_states.shape[0]
            and dim == conv_states.shape[1]
            and width - 1 <= conv_states.shape[2]
        )
        stride_istate_seq = conv_states.stride(0)
        stride_istate_dim = conv_states.stride(1)
        stride_istate_token = conv_states.stride(2)
        # assert stride_istate_dim == 1
    if output_split_size:
        # The plane pitch uses runtime total_tokens in the kernel; do not
        # specialize the launch on every ragged prefill's token count.
        stride_o_seq = 0
        stride_o_dim = 1
        stride_o_token = output_split_size
    elif out.dim() == 2:
        stride_o_seq = 0
        stride_o_dim = out.stride(0)
        # empty_like keeps the pitch of x for a single token and packs the rest;
        # a kernel is compiled per pitch.
        stride_o_token = out.stride(1) if cu_seqlen > 1 else dim
    else:
        stride_o_seq = out.stride(0)
        stride_o_dim = out.stride(1)
        stride_o_token = out.stride(2)

    if validate_data:
        assert x.dim() == 2
        assert query_start_loc is not None
        assert query_start_loc.dim() == 1
        assert x.stride(0) == 1 or x.stride(1) == 1
        padded_batch = query_start_loc.size(0) - 1
        if bias is not None:
            assert bias.dim() == 1
            assert dim == bias.size(0)
        if cache_indices is not None:
            assert cache_indices.dim() == 1
            assert padded_batch == cache_indices.size(0)
        if has_initial_state is not None:
            assert has_initial_state.size() == (padded_batch,)
            assert conv_states is not None, (
                "ERROR: `has_initial_state` is used, which needs also `conv_states`"
            )
        assert weight.stride(1) == 1
        assert (dim, width) == weight.shape
        assert is_channel_last, "Need to run in channel-last layout"

    def grid(META):
        if block_table is not None:
            # (num_blocks, 1, feature blocks): no host-side sequence lengths.
            return (block_table.shape[0], 1, triton.cdiv(dim, META["BLOCK_N"]))
        max_seq_len = max(seq_lens_cpu)
        return (
            len(seq_lens_cpu),  # batch_size
            (max_seq_len + META["BLOCK_M"] - 1) // META["BLOCK_M"],
            triton.cdiv(dim, META["BLOCK_N"]),
        )

    _causal_conv1d_fwd_kernel[grid](
        # Pointers to matrices
        x_ptr,
        weight,
        bias,
        (
            _launch_storage(conv_states)
            if compiling and conv_states is not None
            else conv_states
        ),
        cache_indices,
        has_initial_state,
        query_start_loc,
        o_ptr,
        block_table,
        # Matrix dimensions
        dim,
        cu_seqlen,
        num_cache_lines,
        # stride
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        # others
        pad_slot_id,
        # META
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ["silu", "swish"],
        HAS_INITIAL_STATES=has_initial_state is not None,
        HAS_CACHE=conv_states is not None,
        IS_CONTINUOUS_BATCHING=cache_indices is not None,
        USE_PAD_SLOT=pad_slot_id is not None,
        NP2_STATELEN=np2_statelen,
        # launch_cooperative_grid=True
        BLOCK_M=CAUSAL_CONV1D_FWD_BLOCK_M,
        BLOCK_N=256,
        USE_BLOCK_TABLE=block_table is not None,
        OUTPUT_SPLIT_SIZE=output_split_size,
        num_stages=2,
        num_warps=2,
    )
    return out


@functools.lru_cache(maxsize=1)
def _flydsl_causal_conv1d() -> Optional[Callable]:
    """AITER's FlyDSL ``causal_conv1d_fn``, or None where it is not used.

    Same contract as the Triton kernel: one output, ``conv_states`` updated in
    place. Validated and tuned on gfx950 (MI355X) only, under SGLANG_USE_AITER.
    """
    from sglang.kernels.arch import current_arch
    from sglang.srt.environ import envs

    hip = current_arch().hip
    if (
        hip is None
        or not hip.gcn_arch.startswith("gfx95")
        or not envs.SGLANG_USE_AITER.get()
    ):
        return None
    try:
        from aiter.ops.flydsl.causal_conv1d_flydsl import (
            causal_conv1d_prefill_flydsl_fn,
        )
    except ImportError:
        logger.info("aiter FlyDSL causal conv1d unavailable; using the Triton kernel")
        return None
    return causal_conv1d_prefill_flydsl_fn


# Measured crossovers on MI355X (bf16, widths 3-4, 1-4 sequences): below these
# sizes FlyDSL is 0.88-0.99x Triton. Re-tune when either kernel changes.
_FLYDSL_MIN_NUMEL_CHANNEL_CONTIGUOUS = 1 << 22  # [tokens, dim].T, as GDN passes
_FLYDSL_MIN_NUMEL_TOKEN_CONTIGUOUS = 1 << 19  # contiguous [dim, tokens]


def _flydsl_beats_triton(x: torch.Tensor) -> bool:
    min_numel = (
        _FLYDSL_MIN_NUMEL_CHANNEL_CONTIGUOUS
        if x.stride(0) == 1
        else _FLYDSL_MIN_NUMEL_TOKEN_CONTIGUOUS
    )
    return x.numel() >= min_numel


class CausalConv1dOp(BaseFusedOp):
    op = "mamba.causal_conv1d_fn"
    # FlyDSL measured 1.1-1.8x Triton on MI355X at Qwen3.5/3.8 GDN prefill shapes.
    priority = (KernelBackend.FLYDSL, KernelBackend.TRITON)
    capabilities = {
        KernelBackend.FLYDSL: frozenset({CapabilityRequirement.HIP}),
        KernelBackend.TRITON: frozenset(),
    }

    def _auto_backend_candidates(self):
        # FlyDSL availability is fixed per process, so it is settled once here
        # instead of in a per-call backend_eligible gate.
        candidates = super()._auto_backend_candidates()
        if _flydsl_causal_conv1d() is None:
            return tuple(b for b in candidates if b is not KernelBackend.FLYDSL)
        return candidates

    def _torch_compile_forward(self, num_tokens: int) -> None:
        return None

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError("causal_conv1d_fn has no native implementation")

    def forward_triton(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Union[torch.Tensor, None],
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens_cpu: List[int],
        cache_indices: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None,
        activation: Optional[str] = "silu",
        pad_slot_id: int = PAD_SLOT_ID,
        validate_data=False,
        block_table: Optional[torch.Tensor] = None,
        output_split_size: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        return _causal_conv1d_fn_triton(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            seq_lens_cpu,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            validate_data=validate_data,
            block_table=block_table,
            output_split_size=output_split_size,
            **kwargs,
        )

    def forward_flydsl(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Union[torch.Tensor, None],
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens_cpu: List[int],
        cache_indices: Optional[torch.Tensor] = None,
        has_initial_state: Optional[torch.Tensor] = None,
        activation: Optional[str] = "silu",
        pad_slot_id: int = PAD_SLOT_ID,
        validate_data=False,
        block_table: Optional[torch.Tensor] = None,
        output_split_size: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        flydsl_conv = _flydsl_causal_conv1d()
        if flydsl_conv is None:
            raise NotImplementedError(f"{self._op_label()}: FlyDSL is unavailable")
        # Block-table and split-output launches are Triton-only;
        # strided conv-state pools were not validated with FlyDSL. The FlyDSL switch
        # depends on the whole batch's size, so batch-invariant mode keeps Triton:
        # otherwise a request's prefill would run either kernel depending on its batchmates.
        if (
            block_table is None
            and not output_split_size
            and (conv_states is None or conv_states.is_contiguous())
            and _flydsl_beats_triton(x)
            and not is_batch_invariant_mode_enabled()
        ):
            try:
                return flydsl_conv(
                    x,
                    weight,
                    bias,
                    conv_states,
                    query_start_loc,
                    seq_lens_cpu,
                    cache_indices=cache_indices,
                    has_initial_state=has_initial_state,
                    activation=activation,
                    pad_slot_id=pad_slot_id,
                    validate_data=validate_data,
                )
            except ValueError as exc:
                # AITER raises on shapes and dtypes it does not cover.
                logger.debug("FlyDSL causal conv1d declined this batch: %s", exc)
        return self.forward_triton(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            seq_lens_cpu,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            validate_data=validate_data,
            block_table=block_table,
            output_split_size=output_split_size,
            **kwargs,
        )


_CAUSAL_CONV1D_OP = CausalConv1dOp()


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Union[torch.Tensor, None],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: List[int],
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data=False,
    block_table: Optional[torch.Tensor] = None,
    output_split_size: int = 0,
    **kwargs,
) -> torch.Tensor:
    return _CAUSAL_CONV1D_OP(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        seq_lens_cpu,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation=activation,
        pad_slot_id=pad_slot_id,
        validate_data=validate_data,
        block_table=block_table,
        output_split_size=output_split_size,
        **kwargs,
    )


QWEN38_GDN_NUM_QK_HEADS = 16
QWEN38_GDN_NUM_V_HEADS = 48
QWEN38_GDN_HEAD_DIM = 128
QWEN38_GDN_QKV_DIM = (
    2 * QWEN38_GDN_NUM_QK_HEADS * QWEN38_GDN_HEAD_DIM
    + QWEN38_GDN_NUM_V_HEADS * QWEN38_GDN_HEAD_DIM
)
# _qwen38_gdn_prologue_kernel tile: TILE_M tokens x 256 channels (two 128-wide
# heads, so a program's channels are all q, all k or all v, and the q/k L2 norm
# and the value-head gates stay inside the program).
QWEN38_GDN_PROLOGUE_TILE_M = 32
QWEN38_GDN_PROLOGUE_TILE_WARPS = 4


def can_use_qwen38_gdn_prefill_prologue(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: List[int],
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    activation: Optional[str] = "silu",
) -> tuple[bool, str]:
    """Fail-closed contract for the Qwen3.8 TP1 fused prefill producer."""
    # The Qwen3.8 GDN Conv1D has no bias, so bias may be None.
    tensors = (
        x,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        A_log,
        a,
        b,
        dt_bias,
    ) + (() if bias is None else (bias,))
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return False, "all inputs must be torch.Tensor instances"
    if torch.version.hip is None or not all(tensor.is_cuda for tensor in tensors):
        return False, "ROCm tensors are required"
    if len({tensor.device for tensor in tensors}) != 1:
        return False, "all tensors must be on one device"
    try:
        arch = torch.cuda.get_device_properties(x.device).gcnArchName.split(":", 1)[0]
    except Exception as exc:  # noqa: BLE001
        return False, f"architecture detection failed ({exc})"
    if arch != "gfx950":
        return False, f"gfx950 is required, got {arch}"
    if x.ndim != 2 or x.shape[0] != QWEN38_GDN_QKV_DIM or x.shape[1] <= 0:
        return False, "x must have shape [10240, T] with T > 0"

    num_tokens = x.shape[1]
    if weight.shape != (QWEN38_GDN_QKV_DIM, 4):
        return False, "Conv1D weight must have shape [10240, 4]"
    if bias is not None and bias.shape != (QWEN38_GDN_QKV_DIM,):
        return False, "Conv1D bias must have shape [10240]"
    if (
        conv_states.ndim != 3
        or conv_states.shape[1] != QWEN38_GDN_QKV_DIM
        or conv_states.shape[2] < 3
        or not conv_states.is_contiguous()
    ):
        return False, "Conv1D state must be contiguous [slots, 10240, >=3]"
    expected_gate_shape = (num_tokens, QWEN38_GDN_NUM_V_HEADS)
    if a.shape != expected_gate_shape or b.shape != expected_gate_shape:
        return False, "raw A/B projections must have shape [T, 48]"
    if A_log.shape != (QWEN38_GDN_NUM_V_HEADS,) or dt_bias.shape != (
        QWEN38_GDN_NUM_V_HEADS,
    ):
        return False, "A_log and dt_bias must have shape [48]"

    if query_start_loc.ndim != 1 or query_start_loc.numel() < 2:
        return False, "query_start_loc must be rank-1 with at least two entries"
    num_sequences = query_start_loc.numel() - 1
    if cache_indices.shape != (num_sequences,) or has_initial_state.shape != (
        num_sequences,
    ):
        return False, "state metadata must have one entry per sequence"
    if len(seq_lens_cpu) != num_sequences:
        return False, "seq_lens_cpu must have one entry per sequence"
    sequence_lengths = [int(length) for length in seq_lens_cpu]
    if any(length <= 0 for length in sequence_lengths):
        return False, "zero-length or padded sequences are unsupported"
    if sum(sequence_lengths) != num_tokens:
        return False, "sequence lengths must cover exactly T tokens"

    if x.dtype is not torch.bfloat16:
        return False, "Qwen3.8 fused prefill requires BF16 projections"
    if any(
        tensor.dtype is not torch.bfloat16
        for tensor in (weight, bias, conv_states, a, b)
        if tensor is not None
    ):
        return False, "Conv1D, state, and raw gate tensors must be BF16"
    if A_log.dtype is not torch.float32:
        return False, "A_log must be FP32"
    if dt_bias.dtype not in (torch.bfloat16, torch.float32):
        return False, "dt_bias must be BF16 or FP32"
    if query_start_loc.dtype not in (torch.int32, torch.int64):
        return False, "query_start_loc must be int32 or int64"
    if cache_indices.dtype not in (torch.int32, torch.int64):
        return False, "cache_indices must be int32 or int64"
    if has_initial_state.dtype is not torch.bool:
        return False, "has_initial_state must be bool"

    if x.stride(0) != 1 or x.stride(1) < QWEN38_GDN_QKV_DIM:
        return False, "x must be non-overlapping with a unit feature stride"
    if weight.stride(1) != 1 or (bias is not None and bias.stride(0) != 1):
        return False, "Conv1D weight/bias inner dimensions must be contiguous"
    if a.stride(1) != 1 or b.stride(1) != 1:
        return False, "raw A/B head dimensions must have unit stride"
    if A_log.stride(0) != 1 or dt_bias.stride(0) != 1:
        return False, "gate parameter vectors must be contiguous"
    if not query_start_loc.is_contiguous() or not cache_indices.is_contiguous():
        return False, "sequence and cache indices must be contiguous"
    if not has_initial_state.is_contiguous():
        return False, "has_initial_state must be contiguous"
    if activation not in ("silu", "swish"):
        return False, "activation must be silu or swish"
    return True, "eligible"


@triton.jit
def _qwen38_gdn_new_state(x_seq, stride_x_token, seqlen, p, s0, s1, s2):
    """Position p of the new 3-token conv state: token seqlen - 3 + p of the
    sequence, or the old state's position seqlen + p before the sequence."""
    src = seqlen - 3 + p
    old = tl.where(seqlen + p == 0, s0, tl.where(seqlen + p == 1, s1, s2))
    # 64-bit: src * a 16384-element row stride passes 2^31 at token 131072.
    x_ptrs = x_seq + src.to(tl.int64) * stride_x_token
    from_x = tl.load(x_ptrs, mask=src >= 0, other=0.0)
    return tl.where(src >= 0, from_x, old)


@triton.jit
def _qwen38_gdn_prologue_kernel(
    x_ptr,  # (dim, tokens) view with a unit feature stride
    w_ptr,  # (dim, KERNEL_WIDTH)
    bias_ptr,
    conv_states_ptr,  # (slots, dim, >= KERNEL_WIDTH - 1)
    cache_indices_ptr,
    has_initial_state_ptr,
    query_start_loc_ptr,
    q_ptr,  # (tokens, NUM_QK_HEADS, HEAD_DIM)
    k_ptr,
    v_ptr,  # (tokens, NUM_V_HEADS, HEAD_DIM)
    g_ptr,  # (tokens, NUM_V_HEADS) fp32
    beta_ptr,
    A_log_ptr,
    a_ptr,  # (tokens, NUM_V_HEADS)
    b_ptr,
    dt_bias_ptr,
    stride_x_token,
    stride_w_dim,
    stride_state_seq,
    stride_state_dim,
    stride_state_token,
    stride_a_token,
    stride_b_token,
    pad_slot_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    NUM_QK_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Conv1D + SiLU of a BLOCK_M x BLOCK_N (token, channel) tile of one
    sequence, written as q, k or v; value blocks also write their heads' gates.

    The per-element math is causal_conv1d_fn's (same tap order and BF16
    products, same rounding point) followed by fused_gdn_gating's, so v, g,
    beta and the conv state are bit-identical to the unfused path. q and k
    leave L2-normalized per head as l2norm_fwd would normalize them (within
    one BF16 ulp).
    """
    tl.static_assert(KERNEL_WIDTH == 4)
    STATE_LEN: tl.constexpr = KERNEL_WIDTH - 1
    QK_DIM: tl.constexpr = NUM_QK_HEADS * HEAD_DIM
    V_DIM: tl.constexpr = NUM_V_HEADS * HEAD_DIM
    i_seq = tl.program_id(0)
    i_blk = tl.program_id(1)
    feat0 = tl.program_id(2) * BLOCK_N

    seq_start = tl.load(query_start_loc_ptr + i_seq).to(tl.int64)
    seqlen = (tl.load(query_start_loc_ptr + i_seq + 1) - seq_start).to(tl.int32)
    t0 = i_blk * BLOCK_M
    if t0 >= seqlen:
        return
    cache_idx = tl.load(cache_indices_ptr + i_seq).to(tl.int64)
    # A padded row reads no input or state and writes no state: q, k and v come
    # out zero, as causal_conv1d_fn leaves them; its gates still come from a, b.
    live = cache_idx != pad_slot_id
    has_init = tl.load(has_initial_state_ptr + i_seq).to(tl.int1) & live

    # 64-bit scalar bases per tile; offsets inside the tile stay 32-bit.
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    rows = t0 + offs_m
    in_seq = rows < seqlen
    tile_start = seq_start + t0
    x_tile = x_ptr + tile_start * stride_x_token + feat0
    state_base = (
        conv_states_ptr + cache_idx * stride_state_seq + feat0 * stride_state_dim
    )
    # The conv state (the KERNEL_WIDTH - 1 = 3 tokens before the sequence, zeros
    # without an initial state) is read by the sequence's first block only, as
    # three channel vectors that stand in for the taps' rows before the start.
    first = i_blk == 0
    state_cols = state_base + offs_n * stride_state_dim
    state_mask = (offs_n < BLOCK_N) & first & has_init
    s0 = tl.load(state_cols, mask=state_mask, other=0.0)
    s1 = tl.load(state_cols + stride_state_token, mask=state_mask, other=0.0)
    s2 = tl.load(state_cols + 2 * stride_state_token, mask=state_mask, other=0.0)

    if HAS_BIAS:
        acc = (
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            + tl.load(
                bias_ptr + feat0 + offs_n, mask=(offs_n < BLOCK_N) & live, other=0.0
            ).to(tl.float32)[None, :]
        )
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Tap j multiplies the token 3 - j places back (the Conv1D kernel's order).
    for j in tl.static_range(KERNEL_WIDTH):
        back = KERNEL_WIDTH - 1 - j
        src = rows - back
        xj = tl.load(
            x_tile + (offs_m - back)[:, None] * stride_x_token + offs_n[None, :],
            mask=((src >= 0) & in_seq & live)[:, None],
            other=0.0,
        )
        # Only a first block has rows before the start: the branch (uniform
        # per program) keeps the selects out of every other block.
        if first:
            if back >= 1:
                xj = tl.where((src == -1)[:, None], s2[None, :], xj)
            if back >= 2:
                xj = tl.where((src == -2)[:, None], s1[None, :], xj)
            if back >= 3:
                xj = tl.where((src == -3)[:, None], s0[None, :], xj)
        wj = tl.load(w_ptr + (feat0 + offs_n) * stride_w_dim + j)
        # The BF16 product x * w as a bf16 * bf16 multiply gives it: exact in
        # fp32 (8-bit significands), rounded once to BF16. Spelled out so that
        # gfx950's convert instruction does the rounding; the implicit BF16
        # multiply rounds with integer ops (~5 VALU per element and tap), and
        # this kernel is VALU-bound. Same bits.
        prod = (xj.to(tl.float32) * wj.to(tl.float32)[None, :]).to(tl.bfloat16)
        acc += prod.to(tl.float32)
    acc = acc / (1 + tl.exp(-acc))
    y = acc.to(x_ptr.dtype.element_ty)

    out_mask = in_seq[:, None]
    if feat0 < 2 * QK_DIM:
        heads = tl.reshape(y.to(tl.float32), (BLOCK_M, BLOCK_N // HEAD_DIM, HEAD_DIM))
        var = tl.sum(heads * heads, axis=2)
        heads = heads / tl.sqrt(var + L2NORM_EPS)[:, :, None]
        y = tl.reshape(heads, (BLOCK_M, BLOCK_N)).to(x_ptr.dtype.element_ty)
        if feat0 < QK_DIM:
            out = q_ptr + tile_start * QK_DIM + feat0
        else:
            out = k_ptr + tile_start * QK_DIM + (feat0 - QK_DIM)
        tl.store(out + offs_m[:, None] * QK_DIM + offs_n[None, :], y, mask=out_mask)
    else:
        out = v_ptr + tile_start * V_DIM + (feat0 - 2 * QK_DIM)
        tl.store(out + offs_m[:, None] * V_DIM + offs_n[None, :], y, mask=out_mask)
        # The gates of this block's value heads.
        head0 = (feat0 - 2 * QK_DIM) // HEAD_DIM
        offs_h = tl.arange(0, BLOCK_N // HEAD_DIM)
        raw_a = tl.load(
            a_ptr
            + tile_start * stride_a_token
            + head0
            + (offs_m[:, None] * stride_a_token + offs_h[None, :]),
            mask=out_mask,
            other=0.0,
        )
        raw_b = tl.load(
            b_ptr
            + tile_start * stride_b_token
            + head0
            + (offs_m[:, None] * stride_b_token + offs_h[None, :]),
            mask=out_mask,
            other=0.0,
        )
        A_log = tl.load(A_log_ptr + head0 + offs_h)
        dt_bias = tl.load(dt_bias_ptr + head0 + offs_h)
        gate_x = raw_a.to(tl.float32) + dt_bias.to(tl.float32)[None, :]
        softplus = tl.where(
            gate_x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(gate_x)), gate_x
        )
        gate_g = -tl.exp(A_log.to(tl.float32))[None, :] * softplus
        gate_beta = tl.sigmoid(raw_b.to(tl.float32))
        gate_offs = offs_m[:, None] * NUM_V_HEADS + offs_h[None, :]
        gate_base = tile_start * NUM_V_HEADS + head0
        tl.store(g_ptr + gate_base + gate_offs, gate_g, mask=out_mask)
        # Match fused_gdn_gating: sigmoid rounds to the raw B dtype.
        tl.store(
            beta_ptr + gate_base + gate_offs,
            gate_beta.to(b_ptr.dtype.element_ty),
            mask=out_mask,
        )

    if first & live:
        # The new conv state: the sequence's last 3 tokens, preceded by the old
        # state's tail when the sequence is shorter than that. Stored after
        # every lane of this program has read the old state.
        x_seq = x_ptr + seq_start * stride_x_token + feat0 + offs_n
        n0 = _qwen38_gdn_new_state(x_seq, stride_x_token, seqlen, 0, s0, s1, s2)
        n1 = _qwen38_gdn_new_state(x_seq, stride_x_token, seqlen, 1, s0, s1, s2)
        n2 = _qwen38_gdn_new_state(x_seq, stride_x_token, seqlen, 2, s0, s1, s2)
        tl.debug_barrier()
        tl.store(state_cols, n0)
        tl.store(state_cols + stride_state_token, n1)
        tl.store(state_cols + 2 * stride_state_token, n2)


def qwen38_gdn_prefill_prologue(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: List[int],
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    activation: Optional[str] = "silu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse Conv1D, QKV layout emission, and raw gate preparation. q and k
    come out L2-normalized per head (l2norm_fwd's eps); v, g and beta are
    bit-identical to causal_conv1d_fn followed by fused_gdn_gating."""
    eligible, reason = can_use_qwen38_gdn_prefill_prologue(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        seq_lens_cpu,
        cache_indices,
        has_initial_state,
        A_log,
        a,
        b,
        dt_bias,
        activation,
    )
    if not eligible:
        raise ValueError(f"Ineligible Qwen3.8 GDN prefill prologue: {reason}")

    num_tokens = x.shape[1]
    q = torch.empty(
        (1, num_tokens, QWEN38_GDN_NUM_QK_HEADS, QWEN38_GDN_HEAD_DIM),
        dtype=x.dtype,
        device=x.device,
    )
    k = torch.empty_like(q)
    v = torch.empty(
        (1, num_tokens, QWEN38_GDN_NUM_V_HEADS, QWEN38_GDN_HEAD_DIM),
        dtype=x.dtype,
        device=x.device,
    )
    g = torch.empty(
        (1, num_tokens, QWEN38_GDN_NUM_V_HEADS),
        dtype=torch.float32,
        device=x.device,
    )
    beta = torch.empty_like(g)

    tile_n = 2 * QWEN38_GDN_HEAD_DIM
    grid = (
        len(seq_lens_cpu),
        triton.cdiv(max(seq_lens_cpu), QWEN38_GDN_PROLOGUE_TILE_M),
        QWEN38_GDN_QKV_DIM // tile_n,
    )
    _qwen38_gdn_prologue_kernel[grid](
        x,
        weight,
        bias,
        conv_states,
        cache_indices,
        has_initial_state,
        query_start_loc,
        q,
        k,
        v,
        g,
        beta,
        A_log,
        a,
        b,
        dt_bias,
        x.stride(1),
        weight.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        a.stride(0),
        b.stride(0),
        PAD_SLOT_ID,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=weight.shape[1],
        NUM_QK_HEADS=QWEN38_GDN_NUM_QK_HEADS,
        NUM_V_HEADS=QWEN38_GDN_NUM_V_HEADS,
        HEAD_DIM=QWEN38_GDN_HEAD_DIM,
        L2NORM_EPS=1e-6,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_M=QWEN38_GDN_PROLOGUE_TILE_M,
        BLOCK_N=tile_n,
        num_warps=QWEN38_GDN_PROLOGUE_TILE_WARPS,
    )
    return q, k, v, g, beta


# HAS_EAGLE_TREE_CUSTOM_ATTN_MASK is added to support eagle tree attention mask
# retrieve_next_token_ptr: [N, NP2_T], retrieve_next_sibling_ptr: [N, NP2_T]
# e.g. for a sequence of length 4, the eagle tree attention structure is:
# retrieve_next_token=[1, 3, -1, -1] -> retrieve_next_token[i]: the 1st child token of token i
# retrieve_next_sibling=[-1, 2, -1, -1] -> retrieve_next_sibling[i]: the 1st tree sibling token of token i
# retrieve_parent_token=[n/a, 0, 0, 1] -> retrieve_parent_token[i]: the parent token of token i
# Tree:
#    0
#   / \
#  1   2
# /
# 3
# When calculating token 3's convolution, it should conv to token 1 (parent) and token 0 (grand-parent)
# When calculating token 2's convolution, it should conv to token 0 (parent)
# This kernel is a fused kernel which will also produce retrieve_parent_token based on retrieve_next_token & retrieve_next_sibling
@triton.jit()
def _causal_conv1d_update_kernel(
    # Pointers to matrices
    x_ptr,  # (batch, dim, seqlen)
    w_ptr,  # (dim, width)
    bias_ptr,
    conv_state_ptr,
    cache_seqlens_ptr,  # circular buffer
    conv_state_indices_ptr,
    num_accept_tokens_ptr,
    intermediate_conv_window_ptr,
    intermediate_state_indices_ptr,
    retrieve_next_token_ptr,
    retrieve_next_sibling_ptr,
    retrieve_parent_token_ptr,
    o_ptr,  # (batch, dim, seqlen)
    # Matrix dimensions
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines: tl.constexpr,  # added to support vLLM larger cache lines
    # Strides
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_inter_seq: tl.constexpr,
    stride_inter_step: tl.constexpr,
    stride_inter_dim: tl.constexpr,
    stride_inter_win: tl.constexpr,
    stride_intermediate_state_indices: tl.constexpr,
    stride_retrieve_next_token_seq: tl.constexpr,
    stride_retrieve_next_token_token: tl.constexpr,
    stride_retrieve_next_sibling_seq: tl.constexpr,
    stride_retrieve_next_sibling_token: tl.constexpr,
    stride_retrieve_parent_token_seq: tl.constexpr,
    stride_retrieve_parent_token_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    NP2_SEQLEN: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_INTERMEDIATE: tl.constexpr,
    HAS_EAGLE_TREE_CUSTOM_ATTN_MASK: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    DEDUP_CONV_WINDOW: tl.constexpr = False,
    NP2_WINDOW_COLS: tl.constexpr = 1,
):
    # ruff: noqa: E501
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return

    # [BLOCK_N,] elements along the feature-dimension (channel)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)

    if IS_CONTINUOUS_BATCHING:
        # mask = idx_seq < batch
        conv_state_batch_coord = tl.load(
            conv_state_indices_ptr + idx_seq * stride_state_indices
        ).to(tl.int64)
        if SAVE_INTERMEDIATE:
            intermediate_state_batch_coord = tl.load(
                intermediate_state_indices_ptr
                + idx_seq * stride_intermediate_state_indices
            ).to(tl.int64)
    else:
        conv_state_batch_coord = idx_seq
    if USE_PAD_SLOT:  # noqa
        if conv_state_batch_coord == pad_slot_id:
            # not processing as this is not the actual sequence, but its output
            # rows belong to the caller's `out` buffer and must not stay
            # uninitialized: zero them instead. conv_state/conv_window stay
            # untouched for padded slots.
            zeros = tl.zeros((BLOCK_N,), dtype=o_ptr.dtype.element_ty)
            for idx_token in tl.static_range(seqlen):
                o_ptrs = (
                    o_ptr
                    + idx_seq.to(tl.int64) * stride_o_seq
                    + idx_token * stride_o_token
                    + idx_feats.to(tl.int64) * stride_o_dim
                )
                tl.store(o_ptrs, zeros, mask=idx_feats < dim)
            if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
                if tl.program_id(1) == 0:
                    idx_tokens = tl.arange(0, NP2_SEQLEN)
                    retrieve_parent_token_ptrs = (
                        retrieve_parent_token_ptr
                        + idx_seq.to(tl.int64) * stride_retrieve_parent_token_seq
                        + idx_tokens.to(tl.int64) * stride_retrieve_parent_token_token
                    )
                    tl.store(
                        retrieve_parent_token_ptrs,
                        tl.zeros(
                            (NP2_SEQLEN,),
                            dtype=retrieve_parent_token_ptr.dtype.element_ty,
                        ),
                        mask=idx_tokens < seqlen,
                    )
            return

    if IS_SPEC_DECODING:
        # The rolling of conv state:
        #
        # Before forward, the conv_state is:
        # [history1, history2, ..., historyM].
        #
        # After forward, the conv_state becomes:
        # [history2, ..., historyM, draft1, draft2, ..., draftN].
        #
        # After acceptance, it becomes:
        #
        # - accept 1 tokens: [history2, ..., historyM, draft1]
        # - accept 2 tokens: [history3, ..., historyM, draft1, draft2]
        # - and so on.
        conv_state_token_offset = tl.load(num_accept_tokens_ptr + idx_seq) - 1
    else:
        conv_state_token_offset = 0

    # STEP 1: READ init_state data
    conv_states_base = (
        conv_state_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )
    mask_w = idx_feats < dim

    prior_tokens = conv_states_base + conv_state_token_offset * stride_conv_state_tok
    if KERNEL_WIDTH >= 2:
        conv_states_ptrs = prior_tokens  # [BLOCK_N]
        col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 3:
        conv_states_ptrs = prior_tokens + 1 * stride_conv_state_tok  # [BLOCK_N]
        col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 4:
        conv_states_ptrs = prior_tokens + 2 * stride_conv_state_tok  # [BLOCK_N]
        col2 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH == 5:
        conv_states_ptrs = prior_tokens + 3 * stride_conv_state_tok  # [BLOCK_N]
        col3 = tl.load(conv_states_ptrs, mask_w, 0.0)

    # STEP 2: assume state_len > seqlen
    idx_tokens = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

    # The conv_state updates works in a sliding window manner,
    # at each forward pass, the tokens are shift by 1, so we
    # load since idx_tokens + 1.
    conv_state_ptrs_source = (
        conv_state_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + conv_state_token_offset * stride_conv_state_tok
        + (idx_feats * stride_conv_state_dim)[None, :]
        + ((idx_tokens + (1 if IS_SPEC_DECODING else seqlen)) * stride_conv_state_tok)[
            :, None
        ]
    )  # [BLOCK_M, BLOCK_N]
    mask = (
        (conv_state_batch_coord < num_cache_lines)
        & ((idx_tokens + seqlen) < state_len)[:, None]
        & (idx_feats < dim)[None, :]
    )
    conv_state = tl.load(conv_state_ptrs_source, mask, other=0.0)

    VAL = state_len - seqlen
    x_base = x_ptr + (idx_seq * stride_x_seq) + (idx_feats * stride_x_dim)  # [BLOCK_N]

    x_ptrs = (
        x_base[None, :] + ((idx_tokens - VAL) * stride_x_token)[:, None]
    )  # [BLOCK_M, BLOCK_N]

    mask_x = (
        (idx_tokens - VAL >= 0)[:, None]
        & (idx_tokens - VAL < seqlen)[:, None]
        & (idx_feats < dim)[None, :]
    )  # token-index  # token-index  # feature-index
    loaded_x = tl.load(x_ptrs, mask_x, 0.0)
    tl.debug_barrier()

    new_conv_state = tl.where(mask, conv_state, loaded_x)

    conv_state_base = (
        conv_state_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )  # [BLOCK_N,]
    conv_state_ptrs_target = (
        conv_state_base + (idx_tokens * stride_conv_state_tok)[:, None]
    )  # [BLOCK_M, BLOCK_N]
    mask = (idx_tokens < state_len)[:, None] & (idx_feats < dim)[None, :]
    tl.store(conv_state_ptrs_target, new_conv_state, mask)

    # STEP 3: init accumulator
    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # STEP 4:
    # PRE-LOAD WEIGHTS
    # first kernel column, configured for weights to handle BLOCK_N features in range
    if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
        idx_tokens = tl.arange(0, NP2_SEQLEN)  # [BLOCK_M]
        # Update parent mapping for all tokens at once using vectorized operations
        mask_retrieve = idx_tokens < seqlen
        retrieve_next_token_base = (
            retrieve_next_token_ptr
            + (idx_seq * stride_retrieve_next_token_seq)
            + idx_tokens * stride_retrieve_next_token_token
        )
        retrieve_next_tokens = tl.load(retrieve_next_token_base, mask_retrieve)
        retrieve_next_sibling_base = (
            retrieve_next_sibling_ptr
            + (idx_seq * stride_retrieve_next_sibling_seq)
            + idx_tokens * stride_retrieve_next_sibling_token
        )
        retrieve_next_siblings = tl.load(retrieve_next_sibling_base, mask_retrieve)
        parent_idx_tokens = tl.zeros((NP2_SEQLEN,), dtype=tl.int32)

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)

    x_base_1d = x_base  # starting of chunk [BLOCK_N]
    mask_x_1d = idx_feats < dim

    if SAVE_INTERMEDIATE and DEDUP_CONV_WINDOW:
        tl.static_assert(KERNEL_WIDTH == 4)
        tl.static_assert(not HAS_EAGLE_TREE_CUSTOM_ATTN_MASK)
        # Deduplicated window (KERNEL_WIDTH == 4, linear chain): step t's window is
        # columns t..t+2 of one shared per-channel row
        # [state[1], state[2], x_0, ..., x_{seqlen-1}]. Write those seqlen + 2
        # columns as one [BLOCK_N, NP2_WINDOW_COLS] tile instead of three
        # lane-strided stores per token; the bytes are the same.
        idx_c = tl.arange(0, NP2_WINDOW_COLS)
        x_win = tl.load(
            x_base[:, None] + ((idx_c - 2) * stride_x_token)[None, :],
            mask_w[:, None] & ((idx_c >= 2) & (idx_c < seqlen + 2))[None, :],
            other=0.0,
        )
        win = tl.where(
            (idx_c == 0)[None, :],
            col1[:, None],
            tl.where((idx_c == 1)[None, :], col2[:, None], x_win),
        )
        tl.store(
            intermediate_conv_window_ptr
            + intermediate_state_batch_coord * stride_inter_seq
            + (idx_feats * stride_inter_dim)[:, None]
            + (idx_c * stride_inter_win)[None, :],
            win,
            mask=mask_w[:, None] & (idx_c < seqlen + 2)[None, :],
        )

    # STEP 5: compute each token
    for idx_token in tl.static_range(seqlen):
        acc = acc_preload

        if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
            # set the parent index of the next token in the eagle tree
            # next token's parent is the current token
            retrieve_next_token_idx = tl.sum(
                tl.where(idx_tokens == idx_token, retrieve_next_tokens, 0)
            )
            if retrieve_next_token_idx != -1:  # pad slot id
                parent_idx_tokens = tl.where(
                    idx_tokens == retrieve_next_token_idx,
                    idx_token,
                    parent_idx_tokens,
                )
            # next token's parent is the parent of the current token
            retrieve_sibling_token_idx = tl.sum(
                tl.where(idx_tokens == idx_token, retrieve_next_siblings, 0)
            )
            if retrieve_sibling_token_idx != -1:  # pad slot id
                parent_idx_token = tl.sum(
                    tl.where(idx_tokens == idx_token, parent_idx_tokens, 0)
                )
                parent_idx_tokens = tl.where(
                    idx_tokens == retrieve_sibling_token_idx,
                    parent_idx_token,
                    parent_idx_tokens,
                )

            _idx_token = idx_token
            x_ptrs_1d = x_base_1d + _idx_token * stride_x_token  # [BLOCK_N]
            matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            # convolution operation: itself * wcol[-1] + parent * wcol[-2] + grand-parent * wcol[-3] + ...
            for j in tl.static_range(KERNEL_WIDTH):
                if KERNEL_WIDTH == 2:
                    if j == 0:
                        matrix_w = w_col1
                    else:
                        matrix_w = w_col0
                elif KERNEL_WIDTH == 3:
                    if j == 0:
                        matrix_w = w_col2
                    elif j == 1:
                        matrix_w = w_col1
                    else:
                        matrix_w = w_col0
                elif KERNEL_WIDTH == 4:
                    if j == 0:
                        matrix_w = w_col3
                    elif j == 1:
                        matrix_w = w_col2
                    elif j == 2:
                        matrix_w = w_col1
                    else:
                        matrix_w = w_col0

                if SAVE_INTERMEDIATE:
                    # Save the window state after consuming this token
                    # Layout: [seq(cache line), step, dim, win(K-1)]
                    base_ptr = (
                        intermediate_conv_window_ptr
                        + intermediate_state_batch_coord * stride_inter_seq
                        + idx_token * stride_inter_step
                        + idx_feats * stride_inter_dim
                    )

                    # store itself in KERNEL_WIDTH-2 slot, parent in KERNEL_WIDTH-3 slot, grand-parent in KERNEL_WIDTH-4 slot, ...
                    if KERNEL_WIDTH - j - 2 >= 0:
                        tl.store(
                            base_ptr + (KERNEL_WIDTH - j - 2) * stride_inter_win,
                            matrix_x,
                            mask=mask_w,
                        )

                acc += matrix_x * matrix_w

                # move to parent for next iteration
                if _idx_token > 0:
                    _idx_token = tl.sum(
                        tl.where(idx_tokens == _idx_token, parent_idx_tokens, 0)
                    )
                    x_ptrs_1d = x_base_1d + _idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
                else:
                    # no parent within the current chunk, load from prev conv state: col[-1] (idx 0's parent), col[-2] (idx 0's grand parent), ...
                    if KERNEL_WIDTH == 2:
                        if _idx_token == 0:
                            matrix_x = col0
                    elif KERNEL_WIDTH == 3:
                        if _idx_token == 0:
                            matrix_x = col1
                        else:
                            matrix_x = col0
                    elif KERNEL_WIDTH == 4:
                        if _idx_token == 0:
                            matrix_x = col2
                        elif _idx_token == -1:
                            matrix_x = col1
                        else:
                            matrix_x = col0
                    _idx_token = _idx_token - 1
        else:
            matrix_w = w_col0
            matrix_x = col0

            for j in tl.static_range(KERNEL_WIDTH):
                if KERNEL_WIDTH == 2:
                    if j == 1:  # KERNEL_WIDTH-1:
                        matrix_w = w_col1
                        x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                        matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
                elif KERNEL_WIDTH == 3:
                    if j == 1:
                        matrix_w = w_col1
                        matrix_x = col1
                    elif j == 2:
                        matrix_w = w_col2
                        x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                        matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
                elif KERNEL_WIDTH == 4:
                    if j == 1:
                        matrix_w = w_col1
                        matrix_x = col1
                    elif j == 2:
                        matrix_w = w_col2
                        matrix_x = col2
                    elif j == 3:
                        matrix_w = w_col3
                        x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                        matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)

                acc += matrix_x * matrix_w  # [BLOCK_N]

            if KERNEL_WIDTH == 2:
                col0 = matrix_x
            elif KERNEL_WIDTH == 3:
                col0 = col1
                col1 = matrix_x
            elif KERNEL_WIDTH == 4:
                col0 = col1
                col1 = col2
                col2 = matrix_x

            if SAVE_INTERMEDIATE and not DEDUP_CONV_WINDOW:
                # Save the window state after consuming this token
                # Layout: [seq(cache line), step, dim, win(K-1)]
                base_ptr = (
                    intermediate_conv_window_ptr
                    + intermediate_state_batch_coord * stride_inter_seq
                    + idx_token * stride_inter_step
                    + idx_feats * stride_inter_dim
                )
                if KERNEL_WIDTH >= 2:
                    tl.store(base_ptr + 0 * stride_inter_win, col0, mask=mask_w)
                if KERNEL_WIDTH >= 3:
                    tl.store(base_ptr + 1 * stride_inter_win, col1, mask=mask_w)
                if KERNEL_WIDTH >= 4:
                    tl.store(base_ptr + 2 * stride_inter_win, col2, mask=mask_w)

        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        mask_1d = (idx_token < seqlen) & (
            idx_feats < dim
        )  # token-index  # feature-index
        o_ptrs = (
            o_ptr
            + (idx_seq) * stride_o_seq
            + idx_token * stride_o_token
            + (idx_feats * stride_o_dim)
        )

        tl.store(o_ptrs, acc, mask=mask_1d)

        # fuse: store calculated retrieve_parent_token to tensor
        if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
            tl.store(
                retrieve_parent_token_ptr
                + idx_seq * stride_retrieve_parent_token_seq
                + idx_tokens * stride_retrieve_parent_token_token,
                parent_idx_tokens,
                mask=mask_retrieve,
            )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Union[bool, str, None] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accept_tokens: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    retrieve_next_token: Optional[torch.Tensor] = None,
    retrieve_next_sibling: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    pad_slot_id: int = PAD_SLOT_ID,
    metadata=None,
    validate_data=False,
):
    """
    x: (batch, dim) or (batch, dim, seqlen)
        [shape=2: single token prediction]
        [shape=3: single or multiple tokens prediction]
    conv_state: (..., dim, state_len), where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the conv_state
        starting at the index
        @cache_seqlens % state_len.
    conv_state_indices: (batch,), dtype int32
        If not None, the conv_state is a larger tensor along the batch dim,
        and we are selecting the batch coords specified by conv_state_indices.
        Useful for a continuous batching scenario.
    pad_slot_id: int
            if cache_indices is passed, lets the kernel identify padded
            entries that will not be processed,
            for example: cache_indices = [pad_slot_id, 1 ,20 ,pad_slot_id]
            in this case, the kernel will not process entries at
            indices 0 and 3
    out: (batch, dim) or (batch, dim, seqlen)
    """
    if validate_data:
        assert cache_seqlens is None  # not implemented yet - ok for vLLM
        assert pad_slot_id is not None
        assert x.stride(1) == 1
    if isinstance(activation, bool):
        activation = "silu" if activation is True else None
    elif activation is not None:
        assert activation in ["silu", "swish"]
    unsqueeze = x.dim() == 2
    if unsqueeze:
        # make it (batch, dim, seqlen) with seqlen == 1
        x = x.unsqueeze(-1)
    compiling = torch.compiler.is_compiling()
    x_storage = x
    if compiling:
        x_storage = _launch_storage(x)
        if not _is_dense(x_storage):
            # Token-major, like eager's output for this stride order: Mamba2
            # verify views the output's transpose as (tokens, dim).
            x_storage = x.transpose(-1, -2).contiguous()
            x = x_storage.transpose(-1, -2)
    batch, dim, seqlen = x.shape
    _, width = weight.shape
    # conv_state: (..., dim, state_len), where state_len >= width - 1
    num_cache_lines, _, state_len = conv_state.size()

    if validate_data:
        assert dim == weight.size(0)
        assert conv_state.stride(-2) == 1, (
            f"ERROR: expect contiguous along feat-dim of conv_state (currently stride={conv_state.stride()})"
        )
        assert state_len >= width - 1
        # when above happens, we don't shift-left to keep any records in conv_state
        assert dim == conv_state.size(1)
        if conv_state_indices is None:
            assert conv_state.size(0) >= batch
        else:
            assert (batch,) == conv_state_indices.shape
            assert intermediate_state_indices is not None
            assert (batch,) == intermediate_state_indices.shape

        assert num_cache_lines >= batch
        assert weight.stride(1) == 1  # Need this
        assert cache_seqlens is None  # not needed for vLLM - circular buffer

    # adopt the strategy in vLLM that overwrite on 'x' directly, rather than creating a new tensor 'o'
    out = torch.empty_like(x)
    stride_w_dim, stride_w_width = weight.stride()

    stride_x_seq, stride_x_dim, stride_x_token = x.stride()  # X (batch, dim, seqlen)

    stride_o_seq, stride_o_dim, stride_o_token = out.stride()
    stride_istate_seq, stride_istate_dim, stride_istate_token = conv_state.stride()
    stride_state_indices = (
        conv_state_indices.stride(0) if conv_state_indices is not None else 0
    )
    stride_intermediate_state_indices = (
        intermediate_state_indices.stride(0)
        if intermediate_state_indices is not None
        else 0
    )
    if num_accept_tokens is not None:
        state_len = width - 1 + (seqlen - 1)  # effective state_len needed
    else:
        state_len = width - 1
    np2_statelen = triton.next_power_of_2(state_len)
    np2_seqlen = triton.next_power_of_2(seqlen)

    def grid(META):
        return (
            batch,
            triton.cdiv(dim, META["BLOCK_N"]),
        )

    # prepare intermediate buffer strides if provided
    if intermediate_conv_window is not None:
        stride_inter_seq, stride_inter_step, stride_inter_dim, stride_inter_win = (
            intermediate_conv_window.stride(0),
            intermediate_conv_window.stride(1),
            intermediate_conv_window.stride(2),
            intermediate_conv_window.stride(3),
        )
    else:
        stride_inter_seq = stride_inter_step = stride_inter_dim = stride_inter_win = 0
    # In a width-4 linear chain, step t's window is columns t..t+2 of the row
    # [state[1], state[2], x_0, ..., x_{seqlen-1}]. When the window view's step
    # stride equals its window stride s, the per-token stores write column t + w
    # of that row at (t + w) * s, and one store of the whole row writes column c
    # at c * s: the same addresses and values for any layout with these strides
    # (MambaPool's deduplicated view is one). The kernel then writes the row as
    # one tile. Tree verify and other widths keep the per-token stores.
    dedup_conv_window = (
        intermediate_conv_window is not None
        and retrieve_next_token is None
        and width == 4
        and stride_inter_step == stride_inter_win
    )

    # prepare retrieve next token buffer strides if provided
    if retrieve_next_token is not None:
        stride_retrieve_next_token_seq, stride_retrieve_next_token_token = (
            retrieve_next_token.stride(0),
            retrieve_next_token.stride(1),
        )
    else:
        stride_retrieve_next_token_seq = stride_retrieve_next_token_token = 0

    # prepare retrieve next sibling buffer strides if provided
    if retrieve_next_sibling is not None:
        stride_retrieve_next_sibling_seq, stride_retrieve_next_sibling_token = (
            retrieve_next_sibling.stride(0),
            retrieve_next_sibling.stride(1),
        )
    else:
        stride_retrieve_next_sibling_seq = stride_retrieve_next_sibling_token = 0

    # prepare retrieve parent token buffer strides if provided
    if retrieve_parent_token is not None:
        stride_retrieve_parent_token_seq, stride_retrieve_parent_token_token = (
            retrieve_parent_token.stride(0),
            retrieve_parent_token.stride(1),
        )
    else:
        stride_retrieve_parent_token_seq = stride_retrieve_parent_token_token = 0

    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}

    conv_state_storage, window_storage, out_storage = (
        conv_state,
        intermediate_conv_window,
        out,
    )
    if compiling:
        conv_state_storage = _launch_storage(conv_state)
        out_storage = _launch_storage(out)
        if intermediate_conv_window is not None:
            window_storage = _launch_storage(intermediate_conv_window)

    _causal_conv1d_update_kernel[grid](
        # Pointers to matrices
        x_storage,
        weight,
        bias,
        conv_state_storage,
        cache_seqlens,
        conv_state_indices,
        num_accept_tokens,
        window_storage if window_storage is not None else x_storage,
        intermediate_state_indices,
        retrieve_next_token,
        retrieve_next_sibling,
        retrieve_parent_token,
        out_storage,
        # Matrix dimensions
        batch,
        dim,
        seqlen,
        state_len,
        num_cache_lines,
        # stride
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_state_indices,
        stride_inter_seq,
        stride_inter_step,
        stride_inter_dim,
        stride_inter_win,
        stride_intermediate_state_indices,
        stride_retrieve_next_token_seq,
        stride_retrieve_next_token_token,
        stride_retrieve_next_sibling_seq,
        stride_retrieve_next_sibling_token,
        stride_retrieve_parent_token_seq,
        stride_retrieve_parent_token_token,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        # others
        pad_slot_id,
        # META
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ["silu", "swish"],
        IS_CONTINUOUS_BATCHING=conv_state_indices is not None,
        IS_SPEC_DECODING=num_accept_tokens is not None,
        NP2_STATELEN=np2_statelen,
        NP2_SEQLEN=np2_seqlen,
        USE_PAD_SLOT=pad_slot_id is not None,
        BLOCK_N=256,
        SAVE_INTERMEDIATE=intermediate_conv_window is not None,
        HAS_EAGLE_TREE_CUSTOM_ATTN_MASK=retrieve_next_token is not None,
        DEDUP_CONV_WINDOW=dedup_conv_window,
        NP2_WINDOW_COLS=(
            triton.next_power_of_2(seqlen + width - 2) if dedup_conv_window else 1
        ),
        **pdl_kwargs,
    )
    if unsqueeze:
        out = out.squeeze(-1)
    return out
