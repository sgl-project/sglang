from __future__ import annotations

import functools
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.numerics import silu_approx_f32
from sglang.kernels.ops.moe.fused_moe_triton_host_copy import (
    matmul_with_host_expert,
    paged_expert_kernel_kwargs,
    spread_missing_expert_blocks,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    is_fp8_fnuz,
    per_token_group_quant_fp8,
    scaled_fp8_quant,
    sglang_per_token_group_quant_fp8,
)
from sglang.kernels.ops.quantization.fp8_utils import ue8m0_to_fp32
from sglang.kernels.ops.quantization.int8_kernel import (
    per_token_group_quant_int8,
    per_token_quant_int8,
    sglang_per_token_group_quant_int8,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import get_moe_padding_size
from sglang.srt.utils import (
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_sm90_supported,
)

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _support_tensor_descriptor = True
except ImportError:
    _support_tensor_descriptor = False

_is_hip = is_hip()
_is_cuda = is_cuda()
_use_aiter = envs.SGLANG_USE_AITER.get() and _is_hip

padding_size = get_moe_padding_size(_use_aiter)


def support_tensor_descriptor():
    return _support_tensor_descriptor


# swap_ab benefits SM90 GPUs (H20, H100, H200, etc.) for certain block shapes.
@functools.lru_cache(maxsize=8)
def should_enable_swap_ab(
    BLOCK_SIZE_M: int,
    BLOCK_SIZE_N: int,
) -> bool:
    if not _is_cuda or is_batch_invariant_mode_enabled():
        return False

    return is_sm90_supported() and BLOCK_SIZE_M < 64 and BLOCK_SIZE_N >= 64


@triton.jit
def write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel_gptq_awq(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    b_zp_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bze,
    stride_bzk,
    stride_bzn,
    group_size: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    even_Ks: tl.constexpr,
    # int4 only: load each packed byte once and reconstruct logical K from
    # both nibbles. False keeps the original per-logical-K byte load.
    INT4_LOAD_PACKED_ONCE: tl.constexpr = False,
):
    """
    Implements the fused computation for a Mixture of Experts (MOE) using
    token and expert matrices.
    Key Parameters:
    - A: The input tensor representing tokens with shape (*, K), where '*' can
        be any shape representing batches and K is the feature dimension of
        each token.
    - B: The stacked MOE weight tensor with shape (E, N, K), where E is
        the number of experts, K is the input feature dimension, and N is
        the output feature dimension.
    - C: The output cache tensor with shape (M, topk, N), where M is the
        total number of tokens post padding, topk is the number of times
        each token is repeated, and N is the output feature dimension.
    - sorted_token_ids: A tensor containing the sorted indices of tokens,
        repeated topk times and arranged by the expert index they are
        assigned to.
    - expert_ids: A tensor containing the indices of the expert for each
        block. It determines which expert matrix from B should be used for
        each block in A.
    This kernel performs the multiplication of a token by its corresponding
    expert matrix as determined by `expert_ids`. The sorting of
    `sorted_token_ids` by expert index and padding ensures divisibility by
    BLOCK_SIZE_M, which is necessary to maintain consistency in block matrix
    multiplication across different blocks processed by the same expert.
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # Padding and nonlocal routes both use -1, including without EP.
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    if use_int4_w4a16 and INT4_LOAD_PACKED_ONCE:
        # [BLOCK_SIZE_K // 2, BLOCK_SIZE_N] packed bytes, each loaded once.
        offs_kb = tl.arange(0, BLOCK_SIZE_K // 2)
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_kb[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )
    elif use_int4_w4a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] // 2) * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        b_shifter = (offs_k[:, None] % 2) * 4
    elif use_int8_w8a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_k[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )

    if not has_zp and use_int4_w4a16:
        b_zp_num = 8
    if not has_zp and use_int8_w8a16:
        b_zp_num = 128
    elif has_zp and use_int4_w4a16:
        b_zp_shifter = (offs_bn[None, :] % 2) * 4

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.

        if not even_Ks:
            k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
            k_other = 0.0
        else:
            k_mask = None
            k_other = None

        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        if use_int4_w4a16 and INT4_LOAD_PACKED_ONCE:
            if not even_Ks:
                # A packed byte is needed if its low nibble (logical k = 2 * byte)
                # is inside K.
                b = tl.load(
                    b_ptrs,
                    mask=offs_kb[:, None] * 2 < K - k * BLOCK_SIZE_K,
                    other=0,
                )
            else:
                b = tl.load(b_ptrs)
            # Reconstruct logical K: [BK/2, BN] bytes -> [BK/2, 2, BN] with the
            # low nibble at even k -> [BK, BN].
            b = tl.reshape(
                tl.permute(tl.join(b & 0xF, (b >> 4) & 0xF), (0, 2, 1)),
                (BLOCK_SIZE_K, BLOCK_SIZE_N),
            )
            if not even_Ks:
                # Zero the nibbles past K (incl. the high nibble of a partial
                # last byte), as the per-logical-K masked load does.
                b = tl.where(k_mask, b, 0)
        else:
            b = tl.load(b_ptrs, mask=k_mask, other=k_other)
            if use_int4_w4a16:
                b = (b >> b_shifter) & 0xF

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + BLOCK_SIZE_K * k) // group_size) * stride_bsk
        )
        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        b_scale = b_scale.to(tl.float32)

        if has_zp and use_int4_w4a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + (offs_bn[None, :] // 2) * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = (b_zp >> b_zp_shifter) & 0xF
            b_zp = b_zp.to(tl.float32)
        elif has_zp and use_int8_w8a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + offs_bn[None, :] * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = b_zp.to(tl.float32)

        # We accumulate along the K dimension.
        if has_zp:
            b = ((b.to(tl.float32) - b_zp) * b_scale).to(compute_type)
        else:
            b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
        accumulator = tl.dot(a, b, acc=accumulator)

        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        if use_int4_w4a16:
            b_ptrs += (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # -----------------------------------------------------------
    # Write back the block of the output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    a_desc,
    b_ptr,
    b_desc,
    bias_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    add_mask_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_bias_e,
    stride_bias_n,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    # Block size for block-wise quantization
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    even_Ks: tl.constexpr,
    c_sorted: tl.constexpr,
    swap_ab: tl.constexpr,
    FUSE_ADD_TO_OUTPUT: tl.constexpr,
    MASK_OUTPUT: tl.constexpr,
    FUSE_SUM_ALL_REDUCE: tl.constexpr,
    ROUTER_TOPK: tl.constexpr,
    FUSE_SWIGLU: tl.constexpr = False,
    USE_GDC: tl.constexpr = False,
    GDC_EARLY: tl.constexpr = False,
    A_OUTPUT_SLICES: tl.constexpr = 1,
    A_OUTPUT_SLICE_WIDTH: tl.constexpr = 0,
    A_OUTPUT_SLICE_K: tl.constexpr = 0,
    SWIGLU_ALPHA: tl.constexpr = 0.0,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    HAS_SWIGLU_ALPHA: tl.constexpr = False,
    # Paged experts, fused host copy (fused_moe_triton_host_copy.py); off without b_host_ptr.
    HOST_IDS_START: tl.constexpr = 0,
    b_host_ptr=None,
    expert_slot_ptr=None,
    missing_expert_count_ptr=None,
    SWAP_AB: tl.constexpr = None,
    STATIC_LAYOUT: tl.constexpr = None,
):
    """
    Implements the fused computation for a Mixture of Experts (MOE) using
    token and expert matrices.

    Key Parameters:
    - A: The input tensor representing tokens with shape (*, K), where '*' can
        be any shape representing batches and K is the feature dimension of
        each token.
    - B: The stacked MOE weight tensor with shape (E, N, K), where E is
        the number of experts, K is the input feature dimension, and N is
        the output feature dimension.
    - C: The output cache tensor with shape (M, topk, N), where M is the
        total number of tokens post padding, topk is the number of times
        each token is repeated, and N is the output feature dimension.
    - sorted_token_ids: A tensor containing the sorted indices of tokens,
        repeated topk times and arranged by the expert index they are
        assigned to.
    - expert_ids: A tensor containing the indices of the expert for each
        block. It determines which expert matrix from B should be used for
        each block in A.

    This kernel performs the multiplication of a token by its corresponding
    expert matrix as determined by `expert_ids`. The sorting of
    `sorted_token_ids` by expert index and padding ensures divisibility by
    BLOCK_SIZE_M, which is necessary to maintain consistency in block matrix
    multiplication across different blocks processed by the same expert.
    """
    # The tuned tile can override the default operand order via **config.
    use_swap_ab: tl.constexpr = swap_ab if SWAP_AB is None else SWAP_AB
    if STATIC_LAYOUT is not None:
        N, K, stride_am, stride_bn, stride_be, stride_asm = STATIC_LAYOUT

    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        if GDC_EARLY:
            tl.extra.cuda.gdc_launch_dependents()

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    if A_OUTPUT_SLICES == 2:
        # Gate/up outputs use separate rank halves of the same shrink result.
        # Keep each N tile inside one half, including ragged output widths.
        slice_width: tl.constexpr = A_OUTPUT_SLICE_WIDTH
        num_pid_n_per_slice: tl.constexpr = tl.cdiv(slice_width, BLOCK_SIZE_N)
        num_pid_n = 2 * num_pid_n_per_slice
    else:
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if b_host_ptr is not None:
        pid_m = spread_missing_expert_blocks(
            pid_m, num_tokens_post_padded, missing_expert_count_ptr, BLOCK_SIZE_M
        )
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts_i32 = tl.load(expert_ids_ptr + pid_m)
    off_experts = off_experts_i32.to(tl.int64)

    if A_OUTPUT_SLICES == 2:
        inactive_expert = off_experts < 0
    else:
        inactive_expert = off_experts == -1
    if inactive_expert:
        # The down GEMM never reads inactive sorted or half-width intermediates.
        # Add/reduce outputs already hold their initial value and must stay intact.
        # TODO(musa-triton): MUSA's Triton pin (srt_musa: triton==3.2.0) rejects
        # boolean chains with more than two operands; upstream Triton >= 3.4
        # accepts them. Collapse this back into a single `or` chain once the
        # MUSA pin moves to >= 3.4.
        if not (
            (c_sorted or FUSE_SWIGLU) or (FUSE_ADD_TO_OUTPUT or FUSE_SUM_ALL_REDUCE)
        ):
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
        return

    if A_OUTPUT_SLICES == 2:
        output_slice = pid_n // num_pid_n_per_slice
        local_pid_n = pid_n % num_pid_n_per_slice
        local_columns = local_pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(
            tl.int64
        )
        offs_bn = local_columns % slice_width + output_slice * slice_width
    else:
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if a_desc is not None:
        # Sorted-row A scales exist only for block-quantized activations;
        # unquantized activations need none.
        if use_fp8_w8a8 or use_int8_w8a8:
            assert use_fp8_w8a8 and group_n > 0 and group_k > 0
        start_offs_m = pid_m * BLOCK_SIZE_M
    else:
        a_ptrs = a_ptr + (
            offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
        )
        if A_OUTPUT_SLICES == 2:
            a_ptrs += output_slice * A_OUTPUT_SLICE_K * stride_ak

    if b_desc is not None:
        start_offs_n = pid_n * BLOCK_SIZE_N
    else:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        )

    if bias_ptr is not None:
        bias = tl.load(
            bias_ptr + off_experts * stride_bias_e + offs_bn[None, :] * stride_bias_n
        )
    if use_int8_w8a16:
        b_scale_ptrs = (
            b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
        )
        b_scale = tl.load(b_scale_ptrs)

    if use_fp8_w8a8 or use_int8_w8a8:
        # block-wise
        if group_k > 0 and group_n > 0:
            if a_desc is not None:
                a_scale_ptrs = a_scale_ptr + offs_token_id * stride_asm
            else:
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            if BLOCK_SIZE_N > group_n:
                offs_bsn = offs_bn // group_n
            else:
                offs_bsn = pid_n * BLOCK_SIZE_N // group_n
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
            )
        # channel-wise
        elif per_channel_quant:
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)
            # Load per-token scale for activations
            a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
        # tensor-wise
        else:
            a_scale = tl.load(a_scale_ptr)
            b_scale = tl.load(b_scale_ptr + off_experts)

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    if use_swap_ab:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    if b_host_ptr is not None:
        accumulator, K = matmul_with_host_expert(
            accumulator,
            a_ptrs,
            token_mask,
            K,
            stride_ak,
            b_ptr,
            b_host_ptr,
            expert_slot_ptr,
            off_experts,
            offs_k,
            offs_bn,
            stride_be,
            stride_bk,
            stride_bn,
            HOST_IDS_START,
            BLOCK_SIZE_K,
            even_Ks,
        )
    for k_start in range(0, K, BLOCK_SIZE_K):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.
        if a_desc is not None:
            a = a_desc.load([start_offs_m, k_start])
        elif even_Ks:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None],
                other=0.0,
            )
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                other=0.0,
            )

        if b_desc is not None:
            b = (
                b_desc.load([off_experts_i32, start_offs_n, k_start])
                .reshape(BLOCK_SIZE_N, BLOCK_SIZE_K)
                .T
            )
        elif even_Ks:
            b = tl.load(b_ptrs)
        else:
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k_start, other=0.0)

        # We accumulate along the K dimension.
        if use_int8_w8a16:
            accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
        elif use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                offs_ks = k_start // group_k
                a_scale = tl.load(
                    a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                )
                b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                if use_fp8_w8a8 and b_scale.dtype == tl.uint8:
                    b_scale = ue8m0_to_fp32(b_scale)
                if use_swap_ab:
                    a, b = tl.trans(b, (1, 0)), tl.trans(a, (1, 0))
                    a_scale, b_scale = b_scale, a_scale
                if BLOCK_SIZE_N > group_n:
                    accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
                elif use_swap_ab:
                    # After the swap, a_scale is the scalar weight block scale
                    # and b_scale contains per-token scales along the last axis.
                    accumulator += tl.dot(a, b) * (a_scale * b_scale[None, :])
                else:
                    accumulator += tl.dot(a, b) * (a_scale[:, None] * b_scale)
            else:
                if use_fp8_w8a8:
                    if use_swap_ab:
                        a, b = tl.trans(b, (1, 0)), tl.trans(a, (1, 0))
                    accumulator = tl.dot(a, b, acc=accumulator)
                else:
                    accumulator += tl.dot(a, b)
        else:
            accumulator += tl.dot(a, b)
        # Advance the ptrs to the next K block.
        if a_desc is None:
            a_ptrs += BLOCK_SIZE_K * stride_ak
        if b_desc is None:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    if use_swap_ab:
        accumulator = tl.trans(accumulator, (1, 0))

    if use_int8_w8a16:
        accumulator *= b_scale
    elif use_fp8_w8a8 or use_int8_w8a8:
        if group_k == 0 or group_n == 0:
            accumulator *= a_scale * b_scale

    if bias_ptr is not None:
        accumulator += bias

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator *= moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # -----------------------------------------------------------
    # Write back the block of the output
    if A_OUTPUT_SLICES == 2:
        offs_cn = local_columns + output_slice * slice_width
        output_column_mask = local_columns < slice_width
    else:
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        output_column_mask = offs_cn < N

    if FUSE_SWIGLU:
        # W13 rows were interleaved at load time, so gate/up of the same
        # intermediate channel sit in adjacent (even, odd) columns of this
        # tile; silu(gate) * up is applied in-register and only the
        # half-width activation is stored, eliminating intermediate_cache1
        # and the standalone activation launch.
        #
        # The fast-math SiLU is the bit-parity contract with the `silu_and_mul`
        # this replaces, not an optimization: that kernel uses the fast-math
        # intrinsics `__fdividef(x, 1 + __expf(-x))`, while Triton's operators
        # lower to accurate expf and IEEE `div.rn`. The 1-2 ULP gap is enough to
        # flip the stored bf16 (8 mantissa bits) on many inputs. The final
        # multiply needs no asm -- plain fp32 multiply matches `mul.ftz.f32`
        # except on denormals. Silu stays fp32 until the store, as in the
        # reference; rounding it to bf16 first double-rounds and diverges.
        acc_pairs = tl.reshape(accumulator, (BLOCK_SIZE_M, BLOCK_SIZE_N // 2, 2))
        gate_b, up_b = tl.split(acc_pairs)
        gate_f = gate_b.to(tl.float32)
        if HAS_SWIGLU_ALPHA:
            # Accurate ops, not the approximate helper below: the unfused swiglu
            # path this replaces uses tl.sigmoid on an fp32 tile.
            gate_c = tl.minimum(gate_f, SWIGLU_LIMIT)
            up_c = tl.maximum(
                tl.minimum(up_b.to(tl.float32), SWIGLU_LIMIT), -SWIGLU_LIMIT
            )
            out_act = (gate_c * tl.sigmoid(SWIGLU_ALPHA * gate_c) * (up_c + 1.0)).to(
                compute_type
            )
        else:
            silu_f = silu_approx_f32(gate_f)
            out_act = (silu_f * up_b.to(tl.float32)).to(compute_type)
        offs_half = pid_n * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2)
        if c_sorted:
            c_ptrs = (
                c_ptr
                + stride_cm * offs_token_id[:, None]
                + stride_cn * offs_half[None, :]
            )
        else:
            c_ptrs = (
                c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_half[None, :]
            )
        c_mask = token_mask[:, None] & (offs_half[None, :] < N // 2)
        tl.store(c_ptrs, out_act, mask=c_mask)
    elif FUSE_ADD_TO_OUTPUT:
        # Accumulate into existing output with per-token mask.
        offs_token_out = offs_token // ROUTER_TOPK
        add_mask = tl.load(add_mask_ptr + offs_token_out, mask=token_mask, other=False)
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & add_mask[:, None] & output_column_mask[None, :]
        existing = tl.load(c_ptrs, mask=c_mask, other=0.0)
        tl.store(c_ptrs, existing + accumulator, mask=c_mask)
    # ===== TO BE REFACTORED ====
    elif MASK_OUTPUT:
        # Store a fresh output while zeroing rows whose request has no active LoRA.
        offs_token_out = offs_token // ROUTER_TOPK
        output_mask = tl.load(
            add_mask_ptr + offs_token_out, mask=token_mask, other=False
        )
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        accumulator = tl.where(output_mask[:, None], accumulator, 0.0)
        tl.store(c_ptrs, accumulator, mask=c_mask)
    # ===== END TO BE REFACTORED ====
    elif FUSE_SUM_ALL_REDUCE:
        offs_token_out = offs_token // ROUTER_TOPK
        c_ptrs = (
            c_ptr + stride_cm * offs_token_out[:, None] + stride_cn * offs_cn[None, :]
        )
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)
    else:
        if c_sorted:
            c_ptrs = (
                c_ptr
                + stride_cm * offs_token_id[:, None]
                + stride_cn * offs_cn[None, :]
            )
        else:
            c_ptrs = (
                c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
            )
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)

    if USE_GDC and not GDC_EARLY:
        tl.extra.cuda.gdc_launch_dependents()


# -----------------------------------------------------------------------------
# TMA allocator: set once per process (avoid per-call triton.set_allocator)
# -----------------------------------------------------------------------------
_TMA_ALLOCATOR_SET = False


def _set_triton_tma_allocator():
    """TMA descriptors require a global allocator; set it once to avoid per-call overhead."""
    global _TMA_ALLOCATOR_SET
    if _TMA_ALLOCATOR_SET:
        return

    # TMA descriptors require a global memory allocation
    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        # NOTE: keep this allocation on CUDA device
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    _TMA_ALLOCATOR_SET = True


# --- B TensorDescriptor cache (LRU) ---
_B_DESC_CACHE_MAX = 64
_B_DESC_CACHE: OrderedDict[tuple, TensorDescriptor] = OrderedDict()


def clear_b_tma_desc_cache() -> None:
    """Drop all cached B TensorDescriptors, releasing the weights they pin."""
    _B_DESC_CACHE.clear()


def _get_b_tma_desc_cached(B: torch.Tensor, block_n: int, block_k: int):
    """
    Cache TensorDescriptor for constant weight B.
    Keyed by tensor identity + storage ptr + shape/stride/dtype + tile shape.
    """
    key = (
        # offload can rebind a Parameter while another tensor reuses its address
        id(B),
        int(B.data_ptr()),
        tuple(B.shape),
        tuple(B.stride()),
        str(B.dtype),
        int(block_n),
        int(block_k),
    )

    desc = _B_DESC_CACHE.get(key, None)
    if desc is not None:
        _B_DESC_CACHE.move_to_end(key)
        return desc

    # Create outside lock to reduce lock hold time (ok if duplicated rarely)
    desc = TensorDescriptor(
        B,
        B.shape,
        B.stride(),
        [1, block_n, block_k],
    )

    _B_DESC_CACHE[key] = desc
    _B_DESC_CACHE.move_to_end(key)
    if len(_B_DESC_CACHE) > _B_DESC_CACHE_MAX:
        _B_DESC_CACHE.popitem(last=False)

    return desc


def invoke_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor],
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Optional[List[int]] = None,
    no_combine: bool = False,
    a_use_tma: bool = False,
    b_use_tma: bool = False,
    c_sorted: bool = False,
    filter_expert: bool = True,
    fuse_sum_all_reduce: bool = False,
    router_topk: int = 1,
    fuse_add_to_output: bool = False,
    add_output_mask: Optional[torch.Tensor] = None,
    mask_output: bool = False,
    lora_preserve_base: bool = False,
    fuse_swiglu: bool = False,
    a_output_slices: int = 1,
    swiglu_alpha: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    # Paged experts, fused host copy (fused_moe_triton_host_copy.py): for B, its experts in
    # pinned host memory, the layer's expert -> slot table and its count of missing experts.
    paged_expert_info: Optional[dict] = None,
) -> None:
    """Skip inactive experts, including with filter_expert=False.

    a_output_slices=2 pairs consecutive A rank halves with B/C output halves
    on the unquantized add path, without splitting the shrink/expand launches.
    """
    assert topk_weights.stride(1) == 1
    assert sorted_token_ids.stride(0) == 1
    assert a_output_slices in (1, 2)
    a_output_slice_width = 0
    a_output_slice_k = 0
    if a_output_slices == 2:
        assert fuse_add_to_output
        assert add_output_mask is not None
        assert not mul_routed_weight
        assert not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16)
        assert not per_channel_quant and block_shape is None
        assert not (a_use_tma or b_use_tma or fuse_swiglu or c_sorted)
        assert not (
            fuse_sum_all_reduce or mask_output or lora_preserve_base or no_combine
        )
        assert bias is None and A_scale is None and B_scale is None and B_zp is None
        assert A.dtype in (torch.float16, torch.bfloat16)
        assert B.dtype == C.dtype == A.dtype
        assert compute_type == (tl.float16 if A.dtype == torch.float16 else tl.bfloat16)
        assert A.ndim == 2 and B.ndim == 3
        assert A.shape[1] == 2 * B.shape[2]
        assert B.shape[1] > 0 and B.shape[1] % 2 == 0
        assert C.shape[-1] == B.shape[1]
        a_output_slice_width = B.shape[1] // 2
        a_output_slice_k = B.shape[2]

    if fuse_swiglu:
        # The epilogue assumes an interleaved-gate/up bf16 up-GEMM writing a
        # plain half-width output; every other output flavor is out of scope.
        # In particular the LoRA output paths (fuse_add_to_output / mask_output)
        # address C at full width N and would corrupt the half-width buffer.
        assert not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16)
        assert bias is None
        assert not mul_routed_weight
        assert not (fuse_add_to_output or mask_output or fuse_sum_all_reduce)
        assert not lora_preserve_base
        assert compute_type == tl.bfloat16

    if use_fp8_w8a8:
        swap_ab = should_enable_swap_ab(config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"])
    else:
        swap_ab = False

    padded_size = 0
    if use_fp8_w8a8:
        assert B_scale is not None
        if block_shape is None:
            # activation tensor-wise fp8 quantization, dynamic or static
            padded_size = 0 if _use_aiter else padding_size
            # activations apply per-token quantization when weights apply per-channel quantization by default
            A, A_scale = scaled_fp8_quant(
                A, A_scale, use_per_token_if_dynamic=per_channel_quant
            )
        else:
            # activation block-wise fp8 quantization
            assert len(block_shape) == 2
            block_n, block_k = block_shape[0], block_shape[1]
            if A.dtype == torch.float8_e4m3fn:
                # Pre-quantized activation (SGLANG_OPT_MOE_QUANT_ONCE): the
                # caller already ran the per-token-group quant; A_scale holds
                # the matching scales (row- or column-major, strides are
                # passed to the kernel below).
                assert A_scale is not None
            else:
                # A TP shard can end K in a partial scale group (e.g. 160 with group 128);
                # quantize a zero-padded copy, the GEMM masks to B.shape[2] as the logical K.
                pad_k = (-A.shape[-1]) % block_k
                if pad_k:
                    A = F.pad(A, (0, pad_k))
                if _is_cuda:
                    A, A_scale = sglang_per_token_group_quant_fp8(A, block_k)
                else:
                    A, A_scale = per_token_group_quant_fp8(A, block_k)
            assert triton.cdiv(A.shape[-1], block_k) == A_scale.shape[-1]
            assert triton.cdiv(B.shape[-2], block_n) == B_scale.shape[-2]
            assert triton.cdiv(B.shape[-1], block_k) == B_scale.shape[-1]
    elif use_int8_w8a8:
        assert B_scale is not None
        if block_shape is None:
            # activation channel-wise int8 quantization
            assert per_channel_quant, (
                "int8 quantization only supports channel-wise quantization except for block-wise quantization"
            )
            A, A_scale = per_token_quant_int8(A)
        else:
            # activation block-wise int8 quantization
            assert len(block_shape) == 2
            block_n, block_k = block_shape[0], block_shape[1]
            if _is_cuda:
                A, A_scale = sglang_per_token_group_quant_int8(A, block_k)
            else:
                A, A_scale = per_token_group_quant_int8(A, block_k)
            assert triton.cdiv(A.shape[-1], block_k) == A_scale.shape[-1]
            assert triton.cdiv(B.shape[-2], block_n) == B_scale.shape[-2]
            assert triton.cdiv(B.shape[-1], block_k) == B_scale.shape[-1]
    elif use_int8_w8a16 or use_int4_w4a16:
        assert B_scale is not None
        assert block_shape is None or block_shape[0] == 0
    else:
        assert A_scale is None
        assert B_scale is None

    shape = B.shape
    N, K = shape[1], shape[2] - padded_size
    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * (
            triton.cdiv(N, META["BLOCK_SIZE_N"])
            if a_output_slices == 1
            else 2 * triton.cdiv(a_output_slice_width, META["BLOCK_SIZE_N"])
        ),
    )

    if K % config["BLOCK_SIZE_K"] == 0:
        even_Ks = True
    else:
        even_Ks = False

    if fuse_sum_all_reduce:
        assert not c_sorted, "fuse_sum_all_reduce only supports c_sorted=False"
    if fuse_add_to_output:
        assert not fuse_sum_all_reduce, (
            "fuse_add_to_output and fuse_sum_all_reduce are mutually exclusive"
        )
        assert add_output_mask is not None, (
            "add_output_mask required when fuse_add_to_output=True"
        )
    # ===== TO BE REFACTORED ====
    if mask_output:
        assert not fuse_add_to_output, (
            "mask_output and fuse_add_to_output are mutually exclusive"
        )
        assert not fuse_sum_all_reduce, (
            "mask_output and fuse_sum_all_reduce are mutually exclusive"
        )
        assert add_output_mask is not None, (
            "add_output_mask required when mask_output=True"
        )
    # ===== END TO BE REFACTORED ====

    if (
        (use_int8_w8a16 or use_int4_w4a16)
        and block_shape is not None
        and block_shape[1] > 0
    ):
        assert not fuse_sum_all_reduce, (
            "fuse_sum_all_reduce is not supported for GPTQ/AWQ kernels"
        )
        assert B_scale is not None and B_scale.ndim == 3
        assert B_zp is None or B_zp.ndim == 3
        assert bias is None
        assert paged_expert_info is None, (
            "Paged experts: fused host copy is not supported for GPTQ/AWQ kernels"
        )
        group_size = block_shape[1]
        num_groups = triton.cdiv(A.shape[1], group_size)
        if B_scale.shape[2] != num_groups:
            raise ValueError(
                f"Expected {num_groups} scale groups for K={A.shape[1]} "
                f"and group_size={group_size}, got {B_scale.shape[2]}"
            )
        if B_zp is not None and B_zp.shape[2] != num_groups:
            raise ValueError(
                f"Expected {num_groups} zero-point groups for K={A.shape[1]} "
                f"and group_size={group_size}, got {B_zp.shape[2]}"
            )
        fused_moe_kernel_gptq_awq[grid](
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            B.shape[1],
            A.shape[1],
            sorted_token_ids.shape[0],
            topk_ids.numel(),
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(-2),
            C.stride(-1),
            B_scale.stride(0),
            B_scale.stride(2),
            B_scale.stride(1),
            B_zp.stride(0) if B_zp is not None else 0,
            B_zp.stride(2) if B_zp is not None else 0,
            B_zp.stride(1) if B_zp is not None else 0,
            group_size=group_size,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            has_zp=B_zp is not None,
            use_int4_w4a16=use_int4_w4a16,
            use_int8_w8a16=use_int8_w8a16,
            # This kernel iterates over logical K, not the int4 packed width.
            even_Ks=A.shape[1] % config["BLOCK_SIZE_K"] == 0,
            INT4_LOAD_PACKED_ONCE=use_int4_w4a16 and is_gfx95_supported(A.device.index),
            **config,
        )

    else:
        if a_use_tma or b_use_tma:
            _set_triton_tma_allocator()

        if a_use_tma:
            a_desc = TensorDescriptor(
                A, A.shape, A.stride(), [config["BLOCK_SIZE_M"], config["BLOCK_SIZE_K"]]
            )
        else:
            a_desc = None
        if b_use_tma:
            # B is constant weights -> cache descriptor
            b_desc = _get_b_tma_desc_cached(
                B,
                config["BLOCK_SIZE_N"],
                config["BLOCK_SIZE_K"],
            )
        else:
            b_desc = None

        pdl_kwargs = (
            {"USE_GDC": True, "launch_pdl": True, "GDC_EARLY": A.shape[0] <= 512}
            if is_arch_support_pdl()
            else {}
        )
        extra_kwargs = {}
        if paged_expert_info is not None:
            assert not b_use_tma and bias is None and B_scale is None and not swap_ab, (
                "Paged experts: fused host copy supports only unquantized weights, "
                "without bias, TMA or swapped operands"
            )
            extra_kwargs = paged_expert_kernel_kwargs(
                B=B, paged_expert_info=paged_expert_info
            )
        stride_am = A.stride(0)
        stride_be, stride_bn = B.stride(0), B.stride(1)
        stride_asm = (
            A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0
        )
        # Specialize the three-block down projection without padding the weights.
        if (
            K == 320
            and N == 4096
            and shape[0] == 513
            and use_fp8_w8a8
            and block_shape is not None
            and block_n == block_k == 128
            and A_scale.ndim == 2
            and topk_ids.shape[0] >= 16
            and current_arch().is_sm(10, 3)
        ):
            extra_kwargs["STATIC_LAYOUT"] = (
                N,
                K,
                stride_am,
                stride_bn,
                stride_be,
                stride_asm,
            )
        fused_moe_kernel[grid](
            A,
            a_desc,
            B,
            b_desc,
            bias,
            C,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            add_output_mask,
            N,
            K,
            sorted_token_ids.shape[0],
            topk_ids.numel(),
            stride_am,
            A.stride(1),
            stride_be,
            B.stride(2),
            stride_bn,
            bias.stride(0) if bias is not None else 0,
            bias.stride(1) if bias is not None else 0,
            C.stride(-2),
            C.stride(-1),
            stride_asm,
            A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
            B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
            B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
            B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
            0 if block_shape is None else block_shape[0],
            0 if block_shape is None else block_shape[1],
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            per_channel_quant=per_channel_quant,
            even_Ks=even_Ks,
            c_sorted=c_sorted,
            swap_ab=swap_ab,
            FUSE_ADD_TO_OUTPUT=fuse_add_to_output,
            A_OUTPUT_SLICES=a_output_slices,
            A_OUTPUT_SLICE_WIDTH=a_output_slice_width,
            A_OUTPUT_SLICE_K=a_output_slice_k,
            MASK_OUTPUT=mask_output,
            FUSE_SUM_ALL_REDUCE=fuse_sum_all_reduce,
            ROUTER_TOPK=router_topk,
            FUSE_SWIGLU=fuse_swiglu,
            SWIGLU_ALPHA=float(swiglu_alpha or 0.0),
            SWIGLU_LIMIT=float(swiglu_limit or 0.0),
            HAS_SWIGLU_ALPHA=swiglu_alpha is not None,
            **extra_kwargs,
            **pdl_kwargs,
            **config,
        )


@functools.lru_cache(maxsize=8)
def _get_cuda_sm_count(device_index: int) -> int:
    if not _is_cuda or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=8)
def _is_sm90(device_index: int) -> bool:
    if not _is_cuda or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device_index)[0] == 9


def select_triton_moe_splitk_fp8(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    n_half: int,
    k: int,
    block_size_n: int = 64,
    *,
    num_sms: Optional[int] = None,
    device_index: int = 0,
) -> int:
    """Select a Split-K factor (> 1) for low-M FP8 block-128 MoE GEMM1.

    Returns ``1`` when the GEMM1 grid already saturates SM occupancy or when
    splitting K would not amortize the fused reduce+SwiGLU+quant epilogue.
    All arithmetic uses static integer shapes (zero device sync, CUDA-Graph safe).
    """
    # Low-M decode only: keeps [SPLIT_K, total_tokens, 2*I] FP32 partial sums
    # L2-resident and guarantees zero overhead on prefill / large batches.
    if num_tokens <= 0 or num_tokens > 8:
        return 1
    if n_half <= 0 or n_half % 128 != 0:
        return 1
    if k < 1024 or k % 128 != 0:
        return 1
    # Tall-K / skinny-N aspect guard: wide-N EP shards (e.g. I=2048, K=7168 ->
    # 2*I=4096) already emit 512+ CTAs even at M=1 and have 4x larger partials.
    if k < 4 * n_half:
        return 1

    if num_sms is None:
        num_sms = _get_cuda_sm_count(device_index)
    if num_sms <= 0:
        return 1

    num_k_blocks = k // 128
    # Keep at least 4 K-blocks (512 elements) per split to amortize prologue.
    max_split_k = min(4, num_k_blocks // 4)
    if max_split_k < 2:
        return 1

    # Closed-form expected unique active experts under uniform top-k routing.
    total_routes = num_tokens * top_k
    if num_experts > 1:
        est_active_experts = min(
            total_routes,
            max(
                1,
                round(
                    num_experts
                    * (1.0 - ((num_experts - 1.0) / num_experts) ** total_routes)
                ),
            ),
        )
    else:
        est_active_experts = max(1, min(total_routes, max(num_experts, 1)))

    effective_bn = 64 if block_size_n <= 64 else 128
    num_pid_n = (2 * n_half) // effective_bn
    est_ctas = est_active_experts * num_pid_n

    # Saturate lightweight BM=16, BN=64 CTAs (~4-8 waves) without over-splitting.
    if est_ctas <= 2 * num_sms:
        return max_split_k
    if est_ctas <= 8 * num_sms:
        return max_split_k if (2 * n_half) <= 768 else 2
    return 1


@triton.jit
def fused_moe_splitk_fp8_gemm1_kernel(
    a_ptr,
    b_ptr,
    b_desc,
    partial_ptr,
    a_scale_ptr,
    b_scale_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_ps,
    stride_pm,
    stride_pn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    top_k: tl.constexpr,
    c_sorted: tl.constexpr,
    swap_ab: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    GDC_EARLY: tl.constexpr = False,
):
    """Split-K FP8 block-128 GEMM1 writing FP32 partials [SPLIT_K, rows, 2*I].

    Each K-split covers an exact subset of 128-element scale blocks so every
    partial product uses the same block-128 scales as the unsplit kernel.
    """
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        if GDC_EARLY:
            tl.extra.cuda.gdc_launch_dependents()

    pid_mn = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts_i32 = tl.load(expert_ids_ptr + pid_m)
    off_experts = off_experts_i32.to(tl.int64)
    if off_experts == -1:
        return

    num_k_blocks = K // BLOCK_SIZE_K
    k_blocks_per_split = tl.cdiv(num_k_blocks, SPLIT_K)
    k_block_start = pid_k * k_blocks_per_split
    k_block_end = tl.minimum(k_block_start + k_blocks_per_split, num_k_blocks)

    start_offs_n = pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_n + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_base = a_ptr + (offs_token[:, None] // top_k) * stride_am
    a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm

    offs_bsn = start_offs_n // group_n
    b_scale_base = b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn

    if swap_ab:
        acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for kb in range(k_block_start, k_block_end):
        k_start = kb * BLOCK_SIZE_K
        a = tl.load(
            a_base + (k_start + offs_k[None, :]) * stride_ak,
            mask=token_mask[:, None],
            other=0.0,
        )
        offs_ks = k_start // group_k
        a_scale = tl.load(
            a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
        )
        b_scale = tl.load(b_scale_base + offs_ks * stride_bsk)
        if b_scale.dtype == tl.uint8:
            b_scale = ue8m0_to_fp32(b_scale)

        if b_desc is not None:
            b_raw = b_desc.load([off_experts_i32, start_offs_n, k_start]).reshape(
                BLOCK_SIZE_N, BLOCK_SIZE_K
            )
            b = b_raw if swap_ab else b_raw.T
        else:
            if swap_ab:
                b = tl.load(
                    b_ptr
                    + off_experts * stride_be
                    + offs_bn[:, None] * stride_bn
                    + (k_start + offs_k[None, :]) * stride_bk
                )
            else:
                b = tl.load(
                    b_ptr
                    + off_experts * stride_be
                    + (k_start + offs_k[:, None]) * stride_bk
                    + offs_bn[None, :] * stride_bn
                )

        if swap_ab:
            acc += tl.dot(b, tl.trans(a, (1, 0))) * (b_scale * a_scale[None, :])
        else:
            acc += tl.dot(a, b) * (a_scale[:, None] * b_scale)

    if swap_ab:
        acc = tl.trans(acc, (1, 0))

    offs_out_m = offs_token_id if c_sorted else offs_token
    p_ptrs = (
        partial_ptr
        + pid_k.to(tl.int64) * stride_ps
        + offs_out_m[:, None] * stride_pm
        + offs_bn[None, :] * stride_pn
    )
    tl.store(p_ptrs, acc, mask=token_mask[:, None])

    if USE_GDC and not GDC_EARLY:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def fused_splitk_reduce_swiglu_fp8_quant_kernel(
    partial_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    stride_ps,
    stride_pm,
    stride_om,
    stride_osm,
    stride_osn,
    N_HALF: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EXPERT_STEP: tl.constexpr,
    C_SORTED: tl.constexpr,
    HAS_EXPERT_FILTER: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
    QUANT_EPS: tl.constexpr,
    USE_GDC: tl.constexpr = False,
):
    """Reduce Split-K FP32 gate+up partials, apply SwiGLU, and block-128 quantize to FP8."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row = tl.program_id(axis=0).to(tl.int64)
    pid_n = tl.program_id(axis=1).to(tl.int64)

    if C_SORTED:
        n_pad = tl.load(num_tokens_post_padded_ptr)
        if row >= n_pad:
            return
        tok = tl.load(sorted_token_ids_ptr + row)
        if tok >= num_valid_tokens:
            return

    if HAS_EXPERT_FILTER:
        expert_id = tl.load(expert_ids_ptr + row // EXPERT_STEP)
        if expert_id == -1:
            return

    offs_g = pid_n * GROUP_SIZE + tl.arange(0, GROUP_SIZE).to(tl.int64)
    gate_acc = tl.zeros((GROUP_SIZE,), dtype=tl.float32)
    up_acc = tl.zeros((GROUP_SIZE,), dtype=tl.float32)
    row_base = row * stride_pm
    for s in tl.static_range(0, SPLIT_K):
        s_base = partial_ptr + s * stride_ps + row_base
        gate_acc += tl.load(s_base + offs_g)
        up_acc += tl.load(s_base + N_HALF + offs_g)

    if HAS_SWIGLU_LIMIT:
        gate_acc = tl.minimum(gate_acc, SWIGLU_LIMIT)
        up_acc = tl.maximum(tl.minimum(up_acc, SWIGLU_LIMIT), -SWIGLU_LIMIT)

    y = silu_approx_f32(gate_acc) * up_acc

    absmax = tl.maximum(tl.max(tl.abs(y), axis=0), QUANT_EPS)
    scale = absmax / FP8_MAX
    if SCALE_UE8M0:
        scale = tl.exp2(tl.ceil(tl.log2(tl.abs(scale))))
        y_q = tl.clamp(y / scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)
    else:
        inv_scale = FP8_MAX / absmax
        y_q = tl.clamp(y * inv_scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)

    tl.store(out_fp8_ptr + row * stride_om + offs_g, y_q)
    tl.store(out_scale_ptr + row * stride_osm + pid_n * stride_osn, scale)


def invoke_fused_moe_splitk_fp8_gemm1_swiglu_quant(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    config: Dict[str, Any],
    total_tokens: int,
    split_k: int,
    *,
    c_sorted: bool = False,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run WGMMA Split-K FP8 block-128 GEMM1 + fused reduce/SwiGLU/FP8-quant.

    Returns ``(intermediate_cache2_fp8, a2_scale)`` ready to feed directly into
    the down-projection GEMM2 without materializing BF16 intermediate caches or
    launching separate activation / quantization kernels.
    """
    assert split_k > 1
    assert B.ndim == 3 and B.shape[1] % 256 == 0 and B.shape[2] % 128 == 0
    N = B.shape[1]
    N_half = N // 2
    K = B.shape[2]
    group_n = 128
    group_k = 128

    if A.dtype == torch.float8_e4m3fn:
        assert A_scale is not None
        assert A_scale.dtype == torch.float32
    else:
        if _is_cuda:
            A, A_scale = sglang_per_token_group_quant_fp8(A, group_k)
        else:
            A, A_scale = per_token_group_quant_fp8(A, group_k)
    assert B_scale.ndim == 3
    assert triton.cdiv(A.shape[-1], group_k) == A_scale.shape[-1]
    assert triton.cdiv(B.shape[-2], group_n) == B_scale.shape[-2]
    assert triton.cdiv(B.shape[-1], group_k) == B_scale.shape[-1]

    block_m = int(config["BLOCK_SIZE_M"])
    block_n = 64
    block_k = 128
    num_warps = 4
    num_stages = 3 if block_m <= 32 else 2
    swap_ab = should_enable_swap_ab(block_m, block_n)

    b_use_tma = _support_tensor_descriptor and all(
        stride * B.element_size() % 16 == 0 for stride in B.stride()[:-1]
    )
    if b_use_tma:
        _set_triton_tma_allocator()
        b_desc = _get_b_tma_desc_cached(B, block_n, block_k)
    else:
        b_desc = None

    use_fnuz = is_fp8_fnuz()
    fp8_dtype = torch.float8_e4m3fnuz if use_fnuz else torch.float8_e4m3fn
    fp8_max = 224.0 if use_fnuz else 448.0
    fp8_min = -fp8_max

    partial_buf = torch.empty(
        (split_k, total_tokens, N), device=A.device, dtype=torch.float32
    )
    out_fp8 = torch.empty((total_tokens, N_half), device=A.device, dtype=fp8_dtype)
    out_scale = torch.empty(
        (total_tokens, N_half // group_k), device=A.device, dtype=torch.float32
    )

    pdl_supported = is_arch_support_pdl()
    pdl_gemm1 = (
        {"USE_GDC": True, "launch_pdl": True, "GDC_EARLY": True}
        if pdl_supported
        else {}
    )
    pdl_reduce = {"USE_GDC": True, "launch_pdl": True} if pdl_supported else {}

    grid_gemm1 = (
        triton.cdiv(sorted_token_ids.shape[0], block_m) * triton.cdiv(N, block_n),
        split_k,
    )
    fused_moe_splitk_fp8_gemm1_kernel[grid_gemm1](
        A,
        B,
        b_desc,
        partial_buf,
        A_scale,
        B_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        sorted_token_ids.shape[0],
        topk_ids.numel(),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        partial_buf.stride(0),
        partial_buf.stride(1),
        partial_buf.stride(2),
        A_scale.stride(0),
        A_scale.stride(1),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        group_n=group_n,
        group_k=group_k,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        SPLIT_K=split_k,
        top_k=top_k,
        c_sorted=c_sorted,
        swap_ab=swap_ab,
        num_warps=num_warps,
        num_stages=num_stages,
        **pdl_gemm1,
    )

    has_expert_filter = filter_expert or c_sorted
    if has_expert_filter:
        expert_ids_row = expert_ids if c_sorted else topk_ids.reshape(-1)
        expert_step = block_m if c_sorted else 1
    else:
        expert_ids_row = expert_ids
        expert_step = 1

    grid_reduce = (total_tokens, N_half // group_k)
    fused_splitk_reduce_swiglu_fp8_quant_kernel[grid_reduce](
        partial_buf,
        out_fp8,
        out_scale,
        sorted_token_ids,
        expert_ids_row,
        num_tokens_post_padded,
        topk_ids.numel(),
        partial_buf.stride(0),
        partial_buf.stride(1),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        N_HALF=N_half,
        SPLIT_K=split_k,
        GROUP_SIZE=group_k,
        EXPERT_STEP=expert_step,
        C_SORTED=c_sorted,
        HAS_EXPERT_FILTER=has_expert_filter,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None,
        SWIGLU_LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        SCALE_UE8M0=scale_ue8m0,
        FP8_MAX=fp8_max,
        FP8_MIN=fp8_min,
        QUANT_EPS=1e-10,
        num_warps=4,
        num_stages=1,
        **pdl_reduce,
    )
    del partial_buf
    return out_fp8, out_scale


@triton.jit
def tanh(x):
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _apply_activation(x, ACTIVATION_TYPE: tl.constexpr):
    """
    Apply activation function based on compile-time constant.

    Args:
        x: Input tensor (converted to float32 inside)
        ACTIVATION_TYPE: Compile-time constant string ("silu" or "gelu")

    Returns:
        Activated output in the same dtype as input
    """
    x = x.to(tl.float32)
    if ACTIVATION_TYPE == "silu":
        return x * tl.sigmoid(x)
    elif ACTIVATION_TYPE == "gelu":
        kAlpha = 0.7978845608028654
        return 0.5 * x * (1 + tanh(kAlpha * (x + 0.044715 * x * x * x)))
    else:
        raise ValueError(f"Unsupported activation: {ACTIVATION_TYPE}")


@triton.jit
def act_and_mul_kernel(
    gateup_output,
    down_input,
    hidden_size,
    expert_ids_ptr,
    expert_step: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION_TYPE: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    HAS_SWIGLU_LIMIT: tl.constexpr = False,
    HAS_EXPERT_FILTER: tl.constexpr = True,
):
    """
    Unified activation and multiply kernel that handles both sorted and unsorted routing,
    and both SiLU and GELU activations using compile-time constants.
    """
    InDtype = gateup_output.dtype.element_ty
    OutDtype = down_input.dtype.element_ty

    half_hidden_size = hidden_size // 2
    pid = tl.program_id(0)

    if HAS_EXPERT_FILTER:
        expert_id = tl.load(expert_ids_ptr + pid // expert_step)
        if expert_id == -1:
            return

    gateup_output_ptr = gateup_output + pid * hidden_size
    down_input_ptr = down_input + pid * half_hidden_size
    gate_output_ptr = gateup_output_ptr
    up_output_ptr = gateup_output_ptr + half_hidden_size

    for start_offset in tl.range(0, half_hidden_size, BLOCK_SIZE):
        offset = start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offset < half_hidden_size

        gate_output = tl.load(gate_output_ptr + offset, mask=mask)
        up_output = tl.load(up_output_ptr + offset, mask=mask)

        if HAS_SWIGLU_LIMIT:
            gate_output = tl.minimum(gate_output, SWIGLU_LIMIT)
            up_output = tl.maximum(tl.minimum(up_output, SWIGLU_LIMIT), -SWIGLU_LIMIT)

        gate_output_activated = _apply_activation(gate_output, ACTIVATION_TYPE)
        gate_output_activated = gate_output_activated.to(InDtype)

        act_mul_output = gate_output_activated * up_output
        act_mul_output = act_mul_output.to(OutDtype)
        tl.store(down_input_ptr + offset, act_mul_output, mask=mask)


def act_and_mul_triton(
    gateup_output: torch.Tensor,
    down_input: torch.Tensor,
    config: Dict[str, Any],
    topk_ids: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    down_moe_use_tma: bool = False,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
) -> None:
    """
    Args:
        gateup_output: Input tensor containing gate and up outputs concatenated
        down_input: Output tensor for the result
        config: Configuration dictionary with BLOCK_SIZE_M and BLOCK_SIZE_N
        topk_ids: Expert IDs for unsorted routing (used when down_moe_use_tma=False)
        expert_ids: Expert IDs for sorted routing (used when down_moe_use_tma=True)
        down_moe_use_tma: Whether to use sorted routing layout
        activation: Activation type ("silu" or "gelu")
        swiglu_limit: if not None, clamp gate to [-inf, L] and up to [-L, L] before activation
                      (compiles a separate kernel variant via tl.constexpr).
    """
    grid = (down_input.shape[0],)
    hidden_size = gateup_output.shape[1]
    has_expert_filter = topk_ids is not None or expert_ids is not None
    if has_expert_filter:
        expert_ids_row = topk_ids.view(-1) if not down_moe_use_tma else expert_ids
        expert_step = 1 if not down_moe_use_tma else config["BLOCK_SIZE_M"]
    else:
        expert_ids_row = None
        expert_step = 1
    has_swiglu_limit = swiglu_limit is not None
    act_and_mul_kernel[grid](
        gateup_output,
        down_input,
        hidden_size,
        expert_ids_row,
        expert_step,
        BLOCK_SIZE=512,
        ACTIVATION_TYPE=activation,
        SWIGLU_LIMIT=float(swiglu_limit) if has_swiglu_limit else 0.0,
        HAS_SWIGLU_LIMIT=has_swiglu_limit,
        HAS_EXPERT_FILTER=has_expert_filter,
    )


# _moe_sum_reduce_kernel kernel modified from https://github.com/ModelTC/lightllm/blob/main/lightllm/common/fused_moe/moe_sum_reduce.py
@triton.jit
def _moe_sum_reduce_kernel(
    input_ptr,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    output_ptr,
    output_stride_0,
    output_stride_1,
    token_num: int,
    topk_num: int,
    hidden_dim: int,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    USE_GDC: tl.constexpr = False,
):
    input_stride_0 = tl.cast(input_stride_0, dtype=tl.int64)
    input_stride_1 = tl.cast(input_stride_1, dtype=tl.int64)
    output_stride_0 = tl.cast(output_stride_0, dtype=tl.int64)

    token_block_id = tl.program_id(0)
    dim_block_id = tl.program_id(1)

    offs_token = token_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dim = dim_block_id * BLOCK_DIM + tl.arange(0, BLOCK_DIM)

    mask_token = offs_token < token_num
    mask_dim = offs_dim < hidden_dim

    base_ptrs = input_ptr + offs_token[:, None] * input_stride_0 + offs_dim[None, :]

    accumulator = tl.zeros((BLOCK_M, BLOCK_DIM), dtype=tl.float32)

    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    for i in tl.range(0, topk_num, num_stages=NUM_STAGE):
        tile = tl.load(
            base_ptrs + i * input_stride_1,
            mask=mask_token[:, None] & mask_dim[None, :],
            other=0.0,
        )
        accumulator += tile.to(tl.float32)
    accumulator *= routed_scaling_factor

    # -------- Write back --------
    store_ptrs = output_ptr + offs_token[:, None] * output_stride_0 + offs_dim[None, :]
    tl.store(
        store_ptrs,
        accumulator.to(input_ptr.dtype.element_ty),
        mask=mask_token[:, None] & mask_dim[None, :],
    )


def moe_sum_reduce_triton(
    input: torch.Tensor, output: torch.Tensor, routed_scaling_factor: float
):
    assert input.is_contiguous()
    assert output.is_contiguous()

    token_num, topk_num, hidden_dim = input.shape
    assert output.shape[0] == token_num and output.shape[1] == hidden_dim

    BLOCK_M = 1
    BLOCK_DIM = 2048
    NUM_STAGE = 1
    num_warps = 16

    grid = (
        triton.cdiv(token_num, BLOCK_M),
        triton.cdiv(hidden_dim, BLOCK_DIM),
    )

    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _moe_sum_reduce_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        token_num=token_num,
        topk_num=topk_num,
        hidden_dim=hidden_dim,
        routed_scaling_factor=routed_scaling_factor,
        BLOCK_M=BLOCK_M,
        BLOCK_DIM=BLOCK_DIM,
        NUM_STAGE=NUM_STAGE,
        num_warps=num_warps,
        **pdl_kwargs,
    )
    return


@triton.jit
def _fused_append_shared_experts_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    N_BASE,  # runtime scalar
    scale_factor,  # runtime scalar
    num_token_non_padded_ptr,  # 1-elem int tensor; only read when HAS_PADDING
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """
    for m in range(M):
        for n in range(K):
            fused_ids[m, n] = topk_ids[m, n]
            fused_weights[m, n] = topk_weights[m, n]
        for s in range(S):
            fused_ids[m, K + s] = N + s
            fused_weights[m, K + s] = scale_factor
    """
    pid = tl.program_id(0)

    ids_row_ptr = pid * K
    w_row_ptr = pid * K
    out_ids_row_ptr = pid * (K + S)
    out_w_row_ptr = pid * (K + S)

    # tl.arange requires a power-of-2 range, but K (topk) and S (num shared
    # experts) need not be pow2 -- DeepSeek-V4 uses top-6. Iterate over the
    # next-pow2 block and mask the tail (mirrors the _with_weights sibling).
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    ids = tl.load(topk_ids_ptr + ids_row_ptr + offs_k, mask=mask_k)
    ws = tl.load(topk_weights_ptr + w_row_ptr + offs_k, mask=mask_k)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    shared_ids = tl.cast(N_BASE + offs_s, ids.dtype)
    shared_ws = tl.full([BLOCK_S], scale_factor, dtype=ws.dtype)

    if HAS_PADDING:
        # Padded rows zero routed ids and all weights.
        if pid >= tl.load(num_token_non_padded_ptr):
            ids = tl.zeros([BLOCK_K], dtype=ids.dtype)
            ws = tl.zeros([BLOCK_K], dtype=ws.dtype)
            shared_ws = tl.zeros([BLOCK_S], dtype=ws.dtype)

    tl.store(out_ids_ptr + out_ids_row_ptr + offs_k, ids, mask=mask_k)
    tl.store(out_weights_ptr + out_w_row_ptr + offs_k, ws, mask=mask_k)

    tl.store(out_ids_ptr + out_ids_row_ptr + K + offs_s, shared_ids, mask=mask_s)
    tl.store(out_weights_ptr + out_w_row_ptr + K + offs_s, shared_ws, mask=mask_s)


def fused_append_shared_experts(
    topk_ids,
    topk_weights,
    num_fused_shared_experts,
    scale_factor,
    N=None,
    num_token_non_padded=None,
):
    """Append shared experts and optionally materialize padded rows."""
    assert N is not None, "N (shared expert base id) must be provided"
    m, k = topk_ids.shape
    s = int(num_fused_shared_experts)
    if s <= 0:
        return topk_ids, topk_weights

    out_ids = torch.empty((m, k + s), dtype=topk_ids.dtype, device=topk_ids.device)
    out_weights = torch.empty(
        (m, k + s), dtype=topk_weights.dtype, device=topk_weights.device
    )

    has_padding = num_token_non_padded is not None
    ntnp_ptr = num_token_non_padded if has_padding else topk_ids
    _fused_append_shared_experts_kernel[(m,)](
        topk_ids,
        topk_weights,
        out_ids,
        out_weights,
        N_BASE=N,
        scale_factor=scale_factor,
        num_token_non_padded_ptr=ntnp_ptr,
        K=k,
        S=s,
        BLOCK_K=triton.next_power_of_2(k),
        BLOCK_S=triton.next_power_of_2(s),
        HAS_PADDING=has_padding,
        num_warps=1,
    )
    return out_ids, out_weights


@triton.jit
def _fused_append_remap_shared_experts_deepep_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    shared_id_base,  # runtime scalar: ep_rank * num_local_experts + num_local_routed
    num_local_routed,  # runtime scalar: routed experts per rank (for gap-insertion)
    scale_factor,  # runtime scalar: shared-expert weight
    num_token_non_padded_ptr,  # 1-elem int tensor; only read when HAS_PADDING
    pad_fill_id,  # runtime scalar: routed-id fill for padded rows
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """Append shared experts AND apply the DeepEP interleaved remap in one pass.

    Equivalent to topk.remap_topk_for_per_rank_shared_slots() on the same
    routed columns, but the remap math runs on the rows already
    loaded into registers, so it costs a few ALU ops instead of ~6 extra eager
    kernel launches (div_floor / add / arange / fill / copy) per MoE layer.

    Routed IDs:   e -> e + (e // num_local_routed) * S  (insert S-wide gaps for
                  the shared slots that precede this id's rank)
    Shared IDs:   shared_id_base + arange(S)        (one id per shared slot)
    Shared wgt:   scale_factor                     (1.0 on aiter; 1/rsf otherwise)
    """
    pid = tl.program_id(0)

    ids_row_ptr = pid * K
    out_ids_row_ptr = pid * (K + S)

    # tl.arange requires a power-of-2 range, but K (topk) and S (num shared
    # experts) need not be pow2 -- DeepSeek-V4 uses top-6. Iterate over the
    # next-pow2 block and mask the tail (mirrors the _append/_with_weights
    # siblings), otherwise K=6 fails with "arange's range must be a power of 2".
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    ids = tl.load(topk_ids_ptr + ids_row_ptr + offs_k, mask=mask_k)
    ws = tl.load(topk_weights_ptr + ids_row_ptr + offs_k, mask=mask_k)

    # DeepEP interleaved layout: shift each routed id past ALL shared slots that
    # precede its rank. Rank r == id // num_local_routed contributes r*S shared
    # slots ahead of the id, so the gap is (id // num_local_routed) * S -- not a
    # single slot. With S == 1 this reduces to the old `id // num_local_routed`,
    # but S > 1 (e.g. multiple fused shared experts) needs the full S-wide gap or
    # routed ids collide with an earlier rank's shared slots.
    ids = ids + (ids // num_local_routed) * S

    if HAS_PADDING:
        # Fold the padded-topk_ids fill (previously a separate _fill_padded_rows
        # launch): rows >= num_token_non_padded get pad_fill_id in every routed
        # slot. Matches the old fill(topk_ids=0) -> remap(0)=0 when pad_fill_id==0.
        # ids is a BLOCK_K-wide register tile (K need not be pow2), so fill the
        # whole tile and let the masked store below drop the tail.
        n_valid = tl.load(num_token_non_padded_ptr)
        if pid >= n_valid:
            ids = tl.full((BLOCK_K,), pad_fill_id, dtype=ids.dtype)

    tl.store(out_ids_ptr + out_ids_row_ptr + offs_k, ids, mask=mask_k)
    tl.store(out_weights_ptr + out_ids_row_ptr + offs_k, ws, mask=mask_k)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    shared_ids = tl.cast(shared_id_base + offs_s, ids.dtype)
    shared_ws = tl.full([BLOCK_S], scale_factor, dtype=ws.dtype)

    tl.store(out_ids_ptr + out_ids_row_ptr + K + offs_s, shared_ids, mask=mask_s)
    tl.store(out_weights_ptr + out_ids_row_ptr + K + offs_s, shared_ws, mask=mask_s)


def fused_append_remap_shared_experts_deepep(
    topk_ids,
    topk_weights,
    num_fused_shared_experts,
    scale_factor,
    shared_id_base,
    num_local_routed,
    num_token_non_padded=None,
    pad_fill_id=0,
):
    """Fused append + DeepEP remap (see kernel docstring).

    Fused form of topk.remap_topk_for_per_rank_shared_slots() for
    the aiter/DeepEP-class path. Host computes the scalar remap params so the
    kernel stays branch-free.
    """
    m, k = topk_ids.shape
    s = int(num_fused_shared_experts)
    if s <= 0:
        return topk_ids, topk_weights

    out_ids = torch.empty((m, k + s), dtype=topk_ids.dtype, device=topk_ids.device)
    out_weights = torch.empty(
        (m, k + s), dtype=topk_weights.dtype, device=topk_weights.device
    )

    has_padding = num_token_non_padded is not None
    # Placeholder pointer when no padding (never dereferenced: HAS_PADDING False).
    ntnp_ptr = num_token_non_padded if has_padding else topk_ids
    _fused_append_remap_shared_experts_deepep_kernel[(m,)](
        topk_ids,
        topk_weights,
        out_ids,
        out_weights,
        shared_id_base,
        num_local_routed,
        scale_factor,
        ntnp_ptr,
        pad_fill_id,
        K=k,
        S=s,
        BLOCK_K=triton.next_power_of_2(k),
        BLOCK_S=triton.next_power_of_2(s),
        HAS_PADDING=has_padding,
        num_warps=1,
    )
    return out_ids, out_weights


@triton.jit
def _fused_append_shared_experts_with_weights_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    shared_weights_ptr,
    out_ids_ptr,
    out_weights_ptr,
    hidden_ptr,
    wgate_ptr,
    N_BASE,
    scale,
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    APPLY_SIGMOID: tl.constexpr,
    FUSE_GATE: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)

    ids_row_ptr = pid * K
    out_row_ptr = pid * (K + S)

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    ids = tl.load(topk_ids_ptr + ids_row_ptr + offs_k, mask=mask_k)
    ws = tl.load(topk_weights_ptr + ids_row_ptr + offs_k, mask=mask_k)

    tl.store(out_ids_ptr + out_row_ptr + offs_k, ids, mask=mask_k)
    tl.store(out_weights_ptr + out_row_ptr + offs_k, ws, mask=mask_k)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    shared_ids = tl.cast(N_BASE + offs_s, ids.dtype)
    if FUSE_GATE:
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < HIDDEN
        h = tl.load(hidden_ptr + pid * HIDDEN + offs_h, mask=mask_h, other=0.0).to(
            tl.float32
        )
        w = tl.load(wgate_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        logit = tl.sum(h * w)
        shared_val = tl.sigmoid(logit) * scale
        shared_ws = tl.zeros((BLOCK_S,), dtype=tl.float32) + shared_val
    else:
        shared_ws = tl.load(shared_weights_ptr + pid * S + offs_s, mask=mask_s)
        if APPLY_SIGMOID:
            shared_ws = tl.sigmoid(shared_ws.to(tl.float32)) * scale

    tl.store(out_ids_ptr + out_row_ptr + K + offs_s, shared_ids, mask=mask_s)
    tl.store(out_weights_ptr + out_row_ptr + K + offs_s, shared_ws, mask=mask_s)


def fused_append_shared_experts_with_weights(
    topk_ids,
    topk_weights,
    shared_weights,
    num_fused_shared_experts,
    N=None,
    apply_sigmoid=False,
    fuse_gate=False,
    hidden_states=None,
    gate_weight=None,
    scale=1.0,
):
    """Like fused_append_shared_experts but accepts per-token shared weights tensor.

    Two optional in-kernel fusions are supported (both default off → legacy
    behavior is preserved byte-for-byte):

    - ``apply_sigmoid=True``: ``shared_weights`` are treated as raw gate logits;
      the kernel applies ``sigmoid`` (in fp32) and the optional ``scale``
      in-register, so the caller can skip the separate ``sigmoid`` activation
      and the bf16->fp32 cast.
    - ``fuse_gate=True``: the shared_expert_gate GEMV
      (``hidden_states @ gate_weight.T``) + sigmoid + ``scale`` are computed
      *inside* the kernel, eliminating the standalone gate GEMM launch.
      ``shared_weights`` is ignored; ``hidden_states`` ([M, HIDDEN]) and
      ``gate_weight`` ([1, HIDDEN] or [HIDDEN]) must be provided. This subsumes
      ``apply_sigmoid`` (the sigmoid is intrinsic), so the two are mutually
      exclusive.
    """
    assert not (fuse_gate and apply_sigmoid), (
        "fuse_gate already applies sigmoid in-kernel; do not also set apply_sigmoid"
    )
    assert N is not None, "N (shared expert base id) must be provided"
    m, k = topk_ids.shape
    s = int(num_fused_shared_experts)
    if s <= 0:
        return topk_ids, topk_weights

    if fuse_gate:
        assert hidden_states is not None and gate_weight is not None, (
            "fuse_gate=True requires hidden_states and gate_weight"
        )
        hidden_arg = hidden_states.contiguous()
        wgate_arg = gate_weight.reshape(-1).contiguous()
        hidden_dim = hidden_arg.shape[1]
        block_h = triton.next_power_of_2(hidden_dim)
        shared_arg = topk_weights
        num_warps = 8
    else:
        # When fusing sigmoid in-kernel (apply_sigmoid), keep the raw logits
        # dtype (the kernel emits fp32 directly); otherwise match the output
        # weight dtype as before.
        shared_weights_2d = (
            shared_weights if apply_sigmoid else shared_weights.to(topk_weights.dtype)
        )
        if shared_weights_2d.ndim == 1:
            shared_weights_2d = shared_weights_2d.unsqueeze(-1)
        if shared_weights_2d.shape[1] < s:
            shared_weights_2d = shared_weights_2d.expand(m, s)
        shared_arg = shared_weights_2d.contiguous()
        # hidden_ptr / wgate_ptr are unused; pass placeholders.
        hidden_arg = topk_weights
        wgate_arg = topk_weights
        hidden_dim = 1
        block_h = 1
        num_warps = 1

    out_ids = torch.empty((m, k + s), dtype=topk_ids.dtype, device=topk_ids.device)
    out_weights = torch.empty(
        (m, k + s), dtype=topk_weights.dtype, device=topk_weights.device
    )

    block_k = triton.next_power_of_2(k)
    block_s = triton.next_power_of_2(s)

    _fused_append_shared_experts_with_weights_kernel[(m,)](
        topk_ids,
        topk_weights,
        shared_arg,
        out_ids,
        out_weights,
        hidden_arg,
        wgate_arg,
        N_BASE=N,
        scale=scale,
        K=k,
        S=s,
        BLOCK_K=block_k,
        BLOCK_S=block_s,
        APPLY_SIGMOID=apply_sigmoid,
        FUSE_GATE=fuse_gate,
        HIDDEN=hidden_dim,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out_ids, out_weights
