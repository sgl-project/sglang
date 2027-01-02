from functools import lru_cache
from typing import Optional, Tuple

import torch
import triton

from sglang.srt.environ import envs
from sglang.srt.utils import ceil_div, get_device_sm, is_cuda, is_musa, is_sail

_is_cuda = is_cuda()
_is_sm90 = _is_cuda and get_device_sm() == 90
_is_musa = is_musa()
_is_sail = is_sail()

if _is_cuda or _is_musa or _is_sail:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8 as per_token_group_quant_fp8,
    )

import triton.language as tl
from triton.language.extra import libdevice


def _get_launch_config_1d(device, numel):
    MAX_THREADS_PER_BLOCK = 1024
    MIN_THREADS_PER_BLOCK = 512
    MAX_WAVES = 8  # empirical numbers

    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    max_threads_per_sm = props.max_threads_per_multi_processor
    max_num_blocks = sm_count * max_threads_per_sm // MAX_THREADS_PER_BLOCK

    block_dim = MAX_THREADS_PER_BLOCK

    def get_num_blocks(block_dim):
        return triton.cdiv(numel, block_dim)

    while (
        block_dim > MIN_THREADS_PER_BLOCK
        and get_num_blocks(block_dim // 2) <= max_num_blocks
    ):
        block_dim = block_dim // 2

    num_blocks = get_num_blocks(block_dim)
    grid_dim = min(num_blocks, max_num_blocks * MAX_WAVES)

    return (grid_dim,), block_dim


def _get_launch_config_2d(device, m, n):
    MAX_THREADS_PER_BLOCK = 1024
    MIN_THREADS_PER_BLOCK = 512
    MAX_WAVES = 8  # empirical numbers

    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    max_threads_per_sm = props.max_threads_per_multi_processor
    max_num_blocks = sm_count * max_threads_per_sm // MAX_THREADS_PER_BLOCK

    block_dim = MAX_THREADS_PER_BLOCK

    def get_num_blocks(block_dim):
        return m * triton.cdiv(n, block_dim)

    while (
        block_dim > MIN_THREADS_PER_BLOCK
        and get_num_blocks(block_dim // 2) <= max_num_blocks
    ):
        block_dim = block_dim // 2

    grid_dim_x = triton.cdiv(n, block_dim)
    grid_dim_y = max(min(m, max_num_blocks * MAX_WAVES // grid_dim_x), 1)

    return (grid_dim_y, grid_dim_x), block_dim


@triton.jit
def deepep_permute_triton_kernel(
    input_ptr,
    gateup_input_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    a1_scales_ptr,
    topk,
    hidden_size,
    BLOCK_SIZE: tl.constexpr,
):
    OutDtype = gateup_input_ptr.dtype.element_ty

    src_idx = tl.program_id(0)
    src2dst_ptr = src2dst_ptr + src_idx * topk
    topk_ids_ptr = topk_ids_ptr + src_idx * topk

    src_ptr = input_ptr + src_idx * hidden_size

    for start_offset in tl.range(0, hidden_size, BLOCK_SIZE):
        offset = start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offset < hidden_size
        in_data = tl.load(src_ptr + offset, mask=mask).to(OutDtype)

        for idx in range(topk):
            dst_idx = tl.load(src2dst_ptr + idx).to(tl.int64)
            if dst_idx >= 0:
                dst_ptr = gateup_input_ptr + dst_idx * hidden_size
                tl.store(dst_ptr + offset, in_data, mask=mask)


@triton.jit
def deepep_post_reorder_triton_kernel(
    down_output_ptr,
    output_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    topk,
    hidden_size,
    routed_scaling_factor: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    InDtype = down_output_ptr.dtype.element_ty

    src_idx = tl.program_id(0)
    src2dst_ptr = src2dst_ptr + src_idx * topk
    topk_ids_ptr = topk_ids_ptr + src_idx * topk
    topk_weights_ptr = topk_weights_ptr + src_idx * topk

    store_ptr = output_ptr + src_idx * hidden_size
    for start_offset in tl.range(0, hidden_size, BLOCK_SIZE):
        offset = start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offset < hidden_size
        sum_vec = tl.zeros([BLOCK_SIZE], dtype=InDtype)
        for idx in range(topk):
            dst_idx = tl.load(src2dst_ptr + idx).to(tl.int64)
            if dst_idx >= 0:
                weigh_scale = tl.load(topk_weights_ptr + idx).to(InDtype)
                if routed_scaling_factor != 1.0:
                    weigh_scale = weigh_scale * routed_scaling_factor
                load_ptr = down_output_ptr + dst_idx * hidden_size
                in_data = tl.load(load_ptr + offset, mask=mask)
                sum_vec += in_data * weigh_scale
        tl.store(store_ptr + offset, sum_vec, mask=mask)


@triton.jit
def compute_src2dst_triton_kernel(
    sorted_topk_ids, reorder_ids, src2dst, num_toks, BLOCK_SIZE: tl.constexpr
):
    first_nonnegative = 0
    if tl.load(sorted_topk_ids) < 0:
        left, right = 0, num_toks
        while left < right:
            middle = left + (right - left) // 2
            expert_id = tl.load(sorted_topk_ids + middle)
            if expert_id < 0:
                left = middle + 1
            else:
                right = middle
        first_nonnegative = left

    pid = tl.program_id(axis=0)
    dst_id = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = dst_id < num_toks
    src_id = tl.load(reorder_ids + dst_id, mask=mask)
    # Native expert offsets omit negative IDs, so packed rows must omit that prefix.
    packed_id = tl.where(dst_id >= first_nonnegative, dst_id - first_nonnegative, -1)
    tl.store(src2dst + src_id, packed_id, mask=mask)


@triton.jit
def deepep_compute_src2dst_triton_kernel(
    reorder_ids, src2dst, num_toks, num_minus_one, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    dst_id = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = dst_id < num_toks
    src_id = tl.load(reorder_ids + dst_id, mask=mask)
    num_invalid = tl.load(num_minus_one)
    tl.store(src2dst + src_id, dst_id - num_invalid, mask=mask)


def deepep_run_moe_deep_preprocess(topk_ids: torch.Tensor, num_experts: int):
    reorder_topk_ids, reorder_ids = torch.sort(topk_ids.view(-1), stable=True)
    seg_indptr = torch.empty(num_experts + 1, device=topk_ids.device, dtype=torch.int64)
    src2dst = torch.empty(topk_ids.numel(), device=topk_ids.device, dtype=torch.int64)

    # Find offset
    expert_ids = torch.arange(
        num_experts + 1, device=topk_ids.device, dtype=reorder_topk_ids.dtype
    )
    torch.searchsorted(reorder_topk_ids, expert_ids, out=seg_indptr)
    num_minus_one = seg_indptr[0]
    seg_indptr = seg_indptr - num_minus_one

    BLOCK_SIZE = 512
    grid = (triton.cdiv(topk_ids.numel(), BLOCK_SIZE),)
    deepep_compute_src2dst_triton_kernel[grid](
        reorder_ids, src2dst, topk_ids.numel(), num_minus_one, BLOCK_SIZE
    )
    reorder_topk_ids = reorder_topk_ids[num_minus_one:]
    return reorder_topk_ids, src2dst, seg_indptr


def prepare_w4a8_routes(topk_ids: torch.Tensor, num_experts: int):
    src2dst = torch.empty(topk_ids.numel(), device=topk_ids.device, dtype=torch.int32)
    sorted_topk_ids, reorder_ids = torch.sort(topk_ids.view(-1), stable=True)

    bounds = torch.arange(num_experts + 1, device=topk_ids.device, dtype=topk_ids.dtype)
    boundaries = torch.searchsorted(sorted_topk_ids, bounds, out_int32=True)
    offsets = boundaries - boundaries[0]
    if topk_ids.numel() == 0:
        return src2dst, offsets

    BLOCK_SIZE = 512
    grid = (triton.cdiv(topk_ids.numel(), BLOCK_SIZE),)
    compute_src2dst_triton_kernel[grid](
        sorted_topk_ids, reorder_ids, src2dst, topk_ids.numel(), BLOCK_SIZE
    )

    return src2dst, offsets


@triton.jit
def _compute_cutlass_w4a8_moe_input_scale_kernel(
    input_ptr,
    topk_ids_ptr,
    output_s_ptr,
    stride_input_row,
    stride_input_col,
    stride_ids_row,
    stride_ids_col,
    hidden_size: tl.constexpr,
    topk: tl.constexpr,
    num_local_experts: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    routes = tl.arange(0, BLOCK_TOPK)
    expert_ids = tl.load(
        topk_ids_ptr + row * stride_ids_row + routes * stride_ids_col,
        mask=routes < topk,
        other=-1,
    )
    local_route = (expert_ids >= 0) & (expert_ids < num_local_experts)
    active = tl.sum(local_route.to(tl.int32), 0) > 0
    columns = tl.arange(0, BLOCK_SIZE)
    values = tl.load(
        input_ptr + row * stride_input_row + columns * stride_input_col,
        mask=(columns < hidden_size) & active,
        other=0.0,
    ).to(tl.float32)
    absmax = tl.max(tl.abs(values), 0)
    tl.atomic_max(output_s_ptr, absmax / FP8_MAX, sem="relaxed")


def compute_cutlass_w4a8_moe_input_scale(
    input: torch.Tensor,
    topk_ids: torch.Tensor,
    output_s: torch.Tensor,
    num_local_experts: int,
):
    """Accumulate the FP8 scale from rows with a local expert route.

    The caller initializes output_s to its minimum finite scale. Inputs and IDs
    are preserved, and fully inactive rows never load activations, including NaNs.
    """
    assert input.ndim == 2
    assert input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert topk_ids.ndim == 2 and topk_ids.shape[0] == input.shape[0]
    assert topk_ids.dtype in (torch.int32, torch.int64)
    assert output_s.numel() == 1 and output_s.dtype == torch.float32
    assert input.is_cuda
    assert input.device == topk_ids.device == output_s.device
    if input.numel() == 0 or topk_ids.shape[1] == 0:
        return
    hidden_size = input.shape[1]
    block_size = triton.next_power_of_2(max(1, hidden_size))
    _compute_cutlass_w4a8_moe_input_scale_kernel[(input.shape[0],)](
        input,
        topk_ids,
        output_s,
        input.stride(0),
        input.stride(1),
        topk_ids.stride(0),
        topk_ids.stride(1),
        hidden_size=hidden_size,
        topk=topk_ids.shape[1],
        num_local_experts=num_local_experts,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_SIZE=block_size,
        BLOCK_TOPK=triton.next_power_of_2(topk_ids.shape[1]),
        num_warps=4 if block_size < 4096 else 8,
    )


@triton.jit
def pre_reorder_triton_kernel_for_cutlass_moe(
    input_ptr,
    gateup_input_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    a1_scales_ptr,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    OutDtype = gateup_input_ptr.dtype.element_ty

    if a1_scales_ptr is not None:
        a1_scale = 1.0 / tl.load(a1_scales_ptr)
    else:
        a1_scale = 1.0

    offset = BLOCK_SIZE * tl.program_id(1) + tl.arange(0, BLOCK_SIZE)
    mask = offset < hidden_size

    start_src_idx = tl.program_id(0)
    step = tl.num_programs(0)

    for src_idx_int32 in tl.range(
        start_src_idx, num_tokens, step, num_stages=NUM_STAGES
    ):
        src_idx = src_idx_int32.to(tl.int64)
        token_src2dst_ptr = src2dst_ptr + src_idx * topk
        token_topk_ids_ptr = topk_ids_ptr + src_idx * topk

        src_ptr_offs = input_ptr + src_idx * hidden_size + offset
        dst_ptr_offs = gateup_input_ptr + offset
        in_data = tl.load(src_ptr_offs, mask=mask).to(tl.float32)
        out_data = (in_data * a1_scale).to(OutDtype)
        for idx in range(topk):
            expert_id = tl.load(token_topk_ids_ptr + idx)
            if (expert_id >= 0) & (expert_id < num_local_experts):
                dst_idx = tl.load(token_src2dst_ptr + idx).to(tl.int64)
                tl.store(dst_ptr_offs + dst_idx * hidden_size, out_data, mask=mask)


def pre_reorder_for_cutlass_moe(
    input,
    gateup_input,
    src2dst,
    topk_ids,
    a1_scales,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
):
    grid, block_dim = _get_launch_config_2d(input.device, num_tokens, hidden_size)

    pre_reorder_triton_kernel_for_cutlass_moe[grid](
        input_ptr=input,
        gateup_input_ptr=gateup_input,
        src2dst_ptr=src2dst,
        topk_ids_ptr=topk_ids,
        a1_scales_ptr=a1_scales,
        num_local_experts=num_local_experts,
        topk=topk,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        BLOCK_SIZE=block_dim,
        NUM_STAGES=3,
    )


# copy from https://github.com/ModelTC/lightllm/blob/a000ab69098654df4731f5b12587dd4e7f0a4f41/lightllm/common/fused_moe/moe_silu_and_mul_mix_quant_ep.py
@triton.jit
def _silu_and_mul_post_quant_kernel(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    output_scale_ptr,
    stride_output_scale_0,
    stride_output_scale_1,
    stride_output_scale_2,
    masked_m_ptr,
    size_n,
    fp8_max,
    fp8_min,
    QUANT_GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    GEMM1_ALPHA: tl.constexpr,
    GEMM1_CLAMP_LIMIT: tl.constexpr,
    HAS_GEMM1_CLAMP_LIMIT: tl.constexpr,
):
    expert_id = tl.program_id(2)
    token_id = tl.program_id(1)
    hidden_dim_block_index = tl.program_id(0)

    block_num_per_expert = tl.num_programs(1)

    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    stride_input_0 = tl.cast(stride_input_0, dtype=tl.int64)
    stride_output_0 = tl.cast(stride_output_0, dtype=tl.int64)
    stride_input_1 = tl.cast(stride_input_1, dtype=tl.int64)
    stride_output_1 = tl.cast(stride_output_1, dtype=tl.int64)

    N_GROUPS: tl.constexpr = BLOCK_N // QUANT_GROUP_SIZE

    offs_in_d = hidden_dim_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    input_ptr_offs = input_ptr + expert_id * stride_input_0 + offs_in_d
    output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_in_d
    scale_base = (
        output_scale_ptr
        + expert_id * stride_output_scale_0
        + hidden_dim_block_index * N_GROUPS * stride_output_scale_2
    )

    for token_index in tl.range(
        token_id, token_num_cur_expert, block_num_per_expert, num_stages=NUM_STAGE
    ):
        gate = tl.load(
            input_ptr_offs + token_index * stride_input_1,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            input_ptr_offs + token_index * stride_input_1 + size_n,
            mask=offs_in_d < size_n,
            other=0.0,
        )
        if GEMM1_ALPHA > 0:
            gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
            up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
            gate_up = gate * tl.sigmoid(gate * GEMM1_ALPHA) * (up + 1)
        else:
            gate = gate / (1 + tl.exp(-gate))
            if HAS_GEMM1_CLAMP_LIMIT:
                gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
                up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
            gate = gate.to(input_ptr.dtype.element_ty)
            gate_up = up * gate

        gate_up_2d = tl.reshape(gate_up, (N_GROUPS, QUANT_GROUP_SIZE))
        group_absmax = tl.max(tl.abs(gate_up_2d), axis=1)
        group_absmax = tl.maximum(group_absmax, 1e-10)

        output_s = group_absmax / fp8_max
        if SCALE_UE8M0:
            output_s = tl.exp2(tl.ceil(tl.log2(output_s)))

        inv_s = tl.reshape(1.0 / output_s, (N_GROUPS, 1))
        output_q_2d = tl.clamp(gate_up_2d * inv_s, fp8_min, fp8_max)
        output_q = tl.reshape(output_q_2d, (BLOCK_N,)).to(output_ptr.dtype.element_ty)

        tl.store(
            output_ptr_offs + token_index * stride_output_1,
            output_q,
            mask=offs_in_d < size_n,
        )
        scale_offs = scale_base + token_index * stride_output_scale_1
        tl.store(
            scale_offs + tl.arange(0, N_GROUPS) * stride_output_scale_2,
            output_s,
        )


# SAIL-only variant: channel-wise (per-token) scales plus the MXFP4 / INT8
# output formats. Kept as a separate kernel so the per-token-group kernel above
# stays byte-identical to upstream and CUDA never compiles this path.
@triton.jit
def _silu_and_mul_post_quant_kernel_sail(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    output_scale_ptr,
    stride_output_scale_0,
    stride_output_scale_1,
    stride_output_scale_2,
    masked_m_ptr,
    size_n,
    fp8_max,
    fp8_min,
    QUANT_GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    SCALE_UE8M0: tl.constexpr,
    GEMM1_ALPHA: tl.constexpr,
    GEMM1_CLAMP_LIMIT: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    apply_swiglu_limit: tl.constexpr,
    swiglu_limit,
):
    expert_id = tl.program_id(2)
    token_id = tl.program_id(1)
    hidden_dim_block_index = tl.program_id(0)

    block_num_per_expert = tl.num_programs(1)

    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    stride_input_0 = tl.cast(stride_input_0, dtype=tl.int64)
    stride_output_0 = tl.cast(stride_output_0, dtype=tl.int64)
    stride_input_1 = tl.cast(stride_input_1, dtype=tl.int64)
    stride_output_1 = tl.cast(stride_output_1, dtype=tl.int64)

    N_GROUPS: tl.constexpr = BLOCK_N // QUANT_GROUP_SIZE

    offs_in_d = hidden_dim_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    input_ptr_offs = input_ptr + expert_id * stride_input_0 + offs_in_d
    if IS_MXFP4:
        # MXFP4 quantization group size
        GROUP_SIZE: tl.constexpr = 32
        # Packed output: 2 e2m1 per uint8
        offs_out_d = hidden_dim_block_index * (BLOCK_N // 2) + tl.arange(
            0, BLOCK_N // 2
        )
        output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_out_d
        # Scale output: one scale per GROUP_SIZE elements
        NUM_GROUPS: tl.constexpr = BLOCK_N // GROUP_SIZE
        NUM_SCALE_PAIRS: tl.constexpr = NUM_GROUPS // 2
        offs_scale_pairs = hidden_dim_block_index * NUM_SCALE_PAIRS + tl.arange(
            0, NUM_SCALE_PAIRS
        )
    else:
        output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_in_d
    scale_base = (
        output_scale_ptr
        + expert_id * stride_output_scale_0
        + hidden_dim_block_index * N_GROUPS * stride_output_scale_2
    )

    for token_index in tl.range(
        token_id, token_num_cur_expert, block_num_per_expert, num_stages=NUM_STAGE
    ):
        gate = tl.load(
            input_ptr_offs + token_index * stride_input_1,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            input_ptr_offs + token_index * stride_input_1 + size_n,
            mask=offs_in_d < size_n,
            other=0.0,
        )
        if GEMM1_ALPHA > 0:
            gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
            up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
            gate_up = gate * tl.sigmoid(gate * GEMM1_ALPHA) * (up + 1)

            gate_up_2d = tl.reshape(gate_up, (N_GROUPS, QUANT_GROUP_SIZE))
            group_absmax = tl.max(tl.abs(gate_up_2d), axis=1)
            group_absmax = tl.maximum(group_absmax, 1e-10)

            output_s = group_absmax / fp8_max
            if SCALE_UE8M0:
                output_s = tl.exp2(tl.ceil(tl.log2(output_s)))

            inv_s = tl.reshape(1.0 / output_s, (N_GROUPS, 1))
            output_q_2d = tl.clamp(gate_up_2d * inv_s, fp8_min, fp8_max)
            if output_ptr.dtype.element_ty == tl.int8:
                # float->int8 casts truncate; round to nearest even first to
                # avoid a systematic half-step quantization bias.
                output_q_2d = libdevice.rint(output_q_2d)
            output_q = tl.reshape(output_q_2d, (BLOCK_N,)).to(
                output_ptr.dtype.element_ty
            )

            tl.store(
                output_ptr_offs + token_index * stride_output_1,
                output_q,
                mask=offs_in_d < size_n,
            )
            scale_offs = scale_base + token_index * stride_output_scale_1
            tl.store(
                scale_offs + tl.arange(0, N_GROUPS) * stride_output_scale_2,
                output_s,
            )
        else:
            if apply_swiglu_limit:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.minimum(tl.maximum(up, -swiglu_limit), swiglu_limit)
            gate = gate / (1 + tl.exp(-gate))
            gate = gate.to(input_ptr.dtype.element_ty)
            gate_up = up * gate

            if IS_MXFP4:
                # -- MXFP4 (e2m1) quantization with E8M0 scale, RTNE rounding --
                # Support multiple groups per block: reshape to [NUM_GROUPS, GROUP_SIZE]
                gate_up_grouped = tl.reshape(gate_up, [NUM_GROUPS, GROUP_SIZE])

                # Per-group absmax: [NUM_GROUPS]
                _absmax = tl.max(tl.abs(gate_up_grouped), axis=1)
                _absmax = tl.maximum(_absmax, 1e-10)

                # E8M0 scale: round-up to power-of-2, per group
                dequant_scale = _absmax / fp8_max
                ds_uint32 = dequant_scale.to(tl.uint32, bitcast=True)
                ds_e8m0_uint32 = (ds_uint32 + 0x007FFFFF) & 0x7F800000
                dequant_scale_rounded = ds_e8m0_uint32.to(tl.float32, bitcast=True)
                quant_scale = 1.0 / dequant_scale_rounded
                scale_e8m0 = (ds_e8m0_uint32 >> 23).to(tl.uint8)  # [NUM_GROUPS]

                # Broadcast quant_scale to [NUM_GROUPS, GROUP_SIZE] for element-wise multiply
                quant_scale_broadcast = tl.reshape(quant_scale, [NUM_GROUPS, 1])
                quant_vals_grouped = gate_up_grouped * quant_scale_broadcast
                quant_vals = tl.reshape(quant_vals_grouped, [BLOCK_N])

                # FP32 -> e2m1 conversion
                # Use PTX hardware instruction
                pairs = tl.reshape(quant_vals, [BLOCK_N // 2, 2])
                lo_f, hi_f = tl.split(pairs)
                lo_f32 = lo_f.to(tl.float32)
                hi_f32 = hi_f.to(tl.float32)

                # PTX cvt.rn.satfinite.e2m1x2.f32: two f32 -> one packed e2m1x2 (uint8)
                packed = tl.inline_asm_elementwise(
                    """
                    {
                        .reg .b8 r;
                        cvt.rn.satfinite.e2m1x2.f32 r, $1, $2;
                        mov.b32 $0, {r, r, r, r};
                    }
                    """,
                    constraints="=r,f,f",
                    args=[hi_f32, lo_f32],
                    dtype=tl.uint8,
                    is_pure=True,
                    pack=1,
                )

                tl.store(
                    output_ptr_offs + token_index * stride_output_1,
                    packed,
                    mask=offs_out_d < (size_n // 2),
                )
                # Store scales
                # Pack 2 uint8 scales into 1 uint16 and write to [E, S//2, T] layout
                scale_pairs = tl.reshape(scale_e8m0, [NUM_SCALE_PAIRS, 2])
                lo_s, hi_s = tl.split(scale_pairs)
                scale_u16 = lo_s.to(tl.uint16) | (hi_s.to(tl.uint16) << 8)
                tl.store(
                    output_scale_ptr
                    + expert_id * stride_output_scale_0
                    + offs_scale_pairs * stride_output_scale_1
                    + token_index * stride_output_scale_2,
                    scale_u16,
                    mask=offs_scale_pairs < (size_n // GROUP_SIZE // 2),
                )
            else:
                # -- FP8 / INT8 quantization --
                _absmax = tl.maximum(tl.max(tl.abs(gate_up)), 1e-10)
                output_s = _absmax / fp8_max
                if SCALE_UE8M0:
                    output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
                output_q = tl.clamp(gate_up / output_s, fp8_min, fp8_max)
                if output_ptr.dtype.element_ty == tl.int8:
                    # float->int8 casts truncate; round to nearest even first to
                    # keep the error unbiased within half a quantization step.
                    output_q = libdevice.rint(output_q)
                output_q = output_q.to(output_ptr.dtype.element_ty)
                tl.store(
                    output_ptr_offs + token_index * stride_output_1,
                    output_q,
                    mask=offs_in_d < size_n,
                )
                tl.store(
                    scale_base + token_index * stride_output_scale_1,
                    output_s,
                )


def silu_and_mul_masked_post_quant_fwd(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    quant_group_size: int,
    masked_m: torch.Tensor,
    scale_ue8m0: bool = False,
    gemm1_alpha: Optional[float] = 0.0,
    gemm1_clamp_limit: Optional[float] = None,
    num_real_tokens: Optional[int] = None,
    topk: Optional[int] = None,
    post_silu_clamp: bool = False,
):
    """Masked (EP-MoE) fused silu_and_mul + per-token-group fp8 quant.

    input  [expert_num, token_num_padded, hidden_dim * 2]
    output [expert_num, token_num_padded, hidden_dim], dtype fp8
    masked_m [expert_num]

    ``output_scale``'s dtype selects the scale format and kernel schedule:
      float32 [E, token_num_padded, G]: row-major scales (rounded to powers of
        two when ``scale_ue8m0``); token axis grid-strides over the padded dim.
      int32 [E, G // 4, token_num_padded]: packed UE8M0, 4 exponent bytes per
        int32 (deep_gemm's MN-major packed layout, no separate transform
        needed). Requires ``scale_ue8m0``, ``G % 4 == 0``, and
        ``num_real_tokens``/``topk`` to size the dense flat-work grid.

    ``gemm1_alpha > 0`` switches the activation to the gpt-oss swiglu
    ``min(gate, limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)``.
    ``post_silu_clamp`` opts plain SiLU into clamping the activated gate
    and the up projection before multiplication. Explicit nonpositive alpha
    values retain their existing unclamped SiLU behavior by default.
    """

    assert input.is_contiguous()
    assert output.dtype == torch.float8_e4m3fn
    assert output.is_contiguous()
    assert len(input.shape) == 3
    assert input.shape[0] == masked_m.shape[0]
    assert input.shape[-1] % 2 == 0

    size_n = input.shape[-1] // 2
    assert size_n % quant_group_size == 0

    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    fp8_min = -fp8_max
    has_gemm1_clamp_limit = post_silu_clamp and gemm1_clamp_limit is not None
    gemm1_alpha = gemm1_alpha if gemm1_alpha is not None else 0.0
    gemm1_clamp_limit = gemm1_clamp_limit if gemm1_clamp_limit is not None else 0.0

    if output_scale.dtype == torch.int32:
        assert scale_ue8m0, "packed int32 scales are UE8M0 by definition"
        assert num_real_tokens is not None and topk is not None, (
            "the packed schedule sizes its grid from num_real_tokens * topk"
        )
        E, m_max, _ = input.shape
        G = size_n // quant_group_size
        assert G % 4 == 0, "packed UE8M0 path requires num_groups % 4 == 0"
        BLOCK_N = quant_group_size * 4
        assert size_n % BLOCK_N == 0, (
            "packed UE8M0 path requires size_n % (4*group) == 0"
        )
        hidden_dim_split = size_n // BLOCK_N
        assert tuple(output_scale.shape) == (E, hidden_dim_split, m_max)

        grid = (num_real_tokens * topk, hidden_dim_split)
        _silu_and_mul_post_quant_packed_kernel[grid](
            input,
            *input.stride(),
            output,
            *output.stride(),
            output_scale,
            *output_scale.stride(),
            masked_m,
            E,
            size_n,
            fp8_max,
            fp8_min,
            QUANT_GROUP_SIZE=quant_group_size,
            BLOCK_N=BLOCK_N,
            GEMM1_ALPHA=gemm1_alpha,
            GEMM1_CLAMP_LIMIT=gemm1_clamp_limit,
            HAS_GEMM1_CLAMP_LIMIT=has_gemm1_clamp_limit,
            E_PADDED=triton.next_power_of_2(E),
            num_warps=1,
        )
        return

    expert_num = len(masked_m)

    if expert_num < 4:
        BLOCK_NUM_PER_EXPERT = 64
    else:
        BLOCK_NUM_PER_EXPERT = 32

    groups_total = size_n // quant_group_size
    gpb = 4
    while gpb > 1:
        block_n = quant_group_size * gpb
        if (block_n & (block_n - 1) == 0) and (groups_total % gpb == 0):
            break
        gpb //= 2
    BLOCK_N = quant_group_size * gpb

    num_warps = 1
    NUM_STAGES = 6
    hidden_dim_split_block_num = triton.cdiv(size_n, BLOCK_N)

    grid = (
        hidden_dim_split_block_num,
        BLOCK_NUM_PER_EXPERT,
        expert_num,
    )

    _silu_and_mul_post_quant_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        output_scale,
        *output_scale.stride(),
        masked_m,
        size_n,
        fp8_max,
        fp8_min,
        QUANT_GROUP_SIZE=quant_group_size,
        BLOCK_N=BLOCK_N,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
        SCALE_UE8M0=scale_ue8m0,
        GEMM1_ALPHA=gemm1_alpha,
        GEMM1_CLAMP_LIMIT=gemm1_clamp_limit,
        HAS_GEMM1_CLAMP_LIMIT=has_gemm1_clamp_limit,
    )
    return


# SAIL-only variant: channel-wise (per-token) scales plus the MXFP4 / INT8 output
# formats. Kept apart from the wrapper above so the non-SAIL schedule and its
# assertions stay exactly as upstream.
def silu_and_mul_masked_post_quant_fwd_sail(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    quant_group_size: int,
    masked_m: torch.Tensor,
    scale_ue8m0: bool = False,
    gemm1_alpha: float = 0.0,
    gemm1_clamp_limit: float = 0.0,
    num_real_tokens: Optional[int] = None,
    topk: Optional[int] = None,
    use_int8: bool = False,
    use_fp8: bool = True,
    use_mxfp4: bool = False,
    swiglu_limit: Optional[float] = None,
):
    """Masked (EP-MoE) fused silu_and_mul + per-token-group fp8 quant.

    input  [expert_num, token_num_padded, hidden_dim * 2]
    output [expert_num, token_num_padded, hidden_dim], dtype fp8
    masked_m [expert_num]

    ``output_scale``'s dtype selects the scale format and kernel schedule:
      float32 [E, token_num_padded, G]: row-major scales (rounded to powers of
        two when ``scale_ue8m0``); token axis grid-strides over the padded dim.
      int32 [E, G // 4, token_num_padded]: packed UE8M0, 4 exponent bytes per
        int32 (deep_gemm's MN-major packed layout, no separate transform
        needed). Requires ``scale_ue8m0``, ``G % 4 == 0``, and
        ``num_real_tokens``/``topk`` to size the dense flat-work grid.

    ``gemm1_alpha > 0`` switches the activation to the gpt-oss swiglu
    ``min(gate, limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)``.

    Unlike the upstream entry point above, this one also accepts channel-wise
    (per-token) scales plus the INT8 / MXFP4 output formats, and applies
    ``swiglu_limit`` inside the kernel. ``use_int8`` / ``use_fp8`` /
    ``use_mxfp4`` / ``swiglu_limit`` have no upstream counterpart.
    """

    assert input.is_contiguous()
    assert output.is_contiguous()
    assert len(input.shape) == 3
    assert input.shape[0] == masked_m.shape[0]
    assert input.shape[-1] % 2 == 0

    size_n = input.shape[-1] // 2
    # Channel-wise quant means intermediate_size does not have to be a multiple of
    # the quant group size, so upstream's `size_n % quant_group_size == 0` check
    # and its fp8 output-dtype check have no counterpart here.

    apply_swiglu_limit = swiglu_limit is not None
    swiglu_limit = float(swiglu_limit) if apply_swiglu_limit else 0.0

    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    fp8_min = -fp8_max
    gemm1_alpha = gemm1_alpha if gemm1_alpha is not None else 0.0
    gemm1_clamp_limit = gemm1_clamp_limit if gemm1_clamp_limit is not None else 0.0

    if output_scale.dtype == torch.int32:
        assert scale_ue8m0, "packed int32 scales are UE8M0 by definition"
        assert num_real_tokens is not None and topk is not None, (
            "the packed schedule sizes its grid from num_real_tokens * topk"
        )
        E, m_max, _ = input.shape
        G = size_n // quant_group_size
        assert G % 4 == 0, "packed UE8M0 path requires num_groups % 4 == 0"
        BLOCK_N = quant_group_size * 4
        assert size_n % BLOCK_N == 0, (
            "packed UE8M0 path requires size_n % (4*group) == 0"
        )
        hidden_dim_split = size_n // BLOCK_N
        assert tuple(output_scale.shape) == (E, hidden_dim_split, m_max)

        grid = (num_real_tokens * topk, hidden_dim_split)
        _silu_and_mul_post_quant_packed_kernel[grid](
            input,
            *input.stride(),
            output,
            *output.stride(),
            output_scale,
            *output_scale.stride(),
            masked_m,
            E,
            size_n,
            fp8_max,
            fp8_min,
            QUANT_GROUP_SIZE=quant_group_size,
            BLOCK_N=BLOCK_N,
            GEMM1_ALPHA=gemm1_alpha,
            GEMM1_CLAMP_LIMIT=gemm1_clamp_limit,
            E_PADDED=triton.next_power_of_2(E),
            num_warps=1,
        )
        return

    expert_num = len(masked_m)

    if expert_num < 4:
        BLOCK_NUM_PER_EXPERT = 64
    else:
        BLOCK_NUM_PER_EXPERT = 32
    # In channel-wise quantization,
    # the moe_intermediate_size is not a power of two for some models

    quant_group_size = triton.next_power_of_2(quant_group_size)
    if use_mxfp4:
        if size_n > 256:
            BLOCK_N = 256
        elif size_n > 128:
            BLOCK_N = 128
        elif size_n > 64:
            BLOCK_N = 64
        else:
            BLOCK_N = 32
        num_warps = 1
        NUM_STAGES = 3
    elif use_int8:
        BLOCK_N = quant_group_size
        num_warps = 1
        NUM_STAGES = 6
    else:
        # Rounding up a non-power-of-two channel-wise width still leaves a
        # single group; a zero group count must not be treated as a multiple of
        # an arbitrary gpb, or shared memory grows and extra scales get written.
        groups_total = max(size_n // quant_group_size, 1)
        gpb = 4
        while gpb > 1:
            block_n = quant_group_size * gpb
            if (block_n & (block_n - 1) == 0) and (groups_total % gpb == 0):
                break
            gpb //= 2
        BLOCK_N = quant_group_size * gpb

        num_warps = 1
        NUM_STAGES = 6

    if not use_int8:
        hidden_dim_split_block_num = triton.cdiv(size_n, BLOCK_N)
    else:
        hidden_dim_split_block_num = 1
    assert BLOCK_N % quant_group_size == 0

    if not use_mxfp4:
        # The alpha branch writes N_GROUPS scales per hidden block; insufficient
        # capacity would overwrite a neighboring token/expert. MXFP4 uses its own
        # transposed scale-pair layout.
        n_groups = BLOCK_N // quant_group_size
        scale_slots = output_scale.shape[-1]
        assert hidden_dim_split_block_num * n_groups <= scale_slots, (
            f"output_scale too small: the kernel writes "
            f"{hidden_dim_split_block_num} hidden block(s) x {n_groups} "
            f"scale(s) per token, but output_scale.shape[-1] == {scale_slots}"
        )

    grid = (
        hidden_dim_split_block_num,
        BLOCK_NUM_PER_EXPERT,
        expert_num,
    )

    fp8_max = 0
    fp8_min = 0
    if use_int8:
        fp8_min = torch.iinfo(torch.int8).min
        fp8_max = torch.iinfo(torch.int8).max
    elif use_fp8:
        finfo = torch.finfo(torch.float8_e4m3fn)
        fp8_max = finfo.max
        fp8_min = -fp8_max
    elif use_mxfp4:
        assert output.dtype == torch.uint8, (
            f"MXFP4 output must be uint8 (packed e2m1), got {output.dtype}"
        )
        assert output_scale.dtype == torch.uint16, (
            f"MXFP4 scale must be uint16 (pack 2 e8m0), got {output_scale.dtype}"
        )
        assert quant_group_size == 32, (
            f"MXFP4 requires quant_group_size=32 (MXFP block size), got {quant_group_size}"
        )
        assert get_device_sm() >= 89, (
            "MXFP4 _silu_and_mul_post_quant_kernel impl requires the e2m1 PTX "
            "instruction (SM 8.9+)"
        )
        assert not gemm1_alpha, (
            "gemm1_alpha (oai-swiglu) has no MXFP4 e2m1 packing branch in "
            "_silu_and_mul_post_quant_kernel; the alpha path only quantizes to "
            "fp8/int8"
        )
        fp8_max = 6.0  # max abs value of e2m1 format
        fp8_min = -6.0
    else:
        raise NotImplementedError

    _silu_and_mul_post_quant_kernel_sail[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        output_scale,
        *output_scale.stride(),
        masked_m,
        size_n,
        fp8_max,
        fp8_min,
        QUANT_GROUP_SIZE=quant_group_size,
        BLOCK_N=BLOCK_N,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
        SCALE_UE8M0=scale_ue8m0,
        GEMM1_ALPHA=gemm1_alpha,
        GEMM1_CLAMP_LIMIT=gemm1_clamp_limit,
        IS_MXFP4=use_mxfp4,
        apply_swiglu_limit=apply_swiglu_limit,
        swiglu_limit=swiglu_limit,
    )
    return


@triton.jit
def _silu_and_mul_post_quant_packed_kernel(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    scale_ptr,  # int32 [E, G//4, m_max] (MN-major: packed scale stored token-minor)
    stride_scale_e,
    stride_scale_g4,
    stride_scale_m,
    masked_m_ptr,
    num_experts,
    size_n,
    fp8_max,
    fp8_min,
    QUANT_GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,  # == 4 * QUANT_GROUP_SIZE (one packed int32 per block)
    GEMM1_ALPHA: tl.constexpr,
    GEMM1_CLAMP_LIMIT: tl.constexpr,
    HAS_GEMM1_CLAMP_LIMIT: tl.constexpr,
    E_PADDED: tl.constexpr,
):
    # Flat work dim rides axis 0 (x): num_real_tokens*topk can exceed the 65535 grid.y/z limit.
    work_id = tl.program_id(0)
    hidden_dim_block_index = tl.program_id(1)

    e_off = tl.arange(0, E_PADDED)
    mm = tl.load(masked_m_ptr + e_off, mask=e_off < num_experts, other=0)
    incl = tl.cumsum(mm)
    total = tl.sum(mm)
    if work_id >= total:
        return
    excl = incl - mm  # first global slot of each expert
    owner = (excl <= work_id) & (work_id < incl)
    expert_id = tl.sum(tl.where(owner, e_off, 0))
    token_index = work_id - tl.sum(tl.where(owner, excl, 0))

    stride_input_0 = tl.cast(stride_input_0, tl.int64)
    stride_input_1 = tl.cast(stride_input_1, tl.int64)
    stride_output_0 = tl.cast(stride_output_0, tl.int64)
    stride_output_1 = tl.cast(stride_output_1, tl.int64)

    N_GROUPS: tl.constexpr = BLOCK_N // QUANT_GROUP_SIZE

    offs_in_d = hidden_dim_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_d = offs_in_d < size_n
    in_base = input_ptr + expert_id * stride_input_0 + token_index * stride_input_1
    out_base = output_ptr + expert_id * stride_output_0 + token_index * stride_output_1

    gate = tl.load(in_base + offs_in_d, mask=mask_d, other=0.0).to(tl.float32)
    up = tl.load(in_base + offs_in_d + size_n, mask=mask_d, other=0.0)
    if GEMM1_ALPHA > 0:
        gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
        up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
        gate_up = gate * tl.sigmoid(gate * GEMM1_ALPHA) * (up + 1)
    else:
        gate = gate / (1 + tl.exp(-gate))
        if HAS_GEMM1_CLAMP_LIMIT:
            gate = tl.minimum(gate, GEMM1_CLAMP_LIMIT)
            up = tl.clamp(up, -GEMM1_CLAMP_LIMIT, GEMM1_CLAMP_LIMIT)
        gate = gate.to(input_ptr.dtype.element_ty)
        gate_up = up * gate

    gate_up_2d = tl.reshape(gate_up, (N_GROUPS, QUANT_GROUP_SIZE))
    group_absmax = tl.max(tl.abs(gate_up_2d), axis=1)
    group_absmax = tl.maximum(group_absmax, 1e-10)
    output_s = group_absmax / fp8_max
    # UE8M0: round to a power of two so the (>>23)&0xFF exponent extraction below is valid.
    output_s = tl.exp2(tl.ceil(tl.log2(output_s)))

    inv_s = tl.reshape(1.0 / output_s, (N_GROUPS, 1))
    output_q_2d = tl.clamp(gate_up_2d * inv_s, fp8_min, fp8_max)
    output_q = tl.reshape(output_q_2d, (BLOCK_N,)).to(output_ptr.dtype.element_ty)
    tl.store(out_base + offs_in_d, output_q, mask=mask_d)

    # Pack 4 UE8M0 exponent bytes little-endian into one int32, matching deep_gemm's
    # get_mn_major_tma_aligned_packed_ue8m0_tensor (fp32>>23 -> uint8 -> 4-group int32 view).
    s_bits = output_s.to(tl.int32, bitcast=True)
    expo = (s_bits >> 23) & 0xFF
    shifts = tl.arange(0, N_GROUPS) * 8
    packed = tl.sum(expo << shifts)
    scale_off = (
        expert_id * stride_scale_e
        + hidden_dim_block_index * stride_scale_g4
        + token_index * stride_scale_m
    )
    tl.store(scale_ptr + scale_off, packed)


@triton.jit
def _silu_and_mul_kernel(
    input_ptr,
    stride_input_0,
    stride_input_1,
    stride_input_2,
    output_ptr,
    stride_output_0,
    stride_output_1,
    stride_output_2,
    masked_m_ptr,
    size_n,
    swiglu_limit,
    gemm1_alpha,
    gemm1_beta,
    gemm1_clamp_limit,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
    HAS_GEMM1_ALPHA: tl.constexpr,
    HAS_GEMM1_CLAMP_LIMIT: tl.constexpr,
):
    expert_id = tl.program_id(2)
    token_id = tl.program_id(1)
    hidden_dim_block_index = tl.program_id(0)

    block_num_per_expert = tl.num_programs(1)

    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    stride_input_0 = tl.cast(stride_input_0, dtype=tl.int64)
    stride_output_0 = tl.cast(stride_output_0, dtype=tl.int64)
    stride_input_1 = tl.cast(stride_input_1, dtype=tl.int64)
    stride_output_1 = tl.cast(stride_output_1, dtype=tl.int64)

    offs_in_d = hidden_dim_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    input_ptr_offs = input_ptr + expert_id * stride_input_0 + offs_in_d
    output_ptr_offs = output_ptr + expert_id * stride_output_0 + offs_in_d

    for token_index in tl.range(
        token_id, token_num_cur_expert, block_num_per_expert, num_stages=NUM_STAGE
    ):
        gate = tl.load(
            input_ptr_offs + token_index * stride_input_1,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            input_ptr_offs + token_index * stride_input_1 + size_n,
            mask=offs_in_d < size_n,
            other=0.0,
        ).to(tl.float32)
        if HAS_GEMM1_ALPHA:
            if HAS_GEMM1_CLAMP_LIMIT:
                gate = tl.minimum(gate, gemm1_clamp_limit)
                up = tl.minimum(tl.maximum(up, -gemm1_clamp_limit), gemm1_clamp_limit)
            gate_up = gate * tl.sigmoid(gemm1_alpha * gate) * (up + gemm1_beta)
        elif HAS_SWIGLU_LIMIT:
            gate = tl.minimum(gate, swiglu_limit)
            up = tl.minimum(tl.maximum(up, -swiglu_limit), swiglu_limit)
            gate_up = (gate * tl.sigmoid(gate)) * up
        else:
            gate = gate / (1 + tl.exp(-gate))
            if HAS_GEMM1_CLAMP_LIMIT:
                gate = tl.minimum(gate, gemm1_clamp_limit)
                up = tl.minimum(tl.maximum(up, -gemm1_clamp_limit), gemm1_clamp_limit)
            gate_up = up * gate
        # Compute SiLU in fp32 for better precision, then cast back to the
        # input dtype.
        gate_up = gate_up.to(input_ptr.dtype.element_ty)
        tl.store(
            output_ptr_offs + token_index * stride_output_1,
            gate_up,
            mask=offs_in_d < size_n,
        )


def silu_and_mul_masked_fwd(
    input: torch.Tensor,
    output: torch.Tensor,
    masked_m: torch.Tensor,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: float = 1.0,
):
    """
    input shape [expert_num, token_num_padded, hidden_dim], dtype bf16
    output shape [expert_num, token_num_padded, hidden_dim // 2], dtype bf16
    masked_m shape [expert_num]
    """

    assert input.is_contiguous()
    assert output.dtype == torch.bfloat16
    assert input.dtype == torch.bfloat16
    assert output.is_contiguous()
    assert len(input.shape) == 3
    assert input.shape[0] == masked_m.shape[0]
    assert input.shape[-1] % 2 == 0

    size_n = input.shape[-1] // 2
    expert_num = len(masked_m)

    if expert_num < 4:
        BLOCK_NUM_PER_EXPERT = 64
    else:
        BLOCK_NUM_PER_EXPERT = 32

    BLOCK_N = 128
    num_warps = 4
    NUM_STAGES = 4

    hidden_dim_split_block_num = triton.cdiv(size_n, BLOCK_N)

    grid = (
        hidden_dim_split_block_num,
        BLOCK_NUM_PER_EXPERT,
        expert_num,
    )

    has_gemm1_alpha = gemm1_alpha is not None
    has_swiglu_limit = (not has_gemm1_alpha) and (swiglu_limit is not None)
    effective_clamp_limit = (
        gemm1_clamp_limit
        if gemm1_clamp_limit is not None
        else (swiglu_limit if has_gemm1_alpha else None)
    )
    has_gemm1_clamp_limit = effective_clamp_limit is not None
    beta = 1.0 if gemm1_beta is None else float(gemm1_beta)

    _silu_and_mul_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        masked_m,
        size_n,
        float(swiglu_limit) if has_swiglu_limit else 0.0,
        float(gemm1_alpha) if has_gemm1_alpha else 0.0,
        beta,
        float(effective_clamp_limit) if has_gemm1_clamp_limit else 0.0,
        BLOCK_N=BLOCK_N,
        NUM_STAGE=NUM_STAGES,
        HAS_SWIGLU_LIMIT=has_swiglu_limit,
        HAS_GEMM1_ALPHA=has_gemm1_alpha,
        HAS_GEMM1_CLAMP_LIMIT=has_gemm1_clamp_limit,
        num_warps=num_warps,
    )
    return output


@triton.jit
def _relu2_masked_kernel(
    inp, s0, s1, masked_m, n, BLOCK_N: tl.constexpr, NUM_STAGE: tl.constexpr
):
    eid, tid, bid = tl.program_id(2), tl.program_id(1), tl.program_id(0)
    ntok, step = tl.load(masked_m + eid), tl.num_programs(1)
    offs = bid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n
    base = inp + eid * tl.cast(s0, tl.int64) + offs
    s1 = tl.cast(s1, tl.int64)
    for t in tl.range(tid, ntok, step, num_stages=NUM_STAGE):
        x = tl.maximum(tl.load(base + t * s1, mask=mask, other=0.0).to(tl.float32), 0.0)
        tl.store(base + t * s1, (x * x).to(inp.dtype.element_ty), mask=mask)


def relu2_masked_fwd_(input: torch.Tensor, masked_m: torch.Tensor) -> torch.Tensor:
    assert input.is_contiguous() and input.dtype == torch.bfloat16
    assert input.ndim == 3 and input.shape[0] == masked_m.shape[0]
    n = input.shape[-1]
    grid = (triton.cdiv(n, 128), 64 if len(masked_m) < 4 else 32, len(masked_m))
    _relu2_masked_kernel[grid](
        input, input.stride(0), input.stride(1), masked_m, n, 128, 4, num_warps=4
    )
    return input


@triton.jit
def _relu2_row_masked_kernel(
    inp_ptr,
    out_ptr,
    ids_ptr,
    N: tl.constexpr,
    stride_in_m,
    stride_out_m,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        if tl.load(ids_ptr + row) < 0:
            return
    in_base = inp_ptr + row * stride_in_m
    out_base = out_ptr + row * stride_out_m
    for start in tl.static_range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        v = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        tl.store(out_base + cols, (v * v).to(out_ptr.dtype.element_ty), mask=mask)


def relu2_row_masked(
    inp: torch.Tensor,
    out: torch.Tensor,
    row_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute squared ReLU over 2-D ``[rows, N]`` routed activations with optional row masking.

    Unlike :func:`relu2_masked_fwd_`, which operates in-place on 3-D
    ``[num_experts, max_m, N]`` slabs bounded by ``masked_m``, this op targets
    flat ``[M * topk, N]`` Humming GEMM1 outputs. When ``row_ids`` is given
    (length ``rows``, e.g., flattened EP-local ``topk_ids``), rows with
    ``row_ids[r] < 0`` (routes belonging to non-local experts) return early
    without loading ``inp[r]`` or storing ``out[r]``.
    """
    assert inp.ndim == 2 and out.shape == inp.shape
    rows, cols = out.shape
    if rows == 0 or cols == 0:
        return out
    if row_ids is not None:
        ids_flat = row_ids.contiguous().view(-1)
        assert ids_flat.numel() == rows
    else:
        ids_flat = inp
    block_n = 1024 if cols >= 1024 else triton.next_power_of_2(cols)
    _relu2_row_masked_kernel[(rows,)](
        inp,
        out,
        ids_flat,
        N=cols,
        stride_in_m=inp.stride(0),
        stride_out_m=out.stride(0),
        HAS_MASK=row_ids is not None,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return out


_FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


@triton.jit
def _fp8_quant_expert_rows_kernel(
    inp,
    s_in0,
    s_in1,
    out,
    s_out0,
    s_out1,
    sc_ptr,
    s_sc0,
    s_sc1,
    s_sc2,
    masked_m,
    n,
    fp8_max,
    GS: tl.constexpr,
    BN: tl.constexpr,
    NS: tl.constexpr,
    UE8M0: tl.constexpr,
):
    eid, tid, hb = tl.program_id(2), tl.program_id(1), tl.program_id(0)
    ntok, step = tl.load(masked_m + eid), tl.num_programs(1)
    NG: tl.constexpr = BN // GS
    offs = hb * BN + tl.arange(0, BN)
    mask = offs < n
    in_base = inp + eid * tl.cast(s_in0, tl.int64) + offs
    out_base = out + eid * tl.cast(s_out0, tl.int64) + offs
    s_in1, s_out1 = tl.cast(s_in1, tl.int64), tl.cast(s_out1, tl.int64)
    num_groups = n // GS
    g_offs = hb * NG + tl.arange(0, NG)
    g_mask = g_offs < num_groups
    sc_col = hb * (NG // 4 if UE8M0 else NG)
    sc_base = sc_ptr + eid * tl.cast(s_sc0, tl.int64) + sc_col * s_sc2
    if UE8M0:
        num_sc_cols = (num_groups + 3) // 4
        sc_offs = tl.arange(0, NG // 4)
        sc_mask = (sc_col + sc_offs) < num_sc_cols
    for t in tl.range(tid, ntok, step, num_stages=NS):
        r = tl.load(in_base + t * s_in1, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(r, 0.0)
        x_2d = tl.reshape((x * x).to(tl.bfloat16).to(tl.float32), (NG, GS))
        amax = tl.maximum(tl.max(tl.abs(x_2d), axis=1), 1e-10)
        if UE8M0:
            bits = (amax * tl.div_rn(1.0, fp8_max)).to(tl.int32, bitcast=True)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            mul = ((254 - exp) << 23).to(tl.float32, bitcast=True)
            exp = tl.where(g_mask, exp, 0)
        else:
            b = (tl.div_rn(fp8_max, amax).to(tl.int32, bitcast=True) >> 23) << 23
            mul = b.to(tl.float32, bitcast=True)
        q = tl.reshape(
            tl.clamp(x_2d * tl.reshape(mul, (NG, 1)), -fp8_max, fp8_max), (BN,)
        )
        tl.store(out_base + t * s_out1, q.to(out.dtype.element_ty), mask=mask)
        sc_row = sc_base + t * s_sc1
        if UE8M0:
            w = tl.reshape(exp, (NG // 4, 4)) << (tl.arange(0, 4)[None, :] * 8)
            tl.store(sc_row + sc_offs * s_sc2, tl.sum(w, axis=1), mask=sc_mask)
        else:
            tl.store(
                sc_row + tl.arange(0, NG) * s_sc2, tl.div_rn(1.0, mul), mask=g_mask
            )


def relu2_masked_post_quant(x, *, masked_m, group_size, scale_tma_aligned, scale_ue8m0):
    from sglang.kernels.ops.quantization import fp8_kernel as _fk

    assert x.ndim == 3 and x.is_contiguous() and x.shape[2] % group_size == 0
    ne, m, n = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    mk_kw = {"group_size": group_size, "column_major_scales": scale_tma_aligned}
    mk_kw |= {"scale_tma_aligned": scale_tma_aligned, "scale_ue8m0": scale_ue8m0}
    out_sc = _fk.create_per_token_group_quant_fp8_output_scale(
        x_shape=x.shape, device=x.device, **mk_kw
    )
    if m == 0 or ne == 0:
        return out, out_sc
    if scale_ue8m0:
        # Packed UE8M0 stores 4 group exponents per int32; keep gpb a multiple
        # of 4 and zero-pad trailing out-of-range group exponents in the kernel.
        gpb = max(4, 512 // group_size)
    else:
        gpb = max(1, 512 // group_size)
        while gpb > 1 and (n // group_size) % gpb:
            gpb //= 2
    bn = group_size * gpb
    bpe = min(triton.cdiv(m, 8), 1024) if ne == 1 else (64 if ne < 4 else 32)
    args = (x, *x.stride()[:2], out, *out.stride()[:2], out_sc, *out_sc.stride())
    kargs = (*args, masked_m, n, _FP8_E4M3_MAX, group_size, bn, 2, scale_ue8m0)
    grid = (triton.cdiv(n, bn), min(bpe, m), ne)
    _fp8_quant_expert_rows_kernel[grid](*kargs, num_warps=4)
    return out, out_sc


@triton.jit
def _relu2_contig_post_quant_kernel(
    inp,
    s_in0,
    out,
    s_out0,
    sc_ptr,
    s_sc0,
    s_sc1,
    m_indices,
    n,
    fp8_max,
    GS: tl.constexpr,
    BN: tl.constexpr,
    UE8M0: tl.constexpr,
    HAS_M_INDICES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    if HAS_M_INDICES:
        if tl.load(m_indices + row) < 0:
            return
    NG: tl.constexpr = BN // GS
    offs = hb * BN + tl.arange(0, BN)
    mask = offs < n
    r = tl.load(inp + row * tl.cast(s_in0, tl.int64) + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    x = tl.maximum(r, 0.0)
    x_2d = tl.reshape((x * x).to(tl.bfloat16).to(tl.float32), (NG, GS))
    amax = tl.maximum(tl.max(tl.abs(x_2d), axis=1), 1e-10)
    num_groups = n // GS
    g_offs = hb * NG + tl.arange(0, NG)
    g_mask = g_offs < num_groups
    if UE8M0:
        bits = (amax * tl.div_rn(1.0, fp8_max)).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        mul = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        exp = tl.where(g_mask, exp, 0)
    else:
        scale = tl.div_rn(amax, fp8_max)
        mul = tl.div_rn(1.0, scale)
    q = tl.reshape(tl.clamp(x_2d * tl.reshape(mul, (NG, 1)), -fp8_max, fp8_max), (BN,))
    tl.store(
        out + row * tl.cast(s_out0, tl.int64) + offs,
        q.to(out.dtype.element_ty),
        mask=mask,
    )
    sc_col = hb * (NG // 4 if UE8M0 else NG)
    s_sc1_i64 = tl.cast(s_sc1, tl.int64)
    sc_row = sc_ptr + row * tl.cast(s_sc0, tl.int64) + sc_col * s_sc1_i64
    if UE8M0:
        num_sc_cols = (num_groups + 3) // 4
        sc_offs = tl.arange(0, NG // 4)
        sc_mask = (sc_col + sc_offs) < num_sc_cols
        w = tl.reshape(exp, (NG // 4, 4)) << (tl.arange(0, 4)[None, :] * 8)
        tl.store(sc_row + sc_offs * s_sc1_i64, tl.sum(w, axis=1), mask=sc_mask)
    else:
        tl.store(sc_row + tl.arange(0, NG) * s_sc1_i64, scale, mask=g_mask)


def relu2_contig_post_quant(
    x: torch.Tensor,
    *,
    m_indices: Optional[torch.Tensor] = None,
    group_size: int,
    scale_tma_aligned: bool,
    scale_ue8m0: bool,
):
    from sglang.kernels.ops.quantization import fp8_kernel as _fk

    assert x.ndim == 2 and x.is_contiguous() and x.shape[1] % group_size == 0
    m, n = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    mk_kw = {"group_size": group_size, "column_major_scales": scale_tma_aligned}
    mk_kw |= {"scale_tma_aligned": scale_tma_aligned, "scale_ue8m0": scale_ue8m0}
    out_sc = _fk.create_per_token_group_quant_fp8_output_scale(
        x_shape=x.shape, device=x.device, **mk_kw
    )
    if m == 0:
        return out, out_sc
    if scale_ue8m0:
        gpb = max(4, 512 // group_size)
    else:
        gpb = max(1, 512 // group_size)
        while gpb > 1 and (n // group_size) % gpb:
            gpb //= 2
    bn = group_size * gpb
    has_m_indices = m_indices is not None
    m_idx_arg = m_indices if has_m_indices else out_sc
    grid = (m, triton.cdiv(n, bn))
    _relu2_contig_post_quant_kernel[grid](
        x,
        x.stride(0),
        out,
        out.stride(0),
        out_sc,
        out_sc.stride(0),
        out_sc.stride(1),
        m_idx_arg,
        n,
        _FP8_E4M3_MAX,
        group_size,
        bn,
        scale_ue8m0,
        has_m_indices,
        num_warps=4,
    )
    return out, out_sc


@triton.jit
def _expert_rms_norm_inplace_kernel(
    out, ids, scales, eps, H: tl.constexpr, N_EXP: tl.constexpr, BLOCK_H: tl.constexpr
):
    route, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK_H)
    cmask, exp = cols < H, tl.load(ids + route)
    local = (exp >= 0) & (exp < N_EXP)
    mask = cmask & local
    x = tl.load(out + route * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    s = tl.load(scales + exp * H + cols, mask=mask, other=0.0).to(tl.float32)
    # Rounded to bf16 on store before fp32 route weighting in the next kernel.
    tl.store(out + route * H + cols, tl.where(local, x * rstd * s, 0.0), mask=cmask)


@triton.jit
def _weighted_route_sum_kernel(
    inp, weights, out, H: tl.constexpr, TOPK: tl.constexpr, BLOCK_H: tl.constexpr
):
    tok, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK_H)
    cmask, acc = cols < H, tl.zeros((BLOCK_H,), dtype=tl.float32)
    for slot in range(TOPK):
        r = tok * TOPK + slot
        v = tl.load(inp + r * H + cols, mask=cmask, other=0.0).to(tl.float32)
        acc += v * tl.load(weights + r).to(tl.float32)
    tl.store(out + tok * H + cols, acc, mask=cmask)


@triton.jit
def _fused_masked_expert_rmsnorm_weighted_sum_kernel(
    eo,
    ids,
    rw,
    sc,
    out,
    stride_out_m,
    eps,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    N_EXP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK_H)
    cmask, acc = cols < H, tl.zeros((BLOCK_H,), dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        r = tok * TOPK + slot
        exp = tl.load(ids + r)
        if exp >= 0 and exp < N_EXP:
            v = tl.load(eo + r * H + cols, mask=cmask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(v * v, axis=0) / H + eps)
            s = tl.load(sc + exp.to(tl.int64) * H + cols, mask=cmask, other=0.0).to(
                tl.float32
            )
            # Match two-kernel rounding to eo.dtype before route weighting.
            normed = (v * rstd * s).to(eo.dtype.element_ty).to(tl.float32)
            acc += normed * tl.load(rw + r).to(tl.float32)
    tl.store(
        out + tok * stride_out_m + cols,
        acc.to(out.dtype.element_ty),
        mask=cmask,
    )


@triton.jit
def _expert_rmsnorm_weighted_sum_indexed_kernel(
    rows_ptr,
    route_index_ptr,
    local_expert_ids_ptr,
    route_weights_ptr,
    norm_scales_ptr,
    output_ptr,
    eps,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden_size
    accumulator = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for slot in range(top_k):
        route = token * top_k + slot
        row = tl.load(route_index_ptr + route).to(tl.int64)
        local_expert = tl.load(local_expert_ids_ptr + route)
        is_local = (row >= 0) & (local_expert >= 0) & (local_expert < num_local_experts)
        mask = col_mask & is_local
        x = tl.load(rows_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        variance = tl.sum(x * x, axis=0) / hidden_size
        rstd = tl.rsqrt(variance + eps)
        scale = tl.load(
            norm_scales_ptr + local_expert * hidden_size + cols, mask=mask, other=0.0
        ).to(tl.float32)
        normalized = tl.where(is_local, x * rstd * scale, 0.0)
        # Rounded to the rows' dtype, as the two-kernel path stores it before weighting.
        normalized = normalized.to(rows_ptr.dtype.element_ty).to(tl.float32)
        accumulator += normalized * tl.load(route_weights_ptr + route).to(tl.float32)
    tl.store(output_ptr + token * hidden_size + cols, accumulator, mask=col_mask)


def expert_rmsnorm_weighted_sum_indexed(
    rows: torch.Tensor,
    route_index: torch.Tensor,
    local_expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    norm_scales: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Normalize and sum indexed routes; negative row/expert indices are masked."""
    num_tokens, top_k = route_index.shape
    hidden_size = rows.shape[-1]
    if (
        local_expert_ids.shape != route_index.shape
        or route_weights.shape != route_index.shape
    ):
        raise ValueError(
            "Route indices, expert IDs, and weights must have matching shapes"
        )
    if norm_scales.ndim != 2 or norm_scales.shape[1] != hidden_size:
        raise ValueError("Expert norm scales must have the same hidden width as rows")
    if not rows.is_contiguous():
        raise ValueError("Expert-sorted rows must be contiguous")
    output = torch.empty(
        (num_tokens, hidden_size), dtype=rows.dtype, device=rows.device
    )
    if num_tokens == 0:
        return output
    block_h = triton.next_power_of_2(hidden_size)
    _expert_rmsnorm_weighted_sum_indexed_kernel[(num_tokens,)](
        rows,
        route_index.contiguous(),
        local_expert_ids.contiguous(),
        route_weights.contiguous(),
        norm_scales.contiguous(),
        output,
        eps,
        hidden_size=hidden_size,
        top_k=top_k,
        num_local_experts=norm_scales.shape[0],
        BLOCK_H=block_h,
        num_warps=16 if block_h >= 4096 else 8,
    )
    return output


def expert_rmsnorm_weighted_sum(eo, ids, rw, sc, eps: float) -> torch.Tensor:
    nt, topk, h = eo.shape
    assert ids.shape == (nt, topk) == rw.shape and sc.ndim == 2 and sc.shape[1] == h
    assert eo.is_contiguous()
    out = torch.empty((nt, h), dtype=eo.dtype, device=eo.device)
    if nt == 0:
        return out
    bh = triton.next_power_of_2(h)
    nw, ids, sc = 16 if bh >= 4096 else 8, ids.contiguous(), sc.contiguous()
    if _is_sm90:
        _fused_masked_expert_rmsnorm_weighted_sum_kernel[(nt,)](
            eo,
            ids,
            rw.contiguous(),
            sc,
            out,
            out.stride(0),
            eps,
            h,
            topk,
            sc.shape[0],
            bh,
            num_warps=nw,
        )
        return out
    a1 = (eo, ids, sc, eps, h, sc.shape[0], bh)
    _expert_rms_norm_inplace_kernel[(nt * topk,)](*a1, num_warps=nw)
    _weighted_route_sum_kernel[(nt,)](
        eo, rw.contiguous(), out, h, topk, bh, num_warps=nw
    )
    return out


@triton.jit
def _expert_rms_norm_masked_inplace_kernel(
    o, e, sc, w, sm, eps, cap, H: tl.constexpr, A: tl.constexpr, BH: tl.constexpr
):
    tp, tps, exp = tl.program_id(0), tl.num_programs(0), tl.program_id(1)
    prev = tl.load(e + exp - 1, mask=exp > 0, other=0).to(tl.int32)
    row0 = tl.cdiv(prev, A) * A
    ntok = tl.maximum(0, tl.minimum(tl.load(e + exp).to(tl.int32) - row0, cap))
    row0, sm, cols = row0.to(tl.int64), tl.cast(sm, tl.int64), tl.arange(0, BH)
    mask, base = cols < H, o + row0 * sm
    s = tl.load(sc + exp * H + cols, mask=mask, other=0.0).to(tl.float32)
    for tok in tl.range(tp, ntok, tps):
        offs = base + tok * sm + cols
        v = tl.load(offs, mask=mask, other=0.0).to(tl.float32)
        n = (v * tl.rsqrt(tl.sum(v * v, axis=0) / H + eps) * s).to(tl.bfloat16)
        rw = tl.load(w + row0 + tok).to(tl.float32)
        tl.store(offs, n.to(tl.float32) * rw, mask=mask)


def expert_rmsnorm_masked_inplace(
    eo, ee, sc, eps, *, alignment, token_programs, route_weights
):
    cap, h, ne, rw = *eo.shape, ee.shape[0], route_weights
    assert eo.dtype == torch.bfloat16 and eo.is_contiguous()
    if alignment < 1 or ee.ndim != 1 or not ee.is_contiguous():
        raise ValueError("expert ends must be contiguous; alignment must be >= 1")
    assert sc.shape == (ne, h) and sc.dtype == torch.float32 and sc.is_contiguous()
    assert rw.shape == (cap,) and rw.dtype == torch.float32 and rw.is_contiguous()
    if cap == 0:
        return eo
    bh, nw = triton.next_power_of_2(h), 16 if h > 2048 else 8
    a2 = (eo, ee, sc, rw, eo.stride(0), eps, cap, h, alignment, bh)
    _expert_rms_norm_masked_inplace_kernel[(token_programs, ne)](*a2, num_warps=nw)
    return eo


@triton.jit
def silu_mul_dynamic_scale_triton_kernel_for_cutlass_moe(
    input_ptr,
    scale_ptr,
    num_tokens_tensor_ptr,
    intermediate_size,
    fp8_max,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    HAS_SWIGLU_LIMIT: tl.constexpr = False,
):
    num_tokens = tl.load(num_tokens_tensor_ptr)
    numel = num_tokens * intermediate_size
    gate_ptr = input_ptr
    up_ptr = input_ptr + intermediate_size

    start_idx = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    absmax = 0.0

    for id in tl.range(start_idx, numel, step, num_stages=NUM_STAGES):
        ids = id + tl.arange(0, BLOCK_SIZE)
        token_ids = ids // intermediate_size
        mask = ids < numel

        offs = ids + token_ids * intermediate_size
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SWIGLU_LIMIT:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        gate_up = gate / (1 + tl.exp(-gate)) * up
        absmax = tl.maximum(absmax, tl.max(tl.abs(gate_up)))

    absmax = tl.maximum(absmax, 1e-10)
    tl.atomic_max(scale_ptr, absmax / fp8_max)


def silu_mul_dynamic_tensorwise_quant_for_cutlass_moe(
    input: torch.Tensor,
    output: torch.Tensor,
    scale: torch.Tensor,
    num_tokens_tensor: torch.Tensor,
    expected_num_tokens: int,
    intermediate_size: int,
    swiglu_limit: Optional[float] = None,
):
    grid, block_dim = _get_launch_config_1d(
        input.device, expected_num_tokens * intermediate_size
    )
    scale.zero_()
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    has_limit = swiglu_limit is not None
    limit_val = float(swiglu_limit) if has_limit else 0.0

    silu_mul_dynamic_scale_triton_kernel_for_cutlass_moe[grid](
        input_ptr=input,
        scale_ptr=scale,
        num_tokens_tensor_ptr=num_tokens_tensor,
        intermediate_size=intermediate_size,
        fp8_max=fp8_max,
        BLOCK_SIZE=block_dim,
        NUM_STAGES=3,
        SWIGLU_LIMIT=limit_val,
        HAS_SWIGLU_LIMIT=has_limit,
    )
    silu_mul_static_tensorwise_quant_for_cutlass_moe(
        input,
        output,
        scale,
        num_tokens_tensor,
        expected_num_tokens,
        intermediate_size,
        swiglu_limit=swiglu_limit,
    )


@triton.jit
def silu_mul_static_tensorwise_quant_triton_kernel_for_cutlass_moe(
    input_ptr,
    output_ptr,
    scale_ptr,
    num_tokens_tensor_ptr,
    intermediate_size,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    HAS_SWIGLU_LIMIT: tl.constexpr = False,
):
    OutDtype = output_ptr.dtype.element_ty

    num_tokens = tl.load(num_tokens_tensor_ptr)
    numel = num_tokens * intermediate_size
    gate_ptr = input_ptr
    up_ptr = input_ptr + intermediate_size
    scale = 1.0 / tl.load(scale_ptr)

    start_idx = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE

    for id in tl.range(start_idx, numel, step, num_stages=NUM_STAGES):
        ids = id + tl.arange(0, BLOCK_SIZE)
        token_ids = ids // intermediate_size
        mask = ids < numel

        offs = ids + token_ids * intermediate_size
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SWIGLU_LIMIT:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        output = gate / (1 + tl.exp(-gate)) * up * scale
        tl.store(output_ptr + ids, output.to(OutDtype), mask=mask)


def silu_mul_static_tensorwise_quant_for_cutlass_moe(
    input: torch.Tensor,
    output: torch.Tensor,
    scale: torch.Tensor,
    num_tokens_tensor: torch.Tensor,
    expected_num_tokens: int,
    intermediate_size: int,
    swiglu_limit: Optional[float] = None,
):
    grid, block_dim = _get_launch_config_1d(
        input.device, expected_num_tokens * intermediate_size
    )
    has_limit = swiglu_limit is not None
    limit_val = float(swiglu_limit) if has_limit else 0.0

    silu_mul_static_tensorwise_quant_triton_kernel_for_cutlass_moe[grid](
        input_ptr=input,
        output_ptr=output,
        scale_ptr=scale,
        num_tokens_tensor_ptr=num_tokens_tensor,
        intermediate_size=intermediate_size,
        BLOCK_SIZE=block_dim,
        NUM_STAGES=3,
        SWIGLU_LIMIT=limit_val,
        HAS_SWIGLU_LIMIT=has_limit,
    )


@triton.jit
def post_reorder_triton_kernel_for_cutlass_moe(
    down_output_ptr,
    output_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
    routed_scaling_factor: float,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    OutDtype = output_ptr.dtype.element_ty

    offset = BLOCK_SIZE * tl.program_id(1) + tl.arange(0, BLOCK_SIZE)
    mask = offset < hidden_size

    down_output_ptr_offs = down_output_ptr + offset
    output_ptr_offs = output_ptr + offset

    start_src_idx = tl.program_id(0)
    step = tl.num_programs(0)

    for src_idx_int32 in tl.range(
        start_src_idx, num_tokens, step, num_stages=NUM_STAGES
    ):
        src_idx = src_idx_int32.to(tl.int64)
        token_src2dst_ptr = src2dst_ptr + src_idx * topk
        token_topk_ids_ptr = topk_ids_ptr + src_idx * topk
        token_topk_weights_ptr = topk_weights_ptr + src_idx * topk

        sum_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for idx in range(topk):
            expert_id = tl.load(token_topk_ids_ptr + idx)
            if (expert_id >= 0) & (expert_id < num_local_experts):
                dst_idx_int32 = tl.load(token_src2dst_ptr + idx)
                dst_idx = dst_idx_int32.to(tl.int64)
                weight_scale = tl.load(token_topk_weights_ptr + idx).to(tl.float32)
                load_ptr_offs = down_output_ptr_offs + dst_idx * hidden_size
                in_data = tl.load(load_ptr_offs, mask=mask).to(tl.float32)
                sum_vec += in_data * weight_scale
        sum_vec *= routed_scaling_factor
        store_ptr_offs = output_ptr_offs + src_idx * hidden_size
        tl.store(store_ptr_offs, sum_vec.to(OutDtype), mask=mask)


def post_reorder_for_cutlass_moe(
    down_output,
    output,
    src2dst,
    topk_ids,
    topk_weights,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
    routed_scaling_factor: float,
):
    grid, block_dim = _get_launch_config_2d(down_output.device, num_tokens, hidden_size)

    post_reorder_triton_kernel_for_cutlass_moe[grid](
        down_output_ptr=down_output,
        output_ptr=output,
        src2dst_ptr=src2dst,
        topk_ids_ptr=topk_ids,
        topk_weights_ptr=topk_weights,
        num_local_experts=num_local_experts,
        topk=topk,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        routed_scaling_factor=routed_scaling_factor,
        BLOCK_SIZE=block_dim,
        NUM_STAGES=3,
    )


def _check_out_buffer(tensor, shape, device, name: str) -> None:
    if (
        tuple(tensor.shape) != tuple(shape)
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {tuple(shape)} on {device}; got "
            f"{tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
        )


@lru_cache(maxsize=None)
def _cached_max_num_blocks(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return props.multi_processor_count * props.max_threads_per_multi_processor // 1024


@triton.jit
def post_reorder_deepgemm_triton_kernel(
    down_output_ptr,
    lora_delta_ptr,
    output_ptr,
    src2dst_ptr,
    topk_weights_ptr,
    hidden_size,
    routed_scaling_factor: float,
    TOPK: tl.constexpr,
    HAS_LORA_DELTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Sum weight * (base + delta) over valid pairs, then apply routed scaling.
    Delta is unweighted and indexed by [token, top-k, hidden].
    """
    OutDtype = output_ptr.dtype.element_ty

    src_idx = tl.program_id(0).to(tl.int64)
    offset = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    mask = offset < hidden_size

    token_src2dst_ptr = src2dst_ptr + src_idx * TOPK
    token_topk_weights_ptr = topk_weights_ptr + src_idx * TOPK

    sum_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for idx in tl.static_range(TOPK):
        dst_idx = tl.load(token_src2dst_ptr + idx).to(tl.int64)
        if dst_idx >= 0:
            weight_scale = tl.load(token_topk_weights_ptr + idx).to(tl.float32)
            in_data = tl.load(
                down_output_ptr + dst_idx * hidden_size + offset,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_LORA_DELTA:
                slot_idx = src_idx * TOPK + idx
                in_data += tl.load(
                    lora_delta_ptr + slot_idx * hidden_size + offset,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            sum_vec += in_data * weight_scale
    sum_vec *= routed_scaling_factor
    tl.store(
        output_ptr + src_idx * hidden_size + offset,
        sum_vec.to(OutDtype),
        mask=mask,
    )


def post_reorder_deepgemm(
    down_output,
    output,
    src2dst,
    topk_ids,
    topk_weights,
    topk,
    num_tokens,
    hidden_size,
    routed_scaling_factor: float,
    lora_delta=None,
):
    if lora_delta is not None:
        _check_out_buffer(
            lora_delta,
            (num_tokens, topk, hidden_size),
            down_output.device,
            "lora_delta",
        )
    if num_tokens == 0:
        return
    block_dim = (
        512
        if hidden_size <= 512
        or num_tokens * triton.cdiv(hidden_size, 512)
        <= _cached_max_num_blocks(down_output.device)
        else 1024
    )
    grid = (num_tokens, triton.cdiv(hidden_size, block_dim))
    post_reorder_deepgemm_triton_kernel[grid](
        down_output,
        down_output if lora_delta is None else lora_delta,
        output,
        src2dst,
        topk_weights,
        hidden_size,
        float(routed_scaling_factor),
        TOPK=topk,
        HAS_LORA_DELTA=lora_delta is not None,
        BLOCK_SIZE=block_dim,
        num_warps=4,
        num_stages=2,
    )


@triton.jit
def _fwd_kernel_ep_scatter_1(
    num_recv_tokens_per_expert,
    num_valid_tokens_per_expert,
    expert_start_loc,
    m_indices,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
    TAIL_SPLITS: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    if TAIL_SPLITS == 1:
        cur_expert = pid
        first = 0
        stride = BLOCK_E
    else:
        # Compact EP assigns all unused graph capacity to the last expert.
        cur_expert = tl.minimum(pid, num_experts - 1)
        first = (pid - cur_expert) * BLOCK_E
        stride = tl.where(cur_expert == num_experts - 1, TAIL_SPLITS, 1) * BLOCK_E

    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    tokens_per_expert = tl.load(
        num_recv_tokens_per_expert + offset_cumsum,
        mask=offset_cumsum < num_experts,
        other=0,
    )
    # Compute the prefix locally instead of reading back a cross-warp store.
    cur_expert_start = tl.sum(
        tl.where(offset_cumsum < cur_expert, tokens_per_expert, 0), axis=0
    )
    # Only the first CTA per expert publishes the cursor for stage two.
    if TAIL_SPLITS == 1 or pid < num_experts:
        tl.store(expert_start_loc + cur_expert, cur_expert_start)
    cur_expert_padded_token_num = tl.load(num_recv_tokens_per_expert + cur_expert)
    cur_expert_valid_token_num = tl.load(num_valid_tokens_per_expert + cur_expert)

    m_indices_start_ptr = m_indices + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E)

    for start_m in tl.range(first, cur_expert_padded_token_num, stride, num_stages=4):
        offsets = start_m + off_expert
        tl.store(
            m_indices_start_ptr + offsets,
            tl.where(offsets < cur_expert_valid_token_num, cur_expert, -1),
        )


# SAIL-only variant: the runtime needs a forced sync between the cumsum store and
# the per-expert load below, otherwise ``cur_expert_start`` reads stale data.
# Duplicated instead of constexpr-gated so the kernel above stays byte-identical.
@triton.jit
def _fwd_kernel_ep_scatter_1_sail(
    num_recv_tokens_per_expert,
    num_valid_tokens_per_expert,
    expert_start_loc,
    m_indices,
    num_experts: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
):
    cur_expert = tl.program_id(0)

    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    tokens_per_expert = tl.load(
        num_recv_tokens_per_expert + offset_cumsum,
        mask=offset_cumsum < num_experts,
        other=0,
    )
    cumsum = tl.cumsum(tokens_per_expert) - tokens_per_expert
    tl.store(expert_start_loc + offset_cumsum, cumsum, mask=offset_cumsum < num_experts)

    tl.debug_barrier()

    cur_expert_start = tl.load(expert_start_loc + cur_expert)
    cur_expert_padded_token_num = tl.load(num_recv_tokens_per_expert + cur_expert)
    cur_expert_valid_token_num = tl.load(num_valid_tokens_per_expert + cur_expert)

    m_indices_start_ptr = m_indices + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E)

    for start_m in tl.range(0, cur_expert_padded_token_num, BLOCK_E, num_stages=4):
        offsets = start_m + off_expert
        tl.store(
            m_indices_start_ptr + offsets,
            tl.where(offsets < cur_expert_valid_token_num, cur_expert, -1),
        )


@triton.jit
def _fwd_kernel_ep_scatter_2(
    total_token_num,
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_stride1,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    recv_topk,
    recv_topk_stride0,
    recv_topk_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_tensor_scale_stride1,
    output_index,
    output_index_stride0,
    output_index_stride1,
    expert_start,
    num_experts,
    topk_num: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_SIZE_PAD: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr,
    SCALE_HIDDEN_SIZE_PAD: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    start_token_id = tl.program_id(0)
    grid_num = tl.num_programs(0)

    offset_in = tl.arange(0, HIDDEN_SIZE_PAD)
    mask = offset_in < HIDDEN_SIZE

    index_in_s = tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
    mask_s = index_in_s < SCALE_HIDDEN_SIZE

    for token_id_int32 in range(start_token_id, total_token_num, grid_num):
        token_id = token_id_int32.to(tl.int64)
        to_copy = tl.load(recv_x + token_id * recv_x_stride0 + offset_in, mask=mask)
        if IS_FP8:
            to_copy_s = tl.load(
                recv_x_scale
                + token_id * recv_x_scale_stride0
                + index_in_s * recv_x_scale_stride1,
                mask=mask_s,
            )

        for topk_idx_int32 in tl.range(0, topk_num, 1, num_stages=4):
            topk_index = topk_idx_int32.to(tl.int64)
            global_expert_id = tl.load(
                recv_topk + token_id * recv_topk_stride0 + topk_index
            )
            expert_id = global_expert_id - expert_start
            output_index_ptr = (
                output_index + token_id * output_index_stride0 + topk_index
            )
            valid = (expert_id >= 0) & (expert_id < num_experts)
            # The post-permute path uses this index as the validity sentinel.
            # Initialize non-local/padding lanes in this same kernel.
            tl.store(output_index_ptr, -1)
            if valid:
                # The counter only hands out distinct slots and orders no other
                # memory, so relaxed semantics are enough.
                dest_token_index_int32 = tl.atomic_add(
                    expert_start_loc + expert_id, 1, sem="relaxed"
                )
                dest_token_index = dest_token_index_int32.to(tl.int64)

                tl.store(output_index_ptr, dest_token_index_int32)
                output_tensor_ptr = (
                    output_tensor + dest_token_index * output_tensor_stride0
                )
                tl.store(output_tensor_ptr + offset_in, to_copy, mask=mask)
                if IS_FP8:
                    output_tensor_scale_ptr = (
                        output_tensor_scale
                        + dest_token_index * output_tensor_scale_stride0
                    )
                    tl.store(
                        output_tensor_scale_ptr
                        + index_in_s * output_tensor_scale_stride1,
                        to_copy_s,
                        mask=mask_s,
                    )


@triton.jit
def _fwd_kernel_ep_scatter_2_optimal_sail(
    total_token_num,
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_stride1,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    recv_topk,
    recv_topk_stride0,
    recv_topk_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_tensor_scale_stride1,
    output_index,
    output_index_stride0,
    output_index_stride1,
    with_scale: tl.constexpr,
    topk_num: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr,
    COPY_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
    is_block_wise=False,
):
    token_id_int32 = tl.program_id(0)
    token_id = token_id_int32.to(tl.int64)

    expert_offsets = tl.arange(0, BLOCK_SIZE)
    expert_mask = expert_offsets < topk_num
    expert_loc = tl.load(
        recv_topk + token_id * recv_topk_stride0 + expert_offsets,
        mask=expert_mask,
        other=-1,
    )

    tt_mask = expert_mask & (expert_loc >= 0)
    if tt_mask.sum() == 0:
        return
    dest_token_index_int32 = tl.atomic_add(
        expert_start_loc + expert_loc, 1, mask=tt_mask
    )
    tl.store(
        output_index + token_id * output_index_stride0 + expert_offsets,
        dest_token_index_int32,
        mask=tt_mask,
        eviction_policy="evict_last",
    )
    tl.debug_barrier()
    dest_token_index = tl.load(
        output_index + token_id * output_index_stride0 + expert_offsets, mask=tt_mask
    ).to(tl.int64)

    value_offsets = tl.arange(0, COPY_SIZE)
    for _ in tl.range(0, triton.cdiv(HIDDEN_SIZE, COPY_SIZE), num_stages=num_stages):
        copy_mask = value_offsets < HIDDEN_SIZE
        to_copy = tl.load(
            recv_x + token_id * recv_x_stride0 + value_offsets, mask=copy_mask
        )
        output_offsets = (
            dest_token_index[:, None] * output_tensor_stride0 + value_offsets[None, :]
        )
        to_copy = to_copy[None, :].broadcast_to(BLOCK_SIZE, COPY_SIZE)
        tl.store(
            output_tensor + output_offsets,
            to_copy,
            mask=(copy_mask[None, :] & tt_mask[:, None]),
        )
        value_offsets += COPY_SIZE

    if with_scale:
        if is_block_wise:
            scale_offsets = tl.arange(0, COPY_SIZE)
            for _ in tl.range(
                0,
                triton.cdiv(SCALE_HIDDEN_SIZE, COPY_SIZE),
            ):
                copy_mask = scale_offsets < SCALE_HIDDEN_SIZE
                to_copy_scale = tl.load(
                    recv_x_scale
                    + token_id * recv_x_scale_stride0
                    + scale_offsets * recv_x_scale_stride1,
                    mask=copy_mask,
                )
                output_scale_offsets = (
                    dest_token_index[:, None] * output_tensor_scale_stride0
                    + scale_offsets[None, :] * output_tensor_scale_stride1
                )
                to_copy_scale = to_copy_scale[None, :].broadcast_to(
                    BLOCK_SIZE, COPY_SIZE
                )
                tl.store(
                    output_tensor_scale + output_scale_offsets,
                    to_copy_scale,
                    mask=(copy_mask[None, :] & tt_mask[:, None]),
                )
                scale_offsets += COPY_SIZE
        else:
            to_copy_scale = tl.load(recv_x_scale + token_id * recv_x_scale_stride0)
            # to_copy_scale = to_copy_scale[None, :].broadcast_to(BLOCK_SIZE, 1)
            output_scale_offsets = dest_token_index * output_tensor_scale_stride0
            tl.store(
                output_tensor_scale + output_scale_offsets, to_copy_scale, mask=tt_mask
            )


# copy from https://github.com/ModelTC/lightllm/blob/main/lightllm/common/fused_moe/deepep_scatter_gather.py
@torch.no_grad()
def ep_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    num_valid_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    scale_ue8m0: bool = False,
    quant_block_size: int = 128,
    expert_alignment: int = 128,
    expert_start: int = 0,
    tail_splits: int = 1,
):
    # tl.arange needs pow2, and the kernel's unmasked stores need BLOCK_E to
    # divide the expert_alignment-padded segments; lowbit satisfies both.
    BLOCK_E = expert_alignment & -expert_alignment
    BLOCK_D = quant_block_size  # block size of quantization
    num_warps = 8
    num_experts = num_recv_tokens_per_expert.shape[0]
    hidden_size = recv_x.shape[1]
    grid = num_experts - 1 + tail_splits

    scale_hidden_size = hidden_size // BLOCK_D
    if scale_ue8m0:
        # ue8m0 scales are packed here (4 scales per int32),
        # hence the effective size of this dimension is divided by 4.
        scale_hidden_size = ceil_div(scale_hidden_size, 4)

    assert m_indices.shape[0] % BLOCK_E == 0

    is_fp8 = recv_x_scale is not None and recv_x.dtype != torch.bfloat16
    if is_fp8:
        assert recv_x_scale.dtype == output_tensor_scale.dtype, (
            f"recv_x_scale.dtype: {recv_x_scale.dtype}, output_tensor_scale.dtype: {output_tensor_scale.dtype}"
        )
        assert (
            recv_x_scale.shape[1] == output_tensor_scale.shape[1] == scale_hidden_size
        )

    _fwd_kernel_ep_scatter_1[(grid,)](
        num_recv_tokens_per_expert,
        num_valid_tokens_per_expert,
        expert_start_loc,
        m_indices,
        num_experts=num_experts,
        num_warps=num_warps,
        BLOCK_E=BLOCK_E,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
        TAIL_SPLITS=tail_splits,
    )

    grid = min(recv_topk.shape[0], 1024 * 8)

    _fwd_kernel_ep_scatter_2[(grid,)](
        recv_topk.shape[0],
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        recv_x_scale.stride(0) if is_fp8 else 0,
        recv_x_scale.stride(1) if is_fp8 else 0,
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale,
        output_tensor_scale.stride(0) if is_fp8 else 0,
        output_tensor_scale.stride(1) if is_fp8 else 0,
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        expert_start,
        num_experts,
        topk_num=recv_topk.shape[1],
        num_warps=num_warps,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size),
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        SCALE_HIDDEN_SIZE_PAD=triton.next_power_of_2(scale_hidden_size),
        IS_FP8=is_fp8,
    )
    return


# copy from https://github.com/ModelTC/lightllm/blob/main/lightllm/common/fused_moe/deepep_scatter_gather.py
@torch.no_grad()
def ep_scatter_sail(
    recv_x: torch.Tensor,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    recv_x_scale: Optional[torch.Tensor],
    output_tensor_scale: Optional[torch.Tensor],
    BLOCK_E: int = 128,  # token num of per expert is aligned to BLOCK_E
    BLOCK_D: int = 128,
    is_block_wise=False,
    num_valid_tokens_per_expert: Optional[torch.Tensor] = None,
):

    num_warps = 8
    num_experts = num_recv_tokens_per_expert.shape[0]
    hidden_size = recv_x.shape[1]
    if recv_x.dtype == torch.int8:
        # current not support int8 blockwise quant, change the BLOCK_D to hidden_size
        BLOCK_D = hidden_size
    # grid = (triton.cdiv(hidden_size, BLOCK_D), num_experts)
    grid = num_experts
    if recv_x_scale is not None and recv_x_scale.dtype == torch.uint16:
        # MXFP4 fused uint16 scale
        scale_hidden_size = recv_x_scale.shape[1]
    else:
        scale_hidden_size = hidden_size // BLOCK_D

    assert m_indices.shape[0] % BLOCK_E == 0

    if num_valid_tokens_per_expert is None:
        num_valid_tokens_per_expert = num_recv_tokens_per_expert

    _fwd_kernel_ep_scatter_1_sail[(grid,)](
        num_recv_tokens_per_expert,
        num_valid_tokens_per_expert,
        expert_start_loc,
        m_indices,
        num_experts=num_experts,
        num_warps=num_warps,
        BLOCK_E=BLOCK_E,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
    )

    grid = lambda meta: (recv_x.shape[0],)
    _fwd_kernel_ep_scatter_2_optimal_sail[grid](
        recv_topk.shape[0],
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        0 if recv_x_scale is None else recv_x_scale.stride(0),
        0 if recv_x_scale is None else recv_x_scale.stride(1),
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale,
        0 if output_tensor_scale is None else output_tensor_scale.stride(0),
        0 if output_tensor_scale is None else output_tensor_scale.stride(1),
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        with_scale=(recv_x_scale is not None),
        topk_num=recv_topk.shape[1],
        HIDDEN_SIZE=hidden_size,
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        BLOCK_SIZE=triton.next_power_of_2(recv_topk.shape[1]),
        COPY_SIZE=512,
        num_stages=3,
        num_warps=8,
        is_block_wise=is_block_wise,
    )

    return


@triton.jit
def _fwd_kernel_ep_scatter_psum_init(
    psum_num_recv_tokens_per_expert,
    expert_start_loc,
    m_indices,
    BLOCK_E: tl.constexpr,
):
    cur_expert = tl.program_id(0)
    cur_end = tl.load(psum_num_recv_tokens_per_expert + cur_expert)
    cur_start = tl.load(
        psum_num_recv_tokens_per_expert + cur_expert - 1,
        mask=cur_expert > 0,
        other=0,
    )
    cur_token_num = cur_end - cur_start
    tl.store(expert_start_loc + cur_expert, cur_start)

    off_expert = tl.arange(0, BLOCK_E)
    for start_m in tl.range(0, cur_token_num, BLOCK_E, num_stages=4):
        # Mask the tail because this expert is packed against the next one.
        idx = cur_start + start_m + off_expert
        tl.store(m_indices + idx, cur_expert, mask=idx < cur_end)


@torch.no_grad()
def ep_scatter_from_psum(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    psum_num_recv_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    scale_ue8m0: bool = False,
    quant_block_size: int = 128,
):
    BLOCK_E = 128
    num_warps = 8
    num_experts = psum_num_recv_tokens_per_expert.shape[0]
    hidden_size = recv_x.shape[1]
    scale_hidden_size = hidden_size // quant_block_size
    if scale_ue8m0:
        scale_hidden_size = ceil_div(scale_hidden_size, 4)

    assert m_indices.shape[0] % BLOCK_E == 0
    is_fp8 = recv_x_scale is not None and recv_x.dtype != torch.bfloat16
    if is_fp8:
        assert recv_x_scale.dtype == output_tensor_scale.dtype
        assert (
            recv_x_scale.shape[1] == output_tensor_scale.shape[1] == scale_hidden_size
        )

    _fwd_kernel_ep_scatter_psum_init[(num_experts,)](
        psum_num_recv_tokens_per_expert,
        expert_start_loc,
        m_indices,
        num_warps=num_warps,
        BLOCK_E=BLOCK_E,
    )

    # The BF16 specialization never dereferences these scale pointers.
    recv_x_scale_arg = recv_x_scale if is_fp8 else recv_x
    output_tensor_scale_arg = output_tensor_scale if is_fp8 else output_tensor

    grid = min(recv_topk.shape[0], 1024 * 8)
    _fwd_kernel_ep_scatter_2[(grid,)](
        recv_topk.shape[0],
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale_arg,
        recv_x_scale.stride(0) if is_fp8 else 0,
        recv_x_scale.stride(1) if is_fp8 else 0,
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale_arg,
        output_tensor_scale.stride(0) if is_fp8 else 0,
        output_tensor_scale.stride(1) if is_fp8 else 0,
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        # DeepEP v2 already rebases recv_topk to local expert IDs.
        0,
        num_experts,
        topk_num=recv_topk.shape[1],
        num_warps=num_warps,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size),
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        SCALE_HIDDEN_SIZE_PAD=triton.next_power_of_2(scale_hidden_size),
        IS_FP8=is_fp8,
    )
    return


@triton.jit
def _fwd_kernel_ep_gather(
    total_token_num,
    input_tensor,
    input_tensor_stride0,
    input_tensor_stride1,
    recv_topk_ids,
    recv_topk_ids_stride0,
    recv_topk_ids_stride1,
    recv_topk_weight,
    recv_topk_weight_stride0,
    recv_topk_weight_stride1,
    input_index,
    input_index_stride0,
    input_index_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    topk_num: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cur_block_int32 = tl.program_id(0)
    cur_block = cur_block_int32.to(tl.int64)

    start_cur_token_int32 = tl.program_id(1)

    grid_num = tl.num_programs(1)

    for cur_token_int32 in range(start_cur_token_int32, total_token_num, grid_num):
        cur_token = cur_token_int32.to(tl.int64)

        off_d = tl.arange(0, BLOCK_D)
        accumulator = tl.zeros([BLOCK_D], dtype=tl.float32)

        for topk_index_int32 in range(0, topk_num):
            topk_index = topk_index_int32.to(tl.int64)

            expert_id = tl.load(
                recv_topk_ids + cur_token * recv_topk_ids_stride0 + topk_index
            )
            if expert_id >= 0:
                source_token_index_int32 = tl.load(
                    input_index + cur_token * input_index_stride0 + topk_index
                )
                source_token_index = source_token_index_int32.to(tl.int64)

                acc_weight = tl.load(
                    recv_topk_weight + cur_token * recv_topk_weight_stride0 + topk_index
                )
                tmp = tl.load(
                    input_tensor
                    + source_token_index * input_tensor_stride0
                    + cur_block * BLOCK_D
                    + off_d
                )
                accumulator += tmp.to(tl.float32) * acc_weight

        tl.store(
            output_tensor
            + cur_token * output_tensor_stride0
            + cur_block * BLOCK_D
            + off_d,
            accumulator.to(output_tensor.dtype.element_ty),
        )


# SAIL-only variant: folds ``routed_scaling_factor`` into the reduction, so the
# caller needs no extra pass over the output. Every other target scales after the
# gather, so the kernel above keeps its upstream signature and body.
@triton.jit
def _fwd_kernel_ep_gather_sail(
    total_token_num,
    input_tensor,
    input_tensor_stride0,
    input_tensor_stride1,
    recv_topk_ids,
    recv_topk_ids_stride0,
    recv_topk_ids_stride1,
    recv_topk_weight,
    recv_topk_weight_stride0,
    recv_topk_weight_stride1,
    input_index,
    input_index_stride0,
    input_index_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    routed_scaling_factor,
    topk_num: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cur_block_int32 = tl.program_id(0)
    cur_block = cur_block_int32.to(tl.int64)

    start_cur_token_int32 = tl.program_id(1)

    grid_num = tl.num_programs(1)

    for cur_token_int32 in range(start_cur_token_int32, total_token_num, grid_num):
        cur_token = cur_token_int32.to(tl.int64)

        off_d = tl.arange(0, BLOCK_D)
        accumulator = tl.zeros([BLOCK_D], dtype=tl.float32)

        for topk_index_int32 in range(0, topk_num):
            topk_index = topk_index_int32.to(tl.int64)

            expert_id = tl.load(
                recv_topk_ids + cur_token * recv_topk_ids_stride0 + topk_index
            )
            if expert_id >= 0:
                source_token_index_int32 = tl.load(
                    input_index + cur_token * input_index_stride0 + topk_index
                )
                source_token_index = source_token_index_int32.to(tl.int64)

                acc_weight = tl.load(
                    recv_topk_weight + cur_token * recv_topk_weight_stride0 + topk_index
                )
                tmp = tl.load(
                    input_tensor
                    + source_token_index * input_tensor_stride0
                    + cur_block * BLOCK_D
                    + off_d
                )
                accumulator += tmp.to(tl.float32) * acc_weight

        tl.store(
            output_tensor
            + cur_token * output_tensor_stride0
            + cur_block * BLOCK_D
            + off_d,
            (accumulator * routed_scaling_factor).to(output_tensor.dtype.element_ty),
        )


@torch.no_grad()
def ep_gather(
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_scaling_factor: float = 1.0,
):
    num_warps = 2
    num_tokens = output_tensor.shape[0]
    hidden_size = input_tensor.shape[1]
    BLOCK_D = 128 if hidden_size % 1024 != 0 else 1024  # block size of quantization

    if _is_sail:
        # SAIL serves models such as gpt-oss whose hidden_size is not a multiple
        # of 128; shrink the tile there instead of requiring the upstream
        # divisibility. Every other platform keeps the original assert.
        while hidden_size % BLOCK_D:
            BLOCK_D = BLOCK_D // 2

    assert hidden_size % BLOCK_D == 0
    grid = (triton.cdiv(hidden_size, BLOCK_D), min(num_tokens, 1024))
    args = (
        num_tokens,
        input_tensor,
        input_tensor.stride(0),
        input_tensor.stride(1),
        recv_topk_ids,
        recv_topk_ids.stride(0),
        recv_topk_ids.stride(1),
        recv_topk_weight,
        recv_topk_weight.stride(0),
        recv_topk_weight.stride(1),
        input_index,
        input_index.stride(0),
        input_index.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
    )
    # The scaling factor is folded into the SAIL kernel only; every other caller
    # keeps the unscaled reduction and applies the factor afterwards.
    if routed_scaling_factor is None or routed_scaling_factor == 1.0:
        _fwd_kernel_ep_gather[grid](
            *args,
            topk_num=recv_topk_ids.shape[1],
            num_warps=num_warps,
            BLOCK_D=BLOCK_D,
        )
    else:
        _fwd_kernel_ep_gather_sail[grid](
            *args,
            routed_scaling_factor=routed_scaling_factor,
            topk_num=recv_topk_ids.shape[1],
            num_warps=num_warps,
            BLOCK_D=BLOCK_D,
        )
    return


# copy from
# https://github.com/deepseek-ai/DeepGEMM/blob/bd2a77552886b98c205af12f8d7d2d61247c4b27/deep_gemm/jit_kernels/utils.py#L58
def get_tma_aligned_size(x: int, element_size: int) -> int:
    """
    Global memory address of TMA must be 16-byte aligned.
    Since we use column-major layout for the LHS scaling tensor,
        the M-axis of the LHS scaling tensor needs to be padded to a multiple of 16 bytes.

    Arguments:
        x: original M-axis shape of the LHS scaling tensor.
        element_size: element size of the LHS scaling tensor.

    Returns:
        M-axis shape of the LHS scaling tensor after padding.
    """
    tma_alignment_bytes = 16
    assert tma_alignment_bytes % element_size == 0
    alignment = tma_alignment_bytes // element_size
    return ceil_div(x, alignment) * alignment


@triton.jit
def _tma_align_input_scale_kernel(
    input_scale_ptr,
    output_ptr,
    m,
    k_div_block_size,
    input_scale_stride_m,
    input_scale_stride_k,
    output_stride_m,
    output_stride_k,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    grid_m = tl.num_programs(0)
    k_offsets = tl.arange(0, BLOCK_SIZE_K)

    for m_base in range(pid_m, m, grid_m):
        input_offset = (
            input_scale_ptr
            + m_base * input_scale_stride_m
            + k_offsets * input_scale_stride_k
        )
        input_data = tl.load(input_offset, mask=k_offsets < k_div_block_size)

        output_offset = (
            output_ptr + k_offsets * output_stride_k + m_base * output_stride_m
        )
        tl.store(output_offset, input_data, mask=k_offsets < k_div_block_size)


# copy from https://github.com/ModelTC/lightllm/blob/main/lightllm/common/quantization/triton_quant/fp8/fp8act_quant_kernel.py
def tma_align_input_scale(input_scale: torch.Tensor):
    assert input_scale.dim() == 2
    m, k_div_block_size = input_scale.shape
    padd_m = get_tma_aligned_size(m, input_scale.element_size())
    output = torch.empty(
        (k_div_block_size, padd_m), dtype=input_scale.dtype, device=input_scale.device
    )

    grid_m = min(m, 8192)
    BLOCK_SIZE_K = triton.next_power_of_2(k_div_block_size)

    _tma_align_input_scale_kernel[(grid_m,)](
        input_scale_ptr=input_scale,
        output_ptr=output,
        m=m,
        k_div_block_size=k_div_block_size,
        input_scale_stride_m=input_scale.stride(0),
        input_scale_stride_k=input_scale.stride(1),
        output_stride_m=output.stride(1),  # Note: these are swapped
        output_stride_k=output.stride(0),  # for column-major
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )
    return output.t()[:m]


@triton.jit
def fused_moe_dispatch_index_triton_kernel(
    topk_ids_ptr,  # flat (num_toks,) int32; global or already-local expert IDs
    src2dst_ptr,
    masked_m_ptr,
    m_max,
    num_toks,
    num_experts,
    expert_start,
    BLOCK_SIZE: tl.constexpr,
    ZERO_INIT: tl.constexpr,
):
    # Each token picks top_k distinct experts, so per-expert count <= num_tokens < m_max;
    # dst = expert*m_max + offset never spills into the next expert's region.
    pid = tl.program_id(0)
    if ZERO_INIT:
        # Zero the cursor in-kernel and barrier before any atomic_add (single-block path).
        e_off = tl.arange(0, BLOCK_SIZE)
        tl.store(
            masked_m_ptr + e_off,
            tl.zeros((BLOCK_SIZE,), dtype=tl.int32),
            mask=e_off < num_experts,
        )
        tl.debug_barrier()
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_toks
    global_expert = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    expert = global_expert - expert_start
    valid = mask & (expert >= 0) & (expert < num_experts)
    # Clamp masked lanes to bin 0 so the masked atomic's pointer stays in-bounds.
    expert_safe = tl.where(valid, expert, 0)
    offset = tl.atomic_add(masked_m_ptr + expert_safe, 1, mask=valid)
    dst = expert_safe * m_max + offset
    # post_reorder checks src2dst, so mark padding/non-local lanes -1 here to
    # prevent uninitialized offsets from adding bogus expert contributions.
    tl.store(src2dst_ptr + offs, tl.where(valid, dst, -1), mask=mask)


def fused_moe_dispatch_index(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    m_max: int,
    expert_start: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_toks = topk_ids.numel()
    src2dst = torch.empty(num_toks, device=topk_ids.device, dtype=torch.int32)
    # masked_m doubles as the atomic cursor and the final per-expert count; must be zeroed before any atomic_add.
    single_block = max(num_toks, num_local_experts) <= 1024
    if single_block:
        BLOCK_SIZE = triton.next_power_of_2(max(num_toks, num_local_experts))
        masked_m = torch.empty(
            num_local_experts, device=topk_ids.device, dtype=torch.int32
        )
        grid = (1,)
    else:
        BLOCK_SIZE = 256
        masked_m = torch.zeros(
            num_local_experts, device=topk_ids.device, dtype=torch.int32
        )
        grid = (triton.cdiv(num_toks, BLOCK_SIZE),)
    fused_moe_dispatch_index_triton_kernel[grid](
        topk_ids.view(-1),
        src2dst,
        masked_m,
        m_max,
        num_toks,
        num_local_experts,
        expert_start,
        BLOCK_SIZE=BLOCK_SIZE,
        ZERO_INIT=single_block,
    )
    return masked_m, src2dst


@triton.jit
def fill_gateup_input_triton_kernel(
    input_ptr,
    scale_ptr,
    gateup_input_ptr,
    gateup_input_scale_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    topk,
    hidden_size,
    scale_size: tl.constexpr,
    m_max,
    scale_row_stride,
    scale_col_stride,
    BLOCK_SIZE: tl.constexpr,
    IS_FP8: tl.constexpr = True,
    SCALE_MN_MAJOR: tl.constexpr = False,
):

    src_idx_int32 = tl.program_id(0)
    src_idx = src_idx_int32.to(tl.int64)
    src2dst_ptr = src2dst_ptr + src_idx * topk
    topk_ids_ptr = topk_ids_ptr + src_idx * topk
    src_ptr = input_ptr + src_idx * hidden_size
    if IS_FP8:
        scale_src_ptr = scale_ptr + src_idx * scale_row_stride
        scale_cols = tl.arange(0, triton.next_power_of_2(scale_size))
        scale_mask = scale_cols < scale_size
        in_scale = tl.load(
            scale_src_ptr + scale_cols * scale_col_stride, mask=scale_mask
        )

    vec = tl.arange(0, BLOCK_SIZE)
    for idx in range(topk):
        dst_idx_int32 = tl.load(src2dst_ptr + idx)
        if dst_idx_int32 >= 0:
            dst_idx = dst_idx_int32.to(tl.int64)
            dst_ptr = gateup_input_ptr + dst_idx * hidden_size
            for start_offset in tl.range(0, hidden_size, BLOCK_SIZE):
                offset = start_offset + vec
                mask = offset < hidden_size
                in_data = tl.load(src_ptr + offset, mask=mask)
                tl.store(dst_ptr + offset, in_data, mask=mask)

            if IS_FP8:
                if SCALE_MN_MAJOR:
                    expert = dst_idx // m_max
                    m = dst_idx % m_max
                    scale_dst_ptr = (
                        gateup_input_scale_ptr + expert * scale_size * m_max + m
                    )
                    tl.store(
                        scale_dst_ptr + scale_cols * m_max, in_scale, mask=scale_mask
                    )
                else:
                    scale_dst_ptr = gateup_input_scale_ptr + dst_idx * scale_size
                    tl.store(scale_dst_ptr + scale_cols, in_scale, mask=scale_mask)


def moe_ep_deepgemm_preprocess(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    hidden_states: torch.Tensor,
    top_k: int,
    block_shape,
    output_dtype: torch.dtype = torch.float8_e4m3fn,
    use_mxfp8: bool = False,
    expert_start: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # For masked grouped GEMM, shape M should be multiple of the block M (current block M: {block_m}) https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/jit_kernels/m_grouped_gemm.py#L165
    m_max = (hidden_states.size(0) // 256 + 1) * 256
    if (
        envs.SGLANG_OPT_DG_MASKED_M_CAP.get()
        and not torch.cuda.is_current_stream_capturing()
    ):
        # (capture guard: decode CUDA-graph capture also routes through this
        # preprocess; the D2H sync is illegal mid-capture, and decode batches
        # are small enough that the uncapped m_max is harmless there.)
        # m_max reserves capacity for ALL rank tokens in EVERY local expert:
        # the [num_local_experts, m_max, *] masked-GEMM intermediates reach
        # 7+ GiB per 32k-token chunk and OOM saturated serving.  The hottest
        # expert only ever holds max(masked_m) rows, so cap the padded
        # capacity there (rounded up to the DeepGEMM block-M).  Costs one
        # probe dispatch-index launch + one D2H sync per MoE layer;
        # correctness is unconditional (m_cap >= max(masked_m) by
        # construction, and the final src2dst below is built with the same
        # capped stride).
        masked_m_probe, _ = fused_moe_dispatch_index(
            topk_ids, num_local_experts, m_max, expert_start=expert_start
        )
        m_cap = (int(masked_m_probe.max().item()) + 255) // 256 * 256
        m_max = min(m_max, max(m_cap, 256))
    expected_m = (topk_ids.numel() - 1) // num_local_experts + 1

    masked_m, src2dst = fused_moe_dispatch_index(
        topk_ids, num_local_experts, m_max, expert_start=expert_start
    )

    gateup_input = torch.empty(
        (num_local_experts, m_max, hidden_states.size(1)),
        device=hidden_states.device,
        dtype=output_dtype,
    )

    if block_shape is None:
        block_shape = [128, 128]
    assert len(block_shape) == 2
    _, block_k = block_shape
    is_fp8 = output_dtype == torch.float8_e4m3fn
    # Quantize FP8 values with the UE8M0 scale directly. Rounding only the
    # scale afterward can change the represented activation by up to 2x.
    from sglang.srt.layers import deep_gemm_wrapper

    if is_fp8 and (use_mxfp8 or deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0):
        from sglang.kernels.ops.moe.minimax_quant_ue8m0 import (
            per_token_quant_fp8_ue8m0_scatter,
        )

        num_groups = hidden_states.size(1) // block_k
        gateup_input_scale = torch.empty(
            (gateup_input.size(0), ceil_div(num_groups, 4), m_max),
            device=hidden_states.device,
            dtype=torch.int32,
        )
        per_token_quant_fp8_ue8m0_scatter(
            hidden_states,
            gateup_input,
            gateup_input_scale,
            src2dst,
            topk_ids,
            top_k,
            m_max,
            group_size=block_k,
        )
        gateup_input_scale = gateup_input_scale.transpose(1, 2)
    else:
        if is_fp8:
            hidden_states, scale = per_token_group_quant_fp8(hidden_states, block_k)
            scale_dim = scale.size(1)
            gateup_input_scale = torch.empty(
                (gateup_input.size(0), gateup_input.size(1), scale_dim),
                device=hidden_states.device,
                dtype=scale.dtype,
            )
            scale_strides = scale.stride()
        else:
            scale = None
            gateup_input_scale = None
            scale_dim = 0
            scale_strides = (0, 0)

        fill_gateup_input_triton_kernel[(hidden_states.shape[0],)](
            hidden_states,
            scale,
            gateup_input,
            gateup_input_scale,
            src2dst,
            topk_ids,
            top_k,
            hidden_states.size(1),
            scale_dim,
            m_max,
            scale_strides[0],
            scale_strides[1],
            BLOCK_SIZE=1024,
            IS_FP8=is_fp8,
            SCALE_MN_MAJOR=False,
        )

    return (
        masked_m,
        expected_m,
        src2dst,
        gateup_input,
        gateup_input_scale,
    )


@triton.jit
def compute_identity_kernel(
    top_k,
    hidden_states_ptr,
    expert_scales_ptr,
    output_ptr,
    blocks_per_token,
    hidden_stride_token,
    scales_stride,
    output_stride_token,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    token = (pid // blocks_per_token).to(tl.int64)
    block = (pid % blocks_per_token).to(tl.int64)
    cols = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    h = tl.load(hidden_states_ptr + token * hidden_stride_token + cols)

    result = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in range(top_k):
        scale = tl.load(expert_scales_ptr + token * scales_stride + i)
        result += h * scale

    tl.store(output_ptr + token * output_stride_token + cols, result)


def zero_experts_compute_triton(
    expert_indices, expert_scales, num_experts, zero_expert_type, hidden_states
):
    if zero_expert_type != "identity":
        raise ValueError(f"Unsupported zero_expert_type: {zero_expert_type!r}")
    if hidden_states.ndim != 2 or expert_indices.ndim != 2 or expert_scales.ndim != 2:
        raise ValueError("hidden_states, expert_indices and expert_scales must be 2D")
    if not (hidden_states.device == expert_indices.device == expert_scales.device):
        raise ValueError(
            "hidden_states, expert_indices and expert_scales must be on the same device"
        )
    if expert_indices.shape != expert_scales.shape:
        raise ValueError("expert_indices and expert_scales must have the same shape")

    num_tokens, hidden_dim = hidden_states.shape
    if expert_indices.size(0) != num_tokens:
        raise ValueError(
            "hidden_states and routing inputs must have the same token count"
        )

    block_size = 256
    if hidden_dim % block_size != 0:
        raise ValueError(
            f"hidden_dim must be a multiple of {block_size}, got {hidden_dim}"
        )
    if hidden_states.stride(-1) != 1:
        raise ValueError("hidden_states must have stride 1 in the last dimension")

    zero_expert_mask = expert_indices >= num_experts
    zero_expert_scales = expert_scales.clone(memory_format=torch.contiguous_format)
    zero_expert_scales[~zero_expert_mask] = 0.0

    # Keep a valid routed-expert id for MoE kernels that do not accept negative
    # ids. The zero scale below still removes the routed-expert contribution.
    expert_indices[zero_expert_mask] = 0
    expert_scales[zero_expert_mask] = 0.0

    output = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)
    if output.numel() == 0:
        return output

    blocks_per_token = hidden_dim // block_size
    grid = (num_tokens * blocks_per_token,)
    compute_identity_kernel[grid](
        expert_indices.size(-1),
        hidden_states,
        zero_expert_scales,
        output,
        blocks_per_token,
        hidden_states.stride(0),
        zero_expert_scales.stride(0),
        output.stride(0),
        BLOCK_SIZE=block_size,
    )

    return output


@triton.jit
def compute_problem_sizes_w4a8_kernel(
    counts_or_offsets,
    sizes1,
    sizes2,
    offsets_out,
    n,
    k,
    num_experts,
    BLOCK_SIZE: tl.constexpr,
):
    expert = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = expert < num_experts
    first = tl.load(counts_or_offsets + expert, mask=valid, other=0)
    if offsets_out is None:
        count = first
    else:
        end = tl.load(counts_or_offsets + expert + 1, mask=valid, other=0)
        count = end - first
        tl.store(offsets_out + expert, first, mask=valid)
        tl.store(offsets_out + expert + 1, end, mask=expert == num_experts - 1)

    tl.store(sizes1 + expert * 3, 2 * n, mask=valid)
    tl.store(sizes1 + expert * 3 + 1, count, mask=valid)
    tl.store(sizes1 + expert * 3 + 2, k, mask=valid)
    tl.store(sizes2 + expert * 3, k, mask=valid)
    tl.store(sizes2 + expert * 3 + 1, count, mask=valid)
    tl.store(sizes2 + expert * 3 + 2, n, mask=valid)


def compute_problem_sizes_w4a8(
    counts_or_offsets,
    problem_sizes1,
    problem_sizes2,
    n,
    k,
    num_experts,
    *,
    offsets_out=None,
):
    """Use per-expert counts, or copy segment offsets and take their differences."""
    block_size = 256
    compute_problem_sizes_w4a8_kernel[(triton.cdiv(num_experts, block_size),)](
        counts_or_offsets,
        problem_sizes1,
        problem_sizes2,
        offsets_out,
        n,
        k,
        num_experts,
        BLOCK_SIZE=block_size,
    )
    return problem_sizes1, problem_sizes2


def deepep_ll_get_cutlass_w4a8_moe_mm_data(
    masked_m,
    problem_sizes1,
    problem_sizes2,
    num_experts,
    n,
    k,
):
    problem_sizes1, problem_sizes2 = compute_problem_sizes_w4a8(
        masked_m, problem_sizes1, problem_sizes2, n, k, num_experts
    )
    return (
        problem_sizes1.to(torch.int32),
        problem_sizes2.to(torch.int32),
    )


@triton.jit
def _silu_and_mul_post_per_tensor_quant_kernel(
    input_ptr,
    stride_input_expert,
    stride_input_token,
    stride_input_dim,
    output_ptr,
    stride_output_expert,
    stride_output_token,
    stride_output_dim,
    scale_ptr,
    masked_m_ptr,
    inner_dim,
    fp8_max,
    fp8_min,
    BLOCK_N: tl.constexpr,
    NUM_STAGE: tl.constexpr,
):
    """
    Triton kernel: fused SiLU(gate) * up + per-tensor FP8 quantization.

    Shape:
        input:  [E, T_padded, 2*D]  -> gate: [:,:,D], up: [:,:,D]
        output: [E, T_padded, D], dtype=float8_e4m3fn
    """
    expert_id = tl.program_id(2)
    block_id_token = tl.program_id(1)
    block_id_dim = tl.program_id(0)

    num_token_blocks = tl.num_programs(1)

    token_num_cur_expert = tl.load(masked_m_ptr + expert_id)

    scale = 1.0 / tl.load(scale_ptr).to(tl.float32)

    stride_input_expert = tl.cast(stride_input_expert, tl.int32)
    stride_output_expert = tl.cast(stride_output_expert, tl.int32)
    stride_input_token = tl.cast(stride_input_token, tl.int32)
    stride_output_token = tl.cast(stride_output_token, tl.int32)

    offset_d = block_id_dim * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_d = offset_d < inner_dim

    # base pointers for current expert and dim block
    input_base_offs = input_ptr + expert_id * stride_input_expert + offset_d
    output_base_offs = output_ptr + expert_id * stride_output_expert + offset_d

    for token_idx in tl.range(
        block_id_token, token_num_cur_expert, num_token_blocks, num_stages=NUM_STAGE
    ):
        gate_ptr = input_base_offs + token_idx * stride_input_token
        up_ptr = gate_ptr + inner_dim
        gate = tl.load(gate_ptr, mask=mask_d, other=0.0).to(tl.float32)
        up = tl.load(up_ptr, mask=mask_d, other=0.0).to(tl.float32)

        # SiLU: x * sigmoid(x)
        gate = gate / (1 + tl.exp(-gate))
        gate = gate.to(input_ptr.dtype.element_ty)
        gate_up = up * gate

        scaled = gate_up * scale
        output_q = tl.clamp(scaled, fp8_min, fp8_max).to(output_ptr.dtype.element_ty)
        out_ptr = output_base_offs + token_idx * stride_output_token
        tl.store(out_ptr, output_q, mask=mask_d)


def silu_and_mul_masked_post_per_tensor_quant_fwd(
    input: torch.Tensor,
    output: torch.Tensor,
    masked_m: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """
    Fused SiLU + Mul + Per-Tensor Quantization to FP8.

    Args:
        input: [expert_num, token_num_padded, 2 * inner_dim]
        output: [expert_num, token_num_padded, inner_dim], dtype=torch.float8_e4m3fn
        masked_m: [expert_num], actual token count for each expert
        scale: [1] or [expert_num], quantization scale (per-tensor or per-expert)

    Returns:
        output tensor
    """
    assert input.is_contiguous()
    assert output.is_contiguous()
    assert output.dtype == torch.float8_e4m3fn
    assert input.ndim == 3
    assert input.shape[0] == masked_m.shape[0]
    assert input.shape[-1] % 2 == 0
    assert scale.numel() == 1 or scale.shape[0] == input.shape[0]

    expert_num = input.shape[0]
    #  3584
    inner_dim = input.shape[-1] // 2

    BLOCK_N = 256
    BLOCK_M = 64 if expert_num < 4 else 32
    NUM_STAGES = 3
    hidden_dim_split_block_num = triton.cdiv(inner_dim, BLOCK_N)

    grid = (hidden_dim_split_block_num, BLOCK_M, expert_num)
    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    fp8_min = -fp8_max

    _silu_and_mul_post_per_tensor_quant_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        scale,
        masked_m,
        inner_dim,
        fp8_max,
        fp8_min,
        BLOCK_N=BLOCK_N,
        NUM_STAGE=NUM_STAGES,
    )
    return output


@triton.jit
def _requant_row(
    x_ptr,
    x_scale_ptr,
    x_scale_stride0,
    x_scale_stride1,
    output_ptr,
    m,
    k,
    expert,
    row,
    output_scale_val_inv,
    k_offsets,
    scale_g_offsets,
    g_mask,
    HAS_G_TAIL: tl.constexpr,
):
    """Requantize one row; shared by both phases so they write rows identically."""
    row_base = expert.to(tl.int64) * m + row
    x_ptrs = x_ptr + row_base * k + k_offsets
    output_ptrs = output_ptr + row_base * k + k_offsets
    x_scale_ptrs = (
        x_scale_ptr + expert * x_scale_stride0 + row * x_scale_stride1 + scale_g_offsets
    )
    if HAS_G_TAIL:
        hidden = tl.load(x_ptrs, mask=g_mask[:, None], other=0.0)
        group_scale = tl.load(x_scale_ptrs, mask=g_mask, other=0.0)
    else:
        hidden = tl.load(x_ptrs)
        group_scale = tl.load(x_scale_ptrs)
    scaled = hidden.to(tl.float32) * group_scale.to(tl.float32)[:, None]
    scaled = scaled * output_scale_val_inv
    quantized = scaled.to(output_ptr.dtype.element_ty)
    if HAS_G_TAIL:
        tl.store(output_ptrs, quantized, mask=g_mask[:, None])
    else:
        tl.store(output_ptrs, quantized)


@triton.jit
def _fp8_per_token_quant_to_per_tensor_quant_kernel(
    x_ptr,
    x_scale_ptr,
    x_scale_stride0,
    x_scale_stride1,
    x_scale_stride2,
    masked_m_ptr,
    output_scale_ptr,
    output_ptr,
    m,
    k,
    num_experts,
    row_cap,
    K_SCALE_BLOCK_SIZE: tl.constexpr,
    G_BLOCK_SIZE: tl.constexpr,
    HAS_G_TAIL: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
):
    pid_g, pid_m, pid_e = (
        tl.program_id(axis=0),
        tl.program_id(axis=1),
        tl.program_id(axis=2),
    )
    m_grid = tl.num_programs(1)

    output_scale_val_inv = 1.0 / tl.load(output_scale_ptr).to(tl.float32)

    # Tile whole scale groups: one scalar scale load per group.  DeepEP scales
    # are column-major in the last two dims, so element-axis loads would gather.
    g_offsets = pid_g * G_BLOCK_SIZE + tl.arange(0, G_BLOCK_SIZE)
    k_offsets = (
        g_offsets[:, None] * K_SCALE_BLOCK_SIZE
        + tl.arange(0, K_SCALE_BLOCK_SIZE)[None, :]
    )
    g_mask = g_offsets < k // K_SCALE_BLOCK_SIZE
    scale_g_offsets = g_offsets * x_scale_stride2

    # Phase 1: this expert's rows below row_cap, strided over the m-grid.
    last_effective_id = tl.load(masked_m_ptr + pid_e)
    for row in tl.range(pid_m, min(last_effective_id, row_cap), m_grid):
        _requant_row(
            x_ptr,
            x_scale_ptr,
            x_scale_stride0,
            x_scale_stride1,
            output_ptr,
            m,
            k,
            pid_e,
            row,
            output_scale_val_inv,
            k_offsets,
            scale_g_offsets,
            g_mask,
            HAS_G_TAIL,
        )

    # Phase 2: rows above row_cap are shared across the whole launch, so a hot
    # expert cannot serialize; a batch with no overflow pays one reduction here.
    expert_ids = tl.arange(0, EXPERT_BLOCK)
    counts = tl.load(masked_m_ptr + expert_ids, mask=expert_ids < num_experts, other=0)
    overflow = tl.maximum(counts - row_cap, 0)
    total_overflow = tl.sum(overflow)
    if total_overflow == 0:
        return

    # The inclusive prefix sum maps flat index i to (expert, row): the owner is
    # however many experts finish at or before i; zero-overflow experts drop out.
    overflow_before = tl.cumsum(overflow)
    flat_id = pid_e * m_grid + pid_m
    num_programs = m_grid * num_experts
    for i in tl.range(flat_id, total_overflow, num_programs):
        expert = tl.sum((overflow_before <= i).to(tl.int32))
        started = tl.max(tl.where(overflow_before <= i, overflow_before, 0))
        _requant_row(
            x_ptr,
            x_scale_ptr,
            x_scale_stride0,
            x_scale_stride1,
            output_ptr,
            m,
            k,
            expert,
            row_cap + (i - started),
            output_scale_val_inv,
            k_offsets,
            scale_g_offsets,
            g_mask,
            HAS_G_TAIL,
        )


# Tuned in bytes per lane, not elements: warp width differs by vendor, and
# 16 B/lane measured best on both H200 (2048 elems) and MI350X (4096).
# Below _REQUANT_MANY_EXPERTS the grid underfills NVIDIA parts and a half
# tile buys k-block parallelism; that costs MI350X up to 5% there.
_REQUANT_BYTES_PER_LANE = 16
_REQUANT_BYTES_PER_LANE_FEW_EXPERTS = 8
_REQUANT_MANY_EXPERTS = 32
_REQUANT_NUM_WARPS = 4
_REQUANT_DEFAULT_WARP_SIZE = 32
_REQUANT_M_GRID_MAX = 32
_REQUANT_M_GRID_MIN = 4
# Program target on the (m-grid x expert) plane while rows are scarce; measured,
# and deliberately not scaled to core count (8 per core was worse on MI350X).
_REQUANT_TARGET_PROGRAMS = 1024
# Past this many rows per expert the capped-away programs would carry real work.
_REQUANT_ROWS_SATURATED = 64
# Rows past slack * expected_rows go to the shared phase.  2x keeps ordinary
# variation per-expert; measured 4% at even load and removes the skew regression.
_REQUANT_ROW_CAP_SLACK = 2


def _floor_pow2(value: int) -> int:
    return 1 << (max(1, value).bit_length() - 1)


@lru_cache(maxsize=None)
def requant_warp_size(device: torch.device) -> int:
    """Lanes per warp, which sets the tile width the requant launches."""
    return torch.cuda.get_device_properties(device).warp_size


def requant_launch_geometry(
    num_groups: int,
    num_experts: int,
    group_size: int = 128,
    expected_rows: Optional[int] = None,
    warp_size: int = _REQUANT_DEFAULT_WARP_SIZE,
    max_rows: int = 1 << 30,
) -> Tuple[int, int, int]:
    """Pick (groups per program, m-grid, row cap) for the requant.

    All three are launch hints: any values produce the same bytes.  The row
    estimate rounds down to a power of two because ``dispatch_a`` reports
    ``(rows + num_experts) // num_experts``, one high at exact averages.
    ``warp_size`` scales the tile to keep bytes per lane constant.
    """
    # The payload is fp8, so a byte per lane is an element per lane.
    bytes_per_lane = (
        _REQUANT_BYTES_PER_LANE
        if num_experts >= _REQUANT_MANY_EXPERTS
        else _REQUANT_BYTES_PER_LANE_FEW_EXPERTS
    )
    tile_elems = bytes_per_lane * _REQUANT_NUM_WARPS * warp_size
    # Clamp to the payload.  Non-pow2 group counts (40, 48) leave the last tile
    # partly masked, up to 8% behind a narrower tile on MI350X; accepted, since
    # per-width constants only moved the loss.
    g_block = min(_floor_pow2(tile_elems // group_size), _floor_pow2(num_groups))
    if expected_rows is None:
        # Nothing to place a cap against, so leave every row with its own expert.
        return g_block, _REQUANT_M_GRID_MAX, max_rows
    m_grid = min(_REQUANT_M_GRID_MAX, _floor_pow2(expected_rows))
    if expected_rows < _REQUANT_ROWS_SATURATED:
        m_grid = min(
            m_grid, _floor_pow2(_REQUANT_TARGET_PROGRAMS // max(1, num_experts))
        )
    row_cap = min(max_rows, max(1, expected_rows) * _REQUANT_ROW_CAP_SLACK)
    return g_block, max(_REQUANT_M_GRID_MIN, m_grid), row_cap


def fp8_per_token_to_per_tensor_quant_triton(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    masked_m: torch.Tensor,
    output_scale: torch.Tensor,
    output: torch.Tensor,
    expected_rows: Optional[int] = None,
):
    # The 2-D tile indexes within a group via tl.arange, so the group width
    # must be a power of two.
    K_SCALE_BLOCK_SIZE = 128
    assert len(x.shape) == 3 and x.size(2) % K_SCALE_BLOCK_SIZE == 0
    assert x.is_contiguous()
    assert output.shape == x.shape and output.is_contiguous()
    # Addressing flattens (expert, row) by raw strides; a shape mismatch reads
    # out of bounds rather than failing.
    assert masked_m.shape[0] == x.size(0)
    assert x_scale.size(0) == x.size(0) and x_scale.size(1) == x.size(1)
    assert x_scale.size(2) == x.size(2) // K_SCALE_BLOCK_SIZE
    # Under `use_ue8m0` DeepEP returns int32-packed UE8M0 scales; reinterpreting
    # those as fp32 would quantize against garbage.
    assert x_scale.dtype == torch.float32
    assert output_scale.numel() == 1

    num_experts = x.size(0)
    num_groups = x.size(2) // K_SCALE_BLOCK_SIZE
    g_block, m_grid, row_cap = requant_launch_geometry(
        num_groups=num_groups,
        num_experts=num_experts,
        group_size=K_SCALE_BLOCK_SIZE,
        expected_rows=expected_rows,
        warp_size=requant_warp_size(x.device),
        max_rows=x.size(1),
    )
    grid = (triton.cdiv(num_groups, g_block), m_grid, num_experts)
    _fp8_per_token_quant_to_per_tensor_quant_kernel[grid](
        x,
        x_scale,
        *x_scale.stride(),
        masked_m,
        output_scale,
        output,
        x.size(1),
        x.size(2),
        num_experts,
        row_cap,
        K_SCALE_BLOCK_SIZE=K_SCALE_BLOCK_SIZE,
        G_BLOCK_SIZE=g_block,
        HAS_G_TAIL=(num_groups % g_block != 0),
        EXPERT_BLOCK=triton.next_power_of_2(num_experts),
        num_warps=_REQUANT_NUM_WARPS,
    )


# Expanded psum starts each expert at align(psum[e-1]); contiguous psum already
# includes the alignment padding.

_DEEPEP_V2_REPACK_WORKERS_PER_EXPERT = 64


# Scale strides support row-major FP32 and packed column-major UE8M0.
@triton.jit
def _fwd_kernel_expand_to_masked_slab(
    psum_ptr,
    recv_x_ptr,
    recv_x_stride0,
    recv_x_scale_ptr,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    output_tensor_ptr,
    output_tensor_stride0,
    output_tensor_scale_ptr,
    masked_m_ptr,
    overflow_ptr,
    MAX_M: tl.constexpr,
    ALIGN: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    SCALE_HIDDEN: tl.constexpr,
    SCALE_HIDDEN_PAD: tl.constexpr,
    IS_FP8: tl.constexpr,
    CHECK_OVERFLOW: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    # A fixed worker grid makes conservative max_m values graph-safe.
    e = tl.program_id(0)
    worker = tl.program_id(1)
    prev_end = tl.load(psum_ptr + e - 1, mask=e > 0, other=0)
    start = ((prev_end + ALIGN - 1) // ALIGN) * ALIGN
    end = tl.load(psum_ptr + e)
    raw_count = end - start
    count = tl.minimum(raw_count, MAX_M)
    if worker == 0:
        tl.store(masked_m_ptr + e, count)
        if CHECK_OVERFLOW:
            # Graph capture omits this host-visible overflow flag.
            ovf = tl.arange(0, 1)
            tl.store(overflow_ptr + ovf, 1, mask=raw_count > MAX_M)
    off = tl.arange(0, HIDDEN_PAD)
    mask = off < HIDDEN
    off_s = tl.arange(0, SCALE_HIDDEN_PAD)
    mask_s = off_s < SCALE_HIDDEN
    for j in tl.range(worker, count, NUM_WORKERS):
        src = (start + j).to(tl.int64)
        dst = (e * MAX_M + j).to(tl.int64)
        v = tl.load(recv_x_ptr + src * recv_x_stride0 + off, mask=mask)
        tl.store(output_tensor_ptr + dst * output_tensor_stride0 + off, v, mask=mask)
        if IS_FP8:
            vs = tl.load(
                recv_x_scale_ptr
                + src * recv_x_scale_stride0
                + off_s * recv_x_scale_stride1,
                mask=mask_s,
            )
            # Write physical [E, SCALE_HIDDEN, MAX_M] for an mn-major view.
            tl.store(
                output_tensor_scale_ptr + e * SCALE_HIDDEN * MAX_M + off_s * MAX_M + j,
                vs,
                mask=mask_s,
            )


@torch.no_grad()
def expand_to_masked_slab(
    recv_x: torch.Tensor,
    recv_x_scale,
    psum_num_recv_tokens_per_expert: torch.Tensor,
    num_local_experts: int,
    max_m: int,
    expert_alignment: int,
):
    """expanded [total, hidden] -> ([E_local, max_m, hidden], [E_local, max_m, sh] or None, masked_m[E_local])."""
    hidden = recv_x.shape[1]
    is_fp8 = recv_x_scale is not None and recv_x.dtype != torch.bfloat16
    output_tensor = torch.empty(
        (num_local_experts * max_m, hidden), device=recv_x.device, dtype=recv_x.dtype
    )
    masked_m = torch.empty(
        (num_local_experts,), device=recv_x.device, dtype=torch.int32
    )
    check_overflow = not torch.cuda.is_current_stream_capturing()
    # Dummy pointer under capture; CHECK_OVERFLOW compiles out every store to it.
    overflow = (
        torch.zeros((1,), device=recv_x.device, dtype=torch.int32)
        if check_overflow
        else masked_m
    )
    if is_fp8:
        sh = recv_x_scale.shape[1]
        # Store [E, sh, max_m] so the returned transpose is mn-major.
        output_tensor_scale = torch.empty(
            (num_local_experts * sh, max_m),
            device=recv_x.device,
            dtype=recv_x_scale.dtype,
        )
        scale_arg = recv_x_scale
        scale_s0 = recv_x_scale.stride(0)
        scale_s1 = recv_x_scale.stride(1)
    else:
        sh = 1
        output_tensor_scale = None
        scale_arg = recv_x
        scale_s0 = 0
        scale_s1 = 0
    num_workers = min(max_m, _DEEPEP_V2_REPACK_WORKERS_PER_EXPERT)
    _fwd_kernel_expand_to_masked_slab[(num_local_experts, num_workers)](
        psum_num_recv_tokens_per_expert,
        recv_x,
        recv_x.stride(0),
        scale_arg,
        scale_s0,
        scale_s1,
        output_tensor,
        output_tensor.stride(0),
        output_tensor_scale if is_fp8 else scale_arg,
        masked_m,
        overflow,
        MAX_M=max_m,
        ALIGN=expert_alignment,
        HIDDEN=hidden,
        HIDDEN_PAD=triton.next_power_of_2(hidden),
        SCALE_HIDDEN=sh,
        SCALE_HIDDEN_PAD=triton.next_power_of_2(sh),
        IS_FP8=is_fp8,
        CHECK_OVERFLOW=check_overflow,
        NUM_WORKERS=num_workers,
        num_warps=4,
    )
    # Capture relies on max_m covering every source token that could route to
    # one expert; eager also checks the actual counts.
    if check_overflow and int(overflow.item()) != 0:
        raise RuntimeError(
            f"DeepEP v2 masked slab overflow: an expert received more than max_m="
            f"{max_m} tokens; increase "
            f"SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK."
        )
    output_tensor = output_tensor.view(num_local_experts, max_m, hidden)
    if is_fp8:
        output_tensor_scale = output_tensor_scale.view(
            num_local_experts, sh, max_m
        ).transpose(1, 2)
    return output_tensor, output_tensor_scale, masked_m


@triton.jit
def _fwd_kernel_masked_slab_to_expand(
    psum_ptr,
    input_tensor_ptr,
    input_tensor_stride0,
    output_tensor_ptr,
    output_tensor_stride0,
    weight_ptr,
    MAX_M: tl.constexpr,
    ALIGN: tl.constexpr,
    HIDDEN: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    HAS_W: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    e = tl.program_id(0)
    worker = tl.program_id(1)
    prev_end = tl.load(psum_ptr + e - 1, mask=e > 0, other=0)
    start = ((prev_end + ALIGN - 1) // ALIGN) * ALIGN
    end = tl.load(psum_ptr + e)
    count = end - start
    count = tl.minimum(count, MAX_M)
    off = tl.arange(0, HIDDEN_PAD)
    mask = off < HIDDEN
    for j in tl.range(worker, count, NUM_WORKERS):
        src = (e * MAX_M + j).to(tl.int64)
        dst = (start + j).to(tl.int64)
        v = tl.load(input_tensor_ptr + src * input_tensor_stride0 + off, mask=mask)
        if HAS_W:
            w = tl.load(weight_ptr + dst)
            v = (v.to(tl.float32) * w).to(v.dtype)
        tl.store(output_tensor_ptr + dst * output_tensor_stride0 + off, v, mask=mask)


@torch.no_grad()
def masked_slab_to_expand(
    input_tensor: torch.Tensor,
    psum_num_recv_tokens_per_expert: torch.Tensor,
    total_expanded_tokens: int,
    expert_alignment: int,
    topk_weights=None,
):
    """Convert masked-GEMM output to expanded order.

    Only real rows are written; combine ignores uninitialized padding through the
    handle. Optional top-k weights are fused into the copy over real rows only.
    """
    num_local_experts, max_m, hidden = input_tensor.shape
    output_tensor = torch.empty(
        (total_expanded_tokens, hidden),
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    input_tensor2d = input_tensor.view(num_local_experts * max_m, hidden)
    has_w = topk_weights is not None
    if has_w:
        weight_arg = topk_weights.reshape(-1).to(torch.float32).contiguous()
    else:
        weight_arg = input_tensor2d
    num_workers = min(max_m, _DEEPEP_V2_REPACK_WORKERS_PER_EXPERT)
    _fwd_kernel_masked_slab_to_expand[(num_local_experts, num_workers)](
        psum_num_recv_tokens_per_expert,
        input_tensor2d,
        input_tensor2d.stride(0),
        output_tensor,
        output_tensor.stride(0),
        weight_arg,
        MAX_M=max_m,
        ALIGN=expert_alignment,
        HIDDEN=hidden,
        HIDDEN_PAD=triton.next_power_of_2(hidden),
        HAS_W=has_w,
        NUM_WORKERS=num_workers,
        num_warps=4,
    )
    return output_tensor


@triton.jit
def _fwd_kernel_fill_m_indices_from_psum(
    psum_ptr,
    m_indices_ptr,
    total_rows,
    ALIGN: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # psum is DeepEP's inclusive per-expert count: psum[i] = align(psum[i-1]) +
    # count_i (only earlier experts aligned), so both start and seg_end round up.
    # Each expert's whole aligned segment gets its id, padding rows included --
    # combine ignores them, so the junk the GEMM computes there is discarded.
    # Only rows past the last segment keep the wrapper's -1 sentinel; with
    # do_cpu_sync=True there are none, so that fill is pure insurance.
    e = tl.program_id(0)
    prev_end = tl.load(psum_ptr + e - 1, mask=e > 0, other=0)
    start = ((prev_end + ALIGN - 1) // ALIGN) * ALIGN
    end = tl.load(psum_ptr + e)
    seg_end = ((end + ALIGN - 1) // ALIGN) * ALIGN
    count = seg_end - start
    off = tl.arange(0, BLOCK_M)
    for base in tl.range(0, count, BLOCK_M):
        idx = start + base + off
        tl.store(m_indices_ptr + idx, e, mask=(base + off < count) & (idx < total_rows))


@torch.no_grad()
def fill_m_indices_from_psum(
    psum_num_recv_tokens_per_expert: torch.Tensor,
    num_local_experts: int,
    total_rows: int,
    expert_alignment: int,
) -> torch.Tensor:
    """Build contiguous-GEMM `m_indices` from the device psum (deepep_v2
    `do_expand=True` prefill).

    The psum from DeepEP is already the alignment-padded per-expert prefix sum,
    so this only labels rows.
    """
    # do_cpu_sync=True sizes recv_x to align(psum[-1]); the last expert's segment
    # therefore ends exactly at total_rows (no capacity tail to skip).
    assert total_rows % expert_alignment == 0, (
        f"total_rows {total_rows} not a multiple of expert_alignment {expert_alignment}"
    )
    # -1 is DeepGEMM's "empty token" sentinel: uncovered rows are zero-filled and
    # skipped instead of indexing the weight tensor out of bounds.
    m_indices = torch.full(
        (total_rows,),
        -1,
        device=psum_num_recv_tokens_per_expert.device,
        dtype=torch.int32,
    )
    _fwd_kernel_fill_m_indices_from_psum[(num_local_experts,)](
        psum_num_recv_tokens_per_expert,
        m_indices,
        total_rows,
        ALIGN=expert_alignment,
        BLOCK_M=128,
        num_warps=4,
    )
    return m_indices


@torch.no_grad()
def scale_expanded_rows_(
    x: torch.Tensor,
    row_weights: torch.Tensor,
) -> torch.Tensor:
    """In-place `x[r, :] *= row_weights[r]` for a 2D `x`, any strides.

    deepep_v2 `do_expand=True` prefill folds the router weights into the
    down-proj input scale here, because ElasticBuffer.combine ignores
    topk_weights in expand mode. `row_weights` must be a 1-D `[rows]` tensor
    (what DeepEP hands back). `x` must be fp32: a packed UE8M0 scale cannot
    absorb the weight, and a lower-precision `x` would round it.
    """
    assert x.dim() == 2, f"expected 2D x, got {tuple(x.shape)}"
    assert x.dtype == torch.float32, f"expected fp32 x, got {x.dtype}"
    rows, _ = x.shape
    assert row_weights.dim() == 1, (
        f"expected 1-D row_weights, got {row_weights.dim()}-D {tuple(row_weights.shape)}"
    )
    assert row_weights.numel() == rows, (
        f"row_weights has {row_weights.numel()} entries but x has {rows} rows"
    )
    x.mul_(row_weights.unsqueeze(1))
    return x


def _moe_permute_rows(
    inputs: torch.Tensor,
    topk_ids: torch.Tensor,
    src2dst: torch.Tensor,
    outputs: torch.Tensor | None = None,
) -> torch.Tensor:
    output_shape = (topk_ids.nelement(), inputs.size(-1))
    if outputs is None:
        outputs = torch.empty(output_shape, dtype=inputs.dtype, device=inputs.device)

    assert outputs.shape == output_shape
    assert outputs.dtype == inputs.dtype
    assert outputs.device == inputs.device

    deepep_permute_triton_kernel[(inputs.shape[0],)](
        inputs,
        outputs,
        src2dst,
        topk_ids,
        None,
        topk_ids.size(1),
        inputs.size(1),
        BLOCK_SIZE=512,
    )

    return outputs


def moe_permute(
    inputs: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    use_int64_offset: bool = False,
    outputs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.moe.moe_permute_prepare import moe_permute_prepare

    expert_offsets, src2dst = moe_permute_prepare(
        topk_ids=topk_ids,
        num_experts=num_experts,
        use_int64_offset=use_int64_offset,
    )
    outputs = _moe_permute_rows(inputs, topk_ids, src2dst, outputs)

    return outputs, src2dst, expert_offsets


def moe_permute_with_scale(
    inputs: torch.Tensor,
    input_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    use_int64_offset: bool = False,
    outputs: torch.Tensor | None = None,
    scale_outputs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if inputs.size(0) != input_scale.size(0):
        raise ValueError("inputs and input_scale must have the same number of rows")

    outputs, src2dst, expert_offsets = moe_permute(
        inputs=inputs,
        topk_ids=topk_ids,
        num_experts=num_experts,
        use_int64_offset=use_int64_offset,
        outputs=outputs,
    )
    scale_outputs = _moe_permute_rows(input_scale, topk_ids, src2dst, scale_outputs)

    return outputs, scale_outputs, src2dst, expert_offsets


def moe_unpermute(
    inputs: torch.Tensor,
    src2dst: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: float | None = None,
    outputs: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = topk_ids.size(0)
    output_shape = (num_tokens, inputs.size(1))
    if outputs is None:
        outputs = torch.empty(output_shape, dtype=inputs.dtype, device=inputs.device)

    assert outputs.shape == output_shape
    assert outputs.dtype == inputs.dtype
    assert outputs.device == inputs.device

    deepep_post_reorder_triton_kernel[(num_tokens,)](
        inputs,
        outputs,
        src2dst,
        topk_ids,
        topk_weights,
        topk_ids.size(1),
        inputs.size(1),
        1.0 if routed_scaling_factor is None else routed_scaling_factor,
        BLOCK_SIZE=512,
    )

    assert outputs is not None
    return outputs
