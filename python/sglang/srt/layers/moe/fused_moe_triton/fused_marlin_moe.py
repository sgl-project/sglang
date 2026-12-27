from typing import Dict, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.activation.minimax_m3_swiglu import swiglu_oai_split
from sglang.srt.layers import zero_copy_context
from sglang.srt.runtime_context import get_exec, get_platform
from sglang.srt.utils import is_cuda
from sglang.srt.utils.custom_op import register_custom_op

_is_cuda = is_cuda()

if _is_cuda:
    from sgl_kernel import moe_sum_reduce

    from sglang.kernels.ops.activation.activation import (
        gelu_and_mul,
        gelu_tanh_and_mul,
        silu_and_mul,
        silu_and_mul_with_activation_rounding,
    )
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm


# Not the JIT situ_and_mul: tanh as 2 * sigmoid(2x) - 1 is not bit-exact with it.
@triton.jit
def _tl_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _situ_and_mul_kernel(
    x_ptr,  # [M, 2N] gate;up halves (non-interleaved)
    out_ptr,  # [M, N]
    N,
    situ_beta,
    linear_beta,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    base = x_ptr + pid_m * stride_xm
    gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + N + offs, mask=mask, other=0.0).to(tl.float32)
    gate = situ_beta * _tl_tanh(gate / situ_beta) * tl.sigmoid(gate)
    if HAS_LINEAR_BETA:
        up = linear_beta * _tl_tanh(up / linear_beta)
    out = gate * up
    tl.store(
        out_ptr + pid_m * stride_om + offs,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


_DEVICE_SM_COUNT_CACHE: Dict[int, int] = {}


def _get_device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _DEVICE_SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _DEVICE_SM_COUNT_CACHE[idx] = sms
    return sms


def _select_marlin_block_size_m(
    num_tokens: int,
    topk: int,
    local_num_experts: int,
    global_num_experts: int = -1,
) -> int:
    """Select Marlin M-tile size from average tokens per global expert."""
    effective_num_experts = (
        global_num_experts if global_num_experts > 0 else local_num_experts
    )
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * topk / effective_num_experts / block_size_m < 0.9:
            break
    return block_size_m


def _should_skip_inactive_ep(
    *,
    is_cuda_device: bool,
    is_sm90: bool,
    is_mxfp4_marlin: bool,
    expert_map: Optional[torch.Tensor],
    no_combine: bool,
    hidden_dtype: torch.dtype,
    hidden_size: int,
    topk_ids_dtype: torch.dtype,
    local_num_experts: int,
    has_act_order: bool,
) -> bool:
    """Whether SM90 MXFP4 EP Marlin can drop inactive (-1) routes end-to-end.

    Gated to Hopper (SM90) MXFP4 Marlin where the path is benchmarked and
    verified. Under StandardDispatcher EP, topk_ids are already remapped to
    [-1, E-1] before fused_marlin_moe. Skipping -1 routes during alignment
    avoids bucket-0 atomic contention, emits sorted active-only expert_ids
    without -1 blocks, removes the GEMM2 inactive-row zeroing pass, restricts
    SiTU to active routes, and lets moe_topk_sum_masked skip inactive rows on
    reduce.
    """
    return (
        is_cuda_device
        and is_sm90
        and is_mxfp4_marlin
        and expert_map is not None
        and not no_combine
        and hidden_dtype == torch.bfloat16
        and hidden_size % 8 == 0
        and topk_ids_dtype in (torch.int32, torch.int64)
        and local_num_experts <= 1023
        and not has_act_order
    )


@triton.jit
def _situ_and_mul_active_kernel(
    x_ptr,  # [num_routes, 2N] gate;up halves (non-interleaved)
    out_ptr,  # [num_routes, N]
    sorted_token_ids_ptr,  # [max_padded]
    num_tokens_post_pad_ptr,  # [1]
    num_routes,
    N,
    situ_beta,
    linear_beta,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
):
    num_padded = tl.load(num_tokens_post_pad_ptr)
    pid_tile = tl.program_id(0)
    num_tiles = tl.num_programs(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    for idx in range(pid_tile, num_padded, num_tiles):
        route = tl.load(sorted_token_ids_ptr + idx)
        if route < num_routes:
            route_i64 = route.to(tl.int64)
            base = x_ptr + route_i64 * stride_xm
            gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base + N + offs, mask=mask, other=0.0).to(tl.float32)
            gate = situ_beta * _tl_tanh(gate / situ_beta) * tl.sigmoid(gate)
            if HAS_LINEAR_BETA:
                up = linear_beta * _tl_tanh(up / linear_beta)
            out = gate * up
            tl.store(
                out_ptr + route_i64 * stride_om + offs,
                out.to(out_ptr.dtype.element_ty),
                mask=mask,
            )


def situ_and_mul_active(
    output: torch.Tensor,
    x: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    situ_beta: float,
    linear_beta: Optional[float],
) -> None:
    """Active-only SiTU gated activation over aligned EP routes.

    Uses a static persistent grid (CUDA-graph-safe, zero host sync) and
    computes SiTU only for valid route indices in sorted_token_ids[:num_padded].
    """
    num_routes, N2 = x.shape
    N = N2 // 2
    assert output.shape == (num_routes, N)
    if num_routes == 0 or sorted_token_ids.numel() == 0:
        return
    BLOCK_N = 1024
    num_n_blocks = triton.cdiv(N, BLOCK_N)
    sms = _get_device_sm_count(x.device)
    max_tiles = max(1, (sms * 4) // num_n_blocks)
    num_tiles = min(sorted_token_ids.shape[0], max_tiles)
    grid = (num_tiles, num_n_blocks)
    _situ_and_mul_active_kernel[grid](
        x,
        output,
        sorted_token_ids,
        num_tokens_post_padded,
        num_routes,
        N,
        float(situ_beta),
        float(linear_beta) if linear_beta is not None else 0.0,
        x.stride(0),
        output.stride(0),
        BLOCK_N=BLOCK_N,
        HAS_LINEAR_BETA=linear_beta is not None,
    )


def situ_and_mul(
    output: torch.Tensor,
    x: torch.Tensor,
    situ_beta: float,
    linear_beta: Optional[float],
) -> None:
    """SiTU gated activation (Kimi K3), fused into one elementwise kernel:
    out = situ_beta*tanh(gate/situ_beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)
    where x = [gate; up] halves along the last dim.
    """
    M, N2 = x.shape
    N = N2 // 2
    assert output.shape == (M, N)
    BLOCK_N = 1024
    grid = (M, triton.cdiv(N, BLOCK_N))
    _situ_and_mul_kernel[grid](
        x,
        output,
        N,
        float(situ_beta),
        float(linear_beta) if linear_beta is not None else 0.0,
        x.stride(0),
        output.stride(0),
        BLOCK_N=BLOCK_N,
        HAS_LINEAR_BETA=linear_beta is not None,
    )


def get_scalar_type(
    num_bits: int,
    has_zp: bool,
    scales: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
):
    from sgl_kernel.scalar_type import scalar_types

    if (
        not has_zp
        and num_bits == 4
        and scales is not None
        and (scales.dtype == torch.float8_e8m0fnu or global_scale is not None)
    ):
        return scalar_types.float4_e2m1f
    if (
        not has_zp
        and num_bits == 8
        and scales is not None
        and scales.dtype == torch.float8_e8m0fnu
    ):
        return scalar_types.float8_e4m3fn
    if has_zp:
        assert num_bits == 4
        return scalar_types.uint4
    else:
        return scalar_types.uint4b8 if num_bits == 4 else scalar_types.uint8b128


def swiglu_limit_func(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:
    d = input.shape[1] // 2
    if (
        _is_cuda
        and get_platform().is_sm90
        and input.is_cuda
        and input.dtype in (torch.bfloat16, torch.float16)
        and d % 16 == 0
        and input.is_contiguous()
        and output.is_contiguous()
    ):
        silu_and_mul_with_activation_rounding(input, output, clamp_limit=swiglu_limit)
        return
    gate = input[:, :d]
    up = input[:, d:]

    if swiglu_limit > 0:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)

    output.copy_(F.silu(gate) * up)


def _order_entries_within_experts(
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
    num_entries: int,
) -> torch.Tensor:
    num_slots = min(expert_ids.numel() * block_size_m, sorted_token_ids.numel())
    entries = sorted_token_ids[:num_slots].to(torch.int64)
    slots = torch.arange(num_slots, device=entries.device)
    # An expert's blocks are contiguous, so a run of equal block ids is one expert;
    # keying on runs instead of ids also holds when expert ids are not sorted.
    block_runs = torch.cat(
        [
            expert_ids.new_zeros(1, dtype=torch.int64),
            torch.cumsum(expert_ids[1:] != expert_ids[:-1], dim=0),
        ]
    )
    # Entry ids run to num_entries, the padding sentinel; slots past the padded
    # total keep their place after every expert.
    key_stride = num_entries + 1
    keys = torch.where(
        slots < num_tokens_post_padded[0],
        block_runs[slots // block_size_m] * key_stride + entries,
        expert_ids.numel() * key_stride + slots,
    )
    ordered = sorted_token_ids.clone()
    ordered[:num_slots] = entries[torch.argsort(keys, stable=True)].to(
        sorted_token_ids.dtype
    )
    return ordered


def _use_nvfp4_moe_lowm_sm120(hidden_states: torch.Tensor) -> bool:
    """Qwen models on SM120 serving one request: its 2..8 speculative verify tokens."""
    from sglang.srt.layers.quantization.unquant import sm120_qwen_request_rows

    m = hidden_states.shape[0]
    return (
        2 <= m <= min(8, sm120_qwen_request_rows())
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and torch.cuda.get_device_capability(hidden_states.device) == (12, 0)
        and not torch.compiler.is_compiling()
    )


def _fake_fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    w1_global_scale: Optional[torch.Tensor] = None,
    w2_global_scale: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    num_bits: int = 8,
    quant_type_id: Optional[int] = None,
    is_k_full: bool = True,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    clamp_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    activation: str = "silu",
    is_gated: bool = True,
    no_combine: bool = False,
    no_combine_keep_router_weight: bool = True,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    if no_combine:
        return hidden_states.new_empty(
            (hidden_states.shape[0], topk_ids.shape[1], hidden_states.shape[1])
        )
    return torch.empty_like(hidden_states)


@register_custom_op(fake_impl=_fake_fused_marlin_moe)
def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    w1_global_scale: Optional[torch.Tensor] = None,
    w2_global_scale: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    num_bits: int = 8,
    quant_type_id: Optional[int] = None,
    is_k_full: bool = True,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    clamp_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    activation: str = "silu",
    is_gated: bool = True,
    no_combine: bool = False,
    no_combine_keep_router_weight: bool = True,
    apply_router_weight_on_input: bool = False,
    paged_expert_info: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states (torch.Tensor): The input tensor to the MoE layer.
    - w1 (torch.Tensor): The first set of expert weights.
    - w2 (torch.Tensor): The second set of expert weights.
    - w1_scale (torch.Tensor): Scale to be used for w1.
    - w2_scale (torch.Tensor): Scale to be used for w2.
    - gating_output (torch.Tensor): The output of the gating operation
        (before softmax).
    - g_idx1 (Optional[torch.Tensor]): The first set of act_order indices.
    - g_idx2 (Optional[torch.Tensor]): The second set of act_order indices.
    - sort_indices1 (Optional[torch.Tensor]): The first act_order input
        permutation.
    - sort_indices2 (Optional[torch.Tensor]): The second act_order input
        permutation.
    - topk_weights (torch.Tensor): Top-k weights.
    - topk_ids (torch.Tensor): Indices of topk-k elements.
    - w1_zeros (Optional[torch.Tensor]): Optional zero points to be used for w1.
    - w2_zeros (Optional[torch.Tensor]): Optional zero points to be used for w2.
    - quant_type_id (Optional[int]): ScalarType id of the expert weights, e.g.
        ``scalar_types.float8_e4m3fn.id`` for FP8 with float group scales.
        Inferred from num_bits, the zero points and the scales when None.
    - num_bits (int): The number of bits in expert weights quantization.
    - no_combine (bool): Return the router-weighted per-(token, expert) outputs,
        ``[num_tokens, topk, hidden]``, instead of their top-k sum.
    - no_combine_keep_router_weight (bool): With no_combine, False returns the
        rows without router weights, except with apply_router_weight_on_input,
        where each row already carries its weight (as in the Triton MoE).
    - apply_router_weight_on_input (bool): Weight each expert's input by its
        router weight instead of its output, for any top-k. Not supported with
        a w1 bias.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"
    assert not (apply_router_weight_on_input and w1_bias is not None), (
        "Marlin adds the w1 bias before it multiplies GEMM1's rows by the router "
        "weight, so a router weight on the input would also scale the bias"
    )
    assert hidden_states.shape[1] == w1.shape[1] * 16, "Hidden size mismatch w1"
    assert hidden_states.shape[1] == w2.shape[2] // (num_bits // 2), (
        "Hidden size mismatch w2"
    )
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    is_mxfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
    )
    is_nvfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_global_scale is not None
        and w2_global_scale is not None
    )
    is_mxfp8_marlin = (
        num_bits == 8
        and w1_zeros is None
        and w2_zeros is None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
    )
    if is_mxfp4_marlin or is_mxfp8_marlin:
        assert hidden_states.dtype == torch.bfloat16, (
            "MXFP4/MXFP8 Marlin with E8M0 scales is only instantiated for bfloat16 "
            f"activations, got {hidden_states.dtype}"
        )
    elif not is_nvfp4_marlin:
        assert hidden_states.dtype == w1_scale.dtype, (
            f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w1_scale.dtype ({w1_scale.dtype})"
        )
        assert hidden_states.dtype == w2_scale.dtype, (
            f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w2_scale.dtype ({w2_scale.dtype})"
        )
    assert num_bits in [4, 8]

    M, K = hidden_states.shape
    E = w1.shape[0]
    N = w2.shape[1] * 16
    topk = topk_ids.shape[1]
    gemm1_n = 2 * N if is_gated else N

    if M == 0:
        if no_combine:
            return torch.empty(
                (0, topk, K),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        output = zero_copy_context.get_moe_output(hidden_states)
        if output is None:
            output = hidden_states if inplace else torch.empty_like(hidden_states)
        return output

    if (
        is_nvfp4_marlin
        and _use_nvfp4_moe_lowm_sm120(hidden_states)
        and (K, N, topk) == (2048, 512, 8)
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and expert_map is None
        and w1_bias is None
        and w2_bias is None
        and g_idx1 is None
        and g_idx2 is None
        and activation == "silu"
        and is_gated
        and gemm1_alpha is None
        and clamp_limit is None
        and not no_combine
        and routed_scaling_factor in (None, 1.0)
    ):
        from sglang.kernels.ops.moe.nvfp4_moe_lowm_sm120 import nvfp4_moe_lowm_sm120

        output = zero_copy_context.get_moe_output(hidden_states)
        if output is None and inplace:
            output = hidden_states
        return nvfp4_moe_lowm_sm120(
            hidden_states,
            topk_ids,
            topk_weights,
            w1,
            w1_scale,
            w1_global_scale,
            w2,
            w2_scale,
            w2_global_scale,
            out=output,
        )

    is_cuda_device = _is_cuda and hidden_states.is_cuda
    is_sm90 = is_cuda_device and get_platform().is_sm90
    use_global_experts_for_tile = is_sm90 and is_mxfp4_marlin and expert_map is not None

    # M block size selection logic: use global_num_experts under SM90 MXFP4 EP
    # so tile sizing reflects true tokens per expert rather than over-counting by EP.
    block_size_m = _select_marlin_block_size_m(
        M,
        topk,
        E,
        global_num_experts if use_global_experts_for_tile else -1,
    )

    if global_num_experts == -1:
        global_num_experts = E
    # Paged experts, fused host copy: ids past w1's slots are experts in host memory.
    w1_info, w2_info = (
        paged_expert_info.info if paged_expert_info is not None else (None, None)
    )
    host_ids = w1_info["expert_slot"].numel() if w1_info else 0
    if host_ids:
        global_num_experts = max(global_num_experts, E + host_ids)

    deterministic = get_exec().deterministic.enable_deterministic_inference

    has_act_order = g_idx1 is not None or g_idx2 is not None
    # The deterministic alignment path orders all routes within each expert.
    skip_inactive_ep = not deterministic and _should_skip_inactive_ep(
        is_cuda_device=is_cuda_device,
        is_sm90=is_sm90,
        is_mxfp4_marlin=is_mxfp4_marlin,
        expert_map=expert_map,
        no_combine=no_combine,
        hidden_dtype=hidden_states.dtype,
        hidden_size=K,
        topk_ids_dtype=topk_ids.dtype,
        local_num_experts=E,
        has_act_order=has_act_order,
    )

    if skip_inactive_ep:
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            E,
            ignore_invalid_expert=True,
        )
    elif (
        M == 1
        and topk <= 32
        and expert_map is None
        # The JIT kernel is int32-only; torch-native topk emits int64 -- let
        # that (test-only) shape take the generic path instead of casting.
        and topk_ids.dtype == torch.int32
    ):
        # Single-token decode: top-k ids are distinct, so alignment is a
        # single-warp sort instead of the align + count_and_sort kernel pair.
        from sglang.kernels.ops.moe.moe_align_single_token import moe_align_single_token

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_single_token(
            topk_ids, block_size_m, return_inactive_prefix_count=True
        )
    else:
        # Reassigning tokens across M-blocks can change MXFP4 Marlin's
        # BF16 output even with fixed inputs.
        prefer_legacy_small_batch = (
            is_mxfp4_marlin
            and expert_map is None
            and global_num_experts + 1 <= 64
            and topk_ids.numel() < 1024
        )
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            return_inactive_prefix_count=expert_map is None,
            allow_single_cta=not prefer_legacy_small_batch,
        )
        if deterministic:
            # The align kernel fills each expert's blocks in atomic-counter order,
            # and the GEMM's results depend on which entries share a block.
            sorted_token_ids = _order_entries_within_experts(
                sorted_token_ids=sorted_token_ids,
                expert_ids=expert_ids,
                num_tokens_post_padded=num_tokens_post_padded,
                block_size_m=block_size_m,
                num_entries=topk_ids.numel(),
            )

    if workspace is None:
        max_workspace_size = (max(2 * N, K) // 64) * (
            sorted_token_ids.size(0) // block_size_m
        )
        device = hidden_states.device
        sms = _get_device_sm_count(device)
        max_workspace_size = min(max_workspace_size, sms * 4)
        workspace = torch.zeros(
            max_workspace_size, dtype=torch.int, device=device, requires_grad=False
        )

    if quant_type_id is None:
        scalar_type1 = get_scalar_type(
            num_bits, w1_zeros is not None, w1_scale, w1_global_scale
        )
        scalar_type2 = get_scalar_type(
            num_bits, w2_zeros is not None, w2_scale, w2_global_scale
        )
    else:
        from sgl_kernel.scalar_type import ScalarType

        scalar_type1 = scalar_type2 = ScalarType.from_id(quant_type_id)
        assert scalar_type1.size_bits == num_bits, (
            f"quant_type_id {scalar_type1} does not have {num_bits} bits"
        )

    intermediate_cache2 = torch.empty(
        (M * topk_ids.shape[1], N),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache13 = torch.empty(
        (M * topk * max(gemm1_n, K),),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache1 = intermediate_cache13[: M * topk_ids.shape[1] * gemm1_n]
    intermediate_cache1 = intermediate_cache1.view(-1, gemm1_n)
    intermediate_cache3 = intermediate_cache13[: M * topk * K]
    intermediate_cache3 = intermediate_cache3.view(-1, K)

    # Atomic adds land in no fixed order, so deterministic inference reduces without them.
    use_atomic_add = (
        (
            hidden_states.dtype == torch.half
            or torch.cuda.get_device_capability(hidden_states.device)[0] >= 9
        )
        and not (is_mxfp4_marlin or is_mxfp8_marlin)
        and not deterministic
    )

    marlin_is_ep = expert_map is not None and not skip_inactive_ep
    marlin_expert_ids_sorted = skip_inactive_ep or expert_map is None
    marlin_has_inactive_prefix_count = expert_map is None
    marlin_zero_inactive_output = not skip_inactive_ep

    intermediate_cache1 = moe_wna16_marlin_gemm(
        hidden_states,
        intermediate_cache1,
        w1,
        w1_bias,
        w1_scale,
        w1_global_scale,
        w1_zeros,
        g_idx1,
        sort_indices1,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=topk,
        # Weighting GEMM1's output rows equals weighting its input (up to
        # rounding) since there is no w1 bias; with NVFP4 the kernel folds the
        # global scale into the same factor.
        mul_topk_weights=apply_router_weight_on_input,
        is_ep=marlin_is_ep,
        expert_ids_are_sorted=marlin_expert_ids_sorted,
        has_inactive_prefix_count=marlin_has_inactive_prefix_count,
        b_q_type=scalar_type1,
        size_m=M,
        size_n=gemm1_n,
        size_k=K,
        is_k_full=is_k_full,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=True,
        is_zp_float=False,
        paged_expert_info=w1_info,
    )

    if activation == "silu" and is_gated and gemm1_alpha is not None:
        if clamp_limit is None:
            raise ValueError("GPT-OSS Marlin activation requires clamp_limit.")
        swiglu_oai_split(
            intermediate_cache1.view(-1, gemm1_n),
            gemm1_alpha,
            1.0,
            clamp_limit,
            out=intermediate_cache2,
        )
    elif activation == "silu" and is_gated and clamp_limit is not None:
        swiglu_limit_func(
            intermediate_cache2,
            intermediate_cache1.view(-1, gemm1_n),
            clamp_limit,
        )
    elif activation == "silu" and is_gated:
        silu_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    elif activation == "situ" and is_gated:
        if skip_inactive_ep:
            situ_and_mul_active(
                intermediate_cache2,
                intermediate_cache1.view(-1, gemm1_n),
                sorted_token_ids,
                num_tokens_post_padded,
                situ_beta=gemm1_alpha if gemm1_alpha is not None else 4.0,
                linear_beta=clamp_limit,
            )
        else:
            situ_and_mul(
                intermediate_cache2,
                intermediate_cache1.view(-1, gemm1_n),
                situ_beta=gemm1_alpha if gemm1_alpha is not None else 4.0,
                linear_beta=clamp_limit,
            )
    elif activation == "gelu" and is_gated:
        gelu_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    elif activation == "gelu_tanh" and is_gated:
        gelu_tanh_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    elif activation == "silu" and not is_gated:
        intermediate_cache2 = F.silu(intermediate_cache1.view(-1, N))
    elif activation == "relu2" and not is_gated:
        intermediate_cache2 = torch.square(F.relu(intermediate_cache1.view(-1, N)))
    else:
        raise ValueError(f"Unsupported activation: {activation=}, with {is_gated=}")

    # Gate-up is dead; when inactive routes are not skipped, the down GEMM zeros
    # inactive rows in the shared output. Under skip_inactive_ep, inactive routes
    # are skipped during alignment and masked out in moe_topk_sum_masked below.
    intermediate_cache3 = moe_wna16_marlin_gemm(
        intermediate_cache2,
        intermediate_cache3,
        w2,
        w2_bias,
        w2_scale,
        w2_global_scale,
        w2_zeros,
        g_idx2,
        sort_indices2,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=not apply_router_weight_on_input
        and (not no_combine or no_combine_keep_router_weight),
        zero_inactive_output=marlin_zero_inactive_output,
        is_ep=marlin_is_ep,
        expert_ids_are_sorted=marlin_expert_ids_sorted,
        has_inactive_prefix_count=marlin_has_inactive_prefix_count,
        b_q_type=scalar_type2,
        size_m=M * topk,
        size_n=K,
        size_k=N,
        is_k_full=is_k_full,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=True,
        is_zp_float=False,
        paged_expert_info=w2_info,
    ).view(-1, topk, K)

    if no_combine:
        return intermediate_cache3

    output = zero_copy_context.get_moe_output(hidden_states)
    if output is None:
        output = hidden_states if inplace else torch.empty_like(hidden_states)

    if skip_inactive_ep:
        from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum_masked

        moe_topk_sum_masked(intermediate_cache3, topk_ids, output, scale=1.0)
        return output

    if is_mxfp4_marlin:
        # Top-k weights (incl. routed scaling) are already applied above via
        # mul_topk_weights, so this is a plain sum over the topk dim. The JIT
        # vectorized pass (~1.5us at decode shapes) beats sgl_kernel's
        # moe_sum_reduce_kernel_general (~5.7us) and the generic at::native
        # reduce_kernel torch.sum dispatches to (~6.7us).
        if (
            intermediate_cache3.dtype == torch.bfloat16
            and intermediate_cache3.is_contiguous()
            and output.is_contiguous()
            and intermediate_cache3.shape[-1] % 8 == 0
        ):
            from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum

            moe_topk_sum(intermediate_cache3, output)
        else:
            moe_sum_reduce(intermediate_cache3, output, 1.0)
        return output
    else:
        if routed_scaling_factor is None:
            routed_scaling_factor = 1.0

        moe_sum_reduce(
            intermediate_cache3,
            output,
            routed_scaling_factor,
        )
        return output
