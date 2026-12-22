from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.activation import silu_and_mul, situ_and_mul
from sglang.kernels.ops.activation.silu_mul_quant import (
    can_fuse_silu_mul_int8,
    silu_and_mul_post_per_token_quant_int8,
    silu_and_mul_post_quant_mxfp4,
)
from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather, ep_scatter_sail
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.deep_gemm import entrypoint as sail_entrypoint
from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
    grouped_gemm_nt_bf16bf16bf16_fused,
    grouped_gemm_nt_bf16i4bf16_fused,
    grouped_gemm_nt_f4f4bf16_fused,
    grouped_gemm_nt_f8f8bf16_fused,
    grouped_gemm_nt_i8i8bf16_fused,
)
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner.base import (
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    DeepGemmMoeQuantInfo,
    _apply_swiglu_limit,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.utils import get_device_sm
from sglang.srt.utils.custom_op import register_custom_op

# The fused engine below applies one of these between the two grouped GEMMs.
# Anything else (gelu, an ungated relu2 ...) has no kernel here, so the
# quantization methods gate the SAIL DeepGEMM routes on this instead of letting
# the runner's assertion fail far from the cause.
SAIL_DEEPGEMM_MOE_ACTIVATIONS = ("silu", "situ")


def sail_deepgemm_moe_unsupported_reason(
    config: MoeRunnerConfig,
) -> Optional[str]:
    """Why the SAIL DeepGEMM MoE engines cannot run this layer, or None."""
    if config.is_gated and config.activation in SAIL_DEEPGEMM_MOE_ACTIVATIONS:
        return None
    return (
        f"activation={config.activation!r} with is_gated={config.is_gated}; the "
        "SAIL DeepGEMM MoE kernels only implement gated SiLU and SiTU"
    )


def select_unquantized_deepgemm_routes(
    config: MoeRunnerConfig,
    with_bias: bool,
    explicit_deepgemm: bool,
    runner_backend,
    a2a_backend,
    warn,
) -> Tuple[bool, bool]:
    """Validate SAIL's expert contract before selecting automatic or A2A engines."""
    reason = (
        "expert biases are not supported"
        if with_bias
        else sail_deepgemm_moe_unsupported_reason(config)
    )
    if reason is None:
        return deepgemm_moe_selected_for_a2a(), deepgemm_moe_selected_for_auto()
    message = f"SAIL DeepGEMM MoE cannot run this layer: {reason}"
    if (
        explicit_deepgemm
        or runner_backend.is_deep_gemm()
        or a2a_backend.is_deepep()
        or a2a_backend.is_mooncake()
    ):
        raise ValueError(
            f"{message}; use --moe-runner-backend triton or a "
            "bias-free gated SiLU/SiTU checkpoint."
        )
    warn(f"{message}; using the triton MoE runner.")
    return False, False


def deepgemm_moe_selected_for_a2a() -> bool:
    """Whether a DeepEP-family dispatcher hands the layer to these engines.

    The dispatcher has already paid for the permute, so DeepGEMM is the runner
    that reuses it.
    """
    a2a = get_moe_a2a_backend()
    return deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM and (
        a2a.is_deepep() or a2a.is_mooncake()
    )


def deepgemm_moe_selected_for_auto() -> bool:
    """Whether ``--moe-runner-backend auto`` opts a layer in on this platform."""
    return envs.SGLANG_SAIL_DEEPGEMM_MOE.get() and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM


def compressed_fp8_layout(
    backend, block_shape: Optional[List[int]], use_deepgemm_for_a2a: bool
) -> Tuple[bool, Optional[List[int]]]:
    """Select FlashInfer weight swapping or DeepGEMM block scales before packing."""
    if use_deepgemm_for_a2a or backend.is_deep_gemm():
        return False, block_shape
    return backend.is_flashinfer_trtllm(), None


@torch.compile
def _swiglu_silu_clamp_mul(x, gemm1_limit):
    gate, up = x.chunk(2, dim=-1)
    gate = F.silu(gate)
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * up


def grouped_gemm_nt_i8i8bf16_nopad_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=grouped_gemm_nt_i8i8bf16_nopad_fake)
def grouped_gemm_nt_i8i8bf16_nopad(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    sail_entrypoint.grouped_gemm_nt_i8i8bf16_nopad(
        (A, As), (B, Bs), C, m_indices, m_rows
    )


def grouped_gemm_nt_f8f8bf16_nopad_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=grouped_gemm_nt_f8f8bf16_nopad_fake)
def grouped_gemm_nt_f8f8bf16_nopad(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    sail_entrypoint.grouped_gemm_nt_f8f8bf16_nopad(
        (A, As), (B, Bs), C, m_indices, m_rows
    )


def grouped_gemm_nt_bf16bf16bf16_nopad_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    return


@register_custom_op(
    mutates_args=["C"], fake_impl=grouped_gemm_nt_bf16bf16bf16_nopad_fake
)
def grouped_gemm_nt_bf16bf16bf16_nopad(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    sail_entrypoint.grouped_gemm_nt_bf16_nopad(A, B, C, m_indices, m_rows)


def grouped_gemm_nt_f4f4bf16_nopad_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    bias: Optional[torch.Tensor],
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=grouped_gemm_nt_f4f4bf16_nopad_fake)
def grouped_gemm_nt_f4f4bf16_nopad(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    bias: Optional[torch.Tensor],
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    sail_entrypoint.grouped_gemm_nt_f4f4bf16_nopad(
        (A, As), (B, Bs), bias, C, m_indices, m_rows
    )


def grouped_gemm_nt_bf16i4bf16_nopad_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=grouped_gemm_nt_bf16i4bf16_nopad_fake)
def grouped_gemm_nt_bf16i4bf16_nopad(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    sail_entrypoint.grouped_gemm_nt_bf16i4bf16_nopad(A, (B, Bs), C, m_indices, m_rows)


def round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def compute_aligned_M(
    M: int,
    num_topk: int,
    local_num_experts: int,
    alignment: int,
):
    # expert_num_tokens information is not available on the cpu.
    # compute the max required size.
    M_sum = (M * num_topk) + local_num_experts * (alignment - 1)
    M_sum = round_up(M_sum, alignment)
    return M_sum


@triton.jit
def round_up_triton(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


@triton.jit
def _count_expert_num_tokens(
    topk_ids_ptr,
    expert_num_tokens_ptr,
    expert_valid_num_tokens_ptr,
    num_experts,
    topk_numel,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    curr_expert = tl.program_id(0)

    offsets = tl.arange(0, BLOCK_SIZE)
    topk_ids_ptrs = topk_ids_ptr + offsets

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for x in range(tl.cdiv(topk_numel, BLOCK_SIZE)):
        mask = offsets < (topk_numel - x * BLOCK_SIZE)
        expert_ids = tl.load(topk_ids_ptrs, mask=mask, other=-1)

        has_curr_expert = tl.where(expert_ids == curr_expert, 1, 0)
        acc = acc + has_curr_expert
        topk_ids_ptrs += BLOCK_SIZE

    if curr_expert < num_experts:
        actual_count = tl.sum(acc)
        tl.store(
            expert_num_tokens_ptr + curr_expert, round_up_triton(actual_count, BLOCK_E)
        )
        tl.store(expert_valid_num_tokens_ptr + curr_expert, actual_count)


def count_expert_num_tokens(
    topk_ids: torch.Tensor, num_local_experts: int, block_align: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Count the number to tokens assigned to each expert.

    Parameters:
    - topk_ids (torch.Tensor): Tensor mapping each token to its
    list of experts.
    - num_local_experts (int): Number of experts in this rank.
    - expert_map (Optional[torch.Tensor]):  A tensor mapping expert indices
    from the global expert space to the local expert space of the expert
    parallel shard.

    Returns:
    A tuple of two tensors of size num_local_experts:
    - expert_num_tokens[i] holds the block-aligned (padded) number of tokens
      assigned to the ith expert.
    - expert_valid_num_tokens[i] holds the actual (un-padded) number of tokens
      assigned to the ith expert.
    """
    assert topk_ids.dtype.is_signed, "The kernel uses -1 to represent invalid topk_ids"
    expert_num_tokens = torch.empty(
        (num_local_experts), device=topk_ids.device, dtype=torch.int32
    )
    expert_valid_num_tokens = torch.empty(
        (num_local_experts), device=topk_ids.device, dtype=torch.int32
    )

    if topk_ids.numel() == 0:
        expert_num_tokens.zero_()
        expert_valid_num_tokens.zero_()
        return expert_num_tokens, expert_valid_num_tokens

    grid = num_local_experts
    BLOCK_SIZE = min(topk_ids.numel(), 1024)
    BLOCK_SIZE = triton.next_power_of_2(BLOCK_SIZE)

    _count_expert_num_tokens[(grid,)](
        topk_ids,
        expert_num_tokens,
        expert_valid_num_tokens,
        num_local_experts,
        topk_ids.numel(),
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_E=block_align,
    )

    return expert_num_tokens, expert_valid_num_tokens


def deepgemm_moe_permute(
    aq: torch.Tensor,
    aq_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    local_num_experts: int,
    aq_out: Optional[torch.Tensor] = None,
    block_align: int = 1,
    block_k: int = 1,
    is_block_wise=False,
    column_major_scales: bool = False,
):
    assert aq.ndim == 2
    assert topk_ids.dtype.is_signed, "The kernel uses -1 to represent invalid topk_ids"
    H = aq.size(1)
    device = aq.device

    M_sum = compute_aligned_M(
        M=topk_ids.size(0),
        num_topk=topk_ids.size(1),
        local_num_experts=local_num_experts,
        alignment=block_align,
    )

    expert_start_loc = torch.empty(
        (local_num_experts), device=device, dtype=torch.int32
    )

    assert aq_out is None or aq_out.shape == (M_sum, H)
    if aq_out is None:
        aq_out = torch.empty((M_sum, H), device=device, dtype=aq.dtype)

    # mxfp4: torch.uint16, others: torch.float32
    if aq_scale is not None and aq_scale.dtype == torch.uint16:
        # Fused uint16 scale: physical layout [S//2, M] transposed to [M, S//2] with stride(0)=1.
        # Output must preserve this layout: create [S//2, M_sum] contiguous then .t()
        scale_hidden = aq_scale.shape[1]
        aq_scale_out = torch.empty(
            (scale_hidden, M_sum), device=device, dtype=torch.uint16
        ).t()  # [M_sum, S//2] with stride(0)=1, stride(1)=M_sum
    else:
        scale_hidden = (H + block_k - 1) // block_k
        if column_major_scales:
            aq_scale_out = torch.empty(
                (scale_hidden, M_sum), device=device, dtype=torch.float32
            ).t()  # [M_sum, scale_hidden] with stride(0)=1, stride(1)=M_sum
        else:
            aq_scale_out = torch.empty(
                (M_sum, scale_hidden), device=device, dtype=torch.float32
            )

    expert_ids = torch.empty((M_sum), device=device, dtype=torch.int32)
    inv_perm = torch.empty(topk_ids.shape, device=device, dtype=torch.int32)

    expert_num_tokens, expert_valid_num_tokens = count_expert_num_tokens(
        topk_ids, local_num_experts, block_align
    )

    ep_scatter_sail(
        recv_x=aq,
        recv_x_scale=aq_scale,
        recv_topk=topk_ids.to(torch.int32),
        num_recv_tokens_per_expert=expert_num_tokens,
        expert_start_loc=expert_start_loc,
        output_tensor=aq_out,
        output_tensor_scale=aq_scale_out,
        m_indices=expert_ids,
        output_index=inv_perm,
        BLOCK_E=block_align,
        BLOCK_D=block_k,
        is_block_wise=is_block_wise,
        num_valid_tokens_per_expert=expert_valid_num_tokens,
    )
    return aq_out, aq_scale_out, expert_ids, inv_perm, expert_num_tokens


@torch.compile
def swiglu_with_alpha_and_limit(x, gemm1_alpha, gemm1_limit):
    # for gpt-oss models with deepgemm backend
    gate, up = x[..., ::2], x[..., 1::2]
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1)


@torch.compile
def swiglu_no_interleaved_with_alpha_and_limit(x, gemm1_alpha, gemm1_limit):
    """Use the same BF16 arithmetic semantics as the interleaved variant for two
    contiguous gate/up halves."""
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1)


def deep_moe_impl_fused(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: Optional[float] = None,
    per_channel_quant: bool = False,
    block_shape: Optional[List[int]] = None,
    use_fp8: bool = False,
    use_int8: bool = False,
    use_mxfp4: bool = False,
    use_int4_w4a16: bool = False,
    use_mxfp4_w4a16: bool = False,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    activation: str = "silu",
    gate_up_interleaved: bool = True,
    out_hidden_states: Optional[torch.Tensor] = None,
):
    block_align = 1

    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0

    num_tokens, K = hidden_states.shape
    E, N, _ = w1.shape
    _, top_k = topk_ids.shape

    use_w4a16 = use_int4_w4a16 or use_mxfp4_w4a16
    if use_w4a16:
        N = w1.shape[1] if w1.dtype == torch.uint8 else w2.shape[1] * 32

    if out_hidden_states is None:
        out_hidden_states = hidden_states
    if num_tokens == 0:
        return
    num_tokens_padded = compute_aligned_M(num_tokens, top_k, E, block_align)

    if per_channel_quant:
        w1_scale = w1_scale.unsqueeze(-1) if w1_scale.ndim != w1.ndim else w1_scale
        w2_scale = w2_scale.unsqueeze(-1) if w2_scale.ndim != w2.ndim else w2_scale

    # The FP4 fused API does not support a GEMM1 bias; W4A16 can use gather-read GEMM1.
    use_fused_path = envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.get() and (
        not use_mxfp4 or b1 is None
    )

    # Only the FP8 block-wise path produces a column-major activation scale.
    act_scale_col_major = False

    if use_int8:
        assert per_channel_quant and block_shape is None, (
            "int8 quantization only supports per-channel quant."
        )
        hidden_states, hidden_states_scale = per_token_quant_int8(hidden_states)
        # channelwise
        block_k = K
    elif use_fp8:
        if get_device_sm() < 89:
            raise NotImplementedError(
                "This FP8 MoE quantization path on SAIL requires SM89+."
            )
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
            sglang_per_token_quant_fp8,
        )

        if per_channel_quant:
            block_k = K
            hidden_states, hidden_states_scale = sglang_per_token_quant_fp8(
                hidden_states
            )
        else:
            assert len(block_shape) == 2, (
                f"Block-shape:{block_shape} mismatch for FP8 block-wise quant!"
            )
            block_n, block_k = block_shape[0], block_shape[1]
            hidden_states, hidden_states_scale = sglang_per_token_group_quant_fp8(
                hidden_states, block_k, column_major_scales=True
            )
            act_scale_col_major = True
    elif use_mxfp4:
        from sglang.kernels.ops.quantization.sail_mxfp4 import downcast_to_mxfp4

        # hidden_states: torch.uint8, hidden_states_scale: torch.uint16
        hidden_states, hidden_states_scale = downcast_to_mxfp4(
            hidden_states, axis=1, enable_fused_moe=use_fused_path
        )
        block_k = block_shape[1]
    else:
        hidden_states_scale = None
        block_k = K

    out1 = torch.empty(
        (num_tokens_padded, N), device=hidden_states.device, dtype=torch.bfloat16
    )

    if use_fused_path:
        if use_int8:
            num_recv_tokens_per_expert, inv_perm, expert_ids = (
                grouped_gemm_nt_i8i8bf16_fused(
                    hidden_states, hidden_states_scale, w1, w1_scale, out1, topk_ids
                )
            )
        elif use_fp8:
            num_recv_tokens_per_expert, inv_perm, expert_ids = (
                grouped_gemm_nt_f8f8bf16_fused(
                    hidden_states,
                    hidden_states_scale,
                    w1,
                    w1_scale,
                    out1,
                    topk_ids,
                    per_channel_quant,
                )
            )
        elif use_mxfp4:
            num_recv_tokens_per_expert, inv_perm, expert_ids = (
                grouped_gemm_nt_f4f4bf16_fused(
                    hidden_states, hidden_states_scale, w1, w1_scale, out1, topk_ids
                )
            )
        elif use_w4a16:
            num_recv_tokens_per_expert, inv_perm, expert_ids = (
                grouped_gemm_nt_bf16i4bf16_fused(
                    hidden_states, w1, w1_scale, out1, topk_ids
                )
            )
        else:
            num_recv_tokens_per_expert, inv_perm, expert_ids = (
                grouped_gemm_nt_bf16bf16bf16_fused(hidden_states, w1, out1, topk_ids)
            )
        inv_perm = inv_perm.view(num_tokens, top_k)
    else:
        a, a_scale, expert_ids, inv_perm, num_recv_tokens_per_expert = (
            deepgemm_moe_permute(
                aq=hidden_states,
                aq_scale=hidden_states_scale,
                topk_ids=topk_ids,
                local_num_experts=E,
                block_align=block_align,
                block_k=block_k,
                is_block_wise=(block_shape is not None),
                column_major_scales=act_scale_col_major,
            )
        )
        assert a.size(0) == num_tokens_padded

        if use_int8:
            grouped_gemm_nt_i8i8bf16_nopad(
                a, a_scale, w1, w1_scale, out1, expert_ids, num_recv_tokens_per_expert
            )
        elif use_fp8:
            grouped_gemm_nt_f8f8bf16_nopad(
                a, a_scale, w1, w1_scale, out1, expert_ids, num_recv_tokens_per_expert
            )
        elif use_mxfp4:
            grouped_gemm_nt_f4f4bf16_nopad(
                a,
                a_scale,
                w1,
                w1_scale,
                b1,
                out1,
                expert_ids,
                num_recv_tokens_per_expert,
            )
        elif use_w4a16:
            grouped_gemm_nt_bf16i4bf16_nopad(
                a, w1, w1_scale, out1, expert_ids, num_recv_tokens_per_expert
            )
        else:
            grouped_gemm_nt_bf16bf16bf16_nopad(
                a, w1, out1, expert_ids, num_recv_tokens_per_expert
            )

    if use_w4a16 and not use_fused_path:
        del a

    plain_silu = activation != "situ" and gemm1_alpha is None and gemm1_limit is None
    if plain_silu and use_mxfp4:
        a, a_scale = silu_and_mul_post_quant_mxfp4(out1, swiglu_limit=swiglu_limit)
    elif plain_silu and use_int8 and can_fuse_silu_mul_int8(N // 2):
        a, a_scale = silu_and_mul_post_per_token_quant_int8(
            out1, swiglu_limit=swiglu_limit
        )
    else:
        if activation == "situ":
            out2 = situ_and_mul(
                out1,
                None,
                gemm1_alpha if gemm1_alpha is not None else 4.0,
                gemm1_limit,
            )
        elif gemm1_alpha is not None:
            swiglu_alpha_limit = (
                swiglu_with_alpha_and_limit
                if gate_up_interleaved
                else swiglu_no_interleaved_with_alpha_and_limit
            )
            out2 = swiglu_alpha_limit(
                out1,
                gemm1_alpha,
                gemm1_limit,
            )
        elif gemm1_limit is not None:
            out2 = _swiglu_silu_clamp_mul(out1, gemm1_limit)
        else:
            if swiglu_limit is not None:
                out1 = _apply_swiglu_limit(out1, swiglu_limit=swiglu_limit)
            out2 = torch.empty(
                (num_tokens_padded, N // 2),
                device=hidden_states.device,
                dtype=torch.bfloat16,
            )
            silu_and_mul(out1, out2)

        if use_int8:
            # Two-step fallback: BF16 intermediate, half-away-from-zero rounding;
            # the fused path is FP32 + RNE.
            a, a_scale = per_token_quant_int8(out2)
        elif use_fp8:
            if per_channel_quant:
                a, a_scale = sglang_per_token_quant_fp8(out2)
            else:
                a, a_scale = sglang_per_token_group_quant_fp8(
                    out2, block_k, column_major_scales=True
                )
        elif use_mxfp4:
            a, a_scale = downcast_to_mxfp4(out2, axis=1)
        else:
            a = out2
            a_scale = None

    if use_w4a16:
        del out1

    out3 = torch.empty(
        (num_tokens_padded, K), device=hidden_states.device, dtype=torch.bfloat16
    )

    if use_int8:
        grouped_gemm_nt_i8i8bf16_nopad(
            a, a_scale, w2, w2_scale, out3, expert_ids, num_recv_tokens_per_expert
        )
    elif use_fp8:
        grouped_gemm_nt_f8f8bf16_nopad(
            a, a_scale, w2, w2_scale, out3, expert_ids, num_recv_tokens_per_expert
        )
    elif use_mxfp4:
        grouped_gemm_nt_f4f4bf16_nopad(
            a,
            a_scale,
            w2,
            w2_scale,
            b2,
            out3,
            expert_ids,
            num_recv_tokens_per_expert,
        )
    elif use_w4a16:
        grouped_gemm_nt_bf16i4bf16_nopad(
            a, w2, w2_scale, out3, expert_ids, num_recv_tokens_per_expert
        )
    else:
        grouped_gemm_nt_bf16bf16bf16_nopad(
            a, w2, out3, expert_ids, num_recv_tokens_per_expert
        )

    ep_gather(
        input_tensor=out3,
        recv_topk_ids=topk_ids,
        recv_topk_weight=topk_weights,
        input_index=inv_perm,
        output_tensor=out_hidden_states,
        routed_scaling_factor=routed_scaling_factor,
    )


@register_fused_func("none", "deep_gemm")
def fused_experts_none_to_deep_gemm(
    dispatch_output: StandardDispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    hidden_states = dispatch_output.hidden_states
    w1 = quant_info.w13_weight
    w2 = quant_info.w2_weight
    topk_output = dispatch_output.topk_output
    moe_runner_config = runner_config
    b1 = quant_info.b13
    b2 = quant_info.b2
    # The unquantized method asks for FP8 dispatch unless BF16 dispatch is
    # forced, even with BF16 experts; only FP8 weights take the FP8 GEMMs.
    use_fp8 = quant_info.use_fp8 and w1.dtype == torch.float8_e4m3fn
    use_int8 = quant_info.use_int8
    use_mxfp4 = quant_info.use_mxfp4
    use_int4_w4a16 = quant_info.use_int4_w4a16
    use_mxfp4_w4a16 = quant_info.use_mxfp4_w4a16
    per_channel_quant = quant_info.per_channel_quant
    w1_scale = quant_info.w13_scale
    w2_scale = quant_info.w2_scale
    block_shape = quant_info.block_shape

    topk_weights, topk_ids, _ = topk_output
    routed_scaling_factor = moe_runner_config.routed_scaling_factor
    output = hidden_states if runner_config.inplace else torch.empty_like(hidden_states)

    if moe_runner_config.apply_router_weight_on_input:
        # Llama 4 folds the routing weight into the activation, i.e. it wants
        # expert(p * x) rather than p * expert(x). Scale the input and hand the
        # gather unit weights so the combine does not apply it a second time.
        # ``output`` was bound above so an inplace run still writes the original
        # buffer while the GEMMs read the scaled copy.
        assert topk_weights.shape[-1] == 1, (
            "apply_router_weight_on_input requires topk=1"
        )
        hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
        topk_weights = torch.ones_like(topk_weights)

    deep_moe_impl_fused(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routed_scaling_factor=routed_scaling_factor,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        use_fp8=use_fp8,
        use_int8=use_int8,
        use_mxfp4=use_mxfp4,
        use_int4_w4a16=use_int4_w4a16,
        use_mxfp4_w4a16=use_mxfp4_w4a16,
        b1=b1,
        b2=b2,
        gemm1_alpha=moe_runner_config.gemm1_alpha,
        gemm1_limit=moe_runner_config.gemm1_clamp_limit,
        swiglu_limit=moe_runner_config.swiglu_limit,
        activation=moe_runner_config.activation,
        gate_up_interleaved=moe_runner_config.gate_up_interleaved,
        out_hidden_states=output,
    )

    return StandardCombineInput(hidden_states=output)
