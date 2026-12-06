# SPDX-License-Identifier: Apache-2.0
"""LingBot-VLA-2.0 Base grouped experts for NVIDIA SM80+ and BF16/FP32.

Apply routing weights to the FP32 activation before rounding the input to the
down projection. Sum the per-slot FP32 outputs in a reproducible order.
"""

import torch
import triton.language as tl

from sglang.kernels.jit.utils import device_guard


def lingbot_vla_routed_experts(
    hidden: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        invoke_fused_moe_kernel,
        moe_sum_reduce_triton,
    )
    from sglang.kernels.ops.moe.inkling_moe import silu_and_mul
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    tokens, width = hidden.shape
    routed_tokens, top_k = selected.shape
    experts, expert_width, gate_width = gate.shape

    if not hidden.is_cuda or any(
        t.device != hidden.device for t in (selected, weights, gate, up, down)
    ):
        raise ValueError("All grouped MoE inputs must be on the same CUDA device")
    if hidden.dtype not in (torch.bfloat16, torch.float32) or any(
        t.dtype != hidden.dtype for t in (weights, gate, up, down)
    ):
        raise ValueError("Hidden states and weights must share a BF16 or FP32 dtype")
    if (
        selected.dtype not in (torch.int32, torch.int64)
        or routed_tokens != tokens
        or weights.shape != selected.shape
        or not 1 <= top_k <= experts
    ):
        raise ValueError(
            "Expected integer IDs and matching routing weights shaped [tokens, top_k], "
            "with 1 <= top_k <= experts"
        )
    if (
        min(width, expert_width) == 0
        or gate_width != width
        or up.shape != gate.shape
        or down.shape != (experts, width, expert_width)
    ):
        raise ValueError(
            "Expected nonempty gate/up [experts, intermediate, width] "
            "and down [experts, width, intermediate]"
        )
    if not tokens:
        return hidden.new_empty((0, width), dtype=torch.float32)
    weights = weights.contiguous()
    ids = selected.to(dtype=torch.int32).contiguous()

    def project(inputs, bank, out, routes, block_n):
        # Keep the release's 64-wide dot tiles and FP32 output. The FP32
        # checkpoint uses TF32 tensor-core projections inside the expert.
        invoke_fused_moe_kernel(
            A=inputs,
            B=bank,
            C=out,
            bias=None,
            A_scale=None,
            B_scale=None,
            B_zp=None,
            topk_weights=weights,
            topk_ids=ids,
            sorted_token_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=padded_count,
            mul_routed_weight=False,
            top_k=routes,
            config={
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": block_n,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
            },
            compute_type=tl.float32,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )

    with device_guard(hidden):
        sorted_ids, expert_ids, padded_count = moe_align_block_size(ids, 16, experts)
        # Write directly into Inkling's [gate | up] row layout. The grouped GEMM
        # honors the output strides, so neither the projections nor the expert
        # weights need a separate packing pass.
        gate_up = hidden.new_empty((ids.numel(), 2 * expert_width), dtype=torch.float32)
        gate_out, up_out = gate_up.split(expert_width, dim=1)
        project(hidden, gate, gate_out, top_k, 32)
        project(hidden, up, up_out, top_k, 32)
        activation = silu_and_mul(
            gate_up, weights.flatten(), out_dtype=hidden.dtype, use_interleaved=False
        )
        partial = hidden.new_empty((tokens, top_k, width), dtype=torch.float32)
        project(activation, down, partial.view(-1, width), 1, 64)
        result = hidden.new_empty((tokens, width), dtype=torch.float32)
        moe_sum_reduce_triton(partial, result, 1.0)
        return result
