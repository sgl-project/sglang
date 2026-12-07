"""UINT4-AWQ (W4A16, zero points) Quark experts on sglang's Triton fused MoE: the
checkpoint's AutoAWQ tensors are repacked once at load into the layout of
``use_int4_w4a16``, and the forward chains its two grouped GEMMs with ``situ_and_mul``."""

import torch
import triton.language as tl

from sglang.kernels.ops.activation import situ_and_mul
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    _prepare_fused_moe_run,
)
from sglang.srt.layers.quantization.inkling2_quark import UINT4_GROUP_SIZE

# AutoAWQ packs 8 nibbles of an int32 in this order along the output axis.
_AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
_EXPERT_CHUNK = 16


def _unpack_n(packed: torch.Tensor) -> torch.Tensor:
    """int32 [E, A, N/8] -> uint8 [E, A, N] nibbles in output order."""
    nib = packed.view(torch.uint8)[..., None] >> torch.tensor(
        [0, 4], dtype=torch.uint8, device=packed.device
    )
    nib = (nib & 0xF).reshape(*packed.shape[:2], -1, 8)[..., _AWQ_ORDER]
    return nib.reshape(*packed.shape[:2], -1)


def repack_uint4(weight, scale, zero_point, gate_up_interleaved):
    """Checkpoint layout -> (uint8 [E, N, K/2], bf16 [E, N, K/g], uint8 [E, N/2, K/g]).
    Gate/up rows interleaved on N become [gate | up] for the activation."""
    num_experts, _, n8 = weight.shape
    n = n8 * 8
    order = (
        torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)]).to(weight.device)
        if gate_up_interleaved
        else torch.arange(n, device=weight.device)
    )
    w_out = torch.empty(
        num_experts, n, weight.shape[1] // 2, dtype=torch.uint8, device=weight.device
    )
    z_out = torch.empty(
        num_experts,
        n // 2,
        zero_point.shape[1],
        dtype=torch.uint8,
        device=weight.device,
    )
    for lo in range(0, num_experts, _EXPERT_CHUNK):
        sl = slice(lo, lo + _EXPERT_CHUNK)
        w = _unpack_n(weight[sl]).index_select(2, order).transpose(1, 2)
        w_out[sl] = w[..., 1::2] * 16 + w[..., ::2]
        z = _unpack_n(zero_point[sl]).index_select(2, order).transpose(1, 2)
        z_out[sl] = z[:, 1::2] * 16 + z[:, ::2]
    # BF16 scales were widened to FP32 by the loader: lossless to narrow again
    s_out = scale.index_select(2, order).transpose(1, 2).to(torch.bfloat16)
    return w_out, s_out.contiguous(), z_out


def finalize_experts(experts) -> None:
    for name, interleaved in (("w13", True), ("w2", False)):
        w, s, z = repack_uint4(
            getattr(experts, name + "_weight"),
            getattr(experts, name + "_scale"),
            getattr(experts, name + "_weight_zero_point"),
            interleaved,
        )
        getattr(experts, name + "_weight").data = w
        getattr(experts, name + "_scale").data = s
        getattr(experts, name + "_weight_zero_point").data = z


def forward_experts(experts, x, weights, ids, combine):
    """The rounding points of the BF16 expert path: GEMM1 rounds to BF16, the capped
    SwiGLU times the route weight is formed in FP32 and rounded once, GEMM2 rounds each
    row to BF16 and the rows of a token are summed in FP32."""
    x = x.contiguous()
    if experts.ep_size > 1:
        # this rank holds experts [start, start + n): the kernel zeroes the rows of the
        # others (id -1) and finish_forward all-reduces the FP32 sums of the ranks
        local = ids - experts.ep_rank * experts.num_local_experts
        ids = torch.where((local >= 0) & (local < experts.num_local_experts), local, -1)
    top_k = ids.shape[1]
    kernel_args = {
        "compute_type": tl.bfloat16,
        "use_fp8_w8a8": False,
        "use_int8_w8a8": False,
        "use_int8_w8a16": False,
        "use_int4_w4a16": True,
        "per_channel_quant": False,
        "block_shape": [0, UINT4_GROUP_SIZE],
    }
    config, down_config, _, _, sorted_ids, expert_ids, padded = _prepare_fused_moe_run(
        x,
        experts.w13_weight,
        experts.w2_weight,
        ids,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        per_channel_quant=False,
        block_shape=kernel_args["block_shape"],
    )
    routing = (weights, ids, sorted_ids, expert_ids, padded)
    gate_up = x.new_empty(ids.numel(), experts.output_sizes["w13"])
    invoke_fused_moe_kernel(
        x, experts.w13_weight, None, gate_up, None, experts.w13_scale,
        experts.w13_weight_zero_point, *routing, False, top_k, config, **kernel_args,
    )  # fmt: skip
    act = situ_and_mul(
        gate_up,
        gate_up.new_empty(ids.numel(), experts.intermediate_size, dtype=torch.float32),
        experts.gate_cap,
        experts.up_cap,
    )
    hidden = (act * weights.reshape(-1, 1)).to(x.dtype)
    down = x.new_empty(ids.shape[0], top_k, experts.hidden_size)
    invoke_fused_moe_kernel(
        hidden, experts.w2_weight, None, down, None, experts.w2_scale,
        experts.w2_weight_zero_point, *routing, False, 1, down_config or config,
        **kernel_args,
    )  # fmt: skip
    return experts.finish_forward(down.float().sum(1), combine, x.dtype)
