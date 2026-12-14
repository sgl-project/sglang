from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_MX_BLOCK_SIZE = 32
_TRITON_W4A16_NUM_WARPS = 8


def _swizzle_mxfp4(quant_tensor, scale, num_warps):
    """Convert packed MXFP4 weights and their scales to the triton_kernels matmul
    layouts. triton_kernels comes from the ROCm image, not the sglang-kernel wheel."""
    from triton_kernels.numerics import InFlexData
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details import layout

    value_layout = layout.make_default_matmul_mxfp4_w_layout(mx_axis=-2)
    scale_layout = layout.make_default_matmul_mxfp4_w_scale_layout(
        mx_axis=-2, num_warps=num_warps
    )
    # transpose the tensor so that the quantization axis is on dim1
    quant_tensor = quant_tensor.transpose(-2, -1)
    scale = scale.transpose(-2, -1)
    quant_tensor = convert_layout(
        wrap_torch_tensor(quant_tensor, dtype=FP4), value_layout
    )
    scale = convert_layout(wrap_torch_tensor(scale), scale_layout)
    return quant_tensor, InFlexData(), scale


class TritonW4A16Experts(msgspec.Struct, frozen=True):
    """MXFP4 experts swizzled for triton_kernels' matmul."""

    w13_weight: Any
    w2_weight: Any
    w13_precision_config: Any
    w2_precision_config: Any
    num_experts: int
    intermediate_size: int
    # fp32 [num_experts, 2 * intermediate] and [num_experts, hidden], or None.
    w13_bias: Optional[torch.Tensor] = None
    w2_bias: Optional[torch.Tensor] = None


def check_triton_w4a16_supported(
    cfg: MoeRunnerConfig, *, allow_alpha_swiglu: bool = False
) -> None:
    if importlib.util.find_spec("triton_kernels") is None:
        raise ImportError(
            "The W4A16 MXFP4 MoE path needs the triton_kernels package "
            "(python/triton_kernels of the Triton repo), which is not installed."
        )
    assert cfg.activation == "silu", (
        f"The W4A16 triton path only supports silu, got {cfg.activation}"
    )
    # Supported: silu(g) * u; silu(min(g, l)) * clamp(u, -l, l) with swiglu_limit; and,
    # when the caller allows it, g * sigmoid(alpha * g) * (u + 1) on interleaved gate/up
    # with g clamped above and u clamped both ways at gemm1_clamp_limit.
    alpha_swiglu = (
        allow_alpha_swiglu
        and cfg.gemm1_alpha is not None
        and cfg.gemm1_beta is None
        and cfg.gate_up_interleaved
    )
    unsupported = {
        name: value
        for name, value in (
            ("gemm1_alpha", cfg.gemm1_alpha),
            ("gemm1_beta", cfg.gemm1_beta),
            ("gemm1_clamp_limit", cfg.gemm1_clamp_limit),
        )
        if value is not None
    }
    if alpha_swiglu:
        unsupported.pop("gemm1_alpha")
        unsupported.pop("gemm1_clamp_limit", None)
    if unsupported:
        raise NotImplementedError(
            f"The W4A16 triton path does not support SwiGLU variants: {unsupported}"
        )


def prepare_triton_w4a16_experts(
    *,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
) -> TritonW4A16Experts:
    """Swizzle packed MXFP4 experts (uint8 [E, N, K // 2], E8M0 scales
    [E, N, K // 32]) for triton_kernels' matmul. The biases are added to the
    matching GEMM outputs."""
    from triton_kernels.matmul import FlexCtx, PrecisionConfig

    # Triton 3.7's triton_kernels has no b_microblock_size and assumes 32-value
    # blocks; newer versions require it. Drop this once Triton >= 3.8 is required.
    mx_block = (
        {"b_microblock_size": _MX_BLOCK_SIZE}
        if "b_microblock_size" in PrecisionConfig.__dataclass_fields__
        else {}
    )
    swizzled = {}
    for name, weight, scale in (
        ("w13", w13_weight, w13_scale),
        ("w2", w2_weight, w2_scale),
    ):
        weight = weight.view(torch.uint8)
        if scale.dtype != torch.uint8:
            # The same E8M0 exponents stored as float8_e8m0fnu or float32 powers of
            # two; the conversion is exact.
            scale = scale.to(torch.float8_e8m0fnu).view(torch.uint8)
        weight, flex, scale = _swizzle_mxfp4(weight, scale, _TRITON_W4A16_NUM_WARPS)
        swizzled[f"{name}_weight"] = weight
        swizzled[f"{name}_precision_config"] = PrecisionConfig(
            b_mx_scale=scale,
            flex_ctx=FlexCtx(rhs_data=flex),
            # w2's scattered rows are summed over top_k after the matmul; keep them
            # in fp32 until then.
            out_dtype=torch.float32 if name == "w2" else None,
            **mx_block,
        )
    return TritonW4A16Experts(
        num_experts=w13_weight.shape[0],
        intermediate_size=w13_weight.shape[1] // 2,
        w13_bias=None if w13_bias is None else w13_bias.to(torch.float32).contiguous(),
        w2_bias=None if w2_bias is None else w2_bias.to(torch.float32).contiguous(),
        **swizzled,
    )


def apply_triton_w4a16_experts(
    experts: TritonW4A16Experts,
    *,
    dispatch_output: StandardDispatchOutput,
    swiglu_limit: Optional[float],
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    activation: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> CombineInput:
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    out = _triton_w4a16_forward(
        experts,
        x=dispatch_output.hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        swiglu_limit=swiglu_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_clamp_limit=gemm1_clamp_limit,
        activation=activation,
    )
    return StandardCombineInput(hidden_states=out)


def _triton_w4a16_forward(
    experts: TritonW4A16Experts,
    *,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    swiglu_limit: Optional[float],
    gemm1_alpha: Optional[float],
    gemm1_clamp_limit: Optional[float],
    activation: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> torch.Tensor:
    # Idle attention-DP ranks have no rows for the GEMMs or final reshape.
    if topk_ids.shape[0] == 0:
        return x

    from triton_kernels.matmul import matmul
    from triton_kernels.reduce import reduce
    from triton_kernels.tensor import make_ragged_tensor_metadata

    num_tokens, top_k = topk_ids.shape
    num_experts, intermediate_size = experts.num_experts, experts.intermediate_size

    # Expert-major routing for triton_kernels: row i of the grouped GEMM is flat
    # slot combine[i] (= token * top_k + j), sorted by expert id. Everything
    # stays on device (no bincount) so this is CUDA-graph capturable.
    # -1 ids (experts on other EP ranks) go to an extra bucket that sorts last,
    # gets no GEMM rows, and is zeroed before the top_k reduction.
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    valid = flat_ids >= 0
    flat_ids = torch.where(valid, flat_ids, num_experts)
    combine = torch.argsort(flat_ids, stable=True).to(torch.int32)
    gather = torch.div(combine, top_k, rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=x.device)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
    ragged = make_ragged_tensor_metadata(counts[:-1], num_tokens * top_k)
    gammas = topk_weights.reshape(-1).to(torch.float32)[combine]

    gate_up = matmul(
        x,
        experts.w13_weight,
        experts.w13_bias,
        a_ragged_metadata=ragged,
        gather_indx=gather,
        precision_config=experts.w13_precision_config,
    ).view(-1, 2 * intermediate_size)
    if activation is not None:
        act = activation(gate_up).to(x.dtype)
    elif gemm1_alpha is not None:
        # Interleaved gate/up columns: g * sigmoid(alpha * g) * (u + 1), clamped.
        from triton_kernels.swiglu import PrecisionConfig as SwiGLUPrecisionConfig
        from triton_kernels.swiglu import swiglu

        act = swiglu(
            gate_up, gemm1_alpha, SwiGLUPrecisionConfig(limit=gemm1_clamp_limit)
        )
    elif swiglu_limit:
        from sglang.kernels.ops.activation.silu_and_mul_clamp_hip import (
            silu_and_mul_clamp_triton,
        )

        act = silu_and_mul_clamp_triton(gate_up, swiglu_limit)
    else:
        from sgl_kernel import silu_and_mul

        act = torch.empty(
            (gate_up.shape[0], intermediate_size), dtype=x.dtype, device=x.device
        )
        silu_and_mul(gate_up, act)
    out = matmul(
        act,
        experts.w2_weight,
        experts.w2_bias,
        a_ragged_metadata=ragged,
        scatter_indx=combine,
        gammas=gammas,
        precision_config=experts.w2_precision_config,
    )
    # The scatter writes row i to flat slot combine[i] (num_tokens * top_k
    # rows) without reducing over top_k, so reduce here, in one kernel that
    # skips the other ranks' slots and writes x.dtype.
    out = out.view(num_tokens, top_k, -1)
    return reduce(
        out,
        dim=1,
        mask=valid.view(num_tokens, top_k, 1).expand(out.shape),
        y_dtype=x.dtype,
    )[0]
