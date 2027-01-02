from __future__ import annotations

"""
MoE runner backend powered by HPC-Ops (https://github.com/Tencent/hpc-ops),
a production-grade operator library for LLM inference developed by the
Tencent Hunyuan AI Infra team.

Hopper (SM90) wraps the monolithic FP8 fused-MoE kernels ``fuse_moe_blockwise``
(128x128 block-quantized weights + per-token-group-128 activations, e.g.
Qwen3-FP8 style checkpoints) and ``fuse_moe`` (per-tensor weight and static
per-tensor activation quantization, e.g. Hy3-FP8 style checkpoints). Both
kernels fuse
gather -> grouped gate_up GEMM -> SiLU-and-mul -> grouped down GEMM -> weighted
reduce into one call and consume *global* top-k expert ids together with
``rank_ep`` / ``num_expert_total``, so expert parallelism with contiguous
expert partitioning works without a local-expert remap.

Blackwell RTX (SM120) wraps ``fuse_moe_mxfp8``. Weights are either MXFP8
(W8A8; 128-block FP8 checkpoints are requantized onto UE8M0 at load) or packed
MXFP4 (W4A8). Activations are quantized to MXFP8 (e4m3 + UE8M0 per 32). Gate/up
rows are interleaved 16 at a time and scales use flashinfer ``layout_128x4``.

The SM90 kernels are currently tuned primarily for H20: on other SM90 GPUs
(H100/H200) the speedup over the default MoE runner may be limited or absent.
Enable it explicitly with ``--moe-runner-backend hpc_ops``.
"""

import functools
import importlib.util
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo, register_fused_func

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

# The HPC-Ops group GEMM tiles N by 128 and the blockwise path quantizes
# activations in groups of 128, so every participating dim must be 128-aligned.
HPC_OPS_BLOCK_SIZE = 128
# The K dim of the blockwise weight scales must be padded to a multiple of 4
# (see hpc-ops tests: (k // 128 + 3) // 4 * 4).
_SCALE_K_ALIGN = 4
_FP8_MAX = 448.0
_MIN_SCALE = 2.0**-127
_MAX_UE8M0 = 2.0**127
HPC_OPS_SM120_MAX_LOCAL_EXPERTS = 512


@functools.cache
def has_hpc_ops() -> bool:
    """Return True if the ``hpc`` package (HPC-Ops) is installed."""
    return importlib.util.find_spec("hpc") is not None


@functools.cache
def has_hpc_ops_sm120_moe() -> bool:
    """Return True if the installed HPC-Ops exposes the SM120 fused MoE."""
    if not has_hpc_ops():
        return False
    try:
        from hpc import fuse_moe_mxfp8  # noqa: F401
    except ImportError:
        return False
    return True


def is_hpc_ops_sm120() -> bool:
    """True on RTX Blackwell SM120 (not SM121 / GB10)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def as_ue8m0_uint8(scale: torch.Tensor) -> torch.Tensor:
    """Bitcast native UE8M0 (uint8 / float8_e8m0fnu) scales to uint8."""
    if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(f"cannot read {scale.dtype} scales as UE8M0")
    return scale.view(torch.uint8)


def is_sm120_mx_group_scale(weight: torch.Tensor, scale: torch.Tensor) -> bool:
    """True when ``scale`` is a per-32 UE8M0 map for MXFP8 or packed MXFP4.

    MXFP8 stores ``weight`` as ``[E, N, K]`` with ``scale`` ``[E, N, K/32]``.
    Packed MXFP4 stores two e2m1 values per byte, so ``weight`` is
    ``[E, N, K/2]`` and ``scale`` is ``[E, N, K/32]`` (= ``[E, N, cols/16]``).
    128-block FP8 uses ``[E, N/128, K/128]`` float scales instead.
    """
    experts, rows, cols = weight.shape
    packed_mxfp4 = (experts, rows, (cols * 2) // 32)
    mxfp8 = (experts, rows, cols // 32)
    return tuple(scale.shape) in (packed_mxfp4, mxfp8)


def is_sm120_packed_mxfp4(weight: torch.Tensor, scale: torch.Tensor) -> bool:
    """True when a per-32 ``scale`` covers two e2m1 values per ``weight`` byte."""
    return scale.shape[-1] * 16 == weight.shape[-1]


def check_hpc_sm120_moe_shape(
    hidden: int, intermediate: int, num_local_experts: int
) -> None:
    if hidden % 128 != 0 or intermediate % 128 != 0:
        raise ValueError(
            "The hpc_ops SM120 MoE kernel requires hidden and intermediate "
            f"to be multiples of 128, got hidden={hidden}, "
            f"intermediate={intermediate}."
        )
    if num_local_experts > HPC_OPS_SM120_MAX_LOCAL_EXPERTS:
        raise ValueError(
            "The hpc_ops SM120 MoE kernel supports at most "
            f"{HPC_OPS_SM120_MAX_LOCAL_EXPERTS} local experts, got "
            f"{num_local_experts}."
        )


def pad_hpc_ops_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pad the K dim (last dim) of a [E, N/128, K/128] block scale to %4."""
    k = scale.shape[-1]
    k_pad = (k + _SCALE_K_ALIGN - 1) // _SCALE_K_ALIGN * _SCALE_K_ALIGN
    if k == k_pad:
        return scale.contiguous()
    padded = scale.new_zeros((*scale.shape[:-1], k_pad))
    padded[..., :k].copy_(scale)
    return padded


def interleave_hpc_sm120_gate_up(w13: torch.Tensor) -> torch.Tensor:
    """Interleave ``[E, 2 * I, ...]`` stacked ``[gate; up]`` rows 16 at a time.

    The SM120 fused MoE reads ``[gate16, up16, gate16, ...]``.
    """
    num_experts, rows = w13.shape[:2]
    halves = w13.view(num_experts, 2, rows // 32, 16, *w13.shape[2:])
    return halves.transpose(1, 2).reshape(w13.shape).contiguous()


def to_hpc_sm120_scale_layout(scale: torch.Tensor) -> torch.Tensor:
    """Move ``[E, rows, K // 32]`` UE8M0 scales into flashinfer ``layout_128x4``.

    Rows and ``K // 32`` must be multiples of 128 and 4. Returns uint8.
    """
    num_experts, rows, scale_k = scale.shape
    return (
        scale.view(torch.uint8)
        .reshape(num_experts, rows // 128, 4, 32, scale_k // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(num_experts, rows, scale_k)
        .contiguous()
    )


def prepare_mx_moe_layer_for_hpc_sm120(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay MXFP8 or MXFP4 expert weights out for the SM120 fused MoE.

    Gate/up rows are interleaved 16 at a time and scales go to ``layout_128x4``.
    """
    return (
        interleave_hpc_sm120_gate_up(w13),
        w2,
        to_hpc_sm120_scale_layout(interleave_hpc_sm120_gate_up(w13_scale)),
        to_hpc_sm120_scale_layout(w2_scale),
    )


def _fp32_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Round positive float32 scales up to UE8M0."""
    x = x.contiguous().float().clamp(min=_MIN_SCALE, max=_MAX_UE8M0)
    bits = x.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    tiny = (exponent == 0) & (mantissa <= 0x00400000)
    round_up = (mantissa > 0) & (exponent != 0xFE) & ~tiny
    return (exponent + round_up.to(torch.int32)).to(torch.uint8)


def _ue8m0_to_fp32(storage: torch.Tensor) -> torch.Tensor:
    bits = storage.to(torch.int32) << 23
    out = bits.view(torch.float32)
    return torch.where(storage == 0, torch.full_like(out, _MIN_SCALE), out)


def requant_fp8_block_weight_ue8m0(weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Requantize 128-block FP8 weights onto power-of-two scales in place.

    Same transform DeepGEMM applies on SM120: dequantize with the checkpoint
    float32 block scale, then quantize with ``2^ceil(log2(amax / 448))`` so the
    MX MMA's hardware scale is exact for the stored E4M3 values.
    """
    experts, rows, cols = weight.shape
    block = HPC_OPS_BLOCK_SIZE
    if rows % block != 0 or cols % block != 0:
        raise ValueError(f"weight [{rows}, {cols}] is not 128-block aligned")
    expected = (experts, rows // block, cols // block)
    if tuple(scale.shape) != expected:
        raise ValueError(f"scale must be {expected}; got {tuple(scale.shape)}")
    for expert in range(experts):
        tiled = weight[expert].float().view(rows // block, block, cols // block, block)
        tiled = tiled * scale[expert][:, None, :, None]
        amax = tiled.abs().amax(dim=(1, 3))
        sf = _ue8m0_to_fp32(_fp32_to_ue8m0(amax / _FP8_MAX))
        quantized = (tiled / sf[:, None, :, None]).clamp(-_FP8_MAX, _FP8_MAX)
        weight[expert].copy_(quantized.to(torch.float8_e4m3fn).reshape(rows, cols))
        scale[expert].copy_(sf)


def prepare_fp8_moe_layer_for_hpc_sm120(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert 128-block FP8 expert weights into the MXFP8 layout SM120 reads.

    Requantizes weights in place against power-of-two block scales, then
    broadcasts each block scale over its 32-element groups.
    """
    ue8m0 = []
    for weight, scale in ((w13, w13_scale), (w2, w2_scale)):
        requant_fp8_block_weight_ue8m0(weight, scale)
        rows, cols = weight.shape[1:]
        ue8m0.append(
            _fp32_to_ue8m0(scale)
            .repeat_interleave(HPC_OPS_BLOCK_SIZE, dim=1)
            .repeat_interleave(4, dim=2)[:, :rows, : cols // 32]
        )
    return prepare_mx_moe_layer_for_hpc_sm120(w13, w2, ue8m0[0], ue8m0[1])


@dataclass
class HpcOpsMoeQuantInfo(MoeQuantInfo):
    """Quant payload for the HPC-Ops fused MoE kernels.

    ``sm120_mx`` selects ``fuse_moe_mxfp8`` (MXFP8 activations; weights are
    MXFP8 or packed MXFP4). Otherwise ``block_quant`` selects between the SM90
    kernels:

    - True: ``fuse_moe_blockwise`` with ``w13_weight_scale_inv`` /
      ``w2_weight_scale_inv`` ([E, N/128, K/128], K dim padded to %4) and
      dynamic per-token-group-128 activation quantization.
    - False: ``fuse_moe`` with per-expert dequant alphas
      ``gate_up_alphas = w13_weight_scale * w13_input_scale`` ([E]),
      ``down_alphas = w2_weight_scale * w2_input_scale`` ([E]) and the static
      activation scales ``w13_input_scale`` / ``w2_input_scale`` (scalars).
    """

    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    block_quant: bool
    global_num_experts: int
    # Blockwise path / SM120 MX scales
    w13_weight_scale_inv: Optional[torch.Tensor] = None
    w2_weight_scale_inv: Optional[torch.Tensor] = None
    block_shape: Optional[List[int]] = None
    # Per-tensor path
    gate_up_alphas: Optional[torch.Tensor] = None
    down_alphas: Optional[torch.Tensor] = None
    w13_input_scale: Optional[torch.Tensor] = None
    w2_input_scale: Optional[torch.Tensor] = None
    sm120_mx: bool = False


def _check_runner_config_supported(
    runner_config: MoeRunnerConfig, *, sm120_mx: bool
) -> None:
    if runner_config.activation != "silu" or not runner_config.is_gated:
        raise ValueError(
            "The hpc_ops MoE runner backend only supports the gated silu "
            f"activation, got activation={runner_config.activation}, "
            f"is_gated={runner_config.is_gated}."
        )
    if runner_config.num_fused_shared_experts != 0:
        raise ValueError(
            "The hpc_ops MoE runner backend does not support fused shared experts."
        )
    if runner_config.apply_router_weight_on_input:
        raise ValueError(
            "The hpc_ops MoE runner backend does not support "
            "apply_router_weight_on_input."
        )
    if runner_config.no_combine:
        raise ValueError(
            "The hpc_ops MoE runner backend does not support no_combine "
            "(the fused kernel always reduces over top-k experts)."
        )
    if runner_config.gemm1_alpha is not None or runner_config.gemm1_beta is not None:
        raise ValueError(
            "The hpc_ops MoE runner backend does not support gemm1_alpha / "
            "gemm1_beta (GPT-OSS SwiGLU)."
        )
    if sm120_mx:
        if runner_config.num_local_experts > HPC_OPS_SM120_MAX_LOCAL_EXPERTS:
            raise ValueError(
                "The hpc_ops SM120 MoE kernel supports at most "
                f"{HPC_OPS_SM120_MAX_LOCAL_EXPERTS} local experts, got "
                f"{runner_config.num_local_experts}."
            )
        clamp = _sm120_clamp_limit(runner_config)
        if clamp is not None and clamp < 0:
            raise ValueError(
                "The hpc_ops SM120 MoE kernel does not support a negative "
                f"SwiGLU clamp ({clamp})."
            )
        return
    if (
        runner_config.gemm1_clamp_limit is not None
        or runner_config.swiglu_limit is not None
    ):
        raise ValueError(
            "The hpc_ops Hopper MoE runner backend runs a plain SiLU-and-mul; "
            "it does not support gemm1_clamp_limit / swiglu_limit."
        )


def _sm120_clamp_limit(runner_config: MoeRunnerConfig) -> Optional[float]:
    if runner_config.gemm1_clamp_limit is not None:
        return runner_config.gemm1_clamp_limit
    return runner_config.swiglu_limit


def _quantize_mxfp8_activations(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize

    x_2d = x.view(-1, x.shape[-1]).contiguous()
    x_q, x_scale = mxfp8_group_quantize(x_2d)
    return x_q, x_scale.view(torch.uint8)


@register_fused_func("none", "hpc_ops")
def fused_experts_none_to_hpc_ops(
    dispatch_output: StandardDispatchOutput,
    quant_info: HpcOpsMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    import hpc

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    if not isinstance(quant_info, HpcOpsMoeQuantInfo):
        raise ValueError(
            "The hpc_ops MoE runner backend only supports Fp8MoEMethod "
            "(SM90 FP8 or SM120 W8A8) and Mxfp4MoEMethod (SM120 W4A8); got "
            f"quant info {type(quant_info).__name__}. Note that with expert "
            "parallelism this backend also expects global top-k ids, so other "
            "quant methods must not run with --moe-runner-backend hpc_ops."
        )
    _check_runner_config_supported(runner_config, sm120_mx=quant_info.sm120_mx)

    x = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output

    assert x.dtype == torch.bfloat16, (
        "The hpc_ops MoE runner backend only supports bf16 hidden states, "
        f"got {x.dtype}."
    )

    topk_ids = topk_ids.to(torch.int32)
    topk_weights = topk_weights.to(torch.float32)

    if quant_info.sm120_mx:
        x_q, x_scale = _quantize_mxfp8_activations(x)
        clamp = _sm120_clamp_limit(runner_config)
        output = hpc.fuse_moe_mxfp8(
            x_q,
            x_scale,
            quant_info.w13_weight,
            quant_info.w13_weight_scale_inv,
            quant_info.w2_weight,
            quant_info.w2_weight_scale_inv,
            topk_ids,
            topk_weights,
            runner_config.moe_ep_rank,
            quant_info.global_num_experts,
            limit=math.inf if clamp is None else float(clamp),
        )
    else:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            scaled_fp8_quant,
            sglang_per_token_group_quant_fp8,
        )

        assert quant_info.w13_weight.dtype == torch.float8_e4m3fn, (
            f"expected fp8 w13_weight, got {quant_info.w13_weight.dtype}"
        )
        assert quant_info.w2_weight.dtype == torch.float8_e4m3fn, (
            f"expected fp8 w2_weight, got {quant_info.w2_weight.dtype}"
        )
        if quant_info.block_quant:
            assert quant_info.block_shape == [
                HPC_OPS_BLOCK_SIZE,
                HPC_OPS_BLOCK_SIZE,
            ], (
                "The hpc_ops Hopper MoE runner backend only supports 128x128 "
                f"block quantization, got {quant_info.block_shape}."
            )
            x_q, x_scale = sglang_per_token_group_quant_fp8(x, HPC_OPS_BLOCK_SIZE)
            output = hpc.fuse_moe_blockwise(
                x_q,
                x_scale,
                quant_info.w13_weight,
                quant_info.w13_weight_scale_inv,
                quant_info.w2_weight,
                quant_info.w2_weight_scale_inv,
                topk_ids,
                topk_weights,
                runner_config.moe_ep_rank,
                quant_info.global_num_experts,
            )
        else:
            x_q, _ = scaled_fp8_quant(x, quant_info.w13_input_scale)
            act_and_mul_scale = 1.0 / quant_info.w2_input_scale.reshape(1)
            output = hpc.fuse_moe(
                x_q,
                quant_info.w13_weight,
                quant_info.w2_weight,
                quant_info.gate_up_alphas,
                quant_info.down_alphas,
                act_and_mul_scale,
                topk_ids,
                topk_weights,
                runner_config.moe_ep_rank,
                quant_info.global_num_experts,
            )

    if runner_config.routed_scaling_factor is not None:
        output *= runner_config.routed_scaling_factor

    return StandardCombineInput(hidden_states=output)
