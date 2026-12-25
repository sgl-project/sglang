"""Quantization kernels (per-token / per-token-group FP8 & INT8)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

if TYPE_CHECKING:
    import torch

register_op("quantization.groupwise_int8_dequant", KernelBackend.TRITON, spec.CUDA_ONLY)


register_op(
    "quantization.sgl_per_token_quant_fp8",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.quantization.per_token_quant_fp8:per_token_quant_fp8",
)
# fp8 / int8 are legacy aliases of the same 8bit kernel in the wheel.
for _name in (
    "sgl_per_token_group_quant_8bit",
    "sgl_per_token_group_quant_fp8",
    "sgl_per_token_group_quant_int8",
):
    register_op(
        f"quantization.{_name}", KernelBackend.AOT, target=f"sgl_kernel:{_name}"
    )
del _name

register_op("quantization.per_token_group_quant", KernelBackend.JIT, spec.CUDA_ONLY)

for _name in ("pack_moe_fp8", "unpack_moe_fp8"):
    register_op(
        f"quantization.{_name}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="moe_fp8_packet",
    )
del _name

register_op(
    "quantization.fp8_linear_prepack_cpu",
    KernelBackend.AOT,
    frozenset({CapabilityRequirement.CPU}),
    target="sglang.kernels.ops.quantization:fp8_linear_prepack_cpu",
)


def sgl_per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """Per-token FP8 quantization, writing into ``output_q`` / ``output_s``."""
    return get_kernel("quantization.sgl_per_token_quant_fp8", KernelBackend.JIT)(
        input, output_q, output_s
    )


def sgl_per_token_group_quant_8bit(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
) -> None:
    """Per-token-group 8-bit quantization, writing into ``output_q`` / ``output_s``."""
    return get_kernel("quantization.sgl_per_token_group_quant_8bit", KernelBackend.AOT)(
        input,
        output_q,
        output_s,
        group_size,
        eps,
        fp8_min,
        fp8_max,
        scale_ue8m0,
        fuse_silu_and_mul,
        masked_m,
        enable_v2,
    )


def fp8_linear_prepack_cpu(weight, scales, block_size, weight_only=False):
    import sgl_kernel  # noqa: F401
    import torch

    return torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
        weight, scales, block_size, weight_only
    )


__all__ = [
    "sgl_per_token_quant_fp8",
    "sgl_per_token_group_quant_8bit",
    "fp8_linear_prepack_cpu",
]


# Triton / CuTe DSL kernels migrated into this group from
# srt/layers/quantization (RFC #29630, Phase 2.5); registered for inventory.
# Import them from their modules.
_TRITON_KERNELS = [
    ("fp8_kernel", "sglang_per_token_group_quant_fp8"),
    ("fp8_kernel", "sglang_per_token_quant_fp8"),
    ("fp8_kernel", "static_quant_fp8"),
    ("fp8_kernel", "dequant_group_fp8_to_bf16"),
    ("fp8_kernel", "per_tensor_quant_mla_fp8"),
    ("fp8_kernel", "per_token_group_quant_mla_deep_gemm_masked_fp8"),
    ("fp8_kernel", "block_quant_fp8"),
    ("int8_kernel", "per_token_quant_int8"),
    ("int8_kernel", "per_token_group_quant_int8"),
    ("awq_triton", "awq_dequantize_triton"),
    ("rocm_upscale", "upscale"),
    ("rocm_upscale", "upscale_mxfp4"),
    ("mxfp8_amd_gfx95", "mxfp8_e4m3_quantize"),
]
for _mod, _fn in _TRITON_KERNELS:
    register_op(f"quantization.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

register_op(
    "quantization.mxfp8_quantize_swizzled",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="mxfp8_swizzled_triton",
)
register_op("quantization.mxfp8_group_quant", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("quantization.mxfp4_dequant", KernelBackend.JIT, spec.CUDA_ONLY)
register_op(
    "quantization.quantize_fp4_indexer_tensor",
    KernelBackend.TRITON,
    module="fp4_indexer_quant",
)
register_op(
    "quantization.downcast_to_mxfp4",
    KernelBackend.TRITON,
    spec.CUDA_SM89_PLUS,
    module="sail_mxfp4",
)
register_op(
    "quantization.preprocess_mxfp4_w4a16_mma_scales",
    KernelBackend.TORCH,
    module="sail_mxfp4",
)

# act_quant also has a TileLang implementation (act_quant_tilelang, used on HIP);
# KernelBackend has no TileLang provenance, so only the Triton one is inventoried.
register_op("quantization.act_quant", KernelBackend.TRITON, module="act_quant_triton")
register_op(
    "quantization.split_fp32_to_bf16x3",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="bf16x3_split",
)


# Muse Spark per-row MXFP4 activation quantization on gfx950.
register_op("quantization.mxfp4_quant_rows", KernelBackend.TRITON, spec.HIP_ONLY)
register_op(
    "quantization.inkling2_mxfp8_weight_scales_sm120",
    KernelBackend.TORCH,
    spec.CUDA_SM12X,
    target="sglang.kernels.ops.quantization.inkling2_mxfp8_scales_sm120:mxfp8_weight_scales",
)
# E4M3 rows with one FP32 scale per (token, head), grouped by rank for a Ulysses
# all-to-all (multimodal_gen's FP8 exchange).
for _fn in ("quantize_records", "dequantize_records"):
    register_op(
        f"quantization.ulysses_fp8_{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.quantization.ulysses_fp8:{_fn}",
    )
del _fn

# Inkling2 ROCm sequence-parallel prefill: bf16 rows <-> packed FP8 e4m3 rows (per-128 fp32 scales) for the
# attention-input all-gather; registered for inventory. Import them from their module.
for _fn in ("quantize_rows", "dequantize_rows"):
    register_op(
        f"quantization.inkling2_fp8_rows_{_fn}",
        KernelBackend.TRITON,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.quantization.inkling2_fp8_rows:{_fn}",
    )
del _fn
