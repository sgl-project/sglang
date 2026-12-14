"""Quantization kernels (per-token / per-token-group FP8 & INT8)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels.registry import register_kernel
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

if TYPE_CHECKING:
    import torch


register_kernel(
    KernelSpec(
        op="quantization.groupwise_int8_dequant",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.quantization.groupwise_int8_dequant:groupwise_int8_dequant",
        capabilities=CUDA_ONLY,
    )
)


register_kernel(
    KernelSpec(
        op="quantization.sgl_per_token_quant_fp8",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.quantization.per_token_quant_fp8:per_token_quant_fp8",
        capabilities=CUDA_ONLY,
    )
)
# fp8 / int8 are legacy aliases of the same 8bit kernel in the wheel.
for _name in (
    "sgl_per_token_group_quant_8bit",
    "sgl_per_token_group_quant_fp8",
    "sgl_per_token_group_quant_int8",
):
    register_kernel(
        KernelSpec(
            op=f"quantization.{_name}",
            backend=KernelBackend.AOT,
            target=f"sgl_kernel:{_name}",
        )
    )
del _name

register_kernel(
    KernelSpec(
        op="quantization.per_token_group_quant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.quantization.per_token_group_quant:per_token_group_quant",
        capabilities=CUDA_ONLY,
    )
)

for _name in ("pack_moe_fp8", "unpack_moe_fp8"):
    register_kernel(
        KernelSpec(
            op=f"quantization.{_name}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.quantization.moe_fp8_packet:{_name}",
            capabilities=CUDA_ONLY,
        )
    )
del _name


for _name in ("quantize_fp8e4m3_cpu", "float8_linear_prepack_cpu"):
    register_kernel(
        KernelSpec(
            op=f"quantization.{_name}",
            backend=KernelBackend.AOT,
            target=f"sglang.kernels.ops.quantization.fp8_w8a8_cpu:{_name}",
            capabilities=frozenset({CapabilityRequirement.CPU}),
        )
    )
del _name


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


def quantize_fp8e4m3_cpu(
    input: torch.Tensor,
    channelwise: bool,
    scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU FP8 E4M3 quantization: per row over the last dim, or per tensor with ``scale``."""
    return get_kernel("quantization.quantize_fp8e4m3_cpu", KernelBackend.AOT)(
        input, channelwise, scale
    )


def float8_linear_prepack_cpu(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an [N, K] FP8 weight and its scales for the CPU W8A8 GEMM."""
    return get_kernel("quantization.float8_linear_prepack_cpu", KernelBackend.AOT)(
        weight, scales
    )


__all__ = [
    "sgl_per_token_quant_fp8",
    "sgl_per_token_group_quant_8bit",
    "quantize_fp8e4m3_cpu",
    "float8_linear_prepack_cpu",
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
    register_kernel(
        KernelSpec(
            op=f"quantization.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.quantization.{_mod}:{_fn}",
        )
    )
del _mod, _fn

register_kernel(
    KernelSpec(
        op="quantization.mxfp8_quantize_swizzled",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.quantization.mxfp8_swizzled_triton:mxfp8_quantize_swizzled",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="quantization.mxfp8_group_quant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.quantization.mxfp8_group_quant:mxfp8_group_quant",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="quantization.mxfp4_dequant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.quantization.mxfp4_dequant:mxfp4_dequant",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="quantization.quantize_fp4_indexer_tensor",
        backend=KernelBackend.TRITON,
        target=(
            "sglang.kernels.ops.quantization.fp4_indexer_quant"
            ":quantize_fp4_indexer_tensor"
        ),
    )
)

register_kernel(
    KernelSpec(
        op="quantization.downcast_to_mxfp4",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.quantization.sail_mxfp4:downcast_to_mxfp4",
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(8, 9))}),
    )
)

register_kernel(
    KernelSpec(
        op="quantization.preprocess_mxfp4_w4a16_mma_scales",
        backend=KernelBackend.TORCH,
        target=(
            "sglang.kernels.ops.quantization.sail_mxfp4"
            ":preprocess_mxfp4_w4a16_mma_scales"
        ),
    )
)

# act_quant also has a TileLang implementation (act_quant_tilelang, used on HIP);
# KernelBackend has no TileLang provenance, so only the Triton one is inventoried.
register_kernel(
    KernelSpec(
        op="quantization.act_quant",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.quantization.act_quant_triton:act_quant",
    )
)
register_kernel(
    KernelSpec(
        op="quantization.split_fp32_to_bf16x3",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.quantization.bf16x3_split:split_fp32_to_bf16x3",
        capabilities=CUDA_ONLY,
    )
)


# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
_MUSE_SPARK_GFX950_KERNELS = [
    (
        "mxfp4_quant_rows",
        "mxfp4_quant_rows",
        "per-row MXFP4 (E8M0 per 32) activation quant, runtime M",
    ),
]
for _mod, _fn, _desc in _MUSE_SPARK_GFX950_KERNELS:
    register_kernel(
        KernelSpec(
            op=f"quantization.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.quantization.{_mod}:{_fn}",
            capabilities=frozenset({CapabilityRequirement.HIP}),
        )
    )
del _mod, _fn, _desc
register_kernel(
    KernelSpec(
        op="quantization.inkling2_mxfp8_weight_scales_sm120",
        backend=KernelBackend.TORCH,
        target="sglang.kernels.ops.quantization.inkling2_mxfp8_scales_sm120:mxfp8_weight_scales",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))}
        ),
    )
)
# E4M3 rows with one FP32 scale per (token, head), grouped by rank for a Ulysses
# all-to-all (multimodal_gen's FP8 exchange).
for _fn in ("quantize_records", "dequantize_records"):
    register_kernel(
        KernelSpec(
            op=f"quantization.ulysses_fp8_{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.quantization.ulysses_fp8:{_fn}",
            capabilities=CUDA_ONLY,
        )
    )
del _fn
