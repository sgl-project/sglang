"""Quantization kernels (per-token / per-token-group FP8 & INT8)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CUDA_SM12X,
    CUDA_SM89_PLUS,
    HIP_ONLY,
    KernelBackend,
    KernelSpec,
)

if TYPE_CHECKING:
    import torch

_register_op(
    "quantization.groupwise_int8_dequant", KernelBackend.TRITON, capabilities=CUDA_ONLY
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

_register_op(
    "quantization.per_token_group_quant", KernelBackend.JIT, capabilities=CUDA_ONLY
)

for _name in ("pack_moe_fp8", "unpack_moe_fp8"):
    _register_op(
        f"quantization.{_name}",
        KernelBackend.TRITON,
        module="moe_fp8_packet",
        capabilities=CUDA_ONLY,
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


__all__ = [
    "sgl_per_token_quant_fp8",
    "sgl_per_token_group_quant_8bit",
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
    _register_op(f"quantization.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

_register_op(
    "quantization.dequant_rowwise_fp8_weight",
    KernelBackend.TRITON,
    module="rowwise_fp8_dequant",
    capabilities=CUDA_ONLY,
)
_register_op(
    "quantization.mxfp8_quantize_swizzled",
    KernelBackend.TRITON,
    module="mxfp8_swizzled_triton",
    capabilities=CUDA_ONLY,
)
_register_op(
    "quantization.mxfp8_group_quant", KernelBackend.JIT, capabilities=CUDA_ONLY
)
_register_op("quantization.mxfp4_dequant", KernelBackend.JIT, capabilities=CUDA_ONLY)
_register_op(
    "quantization.quantize_fp4_indexer_tensor",
    KernelBackend.TRITON,
    module="fp4_indexer_quant",
)
_register_op(
    "quantization.downcast_to_mxfp4",
    KernelBackend.TRITON,
    module="sail_mxfp4",
    capabilities=CUDA_SM89_PLUS,
)
_register_op(
    "quantization.preprocess_mxfp4_w4a16_mma_scales",
    KernelBackend.TORCH,
    module="sail_mxfp4",
)

# act_quant also has a TileLang implementation (act_quant_tilelang, used on HIP);
# KernelBackend has no TileLang provenance, so only the Triton one is inventoried.
_register_op("quantization.act_quant", KernelBackend.TRITON, module="act_quant_triton")
_register_op(
    "quantization.split_fp32_to_bf16x3",
    KernelBackend.TRITON,
    module="bf16x3_split",
    capabilities=CUDA_ONLY,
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
    _register_op(
        f"quantization.{_fn}", KernelBackend.TRITON, module=_mod, capabilities=HIP_ONLY
    )
del _mod, _fn, _desc
register_kernel(
    KernelSpec(
        op="quantization.inkling2_mxfp8_weight_scales_sm120",
        backend=KernelBackend.TORCH,
        target="sglang.kernels.ops.quantization.inkling2_mxfp8_scales_sm120:mxfp8_weight_scales",
        capabilities=CUDA_SM12X,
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
