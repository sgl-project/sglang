"""GEMM and fused-GEMM kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Tuple

from sglang.kernels.fused_op import BaseFusedOp, register_fused_op
from sglang.kernels.registry import register_kernel
from sglang.kernels.selector import _platform, get_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

if TYPE_CHECKING:
    import torch

    from sglang.kernels.ops.gemm.cutedsl_dual_gemm import DualGemmQuantMode

_SM90 = frozenset({CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))})
_SM120 = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))})
_SM12X = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))})
_SM10X = frozenset({CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 9))})
_KDA_PACKAGE = "sglang.kernels.kda_kernels"

for _name, _backend in (
    ("linear_bf16_quack", KernelBackend.CUTE_DSL),
    ("linear_bf16_cublaslt", KernelBackend.FLASHINFER),
):
    register_kernel(
        KernelSpec(
            op="gemm.linear_bf16",
            backend=_backend,
            target=f"sglang.kernels.ops.gemm.sm120_bf16:{_name}",
            capabilities=_SM120,
        )
    )
del _name, _backend

for _name in ("npu_w8a8_block_fp8_linear", "npu_w8a8_block_fp8_grouped_matmul"):
    register_kernel(
        KernelSpec(
            op=f"gemm.{_name}",
            backend=KernelBackend.TORCH_NPU,
            target=f"sglang.kernels.ops.gemm.npu_block_fp8:{_name}",
            capabilities=frozenset({CapabilityRequirement.NPU}),
        )
    )
del _name


def npu_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ascend arch35 BF16/FP16 Linear with 128x128 FP8 weights and FP32 scales."""
    return get_kernel("gemm.npu_w8a8_block_fp8_linear", KernelBackend.TORCH_NPU)(
        input, weight, weight_scale, bias
    )


def npu_w8a8_block_fp8_grouped_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Ascend arch35 grouped BF16/FP16 input and checkpoint-layout FP8 weights."""
    return get_kernel(
        "gemm.npu_w8a8_block_fp8_grouped_matmul", KernelBackend.TORCH_NPU
    )(input, weight, weight_scale, group_list, group_list_type, output_dtype)


def _prefer_torch_rowwise_fp8(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
) -> bool:
    """Whether Torch's SM90 NVJet kernel wins for this row/column-scaled shape."""
    import torch

    if (
        mat_a.device.type != "cuda"
        or mat_b.device != mat_a.device
        or not hasattr(torch, "_scaled_mm")
        or out_dtype != torch.bfloat16
        or bias is not None
        or mat_a.dtype != torch.float8_e4m3fn
        or mat_b.dtype != torch.float8_e4m3fn
        or mat_a.ndim != 2
        or mat_b.ndim != 2
        or mat_a.stride(1) != 1
        or mat_b.stride(0) != 1
    ):
        return False

    m, k = mat_a.shape
    n = mat_b.shape[1]
    # This path is intentionally row/column scaled, never tensorwise: A has
    # one independent FP32 scale per input row and B one per output column.
    if (
        scales_a.dtype != torch.float32
        or scales_b.dtype != torch.float32
        or scales_a.device != mat_a.device
        or scales_b.device != mat_a.device
        or not scales_a.is_contiguous()
        or not scales_b.is_contiguous()
        or scales_a.numel() != m
        or scales_b.numel() != n
    ):
        return False

    # SM90 benchmarks show repeatable NVJet wins only for large prefill M with
    # either a wide output or a broad down projection. Keep decode, narrow TP8
    # projections, and shapes outside that measured envelope on the AOT kernel.
    return m >= 8192 and ((k >= 4096 and n >= 6144) or (k >= 7168 and n >= 5376))


_SM120_RT_DEPS: Optional[Tuple[object, object, object, bool]] = None


def _get_sm120_rt_deps():
    global _SM120_RT_DEPS
    if _SM120_RT_DEPS is None:
        import torch

        from sglang.srt import batch_invariant_ops, runtime_context

        _SM120_RT_DEPS = (
            torch,
            batch_invariant_ops,
            runtime_context,
            hasattr(torch, "_scaled_mm"),
        )
    return _SM120_RT_DEPS


@lru_cache(maxsize=None)
def _sm120_torch_fp8_max_n(device: torch.device) -> int:
    import torch

    from sglang.srt.utils.device import get_cuda_version

    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (12, 0) or get_cuda_version() < (12, 8):
        return 0
    # Limit 128-column CUTLASS tiles to one third of the available SMs.
    return props.multi_processor_count // 3 * 128


def _prefer_sm120_torch_rowwise_fp8(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
) -> bool:
    """Whether Torch's SM120 cuBLASLt kernel wins for this small-M rowwise shape."""
    if bias is not None or mat_a.ndim != 2 or mat_b.ndim != 2:
        return False
    m, k = mat_a.shape
    n = mat_b.shape[1]
    if m <= 0 or m > 128 or k < 4096 or n < 1536:
        return False

    dev = mat_a.device
    if dev.type != "cuda":
        return False
    max_n = _sm120_torch_fp8_max_n(dev)
    if max_n <= 0 or n > max_n:
        return False

    torch, batch_invariant_ops, runtime_context, has_scaled_mm = _get_sm120_rt_deps()
    if (
        not has_scaled_mm
        or (out_dtype is not torch.bfloat16 and out_dtype is not torch.float16)
        or mat_b.device != dev
        or mat_a.dtype is not torch.float8_e4m3fn
        or mat_b.dtype is not torch.float8_e4m3fn
        or scales_a.dtype is not torch.float32
        or scales_b.dtype is not torch.float32
        or scales_a.device != dev
        or scales_b.device != dev
        or scales_a.shape != (m, 1)
        or scales_b.numel() != n
        or not mat_a.is_contiguous()
        or mat_b.stride(0) != 1
        or (n > 1 and mat_b.stride(1) != k)
        or not scales_a.is_contiguous()
        or not scales_b.is_contiguous()
        or torch.compiler.is_compiling()
        or batch_invariant_ops.is_batch_invariant_mode_enabled()
    ):
        return False

    try:
        deterministic = runtime_context.get_exec().deterministic
        if (
            deterministic.enable_deterministic_inference
            or deterministic.rl_on_policy_target is not None
        ):
            return False
    except ValueError:
        pass
    return True


class Fp8ScaledMMOp(BaseFusedOp):
    """FP8 GEMM with independent per-row A and per-column B scales."""

    op = "gemm.fp8_scaled_mm"
    priority = (KernelBackend.AOT, KernelBackend.TORCH)
    capabilities = {KernelBackend.AOT: CUDA_ONLY}

    def backend_eligible(
        self,
        backend: KernelBackend,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scales_a: torch.Tensor,
        scales_b: torch.Tensor,
        out_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
    ) -> bool:
        # The torch path is a measured SM90/SM120 win for some shapes, not a
        # capability limit; elsewhere the AOT kernel always runs.
        if backend is KernelBackend.AOT:
            plat = _platform()
            if plat.device_type == "cuda":
                if plat.cuda_arch_major == 12 and plat.cuda_arch_minor == 0:
                    return not _prefer_sm120_torch_rowwise_fp8(
                        mat_a, mat_b, scales_a, scales_b, out_dtype, bias
                    )
                if plat.cuda_arch_major == 9 and plat.cuda_arch_minor == 0:
                    return not _prefer_torch_rowwise_fp8(
                        mat_a, mat_b, scales_a, scales_b, out_dtype, bias
                    )
                return True
        return super().backend_eligible(
            backend, mat_a, mat_b, scales_a, scales_b, out_dtype, bias
        )

    def forward_native(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scales_a: torch.Tensor,
        scales_b: torch.Tensor,
        out_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        torch = _get_sm120_rt_deps()[0]
        m, n = mat_a.shape[0], mat_b.shape[1]
        scale_a = (
            scales_a
            if scales_a.shape == (m, 1)
            else (scales_a.reshape(m, 1) if scales_a.numel() == m else scales_a)
        )
        scale_b = (
            scales_b
            if scales_b.shape == (1, n)
            else (scales_b.reshape(1, n) if scales_b.numel() == n else scales_b)
        )
        plat = _platform()
        use_fast_accum = not (
            plat.device_type == "cuda"
            and plat.cuda_arch_major == 12
            and plat.cuda_arch_minor == 0
        )
        return torch._scaled_mm(
            mat_a,
            mat_b,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=out_dtype,
            bias=bias,
            use_fast_accum=use_fast_accum,
        )

    def forward_aot(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scales_a: torch.Tensor,
        scales_b: torch.Tensor,
        out_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import sgl_kernel

        return sgl_kernel.fp8_scaled_mm(
            mat_a, mat_b, scales_a, scales_b, out_dtype, bias
        )


_FP8_SCALED_MM = register_fused_op(Fp8ScaledMMOp(), __name__, "_FP8_SCALED_MM")

register_kernel(
    KernelSpec(
        op="gemm.dual_gemm_swiglu",
        backend=KernelBackend.CUTE_DSL,
        target="sglang.kernels.ops.gemm.cutedsl_dual_gemm:dual_gemm_swiglu",
        capabilities=_SM10X,
    )
)
# Same contract as gemm.dual_gemm_swiglu; a separate op because the registry holds one spec per (op, backend).
register_kernel(
    KernelSpec(
        op="gemm.quack_swiglu_gemm",
        backend=KernelBackend.CUTE_DSL,
        target="sglang.kernels.ops.gemm.quack_swiglu_gemm:quack_swiglu_gemm",
        capabilities=_SM120,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.dual_gemm_swiglu_fp8",
        backend=KernelBackend.CUTE_DSL,
        target="sglang.kernels.ops.gemm.cutedsl_dual_gemm:dual_gemm_swiglu_fp8",
        capabilities=_SM10X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.nvfp4_gemm_swiglu_nvfp4_quant",
        backend=KernelBackend.CUTE_DSL,
        target=(
            "sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant"
            ":nvfp4_gemm_swiglu_nvfp4_quant"
        ),
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(10, 0))}),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.bmm_fp8",
        backend=KernelBackend.FLASHINFER,
        target="sglang.kernels.ops.gemm.flashinfer_bmm_fp8:bmm_fp8",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.dsv3_fused_a_gemm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.dsv3_fused_a_gemm:dsv3_fused_a_gemm",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.dsv3_fused_a_gemm_fp8",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.dsv3_fused_a_gemm:dsv3_fused_a_gemm_fp8",
        capabilities=_SM10X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.tiny_gemm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.tiny_gemm:tiny_gemm_bf16",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.qwen3x_nvfp4",
        backend=KernelBackend.KDA,
        target=f"{_KDA_PACKAGE}.qwen3x_nvfp4_gemm:try_qwen3x_nvfp4_gemm",
        capabilities=_SM120,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm120_fp8_linear",
        backend=KernelBackend.KDA,
        target=f"{_KDA_PACKAGE}.sm120_fp8:try_sm120_fp8_linear",
        capabilities=_SM12X,
    )
)


def fp8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP8 matmul with per-row A and per-column B scales."""
    return _FP8_SCALED_MM(mat_a, mat_b, scales_a, scales_b, out_dtype, bias)


def dual_gemm_swiglu_fp8(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    x_scale: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    output_scale: Optional[torch.Tensor] = None,
    quant_mode: Optional[DualGemmQuantMode] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse FP8 gate/up projections, SwiGLU, and activation quantization."""
    if quant_mode is None:
        from .cutedsl_dual_gemm import DualGemmQuantMode

        quant_mode = DualGemmQuantMode.DYNAMIC_PER_TOKEN
    return get_kernel("gemm.dual_gemm_swiglu_fp8", KernelBackend.CUTE_DSL)(
        x,
        gate_up_weight,
        x_scale,
        gate_up_weight_scale,
        output_scale,
        quant_mode,
    )


def dual_gemm_swiglu(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
) -> torch.Tensor:
    """Fuse BF16/FP16 gate/up projections followed by SwiGLU."""
    return get_kernel("gemm.dual_gemm_swiglu", KernelBackend.CUTE_DSL)(
        x, gate_up_weight
    )


def dual_gemm_swiglu_quack(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
) -> torch.Tensor:
    """SM120 BF16 gate/up projection with SwiGLU in the GEMM epilogue (QuACK)."""
    return get_kernel("gemm.quack_swiglu_gemm", KernelBackend.CUTE_DSL)(
        x, gate_up_weight
    )


def bmm_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched (3D) per-tensor-scale FP8 matmul, via flashinfer's cuBLAS backend."""
    return get_kernel("gemm.bmm_fp8", KernelBackend.FLASHINFER)(
        A, B, A_scale, B_scale, dtype, out
    )


def try_qwen3x_nvfp4_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_sf: Optional[torch.Tensor],
    weight_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    out_features: int,
) -> torch.Tensor | None:
    """Run the validated SM120 fast path, or return ``None`` for fallback."""
    return get_kernel("gemm.qwen3x_nvfp4", KernelBackend.KDA)(
        input, weight, input_sf, weight_sf, alpha, out_dtype, out_features
    )


def try_sm120_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: Optional[torch.Tensor],
    output_scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor | None:
    """Run the best validated SM12x FP8 small-batch path, or return ``None``."""
    return get_kernel("gemm.sm120_fp8_linear", KernelBackend.KDA)(
        input,
        weight,
        input_scale,
        output_scale,
        bias,
    )


def kimi_k3_tiny_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Shape-tuned tiny GEMM for Kimi-K3, with the existing torch fallback."""
    from .kimi_k3 import kimi_k3_tiny_gemm as impl

    return impl(x, w)


__all__ = [
    "Fp8ScaledMMOp",
    "bmm_fp8",
    "dual_gemm_swiglu",
    "dual_gemm_swiglu_fp8",
    "dual_gemm_swiglu_quack",
    "fp8_scaled_mm",
    "kimi_k3_tiny_gemm",
    "npu_w8a8_block_fp8_grouped_matmul",
    "npu_w8a8_block_fp8_linear",
    "try_qwen3x_nvfp4_gemm",
    "try_sm120_fp8_linear",
]


# Public entry points inventoried by logical operator group (RFC #29630).
register_kernel(
    KernelSpec(
        op="gemm.linear_bf16_fp32",
        backend=KernelBackend.TORCH,
        target="sglang.kernels.ops.gemm.bf16_fp32:_linear_bf16_fp32_cublas",
    )
)
register_kernel(
    KernelSpec(
        op="gemm.wo_a_bf16_gemv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.dsv4_wo_a:wo_a_bf16_gemv",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.wo_a_bf16_small_batch",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.dsv4_wo_a:wo_a_bf16_small_batch",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.wo_a_bf16_small_batch_mxfp8",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.dsv4_wo_a:wo_a_bf16_small_batch_mxfp8",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.hopper_bf16_gemv",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.hopper_bf16_gemv:hopper_bf16_gemv",
        capabilities=_SM90 | _SM12X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm12x_bf16_gemv",
        backend=KernelBackend.FLASHINFER,
        target="sglang.kernels.ops.gemm.sm12x_bf16_gemv:b12x_bf16_gemv",
        capabilities=_SM12X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm12x_bf16_gemv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.sm12x_bf16_gemv:sm12x_bf16_gemv",
        capabilities=_SM12X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm12x_bf16_gemv_3src",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.sm12x_bf16_gemv:sm12x_bf16_gemv_3src",
        capabilities=_SM12X,
    )
)
for _name, _backend in (
    ("nvfp4_expert_matmul", KernelBackend.FLASHINFER),
    ("mxfp8_expert_matmul", KernelBackend.FLASHINFER),
):
    register_kernel(
        KernelSpec(
            op=f"gemm.inkling2_{_name}_sm120",
            backend=_backend,
            target=f"sglang.kernels.ops.gemm.inkling2_grouped_sm120:{_name}",
            capabilities=_SM12X,
        )
    )
del _name, _backend
for _name in (
    "nvfp4_expert_matmul_lowm_scaled",
    "mxfp8_expert_matmul_lowm",
):
    register_kernel(
        KernelSpec(
            op=f"gemm.inkling2_{_name}_sm120",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.gemm.inkling2_moe_gemm_lowm_sm120:{_name}",
            capabilities=_SM12X,
        )
    )
del _name
register_kernel(
    KernelSpec(
        op="gemm.fp8_blockwise_scaled_mm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.fp8_blockwise_gemm:fp8_blockwise_scaled_mm",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))}
        ),
    )
)
# Mirrors SUPPORTED_CAPABILITIES in ops.gemm.convrot_int8 (pinned by a test).
_CONVROT_INT8 = frozenset(
    CapabilityRequirement.cuda(min_sm=sm, max_sm=sm)
    for sm in ((9, 0), (10, 0), (12, 0), (12, 1))
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_rotate_quantize_activation",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_int8:convrot_rotate_quantize_activation",
        capabilities=_CONVROT_INT8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_int8_fused_linear",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_int8:convrot_int8_fused_linear",
        capabilities=_CONVROT_INT8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_int8_linear_prequant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_int8:convrot_int8_linear_prequant",
        capabilities=_CONVROT_INT8,
    )
)
# Mirrors SUPPORTED_CAPABILITIES in ops.gemm.convrot_fp8 (pinned by a test).
_CONVROT_FP8 = frozenset(
    CapabilityRequirement.cuda(min_sm=sm, max_sm=sm) for sm in ((10, 0), (10, 3))
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_rotate_quantize_activation",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_rotate_quantize_activation",
        capabilities=_CONVROT_FP8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_fused_linear",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_fused_linear",
        capabilities=_CONVROT_FP8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_linear_prequant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_linear_prequant",
        capabilities=_CONVROT_FP8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_zimage_qk_norm_rope_prequant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_zimage_qk_norm_rope_prequant",
        # Built for CC 10.3 only (convrot_fp8_zimage_qk_fold_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_zimage_qkv_norm_rope_prequant",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_zimage_qkv_norm_rope_prequant",
        # Built for CC 10.3 only (convrot_fp8_zimage_qk_fold_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_gemm_cutlass",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_gemm_cutlass",
        capabilities=_CONVROT_FP8,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_rotate_quantize_gated",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_rotate_quantize_gated",
        # Built for CC 10.3 only (convrot_fp8_gated_prologue_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_rotate_quantize_layernorm_scale",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_rotate_quantize_layernorm_scale",
        # Built for CC 10.3 only (convrot_fp8_layernorm_scale_prologue_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_rotate_quantize_rmsnorm_scale",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_rotate_quantize_rmsnorm_scale",
        # Built for CC 10.3 only (convrot_fp8_rmsnorm_scale_prologue_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_fused_linear_gated",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_fused_linear_gated",
        # Built for CC 10.3 only (convrot_fp8_gated_prologue_supported).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_gemm_cutlass_residual",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_gemm_cutlass_residual",
        # Built for CC 10.3 only (convrot_fp8_gemm_folds_residual).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_fused_linear_residual",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_fused_linear_residual",
        # Built for CC 10.3 only (convrot_fp8_gemm_folds_residual).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.convrot_fp8_fused_linear_gated_residual",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.convrot_fp8:convrot_fp8_fused_linear_gated_residual",
        # Built for CC 10.3 only (convrot_fp8_gemm_folds_residual).
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm120_fp8_gemv",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.sm120_fp8_gemv:sm120_fp8_gemv",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.nvfp4_moe_mtp_mma",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.sm120_nvfp4_moe:nvfp4_moe_mtp_mma",
        capabilities=_SM120,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.sm120_nvfp4_moe",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.sm120_nvfp4_moe:try_nvfp4_moe",
        capabilities=_SM120,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.gptq_marlin_gemm",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.gptq_marlin:gptq_marlin_gemm",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.rel_proj_small_t",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.inkling_rel_proj:rel_proj_small_t",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.fused_hc_mix",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.hc_mix:fused_hc_mix",
        capabilities=CUDA_ONLY,
    )
)
for _fn in ("hc_fused_mix", "hc_apply_inject"):
    register_kernel(
        KernelSpec(
            op=f"gemm.{_fn}",
            backend=KernelBackend.FLYDSL,
            target=f"sglang.kernels.ops.gemm.hc_fused_flydsl:{_fn}",
            capabilities=frozenset({CapabilityRequirement.HIP}),
        )
    )
del _fn
register_kernel(
    KernelSpec(
        op="gemm.w8a8_block_fp8_matmul_triton",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.fp8_kernel:w8a8_block_fp8_matmul_triton",
        capabilities=frozenset({CapabilityRequirement.CUDA, CapabilityRequirement.HIP}),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.w8a8_block_fp8_matmul_deepgemm",
        backend=KernelBackend.DEEPGEMM,
        target="sglang.kernels.ops.gemm.fp8_kernel:w8a8_block_fp8_matmul_deepgemm",
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(9, 0))}),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.w8a8_mxfp8_matmul_deepgemm",
        backend=KernelBackend.DEEPGEMM,
        target="sglang.kernels.ops.gemm.fp8_kernel:w8a8_mxfp8_matmul_deepgemm",
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(10, 0))}),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.triton_scaled_mm",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.fp8_kernel:triton_scaled_mm",
    )
)
register_kernel(
    KernelSpec(
        op="gemm.w8a8_block_int8_matmul",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.int8_kernel:w8a8_block_int8_matmul",
    )
)
register_kernel(
    KernelSpec(
        op="gemm.int8_scaled_mm_via_int_mm",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.int8_kernel:int8_scaled_mm_via_int_mm",
    )
)
register_kernel(
    KernelSpec(
        op="gemm.muse_spark_router_gemv",
        backend=KernelBackend.CUTE_DSL,
        target="sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl:router_gemv_cute",
        capabilities=_SM10X,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.router_gemv",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.router_gemv:router_gemv",
        capabilities=frozenset({CapabilityRequirement.CUDA, CapabilityRequirement.HIP}),
    )
)
register_kernel(
    KernelSpec(
        op="gemm.router_gemm_bf16x3_cublas",
        backend=KernelBackend.TORCH,
        target="sglang.kernels.ops.gemm.router_gemv:router_gemm_bf16x3_cublas",
        capabilities=CUDA_ONLY,
    )
)


# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
_MUSE_SPARK_GFX950_KERNELS = [
    (
        "bf16_splitk_gemm",
        "bf16_splitk_gemm_partials",
        "BF16 small-M split-K GEMM partials in FP32",
    ),
    (
        "bf16_tiled_small_m_gemm",
        "tiled_gemm",
        "BF16 17..64-row GEMM from a tile-contiguous weight copy",
    ),
    ("router_gemm_fp32", "router_gemv_fp32", "bf16 x fp32 router logits GEMV, M <= 64"),
    (
        "router_gemm_fp32",
        "router_gemm_tuned",
        "bf16 x fp32 router logits, tuned split-K at verify widths",
    ),
    (
        "unpool_gemm_norm_residual",
        "unpool_gemm_norm_residual",
        "MoE unpooler GEMM + boundary norms + gated residual",
    ),
]
for _mod, _fn, _desc in _MUSE_SPARK_GFX950_KERNELS:
    register_kernel(
        KernelSpec(
            op=f"gemm.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.gemm.{_mod}:{_fn}",
            capabilities=frozenset({CapabilityRequirement.HIP}),
        )
    )
del _mod, _fn, _desc
# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
for _op, _target in (
    ("tlx_linear", "tlx:linear"),
    ("router_gemm_tlx", "router_gemm_fp32:router_gemm_tlx"),
    (
        "unpool_gemm_norm_residual",
        "unpool_gemm_norm_residual:unpool_gemm_norm_residual_tlx",
    ),
):
    register_kernel(
        KernelSpec(
            op=f"gemm.{_op}",
            backend=KernelBackend.TLX,
            target=f"sglang.kernels.ops.gemm.{_target}",
            capabilities=frozenset({CapabilityRequirement.HIP}),
        )
    )
del _op, _target
register_kernel(
    KernelSpec(
        op="gemm.project_active_codebook_logits",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.codebook_projection:project_active_codebook_logits",
        capabilities=_SM90,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.hopper_fp8_block_gemv",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.hopper_fp8_block_gemv:hopper_fp8_block_gemv",
        capabilities=_SM90,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.hopper_bf16_tiny_gemv",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv:hopper_bf16_tiny_gemv",
        capabilities=_SM90,
    )
)
register_kernel(
    KernelSpec(
        op="gemm.router_gate_matvec_cuda",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.gemm.router_gate_matvec_cuda:router_gate_matvec_cuda",
        capabilities=_SM90,
    )
)


register_kernel(
    KernelSpec(
        op="gemm.vidu_s3_int8_linear",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.vidu_s3_int8:int8_linear",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="gemm.vidu_s3_w4a8_linear",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.gemm.vidu_s3_w4a8:w4a8_linear",
        capabilities=CUDA_ONLY,
    )
)
