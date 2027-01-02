"""GEMM and fused-GEMM kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Tuple

from sglang.kernels import spec
from sglang.kernels.fused_op import BaseFusedOp, register_fused_op
from sglang.kernels.registry import register_op
from sglang.kernels.selector import _platform, get_kernel
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

if TYPE_CHECKING:
    import torch

    from sglang.kernels.ops.gemm.cutedsl_dual_gemm import DualGemmQuantMode
    from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput

_SM120 = frozenset({CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 0))})
_KDA_PACKAGE = "sglang.kernels.kda_kernels"

register_op(
    "gemm.low_latency_mxfp8_linear",
    KernelBackend.PLUGIN,
    spec.CUDA_SM10X,
    target="sglang.kernels.plugin_kernels.nvidia.deepseek_v41.mxfp8:low_latency_mxfp8_linear",
)


def low_latency_mxfp8_supported() -> bool:
    from sglang.kernels.plugin_kernels.nvidia.deepseek_v41 import mxfp8

    return mxfp8.low_latency_mxfp8_supported()


def low_latency_mxfp8_linear(
    x: torch.Tensor | Mxfp8SwizzledInput,
    weight: torch.Tensor,
    weight_scale: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    return get_kernel("gemm.low_latency_mxfp8_linear", KernelBackend.PLUGIN)(
        x, weight, weight_scale
    )


for _name, _backend in (
    ("linear_bf16_quack", KernelBackend.CUTE_DSL),
    ("linear_bf16_cublaslt", KernelBackend.FLASHINFER),
):
    register_op(
        "gemm.linear_bf16",
        _backend,
        _SM120,
        target=f"sglang.kernels.ops.gemm.sm120_bf16:{_name}",
    )
del _name, _backend

for _name in ("npu_w8a8_block_fp8_linear", "npu_w8a8_block_fp8_grouped_matmul"):
    register_op(
        f"gemm.{_name}",
        KernelBackend.TORCH_NPU,
        module="npu_block_fp8",
        capabilities=frozenset({CapabilityRequirement.NPU}),
    )
del _name

register_op(
    "gemm.fp8_scaled_mm_cpu",
    KernelBackend.AOT,
    frozenset({CapabilityRequirement.CPU}),
    target="sglang.kernels.ops.gemm:fp8_scaled_mm_cpu",
)


def fp8_scaled_mm_cpu(x, weight, scales, block_size, bias, input_scale=None):
    import sgl_kernel  # noqa: F401
    import torch

    return torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
        x, weight, scales, block_size, bias, x.dtype, True, input_scale
    )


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
    capabilities = {KernelBackend.AOT: spec.CUDA_ONLY}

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

register_op(
    "gemm.fp8_scaled_mm_out",
    KernelBackend.AOT,
    spec.CUDA_SM89_PLUS,
    target="sgl_kernel:fp8_scaled_mm_out",
)
register_op(
    "gemm.dual_gemm_swiglu",
    KernelBackend.CUTE_DSL,
    spec.CUDA_SM10X,
    module="cutedsl_dual_gemm",
)
# Same contract as gemm.dual_gemm_swiglu; a separate op because the registry holds one spec per (op, backend).
register_op("gemm.quack_swiglu_gemm", KernelBackend.CUTE_DSL, _SM120)
register_op(
    "gemm.dual_gemm_swiglu_fp8",
    KernelBackend.CUTE_DSL,
    spec.CUDA_SM10X,
    module="cutedsl_dual_gemm",
)
register_op(
    "gemm.nvfp4_gemm_swiglu_nvfp4_quant", KernelBackend.CUTE_DSL, spec.CUDA_SM100_PLUS
)
register_op(
    "gemm.bmm_fp8",
    KernelBackend.FLASHINFER,
    spec.CUDA_ONLY,
    module="flashinfer_bmm_fp8",
)
register_op("gemm.dsv3_fused_a_gemm", KernelBackend.JIT, spec.CUDA_ONLY)
register_op(
    "gemm.dsv3_fused_a_gemm_fp8",
    KernelBackend.JIT,
    spec.CUDA_SM10X,
    module="dsv3_fused_a_gemm",
)
register_op(
    "gemm.tiny_gemm",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.gemm.tiny_gemm:tiny_gemm_bf16",
)
register_op(
    "gemm.qwen3x_nvfp4",
    KernelBackend.KDA,
    _SM120,
    target=f"{_KDA_PACKAGE}.qwen3x_nvfp4_gemm:try_qwen3x_nvfp4_gemm",
)
register_op(
    "gemm.sm120_fp8_linear",
    KernelBackend.KDA,
    spec.CUDA_SM12X,
    target=f"{_KDA_PACKAGE}.sm120_fp8:try_sm120_fp8_linear",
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


def fp8_scaled_mm_out(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write the CUDA AOT FP8 matmul result directly into ``out`` and return it.

    The [M, N] buffer determines the output dtype (FP16 or BF16). It must be
    contiguous, 16-byte aligned, and must not overlap any input.
    """
    return get_kernel("gemm.fp8_scaled_mm_out", KernelBackend.AOT)(
        mat_a, mat_b, scales_a, scales_b, bias, out=out
    )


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
    "fp8_scaled_mm_cpu",
    "fp8_scaled_mm_out",
    "kimi_k3_tiny_gemm",
    "low_latency_mxfp8_linear",
    "low_latency_mxfp8_supported",
    "npu_w8a8_block_fp8_grouped_matmul",
    "npu_w8a8_block_fp8_linear",
    "try_qwen3x_nvfp4_gemm",
    "try_sm120_fp8_linear",
]


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "gemm.linear_bf16_fp32",
    KernelBackend.TORCH,
    target="sglang.kernels.ops.gemm.bf16_fp32:_linear_bf16_fp32_cublas",
)
for _op in (
    "gemm.wo_a_bf16_gemv",
    "gemm.wo_a_bf16_small_batch",
    "gemm.wo_a_bf16_small_batch_mxfp8",
):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="dsv4_wo_a")
del _op
register_op(
    "gemm.wo_a_einsum_mxfp8_sm103",
    KernelBackend.JIT,
    frozenset({CapabilityRequirement.cuda(min_sm=(10, 3), max_sm=(10, 3))}),
    module="dsv4_wo_a_einsum_sm103",
)
register_op(
    "gemm.hopper_bf16_gemv",
    KernelBackend.JIT,
    capabilities=spec.CUDA_SM90_ONLY | spec.CUDA_SM12X,
)
register_op(
    "gemm.sm12x_bf16_gemv",
    KernelBackend.FLASHINFER,
    spec.CUDA_SM12X,
    target="sglang.kernels.ops.gemm.sm12x_bf16_gemv:b12x_bf16_gemv",
)
register_op("gemm.sm12x_bf16_gemv", KernelBackend.TRITON, spec.CUDA_SM12X)
register_op(
    "gemm.sm12x_bf16_gemv_3src",
    KernelBackend.TRITON,
    spec.CUDA_SM12X,
    module="sm12x_bf16_gemv",
)
# gfx950 DeepSeek-V4 attention block-fp8 GEMM variants over aiter (bit-equal to its dispatch).
for _fn in ("wqkv_a_split_k_partials", "prefill_tile_gemm"):
    register_op(
        f"gemm.dsv4_attn_{_fn}",
        KernelBackend.AITER,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip:{_fn}",
    )
del _fn
for _name, _backend, _module in (
    ("nvfp4_expert_matmul", KernelBackend.FLASHINFER, "grouped"),
    ("mxfp8_expert_matmul", KernelBackend.FLASHINFER, "grouped"),
    ("nvfp4_expert_matmul_lowm_scaled", KernelBackend.JIT, "moe_gemm_lowm"),
    ("mxfp8_expert_matmul_lowm", KernelBackend.JIT, "moe_gemm_lowm"),
):
    register_op(
        f"gemm.inkling2_{_name}_sm120",
        _backend,
        spec.CUDA_SM12X,
        target=f"sglang.kernels.ops.gemm.inkling2_{_module}_sm120:{_name}",
    )
del _name, _backend, _module
register_op(
    "gemm.fp8_blockwise_scaled_mm",
    KernelBackend.JIT,
    spec.CUDA_SM12X,
    module="fp8_blockwise_gemm",
)
# Mirrors SUPPORTED_CAPABILITIES in ops.gemm.convrot_int8 (pinned by a test).
_CONVROT_INT8 = frozenset(
    CapabilityRequirement.cuda(min_sm=sm, max_sm=sm)
    for sm in ((9, 0), (10, 0), (12, 0), (12, 1))
)
for _op in (
    "gemm.convrot_rotate_quantize_activation",
    "gemm.convrot_int8_fused_linear",
    "gemm.convrot_int8_linear_prequant",
):
    register_op(_op, KernelBackend.JIT, _CONVROT_INT8, module="convrot_int8")
del _op
register_op("gemm.sm120_fp8_gemv", KernelBackend.JIT, spec.CUDA_SM12X)
register_op(
    "gemm.nvfp4_moe_mtp_mma", KernelBackend.JIT, _SM120, module="sm120_nvfp4_moe"
)
register_op(
    "gemm.sm120_nvfp4_moe",
    KernelBackend.JIT,
    _SM120,
    target="sglang.kernels.ops.gemm.sm120_nvfp4_moe:try_nvfp4_moe",
)
register_op(
    "gemm.gptq_marlin_gemm", KernelBackend.JIT, spec.CUDA_ONLY, module="gptq_marlin"
)
register_op(
    "gemm.rel_proj_small_t",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    module="inkling_rel_proj",
)
register_op("gemm.fused_hc_mix", KernelBackend.TRITON, spec.CUDA_ONLY, module="hc_mix")
for _fn in ("hc_fused_mix", "hc_apply_inject"):
    register_op(
        f"gemm.{_fn}", KernelBackend.FLYDSL, spec.HIP_ONLY, module="hc_fused_flydsl"
    )
del _fn
for _op, _backend, _caps in (
    ("gemm.w8a8_block_fp8_matmul_triton", KernelBackend.TRITON, spec.CUDA_OR_HIP),
    (
        "gemm.w8a8_block_fp8_matmul_deepgemm",
        KernelBackend.DEEPGEMM,
        spec.CUDA_SM90_PLUS,
    ),
    ("gemm.w8a8_mxfp8_matmul_deepgemm", KernelBackend.DEEPGEMM, spec.CUDA_SM100_PLUS),
):
    register_op(_op, _backend, _caps, module="fp8_kernel")
del _op, _backend, _caps
register_op("gemm.triton_scaled_mm", KernelBackend.TRITON, module="fp8_kernel")
register_op("gemm.w8a8_block_int8_matmul", KernelBackend.TRITON, module="int8_kernel")
register_op(
    "gemm.int8_scaled_mm_via_int_mm", KernelBackend.TRITON, module="int8_kernel"
)
register_op(
    "gemm.muse_spark_router_gemv",
    KernelBackend.CUTE_DSL,
    spec.CUDA_SM10X,
    target="sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl:router_gemv_cute",
)
register_op("gemm.router_gemv", KernelBackend.TRITON, spec.CUDA_OR_HIP)
register_op(
    "gemm.router_gemm_bf16x3_cublas",
    KernelBackend.TORCH,
    spec.CUDA_ONLY,
    module="router_gemv",
)


# Muse Spark on gfx950 (MI355X): Triton kernels the ROCm Muse Spark model and the aiter /
# Triton attention backends dispatch to by shape; registered for inventory.
for _mod, _fn in (
    # BF16 small-M split-K GEMM partials in FP32
    ("bf16_splitk_gemm", "bf16_splitk_gemm_partials"),
    # BF16 17..64-row GEMM from a tile-contiguous weight copy
    ("bf16_tiled_small_m_gemm", "tiled_gemm"),
    # bf16 x fp32 router logits GEMV, M <= 64
    ("router_gemm_fp32", "router_gemv_fp32"),
    # bf16 x fp32 router logits, tuned split-K at verify widths
    ("router_gemm_fp32", "router_gemm_tuned"),
    # MoE unpooler GEMM + boundary norms + gated residual
    ("unpool_gemm_norm_residual", "unpool_gemm_norm_residual"),
):
    register_op(f"gemm.{_fn}", KernelBackend.TRITON, spec.HIP_ONLY, module=_mod)
del _mod, _fn
# gfx950 TLX kernels; see "TLX kernel backend" in kernels/README.md.
for _op, _target in (
    ("tlx_linear", "tlx:linear"),
    ("router_gemm_tlx", "router_gemm_fp32:router_gemm_tlx"),
    (
        "unpool_gemm_norm_residual",
        "unpool_gemm_norm_residual:unpool_gemm_norm_residual_tlx",
    ),
):
    register_op(
        f"gemm.{_op}",
        KernelBackend.TLX,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.gemm.{_target}",
    )
del _op, _target
# gfx942: the small-M FP8 block-scale linear with fused activation quant
# that fp8_utils tries before the aiter quant + CK GEMM pair; registered for inventory.
register_op(
    "gemm.smallm_fp8_bs_linear_gfx942",
    KernelBackend.JIT,
    spec.HIP_ONLY,
    target=(
        "sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx942:try_smallm_fp8_bs_linear"
    ),
)
register_op(
    "gemm.project_active_codebook_logits",
    KernelBackend.TRITON,
    spec.CUDA_SM90_ONLY,
    module="codebook_projection",
)
register_op("gemm.hopper_fp8_block_gemv", KernelBackend.JIT, spec.CUDA_SM89_PLUS)
for _fn in ("hopper_fp8_block32_gemv_bf16", "hopper_fp8_block32_gemv_fp8"):
    register_op(
        f"gemm.{_fn}",
        KernelBackend.JIT,
        spec.CUDA_SM90_ONLY,
        module="hopper_fp8_block32_gemv",
    )
del _fn
register_op("gemm.blackwell_fp8_block_gemv", KernelBackend.JIT, spec.CUDA_SM10X)
register_op("gemm.hopper_bf16_tiny_gemv", KernelBackend.JIT, spec.CUDA_SM90_ONLY)
register_op("gemm.router_gate_matvec_cuda", KernelBackend.JIT, spec.CUDA_SM90_ONLY)


for _dtype in ("int8", "w4a8"):
    register_op(
        f"gemm.vidu_s3_{_dtype}_linear",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        target=f"sglang.kernels.ops.gemm.vidu_s3_{_dtype}:{_dtype}_linear",
    )
del _dtype

for _fn in ("hc_norm_mix_sm120", "hc_mix_sm120"):
    register_op(f"gemm.{_fn}", KernelBackend.JIT, _SM120, module="hc_mix_sm120")
del _fn


# DeepSeek-V4 gfx950 attention projections, bound per layer at load by
# srt/models/deepseek_common/amd/deepseek_v4_attn_proj_gfx950.py; each returns None (the
# caller's aiter chain) outside its tuned rows.
for _op, _backend, _target in (
    ("dsv4_wqkv_a_gemm", KernelBackend.TRITON, "dsv4_wqkv_a_gfx950:wqkv_a_gemm"),
    (
        "dsv4_wo_a_bmm_preshuffled",
        KernelBackend.FLYDSL,
        "dsv4_o_proj_gfx950:wo_a_bmm_preshuffled",
    ),
    ("dsv4_wo_b_gemm", KernelBackend.FLYDSL, "dsv4_o_proj_gfx950:wo_b_gemm"),
):
    register_op(
        f"gemm.{_op}",
        _backend,
        spec.HIP_ONLY,
        target=f"sglang.kernels.ops.gemm.{_target}",
    )
del _op, _backend, _target
