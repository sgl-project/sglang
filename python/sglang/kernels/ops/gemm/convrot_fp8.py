"""ConvRot FP8 e4m3 W8A8 linear (arXiv:2512.03673), JIT-compiled for the local GPU.

One JIT entry rotates a BF16 activation group-wise with the regular Hadamard
and quantizes it per row to FP8 e4m3 (scale = row absmax / 448); the same op is
the online transform for the [N, K] weight. The GEMM, with the per-row x
per-column dequant and the bias fused into its epilogue, is a second JIT module:
the convrot_int8 CUTLASS tcgen05 kernel with e4m3 operands (kind::f8f6f4, fp32
accumulate) and a tile table keyed on (M, N). The fused linear is one entry
of the GEMM module, which also holds the rotate kernels, so it crosses the FFI
once; that, and the fused forms being stages of its prologue and epilogue, is
why it is not the AOT gemm.fp8_scaled_mm, which has the same GEMM contract. A
third module, built for CC 10.3 targets only, is that GEMM with
Z-Image's q / k norm and RoPE in its epilogue. The modules compile once per
machine on first use and are cached by the JIT.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import CompileArch, resolve_compile_arch
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Exact compute capabilities the ops are compiled and tuned for. The rotate
# kernel would build for CC 9.0 and 12.x as well, but nothing has run there; the
# quant method reports the reason.
SUPPORTED_CAPABILITIES: frozenset[tuple[int, int]] = frozenset({(10, 0), (10, 3)})
# Hadamard group widths the rotate kernel is instantiated for.
GROUP_SIZES: tuple[int, ...] = (64, 128, 256, 512)
E4M3 = torch.float8_e4m3fn

TILE_AUTO = -1
RASTER_HEURISTIC, RASTER_ALONG_M, RASTER_ALONG_N = 0, 1, 2
# Gated prologues of the rotate kernel (Prologue in convrot_fp8_prologue.cuh),
# pinned by the registered test. SILU_MUL is F.silu(gate) * up in BF16 (the SiLU
# is rounded before the multiply); SILU_MUL_FAST is silu_and_mul of
# ops/activation (fast-math sigmoid, one rounding).
PROLOGUE_SILU_MUL, PROLOGUE_SILU_MUL_FAST = 2, 3
# The row prologue of convrot_fp8_rotate_quantize_layernorm_scale (same enum):
# LayerNorm(x) * (1 + scale), at the one row width and group width it is built for.
PROLOGUE_LAYERNORM_SCALE = 4
LAYERNORM_SCALE_ROW_WIDTH = 4096
LAYERNORM_SCALE_GROUP_SIZE = 256
# The row prologue of convrot_fp8_rotate_quantize_rmsnorm_scale (same enum):
# Z-Image's BF16 RMSNorm(x) * weight * scale, at its one row width and group width.
PROLOGUE_RMSNORM_SCALE = 5
# PROLOGUE_RMSNORM_SCALE on a raw modulation: the kernel forms the BF16
# 1 + scale that aten::add stores (same kernel, same row and group width).
PROLOGUE_RMSNORM_ONE_PLUS_SCALE = 6
RMSNORM_SCALE_ROW_WIDTH = 3840
RMSNORM_SCALE_GROUP_SIZE = 256


def convrot_fp8_supported_capabilities() -> frozenset[tuple[int, int]]:
    """(major, minor) pairs the convrot_fp8 ops compile for."""
    return SUPPORTED_CAPABILITIES


def _convrot_fp8_cuda_flags() -> list[str]:
    return [
        "-DNDEBUG",
        "-DCUTE_USE_PACKED_TUPLE=1",
        "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
        "-DCUTLASS_VERSIONS_GENERATED",
        "-DCUTLASS_TEST_LEVEL=0",
        "-DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1",
        "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        # Matches the convrot_int8 build, so rotated values equal its except where
        # 2a overflows fp32 (see convrot_fp8_entry.cuh); the GELU tanh is libdevice.
        # convrot_fp8_rotate_packed.cuh names the flush-to-zero forms this flag
        # gives the scalar rotate; the two change together.
        "--use_fast_math",
    ]


def _convrot_fp8_gemm_cuda_flags(compile_arch: CompileArch) -> list[str]:
    flags = _convrot_fp8_cuda_flags()
    # Keyed on the target load_jit compiles for, not on the local GPU: a family
    # build (sm_100f) on a CC 10.3 GPU is SGL_CUDA_ARCH 1000 in the header.
    if (compile_arch.major, compile_arch.minor) == (10, 3):
        # The GEMM is launched as a programmatic dependent of the rotate there;
        # the define compiles the kernel's griddepcontrol waits in, and the
        # header refuses one without the other.
        flags.append("-DCUTLASS_ENABLE_GDC_FOR_SM100")
    return flags


def convrot_fp8_local_capability() -> tuple[int, int] | None:
    """(major, minor) of the local GPU, or None off CUDA (ROCm and MUSA
    capability numbers are not SM versions)."""
    cuda = current_arch().cuda
    return None if cuda is None else cuda.capability


@cache_once
def convrot_fp8_targets_cc103() -> bool:
    """Whether the modules are built for a CC 10.3 target. Call sites whose
    launch schedule is tuned for that target key on it, like the kernels that
    exist only there; a CC 10.0 or family build keeps its own schedule."""
    arch = resolve_compile_arch(None, "convrot_fp8")
    return (arch.major, arch.minor) == (10, 3)


@cache_once
def convrot_fp8_gated_prologue_supported() -> bool:
    """Whether the modules carry the gated prologues: they are built for a CC
    10.3 target only; a CC 10.0 or family build has none."""
    return convrot_fp8_targets_cc103()


def _require_supported_capability(module_name: str) -> None:
    capability = convrot_fp8_local_capability()
    if capability in SUPPORTED_CAPABILITIES:
        return
    supported = ", ".join(f"{a}.{b}" for a, b in sorted(SUPPORTED_CAPABILITIES))
    where = (
        "a non-CUDA device"
        if capability is None
        else f"CC {capability[0]}.{capability[1]}"
    )
    raise RuntimeError(f"{module_name}: no kernel for {where} (supported: {supported})")


@cache_once
def _jit_convrot_fp8_module() -> Module:
    """Compile and cache the convrot_fp8 module for the local GPU."""
    _require_supported_capability("convrot_fp8")
    return load_jit(
        "convrot_fp8",
        cuda_files=["gemm/convrot_fp8/convrot_fp8_entry.cuh"],
        cuda_wrappers=[
            (
                "convrot_fp8_rotate_quantize_activation",
                "convrot_fp8_rotate_quantize_activation",
            ),
            (
                "convrot_fp8_rotate_quantize_gated",
                "convrot_fp8_rotate_quantize_gated",
            ),
            (
                "convrot_fp8_rotate_quantize_layernorm_scale",
                "convrot_fp8_rotate_quantize_layernorm_scale",
            ),
            (
                "convrot_fp8_rotate_quantize_rmsnorm_scale",
                "convrot_fp8_rotate_quantize_rmsnorm_scale",
            ),
        ],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=_convrot_fp8_cuda_flags(),
    )


def load_convrot_fp8_module() -> Module:
    """Build (first use) or load the cached module; raises when the GPU is
    unsupported, the CUDA toolchain is missing or the build fails."""
    return _jit_convrot_fp8_module()


# The custom op below exists for torch.compile: dynamo needs an opaque op. Eager
# calls go straight to the module instead: the dispatcher round trip of a
# Python-implemented op about doubles the host cost of the tvm-ffi call.
@register_custom_op(
    op_name="convrot_fp8_rotate_quantize_activation",
    mutates_args=["x_q", "x_scale"],
)
def _convrot_fp8_rotate_quantize_activation_op(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    x: torch.Tensor,
    group_size: int,
    gelu_input: bool,
) -> None:
    module = _jit_convrot_fp8_module()
    module.convrot_fp8_rotate_quantize_activation(
        x_q, x_scale, x, group_size, gelu_input
    )


@debug_kernel_api
def convrot_fp8_rotate_quantize_activation(
    x: torch.Tensor, group_size: int, *, gelu_input: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group Hadamard rotation + per-row FP8 e4m3 quant of a contiguous BF16 [M, K].

    Returns (x_q float8_e4m3fn [M, K], x_scale float32 [M]) with
    x_scale[m] = absmax(rotated row m) / 448 (1.0 for an all-zero row). Also the
    online transform for a [N, K] weight, yielding (weight_q, weight_scale).
    ``gelu_input`` applies GELU(tanh) to x inside the kernel first, bitwise equal
    to the eager ``F.gelu(x, approximate="tanh")``.
    """
    x_q = torch.empty(x.shape, dtype=E4M3, device=x.device)
    x_scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    if torch.compiler.is_compiling():
        _convrot_fp8_rotate_quantize_activation_op(
            x_q, x_scale, x, group_size, gelu_input
        )
    else:
        _jit_convrot_fp8_module().convrot_fp8_rotate_quantize_activation(
            x_q, x_scale, x, group_size, gelu_input
        )
    return x_q, x_scale


@register_custom_op(
    op_name="convrot_fp8_rotate_quantize_gated",
    mutates_args=["x_q", "x_scale"],
)
def _convrot_fp8_rotate_quantize_gated_op(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    group_size: int,
    prologue: int,
) -> None:
    _jit_convrot_fp8_module().convrot_fp8_rotate_quantize_gated(
        x_q, x_scale, gate, up, group_size, prologue
    )


@debug_kernel_api
def convrot_fp8_rotate_quantize_gated(
    gate: torch.Tensor, up: torch.Tensor, group_size: int, *, prologue: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``convrot_fp8_rotate_quantize_activation`` on a gated activation computed
    inside the rotate kernel, bitwise equal to the eager op followed by that op.

    ``gate`` and ``up`` are BF16 [M, K] (K <= 16384) with rows at one stride:
    two contiguous tensors, or the two halves of a packed contiguous [M, 2K]
    tensor passed as views (``packed.chunk(2, dim=-1)``). ``prologue`` is
    ``PROLOGUE_SILU_MUL`` (``F.silu(gate) * up``) or ``PROLOGUE_SILU_MUL_FAST``
    (``silu_and_mul`` of ops/activation on the packed tensor). CC 10.3 builds
    only (``convrot_fp8_gated_prologue_supported``).
    """
    x_q = torch.empty(gate.shape, dtype=E4M3, device=gate.device)
    x_scale = torch.empty(gate.shape[0], dtype=torch.float32, device=gate.device)
    if torch.compiler.is_compiling():
        _convrot_fp8_rotate_quantize_gated_op(
            x_q, x_scale, gate, up, group_size, prologue
        )
    else:
        _jit_convrot_fp8_module().convrot_fp8_rotate_quantize_gated(
            x_q, x_scale, gate, up, group_size, prologue
        )
    return x_q, x_scale


@cache_once
def convrot_fp8_layernorm_scale_prologue_supported() -> bool:
    """Whether the rotate module carries the LayerNorm-scale prologue: it is
    built for a CC 10.3 target only."""
    return convrot_fp8_targets_cc103()


@debug_kernel_api
def convrot_fp8_rotate_quantize_layernorm_scale(
    x: torch.Tensor, scale: torch.Tensor, eps: float, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``convrot_fp8_rotate_quantize_activation`` on ``LayerNorm(x) * (1 + scale)``
    computed inside the rotate kernel, bitwise equal to
    ``fused_layernorm_modulate(x, scale, None, eps)`` of
    ``kernels/kda_kernels/layernorm_modulate_triton.py`` followed by that op.

    ``x`` is a contiguous, 32-byte aligned BF16 [M, K] with
    K = ``LAYERNORM_SCALE_ROW_WIDTH`` and ``scale`` BF16 [B, K] modulation rows
    (B divides M; row m of ``x`` takes row ``m // (M // B)``), 32-byte aligned
    at a row stride that is a multiple of 16 elements. ``group_size`` is
    ``LAYERNORM_SCALE_GROUP_SIZE``. CC 10.3 builds only
    (``convrot_fp8_layernorm_scale_prologue_supported``); there is no opaque op
    for ``torch.compile``, whose callers keep the two-kernel chain.
    """
    x_q = torch.empty(x.shape, dtype=E4M3, device=x.device)
    x_scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _jit_convrot_fp8_module().convrot_fp8_rotate_quantize_layernorm_scale(
        x_q, x_scale, x, scale, eps, group_size
    )
    return x_q, x_scale


@cache_once
def convrot_fp8_rmsnorm_scale_prologue_supported() -> bool:
    """Whether the rotate module carries the RMSNorm-scale prologue: it is
    built for a CC 10.3 target only."""
    return convrot_fp8_targets_cc103()


@debug_kernel_api
def convrot_fp8_rotate_quantize_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    group_size: int,
    prologue: int = PROLOGUE_RMSNORM_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``convrot_fp8_rotate_quantize_activation`` on Z-Image's
    ``RMSNorm(x) * weight * scale`` computed inside the rotate kernel, bitwise
    equal to ``rmsnorm_scale(x, weight, scale, eps)`` of
    ``kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py`` followed by
    that op.

    ``x`` is a contiguous, 32-byte aligned BF16 [M, K] with
    K = ``RMSNORM_SCALE_ROW_WIDTH``, ``weight`` the BF16 [K] norm weight and
    ``scale`` BF16 [B, K] rows (B divides M; row m of ``x`` takes row
    ``m // (M // B)``), both 32-byte aligned, the rows at a stride that is a
    multiple of 16 elements. ``group_size`` is ``RMSNORM_SCALE_GROUP_SIZE``.
    The row reduction is the tree Triton generates for that kernel on operands
    like these, so callers verify the first call against it. CC 10.3 builds
    only (``convrot_fp8_rmsnorm_scale_prologue_supported``); there is no opaque
    op for ``torch.compile``, whose callers keep the two-kernel chain.

    With ``prologue`` = ``PROLOGUE_RMSNORM_ONE_PLUS_SCALE``, ``scale`` is the
    raw modulation and the factor is the BF16 ``1.0 + scale`` formed inside the
    kernel: bitwise the op on the tensor ``aten::add`` stores, which is then
    never computed.
    """
    x_q = torch.empty(x.shape, dtype=E4M3, device=x.device)
    x_scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _jit_convrot_fp8_module().convrot_fp8_rotate_quantize_rmsnorm_scale(
        x_q, x_scale, x, weight, scale, eps, group_size, prologue
    )
    return x_q, x_scale


def _check_gemm_args(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None,
) -> tuple[int, int]:
    """Operand rules of the GEMM, enforced in Python before the launch so a
    violation names its argument."""
    if xq.dtype != E4M3 or weight_q.dtype != E4M3:
        raise RuntimeError(
            "convrot_fp8: xq and weight_q must be float8_e4m3fn, got "
            f"{xq.dtype} and {weight_q.dtype}"
        )
    if xq.dim() != 2 or weight_q.dim() != 2 or xq.shape[1] != weight_q.shape[1]:
        raise RuntimeError(
            "convrot_fp8: xq [M, K] and weight_q [N, K] must share K, got "
            f"{tuple(xq.shape)} and {tuple(weight_q.shape)}"
        )
    m, k = xq.shape
    n = weight_q.shape[0]
    # The tcgen05 operand alignment.
    if n % 16 or k % 16:
        raise RuntimeError(
            f"convrot_fp8: N and K must be divisible by 16, got N={n}, K={k}"
        )
    if not (xq.is_contiguous() and weight_q.is_contiguous()):
        raise RuntimeError("convrot_fp8: xq and weight_q must be contiguous")
    if xs.dtype != torch.float32 or xs.shape != (m,) or not xs.is_contiguous():
        raise RuntimeError(
            f"convrot_fp8: xs must be a contiguous float32 [{m}], got "
            f"{xs.dtype} {tuple(xs.shape)}"
        )
    if (
        weight_scale.dtype != torch.float32
        or weight_scale.shape != (n,)
        or not weight_scale.is_contiguous()
    ):
        raise RuntimeError(
            f"convrot_fp8: weight_scale must be a contiguous float32 [{n}], got "
            f"{weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if bias is not None and (
        bias.dtype != torch.bfloat16 or bias.shape != (n,) or not bias.is_contiguous()
    ):
        raise RuntimeError(
            f"convrot_fp8: bias must be a contiguous bfloat16 [{n}], got "
            f"{bias.dtype} {tuple(bias.shape)}"
        )
    if out is not None:
        if out.shape != (m, n):
            raise RuntimeError(
                f"convrot_fp8: out must have shape ({m}, {n}), got {tuple(out.shape)}"
            )
        if out.dtype != torch.bfloat16:
            raise RuntimeError(f"convrot_fp8: out must be bfloat16, got {out.dtype}")
        if not out.is_contiguous():
            raise RuntimeError("convrot_fp8: out must be contiguous")
        if out.device != xq.device:
            raise RuntimeError("convrot_fp8: out must be on the device of xq")
    return m, n


def _convrot_fp8_scaled_mm_fake(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty(
        (xq.shape[0], weight_q.shape[0]), dtype=torch.bfloat16, device=xq.device
    )


# Dynamo gets this opaque op; eager calls the GEMM directly, as the rotate op does.
@register_custom_op(
    op_name="convrot_fp8_scaled_mm",
    mutates_args=[],
    fake_impl=_convrot_fp8_scaled_mm_fake,
)
def _convrot_fp8_scaled_mm_op(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return _gemm_cutlass(
        xq.shape[0], weight_q.shape[0], xq, xs, weight_q, weight_scale, bias, None
    )


def _scaled_mm_rowwise(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """out[m, n] = bf16(xs[m] * (weight_scale[n] * sum_k xq[m, k] * weight_q[n, k])
    + bias[n]), with the dequant and the bias in the GEMM epilogue."""
    m, n = _check_gemm_args(xq, xs, weight_q, weight_scale, bias, out)
    if m == 0:
        if out is None:
            out = torch.empty((0, n), dtype=torch.bfloat16, device=xq.device)
        return out
    if torch.compiler.is_compiling():
        y = _convrot_fp8_scaled_mm_op(xq, xs, weight_q, weight_scale, bias)
        return y if out is None else out.copy_(y)
    return _gemm_cutlass(m, n, xq, xs, weight_q, weight_scale, bias, out)


def _fused_linear_into(
    out: torch.Tensor,
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    gelu_input: bool,
) -> None:
    _jit_convrot_fp8_gemm_module().convrot_fp8_fused_linear(
        out, x, weight_q, weight_scale, bias, group_size, gelu_input
    )


@register_custom_op(op_name="convrot_fp8_fused_linear", mutates_args=["out"])
def _convrot_fp8_fused_linear_op(
    out: torch.Tensor,
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    gelu_input: bool,
) -> None:
    _fused_linear_into(out, x, weight_q, weight_scale, bias, group_size, gelu_input)


@debug_kernel_api
def convrot_fp8_fused_linear(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    *,
    out: torch.Tensor | None = None,
    gelu_input: bool = False,
) -> torch.Tensor:
    """BF16 [M, K] x e4m3 [N, K] -> BF16 [M, N]; x is rotated and quantized first.

    ``weight_q`` / ``weight_scale`` ([N, K] e4m3, float32 [N]) come from
    ``convrot_fp8_rotate_quantize_activation`` on the BF16 weight; N and K must be
    multiples of 16. ``out`` must be a contiguous BF16 [M, N] when given (a row
    slice of a larger buffer qualifies). ``gelu_input`` applies GELU(tanh) to x
    inside the rotate kernel, bitwise equal to the eager
    ``F.gelu(x, approximate="tanh")`` first. The rotate and the GEMM launch from
    one FFI entry.
    """
    if out is None:
        out = torch.empty(
            (x.shape[0], weight_q.shape[0]), dtype=torch.bfloat16, device=x.device
        )
    if torch.compiler.is_compiling():
        _convrot_fp8_fused_linear_op(
            out, x, weight_q, weight_scale, bias, group_size, gelu_input
        )
    else:
        _fused_linear_into(out, x, weight_q, weight_scale, bias, group_size, gelu_input)
    return out


@register_custom_op(op_name="convrot_fp8_fused_linear_gated", mutates_args=["out"])
def _convrot_fp8_fused_linear_gated_op(
    out: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    prologue: int,
) -> None:
    _jit_convrot_fp8_gemm_module().convrot_fp8_fused_linear_gated(
        out, gate, up, weight_q, weight_scale, bias, group_size, prologue
    )


@debug_kernel_api
def convrot_fp8_fused_linear_gated(
    gate: torch.Tensor,
    up: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    *,
    prologue: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``convrot_fp8_fused_linear`` on a gated activation computed inside the
    rotate kernel: BF16 [M, K] gate and up, e4m3 [N, K] weight -> BF16 [M, N].

    Bitwise equal to the eager gated activation followed by
    ``convrot_fp8_fused_linear``; ``gate``, ``up`` and ``prologue`` as
    ``convrot_fp8_rotate_quantize_gated``, the rest as ``convrot_fp8_fused_linear``.
    The rotate and the GEMM launch from one FFI entry.
    """
    if out is None:
        out = torch.empty(
            (gate.shape[0], weight_q.shape[0]),
            dtype=torch.bfloat16,
            device=gate.device,
        )
    if torch.compiler.is_compiling():
        _convrot_fp8_fused_linear_gated_op(
            out, gate, up, weight_q, weight_scale, bias, group_size, prologue
        )
    else:
        _jit_convrot_fp8_gemm_module().convrot_fp8_fused_linear_gated(
            out, gate, up, weight_q, weight_scale, bias, group_size, prologue
        )
    return out


@debug_kernel_api
def convrot_fp8_linear_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """GEMM + dequant on (xq float8_e4m3fn [M, K], xs float32 [M]) from
    convrot_fp8_rotate_quantize_activation; bitwise equal to the fused op.
    ``group_size`` is the width xq was rotated with; the GEMM itself does not
    depend on it."""
    return _scaled_mm_rowwise(xq, xs, weight_q, weight_scale, bias, out)


@cache_once
def _jit_convrot_fp8_gemm_module() -> Module:
    """Compile and cache the convrot_fp8_gemm module for the local GPU: the
    convrot_int8 SM100 GEMM with e4m3 operands and the same dequant EVT
    (gemm/convrot_fp8/convrot_fp8_gemm.cuh), a separate module from the rotate
    kernel."""
    _require_supported_capability("convrot_fp8_gemm")
    return load_jit(
        "convrot_fp8_gemm",
        cuda_files=["gemm/convrot_fp8/convrot_fp8_gemm.cuh"],
        cuda_wrappers=[
            ("convrot_fp8_gemm_prequant", "convrot_fp8_gemm_prequant"),
            ("convrot_fp8_gemm_schedule", "convrot_fp8_gemm_schedule"),
            ("convrot_fp8_fused_linear", "convrot_fp8_fused_linear"),
            ("convrot_fp8_fused_linear_gated", "convrot_fp8_fused_linear_gated"),
            ("convrot_fp8_gemm_folds_residual", "convrot_fp8_gemm_folds_residual"),
            (
                "convrot_fp8_gemm_prequant_residual",
                "convrot_fp8_gemm_prequant_residual",
            ),
            (
                "convrot_fp8_fused_linear_residual",
                "convrot_fp8_fused_linear_residual",
            ),
            (
                "convrot_fp8_fused_linear_gated_residual",
                "convrot_fp8_fused_linear_gated_residual",
            ),
        ],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=_convrot_fp8_gemm_cuda_flags(
            resolve_compile_arch(None, "convrot_fp8_gemm")
        ),
    )


def load_convrot_fp8_gemm_module() -> Module:
    """Build (first use) or load the cached GEMM module; raises like
    ``load_convrot_fp8_module``."""
    return _jit_convrot_fp8_gemm_module()


@debug_kernel_api
def convrot_fp8_gemm_cutlass(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    tile: int = TILE_AUTO,
    raster: int = RASTER_HEURISTIC,
) -> torch.Tensor:
    """The CUTLASS GEMM on (xq float8_e4m3fn [M, K], xs float32 [M]) from
    convrot_fp8_rotate_quantize_activation, dequant and bias in the epilogue,
    bf16 out written in place into ``out`` when given. ``tile`` pins one entry
    of the header's tile table (the default is the table pick), ``raster`` the
    scheduler's raster order, and either one also turns the scheduler swizzle
    off; both exist for the tests."""
    m, n = _check_gemm_args(xq, xs, weight_q, weight_scale, bias, out)
    return _gemm_cutlass(m, n, xq, xs, weight_q, weight_scale, bias, out, tile, raster)


def convrot_fp8_gemm_schedule(
    m: int, n: int, k: int, *, with_bias: bool
) -> tuple[int, int]:
    """(tile id, scheduler swizzle size) the GEMM takes for xq [m, k] and
    weight_q [n, k] when neither ``tile`` nor ``raster`` is pinned; swizzle 0
    is the plain raster. The Z-Image fold predicates and the tests read it."""
    packed = _jit_convrot_fp8_gemm_module().convrot_fp8_gemm_schedule(
        m, n, k, with_bias
    )
    return packed % 256, packed // 256


# The Z-Image q / k fold (convrot_fp8_gemm_zimage_qk.cuh): the tile of the
# header's table it is instantiated for and the head width of its reduction.
ZIMAGE_QK_FOLD_TILE = 2
ZIMAGE_QK_FOLD_HEAD_DIM = 128


@cache_once
def convrot_fp8_zimage_qk_fold_supported() -> bool:
    """Whether the Z-Image q / k fold module exists for this compile target: it
    is built for CC 10.3 only; a CC 10.0 or family build has none."""
    return convrot_fp8_targets_cc103()


@functools.lru_cache(maxsize=256)
def convrot_fp8_zimage_qk_folds(m: int, n: int, k: int) -> bool:
    """Whether ``convrot_fp8_zimage_qk_norm_rope_prequant`` has a kernel for
    xq [m, k] and a q and a k projection of n columns each: on a CC 10.3 build,
    where the plain GEMM takes the packed [2n, k] weight on the fold's tile and
    the plain raster. Elsewhere the caller keeps that GEMM followed by
    ``zimage_qk_rmsnorm_native`` and the RoPE kernel."""
    if not convrot_fp8_zimage_qk_fold_supported() or n % ZIMAGE_QK_FOLD_HEAD_DIM:
        return False
    schedule = convrot_fp8_gemm_schedule(m, 2 * n, k, with_bias=False)
    return schedule == (ZIMAGE_QK_FOLD_TILE, 0)


@functools.lru_cache(maxsize=256)
def convrot_fp8_zimage_qkv_folds(m: int, n: int, k: int) -> bool:
    """Whether ``convrot_fp8_zimage_qkv_norm_rope_prequant`` has a kernel for
    xq [m, k] and a q, a k and a v projection of n columns each: where the
    q / k fold has one (``convrot_fp8_zimage_qk_folds``) and the plain GEMM
    takes a v weight [n, k] alone on the fold's tile, the launch the third
    batch stands for. Elsewhere the caller keeps v as that GEMM."""
    if not convrot_fp8_zimage_qk_folds(m, n, k):
        return False
    tile, _ = convrot_fp8_gemm_schedule(m, n, k, with_bias=False)
    return tile == ZIMAGE_QK_FOLD_TILE


@cache_once
def _jit_convrot_fp8_gemm_zimage_qk_module() -> Module:
    """Compile and cache the convrot_fp8_gemm_zimage_qk module for the local
    GPU: the GEMM with Z-Image's q / k RMSNorm + RoPE epilogue
    (gemm/convrot_fp8/convrot_fp8_gemm_zimage_qk.cuh). A module of its own, so
    the main GEMM build and every other model never pay for it."""
    _require_supported_capability("convrot_fp8_gemm_zimage_qk")
    return load_jit(
        "convrot_fp8_gemm_zimage_qk",
        cuda_files=["gemm/convrot_fp8/convrot_fp8_gemm_zimage_qk.cuh"],
        cuda_wrappers=[
            (
                "convrot_fp8_gemm_zimage_qk_prequant",
                "convrot_fp8_gemm_zimage_qk::convrot_fp8_gemm_zimage_qk_prequant",
            ),
        ],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=_convrot_fp8_gemm_cuda_flags(
            resolve_compile_arch(None, "convrot_fp8_gemm_zimage_qk")
        ),
    )


def load_convrot_fp8_gemm_zimage_qk_module() -> Module:
    """Build (first use) or load the cached Z-Image q / k fold module; raises
    like ``load_convrot_fp8_module``."""
    return _jit_convrot_fp8_gemm_zimage_qk_module()


@debug_kernel_api
def convrot_fp8_zimage_qk_norm_rope_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``convrot_fp8_linear_prequant`` (no bias) on a weight packing a q and a
    k projection ([2N, K], the q rows first) with Z-Image's per-head RMSNorm
    and interleaved RoPE applied in the GEMM epilogue: BF16 [2, M, N], q then
    k, each dense. Bitwise equal to that GEMM's output with its q and its k
    half viewed as [1, M, N / 128, 128], run through
    ``zimage_qk_rmsnorm_native`` and then flashinfer's interleaved
    ``apply_rope_with_cos_sin_cache_inplace``.

    ``q_norm_weight`` and ``k_norm_weight`` are the BF16 [128] RMSNorm weights
    (one ``eps``); ``rope`` is the contiguous complex64 [M, 64] table whose row
    m holds cos + i sin of the flashinfer cache row of output row m. ``out``
    must be a contiguous BF16 [2, M, N] when given and must not overlap an
    operand. One launch (q and k are its two batches); CC 10.3 builds only and
    only where ``convrot_fp8_zimage_qk_folds`` holds. Eager only: there is no
    opaque op for dynamo.
    """
    return _zimage_qk_norm_rope(
        2, xq, xs, weight_q, weight_scale, q_norm_weight, k_norm_weight, rope, eps, out
    )


@debug_kernel_api
def convrot_fp8_zimage_qkv_norm_rope_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``convrot_fp8_zimage_qk_norm_rope_prequant`` on a weight packing a q, a
    k and a v projection ([3N, K], in that order), with v the third batch of
    the same launch: BF16 [3, M, N], each entry dense. ``out[:2]`` is bitwise
    that op on the q and k rows and ``out[2]`` bitwise
    ``convrot_fp8_linear_prequant`` (no bias) on the v rows.

    Operands as that op, ``out`` a contiguous BF16 [3, M, N] when given. CC
    10.3 builds only and only where ``convrot_fp8_zimage_qkv_folds`` holds.
    Eager only: there is no opaque op for dynamo.
    """
    return _zimage_qk_norm_rope(
        3, xq, xs, weight_q, weight_scale, q_norm_weight, k_norm_weight, rope, eps, out
    )


def _zimage_qk_norm_rope(
    batches: int,
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """The Z-Image q / k fold launch on a weight of ``batches`` projections:
    2 (q, k) or 3 (q, k, v)."""
    m, n_all = _check_gemm_args(xq, xs, weight_q, weight_scale, None, None)
    n = n_all // batches
    if batches == 2:
        # N and K are multiples of 16, so the packed weight halves evenly.
        folds = convrot_fp8_zimage_qk_folds(m, n, xq.shape[1])
    else:
        folds = n_all % 3 == 0 and convrot_fp8_zimage_qkv_folds(m, n, xq.shape[1])
    if not folds:
        name = "q/k" if batches == 2 else "q/k/v"
        raise RuntimeError(
            f"convrot_fp8: no Z-Image {name} fold kernel for M={m}, N={n}, "
            f"K={xq.shape[1]} (convrot_fp8_zimage_{name.replace('/', '')}_folds)"
        )
    for name, weight in (
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        if (
            weight.dtype != torch.bfloat16
            or weight.shape != (ZIMAGE_QK_FOLD_HEAD_DIM,)
            or not weight.is_contiguous()
        ):
            raise RuntimeError(
                f"convrot_fp8: {name} must be a contiguous bfloat16 "
                f"[{ZIMAGE_QK_FOLD_HEAD_DIM}], got {weight.dtype} "
                f"{tuple(weight.shape)}"
            )
    if (
        rope.dtype != torch.complex64
        or rope.shape != (m, ZIMAGE_QK_FOLD_HEAD_DIM // 2)
        or not rope.is_contiguous()
    ):
        raise RuntimeError(
            f"convrot_fp8: rope must be a contiguous complex64 "
            f"[{m}, {ZIMAGE_QK_FOLD_HEAD_DIM // 2}], got {rope.dtype} "
            f"{tuple(rope.shape)}"
        )
    if out is None:
        out = torch.empty((batches, m, n), dtype=torch.bfloat16, device=xq.device)
    elif (
        out.shape != (batches, m, n)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.device != xq.device
    ):
        raise RuntimeError(
            f"convrot_fp8: out must be a contiguous bfloat16 [{batches}, {m}, {n}] "
            f"on the device of xq, got {out.dtype} {tuple(out.shape)}"
        )
    _jit_convrot_fp8_gemm_zimage_qk_module().convrot_fp8_gemm_zimage_qk_prequant(
        out,
        xq,
        xs,
        weight_q,
        weight_scale,
        q_norm_weight,
        k_norm_weight,
        torch.view_as_real(rope),
        float(eps),
    )
    return out


def _gemm_cutlass(
    m: int,
    n: int,
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None,
    tile: int = TILE_AUTO,
    raster: int = RASTER_HEURISTIC,
) -> torch.Tensor:
    """convrot_fp8_gemm_cutlass on operands _check_gemm_args already passed
    (the linear wrappers check once, in _scaled_mm_rowwise)."""
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    if m == 0:
        return out
    _jit_convrot_fp8_gemm_module().convrot_fp8_gemm_prequant(
        out, xq, xs, weight_q, weight_scale, bias, tile, raster
    )
    return out


# The residual forms below are eager only: no custom op, so a compiled graph
# keeps the plain op followed by residual_gate_add.


@functools.lru_cache(maxsize=256)
def convrot_fp8_gemm_folds_residual(m: int, n: int, k: int, *, with_bias: bool) -> bool:
    """Whether the residual ops take xq [m, k] and weight_q [n, k]: the tile the
    GEMM picks for the shape carries the residual epilogue: tiles 2 and 5 (the
    picks for M > 2048 and for most shapes of M in (256, 2048]) on a CC 10.3
    build, none elsewhere."""
    return bool(
        _jit_convrot_fp8_gemm_module().convrot_fp8_gemm_folds_residual(
            m, n, k, with_bias
        )
    )


def _residual_out(
    m: int, n: int, residual: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor:
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=residual.device)
    return out


@debug_kernel_api
def convrot_fp8_gemm_cutlass_residual(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor,
    residual_gate: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    tile: int = TILE_AUTO,
    raster: int = RASTER_HEURISTIC,
) -> torch.Tensor:
    """``convrot_fp8_gemm_cutlass`` with a gated residual add in the epilogue:
    ``residual + y * residual_gate`` in BF16 for ``y`` the BF16 output of the
    plain GEMM, each product and sum rounded as ``residual_gate_add`` rounds
    it, so bitwise that op on ``y``.

    ``residual`` is a contiguous, 16-byte aligned BF16 [M, N] that ``out`` must
    not overlap; ``residual_gate`` is a contiguous BF16 [N] (one row for every
    token). Shapes ``convrot_fp8_gemm_folds_residual`` accepts only.
    """
    m, n = _check_gemm_args(xq, xs, weight_q, weight_scale, bias, out)
    out = _residual_out(m, n, residual, out)
    _jit_convrot_fp8_gemm_module().convrot_fp8_gemm_prequant_residual(
        out, xq, xs, weight_q, weight_scale, bias, residual, residual_gate, tile, raster
    )
    return out


@debug_kernel_api
def convrot_fp8_fused_linear_residual(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    residual: torch.Tensor,
    residual_gate: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    gelu_input: bool = False,
) -> torch.Tensor:
    """``residual_gate_add(residual, convrot_fp8_fused_linear(x, ...), gate)``
    as one op, bitwise: the add runs in the GEMM epilogue and the linear's BF16
    output is never stored. ``residual`` and ``residual_gate`` as
    ``convrot_fp8_gemm_cutlass_residual``, the rest as ``convrot_fp8_fused_linear``.
    """
    out = _residual_out(x.shape[0], weight_q.shape[0], residual, out)
    _jit_convrot_fp8_gemm_module().convrot_fp8_fused_linear_residual(
        out,
        x,
        weight_q,
        weight_scale,
        bias,
        residual,
        residual_gate,
        group_size,
        gelu_input,
    )
    return out


@debug_kernel_api
def convrot_fp8_fused_linear_gated_residual(
    gate: torch.Tensor,
    up: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    residual: torch.Tensor,
    residual_gate: torch.Tensor,
    *,
    prologue: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``residual_gate_add(residual, convrot_fp8_fused_linear_gated(gate, up,
    ...), residual_gate)`` as one op, bitwise. ``residual`` and
    ``residual_gate`` as ``convrot_fp8_gemm_cutlass_residual``, the rest as
    ``convrot_fp8_fused_linear_gated``.
    """
    out = _residual_out(gate.shape[0], weight_q.shape[0], residual, out)
    _jit_convrot_fp8_gemm_module().convrot_fp8_fused_linear_gated_residual(
        out,
        gate,
        up,
        weight_q,
        weight_scale,
        bias,
        residual,
        residual_gate,
        group_size,
        prologue,
    )
    return out
