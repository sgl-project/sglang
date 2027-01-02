from __future__ import annotations

import inspect
import logging
import re
from contextlib import contextmanager
from enum import Enum
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Union

import torch

from sglang.kernels.ops.gemm.blackwell_fp8_block_gemv import (
    blackwell_fp8_block_gemv,
    use_blackwell_fp8_block_gemv,
)
from sglang.kernels.ops.gemm.fp8_kernel import (
    get_w8a8_channelwise_fp8_config,
    triton_scaled_mm,
    w8a8_block_fp8_matmul_deepgemm,
    w8a8_block_fp8_matmul_triton,
)
from sglang.kernels.ops.gemm.hopper_fp8_block32_gemv import (
    hopper_fp8_block32_gemv_bf16,
    hopper_fp8_block32_gemv_fp8,
    use_hopper_fp8_block32_gemv,
)
from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import (
    hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv_side,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    dequant_group_fp8_to_bf16,
    fp8_dtype,
    fp8_max,
    fp8_min,
    is_fp8_fnuz,
    per_token_group_quant_fp8,
    scaled_fp8_quant,
    sglang_per_token_group_quant_fp8,
    sglang_per_token_group_quant_fp8_row_padded,
    sglang_per_token_quant_fp8,
    static_quant_fp8,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers import deep_gemm_wrapper, offloader
from sglang.srt.layers.quantization.mxfp4_tensor import MXFP4QuantizeUtil
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_platform,
)
from sglang.srt.utils import (
    ceil_align,
    ceil_div,
    get_bool_env_var,
    get_cuda_version,
    get_device_capability,
    get_device_name,
    get_device_sm,
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    is_hip,
    is_musa,
    is_npu,
    is_sail,
    is_xpu,
)
from sglang.srt.utils.aiter import (
    use_aiter,
    use_aiter_bpreshuffle_gfx95,
    use_aiter_gfx95,
)
from sglang.srt.utils.common import torch_release
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

logger = logging.getLogger(__name__)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_xpu = is_xpu()
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx942_supported = is_gfx942_supported()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()
_is_musa = is_musa()
_is_npu = is_npu()
_is_sail = is_sail()
_sail_channelwise_fp8_linear = None
if _is_sail:
    from sglang.srt.hardware_backend.sail.quantization.fp8 import (
        try_channelwise_fp8_linear as _sail_channelwise_fp8_linear,
    )

# gfx1250 (RDNA4) cannot compile the AITER CK quant/GEMM kernels, and even when
# CK builds it lacks the MFMA/WMMA instructions those kernels rely on. Force the
# pure-triton block-fp8 path on gfx1250.
_use_aiter_ck = use_aiter() and not _is_gfx1250_supported
_use_aiter_gfx95 = use_aiter_gfx95()
_use_aiter_gfx942 = _use_aiter_ck and is_gfx942_supported()
# Conservative, not a tuned crossover: ptpc beat block-fp8 up to M=512 on
# MiniMax-M3 TP4 gfx950 shapes, but lost past M=64 on narrow ones (K=768).
MXFP8_DENSE_PTPC_DECODE_MAX_M = 128
# ROCm 7.0 hipcc miscompiles gemm_a8w8_blockscale_bpreshuffle on gfx95 (#23319).
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
# gfx95 + ROCm < 7.2: bpreshuffle CK is disabled (above), and the non-bpreshuffle
# fallback ck_gemm_a8w8_blockscale returns NaN above a per-shape M for some shapes
# (measured NaN onset: (2560,4096)@M>=4096, (4096,1024)@M>=8192 at TP8; at TP4 the
# attn proj (4608,4096)@M>=2048 and o_proj (4096,2048)@M>=4096), corrupting prefill.
# Map each affected (n, k) to the largest M for which CK is confirmed correct
# (conservative = last verified-safe M). Keep the faster CK path at/below that M and
# fall back to the numerically-correct Triton FP8 GEMM above it. Fixed in ROCm 7.2.
_AITER_GFX95_CK_W8A8_MAX_SAFE_M = {
    (2560, 4096): 2048,
    (4096, 1024): 4096,
    (4096, 2048): 2048,  # TP4 o_proj (TP8 shape was (4096, 1024))
    (4608, 4096): 512,  # TP4 attn qkv/gate proj: CK NaN at M>=2048 on ROCm 7.0
}


class _MXFP4QuantizedData(MXFP4QuantizeUtil):
    def __init__(
        self,
        original_shape: torch.Size,
        original_dtype: torch.dtype,
        quantized_data: torch.Tensor,
    ):
        self.original_shape = original_shape
        self.original_dtype = original_dtype
        self.quantized_data = quantized_data


# Force CK bpreshuffle (not Triton) for the dense w8a8-block GEMMs (MLA q/kv/o
# projections), to match ATOM (CK preshuffle; Triton FP8 blockscale is slower).
# Default OFF; DeepseekV4 enables it via set_force_ck_w8a8(True).
_FORCE_CK_W8A8: bool = False


def set_force_ck_w8a8(enabled: bool = True) -> None:
    global _FORCE_CK_W8A8
    _FORCE_CK_W8A8 = enabled


# DeepSeek-V4 dense 128x128 block-fp8 linears on aiter's e8m0 mxscale bpreshuffle
# GEMM (SGLANG_DSV4_DENSE_MXSCALE). DeepseekV4 enables it via
# set_dense_mxscale(True) before its weights load, like set_force_ck_w8a8.
_DENSE_MXSCALE: bool = False

# (N, K) where the e8m0 GEMM (with aiter's dsv4 mxscale tuned rows) beats the
# fp32-scale bpreshuffle GEMM (incl. aiter #6004/#6029 tuned rows) on gfx950,
# cold-weight, over the decode M range. See dsv4_perf_opt reports/dense_gemm.md.
# (512, 7168) (DSpark draft wkv) is untuned on the e8m0 side and loses at M>=96.
DSV4_DENSE_MXSCALE_DEFAULT_SHAPES = frozenset(
    {
        (2048, 7168),  # wqkv_a
        (1536, 7168),  # wq_a (unfused: DSpark draft)
        (8192, 1536),  # wq_b TP8, indexer wq_b
        (16384, 1536),  # wq_b TP4
        (65536, 1536),  # wq_b attn-TP1 (DP attention)
        (7168, 2048),  # wo_b TP8
        (7168, 4096),  # wo_b TP4
        (7168, 16384),  # wo_b attn-TP1 (DP attention)
        (6144, 7168),  # shared expert w13, TP1
        (7168, 3072),  # shared expert w2, TP1
        (768, 7168),  # shared expert w13, TP8
        (7168, 384),  # shared expert w2, TP8
        (7168, 21504),  # DSpark main_proj
    }
)


@lru_cache(maxsize=1)
def aiter_has_dense_mxscale() -> bool:
    """Whether the installed aiter dispatches e8m0 block scales in
    gemm_a8w8_blockscale_bpreshuffle. Older aiter takes the e8m0 bytes as fp32
    scales and silently returns wrong results."""
    try:
        from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config  # noqa: F401
    except Exception:
        return False
    return True


def set_dense_mxscale(enabled: bool = True) -> None:
    global _DENSE_MXSCALE
    if enabled and not aiter_has_dense_mxscale():
        logger.warning(
            "SGLANG_DSV4_DENSE_MXSCALE is set but the installed aiter has no e8m0 "
            "mxscale bpreshuffle GEMM; keeping the fp32-scale GEMM."
        )
        enabled = False
    _DENSE_MXSCALE = enabled


@lru_cache(maxsize=1)
def _dense_mxscale_shapes() -> Optional[frozenset]:
    """The (N, K) whitelist, or None for every shape."""
    spec = envs.SGLANG_DSV4_DENSE_MXSCALE_SHAPES.get().strip()
    if not spec:
        return DSV4_DENSE_MXSCALE_DEFAULT_SHAPES
    if spec.lower() == "all":
        return None
    shapes = set()
    for item in spec.split(","):
        n, k = item.strip().split(":")
        shapes.add((int(n), int(k)))
    return frozenset(shapes)


def dense_mxscale_wanted(n: int, k: int) -> bool:
    if not (_DENSE_MXSCALE and _use_aiter_bpreshuffle_gfx95):
        return False
    shapes = _dense_mxscale_shapes()
    return shapes is None or (n, k) in shapes


def block_fp8_scale_to_e8m0_128(scale: torch.Tensor) -> Optional[torch.Tensor]:
    """fp32 128x128 block scales [N/128, K/128] -> e8m0 bytes of the same shape,
    or None if any scale is not a positive normal power of two (not lossless)."""
    s = scale.detach().float().contiguous()
    bits = s.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    ok = (s > 0) & ((bits & 0x7FFFFF) == 0) & (exp > 0) & (exp < 0xFF)
    if not bool(ok.all()):
        return None
    return exp.to(torch.uint8).view(torch.float8_e8m0fnu).contiguous()


def is_e8m0_scale(scale: Optional[torch.Tensor]) -> bool:
    return scale is not None and scale.dtype == torch.float8_e8m0fnu


def dense_mxscale_ready(*linears) -> bool:
    """Whether every given linear consumes e8m0 (mxscale) activations, i.e. a
    shared producer of their fp8 operand should emit ue8m0 scales."""
    if not _DENSE_MXSCALE:
        return False
    for linear in linears:
        if linear is None:
            continue
        weight = getattr(linear, "weight", None)
        if getattr(weight, "_mxscale_w_scale", None) is None:
            return False
    return True


def quant_fp8_e8m0_128(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token 1x128 fp8 quant with ue8m0 scales, the scale bytes column-major
    ([K/128, M] storage viewed as [M, K/128]) as the mxscale GEMM reads them."""
    return per_group_quant_hip(
        x,
        quant_dtype=aiter.dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=torch.float8_e8m0fnu,
    )


def materialize_bpreshuffle_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Materialize the physical scale layout consumed by gfx95 bpreshuffle GEMM."""
    return scale.t().contiguous().t() if scale.dim() == 2 else scale


def view_aiter_fused_rms_transposed_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Zero-copy view of a ``transpose_scale=True`` fp8 group scale.

    Producer-neutral counterpart of ``materialize_bpreshuffle_fp8_scale``. When an
    AITER quant/fused-RMS kernel is asked for ``transpose_scale=True`` it writes the
    per-token group scale directly in physical ``[num_groups, tokens]`` byte order
    behind a row-major-looking ``[tokens, num_groups]`` tensor. Swapping the strides
    restores logical ``[M, G]`` indexing over those same bytes -- i.e. the
    column-major layout the gfx95 bpreshuffle GEMM consumes -- with no copy. Callers
    that instead take the row-major (``transpose_scale=False``) path relayout via
    ``materialize_bpreshuffle_fp8_scale``; this is the bit-identical no-copy path.

    Only valid for M(tokens) >= 2. At M == 1 the ``[1, G]`` and ``[G, 1]`` byte
    orders coincide, so producers keep ``transpose_scale=False`` and materialize;
    the stride swap here would be a no-op on shape but is never taken at M == 1.
    Non-2-D scales (e.g. per-tensor) pass through unchanged.
    """
    if scale.dim() != 2:
        return scale
    return torch.as_strided(scale, scale.shape, (1, scale.shape[0]))


def unshuffle_aiter_fp8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Undo AITER ``shuffle_weight(..., layout=(16, 16))`` for FP8 weights."""
    if weight.element_size() != 1:
        raise ValueError("AITER FP8 unshuffle requires a one-byte element type")

    shape = weight.shape
    n, k = shape[-2:]
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(
            "AITER (16, 16) FP8 layout requires N % 16 == 0 and K % 32 == 0, "
            f"got shape {tuple(shape)}"
        )

    return (
        weight.reshape(-1, n // 16, k // 32, 2, 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .reshape(shape)
    )


def materialize_bpreshuffle_fp8_scale_tuple(
    value: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, ...]:
    """Materialize the scale slot in FP8 ``(q_input, x_scale, ...)`` tuples."""
    return (
        value[0],
        materialize_bpreshuffle_fp8_scale(value[1]),
        *value[2:],
    )


def view_aiter_fused_rms_transposed_fp8_scale_tuple(
    value: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, ...]:
    """Zero-copy scale reinterpret for FP8 ``(q_input, x_scale, ...)`` tuples."""
    return (value[0], view_aiter_fused_rms_transposed_fp8_scale(value[1]), *value[2:])


def emit_transposed_bpreshuffle_scale(
    m: int, *, on_bpreshuffle_gfx95: bool, bpreshuffled_gfx942: bool = False
) -> bool:
    """Whether a producer should emit its fp8 scale already transposed.

    Producer sites choose between two equivalent gfx95 bpreshuffle scale layouts:
    ``transpose_scale=True`` + zero-copy ``view_aiter_fused_rms_transposed_fp8_scale`` (this
    predicate True), or row-major ``transpose_scale=False`` +
    ``materialize_bpreshuffle_fp8_scale`` (this predicate False). The transposed
    zero-copy path is only taken on gfx95 bpreshuffle and only for M(tokens) >= 2:
    at M == 1 the ``[1, G]`` and ``[G, 1]`` byte orders coincide, so the transposed
    emit buys nothing and the materialize path is used. Centralizes the gate shared
    by the gfx95 bpreshuffle producer sites. ``bpreshuffled_gfx942`` opts in a
    producer whose consumer runs the gfx942 preshuffled CK GEMM, which reads the
    same layout.
    """
    return (on_bpreshuffle_gfx95 or bpreshuffled_gfx942) and m >= 2


def use_aiter_triton_gemm_w8a8_tuned_gfx950(n: int, k: int) -> bool:
    if _FORCE_CK_W8A8:
        return False
    return (n, k) in [
        (1024, 8192),
        (16384, 1536),
        (2112, 7168),
        (3072, 1536),
        (32768, 8192),
        (4096, 7168),
        (4608, 7168),
        (512, 7168),
        (7168, 2048),
        (7168, 2304),
        (7168, 256),
        (8192, 1024),
        (8192, 32768),
    ]


if _use_aiter_ck:
    import aiter
    from aiter import gemm_a8w8_blockscale as ck_gemm_a8w8_blockscale
    from aiter import (
        gemm_a8w8_blockscale_bpreshuffle,
        gemm_a8w8_bpreshuffle,
        get_hip_quant,
    )
    from aiter.ops.triton.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale as triton_gemm_a8w8_blockscale,
    )

    aiter_per1x128_quant = get_hip_quant(aiter.QuantType.per_1x128)
    from aiter.ops.quant import per_group_quant_hip

    from sglang.kernels.ops.gemm.smallm_fp8_gfx950 import (
        smallm_fp8_gemm,
        smallm_fp8_gemm_supported,
    )

_use_aiter_mxfp8_gfx1250 = False
_use_aiter_native_mxfp8_gfx1250 = False
_use_aiter_flydsl_splitk_gfx1250 = False
if use_aiter() and _is_gfx1250_supported:
    try:
        from aiter import dtypes as aiter_dtypes
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale_bpreshuffle as aiter_mxfp8_gemm_bpreshuffle,
        )
        from aiter.ops.quant import per_group_quant_hip as aiter_per_group_quant
        from aiter.ops.shuffle import shuffle_weight as aiter_shuffle_weight

        _use_aiter_mxfp8_gfx1250 = True
    except ImportError:
        pass
    try:
        from aiter import dtypes as aiter_dtypes
        from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_mxfp8 as aiter_gemm_a8w8_mxfp8
        from aiter.ops.quant import (
            SCALE_LAYOUT_M32K4_SUPPORTED,
        )
        from aiter.ops.quant import per_group_quant_hip as aiter_per_group_quant
        from aiter.ops.shuffle import shuffle_mxfp8fp4_scale  # noqa: F401
        from aiter.ops.shuffle import (  # noqa: F401
            shuffle_weight as aiter_shuffle_weight,
        )

        _use_aiter_native_mxfp8_gfx1250 = bool(
            SCALE_LAYOUT_M32K4_SUPPORTED and is_gfx1250_asm_supported()
        )
    except ImportError:
        pass
    if _use_aiter_native_mxfp8_gfx1250:
        try:
            import flydsl.expr  # noqa: F401

            _use_aiter_flydsl_splitk_gfx1250 = True
        except ImportError:
            pass


if _is_cuda:
    from sglang.kernels.ops.gemm import fp8_scaled_mm
    from sglang.kernels.ops.gemm.fp8_blockwise_gemm import fp8_blockwise_scaled_mm
    from sglang.srt.utils.patch_torch import register_fake_if_exists

    @register_fake_if_exists("sgl_kernel::fp8_scaled_mm")
    def _fp8_scaled_mm_abstract(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
        # mat_a: [M, K], mat_b: [K, N] or [N, K] depending on callsite layout; output is [M, N].
        M = mat_a.shape[-2]
        N = mat_b.shape[-1]
        return mat_a.new_empty((M, N), dtype=out_dtype)


use_triton_w8a8_fp8_kernel = get_bool_env_var("USE_TRITON_W8A8_FP8_KERNEL")

# Input scaling factors are no longer optional in _scaled_mm starting
# from pytorch 2.5. Allocating a dummy tensor to pass as input_scale
TORCH_DEVICE_IDENTITY = None


def gemm_nt_f8f8bf16_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=gemm_nt_f8f8bf16_fake)
def gemm_nt_f8f8bf16(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
) -> None:
    deep_gemm_wrapper.gemm_nt_f8f8bf16((A, As), (B, Bs), C)


def use_rowwise_torch_scaled_mm():
    if _is_gfx1250_supported:
        # hipBLASLt has no rowwise-scaled FP8 GEMM there; drop once it does.
        return False
    if _is_hip:
        # The condition to determine if it is on a platform that supports
        # torch._scaled_mm rowwise feature.
        # The condition is determined once as the operations
        # are time consuming.
        return get_device_capability() >= (9, 4) and torch_release >= (2, 7)
    if _is_xpu:
        # XPU's torch._scaled_mm backend supports rowwise scaling.
        return True
    return False


USE_ROWWISE_TORCH_SCALED_MM = use_rowwise_torch_scaled_mm()


@lru_cache(maxsize=1)
def cutlass_fp8_supported():
    if not _is_cuda:
        return False
    major, minor = get_device_capability()
    cuda_version = get_cuda_version()
    if major >= 9:
        return cuda_version >= (12, 0)
    elif major == 8 and minor == 9:
        return cuda_version >= (12, 4)
    return False


def normalize_e4m3fn_to_e4m3fnuz(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    assert weight.dtype == torch.float8_e4m3fn
    # The bits pattern 10000000(-128) represents zero in e4m3fn
    # but NaN in e4m3fnuz. So here we set it to 0.
    # https://onnx.ai/onnx/technical/float8.html
    weight_as_int8 = weight.view(torch.int8)
    ROCM_FP8_NAN_AS_INT = -128
    weight_as_int8[weight_as_int8 == ROCM_FP8_NAN_AS_INT] = 0
    weight = weight_as_int8.view(torch.float8_e4m3fnuz)

    # For the same bits representation, e4m3fnuz value is half of
    # the e4m3fn value, so we should double the scaling factor to
    # get the same dequantized value.
    # https://onnx.ai/onnx/technical/float8.html
    weight_scale = weight_scale * 2.0
    if input_scale is not None:
        input_scale = input_scale * 2.0
    return weight, weight_scale, input_scale


class Fp8GemmRunnerBackend(Enum):
    """Enum for FP8 GEMM runner backend selection."""

    AUTO = "auto"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_DEEPGEMM = "flashinfer_deepgemm"
    CUTLASS = "cutlass"
    DEEP_GEMM = "deep_gemm"
    TRITON = "triton"
    AITER = "aiter"
    HALOPS = "halops"
    XPU_SCALED_MM = "xpu_scaled_mm"

    def is_auto(self) -> bool:
        return self == Fp8GemmRunnerBackend.AUTO

    def is_flashinfer_trtllm(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_TRTLLM

    def is_flashinfer_cutlass(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL

    def is_flashinfer_deepgemm(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_DEEPGEMM

    def is_cutlass(self) -> bool:
        return self == Fp8GemmRunnerBackend.CUTLASS

    def is_deep_gemm(self) -> bool:
        return self == Fp8GemmRunnerBackend.DEEP_GEMM

    def is_triton(self) -> bool:
        return self == Fp8GemmRunnerBackend.TRITON

    def is_aiter(self) -> bool:
        return self == Fp8GemmRunnerBackend.AITER

    def is_halops(self) -> bool:
        return self == Fp8GemmRunnerBackend.HALOPS

    def is_xpu_scaled_mm(self) -> bool:
        return self == Fp8GemmRunnerBackend.XPU_SCALED_MM


class Mxfp8DenseGemmBackend(Enum):
    """Enum for MXFP8 dense linear backend selection, resolved separately from
    `Fp8GemmRunnerBackend`."""

    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    DEEP_GEMM = "deep_gemm"
    HALOPS = "halops"
    GFX95_DOT_SCALED = "gfx95_dot_scaled"
    # gfx950 native MXFP8: lane-ordered fp8 weight + ue8m0 scale bytes; untiled shapes keep bf16
    GFX95_MXFP8_NATIVE = "gfx95_mxfp8_native"
    # gfx950 aiter MXFP8 GEMM: plain fp8 weight + compact 32x32 ue8m0 block scale bytes
    GFX95_MXFP8_AITER = "gfx95_mxfp8_aiter"
    # gfx1250 native 1x32 MXFP8: B-preshuffled fp8 weight + 32x4-shuffled e8m0 scale
    GFX1250_MXFP8_NATIVE = "gfx1250_mxfp8_native"
    # Intel XPU: torch scaled_mm BlockWise1x32 on plain fp8 weight + [N, K // 32] ue8m0 bytes
    XPU_SCALED_MM = "xpu_scaled_mm"
    UNSUPPORTED = "unsupported"

    def is_flashinfer_cutlass(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL

    def is_flashinfer_trtllm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM

    def is_flashinfer(self) -> bool:
        return self.value.startswith("flashinfer_")

    def is_deep_gemm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.DEEP_GEMM

    def is_halops(self) -> bool:
        return self == Mxfp8DenseGemmBackend.HALOPS

    def is_gfx95_dot_scaled(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_DOT_SCALED

    def is_gfx95_mxfp8_native(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE

    def is_gfx95_mxfp8_aiter(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER

    def is_gfx1250_mxfp8_native(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX1250_MXFP8_NATIVE

    def is_gfx95(self) -> bool:
        return self in (
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED,
            Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE,
            Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER,
        )

    def is_xpu_scaled_mm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.XPU_SCALED_MM

    def is_unsupported(self) -> bool:
        return self == Mxfp8DenseGemmBackend.UNSUPPORTED


FP8_GEMM_RUNNER_BACKEND: Fp8GemmRunnerBackend | None = None


@lru_cache(maxsize=1)
def flashinfer_per_tensor_fp8_supported() -> bool:
    return is_flashinfer_available() and (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    )


if flashinfer_per_tensor_fp8_supported():
    from flashinfer import bmm_fp8 as _raw_flashinfer_bmm_fp8

    @lru_cache(maxsize=1)
    def _get_flashinfer_bmm_fp8_direct():
        # Bypass FlashInfer's per-call autotuner/validator (~180us) when untuned.
        # "bias" marks FlashInfer >= 0.7.8's 8-arg bmm_fp8_run_with_descriptor ABI.
        try:
            if "bias" not in inspect.signature(_raw_flashinfer_bmm_fp8).parameters:
                return None
            from flashinfer.autotuner import AutoTuner
            from flashinfer.gemm.gemm_base import (
                DEFAULT_WORKSPACE_SIZE,
                gen_gemm_module,
            )
            from flashinfer.utils import _get_stream_cache_buf

            return (
                AutoTuner.get()._has_tune_data,
                gen_gemm_module().build_and_load().bmm_fp8_run_with_descriptor,
                _get_stream_cache_buf,
                DEFAULT_WORKSPACE_SIZE,
            )
        except (ImportError, AttributeError):
            return None

    @register_custom_op(
        op_name="flashinfer_bmm_fp8",
        mutates_args=[],
        fake_impl=lambda q_input, weight, x_scale, weight_scale, out_dtype: (
            q_input.new_empty((q_input.shape[0], weight.shape[1]), dtype=out_dtype)
        ),
    )
    def flashinfer_bmm_fp8(
        q_input: torch.Tensor,  # [M, K] fp8 e4m3
        weight: torch.Tensor,  # [K, N] fp8 e4m3, column-major
        x_scale: torch.Tensor,  # per-tensor scalar
        weight_scale: torch.Tensor,  # per-tensor scalar
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        m, n = q_input.shape[0], weight.shape[1]
        if get_platform().is_sm120:
            k = q_input.shape[1]
            # Both FlashInfer cublasLt entries hardcode ld=K and assume tight
            # row-major [M, K] input, tight column-major [K, N] weight, and
            # scalar CUDA fp32 scales.
            if (
                not q_input.is_cuda
                or not weight.is_cuda
                or not q_input.is_contiguous()
                or (k > 1 and weight.stride(0) != 1)
                or (n > 1 and weight.stride(1) != k)
            ):
                raise ValueError(
                    "flashinfer_bmm_fp8 requires contiguous CUDA [M, K] input and "
                    f"tight column-major [K, N] weight, got strides "
                    f"{tuple(q_input.stride())} and {tuple(weight.stride())}."
                )
            if (
                x_scale.numel() != 1
                or weight_scale.numel() != 1
                or not x_scale.is_cuda
                or not weight_scale.is_cuda
                or x_scale.dtype != torch.float32
                or weight_scale.dtype != torch.float32
            ):
                raise ValueError(
                    "flashinfer_bmm_fp8 requires single-element CUDA float32 scales."
                )
            if m == 0:
                return q_input.new_empty((0, n), dtype=out_dtype)
            direct = _get_flashinfer_bmm_fp8_direct()
            if direct is not None and not direct[0]("fp8_gemm"):
                _, run_desc, get_ws, ws_bytes = direct
                out = q_input.new_empty((1, m, n), dtype=out_dtype)
                ws = get_ws("bmm_fp8_workspace", ws_bytes, q_input.device)
                run_desc(
                    q_input.unsqueeze(0),
                    weight.unsqueeze(0),
                    out,
                    x_scale,
                    weight_scale,
                    ws,
                    None,
                    None,
                )
                return out.view(m, n)
        return _raw_flashinfer_bmm_fp8(
            q_input.unsqueeze(0),
            weight.unsqueeze(0),
            x_scale.reshape(1),
            weight_scale.reshape(1),
            out_dtype,
            backend="cublas",
        ).view(m, n)


def _fake_flashinfer_mxfp8_quantize(
    input: torch.Tensor,
    _is_sf_swizzled_layout: bool = True,
    alignment: int = 32,
    backend: str = "cute-dsl",
    batch_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m = input.numel() // input.shape[-1]
    k_aligned = ((input.shape[-1] + alignment - 1) // alignment) * alignment
    q_input = input.new_empty((m, k_aligned), dtype=torch.float8_e4m3fn)
    sf_columns = k_aligned // 32
    if _is_sf_swizzled_layout:
        padded_rows = ((m + 127) // 128) * 128
        padded_sf_columns = ((sf_columns + 3) // 4) * 4
        scale_size = padded_rows * padded_sf_columns
    else:
        scale_size = m * sf_columns
    scale = input.new_empty((scale_size,), dtype=torch.uint8)
    return q_input, scale


if get_platform().is_blackwell and is_flashinfer_available():
    from flashinfer import SfLayout
    from flashinfer import mm_mxfp8 as _raw_flashinfer_mm_mxfp8
    from flashinfer import mxfp8_quantize as _raw_flashinfer_mxfp8_quantize
    from flashinfer.gemm import gemm_fp8_nt_groupwise as _raw_gemm_fp8_nt_groupwise

    from sglang.srt.layers.quantization.mxfp8_dispatch_cache import (
        maybe_cache_mxfp8_dispatch,
    )

    _flashinfer_mm_mxfp8_impl = maybe_cache_mxfp8_dispatch(_raw_flashinfer_mm_mxfp8)

    @lru_cache(maxsize=1)
    def _get_flashinfer_groupwise_backend() -> str:
        if get_fp8_gemm_runner_backend().is_flashinfer_cutlass():
            return "cutlass"
        if get_fp8_gemm_runner_backend().is_flashinfer_trtllm():
            return "trtllm"

        major, minor = get_device_capability()
        # SM120/121: CUTLASS only.
        # SM100/103: TRTLLM, see _trtllm_block_fp8_prefers_cutlass for CUTLASS.
        if major >= 12:
            return "cutlass"
        return "trtllm"

    # Wrap gemm_fp8_nt_groupwise as a custom op so torch.compile does not trace
    # into flashinfer's JIT compilation code (pathlib/cubin_loader ops).
    @register_custom_op(
        op_name="flashinfer_gemm_fp8_nt_groupwise",
        mutates_args=[],
        fake_impl=lambda q_input, weight, x_scale, weight_scale, out_dtype, backend: (
            q_input.new_empty((q_input.shape[0], weight.shape[0]), dtype=out_dtype)
        ),
    )
    def gemm_fp8_nt_groupwise(
        q_input: torch.Tensor,
        weight: torch.Tensor,
        x_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str,
    ) -> torch.Tensor:
        if backend == "cutlass":
            # FlashInfer CUTLASS groupwise kernel requires contiguous scale tensors
            x_scale = x_scale.contiguous()
            weight_scale = weight_scale.contiguous()
            return _raw_gemm_fp8_nt_groupwise(
                q_input,
                weight,
                x_scale,
                weight_scale,
                out_dtype=out_dtype,
                backend="cutlass",
                scale_major_mode="MN",
            )
        return _raw_gemm_fp8_nt_groupwise(
            q_input,
            weight,
            x_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend=backend,
        )

    # Wrap MXFP8 ops as custom ops so torch.compile does not trace into
    # flashinfer's JIT compilation path (filesystem checks/cubin loader).
    @register_custom_op(
        op_name="flashinfer_mxfp8_quantize",
        mutates_args=[],
        fake_impl=_fake_flashinfer_mxfp8_quantize,
    )
    def flashinfer_mxfp8_quantize(
        input: torch.Tensor,
        is_sf_swizzled_layout: bool = True,
        alignment: int = 32,
        backend: str = "cute-dsl",
        batch_invariant: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """FlashInfer's MXFP8 quantizer. ``batch_invariant`` runs its batch-invariant
        kernel in place of ``backend``; pass ``use_flashinfer_bi_quantizers(input.device)``."""
        return _raw_flashinfer_mxfp8_quantize(
            input,
            is_sf_swizzled_layout=is_sf_swizzled_layout,
            alignment=alignment,
            # FlashInfer's batch-invariant kernel takes the "auto" backend only.
            backend="auto" if batch_invariant else backend,
            sf_swizzle_layout=(
                SfLayout.layout_128x4
                if is_sf_swizzled_layout
                else SfLayout.layout_linear
            ),
            batch_invariant=batch_invariant,
        )

    @register_custom_op(
        op_name="flashinfer_mm_mxfp8",
        mutates_args=[],
        fake_impl=lambda q_input, weight_t, x_scale_u8, weight_scale_t, out_dtype, use_8x4_sf_layout=False, backend="auto", batch_invariant=False: (
            q_input.new_empty((q_input.shape[0], weight_t.shape[1]), dtype=out_dtype)
        ),
    )
    def flashinfer_mm_mxfp8(
        q_input: torch.Tensor,
        weight_t: torch.Tensor,
        x_scale_u8: torch.Tensor,
        weight_scale_t: torch.Tensor,
        out_dtype: torch.dtype,
        use_8x4_sf_layout: bool = False,
        backend: str = "auto",
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        if batch_invariant:
            # FlashInfer's batch-invariant MXFP8 kernel replaces the backends and
            # the autotuner; the dispatch cache only memoizes cute-dsl checks.
            return _raw_flashinfer_mm_mxfp8(
                q_input,
                weight_t,
                x_scale_u8,
                weight_scale_t,
                out_dtype=out_dtype,
                use_8x4_sf_layout=use_8x4_sf_layout,
                backend=backend,
                batch_invariant=True,
            )
        return _flashinfer_mm_mxfp8_impl(
            q_input,
            weight_t,
            x_scale_u8,
            weight_scale_t,
            out_dtype=out_dtype,
            use_8x4_sf_layout=use_8x4_sf_layout,
            backend=backend,
        )


_HAS_FLASHINFER_SM90_SWAPAB = False
if get_platform().is_sm90 and is_flashinfer_available():
    # FlashInfer SM90 DeepGEMM with automatic swapAB optimization for small M
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90

        _HAS_FLASHINFER_SM90_SWAPAB = True
    except ImportError:
        pass


# H20 is Hopper silicon cut down to 78 SMs; the next smallest Hopper SKU is the
# 114-SM H100 PCIe and SXM H100/H200 are 132. Per byte of weights streamed that
# leaves H20 with roughly a third of their compute, which is the whole reason a
# narrow-M block-FP8 GEMM is compute-bound there and bandwidth-bound elsewhere.
# Matched on the product name rather than the SM count: a MIG slice reports far
# fewer SMs than its parent, and a sliced H100 is memory-bound like the whole
# card, so an SM-count test would hand it a default that only helps H20.
# "H20" is a substring of "H200", so the family needs an SKU boundary instead of
# `"H20" in name` (as layers/attention/qsa/sparse_attn.py does): "NVIDIA H20" and
# "NVIDIA H20-3e" match, "NVIDIA H200" does not.
_H20_NAME = re.compile(r"NVIDIA H20($|[-\s])")


def _h20_swapab_opt_out() -> bool:
    """Whether an opt-in feature pins block-FP8 GEMM to one kernel for every M."""
    if _fp8_block_gemv_enabled():
        return True
    # Deferred import: the batch-invariant helpers are read lazily everywhere else
    # in this file too (see the [32, 32] path), so do not pull them in at import.
    from sglang.srt.layers.quantization.mxfp8_input import (
        batch_invariant_or_deterministic,
    )

    return batch_invariant_or_deterministic()


def _is_h20() -> bool:
    """Whether this is an H20-family Hopper part: few SMs, compute-starved."""
    if not get_platform().is_sm90:
        return False
    try:
        name = get_device_name(torch.cuda.current_device())
    except Exception:
        return False
    return bool(_H20_NAME.match(name))


def dispatch_w8a8_block_fp8_linear(
    weight_block_size: Optional[List[int]] = None,
    act_scale_ue8m0: bool = False,
) -> Callable:
    """
    Dispatch to the appropriate FP8 block linear implementation.

    This function selects the backend based on:
    1. The --fp8-gemm-backend server argument (preferred)
    2. Auto-detection based on hardware capabilities
    """
    backend = get_fp8_gemm_runner_backend()
    # Native block32 DeepGEMM is the default on SM90. SM100 DeepGEMM casts the
    # weight scales to UE8M0, so it takes only UE8M0 checkpoints, on request.
    if (
        weight_block_size == [32, 32]
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and (
            (get_platform().is_sm90 and (backend.is_auto() or backend.is_deep_gemm()))
            or (get_platform().is_sm100 and backend.is_deep_gemm() and act_scale_ue8m0)
        )
    ):
        return partial(
            deepgemm_w8a8_block_fp8_linear_with_fallback,
            act_scale_ue8m0=act_scale_ue8m0,
        )

    # Other non-128 layouts still require Triton or the separate MXFP8 route.
    if weight_block_size is not None and weight_block_size[1] != 128 and not _is_npu:
        if backend.is_deep_gemm():
            print_warning_once(
                f"--fp8-gemm-backend=deep_gemm cannot serve {weight_block_size} "
                "block FP8 weights on this setup; using Triton. DeepGEMM takes "
                "[32, 32] blocks on SM90, and on SM100 with UE8M0 scales."
            )
        return partial(triton_w8a8_block_fp8_linear, act_scale_ue8m0=act_scale_ue8m0)

    # Handle explicit backend selection via --fp8-gemm-backend
    if not backend.is_auto():
        # Per-tensor layers also ask for a block GEMM at construction but never run it.
        if weight_block_size is not None:
            check_deterministic_block_fp8_backend()
        linear = _dispatch_explicit_backend(backend)
    else:
        # Auto mode: Select based purely on hardware/backend availability
        linear = _dispatch_auto_backend(act_scale_ue8m0=act_scale_ue8m0)
    # Preserve the unwrapped callable when no activation policy needs binding.
    # Triton's group-128 UE8M0 path uses the CUDA JIT quantizer.
    if act_scale_ue8m0 and (
        linear is deepgemm_w8a8_block_fp8_linear_with_fallback
        or (_is_cuda and linear is triton_w8a8_block_fp8_linear)
    ):
        return partial(linear, act_scale_ue8m0=True)
    return linear


def torch_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run block-FP8 linear with Torch's scaled_mm implementation."""
    if not isinstance(block_size, (list, tuple)) or len(block_size) != 2:
        raise ValueError(
            f"XPU block-FP8 scaled_mm expects a two-dimensional weight_block_size, "
            f"but got {block_size}"
        )
    block_n, block_k = block_size
    if block_k != 128 or block_n not in (1, 128):
        raise ValueError(
            "XPU block-FP8 scaled_mm supports weight_block_size [1, 128] or "
            f"[128, 128], but got {block_size}"
        )

    scale_b_recipe = (
        torch.nn.functional.ScalingType.BlockWise1x128
        if block_n == 1
        else torch.nn.functional.ScalingType.BlockWise128x128
    )
    input_2d = input.reshape(-1, input.shape[-1])
    if input_scale is None:
        q_input, activation_scale = per_token_group_quant_fp8(input_2d, block_k)
    else:
        q_input = input_2d
        activation_scale = input_scale.reshape(-1, input_scale.shape[-1])

    if q_input.stride(-1) != 1:
        q_input = q_input.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    weight_t = weight.t()
    scale_b = weight_scale if block_n == 1 else weight_scale.t()
    output = torch.nn.functional.scaled_mm(
        q_input,
        weight_t,
        activation_scale,
        torch.nn.functional.ScalingType.BlockWise1x128,
        scale_b,
        scale_b_recipe,
        bias=bias,
        output_dtype=torch.bfloat16 if input_scale is not None else input.dtype,
    )
    return output.view(*input.shape[:-1], weight.shape[0])


def can_use_xpu_fp8_moe(
    config: MoeRunnerConfig,
    weight_block_size: Optional[List[int]],
    *,
    use_mxfp8: bool = False,
) -> bool:
    """Check FP8 layouts and runner options supported by native XPU MoE."""
    if _is_xpu:
        from sgl_kernel import is_xe3_arch

        if is_xe3_arch():
            return False
    valid_block = (
        weight_block_size in (None, [1, 32])
        if use_mxfp8
        else weight_block_size in (None, [128, 128])
    )
    supported_act = (config.activation, config.is_gated) in (
        ("silu", True),
        ("gelu_tanh", True),
        ("relu2", False),
    )
    is_ep = (
        config.num_experts is not None
        and config.num_local_experts is not None
        and config.num_experts != config.num_local_experts
    )
    # The kernel takes a SwiGLU clamp only with the GPT-OSS alpha. Its alpha-free
    # clamp op (silu_and_mul_clamp) clamps before SiLU, while gemm1_clamp_limit
    # alone (BailingMoeV3, Step-3.5) clamps after it, as the triton runner does.
    supported_clamp = config.gemm1_clamp_limit is None or config.gemm1_alpha is not None
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size_per_partition
    supported_shape = hidden_size is None or intermediate_size is None
    if not supported_shape:
        w13_n = intermediate_size * 2 if config.is_gated else intermediate_size
        supported_shape = (
            w13_n % 64 == 0 and hidden_size % 64 == 0 and intermediate_size % 32 == 0
        )
        if weight_block_size is not None and not use_mxfp8:
            block_n, block_k = weight_block_size
            supported_shape = (
                supported_shape
                and intermediate_size % block_n == 0
                and intermediate_size % block_k == 0
                and hidden_size % block_n == 0
                and hidden_size % block_k == 0
            )
    return (
        config.params_dtype == torch.bfloat16
        and valid_block
        and supported_shape
        and supported_act
        and supported_clamp
        and not config.apply_router_weight_on_input
        and not config.no_combine
        and not is_ep
    )


def prepare_xpu_block_scale_for_scaled_mm(
    weight_scale: torch.Tensor,
    block_size: List[int],
    linear_fn: Callable,
) -> torch.Tensor:
    """Materialize the XPU block scale layout consumed by scaled_mm once."""
    # Keep logical [N-blocks, K-blocks] shape, but use
    # transpose-contiguous storage. For [1, 128], scaled_mm transposes
    # scale_b internally; for [128, 128], the wrapper passes scale_b.t().
    # This avoids a per-forward contiguous/copy in either path.
    if (
        linear_fn is not torch_w8a8_block_fp8_linear
        or not isinstance(block_size, (list, tuple))
        or tuple(block_size) not in ((1, 128), (128, 128))
        or weight_scale.ndim != 2
        or weight_scale.t().is_contiguous()
    ):
        return weight_scale

    reordered = torch.empty_strided(
        weight_scale.shape,
        (1, weight_scale.shape[0]),
        dtype=weight_scale.dtype,
        device=weight_scale.device,
    )
    reordered.copy_(weight_scale)
    return reordered


def resolve_mxfp8_dense_gemm_backend() -> Mxfp8DenseGemmBackend:
    """Pick the MXFP8 dense linear backend, honoring `--fp8-gemm-backend` only when it
    names a backend that owns an MXFP8 dense kernel."""
    backend = get_fp8_gemm_runner_backend()

    if backend.is_flashinfer_trtllm():
        if not (get_platform().is_sm100 and is_flashinfer_available()):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_trtllm, "
                "but that kernel requires SM100/SM103 GPUs and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM

    if backend.is_flashinfer_cutedsl():
        if not (
            get_platform().is_blackwell
            and is_flashinfer_available()
            and _raw_flashinfer_mm_mxfp8.is_backend_supported(
                "cute-dsl", get_device_sm()
            )
        ):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_cutedsl, "
                "but that kernel requires an SM100/SM103 GPU and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL

    if backend.is_flashinfer_cutlass():
        if not (get_platform().is_blackwell and is_flashinfer_available()):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_cutlass, "
                "but that kernel requires Blackwell GPUs and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    if backend.is_deep_gemm():
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=deep_gemm, but "
                "DeepGEMM is not available (package missing or "
                "SGLANG_ENABLE_JIT_DEEPGEMM=0)."
            )
        return Mxfp8DenseGemmBackend.DEEP_GEMM

    if backend.is_halops():
        if not get_platform().is_sm100:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=halops, but "
                "the HALOps kernels are built for SM100 only."
            )
        from sglang.srt.layers.quantization.halops_mxfp8 import load_halops_gemm

        # Raises with an install hint when the `halops` wheel is missing.
        load_halops_gemm()
        return Mxfp8DenseGemmBackend.HALOPS

    if backend.is_xpu_scaled_mm():
        if not _is_xpu:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=xpu_scaled_mm, "
                "but that kernel requires an Intel XPU."
            )
        return Mxfp8DenseGemmBackend.XPU_SCALED_MM

    if _is_hip and _is_gfx95_supported:
        return Mxfp8DenseGemmBackend.GFX95_DOT_SCALED

    if _is_hip and _is_gfx1250_supported:
        from sglang.srt.layers.quantization.mxfp8_input import (
            batch_invariant_or_deterministic,
        )

        is_det = batch_invariant_or_deterministic()
        if backend.is_aiter():
            if is_det:
                raise ValueError(
                    "MXFP8 dense GEMM requested via --fp8-gemm-backend=aiter on "
                    "gfx1250 is incompatible with deterministic/batch-invariant mode."
                )
            if not _use_aiter_native_mxfp8_gfx1250:
                raise RuntimeError(
                    "MXFP8 dense GEMM requested via --fp8-gemm-backend=aiter on "
                    "gfx1250, but AITER native MXFP8 ASM support is unavailable on "
                    "this device/build."
                )
            return Mxfp8DenseGemmBackend.GFX1250_MXFP8_NATIVE
        if _use_aiter_native_mxfp8_gfx1250 and not backend.is_triton() and not is_det:
            return Mxfp8DenseGemmBackend.GFX1250_MXFP8_NATIVE
        return Mxfp8DenseGemmBackend.GFX95_DOT_SCALED

    if _is_xpu:
        return Mxfp8DenseGemmBackend.XPU_SCALED_MM

    if get_platform().is_blackwell and is_flashinfer_available():
        if _raw_flashinfer_mm_mxfp8.is_backend_supported("cute-dsl", get_device_sm()):
            return Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return Mxfp8DenseGemmBackend.DEEP_GEMM

    return Mxfp8DenseGemmBackend.UNSUPPORTED


def _unsupported_mxfp8_linear(*args, **kwargs) -> torch.Tensor:
    raise RuntimeError(
        "No MXFP8 dense GEMM kernel is available on this device. MXFP8 dense linear "
        "requires Blackwell (SM100/SM103/SM110/SM120) with FlashInfer, Hopper (SM90) "
        "with DeepGEMM, ROCm gfx95/gfx1250, or Intel XPU."
    )


def resolve_block_fp8_mxfp8_backend() -> Mxfp8DenseGemmBackend:
    """The MXFP8 backend (FlashInfer on CUDA, gfx950 on ROCm) a 32-wide-K ue8m0
    block-fp8 weight can run on."""
    backend = get_fp8_gemm_runner_backend()
    # the Triton block kernel's ue8m0 activation quant is CUDA-only, so gfx950 takes an MXFP8 route
    if _is_hip and _is_gfx95_supported:
        if backend.is_triton():
            return Mxfp8DenseGemmBackend.GFX95_DOT_SCALED
        if backend.is_aiter():
            return Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER
        return Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE
    # Explicit CUTLASS / CuTe-DSL only: they leave the weight untouched and store
    # the swizzled scale separately, so the block layout stays readable by Triton.
    if not (backend.is_flashinfer_cutedsl() or backend.is_flashinfer_cutlass()):
        return Mxfp8DenseGemmBackend.UNSUPPORTED
    if not (_is_cuda and get_platform().is_blackwell and is_flashinfer_available()):
        return Mxfp8DenseGemmBackend.UNSUPPORTED
    resolved = resolve_mxfp8_dense_gemm_backend()
    return resolved if resolved.is_flashinfer() else Mxfp8DenseGemmBackend.UNSUPPORTED


def can_serve_block_fp8_as_mxfp8(
    weight_block_size: Optional[List[int]], scale_fmt: Optional[str]
) -> bool:
    """Whether a block-fp8 linear can run on the MXFP8 dense GEMMs instead of Triton:
    a 32-wide-K ue8m0 block weight is an MXFP8 operand (block_fp8_scale_to_mxfp8_e8m0)."""
    if weight_block_size is None or len(weight_block_size) != 2:
        return False
    if weight_block_size[1] != 32 or scale_fmt != "ue8m0":
        return False
    return not resolve_block_fp8_mxfp8_backend().is_unsupported()


def _uses_b12x_for_block_fp8_mxfp8(backend: Mxfp8DenseGemmBackend) -> bool:
    return (
        backend.is_flashinfer_cutlass()
        and _raw_flashinfer_mm_mxfp8.is_backend_supported("b12x", get_device_sm())
    )


def block_fp8_mxfp8_k_alignment(backend: Mxfp8DenseGemmBackend) -> int:
    """Minimum K alignment for serving a 32-wide-K ue8m0 block-fp8 linear via MXFP8.

    On SM12x, FlashInfer's b12x kernel requires K % 128 == 0; falling back to
    CUTLASS MXFP8 for K % 128 != 0 is 2-3x slower than keeping the layer on the
    Triton block-FP8 kernel.
    """
    return 128 if _uses_b12x_for_block_fp8_mxfp8(backend) else 32


def _b12x_or_cutlass_mxfp8_linear(
    input, weight, *args, pin_tactic: bool = True, **kwargs
):
    # SM12x: b12x has small-M tiles and beats CUTLASS at every M, but needs
    # K % 128 == 0.
    backend = "b12x" if weight.shape[1] % 128 == 0 else "cutlass"
    return flashinfer_mxfp8_blockscaled_linear(
        input, weight, *args, backend=backend, pin_tactic=pin_tactic, **kwargs
    )


def dispatch_block_fp8_mxfp8_linear(backend: Mxfp8DenseGemmBackend) -> Callable:
    """The MXFP8 linear for a block-fp8 weight served as MXFP8."""
    if _uses_b12x_for_block_fp8_mxfp8(backend):
        return _b12x_or_cutlass_mxfp8_linear
    if backend.is_flashinfer_cutlass():
        return partial(
            flashinfer_mxfp8_blockscaled_linear, backend="cutlass", pin_tactic=True
        )
    if backend.is_flashinfer_cutedsl():
        return partial(
            flashinfer_mxfp8_blockscaled_linear, backend="cute-dsl", pin_tactic=True
        )
    if backend.is_gfx95_dot_scaled():
        from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import (
            dot_scaled_mxfp8_blockscaled_linear,
        )

        return dot_scaled_mxfp8_blockscaled_linear
    if backend.is_gfx95_mxfp8_native():
        from sglang.kernels.ops.gemm.mxfp8_native_amd_gfx95 import (
            mxfp8_native_blockscaled_linear,
        )

        return mxfp8_native_blockscaled_linear
    if backend.is_gfx95_mxfp8_aiter():
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )

        return aiter_mxfp8_blockscaled_linear
    return _unsupported_mxfp8_linear


def block_fp8_scale_to_mxfp8_e8m0(
    weight_scale: torch.Tensor,
    weight_shape: Tuple[int, int],
    weight_block_size: List[int],
) -> torch.Tensor:
    """Expand fp32 power-of-two block scales [ceil(N / bn), K // 32] into the MXFP8
    per-row e8m0 layout [N, K // 32] (uint8 exponent bytes), bit-exact."""
    n, k = weight_shape
    block_n, block_k = weight_block_size
    if block_k != 32 or k % 32 != 0:
        raise ValueError(
            f"MXFP8 needs a 32-wide K block and K % 32 == 0, got {block_k=} {k=}"
        )
    scale = weight_scale.detach().float().contiguous()
    if tuple(scale.shape) != (ceil_div(n, block_n), k // 32):
        raise ValueError(
            f"unexpected block scale shape {tuple(scale.shape)} for weight {weight_shape}"
        )
    bits = scale.view(torch.int32)
    # A positive normal power of two has a zero mantissa; its exponent field is the e8m0 code.
    if not bool(torch.all((bits & 0x7FFFFF) == 0)) or not bool(torch.all(scale > 0)):
        raise ValueError(
            "block scales are not positive powers of two; cannot encode as e8m0"
        )
    e8m0 = (bits >> 23).to(torch.uint8)
    return e8m0.repeat_interleave(block_n, dim=0)[:n].contiguous()


def pack_mxfp8_weight_scale_for_deepgemm(
    scale_u8: torch.Tensor, n: int, k: int
) -> torch.Tensor:
    """UE8M0 bytes [N, K // 32] -> DeepGEMM's MN-major TMA-aligned packed scale."""
    import deep_gemm.utils.layout

    scale_fp32 = (
        (scale_u8.contiguous().view(-1).to(torch.int32) << 23)
        .view(torch.float32)
        .view(n, k // 32)
    )
    return deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(
        scale_fp32
    )


def dispatch_w8a8_mxfp8_linear() -> Callable:
    backend = resolve_mxfp8_dense_gemm_backend()
    if backend.is_deep_gemm():
        return deepgemm_w8a8_mxfp8_linear_with_fallback
    elif backend.is_flashinfer_trtllm():
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="trtllm")
    elif backend.is_flashinfer_cutlass():
        if (
            not get_fp8_gemm_runner_backend().is_flashinfer_cutlass()
            and "_raw_flashinfer_mm_mxfp8" in globals()
            and _raw_flashinfer_mm_mxfp8.is_backend_supported("b12x", get_device_sm())
        ):
            return partial(_b12x_or_cutlass_mxfp8_linear, pin_tactic=False)
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="cutlass")
    elif backend.is_flashinfer_cutedsl():
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="cute-dsl")
    elif backend.is_halops():
        from sglang.srt.layers.quantization.halops_mxfp8_linear import (
            halops_w8a8_mxfp8_linear_with_fallback,
        )

        return halops_w8a8_mxfp8_linear_with_fallback
    elif backend.is_gfx1250_mxfp8_native():
        return aiter_gfx1250_native_mxfp8_linear
    elif backend.is_xpu_scaled_mm():
        return xpu_mxfp8_scaled_mm_linear
    elif backend.is_unsupported():
        return _unsupported_mxfp8_linear

    from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import (
        dot_scaled_mxfp8_blockscaled_linear,
    )

    return dot_scaled_mxfp8_blockscaled_linear


def _select_gfx1250_mxfp8_splitk(m: int, n: int, k: int) -> Optional[int]:
    if not _use_aiter_flydsl_splitk_gfx1250:
        # AITER splitK > 1 partial reduction requires optional flydsl.
        return 1
    if m > 64:
        # Preserve AITER tuned CSV splitK for prefill shapes.
        return None
    # gfx1250 ASM tile 64x512, K/sk >= 512 and %128, cap at 256 CTAs.
    tiles = ((m + 63) // 64) * ((n + 511) // 512)
    candidates = (8, 4, 2) if k >= 4096 else ((4, 2) if k >= 2048 else ())
    for sk in candidates:
        if k % (128 * sk) == 0 and (k // sk) >= 512 and tiles * sk <= 256:
            return sk
    return None


@register_custom_op(
    op_name="aiter_gfx1250_native_mxfp8_gemm",
    mutates_args=[],
    fake_impl=lambda x_2d, weight, weight_scale: x_2d.new_empty(
        (x_2d.shape[0], weight.shape[0]), dtype=torch.bfloat16
    ),
)
def _aiter_gfx1250_native_mxfp8_gemm(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    if not x_2d.is_contiguous() or x_2d.data_ptr() % 32 != 0:
        x_2d = x_2d.contiguous()
        if x_2d.data_ptr() % 32 != 0:
            x_2d = x_2d.clone()
    m, k = x_2d.shape
    n = weight.shape[0]
    if m == 0:
        return x_2d.new_empty((0, n), dtype=torch.bfloat16)
    if m == 1 and x_2d.stride(0) != k:
        # PyTorch marks (1, K) slices contiguous regardless of stride(0),
        # while AITER m32k4 quant checks stride(-2) % 16 == 0.
        x_2d = x_2d.as_strided((1, k), (k, 1))
    sk = _select_gfx1250_mxfp8_splitk(m, n, k)
    q_x, s_x = aiter_per_group_quant(
        x_2d,
        quant_dtype=aiter_dtypes.fp8,
        group_size=32,
        scale_type=aiter_dtypes.fp8_e8m0,
        scale_layout_m32k4=True,
    )
    ws_e8m0 = weight_scale.view(aiter_dtypes.fp8_e8m0)
    return aiter_gemm_a8w8_mxfp8(
        q_x,
        weight,
        s_x,
        ws_e8m0,
        dtype=torch.bfloat16,
        a_preshuffle=False,
        splitk=sk,
    )


def aiter_gfx1250_native_mxfp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Native 1x32 MXFP8 dense linear on gfx1250 via fused scale_layout_m32k4
    quant + B-preshuffled ASM gemm_a8w8_mxfp8 (a_preshuffle=False)."""
    if input_scale is not None:
        raise NotImplementedError(
            "aiter_gfx1250_native_mxfp8_linear expects unquantized activations "
            "(input_scale=None)."
        )
    out_dtype = output_dtype or input.dtype
    if input.dtype not in (torch.bfloat16, torch.float16) or out_dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        raise NotImplementedError(
            f"aiter_gfx1250_native_mxfp8_linear supports bfloat16/float16, "
            f"got input={input.dtype}, output={out_dtype}."
        )
    orig_shape = input.shape
    k = orig_shape[-1]
    n = weight.shape[0]
    if k != weight.shape[1]:
        raise ValueError(
            f"aiter_gfx1250_native_mxfp8_linear: input K={k} != weight K={weight.shape[1]}."
        )
    output_shape = [*orig_shape[:-1], n]
    x_2d = input.reshape(-1, k)
    out = _aiter_gfx1250_native_mxfp8_gemm(x_2d, weight, weight_scale)
    if out.dtype != out_dtype:
        out = out.to(out_dtype)
    if bias is not None:
        out = out + (bias if bias.dtype == out_dtype else bias.to(out_dtype))
    return out.view(*output_shape)


def xpu_mxfp8_scaled_mm_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MXFP8 dense linear on Intel XPU via torch scaled_mm BlockWise1x32: weight is
    [N, K] e4m3, weight_scale is row-major [N, K // 32] ue8m0 bytes."""
    group_size = 32
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    m, k = input_2d.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by {group_size} for MXFP8.")

    if input_scale is None:
        output_dtype = input.dtype
        if input_2d.dtype not in (torch.bfloat16, torch.float16):
            input_2d = input_2d.to(torch.bfloat16)
        from sgl_kernel import sgl_per_token_group_quant_8bit

        fp8_info = torch.finfo(torch.float8_e4m3fn)
        q_input = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=input.device)
        # Row-major [M, K // 32] e8m0, the layout the BlockWise1x32 probe expects; needs
        # sgl-kernel-xpu row-major ue8m0 output (port of sgl-project/sgl-kernel-xpu#357).
        x_scale = torch.empty(
            m, k // group_size, dtype=torch.float8_e8m0fnu, device=input.device
        )
        sgl_per_token_group_quant_8bit(
            input=input_2d,
            output_q=q_input,
            output_s=x_scale,
            group_size=group_size,
            eps=1e-10,
            fp8_min=fp8_info.min,
            fp8_max=fp8_info.max,
            scale_ue8m0=True,
            enable_v2=True,
        )
    else:
        output_dtype = torch.bfloat16
        q_input = input_2d
        x_scale = input_scale.view(torch.float8_e8m0fnu)

    # A reinterpreting view: the bytes are already e8m0 exponents.
    weight_scale_e8m0 = weight_scale.contiguous().view(torch.float8_e8m0fnu)
    output = torch.nn.functional.scaled_mm(
        q_input,
        weight.t(),
        x_scale,
        torch.nn.functional.ScalingType.BlockWise1x32,
        weight_scale_e8m0,
        torch.nn.functional.ScalingType.BlockWise1x32,
        bias=bias,
        output_dtype=output_dtype,
    )
    return output.view(*input.shape[:-1], weight.shape[0])


def deepgemm_w8a8_mxfp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    weight_scale_swizzled: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from sglang.kernels.ops.gemm.fp8_kernel import w8a8_mxfp8_matmul_deepgemm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    pre_quantized = input_scale is not None
    output_dtype = torch.bfloat16 if pre_quantized else input.dtype

    shape_supported = weight.shape[0] % 64 == 0 and weight.shape[1] % 128 == 0
    dtype_supported = output_dtype == torch.bfloat16

    if not (shape_supported and dtype_supported):
        if pre_quantized:
            raise ValueError(
                "Pre-quantized DeepGEMM input requires N % 64 == 0 and K % 128 == 0; "
                "its packed scales cannot be used by the FlashInfer fallback."
            )
        if weight_scale_swizzled is None:
            raise RuntimeError(
                f"DeepGEMM cannot serve this MXFP8 GEMM ({shape_supported=}, "
                f"{dtype_supported=}) and no FlashInfer fallback scale was prepared "
                "for this layer. Re-run with --fp8-gemm-backend=flashinfer_cutlass."
            )
        return flashinfer_mxfp8_blockscaled_linear(
            input=input,
            weight=weight,
            weight_scale=weight_scale_swizzled,
            input_scale=input_scale,
            bias=bias,
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    if pre_quantized:
        m, k = input_2d.shape
        if not (
            deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            and input.ndim == 2
            and input.is_contiguous()
            and input.dtype == torch.float8_e4m3fn
            and input_scale.dtype == torch.int32
            and input_scale.device == input.device
            and input_scale.shape == (m, k // 128)
            and input_scale.stride() == (1, ceil_align(m, 4))
            and k == weight.shape[1]
        ):
            raise ValueError(
                "Expected 2D contiguous FP8 input with packed, MN-major, "
                "TMA-aligned UE8M0 scales for DeepGEMM MXFP8."
            )
        q_input, x_scale = input_2d, input_scale
    else:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            32,
            column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        )

    # weight_scale format is set per-backend by _process_mxfp8_linear_weight_scale
    # (int32 packed TMA-aligned on Blackwell, float32 on Hopper); NOT uint8 — Triton form is routed to the fallback above.

    output = w8a8_mxfp8_matmul_deepgemm(
        q_input, weight, x_scale, weight_scale, output_dtype=output_dtype
    )
    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


def _dispatch_explicit_backend(backend: Fp8GemmRunnerBackend) -> Callable:
    """Dispatch based on explicitly selected backend."""
    if backend.is_flashinfer_trtllm():
        if not (get_platform().is_sm100 and is_flashinfer_available()):
            raise RuntimeError(
                "FlashInfer FP8 GEMM requested via --fp8-gemm-backend=flashinfer_trtllm, "
                "but FlashInfer is not available or not supported on this hardware. "
                "FlashInfer TRTLLM FP8 GEMM requires SM100/SM103 GPUs and FlashInfer."
            )
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_flashinfer_cutlass():
        if not (get_platform().is_blackwell and is_flashinfer_available()):
            raise RuntimeError(
                "FlashInfer FP8 GEMM requested via --fp8-gemm-backend=flashinfer_cutlass, "
                "but FlashInfer is not available or not supported on this hardware. "
                "FlashInfer CUTLASS FP8 GEMM requires Blackwell GPUs and FlashInfer."
            )
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_flashinfer_deepgemm():
        # _HAS_FLASHINFER_SM90_SWAPAB also guards the import: without the symbol
        # this callable would raise NameError on the first small-M forward.
        if not (
            get_platform().is_sm90
            and is_flashinfer_available()
            and _HAS_FLASHINFER_SM90_SWAPAB
        ):
            raise RuntimeError(
                "FlashInfer DeepGEMM with swapAB requested via --fp8-gemm-backend=flashinfer_deepgemm, "
                "but it's not available. This backend requires Hopper (SM90) GPUs, FlashInfer, "
                "and flashinfer.gemm.fp8_blockscale_gemm_sm90."
            )
        return flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_cutlass():
        if not get_platform().is_sm120:
            raise RuntimeError(
                "--fp8-gemm-backend=cutlass is deprecated on this hardware. "
                "Please switch to DeepGEMM or FlashInfer TRTLLM on SM90/SM100."
            )
        return cutlass_w8a8_block_fp8_linear_with_fallback

    elif backend.is_aiter():
        if not _use_aiter_ck:
            raise RuntimeError(
                "AITER backend requested via --fp8-gemm-backend=aiter, "
                "but AITER is not available. AITER requires AMD GPUs with "
                "SGLANG_USE_AITER=1 environment variable set."
            )
        return aiter_w8a8_block_fp8_linear

    elif backend.is_deep_gemm():
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise RuntimeError(
                "DeepGEMM backend requested via --fp8-gemm-backend=deep_gemm, "
                "but DeepGEMM is not available. This usually means the deep_gemm package "
                "is not installed or has been disabled via SGLANG_ENABLE_JIT_DEEPGEMM=0."
            )
        return deepgemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_triton():
        return triton_w8a8_block_fp8_linear

    elif backend.is_halops():
        # HALOps has no block-128 FP8 GEMM: its dense kernel takes group-32 MXFP8
        # operands only. Reaching here means a block-fp8 checkpoint was combined
        # with --fp8-gemm-backend=halops, which would otherwise silently run this
        # layer on a kernel the flag did not ask for.
        raise RuntimeError(
            "--fp8-gemm-backend=halops requires MXFP8 (group-32) weights, but this "
            "layer came from a block-fp8 checkpoint, which HALOps cannot serve. "
            "Run a BF16 checkpoint with --quantization mxfp8 (the online MXFP8 "
            "quantization), or use --fp8-gemm-backend=deep_gemm / flashinfer_cutlass "
            "for the block-fp8 checkpoint."
        )

    elif backend.is_xpu_scaled_mm():
        if not _is_xpu:
            raise RuntimeError(
                "FP8 GEMM requested via --fp8-gemm-backend=xpu_scaled_mm, "
                "but that backend requires an Intel XPU."
            )
        return torch_w8a8_block_fp8_linear

    else:
        raise ValueError(f"Unknown FP8 GEMM backend: {backend}")


def check_deterministic_block_fp8_backend() -> None:
    """Refuse a block-FP8 GEMM backend that is not batch-invariant in deterministic
    mode; called by every layer that runs block-FP8 weights."""
    if get_fp8_gemm_runner_backend().is_aiter() and _deterministic_inference_enabled():
        # Measured on MI350X: Qwen3.8-27B-FP8 matched its logprobs in only 289 of
        # 1,275 responses with the AITER block-FP8 GEMM.
        raise ValueError(
            "--fp8-gemm-backend aiter is not batch-invariant for block-FP8 "
            "linears, so it cannot be used with --enable-deterministic-inference. "
            "Use --fp8-gemm-backend auto or triton."
        )


def _deterministic_inference_enabled() -> bool:
    # Standalone layers (diffusion) are built without a published exec config.
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )


def _dispatch_auto_backend(act_scale_ue8m0: bool = False) -> Callable:
    """Auto-select the best backend based on hardware capabilities."""
    # Priority order for auto selection:
    # 1. DeepGEMM (if enabled and available); on H20 the FlashInfer hybrid, which
    #    routes 1 <= M < 32 to the swapAB kernel
    # 2. FlashInfer TRTLLM (if Blackwell GPU and FlashInfer available)
    # 3. CUTLASS (if SM120 GPU and CUDA 12.8+)
    # 4. AITER (if AMD GPU with AITER enabled)
    # 5. NPU (Ascend)
    # 6. XPU (Intel GPU, PyTorch torch._scaled_mm)
    # 7. Triton (fallback)

    if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        # On H20 the FlashInfer entry point is a strict superset of plain
        # DeepGEMM: 1 <= M < 32 takes the swapAB kernel and every other M is
        # handed to DeepGEMM. Decode sits in that band, and on H20 it is
        # compute-bound, so narrow-M is where the queue lives (17.51 -> 10.53 ms
        # TPOT at M=1). H100/H200 make the same call bandwidth-bound, measure
        # within noise, and keep the DeepGEMM default.
        # ue8m0 activation scales stay on DeepGEMM: that path binds
        # act_scale_ue8m0 through this exact callable below, and the FlashInfer
        # entry point quantizes the activation itself with fp32 scales.
        # --fp8-gemm-backend=deep_gemm still selects plain DeepGEMM everywhere.
        # ...but not when something below depends on one fixed kernel for every M:
        #   act_scale_ue8m0 is bound through deepgemm_w8a8_block_fp8_linear_with_fallback
        #     (this callable has no such parameter and quantizes the activation
        #     itself with fp32 scales), so returning the hybrid would drop it.
        #   SGLANG_ENABLE_FP8_BLOCK_GEMV routes M=1 to hopper_fp8_block_gemv inside
        #     deepgemm_w8a8_block_fp8_linear_with_fallback; taking the hybrid here
        #     would silently skip that opt-in.
        #   batch-invariant / deterministic inference promises that a request's
        #     output does not depend on what else is in the batch, which a kernel
        #     that switches at M=32 would break.
        if (
            _HAS_FLASHINFER_SM90_SWAPAB
            and _is_h20()
            and not act_scale_ue8m0
            and not _h20_swapab_opt_out()
        ):
            return flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback
        return deepgemm_w8a8_block_fp8_linear_with_fallback
    elif get_platform().is_blackwell and is_flashinfer_available():
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback
    elif get_platform().is_sm120:
        return cutlass_w8a8_block_fp8_linear_with_fallback
    elif _use_aiter_ck and _deterministic_inference_enabled():
        # AITER switches kernels and split-K settings with the number of tokens and
        # can differ run to run; the Triton GEMM uses one tile configuration per
        # weight shape and no split-K. Other layouts (32x32 UE8M0 on the MXFP8
        # routes) keep their own dispatch.
        return triton_w8a8_block_fp8_linear
    elif _use_aiter_ck:
        return aiter_w8a8_block_fp8_linear
    elif _use_aiter_mxfp8_gfx1250:
        return aiter_mxfp8_gfx1250_block_fp8_linear
    elif is_npu_arch35() and (
        # UE8M0 checkpoints are served in the MXFP8 layout losslessly; plain
        # block-FP8 ones (fp32 scales) only join them when load-time
        # requantization is explicitly enabled (lossy, see
        # process_npu_arch35_mxfp8_linear_weights), else Triton emulates.
        act_scale_ue8m0 or envs.SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8.get()
    ):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_w8a8_mxfp8_linear,
        )

        return npu_w8a8_mxfp8_linear
    elif _is_xpu:
        return torch_w8a8_block_fp8_linear
    else:
        return triton_w8a8_block_fp8_linear


def initialize_fp8_gemm_config() -> None:
    """Initialize FP8 GEMM configuration."""
    global FP8_GEMM_RUNNER_BACKEND

    backend = get_exec().kernel.fp8_gemm_runner_backend
    if backend == "auto" and get_platform().is_sm120:
        backend = "cutlass"
    elif backend == "auto" and get_platform().is_sm110:
        # DeepGEMM's block-FP8 kernel does not support SM110.
        backend = "triton"
    elif backend == "auto" and get_platform().is_xpu:
        backend = "xpu_scaled_mm"

    backend = Fp8GemmRunnerBackend(backend)

    FP8_GEMM_RUNNER_BACKEND = backend


def get_fp8_gemm_runner_backend() -> Fp8GemmRunnerBackend:
    """Get the current FP8 GEMM runner backend."""
    global FP8_GEMM_RUNNER_BACKEND
    if FP8_GEMM_RUNNER_BACKEND is None:
        FP8_GEMM_RUNNER_BACKEND = Fp8GemmRunnerBackend.AUTO
    return FP8_GEMM_RUNNER_BACKEND


def _trtllm_block_fp8_prefers_cutlass(m: int, n: int, k: int) -> bool:
    """Whether a block-FP8 GEMM routed to FlashInfer's TRT-LLM groupwise kernel
    should run its CUTLASS groupwise kernel instead (same FP32 scales): TRT-LLM
    has no tactic for K % 256 != 0, and above m * n = 2^20 CUTLASS was never
    slower on B200. K < 256 stays on the caller's Triton fallback."""
    return k >= 256 and (k % 256 != 0 or m * n > (1 << 20))


def flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    input_2d = input.view(-1, input.shape[-1])
    backend = _get_flashinfer_groupwise_backend()
    # A pre-quantized input is the fp8 per-token-group q and its fp32
    # (m, k // block_k) scales, row- or column-major, and gives bf16 like the
    # other backends that accept one.
    out_dtype = torch.bfloat16 if input_scale is not None else input_2d.dtype
    if (
        backend == "trtllm"
        and out_dtype == torch.bfloat16
        and weight.shape[0] % block_size[0] == 0
        and _trtllm_block_fp8_prefers_cutlass(
            input_2d.shape[0], weight.shape[0], input_2d.shape[1]
        )
    ):
        # Decided per call, so each CUDA graph batch size gets its own kernel.
        backend = "cutlass"
    # Fall back to triton for non-supported formats.
    # TODO: Check if flashinfer supports other output dtypes besides bf16.
    if backend == "trtllm" and (
        input_2d.shape[1] % 256 != 0 or out_dtype != torch.bfloat16
    ):
        return triton_w8a8_block_fp8_linear(
            input,
            weight,
            block_size,
            weight_scale,
            # Triton reads its scales row-major.
            None if input_scale is None else input_scale.contiguous(),
            bias,
        )

    output_shape = [*input.shape[:-1], weight.shape[0]]
    num_tokens = input_2d.shape[0]
    # FlashInfer runs CUTLASS M <= 32 on a small-batch kernel that takes any M;
    # the SM100 kernel above it rejects M % 4 != 0 (e.g. M = 1025).
    row_alignment = 4 if num_tokens > 32 else 1

    # TRTLLM uses the existing SGLang column-major scale layout.
    # CUTLASS with scale_major_mode="MN" expects (k//block_k, m).
    if input_scale is None:
        if backend == "cutlass":
            # Column-major scales: the transpose is the (k//block_k, m) layout.
            q_input, x_scale = sglang_per_token_group_quant_fp8_row_padded(
                input_2d, block_size[1], row_alignment=row_alignment
            )
            x_scale = x_scale.t()
        else:
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], column_major_scales=True
            )
    else:
        assert input.dtype == torch.float8_e4m3fn, (
            f"pre-quantized input must be float8_e4m3fn, got {input.dtype}"
        )
        expected = (num_tokens, input_2d.shape[1] // block_size[1])
        assert input_scale.shape == expected, (
            f"pre-quantized input scales must be {expected}, "
            f"got {tuple(input_scale.shape)}"
        )
        if backend == "trtllm":
            q_input = input_2d
            x_scale = input_scale.t().contiguous().t()
        else:
            # One copy, straight into the (k // block_k, m) layout CUTLASS reads.
            q_input, x_scale = input_2d, input_scale.t()
            row_pad = ceil_align(num_tokens, row_alignment) - num_tokens
            if row_pad:
                q_input = torch.nn.functional.pad(q_input, (0, 0, 0, row_pad))
                x_scale = torch.nn.functional.pad(x_scale, (0, row_pad), value=1.0)
            else:
                x_scale = x_scale.contiguous()
    if backend == "cutlass":
        block_n, block_k = block_size
        m, k = q_input.shape
        n = weight.shape[0]
        expected_x_scale_shape = (k // block_k, m)
        expected_weight_scale_shape = (k // block_k, n // block_n)
        if weight_scale.shape == (n // block_n, k // block_k):
            weight_scale = weight_scale.transpose(-1, -2).contiguous()
        assert x_scale.shape == expected_x_scale_shape, (
            "FlashInfer CUTLASS groupwise FP8 expects A scale layout "
            f"(k//block_k, m) for scale_major_mode='MN', got {tuple(x_scale.shape)}; "
            f"expected {expected_x_scale_shape}. "
            f"strides={x_scale.stride()} is_contiguous={x_scale.is_contiguous()} "
            f"m={m} n={n} k={k} block_size={block_size}"
        )
        assert weight_scale.shape == expected_weight_scale_shape, (
            "FlashInfer CUTLASS groupwise FP8 expects B scale layout "
            f"(k//block_k, n//block_n) for scale_major_mode='MN', got {tuple(weight_scale.shape)}; "
            f"expected {expected_weight_scale_shape}. "
            f"strides={weight_scale.stride()} is_contiguous={weight_scale.is_contiguous()} "
            f"m={m} n={n} k={k} block_size={block_size}"
        )
        assert x_scale.dtype == torch.float32, (
            "FlashInfer CUTLASS groupwise FP8 expects x_scale dtype float32, "
            f"got {x_scale.dtype}."
        )
        assert weight_scale.dtype == torch.float32, (
            "FlashInfer CUTLASS groupwise FP8 expects weight_scale dtype float32, "
            f"got {weight_scale.dtype}."
        )
    # TRTLLM path continues using the original quantized scale layout.
    output = gemm_fp8_nt_groupwise(
        q_input,
        weight,
        x_scale,
        weight_scale,
        out_dtype=out_dtype,
        backend=backend,
    )

    if bias is not None:
        output += bias

    return output[:num_tokens].to(dtype=out_dtype).view(*output_shape)


def flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    FlashInfer DeepGEMM backend for SM90 (Hopper) with swapAB optimization.

    Uses flashinfer.gemm.fp8_blockscale_gemm_sm90 which automatically selects
    the swapAB kernel for small M dimensions (M < 32) for better performance
    during decoding/low batch size scenarios.

    For SM90 (Hopper), this uses the DeepGEMM JIT with automatic swapAB selection.
    """
    # fp8_blockscale_gemm_sm90 quantizes the activation itself and takes no static
    # per-tensor input scale, and its scale tensor is per-token (block 1x128) or
    # per-block (128x128) -- the call below passes no block size, so any other
    # layout would index the wrong scales. DeepGEMM is the runner `auto` used for
    # those checkpoints before this change, and falls back to Triton on its own;
    # without JIT DeepGEMM, go straight to Triton rather than assert inside it.
    # Unpacked and compared as ints because this runs on every call, not just at
    # runner selection: allocating `list(block_size)` here shows up on the eager
    # decode path.
    block_n, block_k = block_size
    if input_scale is not None or block_k != 128 or block_n not in (1, 128):
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            return deepgemm_w8a8_block_fp8_linear_with_fallback(
                input, weight, block_size, weight_scale, input_scale, bias
            )
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    output_dtype = input.dtype
    dtype_supported = output_dtype == torch.bfloat16

    # fp8_blockscale_gemm_sm90 requires: N % 64 == 0, K % 128 == 0
    shape_supported = weight.shape[0] % 64 == 0 and weight.shape[1] % 128 == 0

    # Keep this backend to 1 <= M < 32, mirroring vLLM's
    # FlashInferFp8DeepGEMMDynamicBlockScaledKernel. fp8_blockscale_gemm_sm90 is
    # one entry point over two kernels and only the M < 32 swapAB half is worth
    # taking:
    #   M >= 32 picks the non-swapAB kernel, which is slower than DeepGEMM (worst
    #     just above the threshold) and, on some checkpoints, less accurate.
    #   M == 0 hard-fails inside the kernel ("Check failed: (input_ptr !=
    #     nullptr)"). Empty batches are a normal steady-state input, not an edge
    #     case: DP attention hands an idle rank a zero-token forward so the
    #     collectives stay in sync (ScheduleBatch.prepare_for_idle).
    # Same shape of guard as the gfx95 CK M bound below.
    m_supported = 1 <= input.view(-1, input.shape[-1]).shape[0] < 32

    if not m_supported and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        # DeepGEMM covers both ends and falls back to triton on its own for
        # shapes it cannot serve.
        return deepgemm_w8a8_block_fp8_linear_with_fallback(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    if not (shape_supported and dtype_supported and m_supported):
        if weight_scale.dtype == torch.int32:
            weight_scale = _unpack_ue8m0_scale_for_triton(
                weight_scale, weight.shape, block_size
            )
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    # - input: (M, K) BF16 or FP8
    # - weight: (N, K) FP8 with weight_scale
    # - weight_scale: (N, K//128) for per-token or (N//128, K//128) for per-block

    output = fp8_blockscale_gemm_sm90(
        input_2d,
        weight,
        input_scale=None,  # BF16 input, internal quantization
        weight_scale=weight_scale,
        out_dtype=output_dtype,
    )

    if bias is not None:
        output += bias
    return output.view(*output_shape)


def cutlass_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # TODO: add more robust shape check here
    shape_supported = weight.shape[0] % 128 == 0 and weight.shape[1] % 128 == 0

    if input_scale is not None:
        # Pre-quantized activation (SGLANG_OPT_MOE_QUANT_ONCE): ``input`` is
        # the fp8 per-token-group-128 q (rows possibly padded to a multiple
        # of 4), ``input_scale`` the matching column-major scales
        # (stride(0) == 1). Output keeps the (padded) row count; the caller
        # slices back to the true token count.
        assert shape_supported, (
            "pre-quantized fp8 input requires cutlass-supported weight shapes "
            f"(got {tuple(weight.shape)})"
        )
        assert input.dtype == torch.float8_e4m3fn
        input_2d = input.view(-1, input.shape[-1])
        output = fp8_blockwise_scaled_mm(
            input_2d, weight.T, input_scale, weight_scale.T, out_dtype=torch.bfloat16
        )
        if bias is not None:
            output += bias
        return output.view(*input.shape[:-1], weight.shape[0])

    if not shape_supported:
        # fallback to triton
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    # Quantize into row-padded buffers so the sgl-kernel wrapper's per-call
    # pad_tensor() on mat_a / scales_a short-circuits (saves 2x fill + 2x cat
    # kernels per GEMM). weight_scale.T is left as a K-major view because the
    # kernel requires scales_b.stride(0) == 1 and materializes it internally.
    q_input, x_scale = sglang_per_token_group_quant_fp8_row_padded(
        input_2d, block_size[1]
    )
    output = fp8_blockwise_scaled_mm(
        q_input, weight.T, x_scale, weight_scale.T, out_dtype=input_2d.dtype
    )
    if output.shape[0] != input_2d.shape[0]:
        # GEMM ran on the row-padded buffer; drop the padding rows.
        output = output[: input_2d.shape[0]]
    if bias is not None:
        output += bias
    return output.to(dtype=input_2d.dtype).view(*output_shape)


def _ue8m0_deepgemm_skips_block32(
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor],
) -> bool:
    # UE8M0 DeepGEMM casts block32 fp32 scales itself: it takes only weights the
    # load found power-of-two scaled, and no pre-quantized input, which nothing checks.
    if list(block_size) != [32, 32] or not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        return False
    return input_scale is not None or not getattr(weight_scale, "power_of_two", False)


def _fp8_block_gemv_enabled() -> bool:
    if not (get_platform().is_sm90 and envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.get()):
        return False
    from sglang.srt.layers.quantization.mxfp8_input import (
        batch_invariant_or_deterministic,
    )

    return not batch_invariant_or_deterministic()


def _use_blackwell_fp8_block_gemv(
    m: int,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: List[int],
) -> bool:
    n, k = weight.shape
    return (
        use_blackwell_fp8_block_gemv(m, n, k, block_size)
        and get_fp8_gemm_runner_backend().is_auto()
        and not _deterministic_inference_enabled()
        and not is_batch_invariant_mode_enabled()
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight_scale.dtype == torch.int32
        and weight_scale.shape == (n, ceil_div(k // 128, 4))
    )


def _use_fp8_block_gemv(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: Optional[List[int]] = None,
) -> bool:
    return (
        input_2d.is_cuda
        and input_2d.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and weight.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.float32
        and weight.device == input_2d.device == weight_scale.device
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
        and input_2d.is_contiguous()
        and input_2d.shape[1] == weight.shape[1]
        and weight_scale.shape
        == ((weight.shape[0] + 127) // 128, weight.shape[1] // 128)
        and use_hopper_fp8_block_gemv(
            input_2d.shape[0],
            weight.shape[0],
            weight.shape[1],
            block_size,
            device=input_2d.device,
        )
    )


def _use_fp8_block32_gemv(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: Optional[List[int]] = None,
) -> bool:
    return (
        weight.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.float32
        and use_hopper_fp8_block32_gemv(
            input_2d.shape[0], weight.shape[0], weight.shape[1], block_size
        )
    )


def can_use_fused_kda_output_quant(
    linear: LinearBase,
    m: int,
    k: int,
    input_dtype: torch.dtype,
) -> bool:
    if not envs.SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT.get() or not 1 <= m <= 8:
        return False
    # Import lazily: fp8.py imports this module while defining Fp8LinearMethod.
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    quant_method = linear.quant_method
    if not isinstance(quant_method, Fp8LinearMethod):
        return False
    if not (
        input_dtype == torch.bfloat16
        and quant_method.block_quant
        and not quant_method.use_marlin
        and not quant_method.use_mxfp8
        and not quant_method.block_fp8_as_mxfp8
        and not (
            isinstance(quant_method.quant_config, Fp8Config)
            and quant_method.quant_config.scale_fmt == "ue8m0"
        )
        and quant_method.w8a8_block_fp8_linear
        is deepgemm_w8a8_block_fp8_linear_with_fallback
        and tuple(quant_method.weight_block_size) == (128, 128)
        and linear.bias is None
    ):
        return False

    weight = linear.weight
    weight_scale = linear.weight_scale_inv
    if weight.ndim != 2:
        return False
    n = weight.shape[0]
    if not (
        weight.dtype == torch.float8_e4m3fn
        and weight.is_cuda
        and weight.device == weight_scale.device
        and weight.shape[1] == k
        and weight.is_contiguous()
        and weight_scale.dtype == torch.float32
        and weight_scale.shape == ((n + 127) // 128, k // 128)
        and weight_scale.is_contiguous()
    ):
        return False
    return _fp8_block_gemv_enabled() and use_hopper_fp8_block_gemv(
        m, n, k, quant_method.weight_block_size, device=weight.device
    )


def fp8_block_gemv_with_side(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: List[int],
    side_weight: torch.Tensor,
    act_scale_ue8m0: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not (
        _fp8_block_gemv_enabled()
        and input_2d.dtype == torch.bfloat16
        and _use_fp8_block_gemv(input_2d, weight, weight_scale, block_size)
        and side_weight.device == input_2d.device
        and use_hopper_fp8_block_gemv_side(side_weight, input_2d.shape[1])
    ):
        return None
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input_2d, block_size[1], scale_ue8m0=act_scale_ue8m0
    )
    return hopper_fp8_block_gemv(
        q_input, x_scale, weight, weight_scale, x_bf16=input_2d, side_w=side_weight
    )


def _deepgemm_block_fp8_supported(
    weight_shape: Tuple[int, int], block_size: List[int], output_dtype: torch.dtype
) -> bool:
    if output_dtype != torch.bfloat16:
        return False
    n, k = weight_shape
    if list(block_size) == [32, 32] and (
        get_platform().is_sm90 or get_platform().is_sm100
    ):
        return n % 8 == 0 and k % 32 == 0
    return list(block_size) == [128, 128] and n % 64 == 0 and k % 128 == 0


def _deepgemm_packed_input_valid(input, weight, input_scale, weight_scale) -> bool:
    """Validate the group-128, column-major TMA layout for packed activations."""
    if input.ndim != 2 or weight.ndim != 2:
        return False
    m, k = input.shape
    packed_groups = ceil_div(k // 128, 4)
    padded_m = ceil_align(m, 4)
    return (
        input.is_cuda
        and input.is_contiguous()
        and k == weight.shape[1]
        and input.device == weight.device == input_scale.device == weight_scale.device
        and input_scale.shape == (m, packed_groups)
        and (m == 0 or input_scale.stride() == (1, padded_m))
        and input.data_ptr() % 16 == 0
        and input_scale.data_ptr() % 16 == 0
    )


def deepgemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    act_scale_ue8m0: bool = False,
    weight_bf16: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``output``: optional caller-owned storage of the result's shape. DeepGEMM
    writes a contiguous bf16 one directly; every other case computes and copies."""
    output_dtype = torch.bfloat16 if input_scale is not None else input.dtype
    if output is not None:
        assert output.shape == (*input.shape[:-1], weight.shape[0])
    input_2d = input.view(-1, input.shape[-1])
    # DeepGEMM's result is bf16; it can land in the caller's storage as is
    direct = (
        output is not None
        and output.dtype == output_dtype == torch.bfloat16
        and output.is_contiguous()
    )
    gemm_out = output.view(-1, weight.shape[0]) if direct else None

    def _finish(result: torch.Tensor) -> torch.Tensor:
        return result if output is None else output.copy_(result)

    if (
        input_scale is None or input_scale.dtype == torch.float32
    ) and _fp8_block_gemv_enabled():
        block_size_tuple = tuple(block_size)
        if block_size_tuple == (128, 128) and _use_fp8_block_gemv(
            input_2d, weight, weight_scale
        ):
            if (
                input_scale is not None
                and input_scale.device == input.device
                and input_scale.shape == (input_2d.shape[0], input_2d.shape[1] // 128)
                and input_scale.is_contiguous()
            ):
                result = hopper_fp8_block_gemv(
                    input_2d, input_scale, weight, weight_scale, out=gemm_out
                )
            elif input_scale is None:
                q_input, x_scale = sglang_per_token_group_quant_fp8(
                    input_2d, 128, scale_ue8m0=act_scale_ue8m0
                )
                result = hopper_fp8_block_gemv(
                    q_input, x_scale, weight, weight_scale, out=gemm_out
                )
            else:
                result = None
            if result is not None:
                if bias is not None:
                    result += bias
                if direct:
                    return output
                return _finish(result.view(*input.shape[:-1], weight.shape[0]))
        elif block_size_tuple == (32, 32) and _use_fp8_block32_gemv(
            input_2d, weight, weight_scale
        ):
            if (
                input_scale is not None
                and input_2d.dtype == torch.float8_e4m3fn
                and input_scale.is_contiguous()
            ):
                result = hopper_fp8_block32_gemv_fp8(
                    input_2d, input_scale, weight, weight_scale, out=gemm_out
                )
            elif (
                input_scale is None
                and act_scale_ue8m0
                and input_2d.dtype == torch.bfloat16
            ):
                if input_2d.shape[1] <= 1280:
                    result = hopper_fp8_block32_gemv_bf16(
                        input_2d, weight, weight_scale, out=gemm_out
                    )
                else:
                    q_input, x_scale = sglang_per_token_group_quant_fp8(
                        input_2d, 32, scale_ue8m0=True
                    )
                    result = hopper_fp8_block32_gemv_fp8(
                        q_input, x_scale, weight, weight_scale, out=gemm_out
                    )
            else:
                result = None
            if result is not None:
                if bias is not None:
                    result += bias
                if direct:
                    return output
                return _finish(result.view(*input.shape[:-1], weight.shape[0]))

    # DeepGEMM accepts a partial final K block when both operands carry ceil(K / 128)
    # scales; its TMA descriptors need 16-byte-aligned base pointers and fp8 row strides.
    prequant_k_tail = (
        input_scale is not None
        and list(block_size) == [128, 128]
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % block_size[1] != 0
        and weight.shape[1] % 16 == 0
        and input.is_contiguous()
        and weight.is_contiguous()
        and input.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )
    deepgemm_supported = weight.ndim == 2 and (
        prequant_k_tail
        or _deepgemm_block_fp8_supported(weight.shape, block_size, output_dtype)
    )
    if input_scale is not None:
        if input_scale.dtype == torch.int32:
            # Packed activation scales cannot go through the Triton fallback.
            if not (
                deepgemm_supported
                and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
                and list(block_size) == [128, 128]
                and _deepgemm_packed_input_valid(
                    input, weight, input_scale, weight_scale
                )
            ):
                raise ValueError(
                    "Pre-quantized DeepGEMM block-FP8 input requires supported "
                    "[128, 128] weights and TMA-aligned, column-major packed UE8M0 scales"
                )
        else:
            # Block32 pre-quantized input uses the Triton fallback.
            assert (
                list(block_size) == [32, 32]
                or not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            )
        assert input.dtype == torch.float8_e4m3fn
    # TODO: https://github.com/sgl-project/sglang/pull/6890#issuecomment-2943395737
    if not deepgemm_supported or _ue8m0_deepgemm_skips_block32(
        block_size, weight_scale, input_scale
    ):
        # fall back to triton
        # If weight_scale is in UE8M0 packed format (int32), convert back to float32
        # UE8M0 format has shape (N, K//block_k//4) with dtype int32
        # Triton expects shape (N//block_n, K//block_k) with dtype float32
        if weight_scale.dtype == torch.int32:
            weight_scale = _unpack_ue8m0_scale_for_triton(
                weight_scale, weight.shape, block_size
            )
        return _finish(
            triton_w8a8_block_fp8_linear(
                input,
                weight,
                block_size,
                weight_scale,
                input_scale,
                bias,
                act_scale_ue8m0=act_scale_ue8m0,
                weight_bf16=weight_bf16,
            )
        )

    if input_scale is not None:
        # Pre-quantized activations retain their group size and scale format.
        # DeepGEMM aligns fp32 scale storage for TMA when needed.
        input_2d = input.view(-1, input.shape[-1])
        if input_2d.shape[0] == 0:
            result = torch.empty(
                (*input.shape[:-1], weight.shape[0]),
                dtype=output_dtype,
                device=input.device,
            )
            return _finish(result)
        if input_scale.dtype == torch.int32 and _use_blackwell_fp8_block_gemv(
            input_2d.shape[0], weight, weight_scale, block_size
        ):
            result = blackwell_fp8_block_gemv(
                input_2d, input_scale, weight, weight_scale, out=gemm_out
            )
        else:
            result = w8a8_block_fp8_matmul_deepgemm(
                input_2d,
                weight,
                input_scale,
                weight_scale,
                block_size,
                output_dtype=output_dtype,
                output=gemm_out,
            )
        if bias is not None:
            result += bias
        if direct:
            return output
        return _finish(result.view(*input.shape[:-1], weight.shape[0]))

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    if get_platform().is_sm90 and act_scale_ue8m0:
        # Keep the checkpoint's power-of-two activation quantization. SM90
        # consumes fp32 col-major TMA-aligned scales; emitting that layout
        # directly avoids deep_gemm::transpose_fp32 on every GEMM.
        if (
            input_2d.dtype == torch.bfloat16
            and block_size[1] == 32
            and input_2d.data_ptr() % 32 == 0
        ):
            from sglang.kernels.ops.quantization.fp8_kernel import (
                create_per_token_group_quant_fp8_output_scale,
            )

            x_scale = create_per_token_group_quant_fp8_output_scale(
                x_shape=input_2d.shape,
                device=input_2d.device,
                group_size=block_size[1],
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=False,
            )
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], scale_ue8m0=True, output_s=x_scale
            )
        else:
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], scale_ue8m0=True
            )
    elif not _is_musa and not _is_sail:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        )
    elif _is_sail:
        # SAIL DeepGEMM needs a column-major LHS scale; producing that layout
        # directly lets get_col_major_tma_aligned_tensor short-circuit and avoids
        # a transpose copy on every GEMM. scale_tma_aligned stays off because SAIL
        # DeepGEMM uses aligned_m == m and does not pad the M axis.
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
            column_major_scales=True,
        )
    else:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
        )

    result = w8a8_block_fp8_matmul_deepgemm(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        output_dtype=output_dtype,
        output=gemm_out,
    )
    if bias is not None:
        result += bias
    if direct:
        return output
    return _finish(result.to(dtype=output_dtype).view(*output_shape))


def _unpack_ue8m0_scale_for_triton(
    sf_packed: torch.Tensor,
    weight_shape: Tuple[int, int],
    block_size: List[int],
) -> torch.Tensor:
    """
    Unpack UE8M0 packed scale tensor back to float32 format for triton kernel.

    The UE8M0 format packs scales as:
    - Shape: (N, K//block_k//4) with dtype int32
    - Each int32 contains 4 uint8 scale values

    Triton expects:
    - Shape: (N//block_n, K//block_k) with dtype float32

    Args:
        sf_packed: Packed scale tensor with shape (N, packed_k_groups) and dtype int32
        weight_shape: (N, K) shape of the weight tensor
        block_size: [block_n, block_k] quantization block size

    Returns:
        Unpacked scale tensor with shape (n_groups, k_groups) and dtype float32
    """
    assert sf_packed.dtype == torch.int32
    assert len(sf_packed.shape) == 2

    N, K = weight_shape
    block_n, block_k = block_size
    n_groups = ceil_div(N, block_n)
    k_groups = ceil_div(K, block_k)

    mn_repeat, k_div_4 = sf_packed.shape
    k_packed = k_div_4 * 4

    # Unpack int32 -> 4x uint8 -> float32
    # Each uint8 represents an exponent in UE8M0 format
    sf_u8 = sf_packed.contiguous().view(torch.uint8).view(mn_repeat, k_packed)
    sf_fp32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)

    # Handle row dimension - may have 128x replication or direct mapping
    if mn_repeat == N:
        # Rows are replicated 128 times, take every 128th row
        # sf_fp32 shape: (N, k_packed) -> (n_groups, k_packed)
        # Select representative rows at indices 0, 128, 256, ...
        indices = torch.arange(0, N, block_n, device=sf_packed.device)
        sf_fp32 = sf_fp32.index_select(0, indices)
    elif mn_repeat == n_groups:
        # Already in the correct n_groups format
        pass
    else:
        raise ValueError(
            f"Unexpected scale shape: sf_packed.shape={sf_packed.shape}, "
            f"weight_shape={weight_shape}, block_size={block_size}"
        )

    # Crop k dimension to expected size (remove padding if any)
    sf_fp32 = sf_fp32[:, :k_groups].contiguous()

    return sf_fp32


def fp8_input_quant_format(weight: torch.Tensor, num_tokens: int) -> str:
    """What a fused producer may quantize the input of an MXFP8-converted linear (one
    with the rowwise copy) to: "fp8_per_token" as ``aiter.per_token_quant_hip`` for the
    rowwise GEMM, "fp8" as ``aiter_per1x128_quant`` for the bpreshuffle block GEMM, or
    "" when aiter_w8a8_block_fp8_linear must quantize it itself."""
    if getattr(weight, "_ptpc_weight", None) is None:
        return ""
    if num_tokens <= MXFP8_DENSE_PTPC_DECODE_MAX_M:
        return "fp8_per_token"
    return "fp8" if _use_aiter_bpreshuffle_gfx95 else ""


# Scoped replacement of the gfx950 bpreshuffle block-fp8 GEMM below, armed for one
# DeepSeek-V4 attention block by layers/attention/dsv4/hip_attn_block.py; returns None
# for every GEMM it does not take. Module state: set only by bpreshuffle_gemm_override's
# try/finally on the forward thread, so it is None for any call outside that block.
_bpreshuffle_gemm_override: Optional[Callable[..., Optional[torch.Tensor]]] = None
# (weight, rows) -> True for a GEMM the armed override takes; a load-bound
# _attn_proj_gemm on that weight steps aside so the override sees it.
_bpreshuffle_gemm_claims: Optional[Callable[[torch.Tensor, int], bool]] = None


@contextmanager
def bpreshuffle_gemm_override(
    fn: Callable[..., Optional[torch.Tensor]],
    claims: Callable[[torch.Tensor, int], bool],
):
    global _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims
    prev = (_bpreshuffle_gemm_override, _bpreshuffle_gemm_claims)
    _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims = fn, claims
    try:
        yield
    finally:
        _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims = prev


def aiter_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    bpreshuffled: bool = False,
) -> torch.Tensor:
    # assert input_scale is None
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    output_dtype = torch.bfloat16 if input_scale is not None else input.dtype
    # DP-attention idle ranks run zero-token forwards (eager has no padded graph
    # bucket); CK blockscale GEMM fails M == 0 with invalid configuration argument.
    if input_2d.shape[0] == 0:
        return input.new_empty(output_shape, dtype=output_dtype)

    # dense linears converted from MXFP8 carry a rowwise-fp8 copy; its ptpc GEMM
    # beats the block-fp8 GEMMs at decode-sized M
    ptpc_weight = getattr(weight, "_ptpc_weight", None)
    if input_scale is None:
        if (
            ptpc_weight is not None
            and input_2d.shape[0] <= MXFP8_DENSE_PTPC_DECODE_MAX_M
        ):
            out = apply_fp8_ptpc_linear(
                input=input_2d,
                weight=ptpc_weight,
                weight_scale=weight._ptpc_scale,
                bias=bias,
            )
            return out.to(input.dtype).view(*output_shape)
    elif ptpc_weight is not None and input_scale.shape == (input_2d.shape[0], 1):
        # quantized per token by a fused producer, see fp8_input_quant_format
        out = apply_fp8_ptpc_linear(
            input=(input_2d, input_scale),
            weight=ptpc_weight,
            weight_scale=weight._ptpc_scale,
            bias=bias,
        )
        return out.view(*output_shape)

    # DeepSeek-V4 e8m0 mxscale route (SGLANG_DSV4_DENSE_MXSCALE): same
    # (16, 16)-preshuffled weight, e8m0 copy of its scale. A producer that
    # already emitted an fp32-scale operand keeps the fp32 GEMM below.
    mx_w_scale = getattr(weight, "_mxscale_w_scale", None)
    if is_e8m0_scale(input_scale) or (mx_w_scale is not None and input_scale is None):
        if mx_w_scale is None:
            raise RuntimeError(
                "e8m0-scaled fp8 activation reached a linear without an e8m0 "
                f"weight scale (weight {tuple(weight.shape)})"
            )
        out_dtype = torch.bfloat16 if input_scale is not None else input_2d.dtype
        if input_2d.shape[0] == 0:
            return input_2d.new_empty(output_shape, dtype=out_dtype)
        if input_scale is None:
            q_input, x_scale = quant_fp8_e8m0_128(input_2d)
        else:
            q_input, x_scale = input_2d, input_scale
        output = gemm_a8w8_blockscale_bpreshuffle(
            q_input, weight, x_scale, mx_w_scale, dtype=torch.bfloat16
        )
        if bias is not None:
            output += bias
        return output.to(dtype=out_dtype).view(*output_shape)

    # A per-shape gfx950 GEMM bound to this weight at load (DeepSeek-V4 attention
    # projections, deepseek_v4_attn_proj_gfx950); None outside its tuned rows keeps the chain below.
    proj_gemm = getattr(weight, "_attn_proj_gemm", None)
    if (
        proj_gemm is not None
        and _use_aiter_bpreshuffle_gfx95
        and input_scale is None
        and bias is None
        and not (
            _bpreshuffle_gemm_claims is not None
            and _bpreshuffle_gemm_claims(weight, input_2d.shape[0])
        )
    ):
        out = proj_gemm(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    n, k = weight.shape
    # gfx942: Fp8LinearMethod passes bpreshuffled for a weight it preshuffled at load.
    use_bp_gemm = _use_aiter_bpreshuffle_gfx95 or bpreshuffled

    # decode-sized M on gfx950: the 1x128 activation quant fused into the GEMM
    if _use_aiter_bpreshuffle_gfx95 and input_scale is None and bias is None:
        from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as smallm

        out = smallm.try_smallm_fp8_bs_linear(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    if _use_aiter_bpreshuffle_gfx95:
        use_triton = use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k)
    elif _use_aiter_gfx95:
        # gfx95 on ROCm < 7.2: keep the (faster) CK path at/below the per-shape
        # CK-safe M bound; above it, ck_gemm_a8w8_blockscale returns NaN, so use
        # Triton. Unlisted shapes keep their original decision. Fixed in ROCm 7.2.
        _ck_safe_m = _AITER_GFX95_CK_W8A8_MAX_SAFE_M.get((n, k))
        use_triton = use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k) or (
            _ck_safe_m is not None and input_2d.shape[0] > _ck_safe_m
        )
    elif _use_aiter_gfx942:
        use_triton = not envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.get()
    else:
        use_triton = True

    partial_gfx942_group = (
        _use_aiter_gfx942
        and not use_bp_gemm
        and block_size[0] == block_size[1] == 128
        and k % 128 != 0
    )
    if partial_gfx942_group:
        use_triton = True

    # decode-sized M on gfx942: the same fusion as the gfx950 block above,
    # with the bits of the quant + CK bpreshuffle GEMM below,
    # so it stands in only where that pair would run
    if (
        _use_aiter_gfx942
        and bpreshuffled
        and not use_triton
        and input_scale is None
        and bias is None
    ):
        from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx942 as smallm

        out = smallm.try_smallm_fp8_bs_linear(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    # if input_scale not None, input is quanted
    if input_scale is not None:
        q_input = input_2d
        x_scale = input_scale
        if partial_gfx942_group and x_scale.shape != (
            input_2d.shape[0],
            (k + 127) // 128,
        ):
            raise ValueError("FP8 activation scales must include the partial K group")
        if use_bp_gemm and not use_triton:
            x_scale = materialize_bpreshuffle_fp8_scale(x_scale)
        # On ROCm >= 7.2, scale is in bpreshuffle's transposed layout.
        # Triton needs a row-major view, so adjust strides only. No copy.
        elif use_triton and _use_aiter_bpreshuffle_gfx95:
            x_scale = view_aiter_fused_rms_transposed_fp8_scale(x_scale)
    else:
        materialize_bpreshuffle_scale = use_bp_gemm and not use_triton
        # No-copy bpreshuffle scale: emit it already transposed and stride-reinterpret
        # to the column-major bpreshuffle layout, instead of a .t().contiguous().t()
        # copy. Bit-identical for M>=2; M==1 keeps materialize (there the [1,G] and
        # [G,1] byte orders coincide, so materialize is a no-op view anyway).
        emit_bpreshuffle_scale = (
            materialize_bpreshuffle_scale and input_2d.shape[0] >= 2
        )
        quant_input = input_2d
        if partial_gfx942_group:
            quant_input = torch.nn.functional.pad(input_2d, (0, -k % 128))
        q_input, x_scale = aiter_per1x128_quant(
            quant_input,
            quant_dtype=aiter.dtypes.fp8,
            transpose_scale=emit_bpreshuffle_scale,
        )
        if partial_gfx942_group:
            q_input = q_input[:, :k].contiguous()
        if emit_bpreshuffle_scale:
            x_scale = view_aiter_fused_rms_transposed_fp8_scale(x_scale)
        elif materialize_bpreshuffle_scale:
            x_scale = materialize_bpreshuffle_fp8_scale(x_scale)

    if use_triton:
        gemm_a8w8_blockscale_op = triton_gemm_a8w8_blockscale
    elif use_bp_gemm:
        gemm_a8w8_blockscale_op = gemm_a8w8_blockscale_bpreshuffle
    else:
        gemm_a8w8_blockscale_op = ck_gemm_a8w8_blockscale

    output = None
    if (
        _bpreshuffle_gemm_override is not None
        and _use_aiter_bpreshuffle_gfx95
        and not use_triton
    ):
        output = _bpreshuffle_gemm_override(
            q_input, weight, x_scale, weight_scale, output_dtype
        )
    if output is None:
        output = gemm_a8w8_blockscale_op(
            q_input,
            weight,
            x_scale,
            weight_scale,
            dtype=output_dtype,
        )

    if bias is not None:
        output += bias

    return output.to(dtype=output_dtype).view(*output_shape)


def gfx1250_mxfp8_prepare_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor, block_size: List[int]
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if list(block_size) != [128, 128] or weight.dtype != torch.float8_e4m3fn:
        return None
    n, k = weight.shape
    if n % 16 or k % 128 or weight_scale.dtype != torch.float32:
        return None
    mantissa, exponent = torch.frexp(weight_scale)
    if not bool((mantissa == 0.5).all()):
        return None
    scale = (exponent - 1 + 127).clamp(0, 254).to(torch.uint8)
    return aiter_shuffle_weight(weight, (16, 16)), scale.view(aiter_dtypes.fp8_e8m0)


def aiter_mxfp8_gfx1250_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    if weight_scale.dtype != aiter_dtypes.fp8_e8m0:
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias, **kwargs
        )
    output_shape = [*input.shape[:-1], weight.shape[0]]
    input_2d = input.view(-1, input.shape[-1])
    m, k = input_2d.shape
    if input_scale is not None:
        groups = input_2d.float().view(m, k // 128, 128)
        input_2d = (groups * input_scale.float().reshape(m, -1, 1)).view(m, k)
        input_2d = input_2d.to(torch.bfloat16)
    if m == 0:
        return input_2d.new_empty(output_shape)
    q_input, x_scale = aiter_per_group_quant(
        input_2d,
        quant_dtype=aiter_dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=aiter_dtypes.fp8_e8m0,
    )
    output = aiter_mxfp8_gemm_bpreshuffle(
        q_input, weight, x_scale, weight_scale, dtype=input_2d.dtype
    )
    if bias is not None:
        output += bias
    return output.view(*output_shape)


def triton_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    act_scale_ue8m0: bool = False,
    weight_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        _is_gfx942_supported
        and weight_bf16 is not None
        and input_scale is None
        and input.dtype == torch.bfloat16
    ):
        # gfx942 runs the cached BF16 weight on BF16 activations at every M, as
        # the group32 activation quant only exists to feed the FP8 kernel.
        return torch.nn.functional.linear(input, weight_bf16, bias)
    if input_scale is not None:
        # Pre-quantized input: ``input`` is already fp8 and ``input_scale`` is
        # its per-group scale (row-major (M, cdiv(K, 128))). Produced on HIP by
        # fused act/rmsnorm+quant ops (e.g. fused_clamp_act_mul) that feed the
        # GEMM directly. Skip re-quantization and emit bf16.
        q_input = input.view(-1, input.shape[-1])
        x_scale = input_scale
        output_dtype = torch.bfloat16
        output_shape = [*input.shape[:-1], weight.shape[0]]
    else:
        input_2d = input.view(-1, input.shape[-1])
        output_dtype = input_2d.dtype
        output_shape = [*input.shape[:-1], weight.shape[0]]
        if act_scale_ue8m0 and not _is_gfx1250_supported:
            # Power-of-two scales in fp32 storage, as ue8m0 checkpoints quantize.
            # gfx1250 has no ue8m0 group-quant kernel and keeps plain fp32 scales.
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], scale_ue8m0=True
            )
        else:
            q_input, x_scale = per_token_group_quant_fp8(
                input_2d, block_size[1], column_major_scales=False
            )

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    platform = get_platform()
    if (
        weight_bf16 is not None
        and input_scale is None
        and act_scale_ue8m0
        and block_size == [32, 32]
        and q_input.shape[0] >= 64
        and output_dtype == torch.bfloat16
        and not is_batch_invariant_mode_enabled()
    ):
        # Keep activation quantization: only the GEMM implementation changes.
        output = torch.nn.functional.linear(
            dequant_group_fp8_to_bf16(q_input, x_scale), weight_bf16
        )
    elif (
        platform.is_cuda
        and output_dtype == torch.bfloat16
        and not act_scale_ue8m0
        and get_fp8_gemm_runner_backend().is_auto()
        and not is_batch_invariant_mode_enabled()
        and use_hopper_fp8_block_gemv(
            q_input.shape[0],
            weight.shape[0],
            weight.shape[1],
            block_size,
            device=q_input.device,
        )
        and platform.device_capability == (8, 9)
        and weight_scale.dtype == torch.float32
        and weight_scale.is_contiguous()
        and weight_scale.shape
        == ((weight.shape[0] + 127) // 128, weight.shape[1] // 128)
        and x_scale.dtype == torch.float32
        and x_scale.is_contiguous()
        and x_scale.shape == (q_input.shape[0], weight.shape[1] // 128)
    ):
        output = hopper_fp8_block_gemv(q_input, x_scale, weight, weight_scale)
    else:
        output = w8a8_block_fp8_matmul_triton(
            q_input,
            weight,
            x_scale,
            weight_scale,
            block_size,
            output_dtype=output_dtype,
        )
    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


def _mxfp8_group_quantize_torch(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eager MXFP8 quantization with the same ROUND_UP E8M0 scale as the JIT kernel."""
    m, k = x.shape
    blocks = x.to(torch.float32).view(m, k // 32, 32)
    dequant = blocks.abs().amax(dim=-1, keepdim=True) / 448.0
    # Adding 0x007FFFFF carries into the exponent unless the mantissa is zero.
    scale_bits = (dequant.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    dequant_rounded = scale_bits.view(torch.float32)
    quant_scale = torch.where(
        dequant_rounded == 0,
        torch.zeros_like(dequant_rounded),
        1.0 / dequant_rounded,
    )
    q = (blocks * quant_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    scale_u8 = (scale_bits >> 23).to(torch.uint8)
    return q.view(m, k), scale_u8.view(m, k // 32)


def mxfp8_group_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D contiguous tensor to MXFP8 with UE8M0 scales per group (32)."""
    assert x.dim() == 2, f"Expected 2D input, got {x.dim()}D"
    assert x.is_contiguous(), "MXFP8 quantization requires a contiguous 2D tensor."
    _, k = x.shape
    assert k % 32 == 0, f"{k=} must be divisible by 32"
    if x.device.type == "cpu":
        return torch.ops.sgl_kernel.mxfp8_group_quantize_cpu(x)
    if _is_hip and _is_gfx95_supported:
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
            mxfp8_e4m3_quantize,
        )

        return mxfp8_e4m3_quantize(x)
    if _is_xpu:
        from sgl_kernel import sgl_per_token_group_quant_8bit

        fp8_info = torch.finfo(torch.float8_e4m3fn)
        q_input = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scale_u8 = torch.empty(
            (x.shape[0], k // 32), device=x.device, dtype=torch.uint8
        )
        if x.shape[0] > 0:
            sgl_per_token_group_quant_8bit(
                input=x,
                output_q=q_input,
                output_s=scale_u8,
                group_size=32,
                eps=1e-10,
                fp8_min=fp8_info.min,
                fp8_max=fp8_info.max,
                scale_ue8m0=True,
            )
        return q_input, scale_u8
    if _is_cuda:
        from sglang.kernels.ops.quantization.mxfp8_group_quant import (
            mxfp8_group_quant,
        )

        return mxfp8_group_quant(x)
    return _mxfp8_group_quantize_torch(x)


# (N, K) of the dense MXFP8 GEMMs where cuDNN's SM107 kernel beats the CuTe-DSL one at
# prefill sizes (wo_b, Engram KV); the two backends are bitwise equal.
_SM107_CUDNN_MXFP8_NK = ((5120, 8192), (25600, 6144))
_SM107_CUDNN_MXFP8_MIN_M = 8192


@lru_cache(maxsize=None)
def _log_mxfp8_device_fallback(device: torch.device) -> None:
    logger.info(
        "Deterministic MXFP8 linear on %s: FlashInfer's batch-invariant kernels are "
        "unavailable or opted out; running the pinned-tactic path",
        device,
    )


def _mxfp8_linear_batch_invariant(
    output_dtype: torch.dtype, backend: str, device_ok: bool
) -> bool:
    """Whether the dense MXFP8 GEMM runs FlashInfer's batch-invariant kernel: the
    deterministic mode on this device (``device_ok``, evaluated once per call) and
    one of FlashInfer's 128x4-scale backends; `trtllm` keeps its own path. The
    batch-invariant GEMM returns bf16 / fp16 only, so an fp32 output keeps the
    previous GEMM. Never reads a shape or M."""
    return (
        device_ok
        and backend in ("cutlass", "cute-dsl")
        and output_dtype in (torch.bfloat16, torch.float16)
    )


@lru_cache(maxsize=1)
def _cudnn_mxfp8_reuses_graphs() -> bool:
    # Without override-shape support cuDNN builds a new graph for every distinct M.
    from flashinfer.gemm import gemm_base

    return getattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)()


def flashinfer_mxfp8_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
    backend: str = "cutlass",
    pin_tactic: bool = False,
) -> torch.Tensor:
    """MXFP8 dense linear via FlashInfer mm_mxfp8. `weight_scale` must be the layout
    the backend expects, prepared at load time.

    Under the deterministic mode the activation quantizer and the GEMM run
    FlashInfer's batch-invariant kernels (`use_flashinfer_bi_quantizers`): a row's
    bits do not depend on M or on tuning. pin_tactic covers the calls outside it
    (the `trtllm` backend, fp32 output, the opt-out): it skips autotuning, since
    tactics tuned per M bucket change the fp32 reduction order, breaking row-wise
    batch invariance.
    """
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    k = input_2d.shape[1]
    k_w = weight.shape[1]
    if k != k_w:
        raise ValueError(f"Input K={k} does not match weight K={k_w}.")
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32 for MXFP8.")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError("MXFP8 weight must be FP8 E4M3.")

    if output_dtype is None:
        if input_2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
            output_dtype = input_2d.dtype
        else:
            output_dtype = torch.bfloat16

    # Deferred import, as in _h20_swapab_opt_out.
    from sglang.srt.layers.quantization import batch_invariant_quant as bi

    mode_on = bi.batch_invariant_or_deterministic()
    device_ok = mode_on and bi.flashinfer_bi_quant_device_ok(input_2d.device)
    if mode_on and not device_ok:
        _log_mxfp8_device_fallback(input_2d.device)
    if input_scale is None:
        q_input, x_scale_u8 = flashinfer_mxfp8_quantize(
            input_2d,
            is_sf_swizzled_layout=True,
            alignment=32,
            batch_invariant=device_ok,
        )
    else:
        q_input = input_2d
        x_scale_u8 = input_scale

    batch_invariant = _mxfp8_linear_batch_invariant(output_dtype, backend, device_ok)

    if (
        backend == "cute-dsl"
        and not batch_invariant
        and input_2d.shape[0] >= _SM107_CUDNN_MXFP8_MIN_M
        and (weight.shape[0], k) in _SM107_CUDNN_MXFP8_NK
        and get_platform().device_sm == 107
        and _cudnn_mxfp8_reuses_graphs()
    ):
        backend = "cudnn"

    if backend == "trtllm":
        weight_scale_t = weight_scale.view(-1)
    else:
        weight_scale_t = weight_scale.t() if weight_scale.ndim == 2 else weight_scale

    if batch_invariant:
        # FlashInfer's batch-invariant GEMM replaces the backends and the tuner.
        backend = "auto"

    if pin_tactic and not batch_invariant:
        from flashinfer.autotuner import autotune

        with autotune(False, skip_ops={"mxfp8_gemm"}):
            output = flashinfer_mm_mxfp8(
                q_input,
                weight.t(),
                x_scale_u8,
                weight_scale_t,
                out_dtype=output_dtype,
                use_8x4_sf_layout=False,
                backend=backend,
            )
    else:
        output = flashinfer_mm_mxfp8(
            q_input,
            weight.t(),
            x_scale_u8,
            weight_scale_t,
            out_dtype=output_dtype,
            use_8x4_sf_layout=False,
            backend=backend,
            batch_invariant=batch_invariant,
        )

    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


def dequant_mxfp4(
    w_block: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype,
) -> torch.Tensor:
    """
    :param w_block: (batch, n, k, 16), uint8, pack two mxfp4 into one byte
    :param w_scale: (batch, n, k), uint8
    :return: (batch, n, k * 32), float32
    """

    assert w_block.dtype == torch.uint8
    assert w_scale.dtype == torch.uint8

    batch, n, k, pack_dim = w_block.shape
    batch_, n_, k_ = w_scale.shape
    assert pack_dim == 16
    assert batch == batch_
    assert n == n_
    assert k == k_

    out_raw = MXFP4QuantizeUtil.dequantize(
        quantized_data=w_block, scale=w_scale, dtype=out_dtype, block_sizes=[32]
    )
    return out_raw.reshape(batch, n, k * 32)


def input_to_float8(
    x: torch.Tensor,
    dtype: torch.dtype = fp8_dtype,
    *,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """This function quantizes input values to float8 values with tensor-wise quantization."""
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).float().clamp(min=1e-12)

    if _is_fp8_fnuz:
        dtype = fp8_dtype
        fp_max = fp8_max
    else:
        finfo = torch.finfo(dtype)
        fp_max = finfo.max

    scale = fp_max / amax
    if out is not None:
        assert out.shape == x.shape and out.dtype == dtype
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        # FP32 broadcast avoids a full input copy; absmax bounds the FP8 range.
        torch.mul(x, scale.reshape((1,) * x.ndim), out=out)
        return out, scale.float().reciprocal()
    x_scl_sat = (x.float() * scale).clamp(min=-fp_max, max=fp_max)
    return x_scl_sat.to(dtype).contiguous(), scale.float().reciprocal()


def block_quant_to_tensor_quant(
    x_q_block: torch.Tensor,
    x_s: torch.Tensor,
    block_size: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """This function converts block-wise quantization to tensor-wise quantization.
    The inputs are block-wise quantization tensor `x_q_block`, block-wise quantization scale
    and the block size.
    The outputs are tensor-wise quantization tensor and tensor-wise quantization scale.
    Note only float8 is supported for now.
    """
    block_n, block_k = block_size[0], block_size[1]
    n, k = x_q_block.shape
    n_tiles = (n + block_n - 1) // block_n
    k_tiles = (k + block_k - 1) // block_k
    assert n_tiles == x_s.shape[0]
    assert k_tiles == x_s.shape[1]

    x_dq_block = x_q_block.to(torch.float32)

    x_dq_block_tiles = [
        [
            x_dq_block[
                j * block_n : min((j + 1) * block_n, n),
                i * block_k : min((i + 1) * block_k, k),
            ]
            for i in range(k_tiles)
        ]
        for j in range(n_tiles)
    ]

    for i in range(k_tiles):
        for j in range(n_tiles):
            x_dq_block_tiles[j][i][:, :] = x_dq_block_tiles[j][i] * x_s[j][i]

    x_q_tensor, scale = (
        scaled_fp8_quant(x_dq_block)
        if _is_cuda
        else input_to_float8(x_dq_block, dtype=x_q_block.dtype)
    )
    return x_q_tensor, scale


def block_quant_dequant(
    x_q_block: torch.Tensor,
    x_s: torch.Tensor,
    block_size: List[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """This function converts block-wise quantization to unquantized.
    The inputs are block-wise quantization tensor `x_q_block`, block-wise quantization scale
    and the block size.
    The output is an unquantized tensor with dtype.
    """
    block_n, block_k = block_size[0], block_size[1]
    *_, n, k = x_q_block.shape

    # NOTE: This is very memory inefficient, results in *16384 memory requirement for scales
    # with block_size = [128, 128].
    # ... n_scale k_scale -> ... (n_scale block_n) (k_scale block_k)
    x_scale_repeat = x_s.repeat_interleave(block_n, dim=-2).repeat_interleave(
        block_k, dim=-1
    )
    x_scale_repeat = x_scale_repeat[..., :n, :k]

    return (x_q_block.to(torch.float32) * x_scale_repeat).to(dtype)


def quantize_block_fp8_weight_to_mxfp4(
    fp8_weight: torch.Tensor,
    fp8_scale: torch.Tensor,
    weight_block_size: List[int],
    mxfp4_block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if _is_hip:
        return _quantize_block_fp8_weight_to_mxfp4_rne(
            fp8_weight, fp8_scale, weight_block_size, mxfp4_block_size
        )
    fp8_weight_dequant = block_quant_dequant(
        fp8_weight,
        fp8_scale.to(torch.float32),
        weight_block_size,
        torch.bfloat16,
    )
    fp4_weight, fp4_scale = _MXFP4QuantizedData.quantize(
        fp8_weight_dequant, block_size=mxfp4_block_size
    )
    fp4_weight = fp4_weight.quantized_data
    fp4_weight = fp4_weight.contiguous().view(torch.int8)
    fp4_scale = fp4_scale.view(
        *fp8_weight_dequant.shape[:-1],
        fp8_weight_dequant.shape[-1] // mxfp4_block_size,
    )
    return fp4_weight, fp4_scale.contiguous().view(torch.float8_e8m0fnu)


def _quantize_block_fp8_weight_to_mxfp4_rne(
    fp8_weight: torch.Tensor,
    fp8_scale: torch.Tensor,
    weight_block_size: List[int],
    mxfp4_block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fp8_weight_dequant = block_quant_dequant(
        fp8_weight,
        fp8_scale.to(torch.float32),
        weight_block_size,
        torch.float32,
    )
    *lead, k = fp8_weight_dequant.shape
    x = fp8_weight_dequant.reshape(-1, mxfp4_block_size)

    # Scale as in aiter dynamic_mxfp4_quant: round amax's mantissa at 1.75, then
    # floor(log2) - 2 (e2m1 emax), saturating the few elements above 6 * scale.
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    amax = ((amax.view(torch.int32) + 0x200000) & 0x7F800000).view(torch.float32)
    exp = (torch.floor(torch.log2(amax)) - 2).clamp(-127, 127)
    y = (x.abs() / torch.exp2(exp)).clamp(max=6.0)

    # Round to nearest, ties to even mantissa. The FP8 source puts many elements
    # exactly on e2m1 midpoints; ties toward zero shrink each matrix by ~5%.
    mag = torch.where(
        y < 2.0,
        torch.round(y * 2.0),
        torch.where(y < 4.0, torch.round(y) + 2.0, torch.round(y * 0.5) + 4.0),
    ).to(torch.uint8)
    codes = mag | ((x < 0) & (mag != 0)).to(torch.uint8) << 3
    codes = codes.reshape(*lead, k)
    fp4_weight = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    fp4_scale = (exp + 127).to(torch.uint8).reshape(*lead, k // mxfp4_block_size)
    return fp4_weight.view(torch.int8), fp4_scale.contiguous().view(
        torch.float8_e8m0fnu
    )


def requant_weight_ue8m0_inplace(weight, weight_scale_inv, weight_block_size):
    assert isinstance(weight, torch.nn.Parameter)
    assert isinstance(weight_scale_inv, torch.nn.Parameter)

    same_device = weight.device == weight_scale_inv.device
    src_w = weight.data if same_device else weight.to(weight_scale_inv.device)
    src_s = weight_scale_inv.data if same_device else weight_scale_inv.data.clone()
    new_weight, new_weight_scale_inv = requant_weight_ue8m0(
        src_w, src_s, weight_block_size, inplace=True
    )

    if not same_device or new_weight.data_ptr() != weight.data.data_ptr():
        offloader.update_param(weight, new_weight)
    weight_scale_inv.data = new_weight_scale_inv


def requant_block_scale_ue8m0_for_deepgemm(
    weight: torch.nn.Parameter,
    weight_scale: torch.nn.Parameter,
    weight_block_size: Optional[List[int]],
    use_deepgemm_runner: bool,
    output_dtype: Optional[torch.dtype] = None,
    weight_shape=None,
    *,
    grouped_moe: bool = False,
) -> bool:
    """Requantize block-FP8 weight scales to UE8M0 in place for DeepGEMM.

    No-op (returns False) unless the caller selected the DeepGEMM runner, the
    block size is 128x128 (or a refined MoE block, see below), the scales are not
    already UE8M0, and DeepGEMM can run the layer (bf16 output, aligned shape).
    Returns True when it requantizes.
    """
    from sglang.srt.model_loader.utils import should_deepgemm_weight_requant_ue8m0

    # Fp8MoEMethod refines the dimension a TP shard splits to a block dividing
    # 128 (32 along K, DeepGEMM's other UE8M0 granularity); dense layers keep 128x128.
    supported = weight_block_size == [128, 128] or (
        grouped_moe
        and weight_block_size is not None
        and 128 % weight_block_size[0] == 0
        and weight_block_size[1] in (32, 128)
    )
    if (
        not use_deepgemm_runner
        or not supported
        or getattr(weight_scale, "format_ue8m0", False)
        or not should_deepgemm_weight_requant_ue8m0(
            weight_block_size=weight_block_size,
            output_dtype=output_dtype,
            weight_shape=weight_shape,
            grouped_moe=grouped_moe,
        )
    ):
        return False

    requant_weight_ue8m0_inplace(weight, weight_scale, weight_block_size)
    weight_scale.format_ue8m0 = True
    return True


def requant_weight_ue8m0(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    weight_block_size: List[int],
    inplace: bool = False,
):
    if weight.dim() > 2:
        return _requant_weight_ue8m0_grouped(
            weight, weight_scale_inv, weight_block_size, inplace=inplace
        )

    *_, n, k = weight.shape

    weight_dequant = block_quant_dequant(
        weight,
        weight_scale_inv,
        weight_block_size,
        torch.bfloat16,
    )

    out_w, out_s = quant_weight_ue8m0(
        weight_dequant=weight_dequant,
        weight_block_size=weight_block_size,
    )

    out_s = transform_scale_ue8m0(
        out_s, mn=out_w.shape[-2], block_mn=weight_block_size[0]
    )

    return out_w, out_s


def _requant_weight_ue8m0_grouped(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    weight_block_size: List[int],
    inplace: bool = False,
):
    *group_dims, n, k = weight.shape
    w_groups = weight.reshape(-1, n, k)
    s_groups = weight_scale_inv.reshape(-1, *weight_scale_inv.shape[-2:])
    num_groups = w_groups.shape[0]

    step = (
        1
        if n % weight_block_size[0]
        else max(1, min(32, (64 << 20) // max(n * k * 14, 1)))
    )
    out_w = w_groups if inplace else None
    out_s = s_groups if inplace else None
    for start in range(0, num_groups, step):
        stop = min(start + step, num_groups)
        weight_dequant = block_quant_dequant(
            w_groups[start:stop],
            s_groups[start:stop],
            weight_block_size,
            torch.bfloat16,
        )
        w_g, s_g = quant_weight_ue8m0(
            weight_dequant=weight_dequant,
            weight_block_size=weight_block_size,
        )
        if out_w is None:
            out_w = torch.empty(
                (num_groups, *w_g.shape[1:]), dtype=w_g.dtype, device=w_g.device
            )
            out_s = torch.empty(
                (num_groups, *s_g.shape[1:]), dtype=s_g.dtype, device=s_g.device
            )
        out_w[start:stop].copy_(w_g)
        out_s[start:stop].copy_(s_g)

    out_w = out_w.view(*group_dims, n, k)
    out_s = out_s.view(*group_dims, *out_s.shape[-2:])

    out_s = transform_scale_ue8m0(out_s, mn=n, block_mn=weight_block_size[0])

    return out_w, out_s


def quant_weight_ue8m0(
    weight_dequant: torch.Tensor,
    weight_block_size: List[int],
):
    # Rows go to per-row UE8M0 scales; K granularity is 32 or 128 for DeepGEMM.
    assert 128 % weight_block_size[0] == 0 and weight_block_size[1] in (32, 128)
    assert weight_dequant.dtype == torch.bfloat16, (
        f"{weight_dequant.dtype=} {weight_dequant.shape=}"
    )

    *batch_dims, n, k = weight_dequant.shape

    weight_dequant_flat = weight_dequant.view((-1, k))
    out_w_flat, out_s_flat = per_block_cast_to_fp8(
        weight_dequant_flat, block_size=weight_block_size
    )

    out_w = out_w_flat.view((*batch_dims, n, k))
    out_s = out_s_flat.view(
        (
            *batch_dims,
            ceil_div(n, weight_block_size[0]),
            ceil_div(k, weight_block_size[1]),
        )
    )

    return out_w, out_s


# NOTE copy and modified from DeepGEMM
def transform_scale_ue8m0(sf, mn, use_torch_impl: bool = False, *, block_mn: int = 128):
    import deep_gemm.utils.layout

    get_mn_major_tma_aligned_packed_ue8m0_tensor = (
        _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl
        if use_torch_impl
        else deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor
    )

    sf = sf.index_select(-2, torch.arange(mn, device=sf.device) // block_mn)
    sf = get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)

    # In sgl-deep-gemm, the C++ deepgemm path returns through DLPack which collapses the stride
    # of size-1 trailing dims to 1 (happens when packed_sf_k == 1, i.e.
    # K <= block_k * 4). Restore the TMA-aligned stride so the deepgemm
    # assertion sf.stride(-1) == get_tma_aligned_size(mn, element_size) holds.
    if not use_torch_impl and sf.shape[-1] == 1:
        from deep_gemm.utils import get_tma_aligned_size

        aligned_mn = get_tma_aligned_size(sf.shape[-2], sf.element_size())
        if sf.stride(-1) != aligned_mn:
            new_stride = list(sf.stride())
            new_stride[-1] = aligned_mn
            sf = sf.as_strided(sf.shape, tuple(new_stride))
    return sf


# Copied from DeepGEMM tests
def _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(
    x: torch.Tensor,
) -> torch.Tensor:
    from deep_gemm.utils import align, get_tma_aligned_size

    assert x.dtype == torch.float and x.dim() in (2, 3)

    # First, convert into UE8M0 `uint8_t`
    ue8m0_tensor = (x.view(torch.int) >> 23).to(torch.uint8)

    # Second, make padded packed tensors
    mn, k = x.shape[-2], x.shape[-1]
    remove_dim = False
    if x.dim() == 2:
        x, remove_dim = x.unsqueeze(0), True
    b = x.shape[0]
    aligned_mn = get_tma_aligned_size(mn, 4)
    aligned_k = align(k, 4)
    padded = torch.zeros((b, aligned_mn, aligned_k), device=x.device, dtype=torch.uint8)
    padded[:, :mn, :k] = ue8m0_tensor
    padded = padded.view(-1).view(dtype=torch.int).view(b, aligned_mn, aligned_k // 4)

    # Finally, transpose
    transposed = torch.zeros(
        (b, aligned_k // 4, aligned_mn), device=x.device, dtype=torch.int
    ).mT
    transposed[:, :, :] = padded
    aligned_x = transposed[:, :mn, :]
    return aligned_x.squeeze(0) if remove_dim else aligned_x


def unpack_deepgemm_ue8m0_scale(packed: torch.Tensor, k_groups: int) -> torch.Tensor:
    flat = packed.reshape(-1).contiguous()
    if packed.dtype == torch.int32:
        raw = flat.view(torch.uint8).view(*packed.shape[:-1], packed.shape[-1] * 4)
        return raw[..., :k_groups].clone()
    if packed.dtype == torch.float32:
        raw = flat.view(torch.int32).view(packed.shape)
        return (raw >> 23).to(torch.uint8)[..., :k_groups].clone()
    raise ValueError(f"Unsupported DeepGEMM UE8M0 scale dtype: {packed.dtype}")


def stage_deepgemm_ue8m0_scale(layer, scale_name, orig_shape):
    scale, attr = getattr(layer, scale_name), f"_packed_{scale_name}_buf"
    if scale.data.dtype != torch.uint8 or tuple(scale.data.shape) != orig_shape:
        if (packed := getattr(layer, attr, None)) is None:
            packed = scale.data
            setattr(layer, attr, packed)
        scale.data = unpack_deepgemm_ue8m0_scale(packed, orig_shape[-1])


def revert_deepgemm_ue8m0_scales(layer) -> None:
    for p in ("w13", "w2"):
        for suf in ("scale", "scale_inv"):
            sn = f"{p}_weight_{suf}"
            if (packed := getattr(layer, f"_packed_{sn}_buf", None)) is not None:
                getattr(layer, sn).data = packed
                setattr(layer, f"_packed_{sn}_buf", None)
                w = getattr(layer, f"{p}_weight", None) if suf == "scale" else None
                if w is not None and w.data.dtype == torch.uint8:
                    w.data = w.data.view(torch.int8)


def repack_deepgemm_ue8m0_scale(layer, scale_name: str, transform_fn) -> torch.Tensor:
    scale, attr = getattr(layer, scale_name), f"_packed_{scale_name}_buf"
    packed = getattr(layer, attr, None)
    if scale.data.dtype != torch.uint8:
        res = scale.data
    elif packed is not None and torch.equal(
        scale.data, unpack_deepgemm_ue8m0_scale(packed, scale.data.shape[-1])
    ):
        res = packed
    else:
        t = transform_fn(scale.data)
        p, meta = packed, (t.shape, t.dtype, t.device)
        same = p is not None and (p.shape, p.dtype, p.device) == meta
        res = p.copy_(t) if same else t
    scale.data = res
    if packed is not None:
        setattr(layer, attr, None)
    return res


def inverse_transform_scale_ue8m0(sf_packed, mn):
    sf_fp32 = _inverse_transform_scale_ue8m0_impl(sf_packed)
    # Can call consistency check every time since this is only called on startup
    sf_packed_recreated = transform_scale_ue8m0(sf_fp32, mn=mn, use_torch_impl=True)
    assert torch.all(sf_packed == sf_packed_recreated), (
        f"{sf_packed=} {sf_packed_recreated=} {sf_fp32=}"
    )
    return sf_fp32


# Inverse impl can refer to DeepGEMM's torch impl in get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl
def _inverse_transform_scale_ue8m0_impl(sf_packed):
    """
    NOTE: We assume k is aligned
    :param sf_packed: (scale_mn, scale_k/4) int32
    :return: (scale_mn, scale_k), float32
    """
    if len(sf_packed.shape) == 3:
        return torch.stack(
            [_inverse_transform_scale_ue8m0_impl(x) for x in sf_packed], dim=0
        )

    block_size = 128
    assert len(sf_packed.shape) == 2, f"{sf_packed.shape=}"
    assert sf_packed.dtype == torch.int32

    mn_repeat_128, k_div_4 = sf_packed.shape
    mn = mn_repeat_128 // block_size
    k = k_div_4 * 4

    # packed u8 -> fp32
    sf_u8 = sf_packed.contiguous().flatten().view(torch.uint8).view(mn_repeat_128, k)
    sf_fp32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)

    # remove repeat
    sf_reshaped = sf_fp32.view(mn, block_size, k)
    sf_unrepeated = sf_reshaped[:, 0:1, :]
    if not torch.all(sf_unrepeated == sf_reshaped):
        from sglang.srt.debug_utils.dumper import get_tensor_info

        raise AssertionError(
            f"sf_unrepeated != sf_reshaped ({get_tensor_info(sf_unrepeated)=} {get_tensor_info(sf_reshaped)=})"
        )
    sf_unrepeated = sf_unrepeated.squeeze(1).contiguous()

    assert sf_unrepeated.shape == (mn, k)
    return sf_unrepeated


# COPIED FROM DeepGEMM
def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: Tuple[int, int] = (128, 128)
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    block_m, block_n = block_size
    if m % block_m == 0 and n % block_n == 0 and x.is_contiguous():
        x_view = x.view(-1, block_m, n // block_n, block_n)
        x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
        sf = ceil_to_ue8m0(x_amax / 448.0)
        return (
            (x_view * (1.0 / sf)).to(torch.float8_e4m3fn).view(m, n),
            sf.view(x_view.size(0), x_view.size(2)),
        )
    x_padded = torch.zeros(
        (ceil_align(m, block_m), ceil_align(n, block_n)),
        dtype=x.dtype,
        device=x.device,
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, block_m, x_padded.size(1) // block_n, block_n)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = ceil_to_ue8m0(x_amax / 448.0)
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(
        x_view.size(0), x_view.size(2)
    )


# COPIED FROM DeepGEMM
def ceil_to_ue8m0(x: torch.Tensor):
    bits = x.abs().float().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exp = exp + (mantissa != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    return (exp << 23).view(torch.float32)


def channel_quant_to_tensor_quant(
    x_q_channel: torch.Tensor,
    x_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Reshape per-output-channel scale [N] -> [N, 1, ...] to broadcast over K dims.
    while x_s.dim() < x_q_channel.dim():
        x_s = x_s.unsqueeze(-1)
    x_dq_channel = x_q_channel.to(torch.float32) * x_s
    x_q_tensor, scale = (
        scaled_fp8_quant(x_dq_channel)
        if _is_cuda
        else input_to_float8(x_dq_channel, dtype=x_q_channel.dtype)
    )
    return x_q_tensor, scale


def _process_scaled_mm_output(output, input_2d_shape, output_shape):
    if type(output) is tuple and len(output) == 2:
        output = output[0]
    return torch.narrow(output, 0, 0, input_2d_shape[0]).view(*output_shape)


def _apply_fallback_scaled_mm(
    qinput,
    weight,
    x_scale,
    weight_scale,
    input_2d_shape,
    output_shape,
    bias,
    input_dtype,
):
    global TORCH_DEVICE_IDENTITY
    if TORCH_DEVICE_IDENTITY is None:
        TORCH_DEVICE_IDENTITY = torch.ones(1, dtype=torch.float32, device=weight.device)

    output = torch._scaled_mm(
        qinput,
        weight,
        scale_a=TORCH_DEVICE_IDENTITY,
        scale_b=TORCH_DEVICE_IDENTITY,
        out_dtype=torch.float32,
    )

    output = _process_scaled_mm_output(output, input_2d_shape, output_shape)
    # A single scale has no row dimension to trim, regardless of its shape.
    if x_scale.numel() > 1:
        x_scale = torch.narrow(x_scale, 0, 0, input_2d_shape[0])

    output = output * x_scale * weight_scale.t()
    if bias is not None:
        output = output + bias
    return output.to(dtype=input_dtype)


def use_aiter_bpreshuffle_gemm(output_size: int, input_size: int) -> bool:
    # aiter's CK gemm_a8w8_bpreshuffle instances are GemmSpecialization::Default
    # (pre-shuffled weights are never N-padded) with NPerBlock=64, so any N that
    # is not a multiple of 64 raises "This GEMM is not supported!". Measured on
    # gfx950 for M=16384/N=32/K=4096, torch._scaled_mm rowwise runs that shape in
    # 14us against 90us for the cktile instance that does accept it.
    # AITER shuffle_weight(layout=(16, 16)) requires FP8 K to be a multiple of 32.
    return _use_aiter_ck and output_size % 64 == 0 and input_size % 32 == 0


def _triton_scaled_mm_deterministic(
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fixed K-reduction and N-tiling FP8 GEMM for batch-invariant outputs."""
    qinput_2d = qinput.view(-1, qinput.shape[-1])
    if not qinput_2d.is_contiguous():
        qinput_2d = qinput_2d.contiguous()
    # Keep K reduction and N tiling fixed so prefill, decode, and cache hits
    # agree across arbitrary batch sizes and orderings. Only the row tile varies.
    m = qinput_2d.shape[0]
    block_m = 16 if m <= 16 else 32 if m < 128 else 128
    return triton_scaled_mm(
        qinput_2d,
        weight,
        x_scale,
        weight_scale,
        output_dtype,
        bias,
        block_size_m=block_m,
        block_size_n=64,
        block_size_k=128,
        use_heuristic=False,
        num_warps=4,
        num_stages=3,
    )


def apply_fp8_linear_deterministic(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Static FP8 linear with one reduction schedule across batch sizes."""
    output_shape = [*input.shape[:-1], weight.shape[1]]
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    qinput, x_scale = static_quant_fp8(input_2d, input_scale, repeat_scale=False)
    output = _triton_scaled_mm_deterministic(
        qinput=qinput,
        weight=weight,
        x_scale=x_scale,
        weight_scale=weight_scale,
        output_dtype=input.dtype,
        bias=bias,
    )
    return output.view(*output_shape)


# Measured on SM120: a tuned bmm_fp8 + add beat the bias epilogue by up to 1.6x
# at small M and by 7% at 4096 rows; from 8192 rows on, the epilogue always won.
_FP8_BIAS_EPILOGUE_MIN_ROWS = 8192


def apply_fp8_linear_bmm_flashinfer(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    pre_quant_output_dtype: Optional[torch.dtype] = None,
    use_torch_scaled_mm: bool = False,
) -> torch.Tensor:
    """Per-tensor static FP8 linear, using FlashInfer BMM by default.

    An E4M3 input is already quantized with ``input_scale`` by its producer.  Match
    :func:`apply_fp8_linear`'s generic prequantized-input contract: do not quantize
    its byte codes a second time.  Since FP8 does not carry the producer's
    activation dtype, a prequantized caller must pass it explicitly.
    """
    output_shape = [*input.shape[:-1], weight.shape[1]]
    input_2d = input.view(-1, input.shape[-1])
    if input_2d.dtype == torch.float8_e4m3fn:
        if pre_quant_output_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                "prequantized FP8 FlashInfer BMM requires an explicit "
                "BF16 or FP16 output dtype"
            )
        qinput, x_scale = input_2d, input_scale
        output_dtype = pre_quant_output_dtype
    else:
        qinput, x_scale = static_quant_fp8(input_2d, input_scale, repeat_scale=False)
        output_dtype = input.dtype
    if _is_cuda and is_batch_invariant_mode_enabled():
        output = _triton_scaled_mm_deterministic(
            qinput=qinput,
            weight=weight,
            x_scale=x_scale,
            weight_scale=weight_scale,
            output_dtype=output_dtype,
            bias=bias,
        )
        return output.view(*output_shape)
    fuse_bias = bias is not None and qinput.shape[0] >= _FP8_BIAS_EPILOGUE_MIN_ROWS
    if use_torch_scaled_mm or fuse_bias:
        # Fuse bias for large batches to avoid a separate add.
        output = torch._scaled_mm(
            qinput,
            weight,
            out_dtype=output_dtype,
            scale_a=x_scale,
            scale_b=weight_scale,
            bias=bias if fuse_bias else None,
            use_fast_accum=True,  # bmm_fp8 sets cuBLASLt fast accumulation too
        )
    else:
        output = flashinfer_bmm_fp8(qinput, weight, x_scale, weight_scale, output_dtype)
    if bias is not None and not fuse_bias:
        output = output + bias
    return output.view(*output_shape)


def apply_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    input_scale_ub: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    cutlass_fp8_supported: bool = cutlass_fp8_supported(),
    use_per_token_if_dynamic: bool = False,
    pad_output: Optional[bool] = None,
    compressed_tensor_quant: bool = False,
    pre_quant_output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    # Note: we pad the input because torch._scaled_mm is more performant
    # for matrices with batch dimension > 16.
    # This could change in the future.
    # We also don't pad when using torch.compile,
    # as it breaks with dynamic shapes.
    if pad_output is None:
        pad_output = not cutlass_fp8_supported and not get_bool_env_var(
            "SGLANG_ENABLE_TORCH_COMPILE"
        )
    output_padding = 17 if pad_output else None

    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[1]]

    # A pre-quantized fp8 activation (e.g. from a fused RMSNorm+quant kernel)
    # carries no original dtype: skip re-quant, reuse its supplied per-tensor
    # or per-token input scale, and emit ``pre_quant_output_dtype`` (the model's
    # activation dtype, propagated by the producer) or bf16 if omitted.
    input_prequantized = input_2d.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    )
    if input_prequantized:
        output_dtype = pre_quant_output_dtype or torch.bfloat16
    else:
        output_dtype = input.dtype

    channelwise_cutlass = (
        cutlass_fp8_supported and weight_scale.numel() == weight.shape[1]
    )
    cutlass_compatible_b = weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
    use_cutlass_channelwise_gemm = (
        channelwise_cutlass and cutlass_compatible_b and not use_triton_w8a8_fp8_kernel
    )
    native_scalar_a_scale = use_cutlass_channelwise_gemm and (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    )

    if input_prequantized:
        assert input_scale is not None and input_scale.numel() in (
            1,
            input_2d.shape[0],
        )
        qinput = input_2d
        if (
            input_scale.numel() == 1
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            # Unsupported CUTLASS epilogues require one A scale per row.
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
        else:
            x_scale = input_scale
    elif compressed_tensor_quant:
        # Maybe apply padding to output, see comment in __init__
        num_token_padding = output_padding
        if channelwise_cutlass or (_is_xpu and weight_scale.numel() == weight.shape[1]):
            # On XPU, sgl-kernel-xpu's native quant kernels require output_q
            # to exactly match input's shape; padded output isn't supported.
            num_token_padding = None
        # For static per-tensor activation scales when using inductor compiler,
        # use pure PyTorch ops instead of the opaque sgl_kernel quant kernel.
        # Inductor fuses these with surrounding ops (RMSNorm, residual add),
        # eliminating a separate kernel launch per linear layer.
        # weight_scale shape does not matter here -- it is only used in the
        # GEMM epilogue, not in the activation quant fusion. Only activates when
        # cuda_graph_config[prefill].tc_compiler=inductor; eager PCG and
        # decode both use the faster custom kernel.

        if (
            input_scale is not None
            and input_scale.numel() == 1
            and get_exec().graph.cuda_graph_config.prefill.tc_compiler == "inductor"
        ):
            qinput = (
                (input_2d * input_scale.reciprocal())
                .clamp(min=fp8_min, max=fp8_max)
                .to(fp8_dtype)
            )
            x_scale = input_scale
        else:
            qinput, x_scale = scaled_fp8_quant(
                input_2d,
                input_scale,
                num_token_padding=num_token_padding,
                use_per_token_if_dynamic=use_per_token_if_dynamic,
            )
        if (
            input_scale is not None
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
    else:
        if input_scale is not None:
            assert input_scale.numel() == 1
            qinput, x_scale = static_quant_fp8(
                input_2d,
                input_scale,
                repeat_scale=channelwise_cutlass and not native_scalar_a_scale,
            )
        else:
            # default use per-token quantization if dynamic
            if _is_cuda:
                qinput, x_scale = sglang_per_token_quant_fp8(input_2d)
            else:
                # TODO(kkhuang): temporarily enforce per-tensor activation scaling if weight is per-tensor scaling
                # final solution should be: 1. add support to per-tensor activation scaling.
                # 2. solve the torch.compile error from weight_scale.numel() == 1 and x_scale.numel() > 1 (below line#308)
                if _is_hip and weight_scale.numel() == 1:
                    qinput, x_scale = scaled_fp8_quant(
                        input_2d,
                        input_scale,
                        use_per_token_if_dynamic=use_per_token_if_dynamic,
                    )
                else:
                    qinput, x_scale = per_token_group_quant_fp8(
                        input_2d, group_size=input_2d.shape[1]
                    )
    if _is_cuda and is_batch_invariant_mode_enabled():
        output = _triton_scaled_mm_deterministic(
            qinput=qinput,
            weight=weight,
            x_scale=x_scale,
            weight_scale=weight_scale,
            output_dtype=output_dtype,
            bias=bias,
        )
        return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    if (
        _sail_channelwise_fp8_linear is not None
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
    ):
        out = _sail_channelwise_fp8_linear(
            qinput,
            x_scale,
            weight,
            weight_scale,
            bias,
            input_2d.shape[0],
            output_shape,
            output_dtype,
            gemm=gemm_nt_f8f8bf16,
        )
        if out is not None:
            return out

    if channelwise_cutlass:
        # A tuned config exists only for shapes where tuned Triton beat the
        # CUTLASS dispatch on this GPU; otherwise this is None and the backend
        # choice below is unchanged. Only shapes that would otherwise go to
        # CUTLASS consult it (the path the offline sweep tuned against).
        # weight is [K, N] here.
        tuned_config = (
            get_w8a8_channelwise_fp8_config(
                N=weight.shape[1], K=weight.shape[0], M=qinput.shape[0]
            )
            if use_cutlass_channelwise_gemm
            else None
        )
        if not use_cutlass_channelwise_gemm:
            # Massage the input to be 2D
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput, weight, x_scale, weight_scale, output_dtype, bias
            )
        elif tuned_config is not None:
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                output_dtype,
                bias,
                block_size_m=tuned_config["BLOCK_SIZE_M"],
                block_size_n=tuned_config["BLOCK_SIZE_N"],
                block_size_k=tuned_config["BLOCK_SIZE_K"],
                use_heuristic=False,
                num_warps=tuned_config["num_warps"],
                num_stages=tuned_config["num_stages"],
            )
        else:
            output = fp8_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                out_dtype=output_dtype,
                bias=bias,
            )
        return output.view(*output_shape)

    # torch.scaled_mm supports per tensor weights + activations only
    # so fallback to naive if per channel or per token
    per_tensor_weights = weight_scale.numel() == 1
    # When the number of token is 1,
    # per-token scale has shape (1, 1), per-tensor scale has shape (1) or ().
    per_tensor_activations = (x_scale.numel() == 1) and x_scale.dim() < 2
    rowwise_scale_layout_supported = not _is_xpu or (
        x_scale.ndim == 2
        and x_scale.shape[1] == 1
        and x_scale.is_contiguous()
        and weight_scale.ndim == 2
        and weight_scale.shape[1] == 1
        and weight_scale.t().is_contiguous()
    )
    if (
        use_per_token_if_dynamic
        and not per_tensor_weights
        and not per_tensor_activations
        and (
            (USE_ROWWISE_TORCH_SCALED_MM and rowwise_scale_layout_supported)
            or _use_aiter_ck
        )
    ):
        # into this sector means use dynamic per-token-per-channel quant
        # per-token scale quant for input matrix, every row(one token) have one scale factor
        # per-channel scale quant for weight matrix, every col(one channel) have one scale factor
        # Must agree with the load-time predicate that decides whether the
        # weight was pre-shuffled; an unshuffled weight through the aiter path
        # (or a shuffled one through torch._scaled_mm) silently returns garbage.
        if use_aiter_bpreshuffle_gemm(weight.shape[1], weight.shape[0]):
            # gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype)
            # XQ -> input tensor, shape = (m, k)
            # WQ -> weight tensor, shape = (n, k), with preshuffe get better perf
            # x_scale -> input scale tensor, shape = (m, 1)
            # w_scale -> weight scale tensor, shape = (n ,1)
            # dtype -> output dtype
            gemm = (
                smallm_fp8_gemm
                if smallm_fp8_gemm_supported(qinput, weight.T, x_scale, output_dtype)
                else gemm_a8w8_bpreshuffle
            )
            output = gemm(
                XQ=qinput,
                WQ=weight.T,
                x_scale=x_scale,
                w_scale=weight_scale,
                dtype=output_dtype,
            )
            if bias is not None:
                output += bias
            return _process_scaled_mm_output(output, input_2d.shape, output_shape)
        else:
            # For now validated on ROCm platform
            # fp8 rowwise scaling in torch._scaled_mm is introduced in
            # https://github.com/pytorch/pytorch/pull/144432 using hipBLASLt
            # and ROCm 6.3, which only exists in torch 2.7 and above.
            # For CUDA platform please validate if the
            # torch._scaled_mm support rowwise scaled GEMM
            # Fused GEMM_DQ Rowwise GEMM
            output = torch._scaled_mm(
                qinput,
                weight,
                out_dtype=output_dtype,
                scale_a=x_scale,
                scale_b=weight_scale.reshape(1, -1),
                bias=bias,
            )
            return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    if per_tensor_weights and per_tensor_activations:
        # Fused GEMM_DQ; _scaled_mm with torch.compile requires len(weight_scale.shape) == len(x_scale.shape)
        if weight_scale.ndim == 0 and x_scale.ndim == 1:
            weight_scale = weight_scale.unsqueeze(0)
        output = torch._scaled_mm(
            qinput,
            weight,
            out_dtype=output_dtype,
            scale_a=x_scale,
            scale_b=weight_scale,
            bias=bias,
        )
        return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    # Fallback for channelwise case, where we use unfused DQ
    # due to limitations with scaled_mm

    # Symmetric quantized GEMM by definition computes the following:
    #   C = (s_x * X) (s_w * W) + bias
    # This is equivalent to dequantizing the weights and activations
    # before applying a GEMM.
    #
    # In order to compute quantized operands, a quantized kernel
    # will rewrite the above like so:
    #   C = s_w * s_x * (X * W) + bias
    #
    # For the scaled_mm fallback case, we break this down, since it
    # does not support s_w being a vector.
    return _apply_fallback_scaled_mm(
        qinput,
        weight,
        x_scale,
        weight_scale,
        input_2d.shape,
        output_shape,
        bias,
        output_dtype,
    )


def can_auto_enable_marlin_fp8() -> bool:
    try:
        major, minor = get_device_capability()
        sm = major * 10 + minor
        return 80 <= sm < 89
    except Exception:
        return False


def apply_fp8_ptpc_linear(
    input: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    input_scale_ub: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    cutlass_fp8_supported: bool = cutlass_fp8_supported(),
    use_per_token_if_dynamic: bool = False,
    pad_output: Optional[bool] = None,
    compressed_tensor_quant: bool = False,
) -> torch.Tensor:
    """FP8 per-token per-channel linear. Only used with the aiter (ROCm) backend."""
    # Handle pre-quantized (fp8_tensor, scale[, bf16]) tuple from fused RMSNorm+Quant.
    # The optional 3rd element is the unquantized bf16 tensor kept for DSA; ignore it.
    if isinstance(input, tuple):
        q_input, x_scale = input[0], input[1]
        q_input = q_input.view(-1, q_input.shape[-1])
        output_shape = [*q_input.shape[:-1], weight.shape[0]]
        output = aiter.gemm_a8w8_bpreshuffle(
            q_input, weight, x_scale, weight_scale, None, torch.bfloat16
        )
        if bias is not None:
            output = output + bias
        return output.view(*output_shape)

    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])

    # weight is transposed (K, N)
    output_shape = [*input.shape[:-1], weight.shape[1]]

    q_input, x_scale = aiter.per_token_quant_hip(input_2d, quant_dtype=aiter.dtypes.fp8)

    per_tensor_weights = (weight_scale.numel() == 1) and weight_scale.dim() < 2
    per_tensor_activations = (x_scale.numel() == 1) and x_scale.dim() < 2

    if not (per_tensor_weights and per_tensor_activations):
        # weight is in (N, K)
        output_shape = [*input.shape[:-1], weight.shape[0]]

    output = aiter.gemm_a8w8_bpreshuffle(
        q_input, weight, x_scale, weight_scale, None, input.dtype
    )
    if bias is not None:
        output = output + bias
    return output.view(*output_shape)


def validate_fp8_block_shape(
    layer: LinearBase,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    block_size: list[int],
) -> None:
    """Validate block quantization shapes for tensor parallelism."""

    tp_group = layer.tp_group

    tp_size = tp_group.world_size if tp_group is not None else 1
    block_n, block_k = block_size[0], block_size[1]

    # Required by row parallel
    if (
        tp_size > 1
        and input_size // input_size_per_partition == tp_size
        and input_size_per_partition % block_k != 0
    ):
        raise ValueError(
            f"Weight input_size_per_partition = {input_size_per_partition} "
            f"is not divisible by weight quantization block_k = {block_k}."
        )

    # Required by column parallel or enabling merged weights
    is_tp_split = tp_size > 1 and output_size // sum(output_partition_sizes) == tp_size
    is_merged_gemm = len(output_partition_sizes) > 1
    if is_tp_split or is_merged_gemm:
        sizes_to_check = output_partition_sizes
        if not is_tp_split and is_merged_gemm:
            # In case of merged matrices, we allow the last
            # matrix to not be a multiple of block size
            sizes_to_check = output_partition_sizes[:-1]
        for output_partition_size in sizes_to_check:
            if output_partition_size % block_n != 0:
                raise ValueError(
                    f"Weight output_partition_size = "
                    f"{output_partition_size} is not divisible by "
                    f"weight quantization block_n = {block_n}."
                )
