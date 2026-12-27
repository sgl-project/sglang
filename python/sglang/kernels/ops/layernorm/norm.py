from __future__ import annotations

import enum
import functools
import logging
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    is_musa_runtime,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.jit.utils.arch import resolve_compile_arch
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least

if TYPE_CHECKING:
    from tvm_ffi.module import Module


logger = logging.getLogger(__name__)


@cache_once
def _jit_qknorm_module(
    head_dim: int, dtype: torch.dtype, half_warp: bool = True
) -> Module:
    """``half_warp=False`` keeps the one-row-per-warp kernel where the two-rows
    variant would apply; tests use it as the bit-exactness oracle."""
    args = make_cpp_args(head_dim, is_arch_support_pdl(), dtype, half_warp)
    return load_jit(
        "qknorm",
        *args,
        cuda_files=["elementwise/qknorm.cuh"],
        cuda_wrappers=[("qknorm", f"QKNormKernel<{args}>::run")],
    )


class RMSNormSchedule(NamedTuple):
    """One JIT instantiation of the rmsnorm template (see `elementwise/rmsnorm.cuh`)."""

    vec_bytes: int  # bytes per vector access: 32 on Blackwell, 16 before
    threads_per_row: int  # whole warps per row
    rows_per_cta: int  # rows handled by one CTA


class RMSNormMode(enum.Enum):
    PLAIN = enum.auto()  # out = norm(x) * w
    FUSED_ADD = enum.auto()  # residual = T(x + residual); x = norm(residual) * w
    QUANT = enum.auto()  # out (fp8 e4m3) = norm(x) * w / scale
    FUSED_ADD_QUANT = enum.auto()

    @property
    def cpp_name(self) -> str:
        """The C++ enumerator, resolved by `using enum RMSNormMode` in `rmsnorm.cuh`."""
        return self.name

    @property
    def fused_add(self) -> bool:
        return self in (RMSNormMode.FUSED_ADD, RMSNormMode.FUSED_ADD_QUANT)


_RMSNORM_MAX_HIDDEN_SIZE = 16384


def is_supported_rmsnorm_hidden_size(hidden_size: int) -> bool:
    # whole 32 B vectors; tuned for the sizes in the schedule table, generic elsewhere
    return hidden_size % 16 == 0 and 32 <= hidden_size <= _RMSNORM_MAX_HIDDEN_SIZE


def _div_ceil(a: int, b: int) -> int:
    return -(-a // b)


# Measured on B200
_RMSNORM_SCHEDULE_OVERRIDES = {
    1536: ((96, 1), (96, 2)),
    3072: ((192, 1), (64, 1)),
}
_RMSNORM_MAX_THREADS = 256
_RMSNORM_MAX_THREADS_FUSED = 512


@cache_once
def _schedule_rmsnorm(
    dim: int,
    dtype_bytes: int,
    fused_add: bool,
) -> Tuple[RMSNormSchedule, RMSNormSchedule, int]:
    """(decode schedule, prefill schedule, token threshold)."""

    def _rmsnorm_vec_bytes() -> int:
        if is_hip_runtime() or is_musa_runtime():
            return 16
        return 32 if current_arch().is_sm_at_least(10) else 16

    def _threads_per_row(num_vecs: int, vecs_per_thread: int, max_threads: int) -> int:
        if num_vecs < 32:
            # a row shorter than a warp takes a power-of-two slice of it
            # only one vector per thread
            return 1 << (num_vecs - 1).bit_length()
        threads = _div_ceil(_div_ceil(num_vecs, vecs_per_thread), 32) * 32
        return min(max_threads, threads)

    vec_bytes = _rmsnorm_vec_bytes()
    num_vecs = _div_ceil(dim * dtype_bytes, vec_bytes)
    threads = _threads_per_row(num_vecs, 2, _RMSNORM_MAX_THREADS)
    if num_vecs < 32:
        # several short rows share a warp; the CTA is always 4 warps, one vector per thread
        decode = prefill = (threads, 128 // threads)
    else:
        default_config = (threads, 1), (threads, max(1, min(8, 256 // threads)))
        decode, prefill = _RMSNORM_SCHEDULE_OVERRIDES.get(dim, default_config)
        if fused_add:
            # two streams per thread: one vector each at decode, at most two at prefill
            decode = (_threads_per_row(num_vecs, 1, _RMSNORM_MAX_THREADS_FUSED), 1)
            threads = _threads_per_row(num_vecs, 2, _RMSNORM_MAX_THREADS_FUSED)
            if threads > prefill[0]:
                prefill = (threads, max(1, min(8, 256 // threads)))
    # small rows switch to the packed form earlier: at D <= 1536 the one-row CTA loses from N = 256
    threshold = 128 if dim <= 1536 else 512
    return (
        RMSNormSchedule(vec_bytes, *decode),
        RMSNormSchedule(vec_bytes, *prefill),
        threshold,
    )


@cache_once
def _jit_rmsnorm_module(
    dim: int,
    dtype: torch.dtype,
    mode: RMSNormMode,
    cast_x_before_out_mul: bool,
    schedule: RMSNormSchedule,
    addend: bool = False,
    g128: bool = False,
    mxfp8_g32: bool = False,
    skip_bf16_out: bool = False,
) -> Module:
    if skip_bf16_out:
        ext = (addend, False, True, True)
    elif mxfp8_g32:
        ext = (addend, False, True)
    elif addend or g128:
        ext = (addend, g128)
    else:
        ext = ()
    args = make_cpp_args(
        dtype,
        dim,
        mode.cpp_name,
        cast_x_before_out_mul,
        is_arch_support_pdl(),
        schedule.vec_bytes,
        schedule.threads_per_row,
        schedule.rows_per_cta,
        *ext,
    )
    wrappers = [("rmsnorm", f"RMSNormKernel<{args}>::run")]
    if ext:
        wrappers.append(("rmsnorm_ext", f"RMSNormKernel<{args}>::run_ext"))
    return load_jit(
        "rmsnorm",
        *args,
        cuda_files=["elementwise/rmsnorm.cuh"],
        cuda_wrappers=wrappers,
    )


class RMSNormDispatch:
    """The two schedules of one (hidden size, dtype, mode, HF) signature, picked by token count."""

    def __init__(self, decode: Module, prefill: Module, threshold: int):
        self._decode = decode
        self._prefill = prefill
        self._threshold = threshold

    def __call__(self, num_tokens: int) -> Module:
        return self._decode if num_tokens <= self._threshold else self._prefill


@cache_once
def precompile_rmsnorm(
    dim: int,
    dtype: torch.dtype,
    mode: RMSNormMode,
    cast_x_before_out_mul: bool,
    *,
    addend: bool = False,
    g128: bool = False,
    mxfp8_g32: bool = False,
    skip_bf16_out: bool = False,
) -> RMSNormDispatch:
    """Build both schedules of a signature at once, so a token count seen for the first time
    (e.g. inside a CUDA graph capture) never compiles."""
    decode, prefill, threshold = _schedule_rmsnorm(dim, dtype.itemsize, mode.fused_add)
    modules = parallel_compile(
        functools.partial(
            _jit_rmsnorm_module,
            dim,
            dtype,
            mode,
            cast_x_before_out_mul,
            s,
            addend,
            g128,
            mxfp8_g32,
            skip_bf16_out,
        )
        for s in dict.fromkeys((decode, prefill))
    )
    return RMSNormDispatch(modules[0], modules[-1], threshold)


@torch.compiler.assume_constant_result
@cache_once
def can_use_fused_inplace_qknorm(head_dim: int, dtype: torch.dtype) -> bool:
    if head_dim not in [64, 128, 256, 512, 1024]:
        logger.warning(f"Unsupported head_dim={head_dim} for JIT QK-Norm kernel")
        return False
    try:
        _jit_qknorm_module(head_dim, dtype)
        return True
    except Exception as e:
        logger.warning(f"Failed to load JIT QK-Norm kernel: {e}")
        return False


@debug_kernel_api
def fused_inplace_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    head_dim: int = 0,
) -> None:
    head_dim = head_dim or q.size(-1)
    module = _jit_qknorm_module(head_dim, q.dtype)
    module.qknorm(q, k, q_weight, k_weight, eps)


@debug_kernel_api
def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    *,
    cast_x_before_out_mul: bool = False,
) -> None:
    out = out if out is not None else input
    hidden_size = input.size(-1)
    dispatch = precompile_rmsnorm(
        hidden_size, input.dtype, RMSNormMode.PLAIN, cast_x_before_out_mul
    )
    dispatch(input.size(0)).rmsnorm(input, weight, out, None, None, eps)


@debug_kernel_api
def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    cast_x_before_out_mul: bool = False,
    addend: Optional[torch.Tensor] = None,
) -> None:
    """In place: input = T(input + addend) when given; residual = T(input + residual);
    input = rmsnorm(residual) * weight."""
    dispatch = precompile_rmsnorm(
        input.size(-1),
        input.dtype,
        RMSNormMode.FUSED_ADD,
        cast_x_before_out_mul,
        addend=addend is not None,
    )
    module = dispatch(input.size(0))
    if addend is None:
        module.rmsnorm(input, weight, None, residual, None, eps)
    else:
        module.rmsnorm_ext(input, weight, None, residual, None, eps, addend, None, None)


@debug_kernel_api
def rmsnorm_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """out (fp8 e4m3) = sat(rmsnorm(input) * weight / scale); scale is a device fp32 scalar."""
    dispatch = precompile_rmsnorm(input.size(-1), input.dtype, RMSNormMode.QUANT, False)
    dispatch(input.size(0)).rmsnorm(input, weight, out, None, scale, eps)


@debug_kernel_api
def fused_add_rmsnorm_quant(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """In place residual = T(input + residual); out (fp8) = sat(rmsnorm(residual) * weight / scale)."""
    dispatch = precompile_rmsnorm(
        input.size(-1), input.dtype, RMSNormMode.FUSED_ADD_QUANT, False
    )
    dispatch(input.size(0)).rmsnorm(input, weight, out, residual, scale, eps)


def can_use_rmsnorm_g128(hidden_size: int, dtype: torch.dtype) -> bool:
    return (
        dtype == torch.bfloat16
        and hidden_size % 512 == 0
        and is_supported_rmsnorm_hidden_size(hidden_size)
        and not is_hip_runtime()
    )


def empty_g128(
    m: int, k: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp8 [m, k] and DeepGEMM's packed UE8M0 scales: int32 [m, k / 512], column-major, rows padded to 4."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        create_per_token_group_quant_fp8_output_scale,
    )

    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    sf = create_per_token_group_quant_fp8_output_scale(
        (m, k),
        device,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return q, sf


@debug_kernel_api
def rmsnorm_g128(
    input: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """out = rmsnorm(input) * weight, plus DeepGEMM's 1x128 FP8 quant of out, returned as (fp8, scales)."""
    q, sf = empty_g128(input.size(0), input.size(-1), input.device)
    dispatch = precompile_rmsnorm(
        input.size(-1), input.dtype, RMSNormMode.PLAIN, False, g128=True
    )
    dispatch(input.size(0)).rmsnorm_ext(
        input, weight, out, None, None, eps, None, q, sf
    )
    return q, sf


@debug_kernel_api
def fused_add_rmsnorm_g128(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    addend: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fused_add_rmsnorm, plus DeepGEMM's 1x128 FP8 quant of input, returned as (fp8, scales)."""
    q, sf = empty_g128(input.size(0), input.size(-1), input.device)
    dispatch = precompile_rmsnorm(
        input.size(-1),
        input.dtype,
        RMSNormMode.FUSED_ADD,
        False,
        addend=addend is not None,
        g128=True,
    )
    dispatch(input.size(0)).rmsnorm_ext(
        input, weight, None, residual, None, eps, addend, q, sf
    )
    return q, sf


def can_use_rmsnorm_mxfp8_g32(hidden_size: int, dtype: torch.dtype) -> bool:
    return (
        dtype == torch.bfloat16
        and hidden_size % 128 == 0
        and is_supported_rmsnorm_hidden_size(hidden_size)
        and not is_hip_runtime()
    )


def empty_mxfp8_g32(
    m: int, k: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    padded_rows = ((m + 127) // 128) * 128
    sf = torch.empty(padded_rows * (k // 32), dtype=torch.uint8, device=device)
    return q, sf


@debug_kernel_api
def rmsnorm_mxfp8_g32(
    input: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
    eps: float = 1e-6,
    *,
    skip_bf16_out: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q, sf = empty_mxfp8_g32(input.size(0), input.size(-1), input.device)
    dispatch = precompile_rmsnorm(
        input.size(-1),
        input.dtype,
        RMSNormMode.PLAIN,
        False,
        mxfp8_g32=True,
        skip_bf16_out=skip_bf16_out,
    )
    dispatch(input.size(0)).rmsnorm_ext(
        input, weight, None if skip_bf16_out else out, None, None, eps, None, q, sf
    )
    return q, sf


@debug_kernel_api
def fused_add_rmsnorm_mxfp8_g32(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    addend: Optional[torch.Tensor] = None,
    skip_bf16_out: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q, sf = empty_mxfp8_g32(input.size(0), input.size(-1), input.device)
    dispatch = precompile_rmsnorm(
        input.size(-1),
        input.dtype,
        RMSNormMode.FUSED_ADD,
        False,
        addend=addend is not None,
        mxfp8_g32=True,
        skip_bf16_out=skip_bf16_out,
    )
    dispatch(input.size(0)).rmsnorm_ext(
        input, weight, None, residual, None, eps, addend, q, sf
    )
    return q, sf


def can_use_rmsnorm_mega_g32(hidden_size: int, dtype: torch.dtype) -> bool:
    if (
        hidden_size < 512
        or not can_use_rmsnorm_mxfp8_g32(hidden_size, dtype)
        or is_musa_runtime()
    ):
        return False
    decode, prefill, _ = _schedule_rmsnorm(hidden_size, dtype.itemsize, True)
    for sched in (decode, prefill):
        if sched.threads_per_row < 32 or sched.threads_per_row % 32 != 0:
            return False
        vec_elems = sched.vec_bytes // dtype.itemsize
        if 32 % vec_elems != 0:
            return False
        pack4_lanes = 4 * (32 // vec_elems)
        if sched.threads_per_row % pack4_lanes != 0 or 32 % pack4_lanes != 0:
            return False
    return True


@cache_once
def _jit_rmsnorm_mega_g32_module(dim: int, schedule: RMSNormSchedule) -> Module:
    args = make_cpp_args(
        dim,
        is_arch_support_pdl(),
        schedule.vec_bytes,
        schedule.threads_per_row,
        schedule.rows_per_cta,
    )
    return load_jit(
        "rmsnorm_mega_g32",
        *args,
        cuda_files=["elementwise/rmsnorm.cuh"],
        cuda_wrappers=[("run", f"FusedAddRMSNormMegaG32Kernel<{args}>::run")],
    )


@cache_once
def precompile_rmsnorm_mega_g32(dim: int) -> RMSNormDispatch:
    decode, prefill, threshold = _schedule_rmsnorm(dim, 2, True)
    modules = parallel_compile(
        functools.partial(_jit_rmsnorm_mega_g32_module, dim, s)
        for s in dict.fromkeys((decode, prefill))
    )
    return RMSNormDispatch(modules[0], modules[-1], threshold)


@debug_kernel_api
def fused_add_rmsnorm_mega_g32(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    eps: float = 1e-6,
    *,
    shared_x_sf: Optional[torch.Tensor] = None,
    shared_block_m: int = 0,
) -> None:
    """In-place fused_add_rmsnorm plus bit-identical MegaMoE group-32 FP8/UE8M0 pre-quantization."""
    dispatch = precompile_rmsnorm_mega_g32(input.size(-1))
    dispatch(input.size(0)).run(
        input,
        residual,
        weight,
        buf_x,
        buf_x_sf,
        shared_x_sf,
        int(shared_block_m),
        eps,
    )


def can_use_dual_rmsnorm_mxfp8_g32(q_dim: int, k_dim: int, dtype: torch.dtype) -> bool:
    return (
        can_use_rmsnorm_mxfp8_g32(q_dim, dtype)
        and is_supported_rmsnorm_hidden_size(k_dim)
        and not is_musa_runtime()
    )


@cache_once
def _jit_dual_rmsnorm_mxfp8_g32_module(
    q_dim: int, k_dim: int, dtype: torch.dtype, skip_q_out: bool = False
) -> Module:
    q_dec, _, _ = _schedule_rmsnorm(q_dim, dtype.itemsize, False)
    k_dec, _, _ = _schedule_rmsnorm(k_dim, dtype.itemsize, False)
    vec_bytes = q_dec.vec_bytes
    ext = (True,) if skip_q_out else ()
    args = make_cpp_args(
        dtype,
        q_dim,
        k_dim,
        is_arch_support_pdl(),
        vec_bytes,
        q_dec.threads_per_row,
        k_dec.threads_per_row,
        *ext,
    )
    return load_jit(
        "dual_rmsnorm_mxfp8_g32",
        *args,
        cuda_files=["elementwise/rmsnorm.cuh"],
        cuda_wrappers=[("run", f"DualRMSNormMxfp8G32Kernel<{args}>::run")],
    )


def precompile_dual_rmsnorm_mxfp8_g32(
    q_dim: int, k_dim: int, dtype: torch.dtype, *, skip_q_out: bool = False
) -> None:
    _jit_dual_rmsnorm_mxfp8_g32_module(q_dim, k_dim, dtype, skip_q_out=skip_q_out)


@debug_kernel_api
def fused_dual_rmsnorm_mxfp8_g32(
    q_input: torch.Tensor,
    q_weight: torch.Tensor,
    q_out: Optional[torch.Tensor],
    q_eps: float,
    k_input: torch.Tensor,
    k_weight: torch.Tensor,
    k_out: torch.Tensor,
    k_eps: float,
    *,
    skip_q_out: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_fp8, q_sf = empty_mxfp8_g32(q_input.size(0), q_input.size(-1), q_input.device)
    _jit_dual_rmsnorm_mxfp8_g32_module(
        q_input.size(-1), k_input.size(-1), q_input.dtype, skip_q_out=skip_q_out
    ).run(
        q_input,
        q_weight,
        None if skip_q_out else q_out,
        q_fp8,
        q_sf,
        q_eps,
        k_input,
        k_weight,
        k_out,
        k_eps,
    )
    return q_fp8, q_sf


def _dual_rmsnorm_compile_target_compatible(device: torch.device) -> bool:
    if not is_cuda_sm_at_least(10, device):
        return False
    compile_arch = resolve_compile_arch("specific", "dual_rmsnorm")
    dev_major, dev_minor = torch.cuda.get_device_capability(device)
    if (compile_arch.major, compile_arch.minor) == (dev_major, dev_minor):
        return True
    return (
        compile_arch.suffix == "f"
        and compile_arch.major == dev_major
        and dev_minor >= compile_arch.minor
    )


def _dual_rmsnorm_weight_compatible(
    weight: torch.Tensor,
    *,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
    vec_bytes: int,
) -> bool:
    return (
        weight.is_cuda
        and weight.device == device
        and weight.dtype == dtype
        and weight.ndim == 1
        and weight.shape[0] == dim
        and weight.stride(0) == 1
        and weight.data_ptr() % vec_bytes == 0
    )


def can_use_dual_rmsnorm(
    q_input: torch.Tensor,
    k_input: torch.Tensor,
    q_weight: Optional[torch.Tensor] = None,
    k_weight: Optional[torch.Tensor] = None,
) -> bool:
    if (
        not q_input.is_cuda
        or not k_input.is_cuda
        or q_input.device != k_input.device
        or is_hip_runtime()
        or is_musa_runtime()
        or not _dual_rmsnorm_compile_target_compatible(q_input.device)
        or q_input.ndim != 2
        or k_input.ndim != 2
        or q_input.shape[0] <= 0
        or q_input.shape[0] != k_input.shape[0]
        or q_input.dtype != k_input.dtype
        or q_input.dtype not in (torch.bfloat16, torch.float16)
        or q_input.stride(-1) != 1
        or k_input.stride(-1) != 1
    ):
        return False
    q_dim, k_dim = q_input.shape[-1], k_input.shape[-1]
    if not (
        is_supported_rmsnorm_hidden_size(q_dim)
        and is_supported_rmsnorm_hidden_size(k_dim)
    ):
        return False
    elem = q_input.element_size()
    q_dec, _, _ = _schedule_rmsnorm(q_dim, elem, False)
    k_dec, _, _ = _schedule_rmsnorm(k_dim, elem, False)
    # DualRMSNormKernel instantiates each tile with RowsPerCta=1, which requires
    # whole-warp rows (threads_per_row >= 32) on both Q and K.
    if (
        q_dec.threads_per_row < 32
        or k_dec.threads_per_row < 32
        or q_dec.vec_bytes != k_dec.vec_bytes
    ):
        return False
    vec_bytes = q_dec.vec_bytes
    if not (
        q_input.data_ptr() % vec_bytes == 0
        and (q_input.stride(0) * elem) % vec_bytes == 0
        and k_input.data_ptr() % vec_bytes == 0
        and (k_input.stride(0) * elem) % vec_bytes == 0
    ):
        return False
    if q_weight is not None and not _dual_rmsnorm_weight_compatible(
        q_weight,
        dim=q_dim,
        dtype=q_input.dtype,
        device=q_input.device,
        vec_bytes=vec_bytes,
    ):
        return False
    if k_weight is not None and not _dual_rmsnorm_weight_compatible(
        k_weight,
        dim=k_dim,
        dtype=k_input.dtype,
        device=k_input.device,
        vec_bytes=vec_bytes,
    ):
        return False
    return True


@cache_once
def _jit_dual_rmsnorm_module(q_dim: int, k_dim: int, dtype: torch.dtype) -> Module:
    q_dec, _, _ = _schedule_rmsnorm(q_dim, dtype.itemsize, False)
    k_dec, _, _ = _schedule_rmsnorm(k_dim, dtype.itemsize, False)
    if q_dec.threads_per_row < 32 or k_dec.threads_per_row < 32:
        raise ValueError(
            "fused_dual_rmsnorm requires whole-warp schedules on both Q and K "
            f"(got q_dim={q_dim} -> {q_dec.threads_per_row}, "
            f"k_dim={k_dim} -> {k_dec.threads_per_row})"
        )
    vec_bytes = q_dec.vec_bytes
    args = make_cpp_args(
        dtype,
        q_dim,
        k_dim,
        is_arch_support_pdl(),
        vec_bytes,
        q_dec.threads_per_row,
        k_dec.threads_per_row,
    )
    return load_jit(
        "dual_rmsnorm",
        *args,
        cuda_files=["elementwise/rmsnorm.cuh"],
        cuda_wrappers=[("run", f"DualRMSNormKernel<{args}>::run")],
    )


@debug_kernel_api
def fused_dual_rmsnorm(
    q_input: torch.Tensor,
    q_weight: torch.Tensor,
    q_out: torch.Tensor,
    q_eps: float,
    k_input: torch.Tensor,
    k_weight: torch.Tensor,
    k_out: torch.Tensor,
    k_eps: float,
) -> None:
    _jit_dual_rmsnorm_module(q_input.size(-1), k_input.size(-1), q_input.dtype).run(
        q_input,
        q_weight,
        q_out,
        q_eps,
        k_input,
        k_weight,
        k_out,
        k_eps,
    )
