"""SGLang `fp8_utils.py` integration helpers for SM90 UE8M0 FlashInfer small-M GEMM.

Design invariants:
1. Preserves callable identity of `deepgemm_w8a8_block_fp8_linear_with_fallback`
   (`getattr(fn, "func", fn) is deepgemm_w8a8_block_fp8_linear_with_fallback`
   checked by `Fp8LinearMethod.process_weights_after_loading_block_quant` via
   `use_deepgemm_runner`) using keyword-only `use_sm90_ue8m0_fi: bool = False`.
2. Startup capability detection validates NVIDIA CUDA (>= 12.8), Hopper SM90,
   FlashInfer SM90 signature binding, and avoids top-level Triton imports so
   CPU/ROCm/non-Triton hosts never fail on import.
3. Opt-in via `envs.SGLANG_ENABLE_SM90_UE8M0_FI` (default False), conservative
   `1 <= M < 32` threshold, and strict pre-launch guards covering bias, exact
   output shape `(m, n)`, direct_output pairing, 16-byte alignment, and storage
   aliasing exclusion.
4. Supports partial final N blocks (`N % 64 == 0`, `ws.shape == ((N+127)//128, K//128)`).
5. Eager and CUDA Graph replay use the fast path; `torch.compiler.is_compiling()`
   stays on the existing path until a dedicated opaque GEMM custom-op is added.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Sequence
from functools import cache, lru_cache

import torch

_DEFAULT_MAX_M_EXCLUSIVE = 32


def _resolve_device_index(device: torch.device | int | None = None) -> int | None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return None
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        return (
            int(torch.cuda.current_device())
            if device.index is None
            else int(device.index)
        )
    return None


@lru_cache(maxsize=1)
def _probe_flashinfer_sm90_runtime() -> tuple[bool, Callable | None]:
    """Runtime-wide CUDA version and FlashInfer SM90 signature check."""
    if torch.version.cuda is None or not torch.cuda.is_available():
        return False, None
    try:
        cuda_ver = tuple(int(p) for p in torch.version.cuda.split(".")[:2])
    except ValueError:
        return False, None
    if cuda_ver < (12, 8):
        return False, None
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90  # type: ignore

        sig = inspect.signature(fp8_blockscale_gemm_sm90)
        sig.bind(
            None,
            None,
            input_scale=None,
            weight_scale=None,
            out=None,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        return False, None
    return True, fp8_blockscale_gemm_sm90


@cache
def _is_sm90_device(device_index: int) -> bool:
    """Per-device Hopper SM90 capability cache (safe on heterogeneous multi-GPU hosts)."""
    try:
        return torch.cuda.get_device_capability(device_index) == (9, 0)
    except (RuntimeError, ValueError, AssertionError):
        return False


def clear_sm90_ue8m0_fi_capability_cache() -> None:
    """Clear per-device, runtime capability, and quantizer caches (primarily for testing)."""
    _probe_flashinfer_sm90_runtime.cache_clear()
    _is_sm90_device.cache_clear()
    _default_quant_fn.cache_clear()


def probe_flashinfer_sm90_ue8m0_support(
    device: torch.device | int | None = None,
) -> tuple[bool, Callable | None]:
    """Per-device capability check for NVIDIA SM90 + CUDA >= 12.8 + FlashInfer."""
    dev_idx = _resolve_device_index(device)
    if dev_idx is None:
        return False, None
    ok_runtime, fi_fn = _probe_flashinfer_sm90_runtime()
    if not ok_runtime or fi_fn is None:
        return False, None
    if not _is_sm90_device(dev_idx):
        return False, None
    return True, fi_fn


def _supports_sm90_ue8m0_fi(device: torch.device | int | None = None) -> bool:
    """Boolean per-device helper unpacking `probe_flashinfer_sm90_ue8m0_support()`."""
    supported, _ = probe_flashinfer_sm90_ue8m0_support(device)
    return bool(supported)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return half-open [low, high) byte interval covered by tensor `t`."""
    elem_size = t.element_size()
    base = t.data_ptr()
    if t.ndim == 0:
        return base, base + elem_size
    min_off = 0
    max_off = 0
    for dim, stride in zip(t.shape, t.stride()):
        delta = (dim - 1) * stride
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    return base + min_off * elem_size, base + (max_off + 1) * elem_size


def _byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if tensors `a` and `b` may alias overlapping memory bytes.

    Exact for empty tensors, contiguous tensors (including adjacent slices and
    offset views on the same storage), and 1D equal-stride views; conservatively
    returns True when bounding byte spans overlap for arbitrary strided views.
    """
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False
    a_low, a_high = _tensor_byte_span(a)
    b_low, b_high = _tensor_byte_span(b)
    if not (a_low < b_high and b_low < a_high):
        return False
    if a.is_contiguous() and b.is_contiguous():
        return True
    if (
        a.ndim == 1
        and b.ndim == 1
        and a.element_size() == b.element_size()
        and a.stride(0) == b.stride(0)
        and a.stride(0) > 1
    ):
        step_bytes = a.stride(0) * a.element_size()
        return ((a.data_ptr() - b.data_ptr()) % step_bytes) == 0
    return True


def can_use_sm90_ue8m0_fi(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: Sequence[int],
    *,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    direct_output: bool = False,
    max_m_exclusive: int = _DEFAULT_MAX_M_EXCLUSIVE,
) -> bool:
    """Pure pre-launch eligibility check for SM90 UE8M0 FlashInfer small-M path."""
    if input_scale is not None:
        return False
    if torch.version.cuda is None:
        return False
    if input_2d.requires_grad or weight.requires_grad or weight_scale.requires_grad:
        return False
    if input_2d.ndim != 2 or weight.ndim != 2 or weight_scale.ndim != 2:
        return False

    m, k = input_2d.shape
    n = weight.shape[0]
    if not (1 <= m < min(max_m_exclusive, _DEFAULT_MAX_M_EXCLUSIVE)):
        return False
    if k <= 0 or (k % 128) != 0 or n <= 0 or (n % 64) != 0:
        return False
    if n >= 2**31 or k >= 2**31 or m * k >= 2**31:
        return False
    if tuple(block_size) != (128, 128):
        return False
    if weight.shape != (n, k):
        return False
    if weight_scale.shape != ((n + 127) // 128, k // 128):
        return False
    if not (input_2d.is_cuda and weight.is_cuda and weight_scale.is_cuda):
        return False
    if not (input_2d.device == weight.device == weight_scale.device):
        return False
    dev_idx = _resolve_device_index(input_2d.device)
    if dev_idx is None or not _is_sm90_device(dev_idx):
        return False
    if (
        input_2d.dtype != torch.bfloat16
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype != torch.float32
    ):
        return False
    if not (
        input_2d.is_contiguous()
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
    ):
        return False
    if (
        (input_2d.data_ptr() % 16) != 0
        or (weight.data_ptr() % 16) != 0
        or (weight_scale.data_ptr() % 16) != 0
    ):
        return False

    if bias is not None and (
        bias.device != input_2d.device
        or bias.dtype != torch.bfloat16
        or bias.shape != (n,)
        or not bias.is_contiguous()
        or bias.requires_grad
    ):
        return False

    if direct_output != (output is not None):
        return False

    if output is not None:
        if (
            output.device != input_2d.device
            or output.dtype != torch.bfloat16
            or output.requires_grad
            or not output.is_contiguous()
            or (output.data_ptr() % 16) != 0
            or output.shape != (m, n)
        ):
            return False
        for src in (input_2d, weight, weight_scale, bias):
            if src is not None and _byte_ranges_overlap(output, src):
                return False

    return True


@lru_cache(maxsize=1)
def _default_quant_fn() -> Callable:
    """Resolve and cache the fused SM90 UE8M0 quantizer via clean package import."""
    pkg_mod = "sglang.kernels.ops.quantization.fp8_ue8m0_sm90"
    try:
        mod = importlib.import_module(pkg_mod)
    except ModuleNotFoundError as exc:
        if not exc.name or not (
            pkg_mod == exc.name or pkg_mod.startswith(exc.name + ".")
        ):
            raise
        if __package__:
            mod = importlib.import_module(".fp8_ue8m0_sm90", __package__)
        else:
            mod = importlib.import_module("fp8_ue8m0_sm90")
    return mod.per_token_group_quant_fp8_ue8m0_tma


def run_sm90_ue8m0_fi_gemm(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    fi_gemm_fn: Callable,
    quant_fn: Callable | None = None,
    bias: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    direct_output: bool = False,
) -> torch.Tensor:
    """Execute fused UE8M0 quant + FlashInfer SM90 DeepGEMM."""
    if quant_fn is None:
        quant_fn = _default_quant_fn()

    with torch.cuda.device(input_2d.device):
        q, sf = quant_fn(input_2d)
        gemm_out = output if (direct_output and output is not None) else None
        result = fi_gemm_fn(
            q,
            weight,
            input_scale=sf,
            weight_scale=weight_scale,
            out=gemm_out,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )
        if bias is not None:
            result.add_(bias)
    return output if (direct_output and output is not None) else result
