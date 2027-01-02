# SPDX-License-Identifier: Apache-2.0
"""Select the SM90 FP8 GEMM backend once per shape outside graph capture."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

import torch

from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

logger = logging.getLogger(__name__)

# Minimum row count to evaluate torch._scaled_mm rowwise on SM90; smaller
# token counts (e.g., text stream projections) stay directly on cutlass.
_MIN_M = 2048
# Require at least 1.5% measured speedup before switching away from cutlass.
_SWITCH_MARGIN = 0.985

_BACKEND_CACHE: dict[tuple, str] = {}


@lru_cache(maxsize=4)
def is_hopper_sm90(device_index: int) -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device_index) == (9, 0)


@lru_cache(maxsize=1)
def _get_sgl_fp8_scaled_mm():
    try:
        from sglang.kernels.ops.gemm import fp8_scaled_mm

        return fp8_scaled_mm
    except (ImportError, OSError):
        return None


def _run_backend(
    backend: str,
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    if backend == "cutlass":
        fp8_scaled_mm = _get_sgl_fp8_scaled_mm()
        return fp8_scaled_mm(qinput, weight, x_scale, weight_scale, torch.bfloat16)
    if backend == "torch_rc":
        m = qinput.shape[0]
        n = weight.shape[1]
        sa = x_scale.reshape(1, 1).expand(m, 1).contiguous()
        sb = weight_scale.reshape(1, n).contiguous()
        return torch._scaled_mm(
            qinput,
            weight,
            scale_a=sa,
            scale_b=sb,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
    raise ValueError(f"Unknown SM90 FP8 GEMM backend: {backend}")


def _time_candidate(fn, warmup: int = 3, iters: int = 6) -> tuple[float, torch.Tensor]:
    out = None
    for _ in range(warmup):
        out = fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters, out


def maybe_apply_sm90_fp8_linear(
    *,
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Select a backend for static FP8 with BF16 output, or return None for fallback."""
    if (
        bias is not None
        or output_dtype is not torch.bfloat16
        or not qinput.is_cuda
        or x_scale.numel() != 1
        or weight.dtype is not torch.float8_e4m3fn
        or is_batch_invariant_mode_enabled()
    ):
        return None
    dev_idx = qinput.device.index
    if not is_hopper_sm90(dev_idx):
        return None
    if _get_sgl_fp8_scaled_mm() is None:
        return None

    k, n = weight.shape
    if qinput.shape[-1] != k or k % 16 or n % 16 or weight_scale.numel() != n:
        return None
    m = qinput.numel() // k
    if m < _MIN_M:
        return None

    output_shape = (*qinput.shape[:-1], n)
    qinput = qinput.reshape(m, k)
    if qinput.dtype is not torch.float8_e4m3fn:
        qinput, x_scale = static_quant_fp8(qinput, x_scale, repeat_scale=False)

    key = (dev_idx, m, k, n)
    args = (qinput, weight, x_scale, weight_scale)
    backend = _BACKEND_CACHE.get(key)
    if backend is not None:
        return _run_backend(backend, *args).view(output_shape)
    if torch.cuda.is_current_stream_capturing():
        return _run_backend("cutlass", *args).view(output_shape)

    # The baseline is required. Propagate its errors and never cache an unverified result.
    base_ms, ref = _time_candidate(lambda: _run_backend("cutlass", *args))
    backend = "cutlass"
    try:
        ms, candidate = _time_candidate(lambda: _run_backend("torch_rc", *args))
    except NotImplementedError as exc:
        logger.debug("Rowwise FP8 unsupported for %s: %s", key, exc)
    else:
        if ms <= base_ms * _SWITCH_MARGIN and torch.equal(candidate, ref):
            backend, ref = "torch_rc", candidate
    _BACKEND_CACHE[key] = backend
    return ref.view(output_shape)
