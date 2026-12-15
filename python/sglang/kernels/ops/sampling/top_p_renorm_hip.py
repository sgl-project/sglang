"""HIP deterministic radix-histogram top-p probability renormalization (gfx942/gfx950)."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module, hipcc_path

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "top_p_renorm_hip.hip")
_ARCHS = ("gfx950", "gfx942")
_BLOCK = 1024

_kernel: Optional[HipKernel] = None
_fused_kernels: dict[torch.dtype, HipKernel] = {}
_disabled = False
logger = logging.getLogger(__name__)


class _TopPRenormArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("probs", ctypes.c_void_p),
        ("top_ps", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("V", ctypes.c_int32),
    ]


class _FusedSoftmaxTopPArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("logits", ctypes.c_void_p),
        ("temperatures", ctypes.c_void_p),
        ("top_ps", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("logits_row_stride", ctypes.c_int64),
        ("M", ctypes.c_int32),
        ("V", ctypes.c_int32),
        ("rows_per_request", ctypes.c_int32),
    ]


def _load() -> bool:
    global _kernel, _disabled
    if _kernel is not None:
        return True
    if _disabled:
        return False
    hip = current_arch().hip
    if hip is None or hip.gcn_arch not in _ARCHS or not os.path.exists(hipcc_path()):
        _disabled = True
        return False
    if torch.cuda.is_current_stream_capturing():
        # Never spawn hipcc / hipModuleLoad during CUDA/HIP graph capture.
        return False
    try:
        mod = build_hip_module(_SRC, "sglang_top_p_renorm_", hip.gcn_arch)
        _kernel = HipKernel(mod, "top_p_renorm_row_kernel")
        _fused_kernels[torch.float32] = HipKernel(
            mod, "softmax_temp_top_p_renorm_f32_kernel"
        )
        _fused_kernels[torch.bfloat16] = HipKernel(
            mod, "softmax_temp_top_p_renorm_bf16_kernel"
        )
        _fused_kernels[torch.float16] = HipKernel(
            mod, "softmax_temp_top_p_renorm_f16_kernel"
        )
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("top_p_renorm_hip disabled (falling back to Triton): %s", e)
        _kernel = None
        _fused_kernels.clear()
        _disabled = True
        return False
    return True


def top_p_renorm_probs_hip(
    probs_fp32: torch.Tensor, top_ps: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run the deterministic HIP radix-histogram top-p renorm kernel.

    Returns None if the HIP kernel is unavailable (caller falls back to Triton).
    ``probs_fp32`` must be 2D contiguous fp32 on GPU; ``top_ps`` must be 1D
    contiguous fp32 of length ``probs_fp32.shape[0]`` on the same device.
    """
    if not _load():
        return None
    batch_size, vocab_size = probs_fp32.shape
    out = torch.empty_like(probs_fp32)
    args = _TopPRenormArgs(
        probs_fp32.data_ptr(),
        top_ps.data_ptr(),
        out.data_ptr(),
        int(batch_size),
        int(vocab_size),
    )
    stream = torch.cuda.current_stream().cuda_stream
    assert _kernel is not None
    _kernel.launch(batch_size, args, stream, block=_BLOCK)
    return out


def has_fused_softmax_top_p_hip(dtype: torch.dtype) -> bool:
    """Check availability before a caller chooses its logits dtype."""
    return _load() and dtype in _fused_kernels


def softmax_temp_top_p_renorm_hip(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    *,
    rows_per_request: int = 1,
) -> Optional[torch.Tensor]:
    """Fused deterministic ``top_p_renorm(softmax(logits / temperatures), top_ps)``.

    Supports fp32, bf16, and fp16 contiguous-last-dim logits. Returns None if the
    HIP kernel is unavailable or inputs are unsupported.
    """
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or logits.stride(1) != 1
        or rows_per_request < 1
    ):
        return None
    num_rows, vocab_size = logits.shape
    if num_rows == 0 or vocab_size == 0:
        return torch.empty((num_rows, vocab_size), dtype=torch.float32, device=logits.device)
    if num_rows % rows_per_request != 0:
        return None
    if not _load():
        return None
    kernel = _fused_kernels.get(logits.dtype)
    if kernel is None:
        return None
    bs = num_rows // rows_per_request
    temps_f32 = temperatures.reshape(-1)[:bs].to(
        device=logits.device, dtype=torch.float32
    ).contiguous()
    top_ps_f32 = top_ps.reshape(-1)[:bs].to(
        device=logits.device, dtype=torch.float32
    ).contiguous()
    out = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=logits.device)
    args = _FusedSoftmaxTopPArgs(
        logits.data_ptr(),
        temps_f32.data_ptr(),
        top_ps_f32.data_ptr(),
        out.data_ptr(),
        int(logits.stride(0)),
        int(num_rows),
        int(vocab_size),
        int(rows_per_request),
    )
    stream = torch.cuda.current_stream().cuda_stream
    kernel.launch(num_rows, args, stream, block=_BLOCK)
    return out
