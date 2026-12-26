"""Decode block attention residual with one multi-value reduction per row (gfx950, HIP):
the one-query calls of inkling2_attn_res_1pass_hip.attn_res_1pass at hidden 4608, up to
_MAX_TOKENS rows and from _MIN_SOURCES sources (inkling2_attn_res_decode.hip). Same math
in FP32 as the single-read Triton kernel; the summation order differs, so results are
not bitwise equal to it. A build or load failure disables it, and attn_res_1pass keeps
its Triton kernels."""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "inkling2_attn_res_decode.hip"
)
# Inkling-2-Small's hidden_size, which the kernel's thread layout is written for.
_HIDDEN = 4608
# Graph replay on MI350X: at the median HIP is slower than Triton with one source, and
# with two for a normed output without the addend; with three or more it is not.
_MIN_SOURCES = 3
_MAX_SOURCES = 9
# Speed was measured on decode batches of 1-64 rows; larger calls (most prefill steps)
# were not, and keep the Triton kernels.
_MAX_TOKENS = 64
_THREADS = 256
# The bits of Args.flags in inkling2_attn_res_decode.hip.
_F_NORMALIZE, _F_NORM, _F_HAS_W, _F_HAS_PW = 1, 2, 4, 8
_kernels: dict = {}
_disabled = False
logger = logging.getLogger(__name__)


class _Args(ctypes.Structure):
    _fields_ = [
        *((f"src{i}", ctypes.c_void_p) for i in range(_MAX_SOURCES)),
        ("addend", ctypes.c_void_p),
        ("query", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("norm_w", ctypes.c_void_p),
        ("norm_pw", ctypes.c_void_p),
        ("eps", ctypes.c_float),
        ("flags", ctypes.c_int32),
    ]


assert ctypes.sizeof(_Args) == 120  # sizeof(Args) in inkling2_attn_res_decode.hip


def _load() -> bool:
    global _disabled
    if _kernels:
        return True
    # Never build inside a graph capture: that call keeps the Triton kernels.
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module

        mod = build_hip_module(_SRC, "sglang_inkling2_attn_res_decode_", "gfx950")
        kernels = {}
        for n in range(_MIN_SOURCES, _MAX_SOURCES + 1):
            kernels[(n, False)] = HipKernel(mod, f"attn_res_decode_n{n}")
            kernels[(n, True)] = HipKernel(mod, f"attn_res_decode_n{n}_addend")
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("inkling2 attn_res_decode disabled: %s", e)
        _disabled = True
        return False
    _kernels.update(kernels)
    return True


def _fits(t, dtype, shape):
    return (
        t.dtype == dtype
        and tuple(t.shape) == shape
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def takes(sources, addend, queries, scratch, norm_w, norm_pw, normed):
    """Whether attn_res_decode serves this attn_res_1pass call: one query, hidden 4608,
    up to _MAX_TOKENS rows, 3-9 bf16 sources (and addend), FP32 queries, a bf16 normed
    output (or the FP32 scratch without norm), gfx950, kernels built."""
    if queries.shape[0] != 1:
        return False
    tokens, hidden = sources[0].shape
    if hidden != _HIDDEN or not 1 <= tokens <= _MAX_TOKENS:
        return False
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950" or _disabled:
        return False
    if not _MIN_SOURCES <= len(sources) <= _MAX_SOURCES:
        return False
    bf16, rows = torch.bfloat16, (tokens, _HIDDEN)
    out, out_dtype = (scratch, torch.float32) if normed is None else (normed, bf16)
    return (
        all(_fits(s, bf16, rows) for s in sources)
        and (addend is None or _fits(addend, bf16, rows))
        and _fits(queries, torch.float32, (1, _HIDDEN))
        and _fits(out, out_dtype, (1, tokens, _HIDDEN))
        and all(_fits(w, bf16, (_HIDDEN,)) for w in (norm_w or ()) + (norm_pw or ()))
        and _load()
    )


def attn_res_decode(
    *, sources, addend, queries, scratch, norm_w, norm_pw, normed, eps, normalize_values
):
    """The one-query call of attn_res_1pass once takes() holds: fills normed (1, T, H)
    in bf16 when norm parameters are given, else scratch (1, T, H) in FP32."""
    n = len(sources)
    tokens = sources[0].shape[0]
    flags = (
        (_F_NORMALIZE if normalize_values else 0)
        | (_F_NORM if normed is not None else 0)
        | (_F_HAS_W if norm_w is not None else 0)
        | (_F_HAS_PW if norm_pw is not None else 0)
    )
    args = _Args(
        *([s.data_ptr() for s in sources] + [0] * (_MAX_SOURCES - n)),
        addend.data_ptr() if addend is not None else 0,
        queries.data_ptr(),
        (normed if normed is not None else scratch).data_ptr(),
        norm_w[0].data_ptr() if norm_w is not None else 0,
        norm_pw[0].data_ptr() if norm_pw is not None else 0,
        float(eps),
        flags,
    )
    stream = torch.cuda.current_stream(sources[0].device).cuda_stream
    _kernels[(n, addend is not None)].launch(tokens, args, stream, block=_THREADS)
