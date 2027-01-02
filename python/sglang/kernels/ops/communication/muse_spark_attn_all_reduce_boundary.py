"""Muse Spark attention-output all-reduce fused with the attention boundary (gfx950, xGMI peers).

``muse_spark_attn_all_reduce_boundary.hip`` all-reduces the O projection's BF16 partial over 4 or 8 ranks and runs
the boundary on the summed row: weightless post-norm, channel-wise gated FP32 residual, weighted pre-FFN norm and the
optional per-row FP8 copy. Coverage: hidden 8192, MIN_ROWS..max_rows rows that are a multiple of the rank count,
BF16 partial, FP32 stream. See the source header for the protocol and the numerics.

The caller owns the IPC inboxes (records of at least ``ROW_BYTES``, starting as the BF16 -0.0 pattern) and the
per-row call counters; every rank must issue the same sequence of calls. Launched through ``hipModuleLaunchKernel``,
so it is graph-capturable.
"""

from __future__ import annotations

import ctypes
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, build_cached_hip_module

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "muse_spark_attn_all_reduce_boundary.hip",
)
SUPPORTED_NR = (4, 8)
_MAX_NR = 8  # MAX_NR in the source
HIDDEN = 8192
ROW_BYTES = HIDDEN * 2
_THREADS = 512
# The one-shot form at 8-16 rows is slower than the unfused pair (x1.02-1.13).
MIN_ROWS = 32
MAX_ROWS = 512
# Above 256 rows the two-stage owners are interleaved in runs of 8 rows (bitwise the same sums as contiguous owners).
_INTERLEAVE_ABOVE = 256
_OWNER_RUN = 8


class _Args(ctypes.Structure):
    _fields_ = [
        ("inp", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("new_stream", ctypes.c_void_p),
        ("out_fp8", ctypes.c_void_p),
        ("out_scale", ctypes.c_void_p),
        ("pre_w", ctypes.c_void_p),
        ("alpha", ctypes.c_void_p),
        ("beta", ctypes.c_void_p),
        ("peers", ctypes.c_void_p * _MAX_NR),
        ("row_state", ctypes.c_void_p),
        ("post_eps", ctypes.c_float),
        ("pre_eps", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("oneshot", ctypes.c_uint32),
        ("group", ctypes.c_int32),
        ("slot_stride", ctypes.c_uint32),
        ("rec_bytes", ctypes.c_uint32),
        ("pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(_Args) == 184

_kernels: dict[int, HipKernel] = {}


def load(nr: int) -> HipKernel:
    """The kernel for ``nr`` ranks on the current device, compiled on first use.

    Raises OSError / subprocess.CalledProcessError when hipcc is missing or fails, RuntimeError when the code object
    does not load."""
    kernel = _kernels.get(nr)
    if kernel is None:
        if nr not in SUPPORTED_NR:
            raise ValueError(f"muse_spark_attn_all_reduce_boundary: {nr} ranks")
        arch = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).gcnArchName.split(":")[0]
        # No FMA contraction: the boundary keeps the Triton kernel's separately rounded multiplies and adds.
        module = build_cached_hip_module(
            _SRC, arch, ("-ffp-contract=off", f"-DNR={nr}")
        )
        kernel = HipKernel(module, "muse_attn_allreduce_boundary")
        _kernels[nr] = kernel
    return kernel


def applies(rows: int, nr: int, max_rows: int) -> bool:
    return MIN_ROWS <= rows <= max_rows and rows % nr == 0


def attn_all_reduce_boundary(
    partial: torch.Tensor,
    stream: torch.Tensor,
    pre_weight: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    fp8_out: bool,
    *,
    peers,
    row_state: torch.Tensor,
    rank: int,
    nr: int,
    max_rows: int,
    slot_stride_bytes: int,
    row_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """(BF16 FFN input, FP32 new stream, FP8 copy or None, its FP32 row scales or None) of the boundary applied to
    the all-reduced ``partial`` [M, 8192] BF16 over the FP32 ``stream``.

    ``pre_weight`` [8192] BF16, ``alpha`` / ``beta`` [8192] FP32 gate coefficients; ``peers`` holds every rank's
    inbox address (``ctypes.c_void_p * 8``), ``row_state`` the int32 [max_rows, 2] call counters; an inbox has 3 call
    slots of ``slot_stride_bytes``, each (nr + 1) x ``max_rows`` records of ``row_bytes`` >= ``ROW_BYTES``."""
    m = partial.shape[0]
    assert row_bytes >= ROW_BYTES and row_bytes % 16 == 0
    assert slot_stride_bytes >= (nr + 1) * max_rows * row_bytes
    assert applies(m, nr, max_rows) and partial.shape == stream.shape == (m, HIDDEN)
    assert partial.dtype == torch.bfloat16 and stream.dtype == torch.float32
    assert partial.is_contiguous() and stream.is_contiguous()
    assert pre_weight.dtype == torch.bfloat16 and pre_weight.numel() == HIDDEN
    assert alpha.dtype == beta.dtype == torch.float32
    assert alpha.numel() == beta.numel() == HIDDEN
    out = torch.empty_like(partial)
    new_stream = torch.empty_like(stream)
    fp8 = scale = None
    if fp8_out:
        fp8 = torch.empty((m, HIDDEN), dtype=torch.float8_e4m3fn, device=partial.device)
        scale = torch.empty(m, dtype=torch.float32, device=partial.device)
    args = _Args(
        inp=partial.data_ptr(),
        stream=stream.data_ptr(),
        out=out.data_ptr(),
        new_stream=new_stream.data_ptr(),
        out_fp8=fp8.data_ptr() if fp8_out else 0,
        out_scale=scale.data_ptr() if fp8_out else 0,
        pre_w=pre_weight.data_ptr(),
        alpha=alpha.data_ptr(),
        beta=beta.data_ptr(),
        peers=peers,
        row_state=row_state.data_ptr(),
        post_eps=post_eps,
        pre_eps=pre_eps,
        rank=rank,
        rows=m,
        max_rows=max_rows,
        oneshot=0,
        group=_OWNER_RUN if m > _INTERLEAVE_ABOVE else m // nr,
        slot_stride=slot_stride_bytes,
        rec_bytes=row_bytes,
    )
    load(nr).launch(
        m, args, torch.cuda.current_stream(partial.device).cuda_stream, _THREADS
    )
    return out, new_stream, fp8, scale
