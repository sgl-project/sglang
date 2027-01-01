# SPDX-License-Identifier: Apache-2.0
"""Loader of route_k2.hip: route_lane._route_k2 for block size 32, M <= 292, without padded
rows, as one hand-written launch. Built with hipcc on first use; a build or load failure leaves
the Triton kernel in charge."""

import ctypes
import logging
import os
import subprocess
from typing import Optional

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_k2.hip")
MAX_M = 292  # MAXM in route_k2.hip
_SCALE_CHUNKS = 28  # CHUNKS in route_k2.hip: 8-group e8m0 chunks of a 7168-column row
_THREADS = 1024
_ZERO_WGS = 8
_kernels: dict = {}
_disabled = False


class _Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "ids",
            "w",
            "comp",
            "sorted_ids",
            "sorted_w",
            "sorted_eid",
            "nvalid",
            "scale",
            "moe_buf",
        )
    ] + [("M", ctypes.c_int32), ("n16", ctypes.c_int32)]


def load() -> bool:
    """Build and load the kernels once; False (for good) when that fails, or before the first
    successful load while a graph is being captured."""
    global _disabled
    if _kernels:
        return True
    if _disabled or torch.cuda.is_current_stream_capturing():
        return False
    try:
        mod = build_hip_module(_SRC, "sglang_dsv4_route_k2_", "gfx950")
        for parts in (4, 8):
            _kernels[parts] = HipKernel(mod, f"hip_route_k2_{_THREADS}_1_{parts}")
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("DeepSeek-V4 TP router HIP sort disabled: %s", e)
        _kernels.clear()
        _disabled = True
        return False
    return True


def launch(
    ids: torch.Tensor,
    w: torch.Tensor,
    comp: torch.Tensor,
    sorted_ids: torch.Tensor,
    sorted_w: torch.Tensor,
    sorted_eid: torch.Tensor,
    nvalid: torch.Tensor,
    scale: torch.Tensor,
    moe_buf: Optional[torch.Tensor],
) -> None:
    """Contiguous int32 ids / fp32 w [M, 7], u8 comp [M, 224], 0 < M <= MAX_M; moe_buf None
    leaves it untouched."""
    M = ids.shape[0]
    # MI355X, graph-timed: 4 row-pair parts up to 28 rows, 8 above
    parts = 4 if M <= 28 else 8
    n16 = 0
    if moe_buf is not None and moe_buf.numel():
        n16 = moe_buf.numel() * moe_buf.element_size() // 16
    args = _Args(
        ids.data_ptr(),
        w.data_ptr(),
        comp.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_w.data_ptr(),
        sorted_eid.data_ptr(),
        nvalid.data_ptr(),
        scale.data_ptr(),
        moe_buf.data_ptr() if n16 else 0,
        M,
        n16,
    )
    grid = _SCALE_CHUNKS * parts + (_ZERO_WGS if n16 else 0)
    stream = torch.cuda.current_stream(ids.device).cuda_stream
    _kernels[parts].launch(grid, args, stream, block=_THREADS)
