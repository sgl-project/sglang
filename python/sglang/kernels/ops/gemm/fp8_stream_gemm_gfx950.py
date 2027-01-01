"""gfx950 HIP weight-streaming FP8 e4m3 split-K GEMM for small-M QKV projections (TP4 [4608,8192], TP8 [2304,8192]).

Builds ``fp8_stream_gemm_gfx950.hip`` once via ``hipcc --genco --offload-arch=gfx950 -O3`` and launches through
``hipModuleLaunchKernel`` (HIP-graph capturable, zero torch-extension build).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile

import torch

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fp8_stream_gemm_gfx950.hip"
)

# Supported (N, K) -> (BN, SK, block_threads)
_SHAPES: dict[tuple[int, int], tuple[int, int, int]] = {
    (4608, 8192): (128, 7, 640),
    (2304, 8192): (64, 7, 640),
}

_hip = None
_modules: dict[
    int, tuple[ctypes.c_void_p, dict[tuple[int, int, int], ctypes.c_void_p]]
] = {}


def _hip_lib():
    global _hip
    if _hip is None:
        torch.cuda.current_device()
        h = ctypes.CDLL(find_loaded_library("libamdhip64") or "libamdhip64.so")
        h.hipModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        h.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        _hip = h
    return _hip


def _is_gfx950(device: torch.device) -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx950"
    )


def _get_kernels(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _modules.get(idx)
    if entry is not None:
        return entry[1]
    h = _hip_lib()
    with torch.cuda.device(device):
        out_dir = tempfile.mkdtemp(prefix="sglang_muse_fp8_sg_")
        co = os.path.join(out_dir, "fp8_sg.co")
        hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
        try:
            subprocess.run(
                [hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-o", co, _SRC],
                check=True,
                capture_output=True,
                text=True,
            )
            mod = ctypes.c_void_p()
            rc = h.hipModuleLoad(ctypes.byref(mod), co.encode())
            if rc != 0:
                raise RuntimeError(f"hipModuleLoad failed: {rc}")
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
        fns: dict[tuple[int, int, int], ctypes.c_void_p] = {}
        for bn, sk in ((128, 7), (64, 7)):
            for mt in range(2, 9):
                fn = ctypes.c_void_p()
                name = f"muse_fp8_sg_m{mt}_n{bn}_sk{sk}".encode()
                rc = h.hipModuleGetFunction(ctypes.byref(fn), mod, name)
                if rc != 0:
                    raise RuntimeError(f"hipModuleGetFunction({name}) failed: {rc}")
                fns[(mt, bn, sk)] = fn
        _modules[idx] = (mod, fns)
        return fns


def fp8_stream_gemm_applies(xq: torch.Tensor, wq: torch.Tensor) -> bool:
    if not (
        xq.dim() == 2
        and wq.dim() == 2
        and xq.dtype == torch.float8_e4m3fn
        and wq.dtype == torch.float8_e4m3fn
        and xq.is_contiguous()
        and wq.is_contiguous()
        and 17 <= xq.shape[0] <= 128
        and (wq.shape[0], wq.shape[1]) in _SHAPES
        and xq.shape[1] == wq.shape[1]
        and _is_gfx950(xq.device)
    ):
        return False
    return True


def fp8_stream_gemm_partials(xq: torch.Tensor, fp8_weight):
    """Return ``(partials [SK, M, N] FP32, wscale [N], SK)`` using the gfx950 HIP LDS-DMA FP8 kernel."""
    wq, ws = fp8_weight
    m, k = xq.shape
    n = wq.shape[0]
    bn, sk, blk = _SHAPES[(n, k)]
    mt = (m + 15) // 16
    fns = _get_kernels(xq.device)
    fn = fns[(mt, bn, sk)]
    partials = torch.empty((sk, m, n), device=xq.device, dtype=torch.float32)
    a0 = ctypes.c_void_p(xq.data_ptr())
    a1 = ctypes.c_void_p(wq.data_ptr())
    a2 = ctypes.c_void_p(partials.data_ptr())
    a3 = ctypes.c_int32(m)
    a4 = ctypes.c_int32(n)
    args = (ctypes.c_void_p * 5)(
        ctypes.addressof(a0),
        ctypes.addressof(a1),
        ctypes.addressof(a2),
        ctypes.addressof(a3),
        ctypes.addressof(a4),
    )
    stream = torch.cuda.current_stream(xq.device).cuda_stream
    rc = _hip_lib().hipModuleLaunchKernel(
        fn, n // bn, sk, 1, blk, 1, 1, 0, ctypes.c_void_p(stream), args, None
    )
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel failed: {rc}")
    return partials, ws, sk
