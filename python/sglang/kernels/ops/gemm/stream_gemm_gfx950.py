"""gfx950 weight-streaming BF16 GEMM for small-M decode / verify projections (``stream_gemm_gfx950.hip``).

``stream_gemm(x, w)`` = ``x @ w.T`` (BF16 in / out, FP32 accumulate, one BF16 rounding) for the row ranges of
``LAUNCH`` with a row-major ``w [N, K]``: one workgroup per 32 output columns, producer waves stream the activation
and the weight rows through an LDS ring with LDS DMA (coalesced 4 x 256 B per instruction), four consumer waves run
``v_mfma_f32_16x16x32_bf16`` on bank-conflict-free fragments. Same products and FP32 accumulation as the row-major
Triton kernel and hipBLASLt; only the K summation order differs, and it is fixed (bitwise reproducible).

Tuned on MI355X where it beats the incumbent with HBM-resident weights (graph replay, rotating cold weights,
A/B in one process): the TP4 attention O projection ``[8192, 2048]`` at 65..80 rows (16-row granularity instead of
the row-major Triton kernel's 128-row tile: 10.1-10.7 vs 10.7-10.9 us) and at 129..144 rows, which had no small-M
launch and ran on hipBLASLt (13.8-14.4 vs 14.9-15.3 us). Elsewhere (81..128 rows, the TP8 ``[8192, 1024]``) the
incumbent is as fast or faster.

Built on first use with ``hipcc --genco`` and launched with ``hipModuleLaunchKernel`` (graph-capturable, no torch
extension build).
"""

from __future__ import annotations

import ctypes
import functools
import os
import shutil
import subprocess
import tempfile

import torch

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stream_gemm_gfx950.hip"
)

# (N, K) -> ((lo, hi, (MT, NT, NB, NPX, NPW, NG, ROT)), ...): row range [lo, hi] -> launch
LAUNCH = {
    (8192, 2048): (
        (65, 80, (5, 2, 4, 4, 4, 2, 5)),
        (129, 144, (9, 2, 3, 4, 4, 2, 5)),
    ),
}


def _kernel_name(k: int, launch) -> str:
    mt, nt, nb, npx, npw, ng, rot = launch
    return f"muse_stream_gemm_bf16_m{mt}_n{nt}_k{k}_b{nb}_x{npx}_w{npw}_g{ng}_r{rot}"


def _instances():
    for (_, k), ranges in LAUNCH.items():
        for _, _, launch in ranges:
            yield k, launch


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(device_index).gcnArchName.split(":")[0]
        == "gfx950"
    )


def _launch_for(n: int, k: int, m: int):
    for lo, hi, launch in LAUNCH.get((n, k), ()):
        if lo <= m <= hi:
            return launch
    return None


def stream_gemm_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``stream_gemm(x, weight)`` has a tuned launch for these operands (gfx950 only)."""
    return (
        x.dim() == 2
        and weight.dim() == 2
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.shape[1] == weight.shape[1]
        and _launch_for(weight.shape[0], weight.shape[1], x.shape[0]) is not None
        and _is_gfx950(
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
    )


class _Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
    ]


def _build(arch: str) -> str:
    out_dir = tempfile.mkdtemp(prefix="sglang_stream_gemm_")
    co = os.path.join(out_dir, "stream_gemm_gfx950.co")
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    insts = " ".join(
        f"SG_BF16({launch[0]},{launch[1]},{k},{','.join(map(str, launch[2:]))})"
        for k, launch in _instances()
    )
    cmd = [hipcc, "--genco", f"--offload-arch={arch}", "-O3", "-ffp-contract=off", f"-DSG_INSTANCES={insts}", "-o",
           co, _SRC]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return co


class _Module:
    def __init__(self, device: torch.device):
        from sglang.srt.rocm_muse_spark.finalize_allreduce import (
            _check,
            _hip_lib,
            _Kernel,
        )

        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build(arch)
            module = ctypes.c_void_p()
            try:
                _check(
                    _hip_lib().hipModuleLoad(ctypes.byref(module), co.encode()),
                    "hipModuleLoad",
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            self.kernels = {
                (k, launch): _Kernel(module, _kernel_name(k, launch))
                for k, launch in _instances()
            }


_modules: dict[int, _Module] = {}


def _module(device: torch.device) -> _Module:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    mod = _modules.get(idx)
    if mod is None:
        mod = _modules[idx] = _Module(torch.device("cuda", idx))
    return mod


def stream_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` (BF16) on the tuned launch (``stream_gemm_applies``)."""
    m, k = x.shape
    n = weight.shape[0]
    launch = _launch_for(n, k, m)
    mt, nt, nb, npx, npw, ng, rot = launch
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    kern = _module(x.device).kernels[(k, launch)]
    args = _Args(x.data_ptr(), weight.data_ptr(), y.data_ptr(), m, n)
    kern.launch(
        n // (16 * nt),
        args,
        torch.cuda.current_stream(x.device).cuda_stream,
        block=64 * (4 + npx + npw),
    )
    return y
