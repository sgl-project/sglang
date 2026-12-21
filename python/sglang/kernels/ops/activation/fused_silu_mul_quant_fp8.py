# SPDX-License-Identifier: Apache-2.0
"""Opt-in 0-bit-diff CUDA SwiGLU + block-128 FP8 quantization (SM89-SM120)."""

from __future__ import annotations

import ctypes as C
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs

_SOURCE = Path(__file__).resolve().with_suffix(".cu")
_INT_MAX = (1 << 31) - 1
_LOCK = threading.Lock()
_LIBS: dict[str, C.CDLL] = {}
_WARM: set[tuple[torch.device, tuple[int, int, int]]] = set()


def _arch(cc: tuple[int, int]) -> str:
    if cc < (8, 9):
        raise ValueError("Native E4M3x2 conversion requires CUDA SM89 or newer")
    return "sm_90a" if cc == (9, 0) else f"sm_{cc[0]}{cc[1]}"


def _cache_dir() -> Path:
    default_dir = _SOURCE.parent / "__pycache__"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        if os.access(default_dir, os.W_OK):
            return default_dir
    except OSError:
        pass
    fallback = Path(tempfile.gettempdir()) / "sglang_fused_swiglu_fp8_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _build(arch: str) -> C.CDLL:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError(
            f"fused_silu_mul_quant_fp8 requires nvcc (CUDA 12+) supporting {arch}"
        )
    options = [
        "-std=c++17",
        "-O3",
        "--prec-div=true",
        "-shared",
        "-Xcompiler=-fPIC",
        f"-arch={arch}",
    ]
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(
        _SOURCE.read_bytes() + version + repr(options).encode()
    ).hexdigest()
    cache = _cache_dir()
    so = cache / f"fused_swiglu_fp8_{arch}_{digest[:16]}.so"
    with so.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                target = Path(tmp) / so.name
                subprocess.run(
                    [nvcc, *options, str(_SOURCE), "-o", str(target)],
                    env=dict(os.environ, TMPDIR=tmp),
                    check=True,
                )
                os.replace(target, so)
    lib = C.CDLL(str(so))
    for fn in (
        lib.run_fused_silu_mul_quant_fp8,
        lib.run_fused_silu_mul_quant_fp8_col_major,
    ):
        fn.argtypes = [C.c_void_p] * 4 + [C.c_int64] + [C.c_int] * 5 + [C.c_void_p]
        fn.restype = C.c_int
    return lib


def _validate_modes(
    cc: tuple[int, int], silu_mode: int, quant_mode: int, pdl: int
) -> tuple[int, int, int]:
    if (
        silu_mode not in (0, 1)
        or quant_mode not in (0, 1, 2)
        or not -1 <= pdl <= _INT_MAX
    ):
        raise ValueError(
            "Expected silu_mode in (0, 1), quant_mode in (0, 1, 2), pdl >= -1"
        )
    if pdl >= 0 and cc < (9, 0):
        raise ValueError("PDL requires SM90 or newer; pass pdl=-1 on SM89")
    return silu_mode, quant_mode, pdl


def _supported_tensor(x: torch.Tensor, group_size: int) -> bool:
    return (
        group_size == 128
        and x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.is_contiguous()
        and 0 <= x.shape[0] <= _INT_MAX
        and 0 < x.shape[1] <= 2 * _INT_MAX
        and x.shape[1] % 256 == 0
    )


def can_use_fused_silu_mul_quant_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    *,
    silu_mode: int = 0,
    quant_mode: int = 0,
    pdl: int = -1,
) -> bool:
    """Cheap dispatch guard; returns False on SM < 8.9 or un-warmed CUDA graph capture."""
    if not envs.SGLANG_FUSED_SWIGLU_FP8_QUANT.get() or not _supported_tensor(
        x, group_size
    ):
        return False
    cc = torch.cuda.get_device_capability(x.device)
    if cc < (8, 9):
        return False
    try:
        modes = _validate_modes(cc, silu_mode, quant_mode, pdl)
    except ValueError:
        return False
    with torch.cuda.device(x.device):
        return (
            not x.shape[0]
            or not torch.cuda.is_current_stream_capturing()
            or (x.device, modes) in _WARM
        )


def fused_silu_mul_quant_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    *,
    expert_ids: Optional[torch.Tensor] = None,
    expert_step: int = 1,
    scale_col_major: bool = False,
    silu_mode: int = 0,
    quant_mode: int = 0,
    pdl: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse SwiGLU and dynamic 1x128 block FP8 E4M3 quantization on SM89-SM120.

    Matches unfused `silu_and_mul` (BF16 round) + `sglang_per_token_group_quant_fp8`
    with 0 FP8 bit differences and 0 FP32 scale bit differences under default
    `(silu_mode=0, quant_mode=0)`.
    """
    if not _supported_tensor(x, group_size):
        raise ValueError(
            "fused_silu_mul_quant_fp8 requires contiguous CUDA BF16 [R, 2*K] "
            "with positive K divisible by group_size=128"
        )
    cc = torch.cuda.get_device_capability(x.device)
    arch = _arch(cc)
    modes = _validate_modes(cc, silu_mode, quant_mode, pdl)
    rows, width = x.shape
    k = width // 2
    if type(expert_step) is not int or not 1 <= expert_step <= _INT_MAX:
        raise ValueError("expert_step must be a positive int32")
    if expert_ids is not None and not (
        expert_ids.is_cuda
        and expert_ids.device == x.device
        and expert_ids.dtype == torch.int32
        and expert_ids.is_contiguous()
        and expert_ids.numel() * expert_step >= rows
    ):
        raise ValueError(
            "expert_ids must be contiguous CUDA int32 on x.device covering all rows"
        )

    with torch.cuda.device(x.device):
        key = (x.device, modes)
        if rows and key not in _WARM and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm fused_silu_mul_quant_fp8 eagerly before CUDA graph capture"
            )
        out = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
        shape = (k // 128, rows) if scale_col_major else (rows, k // 128)
        scales = torch.empty(shape, device=x.device, dtype=torch.float32)
        if scale_col_major:
            scales = scales.t()
        if not rows:
            return out, scales

        lib = _LIBS.get(arch)
        if lib is None:
            with _LOCK:
                if arch not in _LIBS:
                    _LIBS[arch] = _build(arch)
                lib = _LIBS[arch]
        launch = (
            lib.run_fused_silu_mul_quant_fp8_col_major
            if scale_col_major
            else lib.run_fused_silu_mul_quant_fp8
        )
        status = launch(
            x.data_ptr(),
            out.data_ptr(),
            scales.data_ptr(),
            None if expert_ids is None else expert_ids.data_ptr(),
            rows,
            k,
            expert_step,
            *modes,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"fused_silu_mul_quant_fp8 {arch} failed: cudaError_t={status}"
            )
        _WARM.add(key)
        return out, scales
