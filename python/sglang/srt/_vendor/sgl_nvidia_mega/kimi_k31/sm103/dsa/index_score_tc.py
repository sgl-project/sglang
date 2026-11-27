# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# The kernel adapts DeepGEMM's legacy SM100 FP8 paged MQA logits (MIT License, Copyright (c) 2025 DeepSeek; the full
# notice is in index_score_tc.cuh).
"""K3.1 sparse verify DSA indexer score on tcgen05 (index_score_tc.cuh), in place of DeepGEMM's
``fp8_paged_mqa_logits`` for verify steps of 1-8 query rows per request: DeepGEMM's logits bit for bit (same UMMA
columns, same FP32 reduction), with one Q block per request (UMMA_N = rows x 32 heads, so the request's index K
streams once) and a PDL launch that stages the settled index-K pages before ``griddepcontrol.wait``.

Built at load (nvcc against the installed DeepGEMM's CUTLASS / CuTe headers, cached on disk); never compiled under
CUDA-graph capture.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch

SOURCE = Path(__file__).with_suffix(".cuh")
SYMBOL = "k31_index_score_tc_kernel"
HEADS, DIM, PAGE = 32, 128, 64
MAX_Q = 8
MAX_REQUESTS = 64
# math warp groups (keys per split = 128 x MATH_WG) and index-K stages per CTA
MATH_WG = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_TC_WG", "2"))
KV_STAGES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_TC_STAGES", "3"))
PRE = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_TC_PRE", "1"))
NVCC_OPTIONS = (
    "-std=c++20",
    "-O3",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
)


def serves(requests: int, q: int) -> bool:
    return 1 <= q <= MAX_Q and 1 <= requests <= MAX_REQUESTS


def _driver():
    from cuda.bindings import driver

    return driver


def _check(result, what):
    if int(result[0]) != 0:
        raise RuntimeError(f"{what} failed: {result[0]!r}")
    return result[1:]


def _include() -> str:
    import deep_gemm

    root = Path(deep_gemm.__file__).resolve().parent / "include"
    if not (root / "deep_gemm" / "legacy" / "impls" / "sm100_mqa_logits.cuh").is_file():
        raise RuntimeError(f"DeepGEMM's legacy SM100 MQA logits header not found under {root}")
    return str(root)


def _nvcc() -> str:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "bin" / "nvcc").is_file():
            return str(Path(root) / "bin" / "nvcc")
    found = shutil.which("nvcc")
    if not found:
        raise RuntimeError("index_score_tc needs nvcc (DeepGEMM's JIT needs it too)")
    return found


def _cache_dir() -> Path:
    root = os.environ.get("SGLANG_CACHE_DIR") or "~/.cache/sglang"
    return Path(os.path.expanduser(root)) / "sgl_nvidia_mega"


def _source_text() -> str:
    """The kernel source: the sibling .cuh, or (vendored as Python) its string constant."""
    if SOURCE.is_file():
        return SOURCE.read_text()
    from . import index_score_tc_cuh

    return index_score_tc_cuh.SOURCE


def _compile(arch: str, options: tuple[str, ...]) -> bytes:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compiling index_score_tc inside CUDA-graph capture")
    nvcc = _nvcc()
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    key = hashlib.sha256("\0".join([_source_text(), arch, *options, version]).encode()).hexdigest()
    cached = _cache_dir() / f"index_score_tc-{key[:24]}.cubin"
    if cached.is_file():
        return cached.read_bytes()
    cached.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cached.parent) as tmp:
        src = Path(tmp) / "index_score_tc.cu"
        src.write_text(_source_text())
        out = Path(tmp) / "index_score_tc.cubin"
        done = subprocess.run(
            [nvcc, "-cubin", f"-arch={arch}", *options, "-o", str(out), str(src)], capture_output=True, text=True
        )
        if done.returncode:
            raise RuntimeError(f"nvcc failed on index_score_tc: {done.stderr[-6000:]}")
        out.replace(cached)
    return cached.read_bytes()


class _Kernel:
    def __init__(self, function, smem, threads):
        self.function, self.smem, self.threads = function, smem, threads


@cache
def _load(device_index: int, q: int, math_wg: int, kv_stages: int, pre: int) -> _Kernel:
    cu = _driver()
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        options = NVCC_OPTIONS + (
            f"-I{_include()}",
            f"-DTC_Q={q}",
            f"-DTC_MATH_WG={math_wg}",
            f"-DTC_KV_STAGES={kv_stages}",
            f"-DTC_PRE={pre}",
        )
        cubin = _compile(f"sm_{major}{minor}a", options)
        (module,) = _check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        (function,) = _check(cu.cuModuleGetFunction(module, SYMBOL.encode()), SYMBOL)
        address, size = _check(cu.cuModuleGetGlobal(module, b"k31_index_score_tc_smem"), "smem size")
        smem = ctypes.c_uint32()
        _check(cu.cuMemcpyDtoH(ctypes.addressof(smem), address, int(size)), "cuMemcpyDtoH")
        _check(
            cu.cuFuncSetAttribute(
                function,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem.value,
            ),
            "cuFuncSetAttribute",
        )
        return _Kernel(function, smem.value, 128 + 128 * math_wg)


def _encode(dtype, base: int, dims, strides, box, swizzle):
    cu = _driver()
    u64, u32 = cu.cuuint64_t, cu.cuuint32_t
    (tensor_map,) = _check(
        cu.cuTensorMapEncodeTiled(
            dtype,
            len(dims),
            base,
            [u64(d) for d in dims],
            [u64(s) for s in strides],
            [u32(b) for b in box],
            [u32(1)] * len(dims),
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled(index_score_tc)",
    )
    return tensor_map


@cache
def _sm_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


class TcIndexerScore:
    """``run(q8, w, cache, table, contexts)`` -> FP32 logits [requests x q, pages x 64] (a fresh tensor per call, as
    DeepGEMM's), launched with PDL on the current stream. Bitwise DeepGEMM's ``fp8_paged_mqa_logits`` on every row's
    valid range."""

    def __init__(self, device, *, math_wg=None, kv_stages=None, pre=None, ctas=None):
        self.device = torch.device(device)
        self.math_wg = int(math_wg or MATH_WG)
        self.kv_stages = int(kv_stages or KV_STAGES)
        self.pre = int(PRE if pre is None else pre)
        self.ctas = int(ctas) if ctas else _sm_count(self.device.index)
        self._maps = {}

    def prepare(self, qs=range(1, MAX_Q + 1)):
        """Compile the ``qs`` row counts before capture; ``serves`` admits only those."""
        self.widths = tuple(int(q) for q in qs if 1 <= int(q) <= MAX_Q)
        for q in self.widths:
            _load(self.device.index, q, self.math_wg, self.kv_stages, self.pre)
        return self

    def serves(self, requests, q):
        """Graph-safe: the step's shape only (the same on every rank)."""
        return serves(requests, q) and int(q) in getattr(self, "widths", ())

    def _cached(self, key, make):
        value = self._maps.get(key)
        if value is None:
            value = self._maps[key] = make()
        return value

    def run(self, q8, w, cache, table, contexts, out=None):
        """``q8``: FP8 [rows, 32, 128] (or a [requests, q, 32, 128] view); ``w``: FP32 [rows, 32] (or [rows, 32, 1]);
        ``cache``: uint8 index-K pages [pages, 64 * 132] (or DeepGEMM's [pages, 64, 1, 132] view); ``table``: int32
        [requests, max pages]; ``contexts``: int32 [requests, q] keys per row (this rank's under DCP)."""
        cu = _driver()
        t = cu.CUtensorMapDataType
        swz128 = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        none = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
        requests, q = contexts.shape
        rows = requests * q
        if not serves(requests, q):
            raise ValueError("index_score_tc: 1-8 rows per request, <= 64 requests")
        q8 = q8.reshape(-1, HEADS, DIM)
        w = w.reshape(-1, HEADS)
        cache = cache.view(torch.uint8).reshape(cache.shape[0], -1)
        if not (
            q8.shape[0] >= rows
            and q8.is_contiguous()
            and w.stride(1) == 1
            and w.dtype == torch.float32
            and (w.stride(0) * 4) % 16 == 0
            and cache.shape[1] == PAGE * (DIM + 4)
            and cache.stride(1) == 1
            and table.dtype == torch.int32
            and table.stride(1) == 1
            and contexts.dtype == torch.int32
            and contexts.is_contiguous()
        ):
            raise ValueError("index_score_tc: inputs outside the build")
        kernel = _load(self.device.index, q, self.math_wg, self.kv_stages, self.pre)
        width = table.shape[1] * PAGE
        if out is None:
            out = torch.empty((rows, width), dtype=torch.float32, device=q8.device)
        pages = cache.shape[0]
        page_stride = cache.stride(0) if pages > 1 else cache.shape[1]
        base = cache.data_ptr()
        kv_map = self._cached(
            ("kv", base, pages, page_stride),
            lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_UINT8, base, (DIM, PAGE, pages), (DIM, page_stride),
                            (DIM, PAGE, 1), swz128),
        )
        sf_map = self._cached(
            ("sf", base, pages, page_stride),
            lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, base + PAGE * DIM, (PAGE, pages), (page_stride,),
                            (PAGE, 1), none),
        )
        q_map = self._cached(
            ("q", q8.data_ptr(), q8.shape[0], q),
            lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_UINT8, q8.data_ptr(), (DIM, q8.shape[0] * HEADS), (DIM,),
                            (DIM, q * HEADS), swz128),
        )
        w_map = self._cached(
            ("w", w.data_ptr(), w.shape[0], w.stride(0), q),
            lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, w.data_ptr(), (HEADS, w.shape[0]), (w.stride(0) * 4,),
                            (HEADS, q), none),
        )
        args = [
            ctypes.c_uint32(requests),
            ctypes.c_uint32(out.stride(0)),
            ctypes.c_uint32(table.stride(0)),
            ctypes.c_void_p(contexts.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(table.data_ptr()),
            q_map,
            w_map,
            kv_map,
            sf_map,
        ]
        addresses = [a.getPtr() if isinstance(a, cu.CUtensorMap) else ctypes.addressof(a) for a in args]
        pointer_array = (ctypes.c_void_p * len(addresses))(*addresses)
        config = cu.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = self.ctas, 1, 1
        config.blockDimX, config.blockDimY, config.blockDimZ = kernel.threads, 1, 1
        config.sharedMemBytes = kernel.smem
        config.hStream = cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        attribute = cu.CUlaunchAttribute()
        attribute.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attribute.value.programmaticStreamSerializationAllowed = 1
        config.attrs = [attribute]
        config.numAttrs = 1
        _check(cu.cuLaunchKernelEx(config, kernel.function, ctypes.addressof(pointer_array), 0), "cuLaunchKernelEx")
        return out
