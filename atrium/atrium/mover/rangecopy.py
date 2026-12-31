# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Range copy: many small (destination, source, bytes) ranges in one kernel launch.

Why: a conversion between KV layouts (an attention-TP instance's head slices gathered into whole pages) is one range per
buffer part per block: pieces of a few KiB, hundreds per block (members x full-attention buffers).
The copy engines take one descriptor per range, and a batched copy of a hundred thousand 4 KiB ranges runs at a small
fraction of the link (measured on GB300: about 1.4 GB/s, 0.3 s for a 400-block chunk). A kernel copies the same bytes
at memory bandwidth: one warp per range, 16 B a lane where the range is aligned (KV pages are), with every range of the
call in one launch.

``RangeCopy.copy(dst, src, nbytes, stream)`` writes the three address arrays into a pinned host table, copies it to the
device on ``stream`` and launches the kernel behind it, on ``stream``: nothing waits on the host, and work queued after
it on the stream sees the bytes. The tables are reused once the previous call's table copy has completed (an event
after it, synchronised before the next write). The addresses are unified virtual addresses the device can reach: its
own memory, a peer's memory it imported, host memory mapped for it. ``kernel`` builds the kernel with NVRTC; a caller
that cannot build it copies by other means (``Copier.copy_ranges``).
"""

import ctypes
from typing import Tuple

import numpy as np

__all__ = ["RANGES_SRC", "RangeCopy", "kernel"]

RANGES_SRC = r"""
extern "C" __global__ void __launch_bounds__(512)
atrium_copy_ranges(const unsigned long long* __restrict__ tab, long long n)
{
    // tab: n destination addresses, then n source addresses, then n byte counts
    const unsigned long long* dst = tab;
    const unsigned long long* src = tab + n;
    const unsigned long long* len = tab + 2 * n;
    const unsigned lane = threadIdx.x & 31u;
    const long long nwarps = (long long)gridDim.x * (blockDim.x >> 5);
    for (long long r = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < n; r += nwarps) {
        const unsigned long long d = dst[r], s = src[r], b = len[r];
        if (((d | s | b) & 15ull) == 0) {
            const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(s);
            uint4* __restrict__ dv = reinterpret_cast<uint4*>(d);
            const unsigned long long nv = b >> 4;
            unsigned long long i = lane;
            for (; i + 3 * 32ull < nv; i += 4 * 32ull) {
                const uint4 a0 = sv[i], a1 = sv[i + 32], a2 = sv[i + 64], a3 = sv[i + 96];
                dv[i] = a0;
                dv[i + 32] = a1;
                dv[i + 64] = a2;
                dv[i + 96] = a3;
            }
            for (; i < nv; i += 32ull) dv[i] = sv[i];
        } else {
            const unsigned char* sb = reinterpret_cast<const unsigned char*>(s);
            unsigned char* db = reinterpret_cast<unsigned char*>(d);
            for (unsigned long long i = lane; i < b; i += 32ull) db[i] = sb[i];
        }
    }
}
"""


def _ck(ret, what):
    err, vals = (ret[0], ret[1:]) if isinstance(ret, tuple) else (ret, ())
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")
    return vals[0] if len(vals) == 1 else (vals or None)


def kernel(src: str, name: str, device: int) -> Tuple[int, object, str]:
    """Kernel ``name`` of CUDA source ``src`` built for ``device`` (NVRTC: a cubin for its architecture, else PTX) and
    loaded into the current context: (function handle, the module to keep alive, the architecture it was built for).
    The calling thread must have the device's context current."""
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    dev = _ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
    attr = cu.CUdevice_attribute
    major = int(_ck(cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cc major"))
    minor = int(_ck(cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cc minor"))
    last = ""
    for kind in ("sm", "compute"):
        prog = _ck(nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], []), "nvrtcCreate")
        opts = [f"--gpu-architecture={kind}_{major}{minor}".encode(), b"--std=c++17"]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0] if isinstance(r, tuple) else r) != 0:
            buf = b" " * int(_ck(nvrtc.nvrtcGetProgramLogSize(prog), "log size"))
            nvrtc.nvrtcGetProgramLog(prog, buf)
            last = buf.decode(errors="replace")
            continue
        if kind == "sm":
            image = b" " * int(_ck(nvrtc.nvrtcGetCUBINSize(prog), "cubin size"))
            _ck(nvrtc.nvrtcGetCUBIN(prog, image), "nvrtcGetCUBIN")
        else:
            image = b" " * int(_ck(nvrtc.nvrtcGetPTXSize(prog), "ptx size"))
            _ck(nvrtc.nvrtcGetPTX(prog, image), "nvrtcGetPTX")
        mod = _ck(cu.cuModuleLoadData(image), "cuModuleLoadData")
        fn = _ck(cu.cuModuleGetFunction(mod, name.encode()), "cuModuleGetFunction")
        try:
            handle = int(fn)
        except TypeError:  # a binding whose handles only give the address they are stored at
            handle = ctypes.c_void_p.from_address(int(fn.getPtr())).value
        return handle, mod, f"{kind}_{major}{minor}"
    raise RuntimeError(f"NVRTC could not build {name} for cc {major}.{minor}: {last}")


class RangeCopy:
    """The range-copy kernel of one device and its tables (module doc). One caller at a time."""

    BLOCK = 512

    def __init__(self, device: int, ctas: int = 0):
        from cuda.bindings import driver as cu

        self.cu = cu
        _, self._mod, self.arch = kernel(RANGES_SRC, "atrium_copy_ranges", int(device))
        self.fn = _ck(cu.cuModuleGetFunction(self._mod, b"atrium_copy_ranges"), "cuModuleGetFunction")
        dev = _ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
        sms = int(_ck(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
                      "sm count"))
        #: CTAs a launch uses at most (16 warps each): enough warps in flight to reach memory bandwidth
        self.ctas = int(ctas) or 2 * sms
        self.cap = 0  # ranges the tables hold
        self.dev = 0
        self.host = 0
        self.ev = None  # recorded after the last table copy
        self.calls = 0
        self.ranges = 0

    def _grow(self, n: int) -> None:
        cu = self.cu
        if self.ev is not None:
            _ck(cu.cuEventSynchronize(self.ev), "cuEventSynchronize")
        if self.dev:
            _ck(cu.cuCtxSynchronize(), "cuCtxSynchronize")  # (the old table may still be read by a launch)
            _ck(cu.cuMemFree(self.dev), "cuMemFree")
            _ck(cu.cuMemFreeHost(self.host), "cuMemFreeHost")
        cap = max(int(n), 4096)
        cap = 1 << (cap - 1).bit_length()
        self.dev = int(_ck(cu.cuMemAlloc(3 * 8 * cap), "cuMemAlloc"))
        self.host = int(_ck(cu.cuMemAllocHost(3 * 8 * cap), "cuMemAllocHost"))
        self.cap = cap

    def copy(self, dst: np.ndarray, src: np.ndarray, nbytes: np.ndarray, stream: int) -> None:
        cu = self.cu
        n = int(nbytes.size)
        if not n:
            return
        if n > self.cap:
            self._grow(n)
        elif self.ev is not None:
            _ck(cu.cuEventSynchronize(self.ev), "cuEventSynchronize")  # (its table copy has read the host table)
        tab = np.ctypeslib.as_array((ctypes.c_uint64 * (3 * n)).from_address(self.host))
        tab[:n] = dst
        tab[n:2 * n] = src
        tab[2 * n:] = nbytes
        st = cu.CUstream(int(stream))
        _ck(cu.cuMemcpyHtoDAsync(self.dev, self.host, 3 * 8 * n, st), "cuMemcpyHtoDAsync")
        if self.ev is None:
            self.ev = _ck(cu.cuEventCreate(cu.CUevent_flags.CU_EVENT_DISABLE_TIMING), "cuEventCreate")
        _ck(cu.cuEventRecord(self.ev, st), "cuEventRecord")
        grid = max(1, min(self.ctas, -(-n // (self.BLOCK // 32))))
        args = ((self.dev, n), (ctypes.c_void_p, ctypes.c_longlong))
        _ck(cu.cuLaunchKernel(self.fn, grid, 1, 1, self.BLOCK, 1, 1, 0, st, args, 0), "cuLaunchKernel")
        self.calls += 1
        self.ranges += n
