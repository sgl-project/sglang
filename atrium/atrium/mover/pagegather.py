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
"""Page gather: pool pages to a host arena in a few driver calls per batch, however many ranges a page has.

Why: a pool kept as one buffer per layer holds a page as one small range per buffer (about a hundred ranges of 8-22 KB
per page). The copy pacer's batched copy spends driver time per range, and while its thread is inside the driver,
every other driver call of the process (kernel launches, small copies) waits for it: a step of many small kernel
launches takes measurably longer while scattered pages are copied, and hardly longer with the same bytes as one range
per buffer.

``GatherStage.copy`` moves a batch of pages in four driver calls (``_pacer.c``, ``atrium_gather_copy``): a kernel
gathers the batch into one contiguous block of device staging (page ``j`` of the batch at ``j * rec``, buffer ``p`` at
``+ poff[p]``), one copy brings the block to pinned host staging, an event is recorded and waited for, and threads of
the native helper scatter the block into the arena (buffer ``p`` of page ``j`` to ``hbase[p] + pos[j] * step[p]``)
without the interpreter lock. Neither the pages nor the arena positions need to be runs. Memory: one batch of device
staging, two of pinned host staging (the GPU fills one while the other is scattered), 8 B per page of a call on the
device for the page numbers.

Opt-in: an adapter builds a stage for its pool and its arena and submits page jobs through its copy pacer
(``CopyPacer.submit_pages``: same queue, same rate cap; a job the stage fails on goes out as ranges). This module
records no metrics itself: the bytes go from a GPU to its own node's host memory, and an adapter that records its
page jobs' transfers gives them the metrics path ``METRICS_PATH``; the pacer counts the
jobs (``gather_*``).
"""

import ctypes
import threading
from typing import Optional, Sequence, Tuple

import numpy as np

from .pacer import build_lib, native_loop

__all__ = ["GATHER_SRC", "GatherStage", "METRICS_PATH", "gather_kernel"]

#: the metrics path (atrium/metrics/schema.py ``PATHS``) of a page gather's bytes: a GPU to its own node's host memory
METRICS_PATH = "c2c_out"

GATHER_SRC = r"""
extern "C" __global__ void __launch_bounds__(1024)
atrium_gather(const unsigned long long* __restrict__ tab,  // 3 rows of npools: pool base, offset in a record, bytes
              const long long* __restrict__ pages, int npools, long long npages, unsigned long long stage,
              unsigned long long rec)
{
    const unsigned long long* sbase = tab;
    const unsigned long long* poff = tab + npools;
    const unsigned long long* step = tab + 2 * npools;
    const long long nitems = npages * (long long)npools;
    const unsigned lane = threadIdx.x & 31u;
    const long long nwarps = (long long)gridDim.x * (blockDim.x >> 5);
    // one warp per (page, buffer) item, 8 x 16 B loads in flight per lane
    for (long long item = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); item < nitems;
         item += nwarps) {
        const long long j = item / npools;
        const int p = (int)(item - j * npools);
        const unsigned long long nv = step[p] >> 4;
        const uint4* __restrict__ s =
            reinterpret_cast<const uint4*>(sbase[p] + (unsigned long long)pages[j] * step[p]);
        uint4* __restrict__ d = reinterpret_cast<uint4*>(stage + (unsigned long long)j * rec + poff[p]);
        unsigned long long i = lane;
        for (; i + 7 * 32ull < nv; i += 8 * 32ull) {
            uint4 r[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) r[u] = s[i + u * 32ull];
#pragma unroll
            for (int u = 0; u < 8; ++u) d[i + u * 32ull] = r[u];
        }
        for (; i < nv; i += 32ull) d[i] = s[i];
    }
}
"""


def _ck(ret, what):
    err, vals = (ret[0], ret[1:]) if isinstance(ret, tuple) else (ret, ())
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")
    return vals[0] if len(vals) == 1 else (vals or None)


def gather_kernel(device: int) -> Tuple[int, object, str]:
    """The gather kernel built for ``device`` (NVRTC: a cubin for its architecture, else PTX) and loaded into the
    current context: (function handle, the module to keep alive, the architecture it was built for). The calling
    thread must have the device's context current."""
    from .rangecopy import kernel

    return kernel(GATHER_SRC, "atrium_gather", device)


def _lib():
    """The native helper with the page gather's entry points declared."""
    lib = build_lib()
    lib.atrium_pacer_gather.restype = ctypes.c_int
    lib.atrium_scatter_pool_new.restype = ctypes.c_void_p
    lib.atrium_scatter_pool_new.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.atrium_scatter_pool_free.restype = None
    lib.atrium_scatter_pool_free.argtypes = [ctypes.c_void_p]
    lib.atrium_gather_copy.restype = ctypes.c_int
    lib.atrium_gather_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_void_p, ctypes.c_double,
                                       ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_size_t),
                                       ctypes.POINTER(ctypes.c_longlong)]
    return lib


class _Cfg(ctypes.Structure):  # atrium_gather_cfg of _pacer.c
    _fields_ = [("fn", ctypes.c_void_p), ("ctas", ctypes.c_uint), ("block", ctypes.c_uint),
                ("tab", ctypes.c_ulonglong), ("dev_pages", ctypes.c_ulonglong), ("dev_stage", ctypes.c_ulonglong),
                ("host_stage", ctypes.c_void_p * 2), ("sbase", ctypes.c_void_p), ("hbase", ctypes.c_void_p),
                ("poff", ctypes.c_void_p), ("step", ctypes.c_void_p), ("npools", ctypes.c_int),
                ("rec", ctypes.c_size_t), ("batch_pages", ctypes.c_size_t), ("max_pages", ctypes.c_size_t),
                ("stop", ctypes.c_int)]


class GatherStage:
    """One pool and one arena (module doc). Per buffer of the pool: ``sbase`` its base and ``step`` its bytes per page
    (page ``k`` at ``sbase + k * step``), ``hbase`` the base of its region of the arena (slot ``s`` at
    ``hbase + s * step``). ``host_stage``: two pinned blocks of ``batch_pages * rec`` bytes (``rec``: the bytes of a
    page, the sum of ``step``). ``pool_pages`` and ``slots``: the pages each buffer of the pool holds and the slots of
    each arena region; ``copy`` refuses a page or a slot outside them. With ``fn`` (``gather_kernel``) the pool is
    device memory and ``tab``, ``dev_pages`` and ``dev_stage`` are device addresses: ``table()`` copied to the device
    (it may be set in ``cfg.tab`` after the stage is made, before its first copy), room for ``max_pages`` page
    numbers, one batch of staging; without, the pool is host memory and the helper gathers it itself (the tests).
    ``threads``: scatter threads (1-16; 0: the calling thread scatters), allowed only on ``cpus`` when given (the
    arena's NUMA node: a thread on the other socket copies at a fraction of the speed). ``keep``: what the addresses
    point into (device tensors, the kernel's module, host memory), kept alive with the stage. One caller at a time
    (the pacer's thread); ``close`` from any thread stops a running copy before its next batch, waits for it, frees
    the scatter threads, and the stage refuses copies after it."""

    BLOCK = 512

    def __init__(self, sbase: Sequence[int], step: Sequence[int], hbase: Sequence[int], host_stage: Sequence[int],
                 batch_pages: int, *, pool_pages: int, slots: int, threads: int = 1, max_pages: int = 65536,
                 fn: int = 0, ctas: int = 4, tab: int = 0, dev_pages: int = 0, dev_stage: int = 0, keep=(),
                 cpus: Sequence[int] = ()):
        self.pool = None
        self.closed = False
        self._lock = threading.Lock()  # held by a copy while it runs; close() takes it
        self.lib = _lib()
        self.sbase = np.ascontiguousarray(sbase, np.uint64)
        self.step = np.ascontiguousarray(step, np.uint64)
        self.hbase = np.ascontiguousarray(hbase, np.uint64)
        self.poff = np.ascontiguousarray(np.cumsum(self.step) - self.step, np.uint64)
        self.rec = int(self.step.sum())
        self.batch_pages, self.max_pages, self.threads = int(batch_pages), int(max_pages), int(threads)
        if not (self.sbase.size == self.step.size == self.hbase.size) or self.batch_pages < 1 or not self.rec:
            raise ValueError("page gather: one base, one arena region and one page size per buffer; a batch >= 1")
        if len(host_stage) != 2 or self.max_pages < 1:
            raise ValueError("page gather: two host staging blocks; max_pages >= 1")
        self.pool_pages, self.slots = int(pool_pages), int(slots)
        if self.pool_pages < 1 or self.slots < 1:
            raise ValueError("page gather: a pool of pages and an arena of slots (pool_pages, slots >= 1)")
        if fn and not (dev_pages and dev_stage):
            raise ValueError("page gather: a kernel needs the device's page numbers and staging (dev_pages, dev_stage)")
        if fn and ((self.step % 16).any() or (self.sbase % 16).any()):
            raise ValueError("page gather: the kernel copies 16 B at a time; a buffer is not aligned to that")
        if fn and (native_loop() is None or not self.lib.atrium_pacer_gather()):
            raise RuntimeError("page gather: the native helper has no driver entry points for it")
        self.cfg = _Cfg(fn or None, int(ctas), self.BLOCK, int(tab), int(dev_pages), int(dev_stage),
                        (ctypes.c_void_p * 2)(int(host_stage[0]), int(host_stage[1])), self.sbase.ctypes.data,
                        self.hbase.ctypes.data, self.poff.ctypes.data, self.step.ctypes.data, int(self.step.size),
                        self.rec, self.batch_pages, self.max_pages)
        self.keep = keep
        if self.threads > 0:
            c = np.ascontiguousarray(cpus, np.int32)
            self.pool = self.lib.atrium_scatter_pool_new(self.threads, c.ctypes.data, int(c.size))
            if not self.pool:
                raise RuntimeError(f"page gather: {self.threads} scatter threads could not be made")

    def table(self) -> np.ndarray:
        """What ``tab`` holds on the device: per buffer its pool base, then its offset in a page record, then its
        bytes per page (u64)."""
        return np.concatenate([self.sbase, self.poff, self.step])

    def copy(self, pages, pos, stream: int = 0, rate: float = 0.0,
             next_ns: Optional[ctypes.c_longlong] = None) -> Tuple[int, int]:
        """Pool page ``pages[i]`` to arena slot ``pos[i]`` on ``stream``, no faster than ``rate`` bytes/s (0: no cap):
        a batch of b bytes holds the next one back until b / rate after it was issued; ``next_ns``, the earliest
        monotonic ns the next may be issued, is the caller's to keep across calls (a copy pacer's clock), else this
        call's own. Returns (nanoseconds the scatter threads spent scattering, nanoseconds the GPU side waited for a
        staging block); raises when a driver call failed (part of the pages may be in the arena then; the helper's
        threads are done with it)."""
        pages, pos = np.ascontiguousarray(pages, np.int64), np.ascontiguousarray(pos, np.int64)
        if pages.size != pos.size:
            raise ValueError("page gather: as many pages as positions")
        if pages.size and (int(pages.min()) < 0 or int(pages.max()) >= self.pool_pages or int(pos.min()) < 0
                           or int(pos.max()) >= self.slots):
            raise ValueError(f"page gather: a page outside the pool ({self.pool_pages} pages) or a slot outside the "
                             f"arena ({self.slots} slots)")
        scatter = waited = 0
        nxt = next_ns if next_ns is not None else ctypes.c_longlong(0)
        with self._lock:
            if self.closed:
                raise RuntimeError("page gather: the stage is closed")
            if self.cfg.fn and not self.cfg.tab:
                raise RuntimeError("page gather: no table on the device (cfg.tab: table())")
            for i in range(0, pages.size, self.max_pages):
                pg, ps = pages[i:i + self.max_pages], pos[i:i + self.max_pages]
                done, ns = ctypes.c_size_t(0), (ctypes.c_longlong * 2)()
                r = self.lib.atrium_gather_copy(ctypes.byref(self.cfg), self.pool, pg.ctypes.data, ps.ctypes.data,
                                                pg.size, ctypes.c_void_p(stream), ctypes.c_double(rate),
                                                ctypes.byref(nxt), ctypes.byref(done), ns)
                scatter, waited = scatter + int(ns[0]), waited + int(ns[1])
                if r == -1:
                    raise RuntimeError("page gather: the stage was closed during the copy")
                if r != 0:
                    raise RuntimeError(f"page gather: CUresult {r}")
        return scatter, waited

    def close(self) -> None:
        """Stop a running copy before its next batch, wait for it, free the scatter threads; later copies raise."""
        if getattr(self, "cfg", None) is not None:
            self.cfg.stop = 1
        with self._lock:
            self.closed = True
            if self.pool:
                self.lib.atrium_scatter_pool_free(self.pool)
                self.pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - at exit, nothing left to free
            pass
