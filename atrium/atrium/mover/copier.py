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
"""Copy-engine copies of KV blocks between slot stores (own GPU pools, a peer's mapped pools, host segments).

Every address is a unified virtual address this process can reach: own GPU memory, a peer's GPU or host memory
mapped through ``fabric``, or host memory mapped for this GPU. One ``cudaMemcpyBatchAsync`` per call queues all
ranges on the given stream (one ``cudaMemcpyAsync`` per range if the batched call is refused); the copy engines move
the bytes, no SM is used. Nothing here waits: the caller records an event after the call.
"""

import time
from typing import Dict, Sequence

import numpy as np

from .slots import SlotStore, extents

__all__ = ["Copier"]


class Copier:
    """Queues copies on a stream. ``copy_slots`` returns (and keeps in ``last``) the call's ranges, bytes, path and
    wall seconds to plan and to issue (``plan_s``, ``issue_s``)."""

    def __init__(self, batched: bool = True):
        from cuda.bindings import runtime as cudart

        self._rt = cudart
        self.batched = bool(batched) and hasattr(cudart, "cudaMemcpyBatchAsync")
        self.last: Dict[str, float] = {}

    def copy_slots(
        self,
        dst: SlotStore,
        dst_slots: Dict[int, Sequence[int]],
        src: SlotStore,
        src_slots: Dict[int, Sequence[int]],
        stream: int,
    ) -> Dict[str, float]:
        """Queue the copy of blocks ``src_slots[lg][i]`` of ``src`` into ``dst_slots[lg][i]`` of ``dst``."""
        t0 = time.perf_counter()
        da, sa, nb = extents(dst, dst_slots, src, src_slots)
        t1 = time.perf_counter()
        path = self.copy_ranges(da, sa, nb, stream)
        t2 = time.perf_counter()
        self.last = {
            "ranges": int(nb.size),
            "bytes": int(nb.sum()) if nb.size else 0,
            "plan_s": t1 - t0,
            "issue_s": t2 - t1,
            "path": path,
        }
        return self.last

    def copy_ranges(
        self, dsts: np.ndarray, srcs: np.ndarray, sizes: np.ndarray, stream: int
    ) -> str:
        if not sizes.size:
            return "none"
        rt = self._rt
        d, s, n = dsts.tolist(), srcs.tolist(), sizes.tolist()
        if self.batched:
            try:
                attrs = rt.cudaMemcpyAttributes()
                attrs.srcAccessOrder = rt.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
                res = rt.cudaMemcpyBatchAsync(d, s, n, len(n), [attrs], [0], 1, int(stream))
                err = res[0] if isinstance(res, tuple) else res
                if err == rt.cudaError_t.cudaSuccess:
                    return "batched"
            except TypeError:  # bindings with another signature of the batched API
                pass
            self.batched = False  # per-copy from now on
        kind = rt.cudaMemcpyKind.cudaMemcpyDefault
        for di, si, ni in zip(d, s, n):
            err = rt.cudaMemcpyAsync(di, si, ni, kind, int(stream))[0]
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(f"cudaMemcpyAsync {ni} B {si:#x} -> {di:#x} failed: {err}")
        return "per-copy"
