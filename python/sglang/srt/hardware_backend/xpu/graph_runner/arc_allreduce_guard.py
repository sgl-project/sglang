# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Capture-time workaround for oneCCL's arc_ll256_allreduce graph replay bug.

In oneCCL <= 2022.2.0, enabling ``CCL_SYCL_ALLREDUCE_ARC=1`` routes all-reduces
with ``nbytes <= 1 MiB`` to ``arc_ll256_allreduce``, which bakes a host-incremented
sync pattern by value at capture time and alternates between ``buf_count = 2``
IPC scratch buffers (even vs. odd calls per communicator). Because LL256 flag
slots are never cleared, a captured graph replays safely iff for each parity
bucket (even and odd), either the bucket is empty or its largest byte size
appears at least twice (so every LL256 slot up to ``max_bytes`` is overwritten
by >= 2 distinct capture-time patterns on every replay).

Standard homogeneous multi-layer decode graphs already satisfy this invariant
(>= 4 equal-size all-reduces) and incur zero overhead. Vulnerable graphs
(monokernel decode with N=1, 1-layer EAGLE/MTP draft or PP stages with N=2..3,
or mixed-size graphs where one <= 1 MiB all-reduce is larger than all others on
its parity bucket) are padded right before ``capture_end()`` with the minimal
number of dummy all-reduces needed to satisfy the invariant.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

# Maximum tensor byte size routed to oneCCL's arc_ll256_allreduce (1 MiB).
ARC_LL256_MAX_BYTES = 1024 * 1024

# Minimal dummy byte size used solely to advance the 2-buffer parity when the
# next slot lands on an already-safe bucket. Rounded up to 2 bytes for bf16.
_PARITY_STEP_BYTES = 2

# Active per-graph capture state: maps ProcessGroup -> (device, list[nbytes]).
_arc_capture_state: ContextVar[
    Optional[Dict[dist.ProcessGroup, Tuple[torch.device, List[int]]]]
] = ContextVar("_arc_capture_state", default=None)


def is_arc_allreduce_enabled() -> bool:
    return os.environ.get("CCL_SYCL_ALLREDUCE_ARC") == "1"


def record_arc_allreduce(
    group: Optional[dist.ProcessGroup], tensor: torch.Tensor
) -> None:
    """Record a captured XPU all-reduce if an ARC graph capture guard is active."""
    state = _arc_capture_state.get()
    if state is None or group is None or not tensor.is_xpu:
        return
    nbytes = tensor.nbytes
    if nbytes <= 0 or nbytes > ARC_LL256_MAX_BYTES:
        return
    entry = state.get(group)
    if entry is None:
        state[group] = (tensor.device, [nbytes])
    else:
        entry[1].append(nbytes)


def compute_arc_allreduce_pad_sizes(sizes: List[int]) -> List[int]:
    """Return minimal dummy all-reduce byte sizes to append before capture_end().

    Args:
        sizes: Byte sizes of captured ``<= 1 MiB`` all-reduces on one
            communicator, in capture order.

    Returns:
        List of byte sizes (0 to 3 entries) for dummy all-reduces to append so
        that both parity buckets (``seq[0::2]`` and ``seq[1::2]``) are either
        empty or have their maximum byte size appear at least twice.
    """
    if not sizes:
        return []

    def _needed_bytes(bucket: List[int]) -> int:
        if not bucket:
            return 0
        max_b = max(bucket)
        if bucket.count(max_b) >= 2:
            return 0
        return max_b

    seq = list(sizes)
    pads: List[int] = []
    # At most 3 padding calls are ever needed (e.g. N=1 -> [s, step, s, step]).
    for _ in range(4):
        need_even = _needed_bytes(seq[0::2])
        need_odd = _needed_bytes(seq[1::2])
        if need_even == 0 and need_odd == 0:
            break
        next_parity = len(seq) % 2
        need_next = need_even if next_parity == 0 else need_odd
        if need_next > 0:
            pad = need_next
        else:
            # Advance parity to the bucket that still needs padding without
            # exceeding the current bucket's max (if non-empty).
            cur_bucket = seq[0::2] if next_parity == 0 else seq[1::2]
            pad = (
                min(_PARITY_STEP_BYTES, max(cur_bucket))
                if cur_bucket
                else _PARITY_STEP_BYTES
            )
        seq.append(pad)
        pads.append(pad)
    return pads


def _flush_arc_allreduce_padding(
    state: Dict[dist.ProcessGroup, Tuple[torch.device, List[int]]],
) -> None:
    for group, (device, sizes) in state.items():
        pad_sizes = compute_arc_allreduce_pad_sizes(sizes)
        if not pad_sizes:
            continue
        max_elems = (max(pad_sizes) + 1) // 2
        dummy_buf = torch.zeros(max_elems, dtype=torch.bfloat16, device=device)
        for pad_bytes in pad_sizes:
            elems = (pad_bytes + 1) // 2
            dist.all_reduce(dummy_buf[:elems], group=group)


@contextmanager
def arc_allreduce_graph_capture():
    """Context manager to wrap the body of an XPU graph capture.

    Must be entered *inside* ``torch.xpu.graph(...)`` / after
    ``graph.capture_begin()`` and exited *before* ``graph.capture_end()`` so
    any required dummy all-reduces are recorded into the graph.
    """
    if not is_arc_allreduce_enabled():
        yield
        return
    state: Dict[dist.ProcessGroup, Tuple[torch.device, List[int]]] = {}
    token = _arc_capture_state.set(state)
    try:
        yield
    except BaseException:
        _arc_capture_state.reset(token)
        raise
    else:
        # Reset before flushing so dummy all-reduces are not re-recorded.
        _arc_capture_state.reset(token)
        _flush_arc_allreduce_padding(state)
