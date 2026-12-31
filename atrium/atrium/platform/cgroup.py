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
"""The start-up's room under the process's memory cgroup limit (TRTLLM_ATRIUM_CGROUP_MARGIN_GIB, default off).

The host arena rules (a host daemon's ``hostd.arena.size_arena``)
read a NUMA node's physical memory:
the page-cache reclaim touches anonymous memory down to the node's watermarks, and an arena takes the node's free
memory less a reserve. A job's memory cgroup can be limited below the node's physical memory (the scheduler's
configured memory of a node less than its MemTotal). Touching and arenas are charged to the cgroup; page cache charged
to it that cannot be reclaimed at that moment then turns what the NUMA rules allow into the cgroup's OOM kill.

With the margin set, the reclaim's touch (``hostmem.reclaim_want``) and an automatic arena are each cut so that the
cgroup keeps at least the margin under its limit, measured when they are planned (cgroup v2 ``memory.max -
memory.current``, the least over the process's cgroup and every ancestor that sets a limit); and the reclaim goes
down to the watermarks whatever the arenas need (``hostmem.reclaim_need``): page cache charged to the job counts
against the arenas' room under the limit, which a NUMA node's free memory does not show. Unset, or with no limit
visible, nothing changes.
"""

import os
from typing import Optional

GiB = 1 << 30
ENV = "TRTLLM_ATRIUM_CGROUP_MARGIN_GIB"


def margin() -> Optional[int]:
    """The margin in bytes, or None (off)."""
    raw = os.environ.get(ENV, "").strip()
    return int(float(raw) * GiB) if raw else None


def headroom(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> Optional[int]:
    """Bytes the process's memory cgroup (v2) can still be charged: the least ``memory.max - memory.current`` over its
    cgroup and every ancestor visible under ``root`` that sets ``memory.max``; None when none does or nothing can be
    read (cgroup v1, no limit)."""
    try:
        with open(proc_cgroup) as f:
            rel = next(line.split("::", 1)[1].strip() for line in f if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    best = None
    path = rel if rel.startswith("/") else "/" + rel
    while True:
        d = os.path.join(root, path.lstrip("/"))
        try:
            with open(os.path.join(d, "memory.max")) as f:
                limit = f.read().strip()
            if limit != "max":
                with open(os.path.join(d, "memory.current")) as f:
                    room = int(limit) - int(f.read().strip())
                best = room if best is None else min(best, room)
        except (OSError, ValueError):
            pass
        if path in ("/", ""):
            return best
        path = os.path.dirname(path)


def room() -> Optional[int]:
    """Bytes the cgroup can still be charged less the margin, or None (the margin off, or no limit visible)."""
    m = margin()
    if m is None:
        return None
    left = headroom()
    return None if left is None else max(0, left - m)


def cap_want(want: int) -> int:
    """The reclaim's touch, at most the cgroup's room less the margin (unchanged when off or no limit is visible)."""
    left = room()
    return int(want) if left is None else int(min(int(want), left))


def cap_arena(gib: float, out: dict) -> float:
    """An automatic arena of ``gib`` GiB, at most the cgroup's room less the margin; a cut is recorded in
    ``out["cgroup_cap_gib"]``."""
    left = room()
    if left is None or gib <= left / GiB:
        return gib
    out["cgroup_cap_gib"] = round(left / GiB, 1)
    return left / GiB
