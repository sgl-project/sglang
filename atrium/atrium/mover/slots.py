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
"""Memory laid out in slots, engine-independent: what a mover copies between.

A ``SlotStore`` is memory laid out like an engine's KV pools: per layer group, one or more pools, slot ``s`` of a pool
being the ``slot_bytes`` bytes at ``base + s * slot_bytes``; a block occupies the same slot id in every pool of its
group, so moving a block is one range per pool. It describes an engine's GPU pools, a peer's pools mapped into this
process, or a host segment carved the same way (``host_like``). ``extents`` turns two slot lists into (destination
address, source address, bytes) triples, merging runs of slots that are consecutive on both sides into one range.

A unified host arena (``host_like(..., unified=chunk_bytes)``) holds every layer group in one byte range: block
``s`` of group ``lg`` starts at ``s * page_bytes[lg]``, its pools one after the other inside the block. Its store's
``stride[lg]`` is that block size (the address step between consecutive slot ids); a pool whose stride is not its slot
size is not contiguous across slots, so its runs are not merged.
"""

import dataclasses
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["BAD_SLOT", "SlotStore", "extents", "merge_runs"]

#: a block that holds no page
BAD_SLOT = -1


@dataclasses.dataclass(frozen=True)
class SlotStore:
    """Memory laid out in slots per layer group: ``groups[lg]`` is ``(base, slot_bytes)`` per pool, in pool order."""

    kind: str  # "gpu" (own pools), "peer" (a peer's GPU pools mapped here), "host"
    device: int
    groups: Dict[int, Tuple[Tuple[int, int], ...]]
    num_slots: Dict[int, int]
    owner: str = ""
    #: bytes between consecutive slot ids of a group (absent: each pool's slot_bytes, the pools laid out one after the
    #: other); a unified host arena's groups step by their whole block
    stride: Dict[int, int] = dataclasses.field(default_factory=dict)

    def step(self, lg: int, slot_bytes: int) -> int:
        """Address step between consecutive slot ids of a pool of group lg."""
        return self.stride.get(lg, slot_bytes)

    @staticmethod
    def host_like(
        layout, base: int, num_slots: Dict[int, int], owner: str = "", kind: str = "host", unified: int = 0
    ) -> Tuple["SlotStore", int]:
        """A host (or any flat) segment from ``base`` carved like ``layout`` (anything with ``groups``, each with
        ``layer_group_id`` and ``pools`` of ``slot_bytes``): per group, per pool, ``num_slots[lg]`` slots one after the
        other. ``unified`` (chunk bytes): one byte range for all groups instead, block ``s`` of a group at
        ``base + s * page_bytes`` with its pools inside it (``num_slots[lg]`` blocks of each group overlap: the
        allocator gives each chunk of ``unified`` bytes to one group at a time). Returns (store, bytes used)."""
        if unified:
            groups, stride, used = {}, {}, 0
            for g in layout.groups:
                lg = g.layer_group_id
                off, pools = 0, []
                for p in g.pools:
                    pools.append((int(base) + off, p.slot_bytes))
                    off += p.slot_bytes
                if off and int(unified) % off:
                    raise ValueError(f"layer group {lg}: {off}-byte blocks do not tile {unified}-byte chunks")
                groups[lg], stride[lg] = tuple(pools), off
                used = max(used, off * int(num_slots.get(lg, 0)))
            return SlotStore(kind, 0, groups, {lg: int(n) for lg, n in num_slots.items()}, owner, stride), used
        groups, off = {}, 0
        for g in layout.groups:
            n = int(num_slots.get(g.layer_group_id, 0))
            pools = []
            for p in g.pools:
                pools.append((int(base) + off, p.slot_bytes))
                off += p.slot_bytes * n
            groups[g.layer_group_id] = tuple(pools)
        return SlotStore(kind, 0, groups, {lg: int(n) for lg, n in num_slots.items()}, owner), off


def merge_runs(dst: Sequence[int], src: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of blocks whose slots are consecutive on both sides, in the same direction.

    Returns (first destination slot, first source slot, length) per run, the first slot being the lowest of the run,
    so each run is one byte range per pool on both sides. KVCM v2 hands out slots in descending order, so a fresh
    chain is mostly descending runs.
    """
    d = np.asarray(dst, np.int64)
    s = np.asarray(src, np.int64)
    if d.size != s.size:
        raise ValueError(f"slot lists differ in length: {d.size} and {s.size}")
    if not d.size:
        empty = np.empty(0, np.int64)
        return empty, empty, empty
    dd, ds = np.diff(d), np.diff(s)
    joined = (dd == ds) & (np.abs(dd) == 1)
    if joined.size > 1:
        # A change of direction starts a new run.
        joined[1:] &= ~(joined[:-1] & (dd[1:] != dd[:-1]))
    starts = np.concatenate(([0], np.flatnonzero(~joined) + 1))
    ends = np.concatenate((starts[1:], [d.size])) - 1
    lengths = ends - starts + 1
    return np.minimum(d[starts], d[ends]), np.minimum(s[starts], s[ends]), lengths


def extents(
    dst: SlotStore,
    dst_slots: Dict[int, Sequence[int]],
    src: SlotStore,
    src_slots: Dict[int, Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(destination address, source address, bytes) of every range that copies blocks ``src_slots[lg][i]`` of
    ``src`` into ``dst_slots[lg][i]`` of ``dst``, for every layer group named. Slots must be valid (no ``BAD_SLOT``)."""
    da: List[np.ndarray] = []
    sa: List[np.ndarray] = []
    nb: List[np.ndarray] = []
    for lg, ds in dst_slots.items():
        ss = src_slots[lg]
        d0, s0, n = merge_runs(ds, ss)
        if not n.size:
            continue
        if (d0 < 0).any() or (s0 < 0).any():
            raise ValueError(f"layer group {lg}: a slot is BAD_SLOT")
        dpools, spools = dst.groups[lg], src.groups[lg]
        if len(dpools) != len(spools):
            raise ValueError(
                f"layer group {lg}: {len(dpools)} pools here, {len(spools)} at the source"
            )
        if dpools and lg not in dst.stride and lg not in src.stride:
            db, sb = np.array(dpools, np.int64), np.array(spools, np.int64)  # rows of (base, slot bytes)
            if (db[:, 1] == sb[:, 1]).all():
                # no stride on either side: one broadcast per array instead of three numpy calls per pool (a pool per
                # layer and buffer is common), with the same rows in the same order as the loop below
                da.append((db[:, :1] + db[:, 1:] * d0).ravel())
                sa.append((sb[:, :1] + sb[:, 1:] * s0).ravel())
                nb.append((db[:, 1:] * n).ravel())
                continue
        for (dbase, dsb), (sbase, ssb) in zip(dpools, spools):
            if dsb != ssb:
                raise ValueError(f"layer group {lg}: slot bytes {dsb} here, {ssb} at the source")
            dst_step, src_step = dst.step(lg, dsb), src.step(lg, ssb)
            if dst_step == dsb and src_step == ssb:
                da.append(dbase + dsb * d0)
                sa.append(sbase + ssb * s0)
                nb.append(dsb * n)
                continue
            # a side whose consecutive slots are not adjacent (unified arena, several pools): one range per block
            dsl, ssl = np.asarray(ds, np.int64), np.asarray(ss, np.int64)
            da.append(dbase + dst_step * dsl)
            sa.append(sbase + src_step * ssl)
            nb.append(np.full(dsl.size, dsb, np.int64))
    if not nb:
        empty = np.empty(0, np.int64)
        return empty, empty, empty
    return np.concatenate(da), np.concatenate(sa), np.concatenate(nb)
