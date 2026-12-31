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
"""Conversion plans between two layouts of the same compat class, and their execution.

``plan(src, dst)`` maps every row (one head of one token of one role of one layer) of a block from where ``src``
keeps it to every place ``dst`` keeps it (a replicated head is written to each member that holds it, read from the
first), and merges rows that are contiguous on both sides into one segment. The result, a ``Template``, is per block:
``(src store, src offset, dst store, dst offset, bytes)`` rows, a store being (member, pool). ``addresses`` turns a
template and the blocks' slots into absolute (destination, source, bytes) triples for a mover; ``apply`` executes it on
byte arrays (the reference executor of the tests and of the fake data plane).

Whether a plan can run as direct copies (copy engines, NIC descriptors) depends on its segment sizes: a head slice of
one layer and role can be a few KiB (a model with few KV heads under attention TP), far below what copy engines and NICs
need to reach their link rate.
``Template.min_segment`` / ``segments`` give the shape; the caller picks direct copies or a staging buffer plus a
gather on the reading GPU (see ``staged``).
"""

import dataclasses
import hashlib
from typing import List, Tuple

import numpy as np

from .spec import ORDERS, Layout

__all__ = ["Template", "plan", "addresses", "apply", "staged", "logical_digest", "canonical"]


def _rows(layout: Layout):
    """Every row of a block as (logical row id, member, pool, offset, bytes), in each store's byte order.

    Logical row id: rows are numbered layer by layer (in the layout's layer order), then role, head, token. A pool
    holds the roles ``Pool.roles_of`` names of each of its layers, each role's rows ``LayerKV.bytes_of`` long."""
    tpb = layout.tpb
    base, lbase = 0, {}
    for l in layout.layers:
        lbase[l.layer] = base
        base += len(l.roles) * l.heads * tpb
    ids, mem, pool, off, size = [], [], [], [], []
    part_base = 0
    t = np.arange(tpb)[None, :]
    for m, ms in enumerate(layout.members):
        pool_base = 0
        for p, pl in enumerate(ms.pools):
            if pl.order not in ORDERS:
                raise ValueError(f"unknown piece order {pl.order!r}")
            cur = 0
            for lid in pl.layers:
                l = layout.layer(lid)
                h0, h1 = ms.head_range(lid)
                nh = h1 - h0
                h = np.arange(h0, h1)[:, None]
                # each role's pieces follow the previous role's, both orders being role-major within a layer
                pos = (h - h0) * tpb + t if pl.order == "LRHT" else t * nh + (h - h0)  # [head, token]
                for role in pl.roles_of(l):
                    rb = l.bytes_of(role)
                    rid = lbase[lid] + (l.roles.index(role) * l.heads + h) * tpb + t  # [head, token]
                    rid, rpos = np.broadcast_arrays(rid, pos)
                    ids.append(rid.ravel())
                    o = cur + rpos.ravel() * rb
                    if layout.packed:
                        mem.append(np.zeros(o.size, np.int64))
                        pool.append(np.zeros(o.size, np.int64))
                        off.append(part_base + pool_base + o)
                    else:
                        mem.append(np.full(o.size, m, np.int64))
                        pool.append(np.full(o.size, p, np.int64))
                        off.append(o)
                    size.append(np.full(o.size, rb, np.int64))
                    cur += nh * tpb * rb
            pool_base += cur
        part_base += pool_base
    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, np.int64)  # noqa: E731
    return cat(ids).astype(np.int64), cat(mem), cat(pool), cat(off), cat(size), base


@dataclasses.dataclass(frozen=True)
class Template:
    """One block's conversion: segment arrays (all int64, same length)."""

    src_member: np.ndarray
    src_pool: np.ndarray
    src_off: np.ndarray
    dst_member: np.ndarray
    dst_pool: np.ndarray
    dst_off: np.ndarray
    nbytes: np.ndarray

    @property
    def segments(self) -> int:
        return int(self.nbytes.size)

    @property
    def min_segment(self) -> int:
        return int(self.nbytes.min()) if self.nbytes.size else 0

    @property
    def max_segment(self) -> int:
        return int(self.nbytes.max()) if self.nbytes.size else 0

    @property
    def bytes(self) -> int:
        return int(self.nbytes.sum())

    def pairs(self) -> List[Tuple[int, int]]:
        """(src member, dst member) pairs the plan moves bytes between."""
        return sorted(set(zip(self.src_member.tolist(), self.dst_member.tolist())))


def plan(src: Layout, dst: Layout) -> Template:
    """The conversion of one block from ``src`` to ``dst`` (same compat class), segments merged."""
    if src.compat() != dst.compat():
        raise ValueError(f"layouts {src.name!r} and {dst.name!r} hold different contents (compat class)")
    sid, sm, sp, so, ss, n = _rows(src)
    did, dm, dp, do, ds, _ = _rows(dst)
    # source: the first holder of each row
    first = np.full(n, -1, np.int64)
    order = np.argsort(sid, kind="stable")
    sid_sorted = sid[order]
    starts = np.ones(sid_sorted.size, bool)
    starts[1:] = sid_sorted[1:] != sid_sorted[:-1]
    first[sid_sorted[starts]] = order[starts]
    if (first < 0).any():
        raise ValueError(f"layout {src.name!r} misses rows of the block")
    if np.setdiff1d(np.arange(n), did).size:
        raise ValueError(f"layout {dst.name!r} misses rows of the block")
    s = first[did]  # for every destination row, its source row
    seg = np.stack([sm[s], sp[s], dm, dp, so[s], do], 1)
    size = ds
    # merge: sort by (src store, dst store, src offset), join rows contiguous on both sides
    o = np.lexsort((seg[:, 4], seg[:, 3], seg[:, 2], seg[:, 1], seg[:, 0]))
    seg, size = seg[o], size[o]
    if not size.size:
        e = np.empty(0, np.int64)
        return Template(e, e, e, e, e, e, e)
    same = np.all(seg[1:, :4] == seg[:-1, :4], axis=1)
    contig = (seg[1:, 4] == seg[:-1, 4] + size[:-1]) & (seg[1:, 5] == seg[:-1, 5] + size[:-1])
    start = np.concatenate(([True], ~(same & contig)))
    idx = np.flatnonzero(start)
    total = np.add.reduceat(size, idx)
    g = seg[idx]
    return Template(g[:, 0], g[:, 1], g[:, 4], g[:, 2], g[:, 3], g[:, 5], total)


def addresses(t: Template, src_base, src_stride, src_slots, dst_base, dst_stride, dst_slots):
    """Absolute (dst address, src address, bytes) of every segment of every block.

    ``*_base[m][p]`` / ``*_stride[m][p]``: the store's base address and its address step per slot; ``*_slots``: the
    blocks' slot ids, one array for every member (lockstep slots), or {member: array} per member. Blocks are rows of
    the slot arrays, in the same order on both sides."""
    def per_member(slots, m):
        return np.asarray(slots[m] if isinstance(slots, dict) else slots, np.int64)

    da, sa, nb = [], [], []
    for (smem, spool, dmem, dpool) in sorted(set(zip(t.src_member.tolist(), t.src_pool.tolist(),
                                                      t.dst_member.tolist(), t.dst_pool.tolist()))):
        k = (t.src_member == smem) & (t.src_pool == spool) & (t.dst_member == dmem) & (t.dst_pool == dpool)
        ss, ds = per_member(src_slots, smem), per_member(dst_slots, dmem)
        s0 = src_base[smem][spool] + ss * src_stride[smem][spool]
        d0 = dst_base[dmem][dpool] + ds * dst_stride[dmem][dpool]
        sa.append((s0[:, None] + t.src_off[k][None, :]).ravel())
        da.append((d0[:, None] + t.dst_off[k][None, :]).ravel())
        nb.append(np.broadcast_to(t.nbytes[k][None, :], (ss.size, int(k.sum()))).ravel())
    if not nb:
        e = np.empty(0, np.int64)
        return e, e, e
    return np.concatenate(da), np.concatenate(sa), np.concatenate(nb)


def apply(t: Template, src_mem, src_slots, dst_mem, dst_slots) -> None:
    """Reference executor: ``*_mem[(member, pool)]`` is a uint8 array [slots, slot bytes]; copies every block."""
    def per_member(slots, m):
        return np.asarray(slots[m] if isinstance(slots, dict) else slots, np.int64)

    for i in range(t.segments):
        sm, sp, dm, dp = (int(t.src_member[i]), int(t.src_pool[i]), int(t.dst_member[i]), int(t.dst_pool[i]))
        so, do, n = int(t.src_off[i]), int(t.dst_off[i]), int(t.nbytes[i])
        sb, db = per_member(src_slots, sm), per_member(dst_slots, dm)
        dst_mem[(dm, dp)][db, do:do + n] = src_mem[(sm, sp)][sb, so:so + n]


def staged(t: Template, min_direct: int) -> bool:
    """Whether the plan should go through a staging buffer and a gather on the reading GPU: some segment is smaller
    than what the path needs to run at its link rate (``min_direct``, from the device profile)."""
    return t.min_segment < int(min_direct)


def canonical(layout: Layout) -> Layout:
    """The compat class's reference layout: one member, every head, one pool, LRHT."""
    from .spec import full_layout

    return full_layout(layout.layers, layout.tpb, name="canonical")


def logical_digest(layout: Layout, mem, slots, member_slots=None) -> List[int]:
    """Per block, a digest of its logical bytes, the same in every layout of the compat class: the block converted to
    the canonical layout, hashed. ``mem`` / ``slots`` as in ``apply``."""
    can = canonical(layout)
    t = plan(layout, can)
    slots_arr = np.asarray(slots if not isinstance(slots, dict) else next(iter(slots.values())), np.int64)
    n = slots_arr.size
    out_mem = {(0, 0): np.zeros((n, can.slot_bytes(0, 0)), np.uint8)}
    apply(t, mem, slots, out_mem, np.arange(n))
    return [int.from_bytes(hashlib.blake2b(out_mem[(0, 0)][i].tobytes(), digest_size=8).digest(), "little")
            for i in range(n)]
