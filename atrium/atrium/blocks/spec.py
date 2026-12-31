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
"""How the members of one location hold one logical KV block of one lifecycle (layer group).

The logical block of a lifecycle is the tensor ``kv[layer][role][head][token][row]`` over the lifecycle's layers, where
a row is one head's vector of one token (``row_bytes`` = head_dim x dtype bytes; a role may override it, e.g. a value
head dim that differs from the key's) and roles are K and V (one role for an attention kind without heads, e.g. MLA's
latent vector: one "head"). Logical bytes = every head of every layer.

A **member** is one process of the location (a GPU rank of an attention-DP server: one member holding every head; a
TP / TEP instance: one member per rank, each holding a range of heads). A member stores its part of a block in one or
more **pools** (an engine slot is one range per pool: ``base + slot * slot_bytes``). A pool holds some layers and,
of each, every role or the roles it names (an engine that keeps K and V of a layer as two tensors: one pool per layer
and role, named by its ``key``). Inside a pool the pieces follow the engine's axis order:

- ``"LRHT"``: layer, role, head, token (TensorRT-LLM KVCM v2 with HND buffers: ``[L0.K][L0.V][L1.K]...``, each buffer
  ``[head][token][row]``) -- a head's 32 tokens are one contiguous piece;
- ``"LRTH"``: layer, role, token, head (token-major NHD buffers, e.g. vLLM's default): a token's heads are contiguous.

A **layout** is the tuple of its members' specs; two layouts of the same **compat class** (same layers, roles, heads,
row bytes, tokens per block) hold the same logical bytes and are converted into each other by a pure byte permutation
(``atrium.blocks.plan``). Layouts that differ beyond that hold different contents (another dtype, another head dim) and
are separate lifecycles to the directory. The compat class is the shape only, not the element encoding (two 8-bit float
formats have equal row bytes): that two locations hold the same contents is their fingerprints' to say, and a conversion
between two locations runs only when those are equal. ``Layout.validate`` says whether a layout holds whole blocks:
every head of every role of every layer at least once, members' head ranges of a layer identical or disjoint, and each
(layer, role) of a member in exactly one of its pools.
"""

import dataclasses
import hashlib
import json
import math
from typing import List, Optional, Sequence, Tuple

__all__ = ["LayerKV", "MemberSpec", "Layout", "Pool", "ORDERS", "heads_of", "tp_layout", "full_layout", "packed"]

#: the piece orders inside a pool
ORDERS = ("LRHT", "LRTH")


@dataclasses.dataclass(frozen=True)
class LayerKV:
    """One layer of a lifecycle: its global id, KV heads (logical), bytes per head row and roles. ``role_bytes``:
    (role, bytes) pairs for the roles whose rows are not ``row_bytes`` long."""

    layer: int
    heads: int
    row_bytes: int
    roles: Tuple[str, ...] = ("K", "V")
    role_bytes: Tuple[Tuple[str, int], ...] = ()

    def bytes_of(self, role: str) -> int:
        """Bytes of one row (one head, one token) of ``role``."""
        for r, b in self.role_bytes:
            if r == role:
                return b
        return self.row_bytes

    @property
    def head_token_bytes(self) -> int:
        """Bytes of one head of one token over every role."""
        return sum(self.bytes_of(r) for r in self.roles)


@dataclasses.dataclass(frozen=True)
class Pool:
    """One engine pool of a member: the layers it holds (global ids), its piece order, the roles it holds of them
    (empty: every role of each) and the name the adapter binds its memory to it by (``key``, optional)."""

    layers: Tuple[int, ...]
    order: str = "LRHT"
    roles: Tuple[str, ...] = ()
    key: str = ""

    def roles_of(self, layer: LayerKV) -> Tuple[str, ...]:
        """The roles of ``layer`` this pool holds, in the layer's role order."""
        return tuple(r for r in layer.roles if not self.roles or r in self.roles)


@dataclasses.dataclass(frozen=True)
class MemberSpec:
    """One member: per layer the logical heads it holds ([h0, h1)), its pools."""

    heads: Tuple[Tuple[int, int, int], ...]  # (layer, h0, h1)
    pools: Tuple[Pool, ...]

    def head_range(self, layer: int) -> Tuple[int, int]:
        for l, h0, h1 in self.heads:
            if l == layer:
                return h0, h1
        raise KeyError(layer)


@dataclasses.dataclass(frozen=True)
class Layout:
    """A location's physical layout of one lifecycle: its members, the logical layers, tokens per block."""

    tpb: int
    layers: Tuple[LayerKV, ...]
    members: Tuple[MemberSpec, ...]
    name: str = ""
    #: the members' parts are packed one after the other in one slot of one store (see ``packed``)
    packed: bool = False

    # ------------------------------------------------------------------ derived sizes
    def layer(self, lid: int) -> LayerKV:
        for l in self.layers:
            if l.layer == lid:
                return l
        raise KeyError(lid)

    @property
    def logical_bytes(self) -> int:
        """Bytes of one block, every head of every layer, once."""
        return sum(l.heads * self.tpb * l.head_token_bytes for l in self.layers)

    def pool_bytes(self, member: int, pool: int) -> int:
        """Bytes of one block in one pool of one member (the engine's slot size of that pool)."""
        m = self.members[member]
        pl = m.pools[pool]
        total = 0
        for lid in pl.layers:
            l = self.layer(lid)
            h0, h1 = m.head_range(lid)
            total += (h1 - h0) * self.tpb * sum(l.bytes_of(r) for r in pl.roles_of(l))
        return total

    def member_bytes(self, member: int) -> int:
        return sum(self.pool_bytes(member, p) for p in range(len(self.members[member].pools)))

    @property
    def stored_bytes(self) -> int:
        """Bytes the location stores per block (> logical_bytes when heads are replicated on several members)."""
        return sum(self.member_bytes(m) for m in range(len(self.members)))

    # ------------------------------------------------------------------ identity
    def compat(self) -> str:
        """Equal for layouts that hold the same logical bytes (convertible by a byte permutation)."""
        doc = [self.tpb, [[l.layer, l.heads, l.row_bytes, list(l.roles)]
                          + ([[[r, l.bytes_of(r)] for r in l.roles]] if any(l.bytes_of(r) != l.row_bytes
                                                                            for r in l.roles) else [])
                          for l in self.layers]]
        return hashlib.blake2b(json.dumps(doc).encode(), digest_size=8).hexdigest()

    @property
    def stores(self) -> List[Tuple[int, int]]:
        """(member, pool) of every store a block occupies: one per pool per member, or one when packed."""
        if self.packed:
            return [(0, 0)]
        return [(m, p) for m in range(len(self.members)) for p in range(len(self.members[m].pools))]

    def slot_bytes(self, member: int, pool: int) -> int:
        """Bytes of one block in a store (the engine's slot size of that pool, or the whole block when packed)."""
        return self.stored_bytes if self.packed else self.pool_bytes(member, pool)

    # ------------------------------------------------------------------ validity
    def validate(self, kv_logical: Optional[int] = None) -> "Layout":
        """This layout if it holds whole blocks (and ``kv_logical`` bytes of one, when given); ValueError otherwise.

        Whole blocks: every head of every role of every layer is held by some member; for each layer any two
        members' head ranges are identical (a replicated head) or disjoint; within a member every (layer, role) of
        the layers it holds heads of is in exactly one pool; pool keys are unique within a member."""
        def bad(why: str):
            raise ValueError(f"layout {self.name!r}: {why}")

        if self.tpb <= 0 or not self.layers or not self.members:
            bad("needs tokens per block, layers and members")
        by_id = {l.layer: l for l in self.layers}
        if len(by_id) != len(self.layers):
            bad("a layer is listed twice")
        for l in self.layers:
            over = [r for r, _ in l.role_bytes]
            if (l.heads <= 0 or not l.roles or len(set(l.roles)) != len(l.roles) or len(set(over)) != len(over)
                    or not set(over) <= set(l.roles) or min(l.bytes_of(r) for r in l.roles) <= 0):
                bad(f"layer {l.layer} needs heads, distinct roles and positive row bytes of each")
        held = {lid: set() for lid in by_id}  # the members' head ranges of each layer
        for i, m in enumerate(self.members):
            mine = {}
            if not m.heads:
                bad(f"member {i} holds no heads")
            for lid, h0, h1 in m.heads:
                if lid not in by_id or lid in mine or not 0 <= h0 < h1 <= by_id[lid].heads:
                    bad(f"member {i}: heads {[lid, h0, h1]} are not one range of a layer of the layout")
                mine[lid] = (h0, h1)
            seen, keys = set(), set()
            for p in m.pools:
                if p.order not in ORDERS or not p.layers:
                    bad(f"member {i}: a pool needs layers and a piece order of {ORDERS}")
                if p.key and p.key in keys:
                    bad(f"member {i}: two pools are named {p.key!r}")
                keys.add(p.key)
                for lid in p.layers:
                    if lid not in mine:
                        bad(f"member {i}: a pool holds layer {lid}, of which the member holds no heads")
                    rs = p.roles_of(by_id[lid])
                    if not rs or any((lid, r) in seen for r in rs):
                        bad(f"member {i}: layer {lid} roles {list(rs)} are in no pool or in two")
                    seen.update((lid, r) for r in rs)
                if not set(p.roles) <= {r for lid in p.layers for r in by_id[lid].roles}:
                    bad(f"member {i}: a pool names roles {list(p.roles)} its layers do not have")
            lost = sorted((lid, r) for lid in mine for r in by_id[lid].roles if (lid, r) not in seen)
            if lost:
                bad(f"member {i}: no pool holds {lost}")
            for lid, rg in mine.items():
                held[lid].add(rg)
        for lid, rgs in held.items():
            end = 0
            for h0, h1 in sorted(rgs):
                if h0 != end:
                    bad(f"layer {lid}: heads [{min(h0, end)}, {max(h0, end)}) are "
                        + ("held by members whose ranges partly overlap" if h0 < end else "held by no member"))
                end = h1
            if end != by_id[lid].heads:
                bad(f"layer {lid}: heads [{end}, {by_id[lid].heads}) are held by no member")
        if kv_logical is not None and self.logical_bytes != int(kv_logical):
            bad(f"{self.logical_bytes} logical bytes per block, the engine declares {int(kv_logical)}")
        return self

    # ------------------------------------------------------------------ wire form
    def to_doc(self) -> dict:
        """A JSON / msgpack-able description (``from_doc`` reads it back). The optional fields (a layer's
        ``role_bytes``; a pool's ``roles`` and ``key``) are written only when set."""
        return {"tpb": int(self.tpb), "name": self.name, "packed": bool(self.packed),
                "layers": [[int(l.layer), int(l.heads), int(l.row_bytes), list(l.roles)]
                           + ([[[r, int(b)] for r, b in l.role_bytes]] if l.role_bytes else [])
                           for l in self.layers],
                "members": [{"heads": [[int(x) for x in h] for h in m.heads],
                             "pools": [[[int(x) for x in p.layers], p.order]
                                       + ([list(p.roles)] if p.roles or p.key else []) + ([p.key] if p.key else [])
                                       for p in m.pools]} for m in self.members]}

    @staticmethod
    def from_doc(doc: dict) -> "Layout":
        layers = tuple(LayerKV(int(l[0]), int(l[1]), int(l[2]), tuple(str(r) for r in l[3]),
                               tuple((str(r), int(b)) for r, b in l[4]) if len(l) > 4 else ())
                       for l in doc["layers"])
        members = tuple(MemberSpec(tuple(tuple(int(x) for x in h) for h in m["heads"]),
                                   tuple(Pool(tuple(int(x) for x in p[0]), str(p[1]),
                                              tuple(str(r) for r in p[2]) if len(p) > 2 else (),
                                              str(p[3]) if len(p) > 3 else "") for p in m["pools"]))
                        for m in doc["members"])
        return Layout(int(doc["tpb"]), layers, members, str(doc.get("name", "")), bool(doc.get("packed", False)))


def heads_of(heads: int, member: int, members: int) -> Tuple[int, int]:
    """The heads rank `member` of `members` attention-TP ranks holds: ceil(heads / members) each (TensorRT-LLM's
    per-rank KV head count), consecutive; with fewer heads than ranks, consecutive ranks share a head."""
    if members <= heads:
        per = math.ceil(heads / members)
        h0 = member * per
        return h0, min(heads, h0 + per)
    share = members // heads  # ranks per head (TensorRT-LLM requires members % heads == 0 here)
    h = member // share
    return h, h + 1


def full_layout(layers: Sequence[LayerKV], tpb: int, pools: Optional[Sequence[Sequence[int]]] = None,
                order: str = "LRHT", name: str = "") -> Layout:
    """One member holding every head (attention DP). `pools`: layer ids per pool (default: one pool)."""
    return tp_layout(layers, tpb, 1, pools, order, name)


def tp_layout(layers: Sequence[LayerKV], tpb: int, members: int, pools: Optional[Sequence[Sequence[int]]] = None,
              order: str = "LRHT", name: str = "") -> Layout:
    """`members` attention-TP ranks, rank m holding ``heads_of(l.heads, m, members)`` of every layer; every member
    has the same pools (layer ids per pool, default one pool with every layer)."""
    layers = tuple(layers)
    pl = tuple(Pool(tuple(p), order) for p in (pools or [[l.layer for l in layers]]))
    mem = []
    for m in range(members):
        heads = tuple((l.layer, *heads_of(l.heads, m, members)) for l in layers)
        mem.append(MemberSpec(heads, pl))
    return Layout(int(tpb), layers, tuple(mem), name or (f"tp{members}" if members > 1 else "full"))


def packed(layout: Layout, name: str = "") -> Layout:
    """The members' parts of a block one after the other in ONE slot (a host copy kept in the writer's order): member
    m's pools, in pool order, right after member m - 1's. Same logical bytes, same piece order inside each part; one
    slot of ``stored_bytes``. Read by ``atrium.blocks.plan`` as one member with one pool."""
    return dataclasses.replace(layout, packed=True, name=name or f"{layout.name}-packed")
