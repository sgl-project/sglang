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
"""Engine facts: what a participant declares about its engine or its node in its hello (``capabilities``: the
protocol's CAP_* names; ``kv_bufs``), and what the service does with them.

A fact a hello does not declare takes its default, which is the behaviour of a participant that declares none of them:
then nothing here changes a message. The questions a plan asks its gen ranks before it is
answered are here too: local reclaim's unoffer, and the pins of running requests' pages (CAP_RETRACTS).

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from typing import Optional

import numpy as np

from atrium.blocks.spec import Layout
from atrium.core.config import READVICE
from atrium.metrics import schema as MS
from atrium.service import protocol as P
from atrium.service.records import _core

#: how long a landed read of a running request's pages is kept for a lost report of those pages that comes after it
#: (retract_during_read_after_landed: the gen's report follows its own free by its pool thread's round)
RECENT_READ_S = 10.0
#: a pin not answered by then is answered not ok (read_pins_timeout: a gen whose pool thread is stuck, or that does
#: not read ORDERS pin) and its plan computes; the prefill rank has given that plan up by then (its admit time-out,
#: ATRIUM_SGL_ADMIT_TIMEOUT_S, 2 s by default)
PIN_WAIT_S = 2.0

#: what each core switch made for another engine (core/config.py ENGINE_SWITCHES says it in words) needs, checked at
#: the build: a switch on whose needs do not hold stays idle (turned off, the build says why), as an adapter's switch
#: does where its capabilities do not hold. Each need: ("fact", role, CAP_*): a participant of
#: that role declares the fact; ("policy" | "path", field, value): a setting has that value; (): nothing else
ENGINE_NEEDS = {
    "lost_main_handover": (("fact", "gen", P.CAP_RETRACTS),),
    "load_moving_source": (("path", "gen_read_via_nic", True),),
    "move_leased": (("fact", "ctx", P.CAP_PLAN_REPLACE),),
    "void_pinned_s": (("fact", "ctx", P.CAP_PLAN_VOID_ACK),),
    "lease_at_read": (("fact", "ctx", P.CAP_ADMIT_AT_READ),),
    "lease_at_pick": (("fact", "ctx", P.CAP_ADMIT_AT_PICK),),
    READVICE: (("policy", "lease_at_pick", True), ("fact", "ctx", P.CAP_ADMIT_AT_PICK)),
    "read_at_pick": (("policy", "lease_at_pick", True), ("fact", "ctx", P.CAP_SLOT_GENS), ("fact", "gen", P.CAP_SLOT_GENS)),
    "transfer_holds": (("policy", "read_at_pick", True),), "secondary_held": (("policy", "copies", True),),
    "lead_pick_reads": (("policy", "transfer_holds", True), ("policy", "read_at_pick", True)),
    "hold_read_plan": (("policy", "transfer_holds", True), ("policy", "readvice", True)),
    "evict_hint": (("policy", "kind", "lru"),), "evict_value": (("policy", "kind", "lru"),), "evict_global": (),
    "evict_session": (("policy", "kind", "lru"),), "evict_session_cost": (("policy", "evict_session", True),),
    "one_pool": (("policy", "evict_global", True), ("policy", "kind", "lru")), "gen_demote_targets": (),
    "one_pool_lru": (("policy", "one_pool", True),), "tier_sid_words": (("policy", "read_at_pick", True),),
    "flip_at_finish": (("policy", "copies", True), ("policy", "gen_finish", "stay")),
    "flip_anywhere": (("policy", "copies", True),),
    "ctx_private_copies": (("fact", "ctx", P.CAP_PRIVATE_COPIES),),
}


def _lg_shape(p) -> dict:
    """A GPU participant's layer groups as {id: (tokens per block, window)}: alike on every GPU of a deployment."""
    return {int(g["lg"]): (int(g.get("tpb", 0)), g.get("window")) for g in p.groups}


class Refusal(ValueError):
    """What participants declare does not fit together, which no single hello shows: the build refuses the deployment
    (every participant is told REFUSED, with the reason, and the directory is not built)."""


class EngineFacts:
    """The service's decisions on what participants declare."""

    def _refuse(self, p) -> Optional[str]:
        """Why participant p cannot join this pool (None: it can). Its fingerprint differs from a whole-head worker's
        (an attention-TP member holds head slices, checked against the whole block when the directory is built; a host
        daemon has no KV layout), or its KV buffers do not fit the others' (``kv_bufs``, compared by key: a key's bytes
        per page differ, a buffer of a ctx is missing on a gen, which the ctx reads its loads from, or two members of
        one group hold the same buffer), or a ctx declares private_copies otherwise than the ctx ranks known. Where an
        instance member's whole-instance layout documents name a key (_key_docs), the key is compared by its whole
        block's bytes, and members of one group may share it as head slices (_doc_misfit). Its layer groups (id, tokens
        per block, window) differ from another GPU participant's, instance members included: refused here, before its
        WELCOME, as a build refusal comes after every WELCOME and so cannot fail a worker at boot."""
        if (p.role != P.HOSTD and not p.declares(P.CAP_HOST_MIRROR)
                and any(ar.owner.role == P.HOSTD and ar.mirror for ar in self.arenas)):
            return f"{P.CAP_HOST_MIRROR}: {p.name} must honour the already mirrored host daemon arenas"
        if self.parts and not p.instance and p.role != P.HOSTD:
            ref = next((q for q in self.parts.values() if not q.instance and q.role != P.HOSTD), None)
            if ref is not None and p.fingerprint != ref.fingerprint:
                return f"KV layout {p.fingerprint} differs from {ref.name}'s {ref.fingerprint}"
        ref = next((q for q in self.parts.values() if q.role != P.HOSTD and q.name != p.name), None)
        if p.role != P.HOSTD and ref is not None and _lg_shape(p) != _lg_shape(ref):
            return (f"layer groups {{id: (tokens per block, window)}} {_lg_shape(p)} differ from {ref.name}'s "
                    f"{_lg_shape(ref)}")
        if p.role == "ctx":
            # the directory keeps the ctx GPUs' copies one way (the core's ctx_private_copies, the ctx role's demotion
            # targets): every ctx declares private_copies and ctx_tier alike, or a plan would pick moves the service
            # must refuse
            ref = next((q for q in self.parts.values() if q.role == "ctx" and q.name != p.name), None)
            mine = (self._private_ctx(p), self._tier_ctx(p))
            theirs = ref and (self._private_ctx(ref), self._tier_ctx(ref))
            if ref is not None and mine != theirs:
                return (f"{P.CAP_PRIVATE_COPIES}, {P.CAP_CTX_TIER}: {p.name} declares {mine}, {ref.name} {theirs}; "
                        "every ctx of a deployment declares them alike")
        why = self._refuse_facts(p)
        if why or not p.kv_bufs:
            return why or self._refuse_whole_block(p)
        mine = self._key_docs(p)
        for q in self.parts.values():
            if q.name == p.name or not q.kv_bufs:
                continue
            theirs = self._key_docs(q)
            same = p.instance and q.instance and p.instance.get("name") == q.instance.get("name")
            shared = sorted(p.kv_bufs.keys() & q.kv_bufs.keys())
            for key in shared:
                if key in mine or key in theirs:
                    why = self._doc_misfit(p, q, key, mine.get(key), theirs.get(key), same)
                    if why:
                        return why
                elif p.kv_bufs[key] != q.kv_bufs[key]:
                    return f"KV buffer {key}: {p.kv_bufs[key]} bytes per page, {q.kv_bufs[key]} at {q.name}"
            if same and [k for k in shared if not (k in mine and k in theirs)]:
                return (f"KV buffers {sorted(p.kv_bufs.keys() & q.kv_bufs.keys())[:3]} are also held by {q.name}, "
                        f"another member of group {p.instance['name']} (each holds its own part of a block)")
            if {p.role, q.role} == {"ctx", "gen"}:
                ctx, gen = (p, q) if p.role == "ctx" else (q, p)
                missing = sorted(ctx.kv_bufs.keys() - gen.kv_bufs.keys())
                if missing:
                    return f"KV buffers {missing[:3]} of ctx {ctx.name} are not on gen {gen.name}"
        return self._refuse_whole_block(p)

    @staticmethod
    def _key_docs(p) -> dict:
        """{key: (Layout, member, pool index)}: the KV buffers an instance member's hello ``layout`` documents (the
        whole instance's, the same on every member) name among its own member's pools; {} for anyone else."""
        if not p.instance or not p.layout:
            return {}
        m, out = int(p.instance["member"]), {}
        for doc in p.layout.values():
            lay = Layout.from_doc(doc)
            for i, pool in enumerate(lay.members[m].pools):
                if pool.key:
                    out[pool.key] = (lay, m, i)
        return out

    @staticmethod
    def _key_logical(ent) -> int:
        """A documented key's bytes per page over the whole block (every head of its pool's layers and roles)."""
        lay, m, i = ent
        pool = lay.members[m].pools[i]
        return sum(lay.layer(l).heads * lay.tpb * sum(lay.layer(l).bytes_of(r) for r in pool.roles_of(lay.layer(l)))
                   for l in pool.layers)

    def _doc_misfit(self, p, q, key, a, b, same) -> Optional[str]:
        """Why participants p and q cannot both hold KV buffer ``key`` (None: they can), where a member's layout
        documents name it (``a``: p's (Layout, member, pool), ``b``: q's; None: not documented, its bytes are the whole
        block's). A documented member's bytes per page are its document's part; the two sides' whole-block bytes are
        equal; two members of one group hold the key's layers in head ranges that are identical (replicas) or
        disjoint, never partly overlapping."""
        for r, ent in ((p, a), (q, b)):
            if ent is not None and r.kv_bufs[key] != ent[0].pool_bytes(ent[1], ent[2]):
                return (f"KV buffer {key}: {r.kv_bufs[key]} bytes per page at {r.name}, its layout's part of member "
                        f"{ent[1]} is {ent[0].pool_bytes(ent[1], ent[2])}")
        wa = self._key_logical(a) if a is not None else p.kv_bufs[key]
        wb = self._key_logical(b) if b is not None else q.kv_bufs[key]
        if wa != wb:
            return f"KV buffer {key}: {wa} bytes per whole block at {p.name}, {wb} at {q.name}"
        if same and a is not None and b is not None:
            pa, pb = a[0].members[a[1]].pools[a[2]], b[0].members[b[1]].pools[b[2]]
            for lid in sorted(set(pa.layers) & set(pb.layers)):
                (h0, h1), (g0, g1) = a[0].members[a[1]].head_range(lid), b[0].members[b[1]].head_range(lid)
                if (h0, h1) != (g0, g1) and h0 < g1 and g0 < h1:
                    return (f"KV buffer {key}: {p.name} holds heads [{h0}, {h1}) of layer {lid}, {q.name} "
                            f"[{g0}, {g1}): members of group {p.instance['name']} whose ranges partly overlap (each "
                            "pair identical or disjoint)")
        return None

    def _refuse_whole_block(self, p) -> Optional[str]:
        """A ctx group's whole block (its members' ``kv_logical``) is a whole-head worker's page (its groups' page
        bytes): a member and a worker that disagree are refused at the hello, not only when the directory is built
        (a decode rank with KV buffers the stages do not hold, a draft pool on decode only, say). Gen instances keep
        their check at the build."""

        def block(q):
            if q.instance and q.role == "ctx":
                return dict(q.kv_logical), True
            if not q.instance and q.role != P.HOSTD and q.groups:
                return {int(g["lg"]): int(g["page_bytes"]) for g in q.groups}, False
            return {}, False

        mine, member = block(p)
        if not mine:
            return None
        for q in self.parts.values():
            theirs, other = block(q)
            if q.name != p.name and theirs and member != other and theirs != mine:
                group, worker = (p, q) if member else (q, p)
                return (f"ctx group {group.instance['name']}'s whole block {group.kv_logical} (bytes per page by layer "
                        f"group) is not {worker.name}'s page {block(worker)[0]}: a worker holds KV buffers the "
                        f"group's members do not, or the other way round")
        return None

    def _refuse_facts(self, p) -> Optional[str]:
        """Why participant p's declared facts do not fit (None: they do), as far as its own hello and the participants
        known show it: a ctx group's member says how it splits a block (CAP_SLICES, the same as the group's members
        known) and carries no host arena (its part of a block is no whole block); an arena by KV buffer needs no window
        layer group, unless its buffers are grouped (_refuse_grouped); a long queue declares how long a request may wait
        (seconds)."""
        if p.instance and p.role == "ctx":
            name, split = p.instance.get("name"), p.declares(P.CAP_SLICES)
            if split not in P.CTX_GROUP_SLICES:
                return (f"ctx group {name}: {p.name} declares {P.CAP_SLICES} {split!r}; every member of a ctx group "
                        f"declares one of {list(P.CTX_GROUP_SLICES)}")
            other = next((q for q in self.parts.values() if q.instance and q.name != p.name and q.role == "ctx"
                          and q.instance.get("name") == name and q.declares(P.CAP_SLICES) != split), None)
            if other is not None:
                return (f"ctx group {name}: {p.name} declares {P.CAP_SLICES} {split!r}, {other.name} "
                        f"{other.declares(P.CAP_SLICES)!r}: its members declare the same")
            if p.arena and split != P.SLICES_HEADS:  # (a heads group's arenas are its host domain, a gang)
                return f"ctx group {name}: {p.name} has a host arena (its part of each block): not served"
        if p.declares(P.CAP_GROUPED_REGIONS):
            why = self._refuse_grouped(p)
            if why:
                return why
        elif p.declares(P.CAP_ARENA_REGIONS) and any(g.get("window") is not None for g in p.groups):
            return f"{P.CAP_ARENA_REGIONS} with a window layer group: not served (one full-attention layer group)"
        q = p.declares(P.CAP_LONG_QUEUES)
        if q is not None and q is not False and (isinstance(q, bool) or not isinstance(q, (int, float)) or q <= 0):
            return f"{P.CAP_LONG_QUEUES} {q!r}: the longest a request may wait in its engine's queue, in seconds (> 0)"
        if p.declares(P.CAP_CLOSE_ASYNC) and (p.role == "ctx" or not p.instance or self.instance_main == "gen"):
            return f"{p.name}: {P.CLOSE_ASYNC_REFUSED}"
        s = p.declares(P.CAP_HOSTD_SHARED)
        if s is not None and (p.role != P.HOSTD or not isinstance(s, str) or not s):
            return f"{P.CAP_HOSTD_SHARED} {s!r}: the socket a host daemon lends its arena on (a name)"
        return None

    def _refuse_grouped(self, p) -> Optional[str]:
        """CAP_GROUPED_REGIONS: why p's KV buffers by layer group do not fit (None: they do): it addresses arenas by KV
        buffer, each group has a layout document of its tpb, each buffer is in exactly one group's pools, a group's
        buffers add up to its page bytes, and its own arena has one region per buffer of that buffer's bytes and its
        group's slots, at whatever address each buffer was allocated."""
        cap = f"{P.CAP_GROUPED_REGIONS}: {p.name}"
        if not p.declares(P.CAP_ARENA_REGIONS):
            return f"{cap} does not declare {P.CAP_ARENA_REGIONS} (grouped regions are regions by KV buffer)"
        docs = p.layout or {}
        for g in p.groups:
            doc = docs.get(str(g["lg"]))
            if doc is None:
                return f"{cap}'s layout has no document for layer group {g['lg']}"
            if int(doc["tpb"]) != int(g["tpb"]):
                return f"{cap}'s layout of layer group {g['lg']} has tpb {doc['tpb']}, the group {g['tpb']}"
        lgs = self._buf_groups(p)
        for key in p.kv_bufs:
            if len(lgs.get(key, ())) != 1:
                return (f"{cap}'s KV buffer {key} is a pool of layer groups {lgs.get(key, [])} of its layout (each "
                        f"buffer of exactly one group)")
        for g in p.groups:
            b = sum(v for k, v in p.kv_bufs.items() if lgs[k] == [int(g["lg"])])
            if b != int(g["page_bytes"]):
                return (f"{cap}'s KV buffers of layer group {g['lg']} add up to {b} bytes per page, not "
                        f"{g['page_bytes']}")
        if p.arena:
            regions = p.arena.get("regions") or {}
            if set(map(str, regions)) != set(p.kv_bufs):
                return f"{cap}'s arena regions are not one per KV buffer of its kv_bufs"
            ns = {int(lg): int(n) for lg, n in p.arena["num_slots"].items()}
            for key, (_, b, n) in ((str(k), v) for k, v in regions.items()):
                if (int(b), int(n)) != (p.kv_bufs[key], ns.get(lgs[key][0], 0)):
                    return (f"{cap}'s arena region {key} has {int(b)} bytes per page and {int(n)} slots, not "
                            f"{p.kv_bufs[key]} and its layer group's {ns.get(lgs[key][0], 0)}")
        return None

    @staticmethod
    def _buf_groups(p) -> dict:
        """CAP_GROUPED_REGIONS: {key: [lg, ...]}, the layer groups (of its hello's ``groups``) whose layout document
        has a pool of that key among p's member's pools."""
        member = int(p.instance["member"]) if p.instance else 0
        out = {}
        for g in p.groups:
            lg = int(g["lg"])
            for pool in Layout.from_doc(p.layout[str(lg)]).members[member].pools:
                if lg not in out.setdefault(pool.key, []):
                    out[pool.key].append(lg)
        return out

    @staticmethod
    def _grouped_carve(bufs, lg_of, num_slots, base) -> dict:
        """The reference carve of an arena by KV buffer: groups in ascending lg, within a group the keys in ``bufs``
        order; each key's region holds its group's slots: {key: [address, bytes per page, num_slots[lg]]}."""
        ns = {int(lg): int(n) for lg, n in num_slots.items()}
        out, at = {}, int(base)
        for lg in sorted({lg_of[k] for k in bufs}):
            n = ns.get(lg, 0)
            for key, b in bufs.items():
                if lg_of[key] == lg:
                    out[key] = [at, int(b), n]
                    at += n * int(b)
        return out

    def _refuse_deployment(self, why, out) -> None:
        """A Refusal at the build: every participant is told REFUSED (they do not join, and say no hello again), the
        directory is not built, and every later hello is refused with the same reason."""
        self.refused_deployment = why
        self.counters["deployment_refused"] += 1
        print(f"[atrium-svc] REFUSED the deployment: {why}: the directory is not built", flush=True)
        for q in self.parts.values():
            out.append((q.name, {"t": P.REFUSED, "why": why}))

    def _refused(self, name, p, why, out) -> None:
        self.counters["hello_refused_layout"] += 1
        if self.counters["hello_refused_layout"] <= 64:
            print(f"[atrium-svc] REFUSED {name} (host {p.host}): {why}: it does not join this pool", flush=True)
        out.append((name, {"t": P.REFUSED, "why": why}))

    # ------------------------------------------------------------------ private copies, own arenas
    @staticmethod
    def _private_ctx(p) -> bool:
        """A ctx whose GPU's copies are its engine's own (CAP_PRIVATE_COPIES)."""
        return p.role == "ctx" and bool(p.declares(P.CAP_PRIVATE_COPIES))

    def _unread(self) -> tuple:
        """What a lookup does not read: gen GPUs without the gen pool, the instances' locations and host domains that
        no reader gathers, ctx GPUs whose copies are private (their engines' own) and ctx groups."""
        return (() if self.gen_pool else ("gen",)) + self._sealed + self._ctx_unread

    @staticmethod
    def _nodes(parts, node_of) -> dict:
        """{participant: node}: its host's (node_of), except where a rank writes only its own arena, one arena per move
        (CAP_OWN_ARENA): such a rank is, with its arena, a node of its own (its "host_same_node" demotion target is its
        arena, the only one it writes: one host location per machine would count the other ranks' arenas as room it
        can use), and so is each host daemon's arena (a host location is room for one move of such a writer: several
        daemons of one machine as one location would count room no single move can take)."""
        own = {p for p in parts if p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA)}
        if not own:
            return {p: node_of[p.host] for p in parts}
        # (the others keep their host's node, an instance's host domain included: hosts node_of merged stay one node)
        key = {p: (node_of[p.host], p.device if p in own else -2 - int(p.numa or 0) if p.role == P.HOSTD else -1)
               for p in parts}
        ids = {k: i for i, k in enumerate(sorted(set(key.values())))}
        return {p: ids[k] for p, k in key.items()}

    @staticmethod
    def _machines(parts, node_of) -> dict:
        """{participant: machine} where _nodes split a machine into several nodes (a rank writes only its own arena):
        a host daemon and a rank that writes any arena are on their machine (node_of's node), whose host locations
        are their "host_same_node" targets whatever the split; a rank that writes only its own arena keeps its own
        node as its machine (its own arena is the one host location it writes). {} without the split (every machine
        is a node)."""
        if not any(p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA) for p in parts):
            return {}
        return {p: ("machine", node_of[p.host]) for p in parts
                if not (p.arena and p.role != P.HOSTD and p.declares(P.CAP_OWN_ARENA))}

    def _fact_policy(self, pol, gpus) -> None:
        """What the declared facts say of the core's policy, the one source of each (applied after --set, which may not
        name them: service.FACT_SETS). The ctx ranks' copies are private (every ctx declares it alike, _refuse): the
        core's ctx_private_copies is on, the ctx GPUs have no demotion targets (nobody moves bytes out of one: what
        rests there is dropped when room is needed) and hold no secondary copy the directory makes ("ctx" out of
        copies_at). The same for ctx_tier, but ctx_private_copies (the core's tier locations are private on their
        own, Directory._private), and its switch's needs (_tier_policy). Nor does a ctx's request move anything out at
        its end: its KV goes to generation at the hand-off, and generation's copy is the only one."""
        cc = _core()[0]
        held = [p.name for p in gpus if p.role == "gen" and p.declares(P.CAP_HOLDS_PAGES)]
        on = [n for n, v in (("copies_at with gen", pol.copies and cc.GEN in pol.copies_at),
                             (cc.GEN_FLIP_READY, pol.gen_flip_ready)) if v]
        if held and on:  # (their free pages would count secondary copies their engine cannot allocate)
            raise Refusal(f"{' and '.join(on)}: {', '.join(held)} hold their copies' pages ({P.CAP_HOLDS_PAGES}), so a "
                          f"secondary copy there is no free page: set copies_at=host and {cc.GEN_FLIP_READY}=0")
        ctxs = [p for p in gpus if p.role == "ctx"]
        self._tier_policy(pol, ctxs)
        if ctxs and all(self._own_ctx(p) for p in ctxs):
            pol.ctx_private_copies = all(self._private_ctx(p) for p in ctxs)  # (a tier's: Directory._private)
            pol.demote_targets[cc.CTX] = ()
            pol.copies_at = tuple(x for x in pol.copies_at if x != cc.CTX)

    def _read_pins(self, parts) -> list:
        """The gen GPU locations whose running requests' pages a plan reads under a pin (Location.read_pins): an engine
        that frees a running request's pages on its own (CAP_RETRACTS: it retracts a request it decodes) where reads
        carry no export epoch the reader checks (--validate-export-epoch and CAP_EXPORT_EPOCH on every process of the
        location; with them such a read fails its check after its data read, a miss). Before the plan is answered the
        rank pins those pages (ORDERS pin, flow._secure): a retract keeps them until the lease ends (ORDERS unpin).
        A gen that does not declare CAP_READ_PINS (it answers no pin) is Location.running_unread instead: no plan
        reads those pages there, unless it is read under the post-read counter (epochs._read_counted: no pin, each
        such read checked by its reader). Sets the flags; returns the participants."""
        out = []
        for p in parts:
            if p.role != "gen" or p.loc is None or not p.declares(P.CAP_RETRACTS):
                continue
            ms = self.instances.get(p.instance["name"], [p]) if p.instance else [p]
            if not (self.validate_epoch and all(m.declares(P.CAP_EXPORT_EPOCH) for m in ms)):
                p.loc.read_pins = bool(p.declares(P.CAP_READ_PINS)) or self._read_counted(p, ms)
                p.loc.running_unread = not p.loc.read_pins
                out.append(p)
        return out

    def _facts_table(self, parts) -> None:
        """One line per engine fact some participant declares, printed once at build: who, and what it changes."""
        unread = self._read_pins(parts)
        rows = [(P.CAP_RETRACTS, [p.name for p in unread if p.loc in self._counted_locs],
                 "a running request's pages there are read without a pin, each such read granted under the request's "
                 "hold and checked by its reader after its data (a retract moves the hold first): that read fails "
                 "alone"),
                (P.CAP_RETRACTS, [p.name for p in unread if p.loc.read_pins and p.loc not in self._counted_locs],
                 "a running request's pages there are read under a pin the rank confirms first (no validated export "
                 "epochs): a retract keeps them until the read's lease ends"),
                (P.CAP_RETRACTS, [p.name for p in unread if p.loc.running_unread],
                 f"a running request's pages there are not read (no validated export epochs, no {P.CAP_READ_PINS}): "
                 "a plan stops before them"),
                (P.CAP_PRIVATE_COPIES, [p.name for p in parts if self._private_ctx(p)],
                 "lookups do not read their GPUs; their occupancy is their FREE report; the core's ctx_private_copies "
                 "on; the ctx GPUs have no demotion targets (nothing moves out of them)"),
                (P.CAP_CTX_TIER, self._tier_locs(parts),
                 "as private_copies; with ctx_victim_tier their HBM is the last tier (host victims move in, their "
                 "ranks drop them on their own, each reads its own only; a running request's pages are not read)"),
                (P.CAP_OWN_ARENA, [p.name for p in parts if p.arena and p.declares(P.CAP_OWN_ARENA)],
                 "each with its arena a node of its own; a move out of its GPU into its own or host daemons' arenas, "
                 "one order per arena; no host -> host moves"),
                (P.CAP_ARENA_REGIONS, [p.name for p in parts if p.declares(P.CAP_ARENA_REGIONS)],
                 f"host daemons' arenas carved by KV buffer {list(self._carve_bufs or ())}"),
                (P.CAP_HOST_MIRROR, [p.name for p in parts if p.declares(P.CAP_HOST_MIRROR)],
                 "mirrored host daemon buffers only when every engine rank honours the mapping"),
                (P.CAP_ASCENDING_SLOTS, [p.name for p in parts if p.declares(P.CAP_ASCENDING_SLOTS)],
                 "their unmirrored host arenas hand out slots ascending (a ctx group's host domain: when every "
                 "member's does)"),
                (P.CAP_NO_GPUS, [p.name for p in parts if p.role == P.HOSTD and p.declares(P.CAP_NO_GPUS)],
                 "nodes without a role (host_nogpu demotion targets)"),
                (P.CAP_HOSTD_SHARED, [p.name for p in parts if self._hs_socket(p)],
                 "their arenas lent to the GPU ranks of their node that map them (read over C2C there; NIC writes)"),
                (P.CAP_MAPS_HOSTD_SHARED, [p.name for p in parts if self._hs_reader(p)],
                 "they map the lent arenas of their node's host daemons; the core prices those reads as C2C")]
        for cap, names, what in rows:
            if names:
                print(f"[atrium-svc] engine fact | {cap} | {', '.join(names)} | {what}", flush=True)
        # (in every stats line from the build on, a zero said: pins asked, flow._secure, and failed by a lost report;
        # reads in flight under a gen's own free, _void_readers; lookups cut at a prefill copy in its hand-off)
        for key, on in (("read_pins_sent", unread), ("read_pins_lost", unread), ("read_pins_timeout", unread),
                        ("epoch_grants_counted", self._counted_locs),
                        ("retract_during_read", unread),
                        ("retract_during_read_voided_before_landed", unread),
                        ("retract_during_read_after_landed", unread), ("lookup_cut_ctx_handoff", self._ctx_unread)):
            if on:
                self.counters[key] += 0

    # ------------------------------------------------------------------ what a plan asks its gen ranks first
    def _secure(self, r, lease, out) -> None:
        """Local reclaim: the plan reads offered copies of gen ranks (they may drop them on their own any moment): each
        such rank is asked first (ORDERS "unoffer": it takes the units out of its offer and answers DONE with this
        negative id, ok = it still held every page). The plan goes out once every answer is in (_secure_done). An
        offered snapshot it reads (CAP_SNAP_OFFER) is asked for the same way, its window slots in the unoffer's "win";
        so are the running requests' pages it pins (lease.pins, _pin_reads)."""
        sn = lease.secure_snap
        sv = self.core.snap_view(sn)
        secure = lease.secure if sn is None else {**lease.secure, sv.loc: lease.secure.get(sv.loc, ([], []))}
        for loc, (slots, runs) in secure.items():
            g = self.by_loc.get(loc.id)
            if g is None or g.lost:
                self.core.secured(lease, loc, False)
                r.secure_failed = True
                continue
            sid = -next(self._secure_ids)
            self.secures[sid] = (r, lease, g)
            r.securing.add(sid)
            q = {"id": sid, "slots": P.pack(slots)}
            sv = self.core.snap_view(sn)
            if sn is not None and sv.loc is loc:
                q["win"] = P.pack([int(v) for v in sv.slots])
            out.append((g.name, {"t": P.ORDERS, "unoffer": q}))
            self._unoffer_sent(g, runs, "win" in q)
        self._pin_reads(r, lease, out)

    def _secure_done(self, sid, ok, out) -> None:
        r, lease, g, *pin = self.secures.pop(sid)
        if not pin:  # (a pin's answer changes no copy: Directory.secured is the unoffer's)
            self._secured(lease, g, ok)
        r.securing.discard(sid)
        if not ok:
            r.secure_failed = True
            self.counters["secures_failed"] += 1
        if r.deferred is None or r.finished or r.securing or self.reqs.get(r.ref) is not r:
            return  # (a record replaced by a new admission of its request answers no plan, _retire_plan)
        if any(mv.after is not None and not mv.after.done for mv in lease.loads):
            return  # (a move it reads after is still on its way: _resolve_waiters answers)
        self._answer_admit(r, out)

    def _pin_reads(self, r, lease, out) -> None:
        """_secure: the pages of running requests plan ``r`` reads at a gen whose engine frees them on its own
        (Location.read_pins, lease.pins) are asked for first: ORDERS "pin", answered DONE with its negative id, ok =
        each page is a live landing's, which a retract now keeps for the read (or a hold's); not ok, the request
        computes. The pin ends with the lease (_unpin_ended)."""
        for loc, rs in lease.pins.items():
            if loc in self._counted_locs:
                continue  # (its reads are granted under the running copies' holds: epochs._read_grant)
            g = self.by_loc.get(loc.id)
            sl = [self._copy_slots(run, a, b, loc) for run, a, b in rs]
            # (a gen that rejoined the location without read_pins answers no pin)
            if g is None or g.lost or not g.declares(P.CAP_READ_PINS) or any(x is None for x in sl):
                r.secure_failed = True
                continue
            sid = -next(self._secure_ids)
            self.secures[sid] = (r, lease, g, self._now)  # (a pin's: when it was sent, _pins_unanswered)
            r.securing.add(sid)
            self.read_pins[sid] = (lease, g, np.concatenate(sl))
            out.append((g.name, {"t": P.ORDERS, "pin": {"id": sid, "slots": P.pack(self.read_pins[sid][2])}}))
            self.counters["read_pins_sent"] += 1

    def _pins_unanswered(self, now, out) -> None:
        """A pin not answered PIN_WAIT_S after it was sent is answered not ok (read_pins_timeout): its plan computes,
        its secures entry goes, and its lease's end unpins it (_unpin_ended)."""
        for sid in [sid for sid, (_r, _l, _g, *t) in self.secures.items() if t and now - t[0] > PIN_WAIT_S]:
            self.counters["read_pins_timeout"] += 1
            self._secure_done(sid, False, out)

    def _unpin_ended(self, out) -> None:
        """ORDERS unpin to each gen rank for its pins whose lease has ended, answered or not (the unpin follows the
        pin on the rank's channel): a retract of those requests frees their pages natively again."""
        per = {}
        for sid in [sid for sid, (lease, _, _) in self.read_pins.items() if lease.released]:
            g = self.read_pins.pop(sid)[1]
            if not g.lost:
                per.setdefault(g.name, []).append(sid)
        for name, sids in per.items():
            out.append((name, {"t": P.ORDERS, "unpin": sids}))

    def _landed_pins(self, r, now, out) -> None:
        """Plan ``r``, which read under pins, landed: its pins end now, and its reads of gen GPUs are kept
        RECENT_READ_S for a lost report of those pages that comes after it (a retract after the unpin: a gen frees a
        retracted request's pages before its report goes)."""
        self._unpin_ended(out)
        q = self._landed_reads
        while q and q[0][0] < now - RECENT_READ_S:
            q.popleft()
        ranges = self.core.gen_gpu_ranges(r.lease)
        if ranges:
            q.append((now, r.ref, ranges))

    # ------------------------------------------------------------------ plans that read lost bytes, long queues

    def _void_readers(self, p, out, lost=None, arenas=(), kind="fa", why=None) -> int:
        """Plans answered already that read rank p's GPU pages (``lost``: only these slots; None: all of them; with
        ``kind`` "snap" they are window slots, read through the plan's snapshot there) or slots of ``arenas`` (a new
        process starts them afresh), found before the drop cuts their leases: each one's ctx that declares
        CAP_PLAN_VOID is told its plan is void (PLAN void: its request computes, unless its engine has started the
        read). Counter plans_voided; returns how many. ``why``: gen p let the pages go on its own (a retract, a local
        drop, its loss), before it said so: counter retract_during_read, the plans voided here (their reads not landed
        yet; a ctx that had taken one counts plan_void_late; none at a gen that pins its reads, which keeps pinned
        pages through a retract), and apart those that landed in the last RECENT_READ_S (their pins had ended: read
        before the free, retract_during_read_after_landed), the first 20 events logged with their requests."""
        if not any(q.declares(P.CAP_PLAN_VOID) for q in self.parts.values()):
            return 0
        loc = p.loc
        refs = []
        for r in (*self.reqs.values(), *self.orphans.values()):
            ls = r.lease
            if (ls is None or ls.released or r.deferred is not None or r.ctx.lost
                    or not r.ctx.declares(P.CAP_PLAN_VOID)):
                continue
            if kind == "snap":
                sv = self.core.snap_view(ls.snap)
                hit = sv is not None and sv.loc is loc and sv.slots is not None and any(int(v) in lost for v in sv.slots)
            else:
                hit = any(self._reads_lost(run, a, b, s0, loc, lost, arenas)
                          for run, a, b, s0 in self.core.lease_ranges(ls))
            if hit:
                refs.append(r.ref)
                self._send_order(r, {"t": P.PLAN, "req": r.ref, "q": 0, "loads": [], "void": True}, out)
        self.counters["plans_voided"] += len(refs)
        if why is not None:
            landed = [(round(self._now - t, 3), ref) for t, ref, ranges in self._landed_reads
                      if t >= self._now - RECENT_READ_S and kind == "fa" and lost is not None
                      and any(self._reads_lost(run, a, b, s0, loc, lost, arenas)
                              for run, a, b, s0 in self.core.located(ranges))]
            if refs or landed:
                self._retract_during_read(p, why, kind, refs, landed)
        return len(refs)

    def _retract_during_read(self, p, why, kind, refs, landed) -> None:
        """Counters and the first 20 lines of reads gen p's own free may have hit (``_void_readers``)."""
        c = self.counters
        c["retract_during_read"] += len(refs)  # (a read that landed under its pin read before the free: no hazard)
        c[f"retract_during_read_{why}"] += len(refs)
        c["retract_during_read_voided_before_landed"] += len(refs)
        c["retract_during_read_after_landed"] += len(landed)
        c["retract_during_read_events"] += 1
        if c["retract_during_read_events"] <= 20:
            print(f"[atrium-svc] RETRACT DURING READ on {p.name} ({why}, {kind}): voided before landed "
                  f"{', '.join(map(str, refs[:20])) or '-'}; landed before the report (s before it, request) "
                  f"{', '.join(f'{dt} {ref}' for dt, ref in landed[:20]) or '-'}", flush=True)

    def _void_released(self, p, out, kind, lost, why="native") -> None:
        """Rank p released these GPU pages on its own, with no order of the service (a native free, a declined or
        failed take-over, a local drop; ``kind`` "fa" or "snap": window slots): the plans that read them are voided,
        a move out of them into a host is void (its DONE fails even if ok; its destination goes back at that DONE, the
        transfer's end, as a hung move's) and a snapshot drop deferred on them goes (the rank may have handed those
        pages on since). A plan that waits for its pin on them is answered a miss (read_pins_lost: the pages may hold
        another request's by the time the rank answers). Counters moves_voided, deferred_drops_voided."""
        self._void_readers(p, out, lost, kind=kind, why=why if p.role == "gen" else None)
        ids = np.fromiter(lost, np.int64)
        for sid, (lease, g, sl) in self.read_pins.items():
            r = self.secures.get(sid, (None,))[0]
            if g is p and r is not None and not r.secure_failed and kind == "fa" and np.isin(sl, ids).any():
                r.secure_failed = True
                self.counters["read_pins_lost"] += 1
        for mv, _, _ in self.moves.values():
            if mv.src is p.loc and mv.dst.kind == "host" and mv.kind == kind and mv.id not in self.void_moves:
                src = self._src_slots(mv)
                if src is not None and np.isin(src, ids).any():
                    self.void_moves.add(mv.id)
                    self.counters["moves_voided"] += 1
        if kind == "snap":
            n = len(self._deferred_snap_drops)
            self._deferred_snap_drops = [d for d in self._deferred_snap_drops
                                         if d[0] is not p or not np.isin(d[1], ids).any()]
            self.counters["deferred_drops_voided"] += n - len(self._deferred_snap_drops)

    def _answer_miss(self, r, out) -> None:
        """Request ``r``'s plan, not answered yet, reads nothing: its lease ends and it computes (PLAN q 0)."""
        _, lease, _ = r.deferred
        r.deferred = None
        self._route(self.core.release(lease), out)
        r.lease = None
        self._send_plan(r, self._plan_id(r.ctx, {"t": P.PLAN, "req": r.ref, "q": 0, "loads": []}, r), out)
        self.counters["plan_misses"] += 1
        self.core.note_plan_failed(r.core_ref, MS.M_LOAD_FAILED)

    def _reads_lost(self, run, a, b, s0, loc, lost, arenas) -> bool:
        """A lease's range [a, b) of ``run`` at location ``s0`` reads what is lost: rank p's GPU (``loc``; ``lost``:
        only those slots) or slots of ``arenas``."""
        if loc is not None and s0 is loc:
            return lost is None or self.core.holds_any(run, a, b, loc, lost)
        return bool(arenas) and s0.kind == "host" and self._in_arenas(self._copy_slots(run, a, b, s0), arenas)

    def _renew_queued(self, now) -> None:
        """CAP_LONG_QUEUES: the lease of every plan answered to such a ctx is renewed while its request waits in the
        engine's queue: until LANDED, CTX_FREE or the rank's loss, and at most the time the ctx declares (seconds,
        counted from the first renewal); then the lease time-out runs as for any lease, so a request the engine dropped
        without a word does not pin its sources for the process's life. The lease time-out is for leases nobody will
        end, and a source given up under a waiting plan is read after its pages went to another request. A request
        admitted at its pick (lease_at_pick) never waits in a queue under its lease: it is not renewed. Counter
        queued_lease_renewal: the requests whose lease was renewed."""
        for r in (*self.reqs.values(), *self.orphans.values()):
            ls = r.lease
            if (ls is None or ls.released or r.finished or r.ctx.lost or not r.ctx.declares(P.CAP_LONG_QUEUES)
                    or r.pick is not None):
                continue
            if r.renew_until is None:
                r.renew_until = now + float(r.ctx.declares(P.CAP_LONG_QUEUES))
                self.counters["queued_lease_renewal"] += 1
            if now < r.renew_until:
                self.core.renew_lease(ls, now)
            else:
                self.counters["queued_lease_renewal_ended"] += r.renew_until > 0
                r.renew_until = 0.0

    # ------------------------------------------------------------------ host arenas by KV buffer, nodes without GPUs
    def _buffer_carve(self, gpus) -> tuple:
        """CAP_ARENA_REGIONS: (the KV buffers ({key: bytes per page}, in order) a host daemon's arena is carved by,
        their layer groups {key: lg} or None): those of a participant that declares it and holds whole blocks (they add
        up to the page bytes; with CAP_GROUPED_REGIONS, each group's to its page bytes, and their groups come with
        them). (None, None) when none declares it: the arena is carved whole-head (_carve)."""
        decl = [p for p in gpus if p.declares(P.CAP_ARENA_REGIONS)]
        if not decl:
            return None, None

        def whole(p):
            if not p.declares(P.CAP_GROUPED_REGIONS):
                return sum(p.kv_bufs.values()) == self.page_bytes[self.fa_lg]
            lg_of = {k: v[0] for k, v in self._buf_groups(p).items()}
            return all(sum(b for k, b in p.kv_bufs.items() if lg_of[k] == lg) == pb
                       for lg, pb in self.page_bytes.items())

        w = next((p for p in decl if whole(p)), None)
        if w is None and not self.hostd_nodes and all(p.instance and p.declares(P.CAP_GROUPED_REGIONS) for p in decl):
            return None, None  # (grouped instance members' own arenas only: no host daemon's arena to carve)
        if w is None:
            raise Refusal(f"{P.CAP_ARENA_REGIONS}: {', '.join(p.name for p in decl)} declare it, but none holds whole "
                          "blocks (kv_bufs adding up to the page bytes) to carve a host daemon's arena by")
        lg_of = ({k: v[0] for k, v in self._buf_groups(w).items() if k in w.kv_bufs}
                 if w.declares(P.CAP_GROUPED_REGIONS) else None)
        return dict(w.kv_bufs), lg_of

    def _regions(self, ar) -> Optional[dict]:
        """A host daemon's arena carved by KV buffer: {key: [address, bytes per page, slots]}, one region after another
        from its base (by grouped buffers: each group's in ascending lg, each key with its group's slots, the reference
        carve); None when it is carved whole-head."""
        if not self._carve_bufs or ar.chunks is not None:
            return None
        ar.mirror = all(p.declares(P.CAP_HOST_MIRROR) for p in self.parts.values() if p.role != P.HOSTD)
        if self._carve_lg:
            return self._grouped_carve(self._carve_bufs, self._carve_lg, ar.num_slots, ar.base)
        n, at, out = int(ar.num_slots.get(self.fa_lg, 0)), int(ar.base), {}
        for key, b in self._carve_bufs.items():
            out[key] = [at, int(b), n]
            at += n * int(b)
        return out

    @staticmethod
    def _worker_regions(p) -> Optional[dict]:
        """The regions of a rank's own arena addressed by KV buffer (its hello's), relayed to its readers."""
        if not (p.arena and p.declares(P.CAP_ARENA_REGIONS) and p.arena.get("regions")):
            return None
        return {str(k): [int(x) for x in v] for k, v in p.arena["regions"].items()}

    def _node_roles(self, gpu_nodes) -> dict:
        """{node: role} of the host daemons' nodes without a GPU location, from the GPU workers of the daemon's
        machine: ctx when every one is a ctx worker (a daemon whose arena is a location of its own beside ctx GPUs: a
        host_ctx target), gen when any is a gen worker (whatever their order: a machine that decodes is a generation
        machine, its host the local tier of its gens). Without any, a generation node (its GPUs run without atrium),
        unless every daemon there declares CAP_NO_GPUS: then no role, so it is a host_nogpu target."""
        cc = _core()[0]
        daemons = [p for p in self.parts.values() if p.role == P.HOSTD]
        bare = {p.node for p in daemons if p.declares(P.CAP_NO_GPUS)} - {p.node for p in daemons
                                                                         if not p.declares(P.CAP_NO_GPUS)}
        machine = {}
        for p in self.parts.values():
            if p.role != P.HOSTD:
                machine[p.host] = cc.GEN if p.role == "gen" or machine.get(p.host) == cc.GEN else cc.CTX
        out = {}
        for p in daemons:
            n = p.node
            if n in self.hostd_nodes and n not in gpu_nodes and (p.host in machine or n not in bare):
                out.setdefault(n, machine.get(p.host, cc.GEN))
        return out

    # ------------------------------------------------------------------ host daemons' arenas lent to their node's GPUs
    @staticmethod
    def _hs_socket(p) -> Optional[str]:
        """The socket host daemon p lends its arena on (CAP_HOSTD_SHARED); None for anyone else, an empty daemon too."""
        s = p.declares(P.CAP_HOSTD_SHARED)
        return s if p.role == P.HOSTD and p.arena and isinstance(s, str) and s else None

    @staticmethod
    def _hs_reader(p) -> bool:
        """A GPU rank that maps its node's lent host daemon arenas (CAP_MAPS_HOSTD_SHARED)."""
        return p.role != P.HOSTD and bool(p.declares(P.CAP_MAPS_HOSTD_SHARED))

    def _hs_host(self, node) -> bool:
        """A host location every arena of which a host daemon lends to its node's GPUs (core Location.shared: their
        reads of it are C2C for a GPU that maps them). Decided at the build, from the hellos; device arenas aside."""
        ars = [ar for ar in self.arenas_of_node.get(node, ()) if not self._mem_meta(ar)]
        return bool(ars) and all(self._hs_socket(ar.owner) for ar in ars)

    def _hs_meta(self, reader, ar) -> dict:
        """READY's entry of arena ``ar`` for ``reader``: {"shared": {"socket", "boot"}} where the reader maps lent arenas
        and the arena is one its node's live host daemon lends (the boot labels the mapping); {} otherwise (as
        before)."""
        # Chain pulls can use local C2C without declaring ordinary request reads mapped or changing their pricing.
        chain = reader.role == "ctx" and reader.declares(P.CAP_TIER_CHAIN)
        maps = self._hs_reader(reader) or chain
        local = ar.owner.host == reader.host if chain else ar.node == reader.node
        mine = maps and local and not ar.owner.lost
        sock = self._hs_socket(ar.owner) if mine else None
        return {"shared": {"socket": sock, "boot": ar.owner.boot, **({"local": True} if chain else {})}} if sock else {}

    # ------------------------------------------------------------------ the needs of the core switches for another engine
    def _engine_needs(self, pol, paths, gpus) -> list:
        """ENGINE_NEEDS, against the participants' facts and the settings: each such switch that is on is left on where
        its needs hold, else turned off (idle). One row per switch on, printed: (feature, on / idle, why)."""
        rows = []
        for name, needs in ENGINE_NEEDS.items():
            if not getattr(pol, name):
                continue
            unmet = [self._need_text(n) for n in needs if not self._need_holds(n, pol, paths, gpus)]
            if unmet:
                setattr(pol, name, type(getattr(pol, name))())  # (off: False, or an empty tuple)
            rows.append((f"engine_switch@{name}", "idle" if unmet else "on",
                         ("needs " + "; ".join(unmet)) if unmet else "its needs hold"))
        for f, state, why in rows:
            print(f"[atrium-svc] feature | {f} | {state} | {why}", flush=True)
        return rows

    @staticmethod
    def _need_holds(need, pol, paths, gpus) -> bool:
        kind, a, b = need
        if kind == "fact":
            return any(p.role == a and p.declares(b) for p in gpus)
        return getattr(pol if kind == "policy" else paths, a) == b

    @staticmethod
    def _need_text(need) -> str:
        kind, a, b = need
        return f"a {a} that declares {b}" if kind == "fact" else f"{a} = {b!r}"

    @staticmethod
    def _in_arenas_mask(gslots, arenas):
        """Per global slot: whether it is in one of `arenas` (None without slots)."""
        if gslots is None or not arenas:
            return None
        a, _ = P.split_global_slot(np.asarray(gslots, np.int64))
        return np.isin(a, np.fromiter(arenas, np.int64)).tolist()

    def _in_arenas(self, gslots, arenas) -> bool:
        m = self._in_arenas_mask(gslots, arenas)
        return bool(m) and any(m)
