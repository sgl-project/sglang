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
"""Who is in the pool: the hellos, the directory built once every expected worker said hello (locations, host
arenas, instances, the features the build decided), what each participant is told (READY), the host arenas'
carving and fragmentation, the local reclaim's offers, and the loss of a participant (bye, silence, a new process
under its name): its copies dropped, its arena's slots disowned.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

import collections
import functools
from typing import Dict

import numpy as np

from atrium.service import hungmoves, quorum
from atrium.service import protocol as P
from atrium.service.domains import assign_fabric
from atrium.service.facts import Refusal
from atrium.service.hostslots import Arena, ExtentAllocator, ascending_slots, lost_blocks
from atrium.service.instance import Gang, check_tp_ctx, domain_nodes, gangs, group_instances, head_slices
from atrium.service.records import LOST_SLOT, Participant, _core


class Membership:
    """The service's participants: hello, build, READY, loss."""

    # ------------------------------------------------------------------------------------------ hello / build
    def _on_hello(self, name, msg, now, out):
        theirs = msg.get("token") or None
        if theirs != self.token:
            self.counters["hello_refused_token"] += 1
            why = (f"{name} (host {msg.get('host')}) says hello with deployment token {theirs!r}, this directory's is "
                   f"{self.token!r}: a worker of another deployment (a shared or stale address file), or a launcher "
                   f"that gave the directory and its workers different tokens. It does not join this pool")
            if self.counters["hello_refused_token"] <= 64:
                print(f"[atrium-svc] REFUSED: {why}", flush=True)
            out.append((name, {"t": P.REFUSED, "why": why}))
            return
        p = Participant(msg)
        if self.refused_deployment:  # (the build refused the deployment: _refuse_deployment)
            out.append((name, {"t": P.REFUSED, "why": self.refused_deployment}))
            return
        why = self._refuse(p) or self._gens_short(p)  # (whole-head ranks hold blocks slot for slot alike; KV buffers
        # compared by key; a device arena's own generation table holds its slots' words)
        if why:
            old = self.parts.get(name) if self.core is not None else None
            if old is not None and not (p.boot is not None and p.boot == old.boot):
                self._lose(old, "rehello", now, out)  # (a new process under its name: the old one is gone either way)
            self._refused(name, p, why, out)
            return
        if self.core is not None:
            old = self.parts.get(name)
            if old is None:
                self.counters["late_hello"] += 1
                out.append((name, {"t": P.WELCOME, "name": name, "late": True}))
                return
            if not old.lost and p.boot is not None and p.boot == old.boot:
                # the same process again (a rejoin hello that crossed its READY): nothing changes
                self.counters["hello_again"] += 1
                out.append((name, {"t": P.WELCOME, "name": name}))
                out.append((name, self._ready_msg(old)))
                return
            if old.optional:
                # a device daemon that was lost stays lost (late: it exits): a write that was on its way to the old
                # arena may still land in slots a new one would hand out
                self._lose(old, "rehello", now, out)
                self.counters["optional_rejoin_refused"] += 1
                out.append((name, {"t": P.WELCOME, "name": name, "late": True}))
                return
            if old.instance and p.instance == old.instance and p.role == old.role == "ctx" and not head_slices(p):
                self._group_rejoin(old, p, now, out)  # (a ctx group comes back once all its members did)
                return
            if old.instance or p.instance:
                # a member of an attention-TP instance: the instance is lost as a whole and does not rejoin (its
                # members would have to come back together); the process serves without the pool
                self._lose(old, "rehello", now, out)
                self.counters["instance_rejoin_refused"] += 1
                out.append((name, {"t": P.WELCOME, "name": name, "late": True}))
                return
            # a restarted worker of a known name (or one that had lost the service) gets the old location back, empty,
            # and its arena slot, all free but the slots that earlier reads and writes still use (_hold_open)
            self._lose(old, "rehello", now, out)
            p.node, p.loc, p.loc_id = old.node, old.loc, old.loc_id
            self.parts[name] = p
            if p.loc is not None:
                self.by_loc[p.loc_id] = p
            nodes = set()
            for ar in self.arenas:  # (a daemon back without memory leaves its old arena lost)
                if ar.owner is old and (p.arena or p.role != P.HOSTD):
                    ar.owner = p
                    if p.arena:
                        ar.blob, ar.size = p.arena.get("blob"), int(p.arena["size"])
                        ar.base = int(p.arena.get("base", 0) or 0)
                    ar.ascending = ascending_slots(p, p.arena)
                    if p.role == P.HOSTD:  # (carved here, by its size)
                        ar.reset(*self._carve(ar.size, p.arena.get("gens_mem")), self.page_bytes)
                    else:
                        ar.reset(p.arena["num_slots"] if p.arena else ar.num_slots,
                                 p.arena.get("unified") if p.arena else None, self.page_bytes)
                    self._hold_open(ar)
                    ar.mirror = bool(p.arena and p.arena.get("mirror"))
                    ar.regions = self._regions(ar) if p.role == P.HOSTD else self._worker_regions(p)
                    nodes.add(ar.node)
                    self.counters["arena_replaced"] += 1
            if p.loc is not None:
                self.core.restore_location(p.loc)
            for node in nodes:
                self._route(self.core.set_capacity(self.host_locs[node], self._cap_dict(self._host_cap(node))), out)
            self.last_seen[name] = now
            self.counters["rehello"] += 1
            if self.hung_moves:
                hungmoves.carry(self, p, msg, out)  # (the moves it still runs: their destinations stay kept)
            out.append((name, {"t": P.WELCOME, "name": name}))
            self._ready_to(out)  # (everyone learns the new arena / NIC registration and drops a stale mapping)
            return
        self.parts[name] = p
        self.last_seen[name] = now
        self.t_first = now if self.t_first is None else self.t_first  # (quorum.expect_tick)
        out.append((name, {"t": P.WELCOME, "name": name}))
        if quorum.complete(self, now):
            quorum.build(self, now, out)

    def _config_line(self) -> None:
        """One line of every core policy field that differs from its default, by name, as the core runs it (--set, a
        profile, what the build derived): at the build and with each round of READYs. Log only."""
        pc, base = self.cfg.policy, type(self.cfg.policy)()
        diff = " ".join(f"{k}={str(getattr(pc, k)).replace(' ', '')}" for k in sorted(pc.__dataclass_fields__)
                        if getattr(pc, k) != getattr(base, k))
        print(f"[atrium-svc] config | {diff or '(all defaults)'}", flush=True)

    def _build(self):
        cc = _core()[0]
        parts = sorted(self.parts.values(), key=lambda p: (p.host, p.device, p.name))
        insts = group_instances(parts)
        check_tp_ctx(parts, insts)
        hosts = sorted({p.host for p in parts})
        # (the hosts of a group with a host domain are one node: a head-slice ctx group; else every host its own)
        node_of = domain_nodes(hosts, {n: ms for n, ms in insts.items() if gangs(ms[0])})
        for p, node in self._nodes(parts, node_of).items():  # (own_arena_only: a rank and its arena, a node each)
            p.node = node
        machine = self._machines(parts, node_of)  # (the machines the split leaves: host_same_node)
        if self.instance_main == "gen":
            # an instance holding main copies demotes into the host memory of all its members' nodes (a TEP8 instance
            # spans two trays): they and it are one machine, whose host locations are its host_same_node targets
            for name, ms in insts.items():
                if ms[0].role == "gen":
                    machine.update({m: ("instance", name) for m in ms})
        gpus = [p for p in parts if p.role != P.HOSTD]
        if not gpus:
            raise ValueError("only host daemons said hello: the directory needs GPU workers")
        ref = next((p for p in gpus if not p.instance), gpus[0])
        groups = ref.groups
        if ref.instance:  # members only: the lifecycles' page bytes are the whole block's
            groups = [dict(g, page_bytes=ref.kv_logical[int(g["lg"])]) for g in groups]
        logical = {int(g["lg"]): int(g["page_bytes"]) for g in groups}
        for name, ms in insts.items():
            why = self._group_mismatch(name, ms, logical)
            if why:
                raise ValueError(why)
        self.check_gen_instances(parts, insts)  # (--instance-main gen: what it needs, refused with the reason)
        fa = [g for g in groups if g["window"] is None]
        win = [g for g in groups if g["window"] is not None]
        if len(fa) != 1 or len(win) > 1:
            raise ValueError(f"atrium supports one full-attention and at most one window layer group: {groups}")
        self.fa_lg = int(fa[0]["lg"])
        self.win_lg = int(win[0]["lg"]) if win else None
        lcs = []
        for g in groups:
            lc = f"lg{int(g['lg'])}"
            self.lc_of_lg[int(g["lg"])] = lc
            lcs.append(cc.LifeCycle(lc, None if g["window"] is None else int(g["window"]), int(g["page_bytes"])))
        tpb = int(gpus[0].groups[0].get("tpb", 0))
        if not tpb:
            raise ValueError(f"{gpus[0].name}: hello without tokens per block")
        self.hostd_nodes = {p.node for p in parts if p.role == P.HOSTD and p.arena}  # (an empty one: none)
        # (a host daemon runs on a generation node whose GPU processes run without atrium)
        self.gen_nodes = {p.node for p in parts if p.role == "gen"} | self.hostd_nodes
        has_gen = any(p.role == "gen" for p in parts)
        # the gen participants that claim hand-offs (an instance's members do not with instance_main "ctx")
        claimers = [p for p in parts if p.role == "gen" and not (p.instance and self.instance_main == "ctx")]
        if self.gen_mode == "none" and claimers:
            raise ValueError("gen=none, but gen participants said hello (they would claim hand-offs)")
        self.gen_none = (self.gen_mode == "none" or (self.gen_mode == "auto" and not has_gen)
                         or (has_gen and not claimers))
        # host -> host moves run over the NICs: only when every arena's owner has a NIC agent (and reads into or writes
        # out of its arena for another: not own_arena_only)
        self.host_moves_on = self.host_moves and all(p.nic and not p.declares(P.CAP_OWN_ARENA)
                                                     for p in parts if p.arena)
        pol = cc.PolicyConfig(kind=self.policy, lease_timeout_s=self.lease_timeout_s,
                              demote_targets={cc.CTX: ("host",), cc.GEN: ("host_same_node",),
                                              cc.NONE: ("host",) if self.host_moves_on else ()})
        if self.watermarks:
            pol.watermarks = dict(pol.watermarks, **self.watermarks)
        if self.gen_pool:
            pol.gen_finish = "stay"
        if self.ctx_pool:
            pol.ctx_pool = True
        self.cfg = cc.CoreConfig(tokens_per_block=tpb, lifecycles=tuple(lcs), rewind_tokens=self.rewind_tokens,
                                 policy=pol)
        if self.gen_pool or (self.instance_main == "gen" and any(ms[0].role == "gen" for ms in insts.values())):
            self.cfg.paths.gen_read_via_nic = True  # (an instance's pages are read over the NIC: gather.py)
        cc.set_fields(self.sets, pol, self.cfg.paths)  # (each value as its field's type: copies_at=gen,host)
        self._fact_policy(pol, gpus)  # (what the participants' engine facts say of the core's policy; after --set)
        switches = self._engine_needs(pol, self.cfg.paths, gpus)  # (the core switches for another engine: their needs)
        self.slot_gens = bool(pol.read_at_pick)  # (host-slot generations: slotgens.py)
        # the ctx VRAM pool: one switch, on by --set ctx_pool=1 (or the constructor's ctx_pool); the core, READY (the
        # ctx ranks claim the pages lent to its units for the requests waiting there) and the stats read this one
        # value (--set alone once left the ranks unaware: a long miss waited an hour behind 49.7 GiB of lent pages)
        arg = self.ctx_pool
        self.ctx_pool = bool(pol.ctx_pool)
        if self.ctx_pool:
            src = " and ".join(x for x, on in (("argument", arg), ("--set", bool(self.sets.get("ctx_pool")))) if on)
            print(f"[atrium-svc] ctx pool on (source: {src or 'policy default'})", flush=True)
        locs = []
        for p in parts:
            if p.instance or p.role == P.HOSTD:
                continue
            cap = {self.lc_of_lg[lg]: b for lg, b in p.pool_capacity.items()}
            # the directory's default name (ctx3.1, gen6.0): metrics rows of every process use it. Private copies:
            # what the engine holds there is its FREE report's (its plans register working copies long before)
            p.loc = cc.Location(cc.GPU, p.node, p.device, cc.CTX if p.role == "ctx" else cc.GEN, cap,
                                machine=machine.get(p), maps_shared=self._hs_reader(p),
                                uncounted=self._own_ctx(p))
            locs.append(p.loc)
        self.page_bytes = {int(g["lg"]): int(g["page_bytes"]) for g in groups}
        self.instances = insts
        for name, ms in sorted(insts.items()):
            cap = self._group_cap(ms)  # (the members' common slot count x the whole block's bytes)
            # its GPU pages are head slices. A gen instance holding main copies (instance_main "gen") is sliced: ctx
            # ranks read each member's slices over the NIC and gather them (check_gen_instances refused an instance
            # they could not read), and its units move only into host memory, which its members write whole. Else it
            # is sealed (no other location can take a head slice as it is) and, for a gen instance, not read: it holds
            # nothing (instance_main "ctx"). A ctx group's copies rest there unread; a head-sliced private one, none
            sliced = self._instance_readable(ms)
            rd = sliced or (ms[0].role == "ctx" and not (head_slices(ms[0]) and self._own_ctx(ms[0])))
            loc = cc.Location(cc.GPU, ms[0].node, None, cc.CTX if ms[0].role == "ctx" else cc.GEN, cap, name=name,
                              sealed=not sliced, sliced=sliced, readable=rd, uncounted=self._own_ctx(ms[0]),
                              machine=machine.get(ms[0]) if sliced else None)
            for m in ms:
                m.loc = loc
            locs.append(loc)
        members_ar: Dict[str, list] = {}
        # how host daemons' arenas are carved: like the whole-head ranks' (_carve)
        self._carve_ref = next((p.arena for p in gpus if p.arena and not p.instance), None)
        self._carve_bufs, self._carve_lg = self._buffer_carve(gpus)  # (or by KV buffer: arena_regions, grouped_regions)
        for p in parts:
            a = p.arena
            if not a:
                continue
            if p.role == P.HOSTD:
                ns, uni = self._carve(int(a["size"]), a.get("gens_mem"))
                ar = Arena(len(self.arenas), p, p.node, a["size"], a.get("blob"), ns, a.get("base"), uni,
                           self.page_bytes)
                ar.regions = self._regions(ar)
                self.arenas.append(ar)
                self.arenas_of_node.setdefault(p.node, []).append(ar)
                continue
            ns = a["num_slots"]
            if p.instance and not gangs(p):
                # a plain host arena of its node, carved whole-head: the ctx ranks (and with instance_main "gen" the
                # members) write whole blocks into it (its member carved it in head-slice slots, members times smaller)
                mpb = {int(g["lg"]): int(g["page_bytes"]) for g in p.groups}
                ns = {str(lg): int(n) * mpb[int(lg)] // self.page_bytes[int(lg)] for lg, n in ns.items()}
            ar = Arena(len(self.arenas), p, p.node, a["size"], a["blob"], ns, a.get("base"),
                       a.get("unified"), self.page_bytes, ascending_slots(p, a))
            ar.regions = self._worker_regions(p)
            ar.mirror = bool(a.get("mirror"))
            self.arenas.append(ar)
            if gangs(p):
                members_ar.setdefault(p.instance["name"], []).append(ar)
            else:
                self.arenas_of_node.setdefault(p.node, []).append(ar)
        self.no_domain = {}
        for name, ms in sorted(insts.items()):
            ars = members_ar.get(name, [])
            if not ars:
                continue
            if ms[0].node in self.arenas_of_node:
                raise ValueError(f"instance {name}: its host domain is another process's too")
            if len(ars) != len(ms):
                # a member without a host arena (its NUMA node had no room left, e.g. page cache it could not drop):
                # gang slot s must exist on every member, so the instance has no host domain; it still serves and is
                # read, and its units are dropped under pressure (the feature table says so)
                self.no_domain[name] = [m.name for m in ms if not m.arena]
                continue
            ars.sort(key=lambda ar: int(ar.owner.instance["member"]))
            gang = Gang(len(self.arenas), ms[0], ms[0].node, ars, name,
                        functools.partial(ExtentAllocator, ascending=all(ar.ascending for ar in ars)))
            self.arenas.append(gang)
            self.arenas_of_node[ms[0].node] = [gang]
        for node, ars in self.arenas_of_node.items():
            if len({ar.chunks is not None for ar in ars}) > 1:
                raise ValueError(f"node {node}: unified and split host arenas mixed "
                                 "(TRTLLM_ATRIUM_HOST_UNIFIED differs)")
            if node in self.hostd_nodes and any(ar.owner.role != P.HOSTD for ar in ars):
                raise ValueError(f"node {node}: host daemons and GPU workers with host arenas on one node (a host "
                                 "daemon serves a node whose GPU processes run without atrium)")
        self.check_gen_hosts(insts)  # (instance_main "gen": host memory on the instance's nodes)
        self._gens_check(parts)  # (read_at_pick: every process keeps host-slot generations)
        inst_of_node = {ms[0].node: ms[0].loc for ms in insts.values() if gangs(ms[0])}
        readable = {ms[0].node for ms in insts.values() if head_slices(ms[0])}
        for node in sorted(self.arenas_of_node):
            owner = inst_of_node.get(node)  # a context instance's host domain: its spills only
            ars = self.arenas_of_node[node]
            # (a node of an instance holding main copies: that instance's machine, whichever arena comes first)
            mach = next((machine[ar.owner] for ar in ars if isinstance(machine.get(ar.owner), tuple)
                         and machine[ar.owner][0] == "instance"), machine.get(ars[0].owner))
            loc = cc.Location(cc.HOST, node, None, cc.NONE, self._host_cap(node), name=f"host{node}",
                              machine=mach, sealed=owner is not None, exclusive=owner,
                              passive=node in self.hostd_nodes, shared=node in self.hostd_nodes and self._hs_host(node))
            self.host_locs[node] = loc
            locs.append(loc)
        # the context instances' copies are head slices, read member to member; lookups exclude every other sealed
        # location (a gen instance holding nothing, instance_main "ctx"). A sliced instance is read and gathered
        self._sealed = tuple(l for l in locs if l.sealed and not (l.kind == cc.HOST and l.node in readable)
                             and not (l.kind == cc.GPU and l.readable))
        self._ctx_unread = tuple({p.loc: None for p in gpus if p.loc is not None and p.role == "ctx"
                                  and (self._own_ctx(p) or (p.instance and not head_slices(p)))})
        self._ctx_unread_set = frozenset(self._ctx_unread)
        self._facts_table(parts)
        self._feature_table(insts)
        self.features = self.features + switches
        self._config_line()
        # a host daemon's node has no GPU location here: its host is read like a generation node's (over the NICs)
        gpu_nodes = {l.node for l in locs if l.kind == cc.GPU}
        self.fabric_known = assign_fabric(locs, parts)  # (the NVLink fabric domains the hellos declare; else one)
        self.core = _core()[1].Directory(self.cfg, locs, node_roles=self._node_roles(gpu_nodes))
        for p in gpus:
            p.loc_id = p.loc.id
            if p.role == "ctx":
                self.core.ctx_reclaims(p.loc, p.reclaim)  # (ctx_pool_room: only where the rank gives pages back)
                if p.declares(P.CAP_SNAP_OFFER):
                    self.core.snap_offers(p.loc, True)  # (its superseded snapshots, core/snapoffer.py)
            if not p.instance or int(p.instance["member"]) == 0:
                self.by_loc[p.loc_id] = p  # (an instance: its leader)
        if self.core.pc.readvice:  # (its hooks, chosen here once: service/readvice.py)
            from atrium.service import readvice
            readvice.install(self)
        self.counters["built"] += 1
        self._tier_paths()
        if self.gen_none and self.instances:
            self.counters["gen_none"] = 1
            print("[atrium-svc] no gen participant claims hand-offs (attention-TP instances, instance_main ctx): "
                  "context-only requests end at their ctx; the gen nodes' host arenas are in the pool", flush=True)
        elif self.gen_none:
            self.counters["gen_none"] = 1  # (absent when the gens are in the pool)
            print(f"[atrium-svc] gen servers not in the pool (gen={self.gen_mode}): context-only requests end at "
                  f"their ctx", flush=True)
        for p in (p for p in parts if p.role == P.HOSTD and p.arena is None):
            print(f"[atrium-svc] WARNING: host daemon {p.name} joined without an arena (--allow-empty): capacity 0",
                  flush=True)
        for node in sorted(self.hostd_nodes):
            ars = self.arenas_of_node.get(node, [])
            print(f"[atrium-svc] host daemons on node {node}: {', '.join(ar.owner.name for ar in ars)}, "
                  f"{sum(ar.size for ar in ars) / (1 << 30):.1f} GiB, carved {[ar.num_slots for ar in ars]}, "
                  f"mirror={[ar.mirror for ar in ars]} "
                  f"(passive: the ctx ranks write and read it over the NIC)", flush=True)

    def _host_cap(self, node):
        """A node's host location capacity: the arenas of its live processes, without the slots that hung moves' and
        lost writers' moves' destinations hold (hungmoves.held: no move of the directory reserves them since it gave the
        move up). Split arenas: lifecycle -> bytes; unified ones: bytes, one pool every lifecycle shares."""
        ars = [ar for ar in self.arenas_of_node.get(node, ()) if not ar.owner.lost]
        held = hungmoves.held(self, node) if self.hung_moves or self.split_moves else {}
        for lg, n in (self._epoch_held(node) if self._quarantine else {}).items():
            held[lg] = held.get(lg, 0) + n
        if any(ar.chunks is not None for ar in self.arenas_of_node.get(node, ())):
            return (sum(ar.cap_bytes(self.page_bytes) for ar in ars)
                    - sum(n * self.page_bytes[lg] for lg, n in held.items()))
        return {self.lc_of_lg[lg]: (sum(ar.num_slots.get(lg, 0) for ar in ars) - held.get(lg, 0)) * pb
                for lg, pb in self.page_bytes.items()}

    @staticmethod
    def _cap_dict(cap) -> dict:
        """A capacity as Directory.set_capacity takes it: {pool: bytes} (one shared pool for a byte count)."""
        return cap if isinstance(cap, dict) else {_core()[0].SHARED: cap}

    def _host_frag(self, now, out) -> None:
        """Unified host arenas: the core counts only whole free chunks as free; the free slots of partly used
        chunks (each serves one lifecycle) are reported as external bytes. Counters per node: host_frag_bytes_<lc>,
        host_frag_chunks_<lc>."""
        for node, ars in self.arenas_of_node.items():
            live = [ar for ar in ars if ar.chunks is not None and not ar.owner.lost]
            if not live:
                continue
            free = 0
            frag = collections.Counter()
            for ar in live:
                lg0 = next(iter(ar.chunks.per))
                free += ar.chunks.chunks.free * ar.chunks.per[lg0] * self.page_bytes[lg0]
                for lg, (nb, nc) in ar.chunks.stats(self.page_bytes).items():
                    frag[f"host_frag_bytes_{self.lc_of_lg[lg]}"] += nb
                    frag[f"host_frag_chunks_{self.lc_of_lg[lg]}"] += nc
            self.frag[node] = frag
            if self._mx is not None:
                for k, v in frag.items():
                    name = f"{k}_host{node}"
                    cid = self._frag_cid.get(name)
                    if cid is None:
                        cid = self._frag_cid[name] = self._mx.counter_id(name)
                    self._mx.set_count(cid, int(v))
            self._route(self.core.report_free(self.host_locs[node], float(free), now=now), out)

    def _ready_msg(self, p) -> dict:
        msg = self._hostd_ready(p) if p.role == P.HOSTD else self._rank_ready(p)
        if p.declares(P.CAP_READY_BOOT):
            msg["boot"] = p.boot  # (the process it answers: a rank that has become another since ignores it)
        return msg

    def _rank_ready(self, p) -> dict:
        # (with the domains declared: each location's and arena's NVLink fabric domain; a rank reads anything of
        # another domain over the NIC. No key otherwise: one domain, the READY as before)
        def fab(loc):
            return {"fabric": loc.fabric} if self.fabric_known and loc is not None else {}

        locs = [{"id": q.loc_id, "name": q.name, "role": q.role, "node": q.node, "device": q.device, **fab(q.loc),
                 **self._epoch_meta(q), **self._boot_meta(p, q), **self._ps_loc(p, q)}
                for q in self.by_loc.values()]
        hosts = [{"id": loc.id, "node": node} for node, loc in self.host_locs.items()]
        arenas = [{"idx": a.idx, "owner": a.owner.name, "owner_loc": a.owner.loc_id, "node": a.node, "size": a.size,
                   "blob": a.blob, "num_slots": a.num_slots, "base": a.base,
                   "nic": self._arena_nic(a.owner, p), **({"unified": a.unified} if a.unified else {}),
                   # its owner's DRAM registration pieces: a reader or writer with another carving cuts its rows there
                   **({"nic_bounds": (a.owner.nic or {})["dram_bounds"]} if (a.owner.nic or {}).get("dram_bounds")
                      else {}),
                   **({"gang": [m.idx for m in a.members], "layout": a.owner.layout} if isinstance(a, Gang) else {}),
                   **({"regions": a.regions, "mirror": a.mirror} if getattr(a, "regions", None) else {}),
                   **fab(self.host_locs.get(a.node)), **self._epoch_meta(a.owner), **self._boot_meta(p, a.owner),
                   **self._hs_meta(p, a), **self._gens_meta(a), **self._mem_meta(a)}
                  for a in self.arenas]
        own = [a.idx for a in self.arenas if a.owner is p]
        # readable instances: what a ctx rank needs to read and gather their GPU slices; no key without one
        vram = {str(ms[0].loc_id): {"name": name, "layout": ms[0].layout,
                                    "members": [{"name": m.name, "nic": m.nic, **self._epoch_meta(m),
                                                 **self._boot_meta(p, m)} for m in ms]}
                for name, ms in sorted(self.instances.items())
                if ms[0].loc is not None and ms[0].loc.readable and not head_slices(ms[0])}
        # the generation nodes when the GPU locations do not name them all (an attention-TP instance's location names
        # its leader's node only): a ctx rank reaches every one's host over the NIC. No key when they do (DEP)
        named = {q.node for q in self.by_loc.values() if q.role == "gen"}
        return {"t": P.READY, "loc": p.loc_id, "node": p.node, "locs": locs, "hosts": hosts, "arenas": arenas,
                **({"instance_vram": vram} if vram else {}),
                **({"gen_nodes": sorted(self.gen_nodes)} if self.gen_nodes != named else {}),
                "own_arena": own[0] if own else None, "tpb": self.cfg.tokens_per_block,
                "fa_lg": self.fa_lg, "win_lg": self.win_lg,
                "win_blocks": int(self.cfg.win_blocks[0]) if self.cfg.win_blocks else 0,
                "copies": bool(self.cfg.policy.copies), "ctx_pool": bool(self.ctx_pool), **self._gen_rest(p),
                **({"move_deadline_s": self.cfg.policy.move_deadline_s} if self.cfg.policy.move_deadline_s > 0 else {}),
                **({"move_stale_s": self.cfg.policy.move_stale_s}
                   if p.declares(P.CAP_MOVES_SURVIVE) and self.cfg.policy.move_stale_s is not None else {}),
                **({"report_cached": True} if p.role == "ctx" and self.core.reads_cached else {}),
                **({"claim_id": True} if p.declares(P.CAP_CLAIM_ID) else {}),
                **({"writes_peers": True} if self.cfg.policy.one_pool and p.declares(P.CAP_OWN_ARENA) else {}),
                **self._admit_ready(p),
                **({"gen_low": float(self.core.low_watermark(p.loc))} if p.declares(P.CAP_ROOM_EDGE) else {}),
                **({"tier_sid_words": True}  # (its tier's pages, or the peer tier pages it reads: tiermembers.py)
                   if self.cfg.policy.tier_sid_words and p.declares(P.CAP_PAGE_TOKENS) else {}),
                **self._ctx_hold_ready(p), **self._instance_ready(p), **self._ps_ready(p)}

    @staticmethod
    def _arena_nic(owner, reader):
        """The NIC metadata a reader of ``owner``'s arena connects to: its agent's, or a host daemon's on one of its
        rails (one per rail: readers on GPUs of even ordinal get the first, odd the second, so both carry traffic)."""
        nic = owner.nic or {}
        rails = nic.get("rails")
        if not rails:
            return nic.get("meta")
        return rails[max(int(reader.device), 0) % len(rails)]["meta"]

    def _hostd_ready(self, p) -> dict:
        """A host daemon's READY: its node, its node's host location, its arena's index and how the directory carved
        it (slots and page bytes per layer group, one after another like a whole-head rank's arena; or unified
        chunks): the daemon checks that the slots fit its bytes. An empty daemon (``--allow-empty``): no arena,
        nothing carved (``empty``)."""
        pb = {str(lg): b for lg, b in self.page_bytes.items()}
        if p.arena is None:
            loc = self.host_locs.get(p.node)
            return {"t": P.READY, "node": p.node, "host_loc": None if loc is None else loc.id, "arena": None,
                    "carve": {"num_slots": {}, "page_bytes": pb, "unified": None, "bytes": 0}, "empty": True}
        ar = next(a for a in self.arenas if a.owner is p)
        used = (ar.cap_bytes(self.page_bytes) if ar.chunks is not None
                else sum(n * self.page_bytes[lg] for lg, n in ar.num_slots.items()))
        return {"t": P.READY, "node": p.node, "host_loc": self.host_locs[p.node].id, "arena": ar.idx,
                "carve": {"num_slots": {str(lg): n for lg, n in ar.num_slots.items()}, "page_bytes": pb,
                          "unified": ar.unified, "bytes": int(used),
                          **({"regions": ar.regions, "mirror": ar.mirror} if ar.regions else {})}}

    def _ctx_hold(self, p) -> bool:
        return p.role == "ctx" and p.reclaim and self.ctx_pool and self.cfg.policy.ctx_hold

    def _ctx_hold_ready(self, p) -> dict:
        """ctx_hold, for such a ctx rank's READY: it drops offered units on its pool thread when its free pages fall
        below its demand (its offer comes as changes). Absent: off."""
        if not self._ctx_hold(p):
            return {}
        self.offer_units.pop(p.name, None)  # (a rank that is (again) ready holds no offer)
        return {"ctx_hold": True}

    def _gen_rest(self, p) -> dict:
        """Local reclaim, for a gen rank's READY: its low watermark (a fraction of its FA pool) and the reserve
        its holds leave free (bytes); what it may drop on its own comes in ORDERS "offer". Absent: off."""
        pc = self.cfg.policy
        if p.role != "gen" or not (pc.gen_rest_reserve > 0 or pc.gen_offer > 0 or pc.gen_flip_ready):
            return {}
        if pc.gen_flip_ready:  # (its secondary copies only, as changes; a rank that is (again) ready holds no offer)
            self.offer_units.pop(p.name, None)
            return {"gen_rest": {"low": float(self.core.low_watermark(p.loc)), "reserve": 0.0, "flip_ready": True}}
        return {"gen_rest": {"low": float(self.core.low_watermark(p.loc)), "reserve": float(pc.gen_rest_reserve)}}

    def _offer(self, p, now, out) -> None:
        """Local reclaim: the units rank p (gen; ctx with ctx_hold) may drop on its own (core offer), sent when they
        changed: ORDERS "offer" = {"secondary": how many units first are secondary copies, "lens": slots per unit,
        "slots": all, in drop order}. The rank replaces its offer with it. ctx_hold: as changes (_offer_changes)."""
        if self._ctx_hold(p) or (p.role == "gen" and self.cfg.policy.gen_flip_ready):
            self._offer_changes(p, now, out)
            return
        units = self.core.offer(p.loc, now)
        if not units and p.name not in self.offer_sent:
            return
        lens, slots, nsec = [], [], 0
        for kind, cs in units:
            sl = [int(v) for c in cs for v in (c.slots if c.slots is not None else ())]
            if not sl:
                continue
            nsec += kind == "secondary"
            lens.append(len(sl))
            slots += sl
        packed = P.pack(slots)
        if self.offer_sent.get(p.name) == packed:
            return
        self.offer_sent[p.name] = packed
        self._offer_went(p.name, "fa", now)
        out.append((p.name, {"t": P.ORDERS, "offer": {"secondary": nsec, "lens": P.pack(lens), "slots": packed}}))

    def _snap_offer(self, p, now, out) -> None:
        """A ctx rank that declares CAP_SNAP_OFFER: the superseded snapshots it may drop on its own (core snap_offer),
        sent when they changed: ORDERS "snap_offer" = {"lens": window slots per snapshot, "slots": all, oldest use
        first}. The rank replaces its offer with it."""
        sns = self.core.snap_offer(p.loc, now)
        sent = self.__dict__.setdefault("snap_offer_sent", {})
        if not sns and p.name not in sent:
            return
        lens, slots = [], []
        for sv in map(self.core.snap_view, sns):
            lens.append(len(sv.slots))
            slots += [int(v) for v in sv.slots]
        packed = P.pack(slots)
        if sent.get(p.name) == packed:
            return
        sent[p.name] = packed
        self._offer_went(p.name, "snap", now)
        out.append((p.name, {"t": P.ORDERS, "snap_offer": {"lens": P.pack(lens), "slots": packed}}))

    def _offer_changes(self, p, now, out) -> None:
        """ctx_hold (and gen_flip_ready, a gen's secondary copies): the offer covers every pool unit worth dropping on the ctx GPU, so it goes as changes, the work
        that of the units that changed: ORDERS "offer" = {"changes": 1, "drop": ids of the units gone or changed,
        "ids" / "secondary" (0 / 1) / "lens" of the units new or changed, "slots": theirs, in drop order}. A unit is a
        run's offered copies there (id: 2 x the run's id, + 1 for its secondary copies); it changed when its copies
        did (a local drop cut it, a read took part of it)."""
        sent = self.offer_units.setdefault(p.name, {})
        cur, add = {}, []
        for kind, cs, run in self.core.offer(p.loc, now, runs=True):
            uid = 2 * int(self.core.run_id(run)) + (kind == "secondary")
            sig = tuple((c.a, c.b) for c in cs)
            cur[uid] = sig
            if sent.get(uid) != sig:
                add.append((uid, kind, cs))
        drop = [u for u, sig in sent.items() if cur.get(u) != sig]
        if not add and not drop:
            return
        ids, sec, lens, slots = [], [], [], []
        for uid, kind, cs in add:
            sl = [int(v) for c in cs for v in (c.slots if c.slots is not None else ())]
            if not sl:
                cur.pop(uid, None)  # (nothing the rank could drop: not sent, so not held as sent either)
                continue
            ids.append(uid)
            sec.append(int(kind == "secondary"))
            lens.append(len(sl))
            slots += sl
        self.offer_units[p.name] = cur
        self._offer_went(p.name, "fa", now, True)
        self.counters["offer_units_added"] += len(ids)
        self.counters["offer_units_dropped"] += len(drop)
        out.append((p.name, {"t": P.ORDERS, "offer": {"changes": 1, "drop": drop, "ids": ids, "secondary": sec,
                                                      "lens": P.pack(lens), "slots": P.pack(slots)}}))

    def _on_peer(self, name, msg, now, out):
        q = self.by_loc.get(int(msg["loc"]))
        if q is not None and q.instance and msg.get("member") is not None:  # (a context member reads its peer member)
            q = self.instances[q.instance["name"]][int(msg["member"])]
        out.append((name, {"t": P.PEER_EXPORT, "loc": int(msg["loc"]), "export": q.export if q else None,
                           "nic": q.nic if q else None, "name": q.name if q else None, **self._epoch_meta(q),
                           **self._boot_meta(self.parts.get(name), q, "export_boot")}))

    def _on_bye(self, name, msg, now, out):
        self.counters["bye"] += 1
        p = self.parts.get(name)
        if p is None:
            return
        if self.core is None:
            del self.parts[name]  # (before the build: it is counted again when it says hello)
            return
        self._lose(p, "bye", now, out)

    # ------------------------------------------------------------------------------------------ worker loss
    def _lose(self, p, why, now, out):
        """Participant `p`'s process is gone (``why``: bye, silent, rehello). Everything it held for the directory is
        dropped: its GPU's copies and snapshots and its host arena's share of its node (the core cuts every chain at
        its first lost block, so copies elsewhere past it go too); the moves it ran or that read or write those bytes
        are given up; the requests registered on it end; admits waiting on it are looked up again."""
        if p.lost or self.core is None:
            if p.lost and self._waiting(p):
                self._rejoin_left(p, "bye")  # (a member waiting for its group's rejoin left again)
            return
        if p.instance:
            # the members of an attention-TP instance live and die together (their collectives tie them): the whole
            # instance, its pages and its host domain, is lost with any one of them
            self.tp_ready_seen.pop(p.instance["name"], None)
            self.tp_go_sent.pop(p.instance["name"], None)
            ms = self.instances.get(p.instance["name"], [p])
            for m in ms:
                m.lost = True
            p = ms[0]
            self.counters["instance_lost"] += 1
        p.lost = True
        self.counters["rank_lost"] += 1
        self.counters[f"rank_lost_{why}"] += 1
        if p.role == P.HOSTD:
            self.counters[f"hostd_lost_{why}"] += 1
        print(f"[atrium-svc] {'HOST DAEMON' if p.role == P.HOSTD else 'RANK'} LOST {p.name} ({why})", flush=True)
        core = self.core
        team = self.instances.get(p.instance["name"], [p]) if p.instance else [p]
        for m in team:  # (the pages of its given-up claims went with the process)
            m.given_up_pages, m.given_up_claims = 0, {}
        dead = {ar.idx for ar in self.arenas if ar.owner in team}
        # (before the drops cut the leases of the plans that read them)
        self._void_readers(p, out, arenas=dead, why="rank_lost" if p.role == "gen" else None)
        self._note_reads(p, dead)
        for mid, (mv, dst_slots, ex) in list(self.moves.items()):
            if ex in team and mid in self.part_of:
                # it ran one part of a split move: the move is given up now while its other parts may still write
                # (its destination stays out of the room until its last part ends); the part ends as failed, unless
                # its writer reports it across its restart (hungmoves.keep_lost_writer: kept, like a hung part, until then)
                self._unlist_move(self.moves, mid)
                self.counters["rank_lost_moves"] += 1
                hungmoves.give_up_split(self, self.part_of[mid], out)
                if not hungmoves.keep_lost_writer(self, mid, (mv, dst_slots, ex), now, out):
                    self._part_done(mid, False, out)
            elif ex in team:
                # it ran the move: given up for its source; its destination goes back now, as nobody will report the
                # move, unless its writer reports it across its restart (hungmoves.keep_lost_writer: kept until then)
                self._unlist_move(self.moves, mid)
                self._route(core.abort(mv), out)
                if dst_slots is not None and not hungmoves.keep_lost_writer(self, mid, (mv, dst_slots, ex), now, out):
                    self._free_host(self.fa_lg if mv.kind == "fa" else self.win_lg, dst_slots)
                self._aborted.append(mid)
                self.counters["rank_lost_moves"] += 1
            elif (mv.src.id == p.loc_id or mv.dst.id == p.loc_id or self._in_arenas(dst_slots, dead)
                  or self._in_arenas(self._src_slots(mv) if mv.src.kind == "host" else None, dead)):
                # it reads or writes the lost bytes: given up in the directory now; its executor's DONE frees its
                # destination (the core's complete / abort of it do nothing any more). A split move's part: the
                # whole move, its destination out of the room until its last part ends
                if mid in self.part_of:
                    hungmoves.give_up_split(self, self.part_of[mid], out)
                else:
                    self._route(core.abort(mv), out)
                self.counters["rank_lost_moves"] += 1
        hungmoves.give_up_lost_parts(self, dead, out)
        if self.hung_moves:
            hungmoves.keep_hung_of(self, team, now)  # (its hung moves too: kept for move_stale_s at most)
        for sid in [sid for sid, x in self.secures.items() if x[2] is p]:
            self._secure_done(sid, False, out)
        names = {m.name for m in team}  # (lease_at_read: the probes of its queued requests)
        for key in [k for k in self.probes if k[0] in names]:
            self._unadvise(key)
        waits = []
        for mv, t0 in self.slot_waits:
            if (mv.src.id == p.loc_id or mv.dst.id == p.loc_id
                    or self._in_arenas(self._src_slots(mv) if mv.src.kind == "host" else None, dead)):
                self._route(core.abort(mv), out)
                self._aborted.append(mv.id)
            else:
                waits.append((mv, t0))
        self.slot_waits = waits
        self._disown(p, dead)  # (after the moves into its arenas were given up above: they are found by their slots)
        orders, ended = core.drop_location(p.loc, now=now)[:2] if p.loc is not None else ([], [])
        # (a member arena's node may have no host location: an instance without a host domain, no_domain in _build)
        for node in sorted({ar.node for ar in self.arenas if ar.idx in dead} & self.host_locs.keys()):
            host = self.host_locs[node]
            o2, _, _ = core.drop_location(host, lambda x: self._in_arenas_mask(x.slots, dead), now=now)
            orders += o2
            self._route(core.set_capacity(host, self._cap_dict(self._host_cap(node))), out)
        lost_b = cut_b = 0
        for d in [d for d in orders if hasattr(d, "loc")]:  # (Drops: a settle's drop sends the P tier's Moves too)
            if d.loc is p.loc:
                lost_b += d.nbytes
            elif d.loc.kind == "host" and d.slots is not None and len(d.slots):
                m = self._in_arenas_mask(d.slots, dead)
                f = float(np.mean(m)) if m is not None else 0.0
                lost_b += d.nbytes * f
                cut_b += d.nbytes * (1.0 - f)
            else:
                cut_b += d.nbytes
        self.counters["rank_lost_bytes"] += int(lost_b)
        self.counters["rank_lost_cut_bytes"] += int(cut_b)
        if self._mx is not None:
            self._mx.count(self._mx.counter_id("rank_lost"), 1)
            self._mx.count(self._mx.counter_id("rank_lost_bytes"), int(lost_b))
            self._mx.count(self._mx.counter_id("rank_lost_cut_bytes"), int(cut_b))
        self._route(orders, out)
        gone = set(ended)
        for key, rs in list(self._landing.items()):  # (ended requests whose plan the lost group still landed)
            if rs[0].ctx in team:
                del self._landing[key]
                for r in rs:
                    self._route(core.release(r.lease), out)
                    r.lease = None
        for r in list(self.reqs.values()) + list(self.orphans.values()):
            if r.ctx is p:
                r.ctx_freed = True  # (no CTX_FREE will come)
                if r.pending_claim is not None:  # (a gen's claim waits for a prefill report that will not come)
                    self._given_up(r, "ctx lost")
            elif r.pending_claim is not None and r.pending_claim[0] is p:
                r.pending_claim = r.gen_done_pending = None
                self._claims_waiting.pop(r, None)
            if r.core_ref in gone:
                r.finished = True
                r.claim_deadline = None
                r.lease = r.deferred = None
                self.counters["rank_lost_reqs"] += 1
            if r.finished and r.ctx_freed:
                self._forget(r)
            if r.core_ref in gone:
                self._dedupe_release(r.core_ref, now, out, "lost")
        for key in [x for x in self.claimed_early if x[0] == p.name]:  # (claimed first: no report will come)
            del self.claimed_early[key]
            self.counters["claim_early_ctx_lost"] += 1
        self._unpark(lambda n, m: n == p.name, "lost", now)
        for ref in list(self.dd_parked):
            self.dd_parked[ref] = [(n, m) for n, m in self.dd_parked[ref] if n != p.name]
            if not self.dd_parked[ref]:
                del self.dd_parked[ref]
        self._retry_parked(now, out)  # (looked up again: the lost copies are not offered any more)

    def _disown(self, p, dead) -> None:
        """Moves still running into arenas ``dead`` (their process ``p`` is lost) free no slot there when they end
        (LOST_SLOT): the arena's allocator starts afresh when a process of its name says hello. It hands out none of
        theirs before they end (_note_open)."""
        for table in (self.moves, self.hung_moves):  # (a hung move's "ended" frees its destination too: hungmoves.py)
            for mid, (mv, ds, ex) in list(table.items()):
                m = self._in_arenas_mask(ds, dead)
                if m is not None and any(m):
                    self._note_open(("move", mid), mv.dst.id, p, ds, dead, mv.kind)
                    table[mid] = (mv, np.where(m, LOST_SLOT, ds), ex)
                    self.counters["lost_arena_moves_in_flight"] += 1
        for sp in self.split_moves.values():
            m = self._in_arenas_mask(sp["dst"], dead)
            if m is not None and any(m):
                sp["dst"] = np.where(m, LOST_SLOT, sp["dst"])

    def _drop_lost(self, p, packed, now, out, runs=None):
        """Rank p could not keep the pages it reported (taking a finished request's cache over failed, or it declined
        it): the directory forgets its copies on them, cutting their chains there (core drop_location on those
        slots; ``runs``: only theirs, another chain may own the pages). The drops of those very copies are not sent back:
        the engine freed the pages and may reuse them."""
        lost = {int(x) for x in P.unpack(packed).tolist() if int(x) >= 0}
        self.counters["lost_reports"] += 1
        if not lost or self.core is None:
            return
        self._void_released(p, out, "fa", lost)
        self._waiting_lost(p, lost, now, out, runs)
        pages = next((int(x["num_slots"]) for x in p.groups if x.get("window") is None), 0)
        orders, _, _ = self.core.drop_location(p.loc, lost_blocks(lost, pages), now=now, runs=runs)
        keep = []
        for d in orders:
            if hasattr(d, "loc") and d.loc is p.loc and d.kind == "fa" and d.slots is not None:  # (a Move passes)
                kept = [-1 if int(v) in lost else int(v) for v in np.asarray(d.slots).tolist()]
                if all(v < 0 for v in kept):
                    self.counters["lost_blocks_dropped"] += d.b - d.a
                    continue
                d.slots = np.array(kept, np.int64)  # (-1: not sent, _route_drop)
            keep.append(d)
        self._route(keep, out)
        if self.counters["lost_reports"] <= 20:
            print(f"[atrium-svc] PAGES LOST on {p.name}: {len(lost)} slots reported, "
                  f"{self.counters['lost_blocks_dropped']} blocks dropped so far", flush=True)
