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
"""Groups of processes that each hold a part of every block, as one location: the member ranks of an attention-TP
(TEP / TP) generation server, which hold head slices, and the pipeline stages of a context server, which hold the
layers of their stage.

A member says hello with ``instance = {"name", "member", "members"}`` and ``kv_logical = {layer group: logical page
bytes}``, the whole block's (its own ``groups`` page bytes are its part's). Every member of a group is counted in
``--expect``; the group is one location whose capacity is the members' common slot count (they hand out the same
slot ids) x the whole block, led by member 0: orders go to it, and only its FREE (in whole-block bytes) counts.

An attention-TP generation instance (role gen); the service:

- makes the instance one core location (``device`` None), with capacity = the members' common slot count (the
  engine's pool size is the same on every rank) x the logical page bytes; member 0 is the leader: orders for the
  location go to it, and only its FREE / CLAIM / GEN_DONE count;
- carves the members' host arenas whole-head, as plain host arenas of their nodes (a member carved its own arena in
  head-slice slots, members times smaller), shared by every writer of those nodes' host memory;
- with ``--instance-main ctx`` (the default) the instance claims, holds and is read nothing: its location is
  ``sealed`` and not readable, and the main copy stays on the ctx side;
- with ``--instance-main gen`` the instance claims the hand-off and holds the prompt: its location is ``sliced`` (its
  copies are head slices: whole-head ctx ranks gather them over the NIC, and its units move only into host memory) and
  readable. A move out of it is one part per member (``spillparts._route_member_parts``): each member writes its part of
  every buffer of every block at that part's place in the whole-head host slot, so the slot holds the whole block and
  any whole-head rank reads it as it is. The instance's demotion targets are the host locations of all its members'
  nodes (one ``machine``: ``host_same_node``). What this needs is checked at the build (``check_gen_instances``).

A head-slice context instance merges its members' nodes into one host domain (one node id), whose host
location is ``sealed`` and ``exclusive`` to the instance, carved as a **gang**: block slot s is slot s of every
member's arena, each member writing its own head slice there (no bytes cross a node or a NUMA node). One allocator per
lifecycle over the members' common slot count hands the gang's slots out (the members' arenas are sized per NUMA node
and differ: allocators of their own would hand out different ids for the same calls); a gang slot id is a global slot
of the gang's own arena index.

A context group (role ctx: the stages of one pipeline-parallel context server): its leader (stage 0) admits, reports
prefills and frees requests; every member lands its own part of a plan's loads and reports it (LANDED ``members``:
the lease is released once that many reports came, failed or not); lookups do not read the location (no
reader gathers its parts) and nothing moves out of it (``sealed``, with no location exclusive to it), so what rests
there is dropped when room is needed. Its members carry no host arena. Lost together, it comes back, empty, once
every member has said hello again (``_group_rejoin``); an attention-TP instance does not rejoin.

Deployments without instance members or groups never reach this module.
"""

import collections
from typing import Dict, List, Optional

import numpy as np

from atrium.blocks import Layout
from atrium.service import protocol as P

__all__ = ["Gang", "Hist", "Instances", "check_tp_ctx", "domain_nodes", "gangs", "group_instances",
           "head_slices", "whole_buffers"]


class Hist:
    """Latency samples (ms) of one instance measurement: count and p50 / p90 / p99 / max of the last 8,192."""

    def __init__(self):
        self.v = collections.deque(maxlen=8192)
        self.n = 0
        self.max = 0.0

    def add(self, ms: float) -> None:
        self.v.append(float(ms))
        self.n += 1
        self.max = max(self.max, float(ms))

    def summary(self) -> dict:
        return self.summarize(self.n, self.max, np.fromiter(self.v, float))

    @staticmethod
    def summarize(n: int, mx: float, a) -> dict:
        """The summary of ``n`` samples whose longest is ``mx`` and whose latest are ``a`` (an array)."""
        if not n:
            return {"n": 0}
        return {"n": n, "p50": round(float(np.percentile(a, 50)), 3), "p90": round(float(np.percentile(a, 90)), 3),
                "p99": round(float(np.percentile(a, 99)), 3), "max": round(mx, 3)}


class Gang:
    """The host memory of a head-slice context instance's domain, shaped like the service's ``Arena`` for its readers:
    ``alloc[lg]``,
    ``num_slots``, ``owner`` (the leader), ``node`` (the domain), ``idx`` (its own arena index for global slots)."""

    __slots__ = ("idx", "owner", "node", "members", "alloc", "num_slots", "chunks", "unified", "size", "blob", "base",
                 "instance")

    def __init__(self, idx: int, owner, node: int, members: List[object], instance: str, make_alloc):
        self.idx, self.owner, self.node, self.members, self.instance = idx, owner, node, list(members), instance
        if any(a.chunks is not None for a in members):
            raise ValueError(f"instance {instance}: members need split host arenas (TRTLLM_ATRIUM_HOST_UNIFIED=0)")
        lgs = set.intersection(*(set(a.num_slots) for a in members))
        self.num_slots = {lg: min(a.num_slots[lg] for a in members) for lg in lgs}
        # one allocator over the common slot count (the members' own allocators are never used)
        self.alloc = {lg: make_alloc(n) for lg, n in self.num_slots.items()}
        self.chunks = None
        self.unified = None
        self.size = sum(a.size for a in members)
        self.blob = None
        self.base = 0


def group_instances(parts) -> Dict[str, List[object]]:
    """{instance name: members in member order} of the participants that said hello as instance members; checks that
    every member of each instance is there, once."""
    out: Dict[str, List[object]] = {}
    for p in parts:
        if p.instance:
            out.setdefault(p.instance["name"], []).append(p)
    for name, ms in out.items():
        n = int(ms[0].instance["members"])
        got = sorted(int(m.instance["member"]) for m in ms)
        if got != list(range(n)) or any(int(m.instance["members"]) != n for m in ms):
            raise ValueError(f"instance {name}: members {got} of {n}")
        if len({m.role for m in ms}) != 1:
            raise ValueError(f"instance {name}: members of different roles")
        if ms[0].role == "ctx":  # (a ctx group says how its members split a block: protocol CAP_SLICES)
            split = {m.declares(P.CAP_SLICES) for m in ms}
            if len(split) != 1 or next(iter(split)) not in P.CTX_GROUP_SLICES:
                raise ValueError(f"ctx group {name}: its members declare slices {sorted(map(str, split))}; every member "
                                 f"of a ctx group declares one of {list(P.CTX_GROUP_SLICES)}, the same")
        ms.sort(key=lambda m: int(m.instance["member"]))
    return out


def domain_nodes(hosts: List[str], instances: Dict[str, List[object]]) -> Dict[str, int]:
    """Node id of every host: one per host, except that the hosts of one instance share one (its host domain).
    Without instances: host i of the sorted list is node i (as always)."""
    if not instances:
        return {h: i for i, h in enumerate(hosts)}
    group_of = {}
    for name, ms in sorted(instances.items()):
        hs = sorted({m.host for m in ms})
        for h in hs:
            if h in group_of and group_of[h] != hs[0]:
                raise ValueError(f"host {h} serves two instances")
            group_of[h] = hs[0]
    node_of, nxt = {}, 0
    for h in hosts:
        lead = group_of.get(h, h)
        if lead in node_of:
            node_of[h] = node_of[lead]
            continue
        node_of[lead] = node_of[h] = nxt
        nxt += 1
    return node_of


def head_slices(p) -> bool:
    """A member of a ctx group whose members hold head slices (protocol CAP_SLICES SLICES_HEADS: an attention-TP
    context instance)."""
    return bool(p.instance) and p.role == "ctx" and p.declares(P.CAP_SLICES) == P.SLICES_HEADS


def gangs(p) -> bool:
    """Whether group member ``p``'s host arena joins its group's host domain (a gang): a head-slice context member
    (each member's slices in its own arena). An attention-TP generation member's arena is a plain whole-head arena of
    its node."""
    return head_slices(p)


def whole_buffers(layout_doc) -> Dict[int, list]:
    """{layer group: [[(buffer id, whole bytes)] per pool, in slot order]} of a rank's layout document (an
    attention-TP member's head slices: each buffer's bytes times its heads), the form two ranks compare to know that a
    whole-head slot means the same bytes on both."""
    out = {}
    for lg, doc in (layout_doc or {}).items():
        lay = Layout.from_doc(doc)
        by = {l.layer: l.heads * l.row_bytes for l in lay.layers}
        out[int(lg)] = [[(int(i), int(by[i])) for i in pl.layers] for pl in lay.members[0].pools]
    return out


def check_tp_ctx(parts, insts) -> None:
    """A pool with head-slice context groups holds every copy in their head partition: every GPU
    participant is a member of such a group of one size, and no host daemon carves whole blocks. Anything else is
    refused with the reason."""
    ctx = [ms for ms in insts.values() if head_slices(ms[0])]
    if not ctx:
        return
    sizes = {len(ms) for ms in ctx}
    others = sorted(p.name for p in parts if not head_slices(p))
    if len(sizes) > 1 or others:
        from atrium.service.facts import Refusal  # (the build refuses the deployment, not a hello)

        raise Refusal(f"attention-TP context instances of sizes {sorted(sizes)} with other participants {others}: "
                      "a pool holds one head partition: every GPU worker a context instance's "
                      "member of one size, the generation servers out of the pool (--gen none), no host daemons")


class Instances:
    """A mixin of ``AtriumService`` (service.py): what the service tells and decides of instances and groups."""

    def _instance_readable(self, ms) -> bool:
        """An instance's GPU pages are read by whole-head ctx ranks: the main copy on the instance, a gen instance,
        and every member's KV pools registered with its NIC agent (its NIC description lists them) and its layout
        described (the ctx ranks gather the slices by it). With the main copy on the instance the build refuses an
        instance that is not (``check_gen_instances``). With ``--validate-export-epoch`` a read of it is granted only
        under every member's epoch (service/epochs.py, "Groups")."""
        return bool(self.instance_main == "gen" and ms and ms[0].role == "gen"
                    and all(m.layout and (m.nic or {}).get("vram") and (m.nic or {}).get("pools") for m in ms))

    def check_gen_instances(self, parts, insts) -> None:
        """With the main copy on the attention-TP generation instances (``--instance-main gen``), what that needs,
        refused at the build with the reason (never served degraded):

        - every member's GPU pages readable: its layout described and its KV pools registered with its NIC agent (the
          ctx ranks read the slices over the NIC and gather them);
        - every whole-head GPU rank declares its KV layout (``layout``, TRTLLM_ATRIUM_KV_LAYOUT=1) and it is the
          instance's whole block: the same buffers in each pool, in the same order, of the members' bytes times their
          heads. The members write a unit out whole by it, and those ranks read and write host slots by their own;
        - and, once the arenas are known (``check_gen_hosts``), host memory on the instance's nodes."""
        from atrium.service.facts import Refusal  # (the build refuses the deployment, not a hello)

        if self.instance_main != "gen":
            return
        gens = [(name, ms) for name, ms in sorted(insts.items()) if ms[0].role == "gen"]
        if not gens:
            return
        whole = [p for p in parts if not p.instance and p.role in ("ctx", "gen")]
        for name, ms in gens:
            for m in ms:
                if not m.layout:
                    raise Refusal(f"--instance-main gen: {m.name} of instance {name} describes no layout of its head "
                                  "slices, so no ctx rank can gather them")
                nic = m.nic or {}
                if not (nic.get("vram") and nic.get("pools")):
                    raise Refusal(f"--instance-main gen: {m.name} of instance {name} has not registered its KV pools "
                                  "with its NIC agent, so no ctx rank can read its pages")
            want = whole_buffers(ms[0].layout)
            for p in whole:
                if not p.layout:
                    raise Refusal(f"--instance-main gen: {p.name} declares no KV layout (TRTLLM_ATRIUM_KV_LAYOUT=1 on "
                                  f"every rank), so the whole blocks the members of {name} write cannot be checked "
                                  "against its own")
                got = whole_buffers(p.layout)
                if got != want:
                    lg = next((g for g in sorted(set(got) | set(want)) if got.get(g) != want.get(g)), None)
                    raise Refusal(f"--instance-main gen: {p.name}'s KV layout differs from the whole block of instance "
                                  f"{name} (layer group {lg}: {got.get(lg)} against {want.get(lg)}); its host slots "
                                  "and the members' would not mean the same bytes")

    def check_gen_hosts(self, insts) -> None:
        """With the main copy on the instances: host memory in the pool on each instance's nodes (its demotion
        targets), else every unit under pressure would be dropped. Refused at the build with the reason."""
        from atrium.service.facts import Refusal

        if self.instance_main != "gen":
            return
        for name, ms in sorted(insts.items()):
            if ms[0].role == "gen" and not any(self.arenas_of_node.get(m.node) for m in ms):
                raise Refusal(f"--instance-main gen: no host memory of instance {name}'s nodes is in the pool (no "
                              "member and no host daemon there has an arena), so its units would be dropped under "
                              "pressure instead of demoted")

    def _feature_table(self, insts) -> None:
        """Capability negotiation's report: one ``feature | on/off | reason`` line per feature an
        instance changes, printed once at build. Nothing without instance members."""
        rows = []
        for name, ms in sorted(insts.items()):
            if head_slices(ms[0]):
                rows.append((f"context_instance@{name}", "on",
                             f"{len(ms)} members in lockstep: the leader decides, every member applies it at the same "
                             "points; " + ("they keep nothing after the hand-off and no copy is read from their HBM"
                                           if self._own_ctx(ms[0]) else
                                           "every member lands, holds and moves its own head slices; other context "
                                           "instances read them member to member")))
                rows.append((f"host_domain@{name}", "off" if name in self.no_domain else "on",
                             "a gang of the members' own arenas (each member's slices over its own C2C)"
                             if name not in self.no_domain else
                             f"{', '.join(self.no_domain[name])} registered no host arena"))
                continue
            if ms[0].role == "ctx":
                rows.append((f"ctx_group@{name}", "on",
                             f"{len(ms)} processes of one ctx server, each holding its part of every block: one "
                             f"location led by {ms[0].name}; each member reports its landings; lookups do not read "
                             "it and nothing moves out of it"))
                continue
            if self.instance_main == "ctx":
                rows.append((f"main_on_instance@{name}", "off",
                             "instance_main ctx: the main copy stays on the ctx side; the instance neither claims, "
                             "holds, spills nor is read"))
                rows.append((f"host_arenas@{name}", "on" if any(m.arena for m in ms) else "off",
                             "its members' arenas are host arenas of the gen nodes, written and read whole-head by "
                             "the ctx ranks over the NIC"))
                continue
            rows.append((f"host_arenas@{name}", "on" if any(m.arena for m in ms) else "off",
                         "its members' arenas are host arenas of the gen nodes, carved whole-head: the ctx ranks "
                         "and the members write whole blocks there"))
            rows.append((f"main_on_instance@{name}", "on",
                         "the instance claims the hand-off and holds the prompt"
                         + ("; finished prompts stay in its HBM (gen pool)" if self.gen_pool else "")))
            rows.append((f"read_gpu@{name}", "on",
                         "ctx ranks read the members' head slices from their HBM over the NIC into a staging store "
                         "and gather them into whole pages"))
            rows.append((f"demote_whole@{name}", "on",
                         "under pressure its members write a unit out whole into the host memory of its nodes, each "
                         "member its part of every buffer at that part's place (one part per member, paced)"))
        self.features = rows
        for f, state, why in rows:
            print(f"[atrium-svc] feature | {f} | {state} | {why}", flush=True)

    def _instance_ready(self, p) -> dict:
        """For a member of an attention-TP instance or a ctx group: its group, its leader and the gang arena of its
        host domain (gang slot s = slot s of its own arena; a ctx group has none). Absent for every other rank."""
        if not p.instance:
            return {}
        ms = self.instances[p.instance["name"]]
        gang = next((a.idx for a in self.arenas if isinstance(a, Gang) and a.instance == p.instance["name"]), None)
        return {"instance": {"name": p.instance["name"], "member": int(p.instance["member"]), "members": len(ms),
                             "leader": ms[0].name, "gang": gang,
                             "claims": self.instance_main == "gen" and p.role == "gen"}}

    def _leader_of(self, name: str) -> str:
        """The name a member's report about a request goes by: its group's leader's (requests are registered on the
        leader); a participant of no group: its own."""
        p = self.parts.get(name)
        return self.instances[p.instance["name"]][0].name if p is not None and p.instance else name

    def _group_mismatch(self, name, ms, logical) -> Optional[str]:
        """Why members ``ms`` of group ``name`` cannot be one location of whole blocks of ``logical`` page bytes
        ({layer group: bytes}): a member's kv_logical differs, or its fingerprint or layout differs from member 0's,
        or the layout they describe does not hold whole blocks (``atrium.blocks.Layout.validate``; its bytes against
        the engine's are the adapter's to check) (None: they can)."""
        for m in ms:
            if m.kv_logical != logical or m.fingerprint != ms[0].fingerprint or m.layout != ms[0].layout:
                return (f"{m.name}: instance {name} member layout {m.kv_logical} / {m.fingerprint} does not match "
                        f"{logical} / {ms[0].fingerprint} (or its layout differs)")
        for lg, doc in sorted((ms[0].layout or {}).items(), key=lambda kv: int(kv[0])):
            try:
                Layout.from_doc(doc).validate()
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                return f"{ms[0].name}: instance {name} layer group {lg}: {exc}"
        return None

    def _group_cap(self, ms) -> dict:
        """A group's capacity per pool: its members' common slot count (the engine hands out the same ids on every
        member) x the whole block's page bytes."""
        cap = {}
        for lg, pb in self.page_bytes.items():
            mpb = [int(next(g["page_bytes"] for g in m.groups if int(g["lg"]) == lg)) for m in ms]
            cap[self.lc_of_lg[lg]] = min(m.pool_capacity[lg] // b for m, b in zip(ms, mpb)) * pb
        return cap

    def _ready_to(self, out) -> None:
        """A READY to every participant that is part of a built location (a restart's or a group's return broadcast):
        none to a lost one. A member waiting for its group (_waiting), one whose group was lost while it stayed up, one
        that left again or went silent: its group is not built, so a READY (with its own boot) would tell it that it
        is; its READY comes when its group is back. A lost rank of its own gets its READY at its hello."""
        for q in self.parts.values():
            if not q.lost:
                out.append((q.name, self._ready_msg(q)))
        self._config_line()

    def _waiting(self, p) -> bool:
        """Participant p said hello again and waits, lost, for its group to come back (its READY comes then)."""
        return bool(p.instance) and p.name in self._rejoining.get(p.instance["name"], ())

    def _rejoin_left(self, p, why: str) -> None:
        """A member that said hello again while its group waits to come back left again (bye), or went silent past
        its timeout (the tick): its group waits for another process under its name."""
        back = self._rejoining.get(p.instance["name"])
        if back is not None and p.name in back:
            back.discard(p.name)
            self.counters[f"group_member_left_{why}"] += 1

    def _on_tp_ready(self, name, msg, now, out):
        """A head-slice context member's READY is in: once every member's is, its leader is told (GO in its next
        payload starts every member at one lockstep point, tpctx.py). A repeated READY of the same processes leaves
        them active; another cohort of boots must pass the barrier again. The stores a follower mapped at its READY
        (``locs``, ``arenas``, and with owner boots the owners and boots of their handles, ``owners``) go to its leader
        first (``tp_maps``): the leader plans a landing only from sources every member mapped, under the boots every
        member's handles map."""
        p = self.parts.get(name)
        if p is None or not p.instance:
            return
        inst = p.instance["name"]
        ms = self.instances.get(inst, [])
        if "locs" in msg and ms and int(p.instance["member"]) != 0:
            out.append((ms[0].name, {"t": "tp_maps", "member": int(p.instance["member"]),
                                     "locs": [int(x) for x in msg.get("locs") or ()],
                                     "arenas": [int(x) for x in msg.get("arenas") or ()],
                                     **({"owners": msg["owners"]} if msg.get("owners") is not None else {})}))
        seen = self.tp_ready_seen.setdefault(inst, {})
        seen[int(p.instance["member"])] = p.boot
        boots = tuple(q.boot for q in ms)
        if (len(seen) == len(ms) and all(seen[i] == boot for i, boot in enumerate(boots))
                and self.tp_go_sent.get(inst) != boots):
            self.tp_go_sent[inst] = boots
            self.counters["tp_go"] += 1
            out.append((ms[0].name, {"t": "tpgo"}))

    def _on_tp_digest(self, name, msg, now, out):
        """A follower's lockstep digests: what each of its lockstep points decided,
        relayed to its leader as they are, with its member index. The leader compares them with its own and loses the
        instance on a difference; the directory decides nothing on them."""
        p = self.parts.get(name)
        if p is None or not p.instance:
            return
        ms = self.instances.get(p.instance["name"], [])
        if ms and ms[0].name != name:
            self.counters["tp_digests_relayed"] += 1
            out.append((ms[0].name, dict(msg, member=int(p.instance["member"]))))

    def _group_rejoin(self, old, p, now, out) -> None:
        """A member of a ctx group says hello again (a new process). The group was lost with its old process, or
        before; its members wait (lost) until every one of them has said hello again, then the group comes back:
        empty, at its old location, with the capacity its members declare now, and everyone is told (READY). A member
        whose layout cannot be the location's (its kv_logical, its fingerprint) is refused; its group stays lost."""
        self._lose(old, "rehello", now, out)  # (the whole group, once)
        name = p.instance["name"]
        ms = self.instances[name]
        others = [q for q in ms if q.name != p.name] or ms
        why = self._group_mismatch(name, [others[0], p], {lg: pb for lg, pb in self.page_bytes.items()})
        if why:
            self.counters["group_rejoin_refused"] += 1
            self._refused(p.name, p, why, out)
            return
        p.node, p.loc, p.loc_id, p.lost = old.node, old.loc, old.loc_id, True
        ms[int(p.instance["member"])] = p
        self.parts[p.name] = p
        self.last_seen[p.name] = now
        self.counters["group_member_back"] += 1
        out.append((p.name, {"t": P.WELCOME, "name": p.name}))
        back = self._rejoining.setdefault(name, set())
        back.add(p.name)
        if len(back) < len(ms):
            return
        del self._rejoining[name]
        for q in ms:
            q.lost = False
        self.core.restore_location(ms[0].loc)
        self.core.set_capacity(ms[0].loc, self._group_cap(ms))  # (what its members declare now: their pools)
        self.by_loc[ms[0].loc_id] = ms[0]
        self.counters["group_rejoined"] += 1
        print(f"[atrium-svc] ctx group {name} back: {', '.join(q.name for q in ms)}", flush=True)
        self._ready_to(out)
