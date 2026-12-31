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
"""Prefix streaming, the service's part: a request's prefix is staged into the
host memory of the generation node it is bound to, its ctx may release the prefix at prefill end, and its generation
server lands the prefix itself at admission from the staged copy or the main copy, under a grant that holds both.

- READY, to a ctx that declares ``prefix_release``: each generation location whose gen declares
  ``gen_prefix_landing`` says so ("lands_prefix", with its "host", its node's identities "host_addrs" and its "server"
  id), so the ctx sets a request's k only toward a server that lands it (``_ps_loc``).
- STAGE (a ctx that declares ``prefix_release``): the core stages the blocks (core/staging.py) toward the generation
  rank the request's hints name (``gen_server``, ``gen_rank``: (server, adp_rank) as the gens declare them in their
  hello's platform, ``_gen_rank``): into the arena of its node's host daemon on its NUMA node (else the lowest NUMA
  node's, else a process's there). Where the service knows no such rank, into the host the hints name
  (``_ps_gen_host``): that of the gens of the server id ``gen_server`` where they are on one host, else the host whose
  gens' identities hold ``gen_node`` (the host of the server's address: an IP literal or a name, never compared with a
  host as a string), NUMA node 0 first. The staging moves are host -> host moves, routed and paced as every other
  (orders.py). A ctx that also declares ``stage_ctx_push`` names its request's pages of [0, b) ("ctx_slots"): a piece
  no host main copy can be staged from is pushed from them (``_route_stage_push``: its rank writes them from its GPU
  into the target arena). Once each ended, STAGED tells the ctx how far its prefix is held there.
- RELEASE: the ctx's verdict at prefill end. A release opens the request's gen-landing grant (its deadline starts) and
  its working copy of the released blocks on the ctx goes without an order.
- GEN_ADMIT (a gen that declares ``gen_prefix_landing``): the grant opens if it has not (release at receive), is
  extended to the main copies of [0, k), and GEN_PLAN names the sources in rung order. A running request's copy at a
  gen read under the post-read counter is one of them, and so is a d_yield gen's resting copy there (its engine takes
  a finished request's pages back on its own, their hold moved first): such a load is granted under its blocks'
  holds, as a plan's (epochs._read_grant), and its reader checks it after its read (a gen that declares
  ``page_tokens``, a copy at a gen with page words: under the owner's word and each page's token, "gens"). A short
  plan is counted by what holds its first missing block (``gen_admit_stop_<why>``: core grant_stop); each GEN_ADMIT
  logs one line. A retry (``retry_of``) attaches
  to the open grant, unanswered: it lands nothing (the gen keeps no landing for it and waits for no plan). "released" (the generation request says its ctx released [0, k) at prefill end) is taken as the
  release, which the ctx's RELEASE may not have brought yet (``_ps_released_by_gen``): the grant is a released one,
  and the ctx's working copy of [0, k) goes, then and again at the gen's CLAIM, so the claim never keeps a stale ctx
  copy of [0, k) readable (as the secondary copy it makes of the ctx's working copy).
- LANDED from such a gen: its rung is counted; a terminal report settles the grant (the staged copies are reclaimed at
  once, the main copies go back to the policy). A failed landing (no rung) keeps it while the router's retry may still
  come: until the retry's report, the grant's deadline, or the ctx's word that it kept the prefix (its verdict no, or
  its request's end with no release: a RELEASE comes before the CTX_FREE on the ctx's channel). Its release may reach
  the service after the gen's report (RELEASE waits behind the ctx's prefill report), so a failure before any release
  is kept too (``_ps_failed``). A released request's attempt whose landing did not serve it (it failed, the retry's
  report came, or its grant ran out) is never claimed (its gen's receive fails): its record ends once its ctx freed it,
  not at the claim time-out (``_ps_unclaimed``).
- PREFIX_RELEASED (such a ctx, when its engine tells it), else CTX_FREE "released": the blocks its engine released
  before the request ended (at prefill end, or at receive) are no copy at that ctx any more.
- PREFILL "released" (such a ctx, under the policy's release_at_prefill, which READY tells it): its engine freed
  the request's pages of [0, n) after its forward. Nothing of the request is registered at the ctx: no copy of the
  freed blocks, nor of the tail its engine hands to the gen, and its pins there go (``_ps_at_prefill``), so its
  sources at rest stay the policy's while it waits for its gen; the gen's grant, from its GEN_ADMIT to its LANDED, is
  its only hold. Its claim registers the chain at the gen first (``_ps_claim_publish``). A GEN_ADMIT that finds no
  source for it is counted (``gen_admit_short``): its landing fails, and its prompt goes back through a ctx.

The flow engages for a request only when its ctx declares ``prefix_release`` and the generation side declares
``gen_prefix_landing``; a participant that declares neither never sends these messages, and nothing here runs.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from typing import Optional

import numpy as np

from atrium.platform.topology import host_index, host_key
from atrium.service import protocol as P
from atrium.service.instance import Gang

__all__ = ["PrefixStream"]


def _own(orders, loc):
    """(the blocks of `orders`' Drops at `loc`, the other orders: a settle's drop sends the P tier's Moves too)."""
    own = [d for d in orders if hasattr(d, "loc") and d.loc is loc]
    return sum(d.b - d.a for d in own), [d for d in orders if not (hasattr(d, "loc") and d.loc is loc)]


class PrefixStream:
    """A mixin of ``AtriumService`` (service.py)."""

    def _ps_init(self) -> None:
        #: request -> its prefix stream's record: "ctx" (its ctx's name), "host" (the bound generation node's host name;
        #: None: not staged), "arena" (the staging target's index), "reported" (STAGED sent), "gen" (the gen that
        #: admitted it)
        self._ps: dict = {}
        #: (server, adp_rank) -> the name of the generation rank that declares them (``_gen_rank``)
        self._ps_ranks: dict = {}
        #: request -> k its gen said its ctx released at prefill end (GEN_ADMIT "released"), until the ctx's RELEASE
        #: comes or the request ends (``_ps_released_by_gen``)
        self._ps_rel: dict = {}
        #: (the live gens it was built from, {identity: host} of their hosts): ``_ps_gen_host``
        self._ps_hosts: tuple = ((), {})
        #: requests never claimed (``_ps_unclaimed``) whose ctx has not freed them yet: they end at its CTX_FREE
        self._ps_dead: set = set()

    def _ps_ready(self, p) -> dict:
        """READY's word to a gen that lands prefixes: how long the grant of each of its landings holds from its
        GEN_ADMIT (the policy's gen_land_deadline_s), the bound of its own landing; its low watermark (a fraction of
        its pool), under which its running demotions do not stop for a landing. To a ctx that declares prefix_release,
        the policy's release_at_prefill when on (its PREFILL then names what its engine freed). Nothing for anyone
        else."""
        if p.role == "ctx" and p.declares(P.CAP_PREFIX_RELEASE) and self.cfg.policy.release_at_prefill:
            # (gen_land_tier on a chain P: its pick's own-tier pages are parked again at prefill end, tierrepark.py)
            repark = self.cfg.policy.gen_land_tier and self.tier_chain_on and p.declares(P.CAP_TIER_CHAIN)
            return {"release_at_prefill": True, **({"gen_land_tier": True} if repark else {})}
        if p.role != "gen" or not p.declares(P.CAP_GEN_PREFIX_LANDING):
            return {}
        return {"gen_land_deadline_s": float(self.cfg.policy.gen_land_deadline_s),
                "gen_low": float(self.core.ls[p.loc].low),
                **({"gen_land_tier": True} if self.cfg.policy.gen_land_tier else {})}

    def _ps_loc(self, p, q) -> dict:
        """READY's word on location ``q``'s participant to a ctx ``p`` that declares prefix_release: a gen that lands
        prefixes (not an attention-TP member: STAGE refuses those), its host, its node's identities and its server's id
        (its hello's platform "host_addrs" and "server", where it declared them). Nothing for anyone else."""
        if (p.role != "ctx" or not p.declares(P.CAP_PREFIX_RELEASE) or q.role != "gen" or q.instance
                or not q.declares(P.CAP_GEN_PREFIX_LANDING)):
            return {}
        f = q.platform or {}
        srv, ids = f.get("server"), f.get("host_addrs")
        return {"lands_prefix": True, "host": q.host, **({"server": srv} if srv else {}),
                **({"host_addrs": list(ids)} if ids else {})}

    # ------------------------------------------------------------------------------------------ staging
    def _on_stage(self, name, msg, now, out):
        p = self.parts[name]
        if not p.declares(P.CAP_PREFIX_RELEASE):
            self.counters["prefix_stream_undeclared"] += 1
            return
        req = msg["req"]
        a, b = int(msg.get("a", 0) or 0), int(msg.get("b", 0) or 0)
        rec = self._ps.get(req)
        if rec is not None and rec["ctx"] == name and rec["host"] is not None:
            self.counters["stage_repeated"] += 1  # (answered once its moves ended; again now if they have)
            if rec["reported"]:
                ok, k = self._staged(self.core.grants.get(req))
                out.append((name, {"t": P.STAGED, "req": req, "ok": ok, "k": k}))
            return
        r = self._ctx_req(name, req)
        q = self._gen_rank(msg.get("gen_server"), msg.get("gen_rank"))
        if q is not None:
            host, numa = q.host, q.platform.get("numa")
        else:
            host, numa = self._ps_gen_host(msg.get("gen_node"), msg.get("gen_server")), None
        if msg.get("gen_rank") is not None:
            self.counters["stage_to_rank" if q is not None else "stage_rank_unknown"] += 1
        arena = self._stage_target(host, numa)
        why = self._stage_refusal(p, r, arena, host, a, b)
        if why is not None:
            self.counters[f"stage_refused_{why}"] += 1
            self.counters["staged_failed"] += 1
            out.append((name, {"t": P.STAGED, "req": req, "ok": False, "k": a}))
            return
        push = self._stage_push_slots(p, msg, arena)
        g, orders = self.core.stage(req, r.keys, a, b, self.host_locs[arena.node], now,
                                    push=r.core_ref if push is not None else None)
        self._ps[req] = {"ctx": name, "host": host, "arena": arena.idx, "reported": False, "gen": None,
                         **({"push": push} if push is not None else {})}
        self.counters["stage_moves"] += len(g.moves)
        self.counters["stage_blocks_there"] += sum(y - x for _, x, y, st in g.lease.ranges if st is g.dst)
        self._route(orders, out)
        self._stage_reports(out)

    def _stage_push_slots(self, p, msg, arena) -> Optional[np.ndarray]:
        """The slots of the request's pages of [0, b) on ctx ``p``'s GPU, from which a piece is pushed (STAGE
        "ctx_slots": a ctx that declares stage_ctx_push), or None: it does not, or cannot write the target arena (no
        NIC agent, another node: ``stage_push_unreachable``)."""
        if not p.declares(P.CAP_STAGE_CTX_PUSH) or msg.get("ctx_slots") is None:
            return None
        if not p.nic and arena.node != p.node:
            self.counters["stage_push_unreachable"] += 1
            return None
        return np.asarray(P.unpack(msg["ctx_slots"]), np.int64)

    def _route_stage_push(self, mv, per) -> None:
        """A staging move out of a ctx GPU (a push, core/staging.py): its ctx writes blocks [a, b) of the request's
        pages, the slots its STAGE named, into the target arena, as a move out of its GPU (op "push", with the request:
        its rank checks they are that request's pages still, and fails the move when its engine gave them back before
        the write ended). Without those slots it is given up."""
        g = self.core.grant_of_move(mv.id)
        rec = self._ps.get(g.ref) if g is not None else None
        sl = rec.get("push") if rec is not None else None
        sp = self.by_loc.get(mv.src.id)
        if (sl is None or sp is None or sp.lost or mv.kind != "fa" or mv.b > sl.size
                or (sl[mv.a:mv.b] < 0).any()):
            self.counters["stage_push_refused"] += 1
            self._abort(mv, per)
            return
        src = sl[mv.a:mv.b]
        dst = self._stage_slots(mv, self.fa_lg, src.size)
        if dst is None:
            self._wait_slots(mv, per)
            return
        self.moves[mv.id] = (mv, dst, sp)
        self._reserve_labels(mv.id, dst)
        self.counters["move_stage_sent"] += 1
        self.counters["stage_push_sent"] += 1
        per.setdefault(sp.name, {"moves": [], "drops": []})["moves"].append(
            {"id": mv.id, "kind": "fa", "reason": "stage", "op": "push", "req": g.ref, "a": int(mv.a),
             "src": mv.src.id, "dst": mv.dst.id, "src_slots": P.pack(src), "dst_slots": P.pack(dst),
             **self._dst_gens(self.fa_lg, dst)})

    def _stage_refusal(self, p, r, arena, host, a, b) -> Optional[str]:
        """Why the flow does not engage for this STAGE (None: it does)."""
        if self.core is None or r is None or r.finished:
            return "unknown"
        if p.instance:
            return "group"  # (a ctx group's members would each answer the verdict on their own)
        if not 0 <= a < b:
            return "range"
        gens = [q for q in self.parts.values() if q.role == "gen" and q.host == host and not q.lost]
        if not gens or not all(q.declares(P.CAP_GEN_PREFIX_LANDING) and not q.instance for q in gens):
            return "gen"
        if arena is None or self.host_locs.get(arena.node) is None:
            return "target"
        if not self.host_moves_on:
            return "host_moves"
        return None

    def _stage_target(self, host, numa=None):
        """The arena a request bound to the generation node ``host`` is staged into: its host daemon's on NUMA node
        ``numa`` (the rank's; None: the lowest), else on the lowest NUMA node, else the first arena of a process there
        (on that NUMA node first); None without one."""
        def key(ar):
            n = ar.owner.numa if ar.owner.numa is not None else (ar.owner.platform or {}).get("numa")
            return ar.owner.role != P.HOSTD, numa is not None and int(n or 0) != int(numa), int(n or 0), ar.idx

        ars = [ar for ar in self.arenas if not isinstance(ar, Gang) and not ar.owner.lost and ar.owner.host == host]
        return min(ars, key=key, default=None)

    def _gen_rank(self, server, rank):
        """The generation rank a STAGE's hints name (``server``: its server's id, ``rank``: its attention-DP rank), as
        the gens declare them (hello platform "server", "adp_rank"), from the map the service keeps of them; None when
        not named, unknown or lost."""
        if not server or rank is None:
            return None
        key = (str(server), int(rank))
        q = self.parts.get(self._ps_ranks.get(key))
        if q is None or q.lost or self._place(q) != key:  # (a rank not seen yet, or one that said hello again)
            self._ps_ranks = {self._place(x): x.name for x in self.parts.values()
                              if x.role == "gen" and not x.lost and self._place(x) is not None}
            q = self.parts.get(self._ps_ranks.get(key))
        return q

    def _ps_gen_host(self, addr, server=None) -> Optional[str]:
        """The host of the generation server a STAGE's hints name, where they name no rank the service knows: the host
        of the live gens that declare the server id ``server`` (hello platform "server") where they are all on one host,
        the address not read (``stage_host_by_server``); else the host whose live gens' node the address's host
        ``addr`` names (an IP literal or a name: matched against each host and its gens' declared identities, platform
        "host_addrs", platform.topology ``host_index``; an identity two hosts declare names neither), among that
        server's hosts where some gen declares it. None where it names none (``stage_host_unknown``: refused, no gen
        there)."""
        gens = tuple(q for q in self.parts.values() if q.role == "gen" and not q.lost)
        hosts = {q.host for q in gens if server and (q.platform or {}).get("server") == str(server)}
        if len(hosts) == 1:
            self.counters["stage_host_by_server"] += 1
            return next(iter(hosts))
        if self._ps_hosts[0] != gens:  # (rebuilt when a gen comes, goes or says hello again)
            ids = {}
            for q in gens:
                ids.setdefault(q.host, set()).update((q.platform or {}).get("host_addrs") or ())
            self._ps_hosts = (gens, host_index(ids))
        host = self._ps_hosts[1].get(host_key(addr)) if addr else None
        if host is None or (hosts and host not in hosts):
            self.counters["stage_host_unknown"] += 1
            return None
        return host

    @staticmethod
    def _place(q):
        """(server, adp_rank) a generation rank declares in its hello's platform, or None."""
        f = q.platform or {}
        return (str(f["server"]), int(f["adp_rank"])) if f.get("server") and f.get("adp_rank") is not None else None

    def _stage_slots(self, mv, lg, n):
        """The destination slots of a staging move: in its request's target arena only (None: no room there)."""
        g = self.core.grant_of_move(mv.id)
        rec = self._ps.get(g.ref) if g is not None else None
        ar = self.arenas[rec["arena"]] if rec is not None and rec["arena"] is not None else None
        if ar is None or ar.owner.lost or ar.node != mv.dst.node:
            return None
        s = ar.alloc[lg].alloc(n)
        return None if s is None else P.global_slot(ar.idx, s)

    def _stage_reports(self, out) -> None:
        """STAGED to each ctx whose staging moves all ended: how far its prefix is held in the target, with slots."""
        for ref, rec in list(self._ps.items()):
            if rec["reported"] or rec["host"] is None:
                continue
            g = self.core.grants.get(ref)
            if g is not None and g.moves:
                continue
            rec["reported"] = True
            ok, k = self._staged(g)
            self.counters["staged_ok" if ok else "staged_failed"] += 1
            c = self.parts.get(rec["ctx"])
            if c is not None and not c.lost:
                out.append((c.name, {"t": P.STAGED, "req": ref, "ok": ok, "k": k}))

    def _staged(self, g) -> tuple:
        """STAGED's (ok, k) of grant ``g``: where the blocks [a, ...) it holds in its target, with their slots, stop;
        ok when none of its staging moves failed and that range is not empty."""
        if g is None:
            return False, 0
        k = self._staged_end(g)
        return not g.failed and k > g.a, k

    def _staged_end(self, g) -> int:
        """Where the blocks [a, ...) the grant holds in its target, with their slots, stop."""
        x = g.a
        for r, a, b, st in sorted(((r, a, b, st) for r, a, b, st in g.lease.ranges if st is g.dst),
                                  key=lambda e: e[1]):
            if a > x:
                break
            if b > x and self._copy_slots(r, x, b, st.loc) is None:
                break
            x = max(x, b)
        return x

    # ------------------------------------------------------------------------------------------ the ctx's verdict
    def _on_release(self, name, msg, now, out):
        p = self.parts[name]
        if not p.declares(P.CAP_PREFIX_RELEASE):
            self.counters["prefix_stream_undeclared"] += 1
            return
        req, k = msg["req"], int(msg.get("k", 0) or 0)
        if k <= 0:
            self.counters["release_verdicts_no"] += 1  # (release at receive: the ctx keeps the prefix)
            self._ps_kept(req, out)
            return
        self.counters["release_verdicts_yes"] += 1
        r = self._ctx_req(name, req)
        if self.core is None or r is None:
            self.counters["release_unknown"] += 1
            return
        if self._ps_rel.pop(req, None) is not None and self.core.grants.get(req) is None:
            # (its gen's word came first and its landing ended: the release was applied then; no second grant)
            self.counters["release_after_landing"] += 1
            return
        if self.core.grants.get(req) is None:
            self.counters["release_without_stage"] += 1  # (the main copies are held all the same)
        k = min(k, r.q)  # (past its plan's resume point the ctx computed the blocks: their main copy is its own)
        if k <= 0:
            self.counters["release_beyond_plan"] += 1
            return
        mains = self.cfg.policy.release_by_gen_mains  # (then released first, as a gen's word: _on_gen_admit)
        if mains:
            n, rest = _own(self.core.unpin(r.core_ref, 0, k, p.loc, mains=True), p.loc)
        g, _ = self.core.grant(req, r.keys, k, now)
        if g.deadline is None:
            self.counters["gen_land_grants_open"] += 1
        self.core.open_grant(req, now, released=True)
        self._ps.setdefault(req, {"ctx": name, "host": None, "arena": None, "reported": True, "gen": None})
        if not mains:
            n, rest = _own(self.core.unpin(r.core_ref, 0, k, p.loc), p.loc)
        self.counters["release_unpinned_blocks"] += n
        self._route(rest, out)  # (the ctx's own: its engine released those pages)
        self._ps_unclaimed_if_failed(req, now, out)  # (released after its landing failed: never claimed)

    def _on_prefix_released(self, name, msg, now, out):
        """PREFIX_RELEASED (a ctx that declares prefix_release, its engine's hook): the engine gave the request's pages
        of blocks [0, n) back, at receive or at prefill end; handled as CTX_FREE "released" is, at once."""
        self.counters["prefix_released_msgs"] += 1
        self._ps_ctx_released(name, msg, now, out)

    def _ps_ctx_released(self, name, msg, now, out) -> None:
        """CTX_FREE "released" (a ctx that declares prefix_release): its engine released the request's pages of blocks
        [0, n) before the request ended (at prefill end, or at receive), and no other holder there keeps the pages at
        the slots named (-1: one does). The directory's copies of those blocks at that ctx, at those slots, go: the
        request's working copy, or what it left there (a secondary copy; a main copy, whose chain is cut there). A copy
        of another block at a slot the engine has given to another request since is never one of them. Their drops are
        not sent: the engine holds those pages no more."""
        p = self.parts[name]
        if not p.declares(P.CAP_PREFIX_RELEASE):
            self.counters["prefix_stream_undeclared"] += 1
            return
        r = self._ctx_req(name, msg["req"])
        sl = np.asarray(P.unpack(msg["released"]), np.int64)
        if r is None or self.core is None or p.loc is None or not sl.size or not (sl >= 0).any():
            return
        n = min(int(sl.size), len(r.keys))
        st = self.core.ls[p.loc]
        segs = self._path_segs(r.keys, n)
        span = {id(c): (lo, hi) for run, lo, hi in segs for c in run.ext if c.loc is st}

        def lost(c):
            if not hasattr(c, "main") or c.slots is None or id(c) not in span:
                return False
            lo, hi = span[id(c)]
            pos = np.arange(c.a, c.b)
            on = (pos >= lo) & (pos < min(hi, n))
            m = np.zeros(pos.size, bool)
            m[on] = (sl[pos[on]] >= 0) & (np.asarray(c.slots, np.int64)[on] == sl[pos[on]])
            return m.tolist() if m.any() else False

        gone = {int(x) for x in sl[:n].tolist() if x >= 0}
        self._void_readers(p, out, gone)
        orders, _, _ = self.core.drop_location(p.loc, lost, now=now, runs=[run for run, _, _ in segs],
                                               reason="prefix_released")
        keep = []
        for d in orders:
            if (hasattr(d, "loc") and d.loc is p.loc and d.kind == "fa" and d.slots is not None  # (a Move passes)
                    and all(int(v) in gone for v in np.asarray(d.slots).tolist())):
                self.counters["ctx_released_blocks_dropped"] += d.b - d.a
                continue
            keep.append(d)
        self._route(keep, out)

    # ------------------------------------------------------------------------------------------ the gen's landing
    def _on_gen_admit(self, name, msg, now, out):
        q = self.parts[name]
        if not q.declares(P.CAP_GEN_PREFIX_LANDING):
            self.counters["prefix_stream_undeclared"] += 1
            return
        req, k = msg["req"], int(msg.get("k", 0) or 0)
        plan = {"t": P.GEN_PLAN, "req": req, "k": 0, "sources": []}
        if msg.get("retry_of") is not None:
            g = self.core.grants.get(msg["retry_of"]) if self.core is not None else None
            if g is not None:
                g.retries += 1  # (the same request: its open grant, no second one)
            self.counters["gen_land_retries_attached" if g is not None else "gen_land_retries_without_grant"] += 1
            return  # (no GEN_PLAN: the retry lands nothing, its gen waits for none)
        r = self.reqs.get(req)
        if (self.core is None or k <= 0 or q.instance or r is None or r.ctx.lost
                or not r.ctx.declares(P.CAP_PREFIX_RELEASE)):
            self.counters["gen_plans_whole_prompt"] += 1  # (its ctx does not stream the prefix: the hand-off has it)
            out.append((name, plan))
            return
        if self._ps_repark_wait(r, name, msg):
            return  # (its P-tier hit's pages are being parked again: service/tierrepark.py answers it then)
        released = bool(msg.get("released"))
        first = released and self.cfg.policy.release_by_gen_mains  # (the grant then reads no page the ctx freed)
        if first:
            self._ps_released_by_gen(r, k, out)
        g, _ = self.core.grant(req, r.keys, k, now)
        if g.deadline is None:
            self.counters["gen_land_grants_open"] += 1
        self.core.open_grant(req, now, released=released)
        if released and not first:
            self._ps_released_by_gen(r, k, out)
        rec = self._ps.setdefault(req, {"ctx": r.ctx.name, "host": None, "arena": None, "reported": True, "gen": None})
        if rec["gen"] is not None:
            self.counters["gen_admit_repeated"] += 1
        rec["gen"] = name
        sources = self._gen_sources(q, g, k, rec)
        plan.update(k=k if sources else 0, sources=sources)
        if not sources and r.freed is not None:  # (release_at_prefill: nothing held its source while it waited)
            self.counters["gen_admit_short"] += 1
            self.counters["gen_admit_short_blocks"] += k - min(g.hi, k)
        reach, why = (k, None) if sources else self.core.grant_stop(g, k, r.core_ref)
        if why is not None:  # (where the plan stops, and what holds its first missing block: core grant_stop)
            self.counters[f"gen_admit_stop_{why}"] += 1
            self.counters[f"gen_admit_stop_{why}_blocks"] += k - reach
        print(f"[atrium-svc] GEN_ADMIT req={req} k={k} reach={reach} first_missing={why or 'none'}", flush=True)
        if sources and self.core.yields_watched:  # (d_yield: its gen's read is in flight until the grant settles; a
            # READ_END gen counts its own pool's itself)
            own = q.loc if q.d_yield and q.declares(P.CAP_D_YIELD_READ_END) else None
            self.core.yield_grant_read(req, own)
        self.counters["gen_plans"] += 1
        self.counters[f"gen_plans_rungs_{''.join(str(s['rung']) for s in sources) or 'none'}"] += 1
        out.append((name, plan))
        if not sources and not g.released:
            self._ps_settle(req, out, served=False)  # (nothing to read: the gen takes the whole prompt)

    def _ps_repark_wait(self, r, name, msg) -> bool:
        return False  # (gen_land_tier with the chain tier: TierRepark's)

    def _ps_released_by_gen(self, r, k, out) -> None:
        """A gen's word that request ``r``'s ctx released [0, k) at prefill end (GEN_ADMIT "released"), which may come
        before the ctx's RELEASE (another channel, and RELEASE waits behind the ctx's prefill report): the release is
        applied now, as RELEASE applies it: the ctx's working copy of [0, k) goes without an order (its engine holds
        those pages no more), and with release_by_gen_mains the main copies there of what it held (a P-tier hit).
        Remembered until RELEASE comes, for the claim (``_ps_claim``) and so that a RELEASE after the landing ended
        opens no second grant."""
        k = min(int(k), int(r.q))
        if k <= 0 or r.ctx.loc is None:
            return
        self.counters["release_by_gen"] += r.ref not in self._ps_rel
        self._ps_rel[r.ref] = k
        n, rest = _own(self.core.unpin(r.core_ref, 0, k, r.ctx.loc, mains=self.cfg.policy.release_by_gen_mains),
                       r.ctx.loc)
        self.counters["release_by_gen_unpinned_blocks"] += n
        self._route(rest, out)

    def _ps_claim(self, r, out) -> None:
        """(the gen's CLAIM of request ``r``, before its hand-off) Its ctx released [0, k) by its gen's word and its
        RELEASE has not come: the ctx's working copy of [0, k) goes now, should the ctx's prefill report have made it
        again since, so that the hand-off never keeps it as a secondary copy of pages its engine holds no more."""
        k = self._ps_rel.get(r.ref)
        if k and r.ctx is not None and r.ctx.loc is not None:
            n, rest = _own(self.core.unpin(r.core_ref, 0, k, r.ctx.loc, mains=self.cfg.policy.release_by_gen_mains),
                           r.ctx.loc)
            self.counters["release_by_gen_unpinned_blocks"] += n
            self._route(rest, out)

    def _ps_at_prefill(self, r, p, msg, k, now, out) -> Optional[np.ndarray]:
        """(the ctx's PREFILL of request ``r``, flow.py) Under release_at_prefill, a report of ctx ``p`` (it declares
        prefix_release) that names blocks [0, n) its engine freed ("released"): nothing of the request stays at the
        ctx (core release_prefill; [0, n) with release_by_gen_mains); its claim registers the chain. Returns the
        report's tracked mask (empty: nothing is registered there); None: the report registers the request there."""
        n = min(int(msg.get("released") or 0), k)
        if n <= 0 or not self.cfg.policy.release_at_prefill or not p.declares(P.CAP_PREFIX_RELEASE):
            return None
        r.freed = n
        mains = self.cfg.policy.release_by_gen_mains
        _, rest = _own(self.core.release_prefill(r.core_ref, p.loc, n, now, mains=mains), p.loc)
        self._route(rest, out)  # (what is at the ctx is its engine's: no order goes there)
        self.counters["prefill_freed"] += 1
        self.counters["prefill_freed_blocks"] += n
        return np.zeros(0, bool)

    def _ps_claim_publish(self, r, g, slots, k, now, out, msg) -> None:
        """(the gen's CLAIM of request ``r``, before its hand-off) Its ctx registered nothing at its report
        (``_ps_at_prefill``): the blocks of [0, k) the directory does not have get their main copy at gen ``g``, as a
        claim before the report does (claimland.py ``_claim_early``); the hand-off moves the rest there."""
        before = self.core.matched(r.keys, k)
        if k > before:
            gs = self._claimed_slots(g, msg, slots, before, k)
            self._route(self.core.publish_fa(r.keys, before, k, g.loc, slots=gs, req=r.core_ref, now=now), out)
        self.counters["claim_freed_new_blocks"] += k - before

    def _ps_adopted(self, r, g, labelled, k, positions, tokens=None) -> None:
        """(the gen's CLAIM of request ``r``, after its hand-off) Its landing took pages of the gen's own copies over
        (``positions``, ATRIUM_D_LAND_ADOPT): the copy there that has the claimed page at such a position takes the
        claim's hold with the page's token (``_epoch_taken_label``): the claim moves its hold before the page goes
        back, and the page's word keeps the token its bytes were written under (``tokens``, the gen's report; else
        the copy's earlier label's), so a read granted before the claim still passes its check, and so does one
        granted after it. A copy at another page keeps its own."""
        want = np.zeros(k, bool)
        pos = np.asarray(positions, np.int64)
        ok = (pos >= 0) & (pos < k)
        want[pos[ok]] = True
        tok = None
        if tokens is not None:
            tok = np.zeros(k, np.uint64)
            tok[pos[ok]] = P.unpack(tokens, np.uint64)[ok]
        self.counters["claim_adopted_blocks"] += int(want.sum())
        e = getattr(labelled, "e", None)
        if e is None or self.core is None:  # (no labels: nothing reads them under one)
            return
        st, sl, n = self.core.ls[g.loc], np.asarray(labelled, np.int64), 0
        for run, lo, hi in self._path_segs(r.keys, k):
            for c in run.ext:
                ce = getattr(c.slots, "e", None)
                x, y = max(c.a, lo), min(c.b, hi, k)
                if c.loc is not st or ce is None or x >= y:
                    continue
                m = want[x:y] & (np.asarray(c.slots, np.int64)[x - c.a:y - c.a] == sl[x:y])
                if m.any():  # (a new array: a slice's labels may be another copy's view)
                    ne = ce.copy()
                    seg = ne[x - c.a:y - c.a]
                    ts = [None] * int(m.sum()) if tok is None else tok[x:y][m].tolist()
                    seg[m] = [self._epoch_taken_label(j, o, t)
                              for o, j, t in zip(seg[m].tolist(), e[x:y][m].tolist(), ts)]
                    c.slots.e = ne
                    n += int(m.sum())
        self.counters["claim_adopted_relabelled_blocks"] += n

    def _gen_sources(self, q, g, k, rec) -> list:
        """GEN_PLAN's sources for gen ``q``: the copies grant ``g`` holds over [0, k) in its target (rung 1, only to a
        gen on the node it was staged into), then those it holds elsewhere (rung 2: the main copies), each rung only
        when its copies cover [0, k) with known slots and every read of it is granted."""
        here, there = [], []
        for e in (*g.lease.ranges, *g.unheld) if g.unheld else g.lease.ranges:
            if e[1] < k:
                (here if e[3] is g.dst else there).append(e)
        out = []
        if g.dst is not None and rec["host"] == q.host:
            loads = self._gen_loads(q, g, here, k)
            if loads:
                out.append({"rung": 1, "loads": loads})
        elif g.dst is not None:
            self.counters["gen_admit_elsewhere"] += 1  # (the staged copy is on another node: the main copies serve)
        loads = self._gen_loads(q, g, there, k)
        if loads:
            out.append({"rung": 2, "loads": loads})
        return out

    def _gen_loads(self, q, g, pieces, k) -> Optional[list]:
        """The loads of [0, k) from ``pieces`` (lease ranges), or None when they do not cover it with known slots, or a
        read is not granted; the granted reads are recorded under ("gen", request) until the grant settles."""
        x, loads, grants = 0, [], []
        for run, a, b, st in sorted(pieces, key=lambda e: e[1]):
            b = min(b, k)
            if b <= x:
                continue
            if a > x:
                return None
            sl = self._copy_slots(run, x, b, st.loc)
            if sl is None:
                return None
            if self.cfg.policy.gen_land_tier and st.tier:  # (a P-tier copy, read from each P member: their words
                # are its check, after the read)
                ms = self._tier_member_slots(q, st.loc.id, sl, whole=True)
                if not ms or "members" not in ms:
                    return None
                loads.append({"src": st.loc.id, "kind": "fa", "a": x, "b": b, "slots": P.pack(sl), **ms})
                x = b
                if x >= k:
                    break
                continue
            tok = np.zeros(b - x, np.uint64) if q.declares(P.CAP_PAGE_TOKENS) else None  # (its pages' tokens)
            granted, ep = self._read_grant(q, g.lease, st.loc, run, x, b, sl, tok)
            if not granted:
                return None
            loads.append({"src": st.loc.id, "kind": "fa", "a": x, "b": b, "slots": P.pack(sl),
                          **({"epochs": ep} if ep else {}), **self._read_boots(q, st.loc.id, sl),
                          **({"gens": P.pack(tok, np.uint64)} if ep and tok is not None and tok.any() else {})})
            if ep and tok is not None and tok.any():  # (its reader checks each page's word: counted by its role)
                self.counters[f"read_grants_gens_{q.role}"] += 1
                self.counters[f"read_grants_gens_{q.role}_blocks"] += int((tok != 0).sum())
            grants.append((st.loc.id, sl, ep))
            x = b
            if x >= k:
                break
        if x < k:
            return None
        for loc_id, sl, ep in grants:
            self._epoch_record(("gen", g.ref), loc_id, sl, ep)
        return loads

    def _gen_landed(self, name, msg, now, out):
        """LANDED from a gen that lands prefixes: its rung is counted; a terminal report settles the grant."""
        req, ok, rung = msg["req"], bool(msg.get("ok", True)), msg.get("rung")
        if rung is not None and int(rung) in (1, 2, 3, 4):
            self.counters[f"gen_land_rung{int(rung)}"] += 1
        g = self.core.grants.get(req) if self.core is not None else None
        if g is None:
            self.counters["gen_landed_without_grant"] += 1
            return
        let_go = rung is not None and int(rung) == 4 and msg.get("cancelled")  # (it may pick the request again)
        if rung is not None and int(rung) == 4 and not let_go:  # (its whole prompt goes back through a ctx)
            self.counters["gen_land_rung4_prompt_tokens"] += len(g.keys) * self.cfg.tokens_per_block
        if rung is not None and int(rung) in (3, 4) and not let_go or (rung is None and not ok and g.released):
            self._ps_unclaimed(req, now, out)  # (the retry served it, or nothing did; a released failure: none will)
        if rung is None and not ok and self._ps_failed(req, g):
            return  # (kept for the router's retry)
        self._ps_settle(req, out, served=ok and rung is not None and int(rung) == 1)

    def _ps_failed(self, req, g) -> bool:
        """A failed landing of request ``req`` (grant ``g``): True while the router's retry may still come, the grant
        kept for it: its ctx released [0, k) (``gen_land_failed_kept``), or its ctx's word is still to come
        (``gen_land_failed_kept_unreleased``: its RELEASE may come after this report; ``_ps_kept`` settles it when the
        ctx kept the prefix). False when the ctx said so already: its verdict was no, or its request ended before any
        release (a RELEASE comes before the CTX_FREE)."""
        rec = self._ps.get(req)
        if g.released:
            self.counters["gen_land_failed_kept"] += 1  # (released: its retry through a ctx may still read them)
            return True
        r = self.reqs.get(req)
        if rec is None or rec.get("kept") or r is None or r.finished or r.ctx_freed:
            return False
        rec["failed"] = True
        self.counters["gen_land_failed_kept_unreleased"] += 1
        return True

    def _ps_kept(self, req, out) -> None:
        """The ctx's word that request ``req`` keeps its prefix (its verdict no, its request's end with no release):
        no retry will come for it. A grant kept for a failed landing settles now (``gen_land_failed_settled_kept``)."""
        rec = self._ps.get(req)
        if rec is None:
            return
        rec["kept"] = True
        g = self.core.grants.get(req) if self.core is not None else None
        if rec.get("failed") and g is not None and not g.released:
            self.counters["gen_land_failed_settled_kept"] += 1
            self._ps_settle(req, out, served=False)

    def _ps_unclaimed(self, req, now, out) -> None:
        """Request ``req``'s ctx released [0, k) and this attempt's landing did not serve it (it failed, the router's
        retry or nothing served it, its grant ran out): its gen's receive fails, it is never claimed. Its record ends
        once its ctx freed it (``ps_unclaimed_ended``), at once or at its CTX_FREE (``_ps_ctx_freed``), not at the claim
        time-out; its lease and pins go with it (``_finish``). Its grant ends on its own (the retry's report, its
        deadline)."""
        r = self.reqs.get(req)
        if r is None or r.finished or r.claimed is not None or r.pending_claim is not None:
            return
        if r.ctx_freed:
            self.counters["ps_unclaimed_ended"] += 1
            self._finish(r, now, out)
        else:
            self._ps_dead.add(req)

    def _ps_unclaimed_if_failed(self, req, now, out) -> None:
        """A release that comes after the gen reported its landing failed (``_ps_failed``): never claimed either."""
        rec = self._ps.get(req)
        if rec is not None and rec.get("failed"):
            self._ps_unclaimed(req, now, out)

    def _ps_ctx_freed(self, r, now, out) -> None:
        """(the ctx's CTX_FREE of request ``r``, flow.py) Its request ended: with no release before it (a RELEASE comes
        first on the ctx's channel), it kept its prefix. One never claimed (``_ps_unclaimed``) ends now, as a request
        without a gen."""
        if r.ref in self._ps_dead:
            self._ps_dead.discard(r.ref)
            r.expect_gen = False
            self.counters["ps_unclaimed_ended"] += 1
        g = self.core.grants.get(r.ref) if self.core is not None else None
        if g is not None and not g.released and r.ref not in self._ps_rel:
            self._ps_kept(r.ref, out)

    def _note_landings(self, p, dead) -> None:
        """(before a loss cuts the leases) ``_note_open`` of every landing's grant."""
        for ref, g in self.core.grants.items():
            for run, a, b, st in (*g.lease.ranges, *g.unheld):
                if st.loc.kind == "host":
                    self._note_open(("gen", ref), st.loc.id, p, self._copy_slots(run, a, b, st.loc), dead, "fa")

    # ------------------------------------------------------------------------------------------ the grant's end
    def _ps_settle(self, ref, out, served: bool) -> None:
        """The grant of request ``ref`` ends; its staged bytes count as wasted unless the staged copy served it."""
        g = self.core.grants.get(ref)
        if g is not None:
            if not served:
                self.counters["staged_wasted_bytes"] += int(g.staged_bytes)
            self._route(self.core.settle_grant(ref, self._now), out)
        self._ps_forget(ref, out)

    def _ps_forget(self, ref, out) -> None:
        if self._open_grants:
            self._epoch_settle(("gen", ref), out)
        self._ps.pop(ref, None)

    def _ps_tick(self, now, out) -> None:
        """After the core's tick: grants it ended (their deadline, or the lease time-out); staging grants whose request
        ended before any release or admission; STAGED reports of staging moves a loss gave up."""
        for g in self.core.grants_ended:
            self.counters["gen_land_grants_expired" if g.ended == "deadline" else "gen_land_grants_lease_ended"] += 1
            self.counters["staged_wasted_bytes"] += int(g.staged_bytes)
            self._ps_forget(g.ref, out)
            if g.released:
                self._ps_unclaimed(g.ref, now, out)  # (released, and nothing served it in time: never claimed)
        self.core.grants_ended.clear()
        self._ps_dead = {x for x in self._ps_dead if self.reqs.get(x) is not None and not self.reqs[x].finished}
        for ref in [x for x in self._ps_rel if self.reqs.get(x) is None or self.reqs[x].finished]:
            del self._ps_rel[ref]  # (its RELEASE never came: its ctx is gone)
        for ref in list(self._ps):
            g = self.core.grants.get(ref)
            if g is None:
                self._ps_forget(ref, out)
                continue
            r = self.reqs.get(ref)
            if g.deadline is None and (r is None or r.finished):
                self.counters["stage_ended_unused"] += 1
                self._ps_settle(ref, out, served=False)
        self._stage_reports(out)
