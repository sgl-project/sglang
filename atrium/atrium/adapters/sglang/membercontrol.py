# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-thread lockstep of one head-sliced context instance.

Pool threads queue generation-qualified commands. Only the leader chooses actions; every member prepares them,
votes before any of them takes effect, and applies the same verdict. Native page IDs never enter a collective payload.
READY refreshes do not replace this object. A member exports nothing: prefill keeps no cache of its own, so a command
the directory routes to a member is declined by that member at the common point.
"""
import collections

from atrium.service import protocol as P

#: the engine's prefix match: a member's prefill rule (install_rule)
MATCH = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.match_prefix"
SIGNATURES = {MATCH: ("self", "params")}
_TREE = None  # this process's member's tree cache, once every member passed the startup votes (install_rule)


class MemberController:
    def __init__(self, rank, pages):
        """``pages``: the member's own KV storage and its layout's group bindings (each group's free units)."""
        self.rank = rank
        self.storage, self.bindings = pages
        self.member = int(rank.cfg.stage)
        self.generation = None
        self.cohort = None
        self.last_go = None
        self.active = False
        self.loop = None
        self.idle = None
        self.engine_idle = False
        self.commands = collections.deque()
        self.changed = 0
        self.stats = collections.Counter()

    def queue(self, kind, value):
        """Pool thread: record the generation here, before an unrelated READY can reach another point."""
        if self.loop is not None and self.loop.failed:
            self.decline(kind, value)
            return
        self.commands.append((self.generation, kind, value))
        self.changed += 1
        self.wake()

    def wake(self):
        if self.loop is not None:
            self.loop.mailbox.notify()

    def decline(self, kind, value):
        """Answer already-routed directory work without touching pages: the member holds nothing it could serve."""
        self.stats.update((f"declined_{kind}",))
        if kind in ("ack", "orders"):
            # ACKs and drop orders require no wire acknowledgement; ending named requests is the leader's.
            refs = ([value["req"]] if kind == "ack" else
                    [drop["req"] for drop in value.get("drops", ()) if "req" in drop])
            if self.member == 0:
                for ref in refs:
                    self.rank.enqueue(None, "member_decline", {"t": P.CTX_FREE, "req": ref, "expect_gen": False})
        elif kind == "part":
            self.rank.enqueue(self.generation, "member_result", (value["token"], False, "a context member holds no "
                                                                                     "readable pages"))
        elif kind == "plan":
            def reject(message):
                self.rank.enqueue(None, "member_decline", message)
            reject({"t": P.LANDED, "req": value["req"], "ok": False, "part": self.member,
                       "members": self.rank.cfg.nstages})
            if self.member == 0:
                if value.get("replace") is not None:
                    reject({"t": P.REPLANNED, "req": value["req"], "n": int(value["replace"]["n"]), "ok": False})
                else:
                    if value.get("void") and value.get("n") is not None:
                        reject({"t": P.REPLANNED, "req": value["req"], "n": int(value["n"]), "ok": False})
                    reject({"t": P.CTX_FREE, "req": value["req"], "expect_gen": False})

    def _free(self):
        tpb = self.rank.layout.tpb
        return {g.lg: int(self.storage.available_units(b.sub_pool)) // tpb
                for g, b in zip(self.rank.layout.groups, self.bindings)}

    def _row(self):
        commands = [self.commands.popleft() for _ in range(len(self.commands))]
        rank = self.rank
        return {"boot": rank.boot, "ready": rank.ready and not (rank.degraded or rank.refused)
                     and not (self.loop is not None and self.loop.mailbox.error),
                "instance": rank.instance_ready, "loc": rank.loc, "go": rank.go_count, "go_boot": rank.go_boot,
                "generation": self.generation, "commands": commands, "now": rank._clock(), "last_go": self.last_go,
                "free": self._free()}

    def _join(self, rows):
        if not all(row["ready"] and row["instance"] for row in rows):
            cohort = None
        else:
            common = [(r["instance"]["name"], r["instance"]["leader"], r["instance"]["members"],
                       r["instance"]["gang"], r["loc"]) for r in rows]
            cohort = (common[0], tuple(r["boot"] for r in rows)) if len(set(common)) == 1 else None
        if cohort != self.cohort:
            self._leave()
            self.cohort = cohort
        barrier = (rows[0]["go_boot"], rows[0]["go"])
        if (cohort is not None and not self.active and rows[0]["go"]
                and barrier[0] == rows[0]["boot"] and barrier != rows[0]["last_go"]):
            # The leader's verdict is authoritative even when another member has a fresh controller.
            self.generation = (cohort, barrier)
            self.last_go = barrier
            self.active = True
            self.stats["go"] += 1
        return self.active

    def _leave(self):
        self.active = False
        self.generation = None

    def _accept_rows(self, rows):
        """Accept one completed ballot at the same scheduler boundary on every member."""
        if not self._join(rows):
            for generation, kind, value in rows[self.member]["commands"]:
                self.decline(kind, value)
            return False
        self.rank.free_groups = {str(g.lg): min(row["free"][g.lg] for row in rows) * self.rank.logical[g.lg]
                                 for g in self.rank.layout.groups}  # (whole-block bytes, as HELLO's kv_logical)
        events = []
        for member, row in enumerate(rows):
            for generation, kind, value in row["commands"]:
                if generation == self.generation:
                    events.append((member, kind, value))
                elif member == self.member:
                    self.decline(kind, value)
        return events

    def _decide(self, rows, events):
        """Leader only: this generation's commands. No step serves one, so each member declines its own."""
        return {"decline": [(member, kind, value) for member, kind, value in events]}

    def _prepare_actions(self, actions):
        """Reversible preparation of every action that needs an all-member vote: ({}, {}) when none does."""
        return {}, {}

    def _commit(self, actions, prepared, votes):
        for member, kind, value in actions["decline"]:
            if member == self.member:
                self.decline(kind, value)

    def point(self):
        """Called even on empty/paused ingest passes, before the engine processes that pass's input requests."""
        self.loop.point()


def before_process(scheduler, recv_reqs):
    control = getattr(scheduler, "_atrium_tpctx", None)
    if control is not None:
        control.point()


def install_rule(scheduler):
    """A member keeps nothing at rest after the hand-off, as a whole-head prefill server's agent does at its match.
    Members read nothing through Atrium, so this is the agent's match rule alone: no lookup."""
    global _TREE
    _TREE = scheduler.tree_cache


def before_match(cache, params, *args, **kwargs):
    if cache is _TREE and params.req is not None:
        params.req.skip_radix_cache_insert = True  # (prefill.around_match's rule: the main copy moves to decode)


def member_signatures():
    from .memberidle import SIGNATURES as idle
    from .memberloop import SIGNATURES as members

    return {**SIGNATURES, **idle, **members}


def register_members(registry, hook_type):
    """Only the supported capability class calls this. The engine's own window retention stays: prefill keeps no
    cache of its own, so no member widens it."""
    from .memberidle import IDLE, after_idle
    from .memberloop import RECEIVE, SLEEP, around_idle_sleep, around_requests

    from .prefill import PROCESS

    hooks = ((RECEIVE, around_requests, hook_type.AROUND), (MATCH, before_match, hook_type.BEFORE),
             (SLEEP, around_idle_sleep, hook_type.AROUND), (IDLE, after_idle, hook_type.AFTER))
    for target, hook, kind in hooks:
        registry.register(target, hook, kind)
    return [(target, hook) for target, hook, _ in hooks] + [(PROCESS, before_process)]
