# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mover's side of a draining peer: a failed transfer, or new metadata, never removes a remote agent while anything
of this process may still be in flight to it.

Removing it at once (NIXL ``invalidateRemoteMD``) makes NIXL report NIXL_ERR_NOT_FOUND for every other handle to that
peer without asking the backend, while their bytes still land: their groups would be quiet and their pages reused
under the writes. So an agent with an owner only queues the mark (``NicAgent._mark``: one deque append on the thread
that saw the failure) and appends itself to ``_drains`` (``_on_drain``). Everything else is the pool thread's, the one
owner of the drain state (``_drain_round``, run by ``poll`` while ``_drains`` is not empty):

1. It takes the marks and drains the PEER as one unit, on every agent of this process (each holds its own connection
   under the same key): the peer's names leave every map at once (no read or write resolves them again: a request that
   needs it computes), the peer waits in ``_pending_peers``, and the groups live at that moment are its ``owed`` set.
2. It removes the peer's remote agents (``NicAgent.drain``, on every agent) once nothing that may hold one of its
   names is in flight: every group live at step 1 (``owed``: all of them, whatever peers they were noted with; each
   ends by its own deadline) has ended; no NIC demotion names it; no epoch READ is posting or unquiet (it resolves
   names before its group opens: checked and removed under ``mover._lock``, which it takes before posting); the
   agent tracks no handle to it. A group opened after step 1 holds no name of it: loads, grants and probes resolve
   names after their group exists (step 1 popped them). An early grant (``ATRIUM_SGL_P_GRANT_EARLY``) resolved its
   names at the PLAN, maybe before step 1: its batch checks ``_draining_peers`` first in ``earlygrant.Poster.start``
   (both of its paths), its group made and nothing posted (a late one in ``earlygrant.Picks.late``, on the pool
   thread), and does not post a grant that names a draining peer (its requests compute). Seen not draining there,
   the group existed before step 1 (live from ``hub.group``, not QUIET before its reads end) and is owed.
3. Then ``_retry_peers`` attaches the peer again on every agent, with new metadata when it came meanwhile. A peer
   that drains is skipped there; every other pending peer goes on (one drain that never ends blocks only its peer).

Nothing here runs unless a transfer failed or metadata changed: the post, forward and scheduler paths are as they were.
"""
import collections
import logging

from atrium.mover.nic import NicDraining

from .rankstate import OWNER_BOOT_FIELD

log = logging.getLogger("atrium.sglang.mover")

PENDING_RETRY_LONG = 100_000


class NicDrain:
    """``SglMover``'s draining peers. ``_drains``: the agents that queued marks (any thread appends; ``None`` keeps
    ``poll`` calling the round while a drain is open); ``_drain_peers`` (pool thread only): peer -> its drain;
    ``_draining_peers``: its peers, a frozenset the pool thread replaces (read by early grants on any thread)."""

    def _on_drain(self, nic, name) -> None:
        """``NicAgent.on_drain``, on the failing thread: only a deque append (GIL-atomic)."""
        self._drains.append(nic)

    def _agents(self) -> list:
        """(agent, its names map) of every agent of this process."""
        out = [(self.nic, self._peer_names), *zip(self.posters[1:], self._poster_names)]
        if self.wnic is not None:
            out.append((self.wnic, self._wnames))
        return out

    def _drain_hubs(self) -> list:
        from .notify import NotifyHub  # (as ``SglMover.hub``: loaded at the first use)

        hub = self._hub
        return [h for h in (hub, hub._background) if h is not None] if isinstance(hub, NotifyHub) else []

    def _live_groups(self) -> list:
        groups = []
        for h in self._drain_hubs():
            with h._mu:
                h._drain_groups()  # (pool thread: the reaper)
                groups.extend((h, g) for g in h._live.values())
        return groups

    def _take_drains(self) -> None:
        """Pool thread: start a drain for every queued mark (module doc, step 1)."""
        agents = None
        while self._drains:
            nic = self._drains.popleft()
            if nic is None:
                continue
            agents = agents or self._agents()
            for name, site, why, first, kept in nic.take_marks():
                if kept:  # (an owner-boot key: never removed here; its failed handles are released at once)
                    self._drain_peers.setdefault(("kept", id(nic), name), {"conns": {(nic, name)}, "owed": {},
                                                                         "peer": None})
                    if first:
                        nic.log_drain(name, site, why, -1, 0, True)
                    continue
                peer = next((key.split("/")[0] for key, (_, n) in list(nic._peers.items()) if n == name), None)
                if peer is None:  # (removed already, or a drain of its peer holds it)
                    peer = next((p for p, dr in self._drain_peers.items() if any(n == name for _, n in dr["conns"])),
                                ("name", id(nic), name))
                dr = self._drain_peers.get(peer)
                if dr is None:
                    if isinstance(peer, str):  # (before its names go and its owed groups are taken: module doc)
                        self._draining_peers = self._draining_peers | {peer}
                    dr = self._drain_peers[peer] = self._start_drain(peer, agents)
                dr["conns"].add((nic, name))
                if first:
                    nic.log_drain(name, site, why, len(dr["owed"]), 0, False)
        if self._drain_peers and not self._drains:
            self._drains.append(None)  # (``poll`` calls the round again while a drain is open)

    def _start_drain(self, peer, agents) -> dict:
        conns = set()
        for a, names in agents:  # (every agent's connection to it: its key is the peer, or "peer/boot/..")
            names.pop(peer, None)
            for key, (_, n) in list(a._peers.items()):
                if isinstance(peer, str) and (key == peer or key.startswith(peer + "/")):
                    a.begin_drain(n)
                    conns.add((a, n))
        d = self.peers.get(peer) if isinstance(peer, str) else None
        if d is not None and peer not in self._pending_peers:
            self._pending_peers[peer] = (d, set())
            self._pending_checks.setdefault(peer, 0)
        if isinstance(peer, str):
            self.unreachable[peer] = "its connection drains after a failed transfer or new metadata"
        owed = {id(g): g for _, g in self._live_groups()}  # (held: an ended group's id is not reused meanwhile)
        log.warning("ATRIUM_SGL mover %s: %s drains on %d agent(s): waits for %d live group(s)", self.name, peer,
                    len(conns), len(owed))
        return {"conns": conns, "owed": owed, "peer": peer}

    def _refuse_draining(self, grants) -> None:
        """An early-grant batch, its group made and nothing posted: refused when a grant names a draining peer."""
        peers = self._draining_peers
        if any(not peers.isdisjoint(g[5]) for g in grants):
            raise RuntimeError("an early grant names a peer whose connection drains: its requests compute")

    def _quiet(self, dr) -> bool:
        """Pool thread: nothing that may hold one of the drain's names is in flight (module doc, step 2)."""
        names = {n for _, n in dr["conns"]}
        dr["owed"] = {k: g for k, g in dr["owed"].items() if not g.quiet}  # (quiet: every handle of it is final)
        if dr["owed"]:
            return False
        if any(job.name in names for job in [e[0] for e in self._nic_inflight] + list(self._nic_q)):
            return False
        return not (self.epoch_reader is not None and self.epoch_reader.pending())

    def _drain_round(self) -> None:
        """Pool thread: take the queued marks, then remove every draining peer that is quiet, on every agent."""
        self._take_drains()
        for key, dr in list(self._drain_peers.items()):
            kept = key[0] == "kept" if isinstance(key, tuple) else False
            with self._lock:  # (an epoch READ registers itself under it before it posts: module doc)
                if not kept and not self._quiet(dr):
                    continue
                for nic, name in list(dr["conns"]):
                    nic.drain(lambda n: n == name)
                    if name not in nic.draining():
                        dr["conns"].discard((nic, name))
            if not dr["conns"]:
                del self._drain_peers[key]
                if not kept:
                    self._draining_peers = self._draining_peers - {key}
                if not kept:
                    log.info("ATRIUM_SGL mover %s: %s drained: its remote agents are gone", self.name, key)

    def _connected(self, nic, key, md):
        """``nic.connect`` for ``_attach`` (pool thread): a remote agent that still drains is not given out again. New
        metadata drains the old one first: here at once when nothing may be in flight to it, else at a later round."""
        if self._drains:
            self._take_drains()
        try:
            name = nic.connect(key, md)
        except NicDraining:
            self._drain_round()
            name = nic.connect(key, md)
        if any((nic, name) in dr["conns"] for dr in self._drain_peers.values()):
            raise NicDraining(f"NIC peer {key}: its connection drains")
        return name

    def _retry_peers(self) -> None:
        """Pool thread: retry only after every colliding old key has been retired at quiet and the peer's own drain
        ended (another peer's drain does not hold it)."""
        for peer, (desc, waiting) in list(self._pending_peers.items()):
            if self._peer_boots.get(peer, desc.get(OWNER_BOOT_FIELD)) != desc.get(OWNER_BOOT_FIELD):
                self._pending_peers.pop(peer)
                self._pending_checks.pop(peer, None)
            elif peer in self._drain_peers:
                continue
            elif desc.get("md") is None:  # (a failed demotion dropped its metadata: its next use connects again)
                self._pending_peers.pop(peer)
                self._pending_checks.pop(peer, None)
                self.unreachable.pop(peer, None)
            elif not waiting.intersection(self._peer_handles.entries):
                self._pending_peers.pop(peer)
                self._pending_checks.pop(peer, None)
                if self._attach(peer, desc):
                    self.peers[peer] = desc
                    self.unreachable.pop(peer, None)
                    log.info("ATRIUM_SGL mover %s: reattached %s after registration retirement", self.name, peer)
                    self._awaiting_exports.discard(peer)
                    desc["probed"] = set()
                    self._probe(peer, desc)
            else:
                checks = self._pending_checks.get(peer, 0) + 1
                self._pending_checks[peer] = checks
                if checks == PENDING_RETRY_LONG:
                    self.stats["connect_deferred_long"] += 1
                    log.warning("ATRIUM_SGL mover %s: %s still waits for an old registration after %s checks; "
                                "an old transfer is not quiet; rebuild the reader if it cannot end",
                                self.name, peer, checks)
        self.stats["connect_pending"] = len(self._pending_peers)
        self.stats["connect_pending_long"] = sum(n >= PENDING_RETRY_LONG for n in self._pending_checks.values())
