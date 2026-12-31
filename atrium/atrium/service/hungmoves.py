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
"""The service's side of moves whose transfers outlive the policy's ``move_deadline_s`` (a mover reports one "hung",
then "ended"), and the measurements of an instance's spill. Functions of the service (``svc``: AtriumService).

A hung move fails for its source at once: the directory aborts it (the main copy stays at the source, free to be
dropped or moved again) and loads waiting for it are answered, while its destination's host slots stay reserved, in
``svc.hung_moves``, until the mover says its transfers ended: they may still write there. A split move (its parts:
an instance's members, or the source arenas of a host -> host move) is given up at its first hung part, or when a
process that writes a part or holds its source is lost (give_up_split); its slots go back with its last part, and a
lost writer's part that it reports across its restart (below) is kept until then like a hung one.

Only the move's writer says so: a "hung" or "ended" from another process (by name; by boot too when the message
carries "boot", the boot of the process that received the move) is counted and ignored. Move ids start again at 1
when the service restarts, so an "ended" a process kept from an earlier service, or one sent for another process's
move, would otherwise free a destination another writer's transfer may still write. A destination slot in an arena
whose process was lost since is not given back by the move (membership._disown: a new process starts that arena
afresh, without the slots such a move may still write: epochs._hold_open, until the move ends).
A writer that declares CAP_MOVES_SURVIVE reports its moves across its own restart: when its process is lost, the
moves it ran are given up for their sources (as for any lost writer) but their destinations are kept like a hung
move's (keep_lost_writer), until its "ended" (with "boot": the lost process's) or for the policy's move_stale_s
(expire_kept); a writer that does not declare it has them given back at its loss, as nobody will report them. When
it says hello again, its hello's "carrying" lists the moves an earlier process of its name received whose transfers
it still runs ([move id, that process's boot]): those stay kept, now the new process's (released by its DONE with
that boot, kept again at its next loss), with no time bound while it is here; every other destination kept for an
earlier process of its name goes back at once (carry). Until that hello, a process of its name that is alive (its
degrade grace, a copy into its own arena that has not completed) lists those moves in its pings' "keep" instead, a
quarter of move_stale_s apart (READY tells it): each restarts their move_stale_s (renew). move_stale_s bounds only a writer that does not come back and does not ping (or
whose hello has no "carrying": it says nothing of them).

The core gave such a move up (abort), so nothing of the directory's reserves its destination any more, while the
arena's allocator still holds those slots: the host location's capacity leaves them out until they go back
(held, recap; membership._host_cap), so no plan counts them as room a later move then cannot get (no host slots).
Counters: move_hung, move_hung_ended, done_foreign, move_kept_lost_writer, move_kept_expired, move_carried,
move_kept_not_carried, move_kept_renewed.
"""

import numpy as np

from atrium.service import protocol as P

__all__ = ["on_done", "give_up_split", "spill_measured", "keep_lost_writer", "keep_hung_of", "expire_kept", "carry",
           "renew"]


def on_done(svc, name, mid, msg, out) -> bool:
    """A DONE from ``name`` that says "hung" or "ended", or any DONE of a move whose destination is kept (hung, or a
    lost writer's: its end, ok or not): handled here (True); any other: False."""
    if msg.get("ended") or (mid in svc.hung_moves and mid not in svc.moves and not msg.get("hung")):
        _ended(svc, name, mid, msg, out)
        return True
    if not msg.get("hung"):
        return False
    ent = svc.moves.get(mid)
    if ent is None:
        svc.counters["done_unknown"] += 1
        return True
    if not _from_writer(svc, mid, ent, name, msg):
        svc.counters["done_foreign"] += 1
        return True
    svc._unlist_move(svc.moves, mid)  # (a void mark goes: the move fails here, whatever its DONE says)
    svc.counters["move_hung"] += 1
    svc.hung_moves[mid] = ent
    mv = ent[0]
    if mid in svc.part_of:  # (the split move fails with its first hung part)
        give_up_split(svc, svc.part_of[mid], out)
        return True
    svc.counters[f"move_{mv.reason}_failed"] += 1
    svc._route(svc.core.abort(mv), out)
    svc._route(recap(svc, ent[1]), out)
    svc._resolve_waiters(mv.id, False, out)
    return True


def give_up_split(svc, sid, out) -> None:
    """Split move ``sid`` is given up while parts of it may still write: at its first hung part, or when a process
    that writes a part or holds its source is lost. The directory aborts the move now; its destination stays out of
    the room (held) until its last part ends, when _part_done gives the slots back. Once per split move."""
    sp = svc.split_moves.get(sid)
    if sp is None:
        return
    sp["ok"] = False
    if sp.get("given_up"):
        return
    sp["given_up"] = True
    svc._route(svc.core.abort(sp["mv"]), out)
    svc._route(recap(svc, sp["dst"]), out)
    svc._resolve_waiters(sp["mv"].id, False, out)


def give_up_lost_parts(svc, dead, out) -> None:
    """Every split move with a destination slot in arenas ``dead`` (their process is lost) is given up, also one whose
    part there has ended already: that part is in no table any more and what it wrote is gone. Before _disown, which
    takes those slots out of the destination."""
    for sid, sp in list(svc.split_moves.items()):
        if svc._in_arenas(sp["dst"], dead):
            give_up_split(svc, sid, out)


def held(svc, node) -> dict:
    """{layer group: slots} the destinations in ``svc.hung_moves`` hold in the arenas of ``node`` whose process is
    live (a lost process's arena is out of the node's capacity already; LOST_SLOT: one a new process started afresh).
    A split move's destination counts once, all of it, from when it was given up (give_up_split) until its last part
    ends (its slots stay allocated until then: _part_done), whichever of its parts are hung, kept, ended, or still
    running; and its parts' own entries do not count."""
    out = {}
    dests = [(mv, ds) for mid, (mv, ds, _) in svc.hung_moves.items() if mid not in svc.part_of]
    dests += [(sp["mv"], sp["dst"]) for sp in svc.split_moves.values() if sp.get("given_up")]
    for mv, ds in dests:
        if ds is None:
            continue
        g = np.asarray(ds, np.int64)
        g = g[g >= 0]
        if not g.size:
            continue
        lg = svc.fa_lg if mv.kind == "fa" else svc.win_lg
        a, _ = P.split_global_slot(g)
        for ai in np.unique(a).tolist():
            ar = svc.arenas[ai]
            if ar.node == node and not ar.owner.lost:
                out[lg] = out.get(lg, 0) + int((a == ai).sum())
    return out


def recap(svc, slots) -> list:
    """The host locations of the arenas ``slots`` are in: their capacity again (what hung_moves hold is not room).
    Returns the directory's orders (chain eviction: held slots the new capacity no longer covers), to route at once."""
    orders = []
    if slots is None or svc.core is None:
        return orders
    g = np.asarray(slots, np.int64)
    g = g[g >= 0]
    if not g.size:
        return orders
    for node in {svc.arenas[a].node for a in np.unique(P.split_global_slot(g)[0]).tolist()}:
        if node in svc.host_locs:
            orders += svc.core.set_capacity(svc.host_locs[node], svc._cap_dict(svc._host_cap(node))) or ()
    return orders


def _from_writer(svc, mid, ent, name, msg) -> bool:
    """Whether a DONE comes from the process move ``mid`` (``ent``: move, destination slots, writer) was ordered to:
    its writer's name, and the boot of the process that received it (a carried move's: svc.carried_boot) when the
    message says which process it is from ("boot"; without it, the writer's current process)."""
    ex = ent[2]
    return (ex is not None and ex.name == name
            and msg.get("boot", ex.boot) == svc.carried_boot.get(mid, ex.boot))


def _settled(svc, mid, out) -> None:
    """Move ``mid`` reads and writes nothing more: the slots kept for it alone go back (epochs._hold_open)."""
    if getattr(svc, "_open_grants", None):
        svc._epoch_settle(("move", mid), out)


def _ended(svc, name, mid, msg, out) -> None:
    """A hung transfer ended: its destination's host slots go back (a pull's lent pages: its rank released them)."""
    ent = svc.hung_moves.get(mid)
    if ent is None:
        svc.counters["done_unknown"] += 1
        return
    if not _from_writer(svc, mid, ent, name, msg):
        svc.counters["done_foreign"] += 1
        return
    svc.counters["move_hung_ended"] += 1
    _release(svc, mid, out)
    svc._retry_slot_waits(out)


def _release(svc, mid, out) -> None:
    """Kept destination ``mid`` goes back (a split move's part: the move's slots go back with its last part)."""
    (mv, dst_slots, _), _ = svc._unlist_move(svc.hung_moves, mid)
    svc.kept_until.pop(mid, None)
    svc.carried_boot.pop(mid, None)
    _settled(svc, mid, out)
    if getattr(svc, "_move_labels", None):  # (validated reads: the labels kept for a copy this move will not make)
        svc._move_labels.pop(mv.id, None)
    if mid in svc.part_of:
        svc._part_done(mid, False, out)
    elif dst_slots is not None:
        svc._free_host(svc.fa_lg if mv.kind == "fa" else svc.win_lg, dst_slots)
    svc._route(recap(svc, dst_slots), out)


def keep_lost_writer(svc, mid, ent, now, out) -> bool:
    """The process that ran move ``mid`` (``ent``: move, destination slots, writer) is lost. A writer that reports its
    moves across its restart (CAP_MOVES_SURVIVE) keeps a host destination reserved: True (the caller gives the move up
    for its source, not its destination), until its "ended" or move_stale_s from now. Else False."""
    ex, dst_slots = ent[2], ent[1]
    if dst_slots is None or ex is None or not ex.declares(P.CAP_MOVES_SURVIVE):
        _settled(svc, mid, out)
        return False
    svc.hung_moves[mid] = ent
    stale = svc.core.pc.move_stale_s
    svc.kept_until[mid] = now + stale if stale is not None else float("inf")
    svc.counters["move_kept_lost_writer"] += 1
    svc._route(recap(svc, dst_slots), out)
    return True


def keep_hung_of(svc, team, now) -> None:
    """The writers ``team`` are lost: their hung moves whose end such a writer reports later are kept for move_stale_s
    at most from now (a process that never comes back says nothing)."""
    stale = svc.core.pc.move_stale_s
    for mid, ent in svc.hung_moves.items():
        if ent[2] in team and mid not in svc.kept_until and ent[2].declares(P.CAP_MOVES_SURVIVE):
            svc.kept_until[mid] = now + stale if stale is not None else float("inf")


def expire_kept(svc, now, out) -> None:
    """Destinations kept for a lost writer past their time: given back (move_kept_expired)."""
    for mid, t in list(svc.kept_until.items()):
        if now < t:
            continue
        del svc.kept_until[mid]
        if mid in svc.hung_moves:
            svc.counters["move_kept_expired"] += 1
            _release(svc, mid, out)


def carry(svc, p, msg, out) -> None:
    """Writer ``p``, a new process of its name that declares CAP_MOVES_SURVIVE, says hello (``msg``): its "carrying"
    lists [move id, boot of the process that received it] for the moves of an earlier process of its name whose
    transfers it still runs. A destination kept for such a move (a lost writer's move, or a hung one) that it lists
    stays kept, now p's: no time bound while p is here, released by p's DONE of it with that boot, kept again at p's
    loss. Every other destination kept for an earlier process of its name goes back now: nothing writes there. A
    hello without "carrying" says nothing of them: they stay kept as they were (until their DONE, or move_stale_s)."""
    if not p.declares(P.CAP_MOVES_SURVIVE) or msg.get("carrying") is None:
        return
    listed = {(int(x[0]), x[1]) for x in msg.get("carrying") or () if isinstance(x, (list, tuple)) and len(x) == 2}
    for mid, (mv, ds, ex) in list(svc.hung_moves.items()):
        if ex is None or ex is p or ex.name != p.name:
            continue
        boot = svc.carried_boot.get(mid, ex.boot)
        if (mid, boot) in listed:
            svc.hung_moves[mid] = (mv, ds, p)
            svc.carried_boot[mid] = boot
            svc.kept_until.pop(mid, None)
            svc.counters["move_carried"] += 1
        else:
            svc.counters["move_kept_not_carried"] += 1
            _release(svc, mid, out)
    svc._retry_slot_waits(out)


def renew(svc, name, keep, now) -> None:
    """A process of name ``name`` that has not said hello yet pings with "keep" (CLOCK): [[move id, boot of the process
    that received it], ...] for moves whose transfers it still runs. Each listed destination kept for a lost earlier
    process of its name (one that declared CAP_MOVES_SURVIVE), with that boot, stays kept for move_stale_s from now. A
    move it does not list keeps its time: its hello gives it back (carry), or move_stale_s does."""
    stale = svc.core.pc.move_stale_s if svc.core is not None else None
    if stale is None:
        return
    for x in keep or ():
        if not (isinstance(x, (list, tuple)) and len(x) == 2):
            continue
        mid = int(x[0])
        ent = svc.hung_moves.get(mid)
        if ent is None or mid not in svc.kept_until:
            continue
        ex = ent[2]
        if (ex is None or ex.name != name or not ex.lost or not ex.declares(P.CAP_MOVES_SURVIVE)
                or x[1] != svc.carried_boot.get(mid, ex.boot)):
            continue
        svc.kept_until[mid] = max(svc.kept_until[mid], now + stale)
        svc.counters["move_kept_renewed"] += 1


def spill_measured(svc, sp) -> None:
    """An instance's spill ended (every member's part): from its order to the last part's DONE (total), the longest
    wait of a part for the lockstep point that marks its pages (mark), the longest copy (copy), the rest (the member's
    polling, the DONE's way back), the spread of the parts' ends, and GB/s of the whole."""
    ms = svc.inst_ms
    total = (svc._now - sp["t0"]) * 1e3
    ms["spill_total"].add(total)
    if sp["tq"]:
        ms["spill_mark"].add(max(sp["tq"]))
        ms["spill_copy"].add(max(sp["tc"]))
        ms["spill_rest"].add(max(0.0, total - max(q + c for q, c in zip(sp["tq"], sp["tc"]))))
    if len(sp["done"]) > 1:
        ms["spill_spread"].add((max(sp["done"]) - min(sp["done"])) * 1e3)
    if total > 0:
        ms["spill_GBps"].add(sp["mv"].nbytes / 1e9 / (total / 1e3))
