# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validated reads: what the service does with export epochs when it runs
with ``--validate-export-epoch``.

Labels. A copy's blocks carry a label (``protocol.SlotList.e``): the export epoch its owner's process reported those
bytes under, interned with that process's ``source_process``. A GPU owner reports it with the bytes (PREFILL, CLAIM,
the DONE of a pull into it); a host arena's blocks written by a move take the arena owner's epoch as the service knew
it when it reserved the slots, before anything was written there. A prefill's copy at a ctx location lookups skip (a
ctx whose copies are its engine's own, a ctx group: ``_ctx_unread``) takes no label and counts no missing report: no
grant reads a running request's pages there, and a pipelined group's PREFILL carries its first stage's word only. Its
window snapshots are labelled: a lookup reads a snapshot wherever it rests. A pull's FA blocks into a prefill-HBM tier
location are labelled only with ctx_tier_peers (from every member's DONE): without, only that ctx reads them (no
grant).

Grants. A read of blocks whose owner exports with an epoch (it declares ``export_epoch``) is granted only with their
labels: PLAN loads, PLAN replace parts and the moves another process reads carry ``epochs``, {owner name:
{source_process, export_epoch}}, and the reader uses the bytes only if the owner's word still holds that value after
its data reads. It is not granted (a plan computes; a move is given up) when a block has no label, when one owner's
blocks were reported under different values, when the label is older than the owner's latest value (the read would
fail its check), when the owner's blocks are a gang arena's, or when the reader does not check (it does not declare
``export_epoch``). An owner that does not export with an epoch is read as before. Blocks of several of one owner's
claims, each labelled with its own hold, reported under one value, are granted with every hold their labels name
(the counted reads' rule): the reader checks each, so a reclaim of any one of them fails that read. Labels that
name one hold slot at two generations (a released claim's slot, taken again) are not granted: that check could
only fail.

Groups. An instance's GPU (``--instance-main gen``) holds a block on every member, each in its own process: its CLAIM
carries ``member_epochs``, [{member, source_process, export_epoch}], and the blocks take one label naming every member's
value. A read of them is granted only with such labels, each member's one value still current (its holds as one
owner's), and its ``epochs`` has an entry per member: the reader of member m's slices checks member m's word. Blocks
without it (a member did not report, or exports no epoch) are not granted: fewer hits, never bytes nobody checked;
counted per refused source (``epoch_grant_refused_group_unlabeled``) and said once per instance. A drop under an open
grant is marked ``invalidate_export`` as for one owner, and every member increments before it frees: the word's CPU
write and a fence, then the pages go back to the engine, whose kernels that overwrite them run only after that; a reader
reads the word only after its data read completed.

Settlement. Every grant stays open until its reader's terminal report: the request's LANDED (ok or not) for its plan
and its replace parts, a move's DONE (not "hung"; a hung move's "ended"). A drop of blocks an open grant reads, whose
owner's word still holds the granted value, invalidates first: a GPU drop is marked ``invalidate_export`` (the owner
increments before it frees the pages); a host arena's blocks are kept out of the free list and the arena's owner is
sent ``ORDERS.invalidate_export``, and they go back once its FREE shows its word past the granted value or the grant
settles, whichever comes first.

Off, nothing here runs, no label is made and every message is as before.

Counted reads (validation off). A gen that may free a running request's pages on its own (CAP_RETRACTS), alone at
its location, that exports with an epoch and hold slots (CAP_EXPORT_EPOCH, CAP_HOLD_SLOTS) and declares no
CAP_READ_PINS is read without a pin (the post-read counter): its claims' blocks take their label
(the word and the claim's hold), and a plan's load that reads a running request's copy there (core Lease.pins) is
granted under those labels, the holds of every running copy it reads in one entry; its reader checks them after its
data reads (a retract moves the hold before the engine frees the pages: that request's read fails alone). A gen
landing's read (GEN_PLAN) of a gen with page words carries every block's token, a finished request's too: what the
directory lists a page as is compared with the page wherever the page is used. Nothing else changes: the other loads
carry no epochs (their copies stay lease-protected), no grant stays open, no drop invalidates, and the owner's
metadata is relayed to its readers. A counted gen that declares d_yield takes resting
pages back on its own, each under the resting hold of its claim, whose slot it moves before it frees a page: every
load of it, a plan's or a gen landing's (GEN_PLAN, prefixstream.py), a finished request's copy too, and a ctx pool's
pull of its pages (``_move_grant``), is granted under its blocks' labels (one word, every hold they name;
``_read_grant``), and the holds it moved relabel what they keep (``_relabel_holds``)."""

from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np

from atrium.service import hungmoves
from atrium.service import protocol as P
from atrium.service.instance import Gang

__all__ = ["ExportEpochs"]


#: the epoch of an open grant that only its own end closes (``_note_open``): no word passes it
_TO_ITS_END = float("inf")


def _holds(holds) -> dict:
    """A grant's hold slots for its reader to check: {"holds": [[slot, generation], ...]}; {} for none."""
    return {"holds": [list(h) for h in holds]} if holds else {}


class ExportEpochs:
    """A mixin of ``AtriumService`` (service.py)."""

    def _epoch_init(self) -> None:
        self._epoch_labels = []  # label id -> (source_process, export_epoch), or (None, ((member, sp, ep), ...))
        #: label id -> its key when made: a claim's hold as claimed, which a relabel never changes (its pages' token)
        self._epoch_claims = []
        self._epoch_ids: Dict[Tuple[bytes, int], int] = {}
        #: (ATRIUM_D_LAND_ADOPT) a claim's label id -> {an earlier claim's key: the label of the blocks it took over
        #: from that claim}: its hold, their token (``_epoch_taken_label``); a move of its hold relabels them too
        self._epoch_taken: Dict[int, Dict[tuple, int]] = {}
        #: open grants: key ("plan", the request's record: one attempt, its loads and replace parts) / ("move", move id)
        #: / ("gen", request) and ("lease", lease id), noted at a loss (``_note_open``) -> [(location id, owner, granted
        #: epoch, slots)]
        self._open_grants: Dict[tuple, list] = {}
        #: a move into host slots: the labels its blocks take, from when the slots were reserved (move id -> labels)
        self._move_labels: Dict[int, np.ndarray] = {}
        #: host blocks an unsettled grant may still read, out of the free list: [owner, highest granted epoch, layer
        #: group, slots, grant keys]
        self._quarantine: list = []
        #: what grants, moves and leases may still use of lost arenas (``_note_open``): key -> [(layer group, slots)]
        self._noted: Dict[tuple, list] = {}
        #: the plans' leases whose host reads were noted (``_note_plans``): key -> lease, settled at its end
        self._noted_leases: Dict[tuple, object] = {}
        self._unlabelled_said = set()  # instances whose unlabelled blocks were logged once
        self._reader_refused_said = OrderedDict()  # the last 4096 reader/owner pairs warned on refusal
        #: a gen's held-window drops an open grant still reads: [participant, slots, since], sent when no open grant
        #: reads them, or at the latest lease_timeout_s later (_expire_snap_drops)
        self._deferred_snap_drops: list = []
        #: the gen locations read under the post-read counter (``_read_counted``)
        self._counted_locs = set()

    def _epoch_label(self, sp, ep, holds=()) -> int:
        """(source_process, export_epoch, holds): ``holds`` ((slot, generation), ...) of the owner's held window
        whose slot a reader checks as well (HoldGens); a group's: (None, ((member, sp, ep, holds), ...))."""
        key = (bytes(sp), int(ep), tuple(holds)) if sp is not None else (None, ep)
        i = self._epoch_ids.get(key)
        if i is None:
            i = self._epoch_ids[key] = len(self._epoch_labels)
            self._epoch_labels.append(key)
            self._epoch_claims.append(key)
        return i

    def _epoch_taken_label(self, j: int, old: int = -1, token=None) -> int:
        """The label of a block whose page the claim labelled ``j`` took over (ATRIUM_D_LAND_ADOPT): the claim's hold,
        which it moves before the page goes back (hold-slot readers), and the token the page's word keeps, its bytes
        unchanged (page-token readers): ``token`` as the gen reported it, else that of the block's earlier label
        ``old``. ``j`` when the token is the claim's own or unknown. Its own row, which the claim's hold moves reach
        (``_relabel_holds``): no other row has that pair."""
        key = self._epoch_claims[j]
        if token and key[0] is not None:
            claim = (key[0], key[1], (P.page_token_hold(token),))
        elif old >= 0:
            claim = self._epoch_claims[old]
        else:
            return j
        if claim == key:
            return j
        taken = self._epoch_taken.setdefault(j, {})
        d = taken.get(claim)
        if d is None:
            d = taken[claim] = len(self._epoch_labels)
            self._epoch_labels.append(self._epoch_labels[j])
            self._epoch_claims.append(claim)
        return d

    def _claimed_slots(self, g, msg, slots, a: int, b: int):
        """Blocks [a, b) of a gen's CLAIM, labelled with its hold; those at its positions "lent" are on pages another
        landing's claim registered (ATRIUM_D_LAND_LEND): labelled by their page's word ("lent_tokens")."""
        got = self._labelled(g, msg or {}, P.SlotList(slots[a:b]), msg)
        e = getattr(got, "e", None)
        if e is not None and len(e) and msg.get("lent") is not None:
            pos, tok = P.unpack(msg["lent"]), P.unpack(msg["lent_tokens"], np.uint64)
            sp, ep, _ = self._epoch_claims[int(e[0])]
            m = (pos >= a) & (pos < b) & (tok != 0)
            for t in np.unique(tok[m]).tolist():
                e[pos[m & (tok == t)] - a] = self._epoch_lent_label(sp, ep, P.page_token_hold(t))
        return got

    def _epoch_lent_label(self, sp, ep, hold) -> int:
        """The label of a block whose page several rows map, its word the token of ``hold``. No one hold moves before
        such a page goes back, so its hold is that slot at generation 0, which none ever has: a reader that checks
        only holds fails the read."""
        key = (sp, ep, "lent", hold)
        i = self._epoch_ids.get(key)
        if i is None:
            i = self._epoch_ids[key] = len(self._epoch_labels)
            self._epoch_labels.append((sp, ep, ((hold[0], 0),)))
            self._epoch_claims.append((sp, ep, (hold,)))
        return i

    @staticmethod
    def _epoch_of(msg) -> Optional[Tuple[bytes, int]]:
        re = msg.get("read_epoch")
        return None if not re else (bytes(re["source_process"]), int(re["export_epoch"]))

    # ------------------------------------------------------------------------------------------ labels
    def _labelled(self, p, msg, slots, snap=None):
        """``slots`` (a SlotList) labelled with the epoch participant ``p`` reports its bytes under in ``msg`` (its
        "read_epoch"); unchanged when validation is off, ``p`` does not export with an epoch, or the report carries
        none or another process's. ``snap``: a CLAIM's held window (its "hold" [slot, generation], a group's
        "member_holds", one entry per member, "slot" null for one holding nothing), whose hold slots join the label."""
        if p is None or slots is None or not (self.validate_epoch or p.loc in self._counted_locs):
            return slots
        group = self._group_of(p)
        if group is not None:
            return self._labelled_group(group, msg, slots, (snap or {}).get("member_holds"))
        if p.epoch is None:
            return slots
        got = self._epoch_of(msg)
        if got is None or got[0] != p.epoch[0]:
            self.counters["epoch_report_missing" if got is None else "epoch_report_foreign"] += 1
            return slots
        hold = (snap or {}).get("hold")
        slots.e = np.full(len(slots), self._epoch_label(*got, ((int(hold[0]), int(hold[1])),) if hold else ()),
                          np.int64)
        return slots

    def _prefill_fa_labelled(self, p, msg, slots):
        """A ctx's prefill copy (its report's "fa_slots"): ``_labelled`` with validation on (no ctx is read under the
        post-read counter), but unchanged at a ctx location lookups skip (``_ctx_unread``): no grant reads a running
        request's copy there, and it goes at the hand-off. (The report's window snapshots are labelled as any report:
        a lookup reads a snapshot wherever it rests.)"""
        if not self.validate_epoch or p.loc in self._ctx_unread_set:
            return slots
        return self._labelled(p, msg, slots)

    def _group_of(self, p) -> Optional[list]:
        """The members of ``p``'s instance when it has more than one (its blocks are a group's), else None."""
        ms = self.instances.get(p.instance["name"], ()) if p.instance else ()
        return list(ms) if len(ms) > 1 else None

    def _labelled_group(self, group, msg, slots, holds=None):
        """A group's blocks labelled with every member's epoch from ``msg``'s "member_epochs"; unchanged when no
        member exports with an epoch, or one does not or its report is missing or another process's (not granted)."""
        if all(m.epoch is None for m in group):
            return slots
        got = {e["member"]: (bytes(e["source_process"]), int(e["export_epoch"]))
               for e in msg.get("member_epochs") or ()}
        if any(m.epoch is None or m.name not in got or got[m.name][0] != m.epoch[0] for m in group):
            self.counters["epoch_report_missing_member"] += 1
            return slots
        # every member present or no grant: a null slot is "holds nothing", a missing entry is unlabelled
        hs = {e["member"]: ((int(e["slot"]), int(e["gen"])),) if e.get("slot") is not None else ()
              for e in holds or ()}
        if holds is not None and any(m.name not in hs for m in group):
            self.counters["epoch_report_missing_member_hold"] += 1
            return slots
        key = (None, tuple((m.name, *got[m.name], hs.get(m.name, ())) for m in group))
        slots.e = np.full(len(slots), self._epoch_label(*key), np.int64)
        return slots

    def _labelled_host(self, slots):
        """Host slots a move wrote, labelled per block with their arena owner's epoch as the service knows it."""
        if not self.validate_epoch or slots is None:
            return slots
        ar = P.split_global_slot(np.asarray(slots, np.int64))[0]
        e = np.full(len(slots), -1, np.int64)
        for a in np.unique(ar):
            arena = self.arenas[int(a)]
            if not isinstance(arena, Gang) and arena.owner.epoch is not None:
                e[ar == a] = self._epoch_label(*arena.owner.epoch)
        if (e >= 0).any():
            slots.e = e
        return slots

    def _reserve_labels(self, mv_id: int, dst_slots) -> None:
        """A move into host slots ``dst_slots`` (just reserved): the labels its blocks will take, the arena owners'
        epochs as the service knows them now."""
        if not self.validate_epoch:
            return
        e = self._labelled_host(P.SlotList(dst_slots)).e
        if e is not None:
            self._move_labels[mv_id] = e

    def _reserved_labels(self, mv_id: int, slots):
        """``slots`` (a move's host destination, done) with the labels kept at its reservation; the entry goes."""
        e = self._move_labels.pop(mv_id, None) if self._move_labels else None
        if e is not None and len(e) == len(slots):
            slots.e = e
        return slots

    def _epoch_advance(self, p, msg, out) -> None:
        """FREE "read_epoch": ``p``'s word advanced (a value of another process, or not newer, is ignored)."""
        got = self._epoch_of(msg)
        if got is None or p.epoch is None or got[0] != p.epoch[0] or got[1] <= p.epoch[1]:
            return
        p.epoch = got
        p.epoch_why = msg.get("epoch_why")
        self.counters["epoch_advances"] += 1
        if p.epoch_why:
            self.counters[f"epoch_advances_{p.epoch_why}"] += 1
        # grants under an older value cannot validate any more: nothing they read needs keeping
        for key in [k for k, ents in self._open_grants.items() if all(o is p and ep < got[1] for _, o, ep, _ in ents)]:
            del self._open_grants[key]
        if self._deferred_snap_drops:
            self._send_deferred_snap_drops(out)
        if self._quarantine:
            self._release_quarantine(lambda q: q[0] is p and q[1] < got[1], out)

    def _relabel_holds(self, p, moved) -> None:
        """``p`` moved the slots of holds whose pages it still keeps (``moved``: [slot, old, new] generations; old: the
        one the service labelled them with): the blocks a hold keeps carry the new value, so a read of them validates.
        A claim labels all its blocks with one label (its hold's), which changes in place and is indexed under its
        new key, so the hold's next move finds it. A label under an older word is stale anyway (counted
        ``epoch_relabel_stale``, looked up at most 64 words back; unknown past that: stale too);
        ``epoch_relabel_unknown`` counts a hold no label names (a late report changes nothing)."""
        if not (self.validate_epoch or p.loc in self._counted_locs) or p.epoch is None:
            return
        sp, ep = bytes(p.epoch[0]), int(p.epoch[1])
        first = int(p.read_epoch["export_epoch"]) if p.read_epoch else ep
        for slot, old, new in moved:
            h = ((int(slot), int(old)),)
            i = self._epoch_ids.pop((sp, ep, h), None)
            if i is None:
                older = range(ep - 1, max(first, ep - 64) - 1, -1)
                stale = ep - first > 64 or any((sp, e, h) in self._epoch_ids for e in older)
                self.counters["epoch_relabel_stale" if stale else "epoch_relabel_unknown"] += 1
                continue
            key = (sp, ep, ((int(slot), int(new)),))
            self._epoch_labels[i] = key
            self._epoch_ids.setdefault(key, i)
            self.counters["epoch_relabels"] += 1
            if self._epoch_taken:  # (the blocks its claim took over: the same hold, their own token)
                for d in self._epoch_taken.get(i, {}).values():
                    self._epoch_labels[d] = key

    # ------------------------------------------------------------------------------------------ grants
    def _copy_labels(self, run, a, b, loc) -> Optional[np.ndarray]:
        """Labels of blocks [a, b) of ``run`` at location ``loc`` (-1: none), as ``_copy_slots`` finds the slots;
        None when no copy there has any, or validation is off."""
        return self.core.copy_labels(run, a, b, loc) if self.validate_epoch else None

    def _src_labels(self, mv) -> Optional[np.ndarray]:
        """Labels of a move's source blocks (``_src_slots``'s); None when validation is off."""
        if not self.validate_epoch:
            return None
        return self.core.move_src_labels(mv)

    @staticmethod
    def _counted_gen(p, members: int) -> bool:
        """Whether gen ``p``, one of ``members`` processes at its location, is read under the post-read counter with
        validation off (the module's "Counted reads"): asked at the build (_read_counted) and by d_yield's hello."""
        return (p.role == "gen" and bool(p.declares(P.CAP_RETRACTS)) and not p.declares(P.CAP_READ_PINS)
                and members == 1 and p.epoch is not None and bool(p.declares(P.CAP_HOLD_SLOTS)))

    def _read_counted(self, p, members) -> bool:
        """Whether gen ``p`` (``members``: its instance's) is read under the post-read counter (the module's "Counted
        reads"); records its location."""
        if not self._counted_gen(p, len(members)):
            return False
        self._counted_locs.add(p.loc)
        p.loc.read_counted = True
        return True

    @staticmethod
    def _counted_reader(reader) -> bool:
        """Whether ``reader`` may read a counted grant: every check of _read_grant that depends on its reader, as
        _counted_grants asks only this of a group's later stages."""
        return reader.declares(P.CAP_EXPORT_EPOCH) and reader.declares(P.CAP_HOLD_SLOTS)

    def _read_grant(self, reader, lease, src, run, x, y, slots, tokens=None) -> Tuple[bool, Optional[dict]]:
        """A read of blocks [x, y) of ``run`` (``slots``) at location ``src`` under ``lease`` (a plan's FA load, a
        gen-landing grant's; None: a pull, ``_move_grant``): ``_grant``; from a counted location, under the labels of
        the running copies it reads there (lease.pins), and none when it reads none. A d_yield gen frees resting pages
        on its own (it moves their hold first): every block of a read there is granted under its label. ``tokens`` (a
        gen landing's, zeros over [x, y)): for a reader that checks page tokens of an owner with page words, each
        checked block's token (its claim's, ``_epoch_claims``: a relabel or a take-over keeps it; 0: not checked) and
        the owner's word alone, no hold: a hold's slot moved or reused fails no read of pages whose bytes stayed. It
        checks every block then, a finished request's too: a landing maps those pages where they are (land adopt)."""
        if src not in self._counted_locs:
            return self._grant(reader, src.id, slots, self._copy_labels(run, x, y, src))
        owner = self.by_loc.get(src.id)
        worded = (tokens is not None and owner is not None and "page_address" in (owner.read_epoch or {})
                  and reader.declares(P.CAP_PAGE_TOKENS))
        if owner is not None and (owner.d_yield or worded):
            cut = [(x, y)]
        else:
            pins = lease.pins.get(src, ()) if lease is not None else ()
            cut = [(max(a, x), min(b, y)) for r, a, b in pins if r is run and a < y and b > x]
            if not cut:
                return True, None
        if owner is None or owner.epoch is None:
            return self._refuse_grant("unlabelled")
        if not self._counted_reader(reader):
            return self._refuse_grant("reader")
        labels = [self.core.copy_labels(run, a, b, src) for a, b in cut]
        if any(x is None or (x < 0).any() for x in labels):
            return self._refuse_grant("unlabelled")
        ids, at = np.unique(np.concatenate(labels), return_inverse=True)
        ids = ids.tolist()
        keys = [self._epoch_labels[i] for i in ids]
        claims = None
        if worded:
            claims = [self._epoch_claims[i] for i in ids]
            if all(c[0] is not None and len(c[2]) == 1 for c in claims):  # (page words: each block one claim's token)
                keys = [(sp, ep, ()) for sp, ep, _ in keys]
            else:
                claims = None
        e = self._word_grant(owner, keys)
        if e is None:
            return False, None
        if claims is not None:
            tokens[:] = np.array([P.page_token(*c[2][0]) for c in claims], np.uint64)[at]
        self.counters["epoch_grants_counted"] += 1
        return True, {owner.name: e}

    def _src_gens(self, mv, owner) -> dict:
        """{"src_gens"} of the ORDERS entry of move ``mv`` out of gen ``owner``: the page tokens its source blocks are
        listed under, which the gen compares once it copied them; {} without page words, or with a block of no one claim."""
        if mv.kind != "fa" or "page_address" not in (owner.read_epoch or {}):
            return {}
        lab = self.core.move_src_labels(mv)
        if lab is None or (lab < 0).any():
            self.counters["move_src_unlabelled"] += 1  # (a copy whose claim came without the rank's epoch)
            return {}
        ids, at = np.unique(lab, return_inverse=True)
        claims = [self._epoch_claims[i] for i in ids.tolist()]
        if any(c[0] is None or len(c[2]) != 1 for c in claims):
            self.counters["move_src_no_token"] += 1  # (a group's, or a claim without a hold slot: it wrote no word)
            return {}
        return {"src_gens": P.pack(np.array([P.page_token(*c[2][0]) for c in claims], np.uint64)[at], np.uint64)}

    def _word_grant(self, o, labels) -> Optional[dict]:
        """Owner ``o``'s grant entry for blocks labelled ``labels`` [(source_process, export_epoch, holds)]: one word,
        the owner's current one, with every hold the labels name (a read over several of its claims, each labelled
        with its own hold, is checked against each of them); None when refused (counted)."""
        words, holds = set(), {}
        for sp, ep, hs in labels:
            if o.epoch is None or sp != o.epoch[0]:
                self._refuse_grant("foreign")
                return None
            if ep < o.epoch[1]:
                self.counters[f"epoch_grant_refused_stale_by_{o.epoch_why}"] += 1
                self._refuse_grant("stale")
                return None
            words.add(ep)
            for slot, gen in hs:
                if holds.setdefault(slot, gen) != gen:  # (a released claim's slot, taken again: the check must fail)
                    self._refuse_grant("hold_reused")
                    return None
        if len(words) > 1:
            self._refuse_grant("mixed")
            return None
        return {"source_process": o.epoch[0], "export_epoch": words.pop(), **_holds(sorted(holds.items()))}

    def _owners_of(self, loc_id: int, slots) -> Optional[list]:
        """Per block, the participant whose process owns its bytes at location ``loc_id`` (a GPU location's rank, a
        host block's arena owner); None for a group's blocks (an instance's GPU or its gang arena)."""
        q = self.by_loc.get(loc_id)
        if q is not None:
            if q.instance and len(self.instances.get(q.instance["name"], ())) > 1:
                return None
            return [q] * len(slots)
        ar = P.split_global_slot(np.asarray(slots, np.int64))[0]
        out = []
        for a in ar.tolist():
            arena = self.arenas[int(a)]
            if isinstance(arena, Gang):
                return None
            out.append(arena.owner)
        return out

    def _move_grant(self, reader, mv, slots) -> Tuple[bool, Optional[dict]]:
        """A pull's read of move ``mv``'s source ``slots`` into ``reader``'s GPU: an FA move's as a plan's load
        (``_read_grant``: from a d_yield gen every block under its hold's label, checked after the data), a
        snapshot's under its labels."""
        if mv.kind == "fa":
            return self._read_grant(reader, None, mv.src, mv.run, mv.a, mv.b, slots)
        return self._grant(reader, mv.src.id, slots, self._src_labels(mv))

    def _grant(self, reader, loc_id: int, slots, labels) -> Tuple[bool, Optional[dict]]:
        """Whether ``reader`` may be granted a read of ``slots`` (labels ``labels``) at location ``loc_id``, and the
        grant's "epochs" (None: nothing to check). Off: (True, None)."""
        if not self.validate_epoch:
            return True, None
        owners = self._owners_of(loc_id, slots)
        if owners is None:
            q = self.by_loc.get(loc_id)
            if q is not None:
                group = list(self.instances.get(q.instance["name"], ()))
            else:
                arenas = [self.arenas[int(a)] for a in np.unique(P.split_global_slot(np.asarray(slots, np.int64))[0])]
                group = [m.owner for a in arenas for m in (a.members if isinstance(a, Gang) else [a])]
            if q is not None:  # (an instance's GPU: only under every member's epoch, even when none exports one)
                return self._group_grant(reader, group, labels)
            if all(m.epoch is None for m in group):
                return True, None
            return self._refuse_grant("group")
        exporting = {id(o): o for o in owners if o.epoch is not None}
        if not exporting:
            return True, None
        if not reader.declares(P.CAP_EXPORT_EPOCH):
            for owner in exporting.values():
                self._warn_epoch_reader(reader, owner)
            return self._refuse_grant("reader")
        if labels is None:
            return self._refuse_grant("unlabelled")
        epochs = {}
        for o in exporting.values():
            mine = np.asarray([lab for lab, ow in zip(np.asarray(labels).tolist(), owners) if ow is o], np.int64)
            ids = np.unique(mine)
            if (ids < 0).any():
                return self._refuse_grant("unlabelled")
            e = self._word_grant(o, [self._epoch_labels[i] for i in ids.tolist()])
            if e is None:
                return False, None
            epochs[o.name] = e
        if any("holds" in e for e in epochs.values()) and not reader.declares(P.CAP_HOLD_SLOTS):
            return self._refuse_grant("reader_holds")  # (a word-only reader: a hold's release moves no word)
        self.counters["epoch_grants"] += 1
        return True, epochs

    def _group_grant(self, reader, group, labels) -> Tuple[bool, Optional[dict]]:
        """A read of an instance's GPU blocks: granted only with group labels naming every member, each member's one
        current epoch (``_word_grant``); its "epochs" has an entry per member."""
        if not reader.declares(P.CAP_EXPORT_EPOCH):
            for owner in group:
                self._warn_epoch_reader(reader, owner)
            return self._refuse_grant("reader")
        ids = None if labels is None else np.unique(np.asarray(labels, np.int64)).tolist()
        if ids is None or ids[0] < 0 or any(self._epoch_labels[i][0] is not None for i in ids):
            return self._group_unlabelled(group)
        per = [{n: (sp, ep, hs) for n, sp, ep, hs in self._epoch_labels[i][1]} for i in ids]
        epochs = {}
        for m in group:
            e = self._word_grant(m, [d.get(m.name, (None, -1, ())) for d in per])
            if e is None:
                return False, None
            epochs[m.name] = e
        if any("holds" in e for e in epochs.values()) and not reader.declares(P.CAP_HOLD_SLOTS):
            return self._refuse_grant("reader_holds")  # (a word-only reader: a hold's release moves no word)
        self.counters["epoch_grants"] += 1
        self.counters["epoch_grants_group"] += 1
        return True, epochs

    def _warn_epoch_reader(self, reader, owner) -> None:
        """A reader refusal's configuration warning, once per retained participant-name pair."""
        pair = (reader.name, owner.name)
        if pair in self._reader_refused_said:
            return
        if len(self._reader_refused_said) == 4096:
            self._reader_refused_said.popitem(last=False)
        self._reader_refused_said[pair] = None
        print(f"[atrium-svc] WARNING: reader {reader.name} does not declare the export-epoch capability; "
              f"every grant over owner {owner.name}'s exported pages will be refused; for an SGLang reader set "
              "ATRIUM_SGL_EXPORT_EPOCH=1 (and, on a pipelined P, ATRIUM_SGL_P_LAND_THREAD=1), "
              "or run the owner without the export epoch", flush=True)

    def _group_unlabelled(self, group) -> Tuple[bool, None]:
        """An instance's blocks without every member's label: not granted, counted per refused source and said once
        per instance (a deployment whose members export no epoch reads nothing of the instance)."""
        name = group[0].instance["name"]
        if name not in self._unlabelled_said:
            self._unlabelled_said.add(name)
            why = ("members report no export epoch" if any(m.epoch is None for m in group)
                   else "its members' epochs were not reported with the blocks")
            print(f"[atrium-svc] EPOCH instance {name}: {why}; its blocks are not granted for reads", flush=True)
        return self._refuse_grant("group_unlabeled")

    def _epoch_record(self, key: tuple, loc_id: int, slots, epochs: Optional[dict]) -> None:
        """A grant sent: open until ``_epoch_settle(key)`` (a counted read's is not kept: nothing waits for it)."""
        if not epochs or not self.validate_epoch:
            return
        owners = self._owners_of(loc_id, slots)
        s = np.asarray(slots, np.int64)
        if owners is None:  # (a group's: an entry per member, over all the slots)
            for m in self._group_of(self.by_loc[loc_id]) or ():
                if m.name in epochs:
                    self._open_grants.setdefault(key, []).append((loc_id, m, int(epochs[m.name]["export_epoch"]), s))
            return
        for o in {id(o): o for o in owners}.values():
            if o.name in epochs:
                mine = np.fromiter((ow is o for ow in owners), bool, len(owners))
                self._open_grants.setdefault(key, []).append((loc_id, o, int(epochs[o.name]["export_epoch"]), s[mine]))

    def _epoch_settle(self, key: tuple, out) -> None:
        """The reader's terminal report of grant ``key``: it reads nothing more under it."""
        if self._open_grants.pop(key, None) is None:
            return
        self._noted.pop(key, None)
        self.counters["epoch_grants_settled"] += 1
        if self._deferred_snap_drops:
            self._send_deferred_snap_drops(out)
        if self._quarantine:
            self._release_quarantine(lambda q: key in q[4] and not (q[4] - {key}) & set(self._open_grants), out)

    def _open_over(self, loc_id: int, slots) -> Dict[str, tuple]:
        """{owner name: (owner, highest granted epoch, grant keys)} of the open grants that read any of ``slots`` at
        location ``loc_id`` and that the owner's word still validates."""
        out = {}
        s = np.asarray(slots, np.int64)
        for key, ents in self._open_grants.items():
            for lid, o, ep, sl in ents:
                if lid != loc_id or o.epoch is None or ep < o.epoch[1] or not np.isin(sl, s).any():
                    continue
                prev = out.get(o.name)
                out[o.name] = (o, max(ep, prev[1]) if prev else ep, (prev[2] if prev else set()) | {key})
        return out

    def _defer_snap_drop(self, p, slots) -> bool:
        """A drop of a gen's held window (its main copy) while an open grant reads it waits for that grant to settle
        (its reader's LANDED, or the lease's end when the reader is lost): the gen frees nothing a granted read may
        still read, and moves no word or slot for it."""
        if not self.validate_epoch or not self._open_grants or not self._open_over(p.loc_id, slots):
            return False
        self._deferred_snap_drops.append([p, np.asarray(slots, np.int64), self._now])
        self.counters["epoch_snap_drops_deferred"] += 1
        return True

    def _send_deferred_snap_drops(self, out, expire_before=None) -> None:
        """The deferred drops no open grant reads any more go now; ``expire_before``: also those deferred before it
        (a reader that never reported: its grant stays open), marked invalidate_export so the gen moves the hold's
        slot before it frees the pages (that read fails its check)."""
        keep = []
        for p, sl, t0 in self._deferred_snap_drops:
            if p.lost:
                continue
            read = bool(self._open_grants) and self._open_over(p.loc_id, sl)
            if read and (expire_before is None or t0 > expire_before):
                keep.append([p, sl, t0])
                continue
            out.append((p.name, {"t": P.ORDERS, "drops": [{"kind": "snap", "slots": P.pack(sl),
                                                           **({"invalidate_export": True} if read else {})}]}))
            self.counters["epoch_snap_drops_expired" if read else "epoch_snap_drops_sent"] += 1
        self._deferred_snap_drops = keep

    def _expire_snap_drops(self, now, out) -> None:
        """A tick: a deferred drop waits at most lease_timeout_s (the bound of a held window kept for a read)."""
        if self._deferred_snap_drops and self.lease_timeout_s:
            self._send_deferred_snap_drops(out, now - self.lease_timeout_s)

    def _drop_invalidates(self, p, slots) -> bool:
        """A drop of GPU pages ``slots`` of ``p``'s location: whether the owner must increment before it frees them."""
        if not self.validate_epoch or not self._open_grants:
            return False
        if self._open_over(p.loc_id, slots):
            self.counters["epoch_drop_invalidates"] += 1
            return True
        return False

    def _host_drop_kept(self, d, lg, per) -> Optional[np.ndarray]:
        """A host drop: the slots an open grant may still read are kept out of the free list (their arena owners are
        told to increment: ORDERS ``invalidate_export``); the rest, to free now (all of them when none is read)."""
        s = np.asarray(d.slots, np.int64)
        if not self.validate_epoch or not self._open_grants:
            return s
        over = self._open_over(d.loc.id, s)
        if not over:
            return s
        ar = P.split_global_slot(np.where(s >= 0, s, 0))[0]
        free = np.ones(s.size, bool)
        for name, (o, ep, keys) in over.items():
            read = np.zeros(s.size, bool)
            for lid, ow, _, sl in (e for k in keys for e in self._open_grants[k]):
                if lid == d.loc.id and ow is o:
                    read |= np.isin(s, sl)
            mine = read & (s >= 0) & np.fromiter((self.arenas[int(a)].owner is o for a in ar), bool, s.size)
            if mine.any():
                self._quarantine.append([o, ep, lg, s[mine], set(keys)])
                free &= ~mine
                per.setdefault(o.name, {"moves": [], "drops": []})["invalidate_export"] = True
                self.counters["epoch_host_blocks_kept"] += int(mine.sum())
        if not free.all():
            self._route_items(hungmoves.recap(self, s[~free]), per)
        return s[free]

    def _note_open(self, key, loc_id, p, slots, dead, kind) -> None:
        """The slots of ``slots`` (``kind`` fa or snap: of the full-attention or the window layer group) in arenas
        ``dead``, whose owner ``p`` is lost: grant, move or lease ``key`` may still read or write them, whatever epoch
        comes, until it ends. A rank that only lost its session comes back with the same memory, so a late access there
        would meet the bytes of a block placed since: ``_hold_open``."""
        m = self._in_arenas_mask(slots, dead)
        if m is not None and any(m):
            s = np.asarray(slots, np.int64)[m]
            self._open_grants.setdefault(key, []).append((loc_id, p, _TO_ITS_END, s))
            self._noted.setdefault(key, []).append((self.fa_lg if kind == "fa" else self.win_lg, s))

    def _note_reads(self, p, dead) -> None:
        """(before a loss cuts the leases) ``_note_open`` of every landing's grant and every answered plan's reads."""
        if dead:
            self._note_landings(p, dead)
            self._note_plans(p, dead)

    def _note_plans(self, p, dead) -> None:
        """The host slots answered plans read (their leases' ranges, a snapshot), noted under their lease until it
        ends, however it ends (``_noted_ends``). Not with slot generations: a plan's host load carries them and its
        reader checks them after its data, so a slot written again since fails that read."""
        if self.slot_gens:
            return
        rs = (*self.reqs.values(), *self.orphans.values(), *(r for x in self._landing.values() for r in x))
        for ls in {id(r.lease): r.lease for r in rs
                   if r.lease is not None and not r.lease.released and r.deferred is None}.values():
            key = ("lease", ls.id)
            for run, a, b, loc in self.core.lease_ranges(ls):
                if loc.kind == "host":
                    self._note_open(key, loc.id, p, self._copy_slots(run, a, b, loc), dead, "fa")
            sv = self.core.snap_view(ls.snap)
            if sv is not None and sv.loc.kind == "host":
                self._note_open(key, sv.loc.id, p, sv.slots, dead, "snap")
            if key in self._noted:
                self._noted_leases[key] = ls

    def _noted_ends(self, out) -> None:
        """(a tick) The noted reads of plans whose lease ended since (its LANDED, a void, its request's end, its ctx's
        loss, its time-out) end."""
        for key in [k for k, ls in self._noted_leases.items() if ls.released]:
            del self._noted_leases[key]
            self._epoch_settle(key, out)

    def _hold_open(self, ar) -> None:
        """Arena ``ar`` starts afresh under a new session of its owner's name: the slots noted open there stay out of
        its free list, per layer group, quarantined until the last of their grants, moves and leases ends."""
        held = {}
        for key, ents in self._noted.items():
            for lg, s in ents:
                i, slot = P.split_global_slot(s)
                mine = (i == ar.idx) & (slot < ar.num_slots.get(lg, 0))
                if mine.any():
                    h = held.setdefault(lg, ([], set()))
                    h[0].append(s[mine])
                    h[1].add(key)
        for lg, (ss, keys) in sorted(held.items()):
            s = np.unique(np.concatenate(ss))
            free = ar.alloc[lg]
            free.release(np.setdiff1d(free.alloc(free.free), P.split_global_slot(s)[1]))
            self._quarantine.append([ar.owner, _TO_ITS_END, lg, s, keys])
            self.counters["arena_open_slots_held"] += int(s.size)

    def _still_owned(self, q) -> bool:
        """Whether quarantined entry ``q``'s blocks are still in the arenas it took them from: their owner is the same
        process (a new process under its name reset the arena, which hands those slots out afresh)."""
        return all(self.arenas[int(a)].owner is q[0] for a in np.unique(P.split_global_slot(q[3])[0]).tolist())

    def _release_quarantine(self, done, out) -> None:
        """Quarantined host blocks for which ``done(entry)`` holds go back to their arenas; an entry whose arena was
        rebuilt since goes without freeing anything. The capacity is set once they are out of the list."""
        keep, back = [], []
        for q in self._quarantine:
            if not self._still_owned(q):
                self.counters["epoch_host_blocks_rebuilt"] += int(q[3].size)
            else:
                (back if done(q) else keep).append(q)
        if len(keep) == len(self._quarantine):
            return
        self._quarantine = keep
        for q in back:
            self._free_host(q[2], q[3])
            self.counters["epoch_host_blocks_back"] += int(q[3].size)
        if back:
            self._route(hungmoves.recap(self, np.concatenate([q[3] for q in back])), out)
        self._retry_slot_waits(out)

    def _epoch_held(self, node) -> Dict[int, int]:
        """{layer group: slots} quarantined in the arenas of ``node`` (out of its capacity, like hung moves')."""
        out = {}
        for q in self._quarantine:
            o, _, lg, s, _ = q
            if not self._still_owned(q):
                continue
            a = P.split_global_slot(s)[0]
            for ai in np.unique(a).tolist():
                if self.arenas[ai].node == node and not self.arenas[ai].owner.lost:
                    out[lg] = out.get(lg, 0) + int((a == ai).sum())
        return out

    def _refuse_grant(self, why: str) -> Tuple[bool, None]:
        self.counters[f"epoch_grant_refused_{why}"] += 1
        return False, None

    # ------------------------------------------------------------------------------------------ relays
    def _epoch_meta(self, p) -> dict:
        """``{"read_epoch": its hello's metadata}`` for a participant that exports with an epoch, validation on or its
        location counted; {} otherwise (the message as before)."""
        return ({"read_epoch": p.read_epoch} if p is not None and p.read_epoch is not None
                and (self.validate_epoch or p.loc in self._counted_locs) else {})
