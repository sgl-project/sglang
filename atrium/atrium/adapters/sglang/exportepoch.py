# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The process's export word, kept by its startup owner across mover rebuilds and logical re-hellos."""

import collections
import contextlib
import logging
import os
import threading
import time
from typing import Optional

import numpy as np

from atrium.mover.epoch import EpochWord, ExportIdentity, build_lib
from atrium.service.protocol import HOLD_CAUSES, hold_fields, hold_value, page_token  # noqa: F401 - (one packing)

__all__ = ["ExportEpoch", "HoldGens", "PageWords", "ReadChecks", "WordZeros", "hold_fields", "hold_value",
           "process_epoch"]
log = logging.getLogger(__name__)

_PROCESS_EPOCH = None
_COUNTER = hold_value(-1, HOLD_CAUSES[0]) >> 3  # (a slot value's counter field, bits 3..: hold_value's one packing)


def process_epoch(hold_slots: int, pages: int = 0):
    """Created after the scheduler's fork, once per physical process, never once per logical boot or mover, and sized
    then: its registered allocation cannot grow during a rebuild. ``hold_slots``: one per page of its pool
    (``ExportEpoch``); ``pages``: its page words' (``PageWords``), 0 for none."""
    global _PROCESS_EPOCH
    pid = os.getpid()
    if _PROCESS_EPOCH is None or _PROCESS_EPOCH[0] != pid:
        _PROCESS_EPOCH = (pid, ExportEpoch(hold_slots=hold_slots, pages=pages))
    owner = _PROCESS_EPOCH[1]
    if len(owner.holds.memory) < hold_slots or (owner.pages.memory.size if owner.pages else 0) < pages:
        raise ValueError("the generation pool must be sized before its first mover; "
                         "registered generation memory cannot grow during a rebuild")
    return owner


class ExportEpoch:
    """The word and, beside it in the same registered allocation, ``hold_slots`` per-hold generation slots (8 bytes
    each) and ``pages`` page words (``PageWords``). A slot belongs to one claimed hold or pull at a time and each has at
    least one page of its own, so one slot per page of the pool means a claim always finds one."""

    def __init__(self, identity=None, *, hold_slots: int, pages: int = 0):
        if pages and hold_slots >= 1 << 24:
            raise ValueError("page words carry a hold slot in 24 bits (protocol.page_token)")
        self.identity = identity if identity is not None else ExportIdentity()
        self.memory = np.zeros(1 + hold_slots + pages, np.uint64)
        self.word = EpochWord(self.memory.ctypes.data)
        self.word.start(self.identity)
        self.holds = HoldGens(self.memory[1:1 + hold_slots])
        self.pages = PageWords(self.memory[1 + hold_slots:]) if pages else None
        self.lent_refs = None  # ATRIUM_D_LAND_LEND: per page, the rows that map it (landlend.Lends.refs)
        self.agents = []
        self.on_advance = None
        self.movers = []
        self.readers = []

    def register(self, nic) -> None:
        """NIXL pins the word for each live agent; its allocation outlives all movers."""
        nic.register([(self.word.address, self.memory.nbytes)], "DRAM")  # (the word and the hold slots)
        self.agents.append(nic)

    def report(self) -> dict:
        return {"source_process": self.identity.source_process, "export_epoch": self.word.value}

    def bump(self) -> None:
        self.word.bump()
        if self.on_advance is not None:
            self.on_advance()

    @property
    def increments(self):
        # The native word already serializes concurrent advances; no Python read-modify-write counter.
        return self.word.value - self.identity.first

    def metadata(self, registrations: list) -> dict:
        return {**self.report(), "epoch_address": self.word.address, "hold_address": self.holds.address,
                **({"page_address": self.pages.address} if self.pages is not None else {}),
                "epoch_registration": {"nic": registrations}}

    def take(self, pages):
        """A claim's hold (``HoldGens.take``); with page words its ``pages`` take its token first (before the claim
        is reported, so before any reader is advised them): the pages its landing wrote, never one it took over
        (ATRIUM_D_LAND_ADOPT: its bytes did not change, its word stays)."""
        hold = self.holds.take()
        if hold is not None and self.pages is not None:
            self.pages.store(pages, page_token(*hold))
        return hold

    def words_of(self, g) -> Optional[np.ndarray]:
        """The words of claim ``g``'s pages when its landing took pages over: read with the claim (scheduler thread),
        since the pages may be another landing's when the claim is sent."""
        return None if self.pages is None or (g.adopted is None and g.lent is None) else self.pages.memory[g.pages]

    def put(self, slot: int, pages, why: str = "end") -> None:
        """A claim's hold ends (``HoldGens.put``); with page words its ``pages`` go to 0 first: they may go back
        (counted ``end_<why>`` by ``PageWords.zeros``). Not the pages rows map that several landings share: other
        rows may keep their bytes, and the keeper frees them (its free sets their word)."""
        if self.pages is not None:
            if self.lent_refs is not None and why != "degrade":
                pages = pages[self.lent_refs[pages] == 0]
            if self.pages.zeros is not None:
                self.pages.zeros.note(pages, "end_" + why)
            self.pages.store(pages, 0)
        self.holds.put(slot)


class HoldGens:
    """Per-hold generations: a claimed hold takes a slot (its generation moves on, cause "claim") and reports
    (slot, generation) with its claim; a release a granted read may not have finished with first moves the slot on
    (the store completed, as the word's bump), then frees the pages. A reader reads the slot after its data read: a
    changed value is that one hold's invalidation, never the member's or the group's."""

    def __init__(self, memory: np.ndarray):
        self.memory = memory
        self.address = int(memory.ctypes.data)
        self._lib = build_lib()
        self.free = list(range(len(memory) - 1, -1, -1))
        self._held = np.zeros(len(memory), bool)

    def take(self):
        """(slot, generation) for a new claimed hold; None when every slot is held."""
        while self.free:
            s = self.free.pop()
            if not self._held[s]:
                self._held[s] = True
                return s, self.invalidate(s, "claim")
        return None

    def invalidate(self, slot: int, why: str, kept: int = 0) -> int:
        """Move the slot on (before the hold's pages are freed); the new generation. ``kept``: a cut's leading pages
        that stay held (bits 40..63), so a reader of only those tells an excess invalidation from a necessary one.
        One atomic step (native compare-and-swap): two threads that move one slot (the prefill tier's scheduler and
        its pool thread's early read, leadclaim.py) lose no move."""
        return int(self._lib.atrium_hold_advance(self.address + 8 * slot, hold_value(0, why, kept), 3, _COUNTER))

    def put(self, slot: int) -> None:
        """The hold is gone (its pages freed): the slot is free again; the next take moves it on before reuse."""
        self._held[slot] = False
        self.free.append(slot)


class PageWords:
    """read_at_pick on a decode rank: a word per page of its pool. A claim stores its hold's token (protocol.page_token)
    in each of its pages and a page's word goes to 0 before the page goes back to the allocator (every free Atrium
    makes, PagePool.free: the keeper's and d_yield's reclaim; a claim's end before SGLang frees a retracted request's
    pages). A word changes only when its page's bytes can change: a free (0) and the claim of a landing that wrote the
    page; a take-over (ATRIUM_D_LAND_ADOPT, _LEND) changes the page's owner, not its word. A reader checks the word of
    each page it read against the token its label
    names, so a drop moves only the dropped pages' words: the pages a hold keeps stay valid, nothing is relabelled
    (one slot per claim moved for any of its pages: every reader of the others failed)."""

    #: ATRIUM_D_WORD_ZERO_STATS: the WordZeros every free that zeroes words notes them to (decode.attach); None: off
    zeros = None
    #: (a prefill tier's SID words, ATRIUM_SGL_P_TIER_SID_WORDS) the next SID of this process's tier: a rebuilt tier
    #: takes SIDs above every SID these words held (ptierchain.py), never one a reader may still have a plan of
    sid = 0

    def __init__(self, memory: np.ndarray):
        self.memory = memory
        self.address = int(memory.ctypes.data)
        self._lib = build_lib()

    def store(self, pages, value: int) -> None:
        """``pages``' words set to ``value``, the stores completed when it returns (``atrium_gens_store``)."""
        self.put(pages, np.full(len(pages), value, np.uint64))

    def put(self, pages, values) -> None:
        """Each of ``pages``' words set to its own of ``values``, the stores completed when it returns."""
        s, v = np.ascontiguousarray(pages, np.int64), np.ascontiguousarray(values, np.uint64)
        if s.size:
            self._lib.atrium_gens_store(self.address, s.ctypes.data, v.ctypes.data, s.size)


class WordZeros:
    """ATRIUM_D_WORD_ZERO_STATS: the page words a decode rank sets to 0 while they hold a claim's token, by the path
    that zeroes them (the keeper's ``drop``, ``untracked``, ``drop_rid``, ``release_all``, ``declined``,
    ``adopt_returned``, ``write_kept``; ``yield``; a claim's ``end_<why>``): ``word_zero_<path>`` words and
    ``word_zero_calls_<path>`` calls on the stats line, and a ring of the last ``RING`` (time, path, token, pages,
    lowest page), one per token a call zeroes, said at exit, so a reader's failed check (its want token) joins to the
    free that zeroed its page."""

    RING = 16384

    def __init__(self, memory: np.ndarray, clock=time.time):
        self.memory, self.clock = memory, clock
        self.counters = collections.Counter()
        self.ring = collections.deque(maxlen=self.RING)

    def note(self, pages, path: str) -> None:
        """``pages``' words go to 0 next, by ``path``: the ones that hold a token now are counted."""
        p = np.asarray(pages, np.int64)
        w = self.memory[p]
        held = w != 0
        if not held.any():
            return
        p, w = p[held], w[held]
        self.counters["word_zero_" + path] += int(p.size)
        self.counters["word_zero_calls_" + path] += 1
        t = self.clock()
        for token in np.unique(w).tolist():
            mine = p[w == token]
            self.ring.append((t, path, token, int(mine.size), int(mine.min())))

    def dump(self, say) -> None:
        """At exit: one line per ring entry, oldest first."""
        for t, path, token, n, first in list(self.ring):
            say(f"word_zero t={t:.3f} path={path} token={token:#x} pages={n} first_page={first}")


class EpochVerdict:
    """One load's verdict, completed on the load thread before finish may accept its output."""

    def __init__(self):
        self.done = threading.Event()
        self.ok = False

    def run(self, mover, data, timeout):
        try:
            if data.wait(timeout_s=timeout) == "done":
                reader = mover.epoch_reader
                self.ok = reader.validate(data.read_epochs, timeout)
                if not self.ok and reader.invalidated is not None:  # (the whole landing goes with the one hold)
                    st, n = mover.stats, data.nbytes
                    mine = n * reader.moved_pages // reader.read_pages if reader.read_pages else n
                    for key, v in (("read_invalidated_landing_bytes", n), ("read_invalidated_hold_bytes", mine),
                                   ("read_invalidated_other_hold_bytes", n - mine),
                                   ("read_invalidated_kept_prefix_bytes", n if reader.excess else 0)):
                        st[key] = st.get(key, 0) + v
        except Exception:  # noqa: BLE001 - an unreadable word rejects this landing
            self.ok = False
        finally:
            self.done.set()


class ReadChecks:
    """A prefill stage's per-request post-read checks (ATRIUM_SGL_P_LAND_THREAD): each request whose plan reads
    granted copies gets, per owner, one READ of the owner's export word and of the granted hold slots into registered
    scratch, prepared here on the load thread and handed to the batch's notify group, whose poller posts it after the
    request's data reads and compares (``NotifyGroup.add_check``). A request is checked only when its grants carry
    epochs (copies that may be freed under the read).

    Scratch is ``reserve``'s fixed runs, registered once at boot: a request key takes one run for all its owners'
    words and gives it back once its group is quiet. No free run (or none registered): that request is unchecked
    (``read_check_no_scratch``) and recomputes; nothing is registered after boot (a registration holds the NIXL agent's
    mutex across a CUDA call the GPU's flag waits may stall)."""

    def __init__(self, mover):
        self.mover = mover
        self.memory = None  # [run, word] registered scratch (``reserve``)
        self.free = []  # free run indices (a stack)
        self.live = []  # (group, run) until the group is quiet
        self.stats = {"checks": 0, "check_words": 0, "check_unchecked": 0, "check_errors": 0,
                      "read_check_no_scratch": 0}

    def reserve(self, keys: int, pages: int) -> None:
        """At boot: ``keys`` runs (the request keys whose groups can be live at once) of ``2 * pages`` words each (a
        key's checks read one word per owner and one per hold, and each owner and each hold supplies at least one
        of the key's at most ``pages`` pages)."""
        if self.memory is None:
            memory = np.zeros((int(keys), 2 * int(pages)), np.uint64)
            self.mover.nic.register([(memory.ctypes.data, memory.nbytes)], "DRAM")
            self.memory, self.free = memory, list(range(int(keys) - 1, -1, -1))

    def _take(self, group, n: int):
        """A run's address for ``n`` words, owned by ``group`` until it is quiet; None when none is free or fits."""
        if self.memory is None or n > self.memory.shape[1]:
            return None
        if not self.free:  # (only on exhaustion: runs of quiet groups go back)
            keep = []
            for g, k in self.live:
                if g.quiet:
                    self.free.append(k)
                else:
                    keep.append((g, k))
            self.live = keep
            if not self.free:
                return None
        k = self.free.pop()
        self.live.append((group, k))
        return int(self.memory[k].ctypes.data)

    def add(self, group, layer: int, req: int, grants) -> bool:
        """Request ``req``'s check in ``group``, counted in notify layer ``layer``: ``grants`` [(owner, label)] of
        its sources. False: it cannot be checked (a label without its owner's word, the owner's read metadata
        missing, or the check not prepared): the request is marked unchecked, as a failed read is; the batch's other
        requests are not touched."""
        try:
            return self._add(group, layer, req, grants)
        except Exception as error:
            self.stats["check_errors"] += 1
            if self.stats["check_errors"] <= 5:
                log.warning("atrium read check of request %d not prepared: %r", req, error)
            return self._unchecked(group, req)

    def _add(self, group, layer: int, req: int, grants) -> bool:
        mover, words = self.mover, {}
        for owner, label in grants:
            if label is None:
                return self._unchecked(group, req)
            w = words.setdefault(owner, [(label["source_process"], int(label["export_epoch"])), {}])
            if w[0] != (label["source_process"], int(label["export_epoch"])):
                return self._unchecked(group, req)
            for slot, gen in label.get("holds", ()):
                if w[1].setdefault(int(slot), int(gen)) != int(gen):
                    return self._unchecked(group, req)
        reads = []
        for owner, ((sp, ep), holds) in words.items():
            peer = mover.peers.get(owner, {})
            meta = peer.get("read_epoch")
            if meta is None or meta["source_process"] != sp or (holds and "hold_address" not in meta):
                return self._unchecked(group, req)
            remote = [int(meta["epoch_address"])] + [int(meta["hold_address"]) + 8 * s for s in holds]
            name = peer["names"][0] if "names" in peer else mover._peer_names[owner]
            reads.append((remote, [ep, *holds.values()], name))
        if mover._nic_stuck:  # (native_post's door: nothing goes out of isolated agents)
            return self._unchecked(group, req)
        local = self._take(group, sum(len(want) for _, want, _ in reads))
        if local is None:
            self.stats["read_check_no_scratch"] += 1
            return self._unchecked(group, req)
        for remote, want, name in reads:
            handle = mover.nic.prepare("READ", local + 8 * np.arange(len(want), dtype=np.int64), remote, 8, name)
            group.add_check(layer, mover.nic.agent, handle, req, local, want)
            local += 8 * len(want)
            self.stats["checks"] += 1
            self.stats["check_words"] += len(want)
        return True

    def _unchecked(self, group, req: int) -> bool:
        from .notify import REQ_UNCHECKED

        group.rfail[req] = group.rfail[req] or REQ_UNCHECKED
        self.stats["check_unchecked"] += 1
        return False


class EpochReader:
    """Registered scratch belongs to the process: ``reserve``'s fixed buffers, registered once at boot. A word read
    that did not end done waits in ``ending`` (looked at only when no buffer has room): at QUIET its buffer goes back,
    without the words it read into when one of its reads ended in error: nothing proves that such a read writes no
    more, so those words, and only those, are never used again (``start``). No buffer with room: the validation fails
    (``read_check_no_scratch``) and its landing recomputes; nothing is registered after boot."""

    #: one read in flight per calling thread (``validate`` waits for its own), and one past it that ended not done
    #: while it waits for QUIET
    BUFFERS = 2

    def __init__(self, mover):
        self.mover = mover
        self.memory = None  # [buffer, word] registered scratch (``reserve``)
        self.free = []  # free buffer indices (a stack)
        self.start = [0] * self.BUFFERS  # each buffer's first usable word: a read that ended in error may write below
        self.live = []  # [buffer, group, posting, words]
        self.ending = []  # (buffer, group, words) past a non-done end
        self.miss_key = None  # the mover's counter of rejected checks, if any
        mover.epoch.readers.append(self)

    def reserve(self, pages: int) -> None:
        """At boot: buffers of ``3 * pages`` words, ``pages`` the most pages one validation's grants read (its
        owners' words, its holds' slots and its page tokens: each owner and each hold supplies a page it read)."""
        if self.memory is None:
            memory = np.zeros((self.BUFFERS, 3 * int(pages)), np.uint64)
            self.mover.nic.register([(memory.ctypes.data, memory.nbytes)], "DRAM")
            self.memory, self.free = memory, list(range(self.BUFFERS - 1, -1, -1))

    def pending(self):
        return (any(posting or not (group.t_done or group.quiet) for _, group, posting, _ in self.live)
                or any(not group.quiet for _, group, _ in self.ending))

    def validate(self, grants, timeout):
        """Read every granted owner's word and every granted hold's slot (after the data reads completed) and compare
        them with the grant: False is a miss for the whole landing. A landing whose words held but one hold's slot
        moved counts read_invalidated_hold_<cause> (the release that moved it), not an epoch miss, and the other,
        unmoved holds it discards with it (read_invalidated_other_holds; the landing's bytes: EpochVerdict). A miss
        whose every moved hold was cut past what this landing read is an excess one (read_invalidated_kept_prefix):
        slots are per hold, not per page. A label with page tokens (a decode rank's landing: "pages", "tokens", 0 not
        checked) has each page's word read as well, one READ of an owner's pages, and fails when one moved
        (read_invalidated_page_words: the page was freed or written again; read_token_checks and read_token_pages
        count the validations that carry tokens and their pages, read_validated_pages every validation's pages)."""
        self.invalidated, self.excess, self.moved_pages, self.read_pages = None, False, 0, 0
        ok = self._validate(grants, timeout)
        stats = self.mover.stats
        stats["read_validated_pages"] = stats.get("read_validated_pages", 0) + self.read_pages
        if not ok and self.invalidated is not None:
            others = len({(o, int(h[0])) for o, label in grants for h in label.get("holds", ())}) - 1
            for key, n in (("read_invalidated_hold", 1), ("read_invalidated_hold_" + self.invalidated, 1),
                           ("read_invalidated_other_holds", others),
                           ("read_invalidated_kept_prefix", int(self.excess))):
                stats[key] = stats.get(key, 0) + n
        elif not ok and self.miss_key is not None:
            stats[self.miss_key] = stats.get(self.miss_key, 0) + 1
        return ok

    def _validate(self, grants, timeout):
        mover = self.mover
        expected, holds, span = {}, {}, {}  # span: (owner, slot) -> [pages read, end of what was read]
        tokens = {}  # owner -> [(pages, their tokens)] (page words: exportepoch.PageWords)
        for owner, label in grants:
            if label is None:
                return False
            word = (label["source_process"], int(label["export_epoch"]))
            if expected.setdefault(owner, word) != word:
                return False
            a, b = int(label.get("read_a", 0)), int(label.get("read_b", 0))
            self.read_pages += b - a
            for slot, gen in label.get("holds", ()):
                if holds.setdefault((owner, int(slot)), int(gen)) != int(gen):
                    return False
                sp = span.setdefault((owner, int(slot)), [0, 0])
                sp[0], sp[1] = sp[0] + b - a, max(sp[1], b)
            if "tokens" in label:
                t = np.asarray(label["tokens"], np.uint64)
                tokens.setdefault(owner, []).append((np.asarray(label["pages"], np.int64)[t != 0], t[t != 0]))
        if tokens:  # (another rank's pages under their tokens: genland._own_holds counts this rank's own)
            st = mover.stats
            st["read_token_checks"] = st.get("read_token_checks", 0) + 1
            st["read_token_pages"] = st.get("read_token_pages", 0) + sum(x.size for t in tokens.values() for x, _ in t)
        if not expected:
            return True
        rows, mappings = [], []
        for owner, (sp, ep) in expected.items():
            peer = mover.peers[owner]
            if "mapping" in peer:
                mappings.append(peer["mapping"])
            metadata = peer.get("read_epoch")
            if metadata is None or metadata["source_process"] != sp:
                return False
            name = peer["names"][0] if "names" in peer else mover._peer_names[owner]
            rows.append((name, int(metadata["epoch_address"]), ep))
        words = len(rows)
        for (owner, slot), gen in holds.items():
            metadata = mover.peers[owner]["read_epoch"]
            if "hold_address" not in metadata:
                return False
            name = rows[list(expected).index(owner)][0]
            rows.append((name, int(metadata["hold_address"]) + 8 * slot, gen))
        n, pages = len(rows), []
        posts = [(peer, i, np.asarray([address], np.int64)) for i, (peer, address, _) in enumerate(rows)]
        for owner, ts in tokens.items():
            metadata = mover.peers[owner]["read_epoch"]
            if "page_address" not in metadata:
                return False
            pg = np.concatenate([x for x, _ in ts])
            posts.append((rows[list(expected).index(owner)][0], n, int(metadata["page_address"]) + 8 * pg))
            pages.append(np.concatenate([t for _, t in ts]))
            n += pg.size
        for entry in list(self.live):
            b, group, posting, _ = entry
            if not posting and (group.t_done or group.quiet):
                self.live = [other for other in self.live if other is not entry]
                self.free.append(b)
        b = self._take(n)
        if b is None and self.ending:
            self._settle()
            b = self._take(n)
        if b is None:
            st = mover.stats
            st["read_check_no_scratch"] = st.get("read_check_no_scratch", 0) + 1
            return False
        memory = self.memory[b, self.start[b]:]
        group = mover.hub().group(1, deadline_s=timeout)
        group.peer_handles = tuple(mappings) or None
        entry = [b, group, True, n]
        with mover._lock:
            if mover._closing:
                self.free.append(b)
                raise RuntimeError("mover closing: no epoch READ is posted")
            self.live.append(entry)
        bound = False
        try:
            for peer, i, remote in posts:
                local = memory.ctypes.data + 8 * np.arange(i, i + remote.size, dtype=np.int64)
                size = np.full(remote.size, 8, np.int64)
                ent = group.reserve(0, mover.nic.agent, 8 * remote.size)
                try:
                    handle = mover.native_post(mover.nic, "READ", (local, size), "DRAM", 0, remote, "DRAM", peer)
                except Exception:
                    group.unreserve(ent, 8 * remote.size)
                    raise
                bound = True  # (posted: the READ may run from here, whatever bind does)
                group.bind(ent, handle)
                mover.nic.detach(handle)
            group.arm()
            if group.wait(timeout_s=timeout) != "done":
                self._keep(entry, bound)
                return False
            got = [int(memory[i]) for i in range(len(rows))]
            if any(got[i] != rows[i][2] for i in range(words)):
                return False
            keys = list(holds)
            moved = [(keys[i - words], got[i]) for i in range(words, len(rows)) if got[i] != rows[i][2]]
            if moved:
                self.invalidated = hold_fields(moved[0][1])[1]
                kept = [(span[k], hold_fields(v)[2]) for k, v in moved]
                self.moved_pages = min(self.read_pages, sum(sp[0] for sp, _ in kept))
                self.excess = all(0 < sp[1] <= k for sp, k in kept)
                return False
            if pages and (memory[len(rows):n] != np.concatenate(pages)).any():
                st = self.mover.stats
                st["read_invalidated_page_words"] = st.get("read_invalidated_page_words", 0) + 1
                return False
            return True
        except Exception:  # noqa: BLE001 - a posted word read remains in its registered scratch
            with contextlib.suppress(Exception):
                group.cancel()
            self._keep(entry, bound)
            return False
        finally:
            entry[2] = False

    def _take(self, n: int):
        """A free buffer with room for ``n`` words; None when none has (or none is registered)."""
        for i in range(len(self.free) - 1, -1, -1):
            if self.start[self.free[i]] + n <= self.memory.shape[1]:
                return self.free.pop(i)
        return None

    def _keep(self, entry, bound: bool) -> None:
        """Error path: a word read that did not end done leaves ``live``. With no handle bound nothing was sent and its
        buffer goes back at once; otherwise it waits in ``ending`` for its group's QUIET (``_settle``)."""
        self.live = [other for other in self.live if other is not entry]
        if bound:
            self.ending.append((entry[0], entry[1], entry[3]))
        else:
            self.free.append(entry[0])

    def _settle(self) -> None:
        """Allocation path only: a quiet ``ending`` read gives its buffer back. When one of its reads ended in error
        the buffer goes on past the words it read into (``start``), counted read_epoch_unquiet_kept (+ _words)."""
        still, stats = [], self.mover.stats
        for k, group, n in self.ending:
            if not group.quiet:
                still.append((k, group, n))
                continue
            if group.erred:
                self.start[k] += n
                for key, x in (("read_epoch_unquiet_kept", 1), ("read_epoch_unquiet_kept_words", n)):
                    stats[key] = stats.get(key, 0) + x
            self.free.append(k)
        self.ending = still
