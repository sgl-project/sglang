# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native posting's immutable check metadata and registered scratch, allocated before any batch starts.

PLAN receipt parses immutable labels once. Submission publishes their cached pointers in existing data-part rows;
C owns scratch reservations and returns their storage before the notify group becomes quiet.
"""

import ctypes
import logging

import numpy as np

from .loads import ARENA_SHIFT

log = logging.getLogger("atrium.sglang.p")
_UNCHECKED = np.array([-1], np.int64)


class NativeChecks:
    """Two registered scratch partitions: initial submissions and late grants have distinct native producers.

    ``slots`` and ``words`` are startup capacity bounds. A reservation that does not fit fails its request alone in
    C; the pool never grows while posting. A group retains this object independently of the posting job's lifetime.
    """

    def __init__(self, mover, slots: int, words: int | None, *, holds: int | None = None):
        from .nativepost import lib

        if slots < 1 or (words is not None and words < 1) or (words is None and (holds is None or holds < 1)):
            raise ValueError("native check capacity needs positive slot and word bounds")
        self.mover, self.lib, self.slots, self.words = mover, lib(), int(slots), 0
        self.pool, self.slabs, self.errors = None, [], 0
        self.holds, self.owners, self.provenance = holds, None, "explicit capacity"
        self.owner, self.name_index, self.names = None, {}, None
        #: read_at_pick: arena index -> (owner, {lg: its generation table's address}), and READY's layer groups
        self.gen_tables, self.fa_lg, self.win_lg = {}, 0, None
        #: read descriptors per checked load (a word, or a run of consecutive words within a 4 KiB page: _notify.c):
        #: the last 4096 (a ring the stats line reads, p50) and the most
        self.descs, self.ndescs, self.descs_max = np.zeros(4096, np.int32), 0, 0
        if words is not None:
            peers = self.mover.peers
            names = {name for owner in peers for name in self._names(owner, peers[owner].get("read_epoch", {}))}
            self._open(int(words), len(peers), names)

    @classmethod
    def for_scheduler(cls, mover, sched):
        """Capture engine bounds now; the pool thread supplies the deployment's owner count at its first READY."""
        requests = int(sched.max_running_requests)
        tokens, page = int(sched.max_req_input_len), int(sched.page_size)
        out = cls(mover, requests, None, holds=(tokens + page - 1) // page)
        out.provenance = (f"slots=scheduler.max_running_requests({requests}) "
                          f"holds=ceil(scheduler.max_req_input_len({tokens})/scheduler.page_size({page}))")
        return out

    def on_ready(self, ready: dict) -> None:
        """Register the fixed request segments before this rank accepts any plan; subsequent READYs do not grow it."""
        if self.pool:
            return
        # membership._rank_ready includes physical member arenas beside each gang, and every readable instance
        # member. epochs._epoch_meta includes every owner eligible for a checked grant. This READY is the complete
        # exporting-owner fact; no read_epoch entries means zero checked exporters, not an unknown HELLO count.
        participants = [(loc["name"], loc) for loc in ready.get("locs", ())]
        participants.extend((a["owner"], a) for a in ready.get("arenas", ()))
        for instance in ready.get("instance_vram", {}).values():
            participants.extend((m["name"], m) for m in instance["members"])
        exporters = {name: meta["read_epoch"] for name, meta in participants if meta.get("read_epoch") is not None}
        # read_at_pick: every arena with a generation table is an owner a host source's check reads (its word per
        # page: a request reads at most holds FA pages and holds window pages, so the words double)
        self.gen_tables = {int(a["idx"]): (a["owner"], {int(lg): int(at) for lg, at in a["gens"]})
                           for a in ready.get("arenas", ()) if a.get("gens")}
        self.fa_lg, self.win_lg = int(ready.get("fa_lg") or 0), ready.get("win_lg")
        gen_owners = {o for o, _ in self.gen_tables.values()} - set(exporters)
        self.owners = len(exporters) + len(gen_owners)
        self.provenance += f" owners=READY.exporters({self.owners}) holds_max={self.holds}"
        names = {name for owner, meta in exporters.items() for name in self._names(owner, meta)}
        names |= {name for owner in gen_owners for name in self._names(owner, {})}
        pages = any("page_address" in meta for meta in exporters.values())  # (a gen's page words: one per FA page)
        self._open(self.owners + self.holds * (2 if self.gen_tables or pages else 1), self.owners, names)

    def _names(self, owner, meta):
        registrations = meta.get("epoch_registration", {}).get("nic", ())
        if registrations:
            return [r["agent"] for r in registrations]
        # Explicit CPU fixtures can supply already-connected agents without exported NIC registrations.
        name = self.mover._peer_names.get(owner)
        return () if name is None else (name,)

    def _open(self, words: int, owners: int, names) -> None:
        self.words, self.owners = words, owners
        # The service builds after the complete HELLO quorum, then sends the same export registrations to every
        # stage. Sorting makes payload indices identical across PP pickles, independent of READY list order.
        encoded = sorted({name if isinstance(name, bytes) else name.encode() for name in names})
        self.name_index = {name: i for i, name in enumerate(encoded)}
        self.names = (ctypes.c_char_p * len(encoded))(*encoded)
        segment = self.lib.ap_check_segment_bytes(self.owners, self.words)
        self.slabs = [np.zeros(self.slots * segment, np.uint8) for _ in range(2)]
        for slab in self.slabs:
            self.mover.nic.register([(slab.ctypes.data, slab.nbytes)], "DRAM")
        self.pool = self.lib.ap_check_pool(*(slab.ctypes.data for slab in self.slabs), self.slots, self.words,
                                           self.owners, len(encoded), self.names)
        if not self.pool:
            raise RuntimeError("native post-read check pool could not be created")
        log.info("ATRIUM_SGL native post-read checks: partitions=2 slots=%d words=%d registered_bytes=%d %s",
                 self.slots, self.words, sum(s.nbytes for s in self.slabs), self.provenance)

    def stats(self) -> dict:
        """Native cumulative preparation counts; the notify hub reports post and comparison counts."""
        out = np.zeros(4, np.uint64)
        if self.pool:
            self.lib.ap_check_stats(self.pool, out.ctypes.data)
        d = self.descs[:min(self.ndescs, self.descs.size)]
        return {**dict(zip(("npost_check_scratch_empty", "checks", "check_words", "check_unchecked"), out.tolist())),
                "check_descs_p50": int(np.median(d)) if d.size else 0, "check_descs_max": self.descs_max}

    def close(self) -> bool:
        """After the posting owners stop, release only if all reservations came back; never wait for a group."""
        if self.owner is not None:
            return False
        kept = self.lib.ap_check_pool_free(self.pool) if self.pool else 0  # (-1: a slot is still out)
        if kept < 0:
            return False
        self.pool = None
        if kept:  # (slots kept for good may still be written: their slabs stay registered, counted)
            self.kept_slabs, self.slabs = self.slabs, []
            self.mover.stats["checks_kept_at_close"] = kept
        while self.slabs:
            slab = self.slabs[0]
            self.mover.nic.deregister([(slab.ctypes.data, slab.nbytes)], "DRAM")
            self.slabs.pop(0)
        self.names = None
        return True

    def close_mover(self) -> None:
        if not self.close():
            raise RuntimeError("mover close: native posting owners or check groups are still live")

    def close_owner(self, core) -> None:
        """Linker shutdown after reset and worker joins: stop PLAN handoffs, then release the fixed pool."""
        core.rank.stop()
        if any(t is not None and t.is_alive() for t in (core.rank._thread, core.thread, core.land_thread)):
            raise RuntimeError("native check close: a posting owner has not stopped")
        self.owner = None
        if not self.close():
            raise RuntimeError("native check close: a group still owns its request scratch")

    def source(self, src):
        """PLAN receipt only: attach flat immutable descriptors; sliced sources retain this payload and pointer.

        Each source has [owner count, (name index, word count, (remote address, granted value)...)...]. C merges
        repeated owners/words across a request's source parts. A malformed label is the shared unchecked sentinel.
        A host source's slot generations (read_at_pick, ``src.gens``) are words of their arenas' owners, by address,
        each marked (bit 0) as a generation: never repeated in a request, so C appends them without its repeat scan
        and reads a run of them in one descriptor (``gen_words``); a gpu source's page tokens are its owner's page
        words alike (exportepoch.PageWords).
        """
        if not src.epochs and src.gens is None:
            return src
        try:
            if not self.pool:
                raise ValueError("native post-read checks await READY")
            words = {}
            for owner, label in (src.epochs or {}).items():
                peer = self.mover.peers[owner]
                meta = peer["read_epoch"]
                if label is None or meta["source_process"] != label["source_process"] or self.mover._nic_stuck:
                    raise ValueError("grant owner has no matching read metadata")
                holds = {}
                for slot, gen in label.get("holds", ()):
                    if holds.setdefault(int(slot), int(gen)) != int(gen):
                        raise ValueError("conflicting hold generations in one source")
                words[owner] = [np.array([int(meta["epoch_address"]), int(label["export_epoch"])], np.uint64)]
                words[owner] += [np.array([int(meta["hold_address"]) + 8 * slot, gen], np.uint64)
                                 for slot, gen in holds.items()]
            if src.gens is not None:
                for owner, pairs in self.gen_words(src):
                    words.setdefault(owner, []).append(pairs)
            self._count_descs(words)
            flat = [np.array([len(words)], np.uint64)]
            for owner, ws in words.items():
                peer = self.mover.peers[owner]
                name = peer["names"][0] if "names" in peer else self.mover._peer_names[owner]
                name = name if isinstance(name, bytes) else name.encode()
                flat.append(np.array([self.name_index[name], sum(w.size for w in ws) // 2], np.uint64))
                flat.extend(ws)
            src.native_payload = np.concatenate(flat)
        except Exception as error:  # noqa: BLE001 - an unreadable grant fails only its request
            self.errors += 1
            if self.errors <= 5:
                log.warning("native read check source not prepared: %r", error)
            src.native_payload = _UNCHECKED
        src.native_check = src.native_payload.ctypes.data
        return src

    def _count_descs(self, words) -> None:
        n = 0
        for ws in words.values():  # (as _notify.c posts them: a generation word joins the one before it, 8 bytes on)
            a = np.concatenate(ws)[0::2]
            n += a.size - int(np.count_nonzero((a[:-1] & np.uint64(1)).astype(bool) & (a[1:] == a[:-1] + np.uint64(8))
                                               & ((a[1:] & np.uint64(4088)) != 0)))
        self.descs[self.ndescs % self.descs.size] = n
        self.ndescs += 1
        self.descs_max = max(self.descs_max, n)

    def gen_words(self, src):
        """[(owner, flat (address | 1, generation) pairs by address)] of a host source's pages: each page's word in its
        arena's generation table (READY "gens"), its group's (the window's for a "snap" load); of a gpu source's: each
        page's word in its owner's page words (its read_epoch "page_address")."""
        if self.mover._nic_stuck:
            raise ValueError("NIC agents isolated")
        g = np.asarray(src.src_pages, np.int64)
        gens = np.asarray(src.gens, np.uint64)
        if gens.size != g.size:
            raise ValueError(f"{gens.size} generations for {g.size} pages")
        if src.kind == "gpu":
            (owner,) = src.epochs  # (its one owner's grant; the words are that owner's)
            meta = self.mover.peers[owner]["read_epoch"]
            if src.gens_win or "page_address" not in meta:
                raise ValueError("page tokens of a gpu source without page words")
            addr = (np.uint64(meta["page_address"]) + np.uint64(8) * g.astype(np.uint64)) | np.uint64(1)
            order = np.argsort(addr, kind="stable")
            return [(owner, np.stack((addr[order], gens[order]), 1).reshape(-1))]
        lg = int(self.win_lg) if src.gens_win else self.fa_lg
        arena, slot = g >> ARENA_SHIFT, g & ((1 << ARENA_SHIFT) - 1)
        out = []
        for a in np.unique(arena).tolist():
            owner, tables = self.gen_tables[a]
            m = arena == a
            addr = (np.uint64(tables[lg]) + np.uint64(8) * slot[m].astype(np.uint64)) | np.uint64(1)
            order = np.argsort(addr, kind="stable")
            out.append((owner, np.stack((addr[order], gens[m][order]), 1).reshape(-1)))
        return out
