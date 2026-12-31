# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill stage's loads (a mixin of ``mover.SglMover``): one-sided NIXL READs (UCX ``rc``, GPUDirect) from a decode
rank's HBM pool or a host arena straight into the request's pages, one transfer per (source process, notify layer),
posted layer by layer and each layer sealed in the caller's notify group once it is out; the forward waits per layer
on the GPU and overlaps the posting of its later layers. A node that only reads registers only its GPU pools.

Posters (``ATRIUM_SGL_NIC_POSTERS=k``): nearly all the CPU time of posting a read is NIXL's post call, about 1-2 us per
descriptor (one RDMA READ each), under the agent's own lock. A stage with k agents on its rail (each registers the
pool) posts a layer's READs in k parts on k threads; it matters when pages are scattered (one descriptor per page and
buffer), not when they come in runs."""

import contextlib
import threading
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from atrium.mover.nic import stripe_rows
from atrium.mover.slots import merge_runs

from .peerhandles import keep_sources
from .rankstate import OWNER_BOOT_FIELD

ARENA_SHIFT = 32  # global host slot = arena << 32 | slot (atrium.service.protocol.ARENA_SHIFT)
ARENA_MASK = (1 << ARENA_SHIFT) - 1


def host_mem(peer: dict) -> tuple:
    """(NIXL kind, device) of a peer's arena: a device arena's ("VRAM", its device, READY "mem"), else host memory."""
    return peer.get("host_mem", ("DRAM", 0))


def group_positions(gslots, regions: dict, keys: Optional[Iterable[str]], mirror: bool) -> np.ndarray:
    """Positions in an arena of global slots of one layer group, whose buffers are ``keys`` (None: every region). A
    mirrored arena counts them from the top of that group's own regions: groups carve different slot counts."""
    pos = np.asarray(gslots, np.int64) & ARENA_MASK
    if not mirror:
        return pos
    rs = regions.values() if keys is None else [r for k, r in regions.items() if k in keys]
    return min(int(r[2]) for r in rs) - 1 - pos
#: a layer's READs go out in parts on the posters only above this many descriptors (a thread hand-off costs more)
POST_PAR_MIN = 512


class LoadPart(NamedTuple):
    peer: str
    regions: dict
    bounds: list
    kind: str
    device: int
    source: np.ndarray
    destination: np.ndarray
    grant_boot: str | None = None
    handle_boot: str | None = None
    names: tuple | None = None
    cut: list | None = None
    versioned: bool = False


class PreparedRead(NamedTuple):
    name: object
    kind: str
    device: int
    bounds: list
    rows: dict
    peer: str
    grant_boot: str | None = None
    handle_boot: str | None = None
    names: tuple | None = None
    cut: list | None = None
    versioned: bool = False
    req: int = 0  # the index of the request it reads for, in a group that fails per request (``NotifyGroup``)


def covered(plan, lo: int, n: int) -> int:
    """How many pages from ``lo`` (at most ``n``) the plan's sources cover without a gap: a page past a gap has no
    source, and a read of it would find none."""
    end = lo
    for src in sorted(plan.sources, key=lambda s: s.a):
        if src.a > end:
            break
        end = max(end, src.b)
        if end >= lo + n:
            break
    return max(0, min(n, end - lo))


class ReadPrepFailure(Exception):
    """The first request whose plan could not be prepared, and the complete reads before it."""

    def remainder(self, core, batch, jobs, get, grant, pending=None):
        from .ppfwd import AtPick

        first, reads = self.args

        def fail(k, rid, job, error):
            batch.group.fail_req(k)
            core._complain("request_plan_errors", "cannot prepare the read of %s: %s", rid, error.__cause__)
            if isinstance(job[0], AtPick):
                ref = job[0].key
                if pending is None:  # native handoff failed before the poster took this request
                    core.rank.drop_pick(ref)
                elif ref in pending:  # its page IDs failed before the load thread consumed its grant
                    pending.remove(ref)
                    core.rank.wait_pick(ref, 0.0)

        rest = enumerate(jobs.items())
        for k, (rid, job) in rest:
            if rid == first:
                fail(k, rid, job, self)
                break
        for k, (rid, job) in rest:
            try:
                reads.extend(core._reads({rid: job}, get, grant))
            except ReadPrepFailure as error:
                fail(k, rid, job, error)
        return reads


def load_batch(mover, reads, group, order, posted=None) -> int:
    """A batch's reads ([(tag, source segment, destination pages[, buffer keys])]) through ``mover``: layer by layer
    where it can (``SglMover.load_batch``); a mover with ``load`` only posts source by source, and every layer is out
    at the end. ``buffer keys``: the layer group's buffers the read fills (absent: every buffer)."""
    fn = getattr(mover, "load_batch", None)
    if fn is not None:
        return fn(reads, group, order, posted)
    total = 0
    for tag, src, dst, *keys in reads:
        n = mover.load(src, dst, None, group, *keys)
        if n <= 0:
            raise RuntimeError(f"{tag}: nothing posted for pages [{src.a}, {src.b}) from {src.kind} {src.peer}")
        total += n
    return total


class Loads:
    """The loads of ``SglMover``."""

    def parts(self, src, dst_pages: np.ndarray, keys: Optional[frozenset] = None) -> List[LoadPart]:
        """A source by remote process: peer, regions, registration edges, NIXL kind, device, source/destination pages.
        Grant and address-snapshot boots follow for versioned reads; host pages split by arena. ``keys``: the layer
        group's buffers (``rows``); a mirrored arena's slots are counted from the top of that group's regions."""
        dst = np.asarray(dst_pages, np.int64)
        srcp = np.asarray(src.src_pages, np.int64)
        if dst.size != srcp.size:
            if dst.size >= src.b:  # the request's whole page list
                dst = dst[src.a:src.b]
            if dst.size != srcp.size:
                raise ValueError(f"{dst.size} destination pages for {srcp.size} source pages")
        if src.kind == "gpu":
            boot = None if src.owner_boots is None else src.owner_boots.get(src.peer)
            d = self.peers[src.peer] if src.handles is None else src.handles[src.peer]
            if d["hbm"] is None:
                raise KeyError(f"{src.peer}: no HBM buffers known")
            part = LoadPart(src.peer, d["hbm"], d["hbm_bounds"], "VRAM", d["device"], srcp, dst)
            names = d.get("names") if src.handles is not None else None
            return [part if not self.owner_boot or src.owner_boots is None and d.get(OWNER_BOOT_FIELD) is None
                    else part._replace(grant_boot=boot, handle_boot=d.get(OWNER_BOOT_FIELD), names=names,
                                       cut=d.get("cut"), versioned=True)]
        out = []
        ar = srcp >> ARENA_SHIFT
        for idx in np.unique(ar).tolist():
            owners = self.arenas if src.handles is None else src.arena_owners
            peer = src.peer if src.peer is not None else owners[idx]
            boot = None if src.owner_boots is None else src.owner_boots.get(peer)
            d = self.peers[peer] if src.handles is None else src.handles[peer]
            if d["host"] is None:
                raise KeyError(f"{peer}: no host arena known")
            m = ar == idx
            pos = group_positions(srcp[m], d["host"], keys, d["host_mirror"])
            part = LoadPart(peer, d["host"], d["host_bounds"], *host_mem(d), pos, dst[m])
            if part.kind == "VRAM":
                self.stats["device_arena_pages"] = self.stats.get("device_arena_pages", 0) + pos.size
            names = d.get("names") if src.handles is not None else None
            out.append(part if not self.owner_boot or src.owner_boots is None and d.get(OWNER_BOOT_FIELD) is None
                       else part._replace(grant_boot=boot, handle_boot=d.get(OWNER_BOOT_FIELD), names=names,
                                       cut=d.get("cut"), versioned=True))
        return out

    def rows(self, regions: dict, src_pages: np.ndarray, dst_pages: np.ndarray,
             layers: Optional[Iterable[int]] = None,
             keys: Optional[frozenset] = None) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Per notify layer: (local addresses, remote addresses, bytes) of the READ that fills ``dst_pages`` from
        ``src_pages`` of a remote process's ``regions``. ``layers``: model layer ids (default: all of this process);
        ``keys``: the buffers of one layer group (default: all), whose page ids ``src_pages`` / ``dst_pages`` are."""
        d0, s0, n = merge_runs(dst_pages, src_pages)
        want = None if layers is None else set(int(x) for x in layers)
        per: Dict[int, List[tuple]] = {}
        for b in self.bufs:
            if want is not None and b.layer not in want or keys is not None and b.key not in keys:
                continue
            rb = regions.get(b.key)
            if rb is None:
                raise KeyError(f"no buffer {b.key} at the source")
            rbase, rpb, _ = rb
            if int(rpb) != b.page_bytes:
                raise ValueError(f"{b.key}: {b.page_bytes} B pages here, {rpb} at the source")
            per.setdefault(self.layer_index[b.layer], []).append(
                (b.base + d0 * b.page_bytes, int(rbase) + s0 * b.page_bytes, n * b.page_bytes))
        return {li: (np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v]),
                     np.concatenate([x[2] for x in v])) for li, v in per.items()}

    def prepare(self, src, dst_pages: np.ndarray, keys: Optional[frozenset] = None) -> List[PreparedRead]:
        """The READs of one source segment, not posted yet: per remote process (remote agent, NIXL kind, device,
        registration edges, {notify layer: (local addresses, remote addresses, bytes)}, peer), with the owner boot
        appended when known. Unknown peers or buffers, or different page sizes, raise."""
        out = []
        for part in self.parts(src, dst_pages, keys):
            name = self._peer_names.get(part.peer) if part.names is None else part.names[0]
            if name is None or self._nic_stuck:
                raise KeyError(f"not connected to {part.peer}: "
                               f"{self._nic_stuck or self.unreachable.get(part.peer, 'unknown peer')}")
            out.append(PreparedRead(name, part.kind, part.device, part.bounds,
                                    self.rows(part.regions, part.source, part.destination, None, keys), part.peer,
                                    part.grant_boot, part.handle_boot, part.names, part.cut, part.versioned))
        return out

    def native_parts(self, reads, req_of: dict, *, group=None, checks: bool = False) -> tuple:
        """A batch's ``reads`` (``load_batch``'s, each destination a ``pageids.HostPages``) as the native poster's
        parts, one per remote process as ``parts`` cuts them: (source pages, address of the destination ids, positions
        of the part's among them, count, NIXL kind, device, remote base of each local buffer (-1: not read), remote
        registration edges, their count, its request's index ``req_of[tag]``); then each poster's remote agent of
        each part, the arrays the parts point to and the peers read. Raises where ``prepare`` and ``load_batch``
        raise. With a request-tagged group, pass a sequence so a failed source can be removed with the rest of its request."""
        rows, names, keep, peers, bases = [], [], [], set(), {}
        try:
            for tag, src, dst, *keys in reads:
                keys, read = (keys[0] if keys else None), False
                for part in self.parts(src, np.arange(len(dst)), keys):
                    if self._peer_boots or part.versioned:  # (checked at each post in Python; the prefill stage refuses)
                        raise RuntimeError(f"{tag}: an owner-bound read of {part.peer} cannot be posted natively")
                    name = self._peer_names.get(part.peer) if part.names is None else part.names[0]
                    if name is None or self._nic_stuck:
                        raise KeyError(f"not connected to {part.peer}: "
                                       f"{self._nic_stuck or self.unreachable.get(part.peer, 'unknown peer')}")
                    rb = bases.get((id(part.regions), keys))
                    if rb is None:
                        rb = bases[id(part.regions), keys] = self._remote_bases(part.regions, keys)
                    read = read or bool((rb >= 0).any())
                    sp, dp = (np.ascontiguousarray(a, np.int64) for a in (part.source, part.destination))
                    e = np.asarray(() if part.bounds is None else part.bounds, np.int64)
                    keep += [sp, dp, rb, e]
                    rows.append((sp.ctypes.data, dst.ptr, dp.ctypes.data, sp.size, int(part.kind == "VRAM"), part.device,
                                 rb.ctypes.data, e.ctypes.data if e.size else 0, e.size, req_of[tag],
                                 src.native_check) if checks else
                                (sp.ctypes.data, dst.ptr, dp.ctypes.data, sp.size, int(part.kind == "VRAM"), part.device,
                                 rb.ctypes.data, e.ctypes.data if e.size else 0, e.size, req_of[tag]))
                    names += [name, *(p[part.peer] for p in self._poster_names)]
                    peers.add(part.peer)
                if not read:
                    raise RuntimeError(f"{tag}: nothing to read for pages [{src.a}, {src.b}) from {src.kind} {src.peer}")
        except Exception as error:
            if not isinstance(reads, Sequence) or "tag" not in locals() or any(len(read) < 3 for read in reads):
                raise
            if group is None or not group.nreq:
                # Single grants and untagged callers retain the original exception. A batch owner
                # can still identify the failed request without repeating its preparation.
                error.read_request = tag
                raise
            return self._surviving_parts(reads, req_of, tag, group, checks)
        else:
            return np.array(rows, np.int64).reshape(-1, 11 if checks else 10), names, keep, peers

    def _surviving_parts(self, reads, req_of, failed, group, checks):
        """No part has been submitted. Keep complete requests in their original source order."""
        group.fail_req(req_of[failed])
        bad, prepared = {failed}, []
        for read in reads:
            tag = read[0]
            if tag in bad:
                continue
            try:
                result = self.native_parts([read], req_of, checks=checks)
            except Exception as error:
                if not hasattr(error, "read_request"):
                    raise
                group.fail_req(req_of[tag])
                bad.add(tag)
            else:
                prepared.append((tag, result))
        rows, names, keep, peers = [], [], [], set()
        for tag, (parts, remote, arrays, sources) in prepared:
            if tag not in bad:
                rows.append(parts)
                names.extend(remote)
                keep.extend(arrays)
                peers.update(sources)
        parts = np.concatenate(rows) if rows else np.empty((0, 11 if checks else 10), np.int64)
        return parts, names, keep, peers

    def _remote_bases(self, regions: dict, keys) -> np.ndarray:
        """Per local buffer, the remote base of its pages in ``regions`` (-1: outside ``keys``); a buffer the source
        lacks, or of another page size, raises as ``rows`` does."""
        out = np.full(len(self.bufs), -1, np.int64)
        for j, b in enumerate(self.bufs):
            if keys is not None and b.key not in keys:
                continue
            rb = regions.get(b.key)
            if rb is None:
                raise KeyError(f"no buffer {b.key} at the source")
            if int(rb[1]) != b.page_bytes:
                raise ValueError(f"{b.key}: {b.page_bytes} B pages here, {rb[1]} at the source")
            out[j] = int(rb[0])
        return out

    def _check_read(self, read: PreparedRead) -> None:
        """Refuse a grant or prepared address from an earlier owner before native submission."""
        if read.peer == self.name:
            return
        if read.cut is not None and read.cut[0]:
            raise KeyError(f"{read.peer}: its accepted connection is isolated")
        if (read.grant_boot is None or read.handle_boot != read.grant_boot or read.names is None and (
                read.peer in self._awaiting_exports
                or self.peers.get(read.peer, {}).get(OWNER_BOOT_FIELD) != read.grant_boot)):
            raise KeyError(f"{read.peer}: grant does not match the connected owner")

    def post_read(self, read: PreparedRead):
        """Post every notify layer of a prepared read as one READ outside any notify group (a decode rank's landing of
        a hit prefix, genland.py): its handle, polled and released by ``nic.state``; and its bytes."""
        if self._peer_boots or read.versioned:
            self._check_read(read)
        la, ra, nb = (np.concatenate([r[i] for r in read.rows.values()]) for i in range(3))
        h = self.native_post(self.nic, "READ", (la, nb), "VRAM", self.device, ra, read.kind, read.name, read.device,
                             read.bounds)
        return h, int(nb.sum())

    def _post(self, read: PreparedRead, li: int, group) -> int:
        """Post notify layer ``li``'s READ of a prepared read into ``group``; the bytes (0: no buffer of it)."""
        r = read.rows.get(li)
        if r is None:
            return 0
        la, ra, nb = r
        # what can fail before the post: its byte count and its entry in the group, which owns it from the post on
        n, d = int(nb.sum()), int(nb.size)
        ent = group.reserve(li, self.nic.agent, n, read.req)
        try:
            if self._peer_boots or read.versioned:
                self._check_read(read)
            h = self.native_post(self.nic, "READ", (la, nb), "VRAM", self.device, ra, read.kind,
                                 read.name, read.device, read.bounds)
        except Exception:
            group.unreserve(ent, n)
            with contextlib.suppress(Exception):
                self.stats["load_errors"] += 1
            raise
        group.bind(ent, h)
        self.nic.detach(h)  # the notify hub polls and releases it, not NicAgent.state
        with contextlib.suppress(Exception):  # (statistics only)
            self.stats["load_xfers"] += 1
            self.stats["load_bytes"] += n
            self.stats["load_descs"] += d
        return n

    def _post_part(self, i: int, items: list, ents: list, group) -> Optional[Exception]:
        """Poster ``i``'s share of a layer, each item into its entry of ``ents``, reserved in ``group`` before it and
        bound to its handle right after its post: the error that stopped it, or None. What it posted is the group's,
        still in flight; the caller takes back the entries that hold no handle once every poster stopped."""
        nic = self.posters[i]
        try:
            for (read, la, ra, nb), ent in zip(items, ents):
                remote = (read.names[i] if read.names is not None else
                          read.name if i == 0 else self._poster_names[i - 1][read.peer])
                if self._peer_boots or read.versioned:
                    self._check_read(read)
                h = self.native_post(nic, "READ", (la, nb), "VRAM", self.device, ra, read.kind,
                                     remote, read.device, read.bounds)
                group.bind(ent, h)
                nic.detach(h)
        except Exception as e:  # noqa: BLE001 - reported once every poster has stopped
            return e
        return None

    def _post_layer(self, prepared: list, li: int, group) -> int:
        """Post notify layer ``li``'s READs of every prepared read into ``group``; the bytes. Above POST_PAR_MIN
        descriptors, in as many parts as there are posters, each on its own agent and thread."""
        k = len(self.posters)
        todo = [(read, *read.rows[li]) for read in prepared if li in read.rows]
        if k == 1 or sum(nb.size for _, _, _, nb in todo) < POST_PAR_MIN:
            return sum(self._post(read, li, group) for read, *_ in todo)
        parts: List[list] = [[] for _ in range(k)]
        for read, la, ra, nb in todo:
            for i, sl in enumerate(stripe_rows(nb, k)):
                parts[i].append((read, la[sl], ra[sl], nb[sl]))
        # every entry in the group before any post, poster by poster (one run of entries per agent, as the hub hands
        # them on), with its byte count: nothing of the group is allocated once a READ runs
        sizes = [[(int(nb.sum()), int(nb.size)) for _, _, _, nb in part] for part in parts]
        ents = [[group.reserve(li, self.posters[i].agent, n, item[0].req) for item, (n, _) in zip(parts[i], sizes[i])]
                for i in range(k)]
        # A helper posts only if it starts before the layer gives up (``gate``). ThreadPoolExecutor.submit queues its
        # task before it starts a thread, so a submit that raised may still run its task later, without a future:
        # the layer then gives up, waits for the helpers that started, and only then takes back the entries without a
        # handle. A helper that starts later posts nothing.
        gate, gave_up, started = threading.Lock(), [False], set()
        done = [threading.Event() for _ in range(k)]
        errs: List[Optional[Exception]] = [None] * k

        def helper(i):
            try:
                with gate:
                    if gave_up[0]:
                        return
                    started.add(i)
                errs[i] = self._post_part(i, parts[i], ents[i], group)
            except Exception as e:  # noqa: BLE001 - a helper's own failure fails the load: its part is not all posted
                errs[i] = e
            finally:
                done[i].set()

        futs, submit_err = [], None
        try:
            for i in range(1, k):
                futs.append(self._post_pool.submit(helper, i))
        except Exception as e:  # noqa: BLE001 - the calling thread posts nothing; the helpers that started finish
            submit_err = e
            with gate:
                gave_up[0] = True
            for i in range(1, k):  # (``started`` no longer changes: a helper that had not started never posts)
                if i in started:
                    done[i].wait()
            for f in futs:  # (the helpers queued before: each runs as a no-op, on a worker their submit started)
                with contextlib.suppress(Exception):
                    f.result()
        else:
            errs[0] = self._post_part(0, parts[0], ents[0], group)
            for i, f in enumerate(futs, 1):  # every helper was queued: each posts its part and stops before an entry
                try:                         # goes back
                    f.result()
                except Exception as e:  # noqa: BLE001 - (the helper records its own; this is the pool's)
                    errs[i] = errs[i] or e
        if submit_err is not None:  # (the pool goes: its queued helpers cancelled or run as no-ops; a new one follows)
            try:
                self._replace_post_pool()
            except Exception as e:  # noqa: BLE001 - the entries are safe to take back either way; reported with it
                submit_err = RuntimeError(f"posting pool not replaced ({e!r}) after {submit_err!r}")
        errs = [submit_err] + errs
        total = xfers = descs = 0
        for i in range(k):  # an entry that holds no handle was never posted: it goes back (unreserve keeps the others)
            for ent, (n, d) in zip(ents[i], sizes[i]):
                if not group.unreserve(ent, n):
                    total, xfers, descs = total + n, xfers + 1, descs + d
        err = next((e for e in errs if e is not None), None)
        with contextlib.suppress(Exception):  # (statistics only)
            self.stats["load_xfers"] += xfers
            self.stats["load_descs"] += descs
            self.stats["load_bytes"] += total
            if err is not None:
                self.stats["load_errors"] += 1
        if err is not None:
            raise err
        return total

    def load(self, src, dst_pages: np.ndarray, layers, group, keys: Optional[frozenset] = None) -> int:
        """Post the READs of one source segment into this request's pages, one transfer per (remote process, notify
        layer), each added to ``group`` (the caller arms it). ``layers``: model layer ids (None: all). Returns the
        bytes posted. Raises when a transfer cannot be posted (the caller then treats the request as a miss and
        cancels the group)."""
        want = None if layers is None else {self.layer_index[int(x)] for x in layers if int(x) in self.layer_index}
        total = 0
        if src.handles:
            keep_sources(group, [src])
        reads = self.prepare(src, dst_pages, keys)
        if self.epoch is not None and src.epochs:
            pages = {"read_a": src.a, "read_b": src.b}  # (what this source reads: excess misses, exportepoch)
            group.read_epochs += tuple((owner, {**label, **pages}) for owner, label in src.epochs.items())
        for read in reads:
            if self._peer_boots or read.versioned:
                self._check_read(read)
        self._note_group(group, {r.peer for r in reads})
        for read in reads:
            for li in sorted(read.rows):
                if want is None or li in want:
                    total += self._post(read, li, group)
        self.stats["loads"] += 1
        return total

    def load_batch(self, reads, group, order: Optional[Sequence[int]] = None, posted=None) -> int:
        """Post a batch's READs layer by layer. ``reads``: [(tag, source segment, destination pages[, buffer keys])]
        (keys: ``rows``). For each notify layer of ``order`` (default: all, in order) the READs of every read are
        posted, then the layer is sealed in ``group``: its flag goes up when its own transfers land, while the next
        layers are still being posted; ``posted(k)`` is called once k layers are out. The caller arms the group.
        Returns the bytes posted. Everything is prepared before the first post: a source that cannot be read raises
        with nothing in flight. A layer of both groups is sealed only after the reads of both are posted. A group
        that fails per request maps each tag to its request (``req_of``); there a request whose sources carry export
        epochs is checked on its own after its reads (``exportepoch.ReadChecks``, counted in the last layer posted:
        the forward's last wait), not with the batch's landing."""
        prepared, grants, req_of = [], {}, getattr(group, "req_of", None)
        checks = {} if req_of and self.epoch is not None and self.read_checks is not None else None
        for tag, src, dst, *keys in reads:
            if src.handles:
                keep_sources(group, [src])
            rs = self.prepare(src, dst, *keys)
            if req_of:
                rs = [r._replace(req=req_of[tag]) for r in rs]
            if not any(r.rows for r in rs):
                raise RuntimeError(f"{tag}: nothing to read for pages [{src.a}, {src.b}) from {src.kind} {src.peer}")
            for read in rs:
                if self._peer_boots or read.versioned:
                    self._check_read(read)
                    owner, boot = read.peer, read.grant_boot
                    if owner != self.name:
                        owners = grants.setdefault(tag, {})
                        if owner in owners and owners[owner] != boot:
                            raise KeyError(f"{owner}: conflicting grants in one plan")
                        owners[owner] = boot
            prepared += rs
            if self.epoch is not None and src.epochs and checks is not None:
                checks.setdefault(req_of[tag], []).extend(src.epochs.items())
            elif self.epoch is not None and src.epochs:
                pages = {"read_a": src.a, "read_b": src.b}  # (what this source reads: excess misses, exportepoch)
                group.read_epochs += tuple((owner, {**label, **pages}) for owner, label in src.epochs.items())
        order = list(range(self.nlayers)) if order is None else list(order)
        order += sorted(set(range(self.nlayers)) - set(order))
        total = 0
        self._note_group(group, {r.peer for r in prepared})
        for k, li in enumerate(order):
            total += self._post_layer(prepared, li, group)
            if k == len(order) - 1:  # (prepared once every read is out: the first layers' posts wait for none)
                for req, labels in (checks or {}).items():
                    self.read_checks.add(group, li, req, labels)
            group.seal_layer(li)
            if posted is not None:
                posted(k + 1)
        self.stats["loads"] += len(prepared)
        return total
