"""Restore MiniMax draft state jointly with a PP4 prefix.

A target page isn't a draft page. The draft KV ring (dflash_draft_ring.py)
contains the last 32 whole pages even after another 127 prompt tokens. Save
those whole rows only, in position order, keyed by their *causal* prefix.
See ROCm/ATOM fce1aa5f, spec_decode/draft_window.py and the rebuild
boundary in model_engine/block_manager.py.
"""

import hashlib
import logging
from array import array
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)
PAGE, WINDOW = 128, 4096


def rebuild_at(length):
    """The longest prefix that leaves a whole draft window to compute."""
    return max(0, (length - WINDOW) // PAGE * PAGE - PAGE)


def state_keys(req, ends):
    """Hash only once per prompt. Do not reuse across tenants or models."""
    if not ends:
        return []
    h = hashlib.sha256(b"m31-fp8-ring-v1\0")
    for value in (req.extra_key, getattr(req, "_user_cache_salt", None)):
        part = (value or "").encode()
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    ids = req.origin_input_ids
    if not isinstance(ids, array) or ids.typecode != "q":
        ids = array("q", ids)
    data = memoryview(ids).cast("B")
    keys, prev = [], 0
    for end in ends:
        if not (prev < end <= len(ids)) or end % PAGE:
            raise ValueError("Unaligned M3.1 draft checkpoint")
        h.update(data[prev * 8 : end * 8])
        keys.append("dspark-window-" + h.hexdigest())
        prev = end
    return keys


def choose_boundary(req, probe):
    """The longest prefix whose draft window is saved, or can be rebuilt."""
    n = len(req.origin_input_ids)
    safe = rebuild_at(n)
    if req.positional_embed_overrides is not None or req.multimodal_inputs is not None:
        return 0
    # Probe the short suffix only. At earlier hits, prefill already covers
    # the entire state, including the spare page.
    ends = list(range(max(PAGE, safe + PAGE), n, PAGE))
    if not ends:
        return safe
    try:
        found = probe(state_keys(req, ends))
        if len(found) != len(ends):
            return safe
        return max((end for end, ok in zip(ends, found) if ok == 1), default=safe)
    except Exception:
        logger.exception("M3.1 draft state probe failed, rebuilding tail")
        return safe


def finalize_boundary(req):
    """Settle the target prefix PP0 matched with the draft window it can have."""
    cap = req.draft_prefix_cap
    if cap is None:
        return
    safe = rebuild_at(len(req.origin_input_ids))
    if cap > safe and req.external_cache_hit_length == cap:
        req.draft_restore_tokens = cap
    else:
        # The draft image may outlive one of the four target prefixes.
        # Never restore a checkpoint at a different token position.
        req.draft_prefix_cap = min(cap, safe)
        req.draft_restore_tokens = 0
        req.external_cache_hit_length = min(
            req.external_cache_hit_length or 0, req.draft_prefix_cap
        )
    if (req.external_cache_store_prefix or 0) < req.external_cache_hit_length:
        # A load that stops short of the boundary has no checkpoint there.
        # Leave the draft a whole window to rebuild.
        req.external_cache_store_prefix = min(
            req.external_cache_store_prefix or 0, safe
        )


def drop_unreachable(req):
    """Give up a draft checkpoint this admission cannot reach, when the prefix
    it does reach is too long to rebuild the draft window behind it. True when
    the request has to be matched again below that window."""
    wanted = req.draft_restore_tokens
    if not wanted or req.kv.req_pool_idx is not None:
        return False
    safe = rebuild_at(len(req.origin_input_ids))
    if not safe < req.prefix_len + req.host_hit_length < wanted:
        return False
    req.draft_restore_tokens = 0
    req.draft_prefix_cap = safe
    return True


def slices(end, floor, rows):
    """(ring offset, row count) in position order of the window before ``end``, in
    a ring of ``rows`` rows whose first one holds position ``floor``."""
    start = max(floor, end - WINDOW)
    count = end - start
    row = (start - floor) % rows
    first = min(count, rows - row)
    yield row, first
    if first < count:
        yield 0, count - first


class DraftSnapshots:
    """PP3-only GPU staging. A writer retains its lane through RDMA completion."""

    def __init__(self, linker, ring):
        import torch

        # A window ending at the last whole page must outlive a partial page.
        if not ring.paged or ring.rows_per_req < WINDOW + PAGE:
            raise ValueError("Invalid M3.1 draft KV ring layout")
        self.ring = ring
        self.storage = linker.storage
        self.buffers = []
        for t in ring.pool.k_buffer + ring.pool.v_buffer:
            if not t.is_contiguous() or t.element_size() != 1:
                raise ValueError("M3.1 state requires contiguous FP8 NHD draft KV")
            self.buffers.append(t.view(torch.uint8).view(t.size(0), -1))
        self.width = sum(buf.size(1) for buf in self.buffers)
        self.device = self.buffers[0].device
        self.torch = torch
        self.lanes = torch.empty(
            (5, WINDOW * self.width), device=self.device, dtype=torch.uint8
        )
        linker._register_buffer(self.lanes.data_ptr(), self.lanes.numel())
        self.read_done = None
        self.pending_read = None
        self.reader = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="m31-draft-get",
            initializer=torch.cuda.set_device,
            initargs=(self.device,),
        )
        self.jobs = [None] * 4
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m31-ring")

    def _copy(self, lane, slot, end, floor, *, restore):
        offset = 0
        base = self.ring.sink_rows + slot * self.ring.rows_per_req
        for buf in self.buffers:
            for row, n in slices(end, floor, self.ring.rows_per_req):
                part = buf.narrow(0, base + row, n).view(-1)
                view = lane.narrow(0, offset, part.numel())
                dst, src = (part, view) if restore else (view, part)
                dst.copy_(src)
                offset += part.numel()
        return offset

    def _put(self, ready, lane, key, size):
        try:
            ready.synchronize()
            rc = self.storage.store.batch_put_from([key], [lane.data_ptr()], [size])
            if list(rc) != [0]:
                logger.warning("M3.1 draft state write failed: %r", rc)
        except Exception:
            logger.exception("M3.1 draft state write failed")

    def save(self, req):
        if (
            req.multimodal_inputs is not None
            or req.positional_embed_overrides is not None
        ):
            return
        end = len(req.origin_input_ids) // PAGE * PAGE
        if not end or req.extend_end != len(req.origin_input_ids):
            return
        # Never publish stale rows from the previous owner of a recycled slot.
        initialized = req.draft_initialized_from
        if initialized is None or initialized > max(0, end - WINDOW):
            return
        for i, job in enumerate(self.jobs):
            if job is not None and not job.done():
                continue
            (key,) = self.storage._tag_keys(state_keys(req, [end]))
            lane = self.lanes[i]
            slot = req.kv.req_pool_idx
            size = self._copy(lane, slot, end, self.ring.floors[slot], restore=False)
            ready = self.torch.cuda.Event()
            ready.record()
            self.jobs[i] = self.writer.submit(self._put, ready, lane, key, size)
            return
        # Skip rather than block when the write queue is full. No corresponding
        # hit is published, so the next request will rebuild its tail.

    def _read(self, key, prefix, previous):
        # The previous consumer enqueued device copies out of the same lane.
        # Keep it intact until those copies have actually completed.
        if previous is not None:
            previous.synchronize()
        lane = self.lanes[-1]
        size = self.width * min(prefix, WINDOW)
        try:
            result = self.storage.store.batch_get_into([key], [lane.data_ptr()], [size])
            if list(result) != [size]:
                logger.warning("M3.1 draft state missing at %d", prefix)
                return False
        except Exception:
            logger.exception("M3.1 draft state read failed")
            return False
        return True

    def prefetch(self, reqs, prefixes):
        """Read at most one admitted checkpoint while PP3 waits for its proxy.

        The worker never touches a request, the radix tree or a live ring slot.
        The data stays private until restore() validates the exact checkpoint.
        """
        if self.pending_read is not None:
            return
        for req, prefix in zip(reqs, prefixes, strict=True):
            if prefix and req.draft_restore_tokens == prefix:
                (key,) = self.storage._tag_keys(state_keys(req, [prefix]))
                future = self.reader.submit(self._read, key, prefix, self.read_done)
                self.pending_read = (key, prefix, future)
                return

    def discard_read(self):
        if self.pending_read is not None:
            _, _, future = self.pending_read
            if not future.cancel():
                future.result()
            self.pending_read = None

    def restore(self, req, prefix):
        if req.draft_initialized_from is None:
            req.draft_initialized_from = prefix
        wanted = req.draft_restore_tokens
        if not wanted or prefix != wanted:
            # A shrinking L1 hit can land inside the last window. A chunk
            # before the verdict may still reach the exact checkpoint. On
            # crossing it, reject unless we can rebuild the entire window.
            if wanted and prefix < wanted <= req.extend_end:
                safe = rebuild_at(len(req.origin_input_ids))
                if req.draft_initialized_from > safe:
                    logger.warning(
                        "M3.1 draft window cannot be rebuilt: rid=%s prefix=%d "
                        "safe=%d checkpoint=%d; the request is aborted",
                        getattr(req, "rid", None),
                        req.draft_initialized_from,
                        safe,
                        wanted,
                    )
                    return False
            return True
        (key,) = self.storage._tag_keys(state_keys(req, [prefix]))
        if self.pending_read is not None and self.pending_read[:2] == (key, prefix):
            ok = self.pending_read[2].result()
            self.pending_read = None
        else:
            self.discard_read()
            ok = self._read(key, prefix, self.read_done)
        if not ok:
            return False
        # The prefill that follows records position 0 as this slot's floor.
        self._copy(self.lanes[-1], req.kv.req_pool_idx, prefix, 0, restore=True)
        req.draft_initialized_from = max(0, prefix - WINDOW)
        self.read_done = self.torch.cuda.Event()
        self.read_done.record()
        logger.debug("M3.1 draft state restored at %d", prefix)
        return True

    def close(self):
        self.discard_read()
        self.reader.shutdown(wait=True)
        self.writer.shutdown(wait=True)
        if self.read_done is not None:
            self.read_done.synchronize()
