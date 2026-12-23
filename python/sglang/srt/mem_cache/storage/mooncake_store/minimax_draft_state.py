"""Restore MiniMax draft state jointly with a PP4 prefix.

A target page isn't a draft page. A 33-page ring contains the last 32
whole pages even after another 127 prompt tokens. Save those whole rows
only, keyed by their *causal* prefix. The spare page is never persisted.
See ROCm/ATOM fce1aa5f, spec_decode/draft_window.py and the rebuild
boundary in model_engine/block_manager.py.
"""
import hashlib
import logging
from array import array
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)
PAGE, WINDOW, ROWS = 128, 4096, 4224


def rebuild_at(length):
    return max(0, (length - ROWS) // PAGE * PAGE)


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
        if len(found) == len(ends):
            return max((end for end, ok in zip(ends, found) if ok == 1), default=safe)
    except Exception:
        logger.exception("M3.1 draft state probe failed, rebuilding tail")
    return safe


def slices(end):
    """(ring offset, row count) in logical order, for one aligned image."""
    start = max(0, end - WINDOW)
    count = end - start
    row = start % ROWS
    first = min(count, ROWS - row)
    yield row, first
    if first < count:
        yield 0, count - first


class DraftSnapshots:
    """PP3-only GPU staging. A writer retains its lane through RDMA completion."""

    def __init__(self, linker, ring):
        import torch

        if ring.rows_per_req != ROWS or ring.sink_rows != PAGE:
            raise ValueError("Invalid M3.1 ring layout")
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
        self.jobs = [None] * 4
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m31-ring")

    def _copy(self, lane, slot, end, *, restore):
        offset = 0
        base = PAGE + slot * ROWS
        for buf in self.buffers:
            for row, n in slices(end):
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
        if req.multimodal_inputs is not None or req.positional_embed_overrides is not None:
            return
        end = len(req.origin_input_ids) // PAGE * PAGE
        if not end or req.extend_end != len(req.origin_input_ids):
            return
        # Never publish stale rows from the previous owner of a recycled slot.
        initialized = req.m31_draft_initialized_from
        if initialized is None or initialized > max(0, end - WINDOW):
            return
        for i, job in enumerate(self.jobs):
            if job is not None and not job.done():
                continue
            (key,) = self.storage._tag_keys(state_keys(req, [end]))
            lane = self.lanes[i]
            size = self._copy(lane, req.kv.req_pool_idx, end, restore=False)
            ready = self.torch.cuda.Event()
            ready.record()
            self.jobs[i] = self.writer.submit(self._put, ready, lane, key, size)
            return
        # Skip rather than block when the write queue is full. No corresponding
        # hit is published, so the next request will rebuild its tail.

    def restore(self, req, prefix):
        if req.m31_draft_initialized_from is None:
            req.m31_draft_initialized_from = prefix
        wanted = req.m31_draft_restore_tokens
        if not wanted or prefix != wanted:
            # A shrinking L1 hit can land inside the last window. A chunk
            # before the verdict may still reach the exact checkpoint. On
            # crossing it, reject unless we can rebuild the entire window.
            if wanted and prefix < wanted <= req.extend_end:
                return req.m31_draft_initialized_from <= rebuild_at(
                    len(req.origin_input_ids)
                )
            return True
        if self.read_done is not None:
            self.read_done.synchronize()
        (key,) = self.storage._tag_keys(state_keys(req, [prefix]))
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
        self._copy(lane, req.kv.req_pool_idx, prefix, restore=True)
        req.m31_draft_initialized_from = max(0, prefix - WINDOW)
        self.read_done = self.torch.cuda.Event()
        self.read_done.record()
        logger.debug("M3.1 draft state restored at %d", prefix)
        return True

    def close(self):
        self.writer.shutdown(wait=True)
        if self.read_done is not None:
            self.read_done.synchronize()
