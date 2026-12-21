"""Carry captured per-token routing rows with HiCache KV.

The routed-experts and indexer-topk capturers index their host buffer by device KV
slot. HiCache moves KV between device and host slots without recomputing it, so
without this module a host-tier hit reads whatever another request left in the
new device slot.

``backup`` copies a capturer's rows from device slots into a store indexed by host
slot when HiCache writes those slots to host; ``load`` copies them back into the
new device slots when HiCache loads the KV again. A host row only loads after a
successful backup: rows without one raise instead of returning stale routing.

Under overlap or pipeline scheduling a chunk can be stashed (and written through)
before its own forward's capture has been finalized, so its device rows still hold
old data. Inside ``deferring_inflight`` such backups are deferred: the host rows
stay invalid until every capture output still in flight has been finalized, then
copy from the finalized buffer. The stashed node stays on the device meanwhile.

The same schedules free a slot (a finished request's stop-token slot, an aborted
chunk) while the forward that writes it is still in flight. A ``load`` into such a
slot would be overwritten when that forward's capture is finalized, so rows loaded
while captures are in flight are written again once those captures have landed.

All calls run on the scheduler thread, which also finalizes capture outputs.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import weakref
from typing import TYPE_CHECKING, Iterator, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.state_capturer.base import BaseTopkCapturer

logger = logging.getLogger(__name__)

_output_ids = itertools.count(1)
_deferral_ids = itertools.count(1)
# Capture outputs created but not yet finalized.
_outstanding: set[int] = set()
# deferral id -> output ids it still waits for.
_waiting: dict[int, set[int]] = {}
# output id -> deferrals waiting for it, so a release touches only those.
_waiters: dict[int, set[int]] = {}
# output id -> the finalizer that releases it if its output is dropped unreleased.
_tracked: dict[int, weakref.finalize] = {}
# deferral id -> [(capturer, device slots, host slots)] to copy once it resolves.
_deferred: dict[int, list] = {}
# deferral id -> [(capturer, device slots, rows)] to write again once it resolves.
_reloads: dict[int, list] = {}
# The deferral that backups inside ``deferring_inflight`` join: (id, device slots).
_active: Optional[tuple[int, torch.Tensor]] = None


def _capturers() -> list[BaseTopkCapturer]:
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    result = []
    for capturer in (get_global_experts_capturer(), get_global_indexer_capturer()):
        if capturer is None:
            continue
        if capturer.host_cache is None:
            # Only the output rank keeps routing rows; the others have none to carry.
            continue
        if capturer.host_cache.buffer is None:
            raise RuntimeError(
                f"{capturer.host_cache.name} capturer has no host buffer"
            )
        result.append(capturer)
    return result


# Per host slot besides the rows: ``valid`` (bool) and ``owner`` (int64).
_BOOKKEEPING_BYTES_PER_SLOT = 1 + 8


def _row_bytes(capturer: BaseTopkCapturer) -> int:
    cache = capturer.host_cache
    return (
        cache.num_layers * cache.topk_size * cache.buffer.element_size()
        + _BOOKKEEPING_BYTES_PER_SLOT
    )


def host_bytes_per_token() -> int:
    """Host memory the carry takes per HiCache host slot, for host-pool sizing."""
    return sum(_row_bytes(capturer) for capturer in _capturers())


def allocate(host_size: int) -> None:
    """Allocate every capturer's store for ``host_size`` host slots, when HiCache starts.

    The stores are pageable: they are copied only to and from the capturers' host
    buffers, which are CPU tensors too, so pinning would lock memory for nothing.
    """
    from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

    capturers = _capturers()
    needed = host_size * sum(_row_bytes(capturer) for capturer in capturers)
    if not needed:
        return
    available = host_memory_headroom_bytes()
    if needed > available:
        raise ValueError(
            f"HiCache routing carry needs {needed / 1e9:.2f} GB of host memory for "
            f"{host_size} host slots but only {available / 1e9:.2f} GB is free; "
            "reduce --hicache-ratio or --hicache-size."
        )
    for capturer in capturers:
        _carry(capturer, host_size)
    logger.info(
        "HiCache routing carry: %.2f GB host memory for %d host slots (%s).",
        needed / 1e9,
        host_size,
        ", ".join(capturer.host_cache.name for capturer in capturers),
    )


class _Carry:
    """Host-slot-indexed copy of one capturer's rows, plus which rows are valid."""

    def __init__(self, capturer: BaseTopkCapturer, host_size: int):
        cache = capturer.host_cache
        self.store = torch.zeros(
            (host_size, cache.num_layers, cache.topk_size), dtype=cache.buffer.dtype
        )
        # Distinguishes a backed-up all-zero row from one that was never backed up.
        self.valid = torch.zeros(host_size, dtype=torch.bool)
        # Nonzero: the deferral whose capture this host row still waits for.
        self.owner = torch.zeros(host_size, dtype=torch.int64)

    def grow(self, host_size: int) -> None:
        if self.store.shape[0] >= host_size:
            return
        old = self.store.shape[0]
        store = torch.zeros((host_size, *self.store.shape[1:]), dtype=self.store.dtype)
        store[:old].copy_(self.store)
        valid = torch.zeros(host_size, dtype=torch.bool)
        valid[:old].copy_(self.valid)
        owner = torch.zeros(host_size, dtype=torch.int64)
        owner[:old].copy_(self.owner)
        self.store, self.valid, self.owner = store, valid, owner


def _carry(capturer: BaseTopkCapturer, host_size: int) -> _Carry:
    carry = getattr(capturer, "_hicache_carry", None)
    if carry is None:
        carry = capturer._hicache_carry = _Carry(capturer, host_size)
    carry.grow(host_size)
    return carry


def _pair(device_indices, host_indices, device_rows: int, host_rows: int):
    for indices in (device_indices, host_indices):
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("HiCache carry indices must be integer tensors")
    device = device_indices.reshape(-1).to("cpu", torch.int64)
    host = host_indices.reshape(-1).to("cpu", torch.int64)
    if device.numel() != host.numel():
        raise ValueError(
            f"HiCache carry has {device.numel()} device slots for {host.numel()} host slots"
        )
    if ((device < 0) | (device >= device_rows)).any() or (
        (host < 0) | (host >= host_rows)
    ).any():
        raise ValueError("HiCache carry slot index out of bounds")
    return device, host


def _copy_rows(source, source_indices, target, target_indices) -> None:
    """Copy runs of consecutive slots as slices; HiCache pages are mostly contiguous."""
    n = source_indices.numel()
    if n >= 32:
        breaks = (
            torch.nonzero(
                (source_indices[1:] != source_indices[:-1] + 1)
                | (target_indices[1:] != target_indices[:-1] + 1),
                as_tuple=True,
            )[0]
            + 1
        )
        if breaks.numel() + 1 <= n // 32:
            bounds = [0, *breaks.tolist(), n]
            starts = torch.tensor(bounds[:-1], dtype=torch.int64)
            for start, end, src, dst in zip(
                bounds[:-1],
                bounds[1:],
                source_indices[starts].tolist(),
                target_indices[starts].tolist(),
            ):
                target[dst : dst + end - start].copy_(source[src : src + end - start])
            return
    target[target_indices] = source[source_indices].to(target.dtype)


def backup(
    device_indices: torch.Tensor, host_indices: torch.Tensor, host_size: int
) -> None:
    """Copy rows of ``device_indices`` into the carry at ``host_indices``."""
    plans = []
    for capturer in _capturers():
        device, host = _pair(
            device_indices, host_indices, capturer.host_cache.buffer.shape[0], host_size
        )
        if device.numel() == 0:
            continue
        if host.unique().numel() != host.numel():
            raise ValueError("HiCache carry backup host slots must be unique")
        pending = torch.zeros(device.numel(), dtype=torch.bool)
        if _active is not None:
            pending = torch.isin(device, _active[1])
        plans.append((capturer, _carry(capturer, host_size), device, host, pending))
    # Invalidate first so a failed copy never exposes the previous rows; a new
    # backup of a host row also cancels an older deferral still targeting it.
    for capturer, carry, device, host, pending in plans:
        carry.valid[host] = False
        carry.owner[host] = 0
        if pending.any():
            carry.owner[host[pending]] = _active[0]
            _deferred.setdefault(_active[0], []).append(
                (capturer, device[pending], host[pending])
            )
    for capturer, carry, device, host, pending in plans:
        ready = ~pending
        if ready.any():
            _copy_rows(
                capturer.host_cache.buffer, device[ready], carry.store, host[ready]
            )
            carry.valid[host[ready]] = True


def load(host_indices: torch.Tensor, device_indices: torch.Tensor) -> None:
    """Copy the carry at ``host_indices`` into the capturer at ``device_indices``."""
    plans = []
    for capturer in _capturers():
        if device_indices.numel() == 0:
            continue
        carry = getattr(capturer, "_hicache_carry", None)
        if carry is None:
            raise _never_backed_up(capturer)
        device, host = _pair(
            device_indices,
            host_indices,
            capturer.host_cache.buffer.shape[0],
            carry.store.shape[0],
        )
        if device.unique().numel() != device.numel():
            raise ValueError("HiCache carry load device slots must be unique")
        if not carry.valid[host].all():
            raise _never_backed_up(capturer)
        plans.append((capturer, carry, device, host))
    for capturer, carry, device, host in plans:
        _copy_rows(carry.store, host, capturer.host_cache.buffer, device)
    if plans and _outstanding:
        # The host rows can be reused before the captures land, so keep a copy.
        deferral_id = next(_deferral_ids)
        _reloads[deferral_id] = [
            (capturer, device, carry.store[host])
            for capturer, carry, device, host in plans
        ]
        _wait_for_outstanding(deferral_id)


def _never_backed_up(capturer) -> RuntimeError:
    return RuntimeError(
        f"HiCache is loading {capturer.host_cache.name} rows that were never "
        "backed up; they would return another request's routing"
    )


def _hicache_enabled(tree_cache) -> bool:
    return getattr(tree_cache, "cache_controller", None) is not None


def capture_enabled() -> bool:
    """Whether a routing capturer runs; every rank has one, but only the ranks in
    ``_capturers()`` keep its rows."""
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    return (
        get_global_experts_capturer() is not None
        or get_global_indexer_capturer() is not None
    )


def finished_checkpoint_len(req, tree_cache, owned_kv_len: int) -> int:
    """Length of a finished request's record whose captured rows are final.

    Overlap scheduling forwards the stop token once more (the overshoot tick)
    and commits its KV slot at allocation, before that forward's routing is
    written. Checkpointing the slot would back up its unwritten row with the
    page and mark it valid, so a later load from host restores a zero row.
    Every token before the stop token has its routing final once the batch
    that sampled the stop token is processed.
    """
    if not req.finished() or not _hicache_enabled(tree_cache) or not capture_enabled():
        return owned_kv_len
    return min(
        owned_kv_len, len(req.origin_input_ids) + len(req.output_ids_through_stop) - 1
    )


def register_output() -> int:
    """Called when a capture output with a host cache is created ahead of its D2H copy."""
    output_id = next(_output_ids)
    _outstanding.add(output_id)
    return output_id


def track_output(output, output_id: int) -> None:
    """Release ``output_id`` if ``output`` is garbage-collected while it still holds it.

    Every path that drops an output should finalize or release it; this keeps a
    missed one from holding every later deferral (and its host rows) forever.
    """
    untrack_output(output_id)
    _tracked[output_id] = weakref.finalize(output, _release_dropped, output_id)


def untrack_output(output_id: int) -> None:
    finalizer = _tracked.pop(output_id, None)
    if finalizer is not None:
        finalizer.detach()


def _release_dropped(output_id: int) -> None:
    _tracked.pop(output_id, None)
    if output_id in _outstanding:
        logger.warning(
            "HiCache carry: capture output %d was dropped without finalize()",
            output_id,
        )
        release_output(output_id)


def release_output(output_id: int) -> None:
    """Called once a capture output's rows are in the capturer host buffer, or
    once it is dropped and will write none."""
    if not output_id:
        return
    _outstanding.discard(output_id)
    # In order, so the latest load into a slot is the last one written again.
    for deferral_id in sorted(_waiters.pop(output_id, ())):
        waiting = _waiting.get(deferral_id)
        if waiting is None:
            continue
        waiting.discard(output_id)
        if not waiting:
            del _waiting[deferral_id]
            _resolve(deferral_id)


def _resolve(deferral_id: int) -> None:
    for capturer, device, host in _deferred.pop(deferral_id, ()):
        carry = capturer._hicache_carry
        owned = carry.owner[host] == deferral_id
        if not owned.any():
            continue
        device, host = device[owned], host[owned]
        _copy_rows(capturer.host_cache.buffer, device, carry.store, host)
        carry.owner[host] = 0
        carry.valid[host] = True
    for capturer, device, rows in _reloads.pop(deferral_id, ()):
        capturer.host_cache.buffer[device] = rows


def _wait_for_outstanding(deferral_id: int) -> None:
    _waiting[deferral_id] = set(_outstanding)
    for output_id in _outstanding:
        _waiters.setdefault(output_id, set()).add(deferral_id)


@contextlib.contextmanager
def deferring_inflight(req, tree_cache, get_req_to_token_pool) -> Iterator[None]:
    """Defer carry backups of ``req``'s rows while capture outputs are in flight.

    A no-op without HiCache: nothing is backed up, and reading the request's
    slots would be a device-to-host sync on every chunk.
    """
    global _active
    if not _outstanding or not _hicache_enabled(tree_cache) or not _capturers():
        yield
        return
    pool = get_req_to_token_pool()
    slots = pool.req_to_token[req.kv.req_pool_idx, : req.extend_end].to(
        "cpu", torch.int64
    )
    deferral_id = next(_deferral_ids)
    previous, _active = _active, (deferral_id, slots)
    try:
        yield
    finally:
        _active = previous
        if deferral_id in _deferred:
            _wait_for_outstanding(deferral_id)


def reset() -> None:
    """Forget in-flight bookkeeping, e.g. when the capturers are destroyed."""
    global _active
    for finalizer in list(_tracked.values()):
        finalizer.detach()
    _tracked.clear()
    _outstanding.clear()
    _waiting.clear()
    _waiters.clear()
    _deferred.clear()
    _reloads.clear()
    _active = None
