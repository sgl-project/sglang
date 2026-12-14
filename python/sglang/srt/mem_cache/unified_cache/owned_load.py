"""Request-owned external loads: the ``owned`` linker load mode.

``prefetch`` reads a queued request's stored prefix into the shared tree, where
it is evictable again before the request runs. ``layer_wise`` keeps the loaded
KV private to the request but reads inside its forward. ``owned`` combines the
two: device memory is committed to a request before any byte is read for it,
the read runs on the backend's load thread outside any forward, lands in slots
only that request references, and joins the tree only after the request's
forward, exactly as a layer-wise tail does.

Per scheduling pass, before prefill admission:

* :meth:`OwnedLoads.poll` turns finished reads into ``ready`` loads (one MIN
  reduce over the loads in flight, so every rank of the attention group sees
  the same verdicts).
* :meth:`OwnedLoads.admit_loads` takes each waiting request's device/store
  split at that moment and issues its read iff

      free + evictable - ledger - running_need >= store_part + tail

  where ``ledger`` is the sum of the tails of every load in flight (loading or
  ready) and ``running_need`` what the chunked request still has to allocate
  plus the decode reservation of the running batch.
  A refused request waits; the scan goes on past it (bounded), so small
  requests keep passes full.

At prefill admission ``ready`` requests go first. :meth:`OwnedLoads.adopt`
hands the loaded slots to the request (``prefix_len`` becomes device + loaded)
and the adder prices only its tail, which the ledger already reserved.

A load ends by being adopted, or by a failed read, a read timeout or the
request leaving; each of those frees the slots, the ledger entry and the prefix
lock (a read still running keeps its slots until it ends, while its request
computes). It is revoked for another request only on a prefill server, by
:meth:`OwnedLoads.yield_one`, when a request holding decode room was refused
for KV.

Every decision reads pool, tree or ledger state, which is identical on the
ranks of an attention group; asynchronous results and clocks enter only through
the reduces in :meth:`poll`, :meth:`_expire_gate_waits` and the lookup.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from itertools import chain, islice
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.beam_search.batch_tail import beam_decode_budget
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, DecLockRefParams
from sglang.srt.mem_cache.common import storage_prefetch_end
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.session.streaming_session import is_virtual_node

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId

logger = logging.getLogger(__name__)

# A plain request that is never sent back to load admission.
_PLAIN_FINAL = -1


@dataclass
class _OwnedLoad:
    request: CacheRequestHandle
    # The loaded span is [start, end) of the prompt, page aligned.
    start: int
    end: int
    # What the request still allocates after the load: the ledger entry.
    tail: int
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    future: Future[bool] | None
    issued_at: float
    ready: bool = False
    # The result is not wanted; the slots are freed once the writer stopped.
    # The request no longer waits for it: it computes or has left.
    discard: bool = False
    # The request left; nothing to fall back to when the load ends.
    released: bool = False
    stop_reason: str = ""
    # The request's window cursors and SWA branch point before adopt(), which
    # unadopt() puts back.
    adopted_from: Optional[tuple[dict[str, int], Optional[int]]] = None


class _Lookup(NamedTuple):
    """One store lookup of a request: pages [start, end) are restorable."""

    start: int
    end: int
    hashes: list[str]


class OwnedLoads:
    """State and steps of the ``owned`` load mode for one linker wrapper."""

    def __init__(self, wrapper: UnifiedCacheLinkerWrapper):
        self.wrapper = wrapper
        self.cache = wrapper.cache
        # Loads in flight, in issue order: loading, then ready until adopted.
        self.loads: dict[CacheRequestHandle, _OwnedLoad] = {}
        # Requests admission may take as they are, with the device prefix that
        # decision saw (or _PLAIN_FINAL).
        self.plain: dict[CacheRequestHandle, int] = {}
        # Requests with a store part that load admission has not issued yet:
        # why, and when the memory gate first refused them (None: never).
        self.waiting: dict[CacheRequestHandle, tuple[str, float | None]] = {}
        self.lookups: dict[CacheRequestHandle, _Lookup] = {}
        # Draft tail: the device prefix length each request was last checked
        # at, and the prompt length behind each lookup in flight.
        self.tail_checked: dict[CacheRequestHandle, int] = {}
        self.prompt_lens: dict[str, int] = {}
        # Linker option prefetch_async_lookup: the store is asked on the
        # linker's lookup thread; (future, device prefix it starts from, page
        # hashes, submit time) until every rank has its answer.
        self.async_lookup = bool(getattr(wrapper, "prefetch_async_lookup", False))
        self.pending_lookups: dict[
            CacheRequestHandle, tuple[Future, int, list[str], float]
        ] = {}
        # Arrival order; load admission serves requests in it.
        self.arrival: dict[CacheRequestHandle, int] = {}
        self._seq = 0
        # rid -> load adopted by the request in the admission pass under way.
        self.adopted: dict[str, CacheRequestHandle] = {}
        # rids whose loaded slots joined a batch; released after its forward.
        self.committed_rids: list[str] = []

        self.max_loading = envs.SGLANG_LINKER_OWNED_MAX_LOADING.get()
        if self.max_loading < 0:
            self.max_loading = getattr(wrapper.cache_linker, "read_threads", 1) + 1
        self.scan = max(1, envs.SGLANG_LINKER_OWNED_SCAN.get())
        self.max_lookups = max(1, envs.SGLANG_LINKER_OWNED_LOOKUPS_PER_PASS.get())
        self.gate_wait_s = envs.SGLANG_LINKER_OWNED_GATE_WAIT_S.get()
        # Drain rule: the gate-refused request that has waited this long (the
        # earliest arrival among them) stops later arrivals from loading and
        # reserves its need against requests without a load, so the pool
        # empties towards it. Negative disables.
        self.drain_after_s = envs.SGLANG_LINKER_OWNED_DRAIN_AFTER_S.get()
        self.draining: Optional[CacheRequestHandle] = None
        self.drain_need = 0
        self.read_timeout_s = envs.SGLANG_LINKER_OWNED_READ_TIMEOUT_S.get()
        self.log_interval_s = envs.SGLANG_LINKER_OWNED_LOG_INTERVAL_S.get()
        self.counters: dict[str, int] = defaultdict(int)
        self._last_log = time.perf_counter()
        self._logged_counters: dict[str, int] = {}

    # ---- arrival and departure ----

    def enqueue(self, req: Req) -> None:
        """A request entered a queue; load admission sees it from the next pass."""
        request = req.cache_request_handle
        stale = {
            other
            for other in (*self.arrival, *self.loads)
            if other.rid == request.rid and other != request
        }
        for other in stale:
            self.release(other)
        load = self.loads.get(request)
        if load is not None and not load.discard:
            return
        # A re-queued attempt is evaluated afresh.
        self.plain.pop(request, None)
        self.waiting.pop(request, None)
        self.lookups.pop(request, None)
        if self.cache.disable or load is not None:
            # A discarded read of this attempt still holds its slots until it
            # ends: the request computes rather than wait for it.
            self.plain[request] = _PLAIN_FINAL
        if request not in self.arrival:
            self.arrival[request] = self._seq
            self._seq += 1

    def release(self, request: CacheRequestHandle) -> None:
        """The request left (finished, aborted, or its attempt was abandoned)."""
        self._end_drain(request)
        self.tail_checked.pop(request, None)
        self.prompt_lens.pop(request.rid, None)
        lookup = self.pending_lookups.pop(request, None)
        if lookup is not None:
            # A lookup writes no device memory: nothing to wait for.
            lookup[0].cancel()
        self.arrival.pop(request, None)
        self.plain.pop(request, None)
        self.waiting.pop(request, None)
        self.lookups.pop(request, None)
        if self.adopted.get(request.rid) == request:
            del self.adopted[request.rid]
            self.wrapper.private_load_indices.pop(request.rid, None)
        load = self.loads.get(request)
        if load is None:
            return
        load.released = True
        if load.ready:
            # No writer is left: free now, identically on every rank.
            self.counters["released_ready_tokens"] += load.end - load.start
            self._drop(request, "released")
            return
        # A read in flight keeps its slots until every rank stopped writing;
        # poll() frees them. Its reservation is not needed any more.
        load.discard = True
        load.stop_reason = load.stop_reason or "released"
        if load.future is not None:
            load.future.cancel()

    def clear(self) -> None:
        """Reset or close: the backend has quiesced every writer."""
        for request in list(self.loads):
            self.loads[request].released = True
            self._drop(request, "reset")
        self.plain.clear()
        self.waiting.clear()
        self.draining = None
        self.drain_need = 0
        for future, _, _, _ in self.pending_lookups.values():
            future.cancel()
        self.pending_lookups.clear()
        self.tail_checked.clear()
        self.prompt_lens.clear()
        self.lookups.clear()
        self.arrival.clear()
        self.adopted.clear()
        self.committed_rids.clear()

    # ---- gauges ----

    def ledger_tokens(self) -> int:
        """Tokens the loads in flight still have to allocate to finish."""
        return sum(load.tail for load in self.loads.values() if not load.discard)

    def size(self, pool: PoolName) -> int:
        """Device slots owned by loads that no request has taken into a batch."""
        return sum(
            len(transfer.device_indices)
            for load in self.loads.values()
            for _, transfer in load.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def busy(self) -> bool:
        return bool(self.loads) or bool(self.pending_lookups)

    def num_loading(self) -> int:
        """Reads in flight that a request still waits for."""
        return sum(
            1 for load in self.loads.values() if not load.ready and not load.discard
        )

    def num_abandoned(self) -> int:
        """Reads no request waits for any more that still hold their slots:
        some rank's read has not ended."""
        return sum(1 for load in self.loads.values() if load.discard)

    def num_ready(self) -> int:
        return sum(1 for load in self.loads.values() if load.ready)

    # ---- poll: reads that ended ----

    def poll(self) -> None:
        self._poll_lookups()
        pending = [(r, load) for r, load in self.loads.items() if not load.ready]
        if not pending:
            self._maybe_log()
            return
        now = time.perf_counter()
        progress, expired = [], []
        for _, load in pending:
            future = load.future
            done = future is None or future.done()
            landed = False
            try:
                if done and future is not None and not future.cancelled():
                    landed = future.result() is True
            except Exception:
                logger.warning("External linker owned load failed", exc_info=True)
            progress.append([done, landed and not load.discard])
            expired.append(now - load.issued_at > self.read_timeout_s)
        # The same loads in the same order on every rank, discarded ones
        # included: local cancellation never changes who joins the collective.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        timeouts = torch.tensor(expired, dtype=torch.int)
        self.cache._all_reduce_attn_groups(timeouts, torch.distributed.ReduceOp.MAX)
        for (request, load), (done, landed), timed_out in zip(
            pending, verdicts.tolist(), timeouts.tolist()
        ):
            if done and landed:
                load.ready = True
                tokens = load.end - load.start
                self.counters["loads_landed"] += 1
                self.counters["loaded_tokens"] += tokens
                self.counters["read_ms"] += int((now - load.issued_at) * 1000)
                if self.wrapper.metrics is not None:
                    self.wrapper.metrics.increment_linker_load_tokens(tokens, "owned")
            elif done:
                discarded = load.discard
                self._drop(request, load.stop_reason or "read_failed")
                if not discarded:
                    # The request computes what it could not load.
                    self._set_plain(request, _PLAIN_FINAL, "read_failed")
                    if self.wrapper.metrics is not None:
                        self.wrapper.metrics.increment_linker_failures("load")
            elif timed_out and not load.discard:
                # A started store call cannot be stopped: the slots stay
                # quarantined until it ends, the request computes now.
                self._discard(request, load, "read_timeout")
        self._maybe_log()

    # ---- load admission ----

    def admit_loads(self, reqs: Iterable[Req], running_need: int = 0) -> None:
        """Issue the reads the memory gate admits, in arrival order."""
        if self.cache.disable:
            return
        candidates = [
            req
            for req in reqs
            if req.cache_request_handle in self.arrival
            and req.cache_request_handle not in self.loads
            and req.cache_request_handle not in self.plain
        ]
        if not candidates:
            return
        candidates.sort(key=lambda req: self.arrival[req.cache_request_handle])
        self._expire_gate_waits(candidates)
        capacity = getattr(self.cache.token_to_kv_pool_allocator, "size", None)
        loading = self.num_loading()
        # Abandoned reads still occupy the reader: they count against the cap.
        abandoned = self.num_abandoned()
        lookups_left = self.max_lookups
        refused = 0
        closed = False
        for req in candidates:
            request = req.cache_request_handle
            if request in self.plain:
                continue
            plan, lookups_left = self._plan(req, lookups_left)
            if plan is None:
                continue
            start, hashes = plan
            end = start + len(hashes) * self.cache.page_size
            tail = self._tail(req, end)
            need = end - start + tail
            if capacity is not None and need > capacity:
                # No pool state admits it: it computes from its device prefix.
                self._set_plain(request, _PLAIN_FINAL, "oversize")
                continue
            if (
                self.draining is not None
                and self.arrival[request] > self.arrival[self.draining]
            ):
                self._set_waiting(request, "drain")
                continue
            if closed:
                self._set_waiting(request, "scan_closed")
                continue
            if self.max_loading and loading + abandoned >= self.max_loading:
                if loading < self.max_loading:
                    # Only reads nobody waits for fill the cap: the reader is
                    # stuck, the request computes rather than queue behind it.
                    self._set_plain(request, _PLAIN_FINAL, "reader_stuck")
                else:
                    self._set_waiting(request, "load_cap")
                continue
            # The device prefix is locked before the room is read, so the
            # request's own prefix is not counted as room for its load; it
            # stays locked until the request runs or leaves.
            anchor_lock = self.cache.inc_lock_ref(req.last_node).to_dec_params()
            room = self.wrapper.kv_room() - self.ledger_tokens() - running_need
            if room < need:
                self.cache.dec_lock_ref(req.last_node, anchor_lock)
                if request == self.draining:
                    self.drain_need = need
                self._set_waiting(request, "gate")
                self.counters["gate_refusals"] += 1
                refused += 1
                closed = refused >= self.scan
                continue
            if self._issue(req, start, hashes, tail, anchor_lock):
                loading += 1

    def _plan(
        self, req: Req, lookups_left: int
    ) -> tuple[Optional[tuple[int, list[str]]], int]:
        """The store part of ``req`` beyond its device prefix now: (start, page
        hashes), or None when it has none or is not looked up in this pass."""
        cache = self.cache
        request = req.cache_request_handle
        req.init_next_round_input(cache, cow_mamba=False)
        start = req.prefix_len
        if is_virtual_node(req.last_node) or req.positional_embed_overrides is not None:
            self._set_plain(request, _PLAIN_FINAL, "unsupported")
            return None, lookups_left
        page = cache.page_size
        if (
            self.wrapper.draft_tail is not None
            and self.tail_checked.get(request, -1) < start
        ):
            # The device prefix must carry the draft KV of the request's last
            # window. A page read without it caps the prefix there, on every
            # rank alike; the cap holds for the request's later matches too,
            # and the request computes from there. Checked again only when
            # the prefix has grown.
            self.tail_checked[request] = start
            cap = self.wrapper.draft_tail_device_cap(req, start)
            agreed = torch.tensor([start if cap is None else cap], dtype=torch.int)
            cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
            if agreed.item() < start:
                req.draft_tail_prefix_cap = int(agreed.item())
                self.counters["draft_tail_device_caps"] += 1
                self.counters["draft_tail_capped_tokens"] += start - agreed.item()
                req.init_next_round_input(cache, cow_mamba=False)
                start = req.prefix_len
        fill_ids = req.full_untruncated_fill_ids
        # The match key's own cap: a SWA re-prefill tail is never read.
        limit = storage_prefetch_end(
            cache, req, req._compute_max_prefix_len(len(fill_ids))
        )
        key = RadixKey.from_req(
            req, fill_ids, is_bigram=cache.tree_core.is_eagle, limit=limit
        ).page_aligned(page)
        if start % page or len(key) <= start:
            self._set_plain(request, start, "device_hit")
            return None, lookups_left
        memo = self.lookups.get(request)
        if memo is None or start < memo.start:
            # First look, or the device prefix shrank below what the last
            # lookup covered: the split is taken again from where it is now.
            if request in self.pending_lookups:
                return None, lookups_left
            if lookups_left <= 0:
                self.counters["lookups_deferred"] += 1
                return None, lookups_left
            lookups_left -= 1
            memo = self._lookup(req, key, start)
            if memo is None:
                # Asked on the lookup thread; poll() brings the answer.
                return None, lookups_left
            self.lookups[request] = memo
        if memo.end <= start or 0 <= memo.end < req.bidir_prefix_len:
            # Nothing to read, or less than a bidirectional prefix can use.
            self._set_plain(request, start, "no_store_part")
            return None, lookups_left
        return (start, memo.hashes[(start - memo.start) // page :]), lookups_left

    def _lookup(self, req: Req, key: RadixKey, start: int) -> Optional[_Lookup]:
        """The store's answer for ``req`` beyond ``start``; None when it was
        asked asynchronously and has not answered yet."""
        cache, wrapper = self.cache, self.wrapper
        page = cache.page_size
        last_hash = cache.get_last_hash_value(req.last_node)
        if start and last_hash is None:
            return _Lookup(start, start, [])
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in wrapper._components
        ]
        if any(t is None for t in lookups):
            return _Lookup(start, start, [])
        prompt_len = len(req.full_untruncated_fill_ids)
        wrapper.set_draft_tail(lookups, prompt_len, start)
        self.prompt_lens[req.rid] = prompt_len
        if self.async_lookup:
            future = None
            try:
                future = wrapper.cache_linker.submit_lookup(req.rid, lookups)
            except Exception:
                logger.warning("External linker owned lookup failed", exc_info=True)
                if wrapper.metrics is not None:
                    wrapper.metrics.increment_linker_failures("lookup")
            accepted = torch.tensor([future is not None], dtype=torch.int)
            cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
            if not accepted.item():
                if future is not None:
                    future.cancel()
                return _Lookup(start, start, [])
            self.pending_lookups[req.cache_request_handle] = (
                future,
                start,
                list(hashes),
                time.perf_counter(),
            )
            return None
        try:
            restorable = wrapper.cache_linker.lookup(req.rid, lookups)
        except Exception:
            logger.warning("External linker owned lookup failed", exc_info=True)
            if wrapper.metrics is not None:
                wrapper.metrics.increment_linker_failures("lookup")
            restorable = []
        return self._agreed_lookup(req.rid, start, list(hashes), restorable)

    def _agreed_lookup(
        self, rid: str, start: int, hashes: list[str], restorable: list[int]
    ) -> _Lookup:
        """Intersect this rank's answer with its peers' (collectives)."""
        wrapper = self.wrapper
        page = self.cache.page_size
        pages, _ = wrapper._sync_restorable_prefix(
            restorable, num_pages=len(hashes), device_hit_pages=0
        )
        if pages:
            # A rank whose own answer was longer holds no lease on the agreed
            # prefix yet.
            leased = False
            try:
                leased = wrapper._lease_agreed_prefix(
                    rid=rid,
                    hashes=hashes,
                    restorable=restorable,
                    pages=pages,
                    prompt_len=self.prompt_lens.get(rid),
                    first_token=start,
                )
            except Exception:
                logger.warning("External linker owned lookup failed", exc_info=True)
            agreed = torch.tensor([leased], dtype=torch.int)
            self.cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
            if not agreed.item():
                pages = 0
        wrapper._record_lookup(len(hashes) * page, pages * page)
        self.counters["lookups"] += 1
        return _Lookup(start, start + pages * page, hashes[:pages])

    def _poll_lookups(self) -> None:
        """Take the answers every rank has. The pending lookups and their
        order are rank-identical; a rank's own progress enters only through
        the two reduces."""
        if not self.pending_lookups:
            return
        pending = list(self.pending_lookups.items())
        now = time.perf_counter()
        done = torch.tensor(
            [future.done() for _, (future, _, _, _) in pending], dtype=torch.int
        )
        self.cache._all_reduce_attn_groups(done, torch.distributed.ReduceOp.MIN)
        late = torch.tensor(
            [now - asked > self.read_timeout_s for _, (_, _, _, asked) in pending],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(late, torch.distributed.ReduceOp.MAX)
        for (request, (future, start, hashes, _)), is_done, is_late in zip(
            pending, done.tolist(), late.tolist()
        ):
            if not is_done and not is_late:
                continue
            del self.pending_lookups[request]
            restorable: list[int] = []
            if is_done:
                try:
                    if not future.cancelled():
                        restorable = future.result()
                except Exception:
                    logger.warning("External linker owned lookup failed", exc_info=True)
                    if self.wrapper.metrics is not None:
                        self.wrapper.metrics.increment_linker_failures("lookup")
            else:
                # Some rank has no answer in time: every rank computes.
                future.cancel()
                self.counters["lookups_timed_out"] += 1
            self.lookups[request] = self._agreed_lookup(
                request.rid, start, hashes, restorable
            )

    def _tail(self, req: Req, end: int) -> int:
        # Imported here: schedule_policy imports the cache that imports this.
        from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS

        page = self.cache.page_size
        prompt = len(req.full_untruncated_fill_ids)
        # The decode headroom the prefill adder prices the request with.
        max_new = beam_decode_budget(
            req, min(req.sampling_params.max_new_tokens or 0, CLIP_MAX_NEW_TOKENS)
        )
        return max(0, prompt - end) + max_new + 2 * page

    def _issue(
        self,
        req: Req,
        start: int,
        hashes: list[str],
        tail: int,
        anchor_lock: DecLockRefParams,
    ) -> bool:
        cache, wrapper = self.cache, self.wrapper
        request = req.cache_request_handle
        page = cache.page_size
        end = start + len(hashes) * page
        load = _OwnedLoad(
            request,
            start,
            end,
            tail,
            req.last_node,
            anchor_lock,
            [],
            None,
            time.perf_counter(),
        )
        try:
            for component in wrapper._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, hashes
                )
                if transfer is None:
                    break
                load.component_transfers.append((component, transfer))
            if len(load.component_transfers) == len(wrapper._components):
                transfers = [t for _, t in load.component_transfers]
                first = wrapper.set_draft_tail(
                    transfers, len(req.full_untruncated_fill_ids), start
                )
                if wrapper.draft_tail is not None:
                    kv = next(t for t in transfers if t.name == PoolName.KV)
                    wrapper.draft_tail.mark_loaded(
                        wrapper._kv_pages(kv.device_indices), first
                    )
                load.future = wrapper.cache_linker.prefetch(transfers)
        except Exception:
            logger.warning("External linker owned submission failed", exc_info=True)
        accepted = torch.tensor([load.future is not None], dtype=torch.int)
        cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        self.loads[request] = load
        if not accepted.item():
            # Every rank keeps the entry, so poll() reduces over the same loads
            # everywhere and frees it once no rank writes into its slots.
            self._discard(request, load, "submit_refused")
            return False
        self._end_drain(request)
        self.waiting.pop(request, None)
        self.counters["loads_admitted"] += 1
        self.counters["admitted_tokens"] += end - start
        return True

    def _expire_gate_waits(self, candidates: Sequence[Req]) -> None:
        """A request the memory gate has refused for ``gate_wait_s`` computes
        instead; one refused for ``drain_after_s`` starts to drain the pool.
        One MAX reduce over the gate-refused requests, which are the same on
        every rank."""
        gated = [
            req.cache_request_handle
            for req in candidates
            if self.waiting.get(req.cache_request_handle, ("", None))[1] is not None
        ]
        if not gated:
            return
        now = time.perf_counter()
        waited = [now - self.waiting[r][1] for r in gated]
        # One row per request: [gave up waiting, due to drain the pool].
        flags = torch.tensor(
            [
                [wait > self.gate_wait_s, 0 <= self.drain_after_s < wait]
                for wait in waited
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(flags, torch.distributed.ReduceOp.MAX)
        for request, (timed_out, drain_due) in zip(gated, flags.tolist()):
            if timed_out:
                self._set_plain(request, _PLAIN_FINAL, "gate_timeout")
            elif drain_due and self.draining is None:
                # `gated` is in arrival order: the earliest due request drains.
                self.draining = request
                self.drain_need = 0
                self.counters["drains_started"] += 1

    def drain_reserve(self) -> int:
        """Tokens the draining request waits for; 0 when no request drains."""
        return self.drain_need if self.draining is not None else 0

    def _end_drain(self, request: CacheRequestHandle) -> None:
        if request == self.draining:
            self.draining = None
            self.drain_need = 0

    def _discard(
        self, request: CacheRequestHandle, load: _OwnedLoad, reason: str
    ) -> None:
        """The request stops waiting for ``load`` and computes; poll() frees
        the slots once the read has ended on every rank."""
        load.discard = True
        load.stop_reason = reason
        if load.future is not None:
            load.future.cancel()
        self._set_plain(request, _PLAIN_FINAL, reason)

    def yield_one(self, reqs: Iterable[Req]) -> bool:
        """Drop the landed load of the latest arrival among ``reqs``, which
        hold no decode room; it computes instead. A refused request that holds
        decode room then finds the slots free. Returns whether one yielded."""
        holders = [
            req.cache_request_handle
            for req in reqs
            if self.is_ready(req.cache_request_handle)
        ]
        if not holders:
            return False
        request = max(holders, key=lambda r: self.arrival.get(r, -1))
        load = self.loads[request]
        self.counters["yielded_tokens"] += load.end - load.start
        self._drop(request, "yielded")
        self._set_plain(request, _PLAIN_FINAL, "yielded")
        return True

    def _set_plain(self, request: CacheRequestHandle, start: int, reason: str) -> None:
        self._end_drain(request)
        self.waiting.pop(request, None)
        self.plain[request] = start
        self.counters[f"plain_{reason}"] += 1

    def _set_waiting(self, request: CacheRequestHandle, reason: str) -> None:
        previous = self.waiting.get(request)
        since = previous[1] if previous is not None else None
        if reason == "gate" and since is None:
            since = time.perf_counter()
            self.counters["gate_refused_requests"] += 1
        self.waiting[request] = (reason, since)

    def _drop(self, request: CacheRequestHandle, reason: str) -> None:
        """Free a load's slots, ledger entry and prefix lock. Only called when
        no writer can touch the slots any more."""
        load = self.loads.pop(request)
        assert load.future is None or load.future.done()
        try:
            self.wrapper._update_load(
                ExternalLinkerLoadPhase.ABORT, None, load.component_transfers, load.end
            )
        finally:
            self.cache.dec_lock_ref(load.anchor_node_id, load.anchor_lock)
        self.counters[f"dropped_{reason}"] += 1

    # ---- prefill admission ----

    def admissible(self, request: CacheRequestHandle) -> bool:
        """Whether prefill admission may consider the request in this pass."""
        load = self.loads.get(request)
        if load is not None and not load.discard:
            return load.ready
        return request in self.plain or request not in self.arrival

    def is_ready(self, request: CacheRequestHandle) -> bool:
        load = self.loads.get(request)
        return load is not None and load.ready and not load.discard

    def ready_end(self, request: CacheRequestHandle) -> int:
        """Absolute end of the request's landed load, or 0 without one."""
        load = self.loads.get(request)
        return load.end if load is not None and load.ready and not load.discard else 0

    def ready_first(
        self,
        candidates: Iterable[Req],
        keep_order: bool = False,
        head: Optional[int] = None,
    ) -> Iterable[Req]:
        """Requests whose load has landed, in landing order, then the rest.

        ``keep_order`` (priority scheduling) leaves the policy's order as it
        is. With ``head``, only the first ``head`` candidates are reordered and
        the rest is drawn lazily, so a policy can still extend them."""
        if keep_order:
            return candidates
        rest = iter(candidates)
        first = list(rest if head is None else islice(rest, head))
        order = {request: i for i, request in enumerate(self.loads)}
        ready = [r for r in first if self.is_ready(r.cache_request_handle)]
        ready.sort(key=lambda r: order[r.cache_request_handle])
        taken = {id(r) for r in ready}
        return chain(ready, [r for r in first if id(r) not in taken], rest)

    def plain_prefix_kept(self, req: Req) -> bool:
        """False when a plain request lost device prefix while it queued: it
        goes back to load admission, which looks the store up from there."""
        request = req.cache_request_handle
        start = self.plain.get(request)
        if start is None or start == _PLAIN_FINAL or req.prefix_len >= start:
            return True
        del self.plain[request]
        self.counters["plain_prefix_shrunk"] += 1
        self.counters["plain_prefix_shrunk_tokens"] += start - req.prefix_len
        return False

    def adopt(self, req: Req) -> Optional[int]:
        """Hand a landed load to ``req``, whose match just ran: its prefix
        becomes device + loaded. Returns the tail the ledger holds for it, or
        None when it has no load to take."""
        request = req.cache_request_handle
        load = self.loads.get(request)
        if load is None or not load.ready or load.discard:
            return None
        cache, wrapper = self.cache, self.wrapper
        page = cache.page_size
        device_len = req.prefix_len
        if device_len < load.start:
            # Unreachable while the anchor is locked; counted, never hidden.
            self.counters["lost_tokens"] += load.end - load.start
            self._drop(request, "anchor_lost")
            self.plain[request] = _PLAIN_FINAL
            return None
        if device_len >= load.end or (device_len - load.start) % page:
            # Another request published this span meanwhile: nothing to compute.
            self.counters["superseded_tokens"] += load.end - load.start
            self._drop(request, "superseded")
            self.plain[request] = _PLAIN_FINAL
            return None
        if device_len > load.start:
            self._trim_front(load, device_len)
        transfers = load.component_transfers
        load.adopted_from = (req.kv.evicted_seqlens(), req.swa_branching_seqlen)
        wrapper._update_load(ExternalLinkerLoadPhase.PREPARE, req, transfers, load.end)
        for window in wrapper._skipped_windows:
            name = window.window_sub_pool
            req.kv.set_evicted_seqlen(
                name, max(req.kv.get_evicted_seqlen(name), load.end)
            )
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= load.end
        ):
            req.swa_branching_seqlen = None
        full = transfers[0][1]
        assert full.name == PoolName.KV
        wrapper.private_load_indices[req.rid] = full.device_indices
        req.prefix_len = load.end
        req.storage_hit_length = load.end - load.start
        req.storage_hit_start = load.start
        self.adopted[req.rid] = request
        return load.tail

    def _trim_front(self, load: _OwnedLoad, device_len: int) -> None:
        """The device prefix grew into the loaded span: give those slots back."""
        page = self.cache.page_size
        dropped = device_len - load.start
        kept_pages = (load.end - device_len) // page
        trimmed = []
        for component, transfer in load.component_transfers:
            if transfer.name == PoolName.KV:
                cut_keys = dropped // page
            elif any(component is window for window in self.wrapper._windows):
                cut_keys = max(0, len(transfer.keys) - kept_pages)
            else:
                cut_keys = 0
            if cut_keys:
                cut = cut_keys * page
                storage, sub_pool = component.storage_and_sub_pool()
                storage.release_taken(sub_pool, transfer.device_indices[:cut])
                transfer = replace(
                    transfer,
                    keys=transfer.keys[cut_keys:],
                    device_indices=transfer.device_indices[cut:],
                )
            trimmed.append((component, transfer))
        load.component_transfers = trimmed
        load.start = device_len
        self.counters["superseded_tokens"] += dropped

    def unadopt(self, req: Req) -> None:
        """Admission did not take the request in this pass; its load stays."""
        request = self.adopted.pop(req.rid, None)
        if request is None:
            return
        self.wrapper.private_load_indices.pop(req.rid, None)
        load = self.loads[request]
        cursors, req.swa_branching_seqlen = load.adopted_from
        for name in req.kv.evicted_seqlens():
            req.kv.set_evicted_seqlen(name, cursors.get(name, 0))
        req.prefix_len = load.start
        req.storage_hit_length = 0
        req.storage_hit_start = None
        self.counters["ready_not_admitted"] += 1

    def commit(self, req: Req) -> None:
        """Admission took the request into a batch."""
        request = req.cache_request_handle
        self.arrival.pop(request, None)
        self.lookups.pop(request, None)
        self.waiting.pop(request, None)
        if self.plain.pop(request, None) is not None:
            self.counters["plain_admitted"] += 1
        if self.adopted.pop(req.rid, None) is None:
            return
        # The slots are the request's own KV from here on. Its admission lock
        # covers the device prefix, so the anchor lock can go.
        load = self.loads.pop(request)
        self.cache.dec_lock_ref(load.anchor_node_id, load.anchor_lock)
        self.committed_rids.append(req.rid)
        self.counters["loads_adopted"] += 1
        self.counters["adopted_tokens"] += load.end - load.start
        self.counters["ready_wait_ms"] += int(
            (time.perf_counter() - load.issued_at) * 1000
        )

    def take_committed_rids(self) -> list[str]:
        rids, self.committed_rids = self.committed_rids, []
        return rids

    # ---- state log ----

    def state(self) -> dict[str, int]:
        waiting = defaultdict(int)
        for reason, _ in self.waiting.values():
            waiting[reason] += 1
        return {
            "ledger_tokens": self.ledger_tokens(),
            "loading": self.num_loading(),
            "abandoned": self.num_abandoned(),
            "ready": self.num_ready(),
            "owned_tokens": self.size(PoolName.KV),
            "waiting_gate": waiting["gate"],
            "waiting_cap": waiting["load_cap"] + waiting["scan_closed"],
            "plain": len(self.plain),
            "known": len(self.arrival),
            **dict(sorted(self.counters.items())),
            **self._draft_tail_state(),
        }

    def _draft_tail_state(self) -> dict[str, int]:
        tail = self.wrapper.draft_tail
        if tail is None:
            return {}
        return {
            "draft_tail_pages_without_draft": len(tail.missing),
            **{f"draft_tail_{k}": v for k, v in sorted(tail.stats.items())},
        }

    def _maybe_log(self) -> None:
        now = time.perf_counter()
        if now - self._last_log < self.log_interval_s:
            return
        self._last_log = now
        counters = dict(self.counters)
        if counters == self._logged_counters and not self.loads:
            return
        self._logged_counters = counters
        logger.info("Linker owned state: %s", json.dumps(self.state()))
