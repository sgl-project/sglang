"""HiCache integration mixins for the decode side of PD disaggregation"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_kv_ranges import DecodeRestoreLimits
from sglang.srt.disaggregation.decode_kv_source_selector import (
    DecodeKVSourceSelector,
    KVSourceLoadState,
    KVSourcePolicy,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    InitLoadBackParams,
    LoadBackGeneration,
    LoadBackToken,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.decode_prealloc import pre_alloc_fill_len

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


@dataclass
class DecodePrefixMatch:
    prefix_indices: torch.Tensor
    l2_host_hit_length: int
    l3_storage_hit_length: int
    last_device_node: Any
    last_host_node: Any = None
    prefetch_registered: bool = False
    available_l2_host_hit_length: Optional[int] = None
    available_l3_storage_hit_length: Optional[int] = None
    align_size: int = 1

    def __post_init__(self) -> None:
        if self.available_l2_host_hit_length is None:
            self.available_l2_host_hit_length = self.l2_host_hit_length
        if self.available_l3_storage_hit_length is None:
            self.available_l3_storage_hit_length = self.l3_storage_hit_length
        self.align_size = max(1, int(self.align_size))

    @property
    def l1_prefix_len(self) -> int:
        return len(self.prefix_indices)

    @property
    def decode_prefix_len(self) -> int:
        return self.l1_prefix_len + self.l2_host_hit_length + self.l3_storage_hit_length

    @property
    def prefill_transfer_start(self) -> int:
        """Start token offset of the disjoint prefill RDMA transfer range."""
        return self.decode_prefix_len

    @property
    def storage_restore_range(self) -> tuple[int, int]:
        """Disjoint token range ``[l1_prefix_len, decode_prefix_len)`` owned by storage restore."""
        return (self.l1_prefix_len, self.decode_prefix_len)

    def prefill_transfer_range(self, fill_len: int) -> tuple[int, int]:
        """Disjoint token range ``[decode_prefix_len, fill_len)`` owned by prefill RDMA transfer."""
        return (self.decode_prefix_len, max(self.decode_prefix_len, fill_len))

    @property
    def needs_local_restore(self) -> bool:
        return self.decode_prefix_len > self.l1_prefix_len

    @property
    def restore_token_count(self) -> int:
        """Number of tokens that need L2/L3 load_back to device."""
        return self.decode_prefix_len - self.l1_prefix_len


class HiCacheRestoreResult(Enum):
    """Outcome of one tick of the HiCache local-restore state machine."""

    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


def _bigram_boundary_tokens(tree_cache) -> int:
    # An EAGLE tree keys N bigrams with N + 1 token ids; prefix lengths count bigrams.
    return int(tree_cache.tree_core.is_eagle)


def _is_pp_multi_stage(owner: Any) -> bool:
    """Return True when pipeline parallelism has more than one stage."""
    tc = getattr(owner, "tree_cache", None)
    if getattr(tc, "pp_size", 1) > 1:
        return True
    sched = getattr(owner, "scheduler", None)
    if getattr(sched, "pp_size", 1) > 1:
        return True
    if dist.is_initialized():
        for pp_group in (
            getattr(tc, "pp_group", None),
            getattr(getattr(tc, "cache_controller", None), "pp_group", None),
        ):
            if pp_group is None:
                continue
            try:
                if dist.get_world_size(pp_group) > 1:
                    return True
            except Exception:
                continue
    return False


def _intra_stage_groups(owner: Any) -> list[Any]:
    """Return intra-stage TP/CP CPU process groups for lockstep decode HiCache
    consensus. Never includes ``pp_group`` because PP Stage 0 completes local
    admission before forwarding requests to Stage 1."""
    if not dist.is_initialized():
        return []
    tc = getattr(owner, "tree_cache", None)
    groups: list[Any] = []
    for candidate in (
        getattr(tc, "attn_cp_group", None),
        getattr(tc, "attn_tp_group", None),
    ):
        if candidate is None or candidate in groups:
            continue
        try:
            if dist.get_world_size(candidate) > 1:
                groups.append(candidate)
        except Exception:
            continue
    if groups:
        return groups
    for candidate in (
        getattr(owner, "gloo_group", None),
        getattr(tc, "tp_group", None),
    ):
        if candidate is None:
            continue
        try:
            if dist.get_world_size(candidate) > 1:
                return [candidate]
        except Exception:
            continue
    return []


def _all_reduce_min_ints(values: List[int], groups: Any) -> List[int]:
    if not values or not groups:
        return values
    if not isinstance(groups, (list, tuple)):
        groups = [groups]
    tensor = torch.tensor(values, dtype=torch.int64, device="cpu")
    for group in groups:
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return [int(v) for v in tensor.tolist()]


def _storage_anchor(
    tree_cache: UnifiedRadixCache, node: NodeId, req: Req
) -> tuple[str | None, list[str] | None] | None:
    try:
        last_hash = tree_cache.get_last_hash_value(node)
        prefix_keys = (
            tree_cache.get_prefix_hash_values(node)
            if tree_cache.hicache_storage_pass_prefix_keys
            else None
        )
        return last_hash, prefix_keys
    except Exception as e:
        logger.warning("HiCache L3 anchor unavailable for rid=%s: %s", req.rid, e)
        return None


def _query_decode_storage(
    tree_cache: UnifiedRadixCache,
    req: Req,
    *,
    node: NodeId | None,
    matched_len: int,
    max_prefix_len: Optional[int],
    groups: list[Any],
) -> int:
    anchor = None
    if node is not None and (tree_cache.is_backuped(node) or tree_cache.is_root(node)):
        anchor = _storage_anchor(tree_cache, node, req)

    # The storage query itself is collective. Every rank must probe the same suffix.
    if groups:
        eligible, min_end, neg_max_end = _all_reduce_min_ints(
            [int(anchor is not None), matched_len, -matched_len], groups
        )
        if not eligible or min_end != -neg_max_end:
            return 0
    if anchor is None:
        return 0

    try:
        kv_hints = getattr(req, "kv_hints", None)
        matched_prefix = None
        if (
            req.extra_key is not None or req.cache_salt is not None
        ) and tree_cache.forwards_kv_hint_actions(kv_hints):
            matched_prefix = req.origin_input_ids[:matched_len]
        return tree_cache.query_storage_hit_length(
            node,
            req.origin_input_ids[matched_len:max_prefix_len],
            *anchor,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            kv_hints=kv_hints,
            matched_prefix_tokens=matched_prefix,
        )
    except Exception as e:
        logger.warning("HiCache L3 hit query failed for rid=%s: %s", req.rid, e)
        return 0


def _agree_on_restore_span(
    limits: DecodeRestoreLimits, l2: int, l3: int, groups: list[Any]
) -> tuple[int, int]:
    # Ranks may have different L1 hits. Agree on an absolute end, not a length.
    l1 = limits.l1_prefix_len
    end, use_l3 = _all_reduce_min_ints([l1 + l2 + l3, int(l3 > 0)], groups)
    target = end - l1
    if not use_l3:
        target = min(target, limits.available_l2)
    l2, l3 = limits.split(target)

    # Dropping a short L3 or L2 on one rank can shrink the common boundary.
    final_end, use_l3 = _all_reduce_min_ints([l1 + l2 + l3, int(l3 > 0)], groups)
    remaining = max(0, final_end - l1)
    l2 = min(l2, remaining)
    return l2, remaining - l2 if use_l3 else 0


def _drop_l3_and_recheck_l2(tree_cache: Any, prefix_match: DecodePrefixMatch) -> None:
    limits = DecodeRestoreLimits(
        l1_prefix_len=prefix_match.l1_prefix_len,
        available_l2=prefix_match.l2_host_hit_length,
        available_l3=0,
        page_size=tree_cache.page_size,
        align_size=prefix_match.align_size,
        prefetch_threshold=0,
        load_back_threshold=getattr(tree_cache, "load_back_threshold", 0) or 0,
    )
    prefix_match.l2_host_hit_length, prefix_match.l3_storage_hit_length = limits.split(
        prefix_match.l2_host_hit_length
    )
    prefix_match.prefetch_registered = False


def _poll_load_back_event(
    tree_cache: Any, consumer_index: int, load_gen: Optional[LoadBackGeneration] = None
) -> HiCacheRestoreResult:
    """Poll completion or failure of a HiCache load-back batch."""
    if consumer_index < 0 and load_gen is None:
        return HiCacheRestoreResult.READY
    try:
        poll_token_fn = getattr(tree_cache, "poll_load_back_token", None)
        if callable(poll_token_fn):
            verdict = poll_token_fn(consumer_index, load_gen)
            if verdict == "ready":
                return HiCacheRestoreResult.READY
            if verdict == "failed":
                return HiCacheRestoreResult.FAILED
            return HiCacheRestoreResult.PENDING
        is_failed_fn = getattr(tree_cache, "is_load_back_event_failed", None)
        if is_failed_fn is not None and is_failed_fn(consumer_index):
            return HiCacheRestoreResult.FAILED
        cc = getattr(tree_cache, "cache_controller", None)
        if cc is not None:
            counter = getattr(cc, "layer_done_counter", None)
            events = getattr(counter, "events", None)
            if events is not None and 0 <= consumer_index < len(events):
                finish_event = getattr(events[consumer_index], "finish_event", None)
                if getattr(finish_event, "failed", False):
                    return HiCacheRestoreResult.FAILED
        if tree_cache.is_load_back_event_done(consumer_index):
            return HiCacheRestoreResult.READY
        # Re-check after is_load_back_event_done in case query() raised and
        # recorded consumer_index as failed inside the cache.
        if is_failed_fn is not None and is_failed_fn(consumer_index):
            return HiCacheRestoreResult.FAILED
        return HiCacheRestoreResult.PENDING
    except Exception as e:
        logger.warning(
            "HiCache load-back event poll failed for consumer_index=%d load_gen=%s: %s",
            consumer_index,
            load_gen,
            e,
        )
        return HiCacheRestoreResult.FAILED


class DecodeHiCachePreallocMixin:
    """HiCache hooks for ``DecodePreallocQueue``: issue prefetch + reserve tokens."""

    _kv_source_selector: Optional[DecodeKVSourceSelector] = None
    _kv_source_policy = KVSourcePolicy.FULL_STORAGE
    _batch_admitted_restore_tokens = 0
    _batch_admitted_direct_tokens = 0
    _batch_admitted_direct_reqs = 0

    def _reset_admission_batch_load(self) -> None:
        self._batch_admitted_restore_tokens = 0
        self._batch_admitted_direct_tokens = 0
        self._batch_admitted_direct_reqs = 0

    def _note_batch_admitted_load(
        self, prefix_match: Optional[DecodePrefixMatch], fill_len: int
    ) -> None:
        """Record a request admitted in the current prealloc pass before queue transfer."""
        restore_tokens = (
            prefix_match.restore_token_count if prefix_match is not None else 0
        )
        promised = prefix_match.decode_prefix_len if prefix_match is not None else 0
        direct_tokens = max(0, fill_len - promised)
        self._batch_admitted_restore_tokens += restore_tokens
        if direct_tokens:
            self._batch_admitted_direct_tokens += direct_tokens
            self._batch_admitted_direct_reqs += 1

    def _collect_kv_source_load_state(
        self, *, has_l3: bool = False
    ) -> KVSourceLoadState:
        pending_restore_tokens = self._batch_admitted_restore_tokens
        inflight_direct_tokens = self._batch_admitted_direct_tokens
        inflight_direct_reqs = self._batch_admitted_direct_reqs
        for dr in self.transfer_queue.queue.items():
            pm = dr.prefix_match
            if (
                pm is not None
                and dr.hicache_restore_status == HiCacheRestoreResult.PENDING
            ):
                pending_restore_tokens += pm.restore_token_count
            # A completed sender no longer consumes link capacity while L2/L3 drains.
            if dr.direct_transfer_done:
                continue
            promised = pm.decode_prefix_len if pm is not None else 0
            direct_tokens = pre_alloc_fill_len(dr.req) - promised
            if direct_tokens > 0:
                inflight_direct_tokens += direct_tokens
                inflight_direct_reqs += 1

        tree_cache = self.tree_cache
        ongoing_prefetch = tree_cache.ongoing_prefetch
        l3_rate_limited = has_l3 and tree_cache.cache_controller.prefetch_rate_limited()
        return KVSourceLoadState(
            pending_restore_tokens=pending_restore_tokens,
            ongoing_prefetch_count=len(ongoing_prefetch),
            ongoing_prefetch_tokens=sum(
                len(op.prefetch_key) for op in ongoing_prefetch.values()
            ),
            l3_rate_limited=l3_rate_limited,
            has_free_load_back_slot=tree_cache.has_free_load_back_slot(),
            inflight_direct_tokens=inflight_direct_tokens,
            inflight_direct_reqs=inflight_direct_reqs,
        )

    def _build_decode_prefix_match(
        self,
        req: Req,
        result: Any,
        *,
        max_prefix_len: Optional[int] = None,
        fill_len: Optional[int] = None,
        align_size: Optional[int] = None,
    ) -> DecodePrefixMatch:
        prefix_indices = self.tree_cache.prefix_device_indices(req)
        enabled = self.scheduler.enable_decode_hicache
        groups = _intra_stage_groups(self) if enabled else []
        # A rank with no local hit must still participate in peer admission.
        if not enabled or (
            not groups
            and not result.host_hit_length
            and not self.tree_cache.enable_storage
        ):
            return DecodePrefixMatch(
                prefix_indices=prefix_indices,
                l2_host_hit_length=0,
                l3_storage_hit_length=0,
                last_device_node=result.last_device_node,
                align_size=(align_size or self.tree_cache.page_size) if enabled else 1,
            )

        l1_prefix_len = len(prefix_indices)
        available_l2 = max(0, int(result.host_hit_length))
        supports_mamba = self.tree_cache.supports_mamba()
        policy = self._kv_source_policy
        ratio = policy.restore_ratio(
            envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.get()
        )
        multi_stage = _is_pp_multi_stage(self)
        max_pages = envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.get()
        restore_disabled = ratio <= 0 or (max_pages is not None and max_pages <= 0)
        # Mamba checkpoints can be sparse. PP stages enter admission at different times.
        probe_storage = (
            self.tree_cache.enable_storage
            and not supports_mamba
            and not multi_stage
            and not restore_disabled
        )
        available_l3 = _query_decode_storage(
            self.tree_cache,
            req,
            node=result.last_host_node if probe_storage else None,
            matched_len=l1_prefix_len + available_l2,
            max_prefix_len=max_prefix_len,
            groups=groups,
        )

        limits = DecodeRestoreLimits(
            l1_prefix_len=l1_prefix_len,
            available_l2=available_l2,
            available_l3=available_l3,
            page_size=self.tree_cache.page_size,
            align_size=max(1, align_size or self.tree_cache.page_size),
            prefetch_threshold=getattr(self.tree_cache, "prefetch_threshold", 0) or 0,
            load_back_threshold=getattr(self.tree_cache, "load_back_threshold", 0) or 0,
        )
        target = limits.budget(fill_len=fill_len, ratio=ratio, max_pages=max_pages)
        # Staggered PP stages cannot share rank-local rate estimates.
        if target and policy is KVSourcePolicy.AUTO and not multi_stage:
            decision = self._kv_source_selector.select(
                limits=limits,
                budget=target,
                fill_len=fill_len
                if fill_len is not None
                else len(req.origin_input_ids),
                load=self._collect_kv_source_load_state(has_l3=available_l3 > 0),
                enable_early_send=envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get(),
            )
            target = decision.selected_restore_tokens
        selected_l2, selected_l3 = limits.split(target)

        # A partial L2 hit must end at a recoverable Mamba checkpoint.
        if supports_mamba and 0 < selected_l2 < available_l2:
            candidate_len = l1_prefix_len + selected_l2
            probe_len = candidate_len + _bigram_boundary_tokens(self.tree_cache)
            probe = self.tree_cache.match_prefix(
                MatchPrefixParams(
                    key=_req_radix_key(
                        self.tree_cache, req, req.origin_input_ids, probe_len
                    ),
                    cow_mamba=False,
                    req=None,
                )
            )
            recoverable_end = probe.device_prefix_len + probe.host_hit_length
            if recoverable_end < candidate_len:
                selected_l2, selected_l3 = limits.split(recoverable_end - l1_prefix_len)

        if groups:
            selected_l2, selected_l3 = _agree_on_restore_span(
                limits, selected_l2, selected_l3, groups
            )

        return DecodePrefixMatch(
            prefix_indices=prefix_indices,
            l2_host_hit_length=selected_l2,
            l3_storage_hit_length=selected_l3,
            last_device_node=result.last_device_node,
            last_host_node=(result.last_host_node if selected_l3 > 0 else None),
            available_l2_host_hit_length=available_l2,
            available_l3_storage_hit_length=available_l3,
            align_size=limits.align_size,
        )

    def _start_hicache_prefetch(
        self, req: Req, prefix_match: Optional[DecodePrefixMatch]
    ) -> None:
        """Issue L3 storage prefetch after admission succeeds.

        Clears the L3 span unless the prefetch was taken on every rank, so
        prefill is never promised tokens nothing will load.
        """
        if (
            prefix_match is None
            or prefix_match.l3_storage_hit_length <= 0
            or prefix_match.last_host_node is None
        ):
            return

        groups = _intra_stage_groups(self)
        cc = getattr(self.tree_cache, "cache_controller", None)
        rate_limited = bool(
            cc is not None
            and getattr(self.tree_cache, "host_memory_mode", "cache") != "buffer_only"
            and callable(getattr(cc, "prefetch_rate_limited", None))
            and cc.prefetch_rate_limited()
        )
        anchor = None
        if not _is_pp_multi_stage(self) and not rate_limited:
            anchor = _storage_anchor(self.tree_cache, prefix_match.last_host_node, req)
        (can_submit,) = _all_reduce_min_ints([int(anchor is not None)], groups)
        if not can_submit or anchor is None:
            _drop_l3_and_recheck_l2(self.tree_cache, prefix_match)
            return

        try:
            matched_len = prefix_match.l1_prefix_len + prefix_match.l2_host_hit_length
            prefetch_end = prefix_match.decode_prefix_len
            boundary_tokens = _bigram_boundary_tokens(self.tree_cache)
            ticketed = self.tree_cache.prefetch_from_storage(
                req.cache_request_handle,
                prefix_match.last_host_node,
                req.origin_input_ids[matched_len : prefetch_end + boundary_tokens],
                *anchor,
                matched_prefix_tokens=req.origin_input_ids[:matched_len],
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
                storage_hit_end=prefetch_end,
                kv_hints=getattr(req, "kv_hints", None),
                request_cache_salt=getattr(req, "_user_cache_salt", msgspec.UNSET),
            )
            prefix_match.prefetch_registered = self.tree_cache.has_ongoing_prefetch(
                req.cache_request_handle
            )
            accepted = prefix_match.prefetch_registered or bool(ticketed)
        except Exception as e:
            logger.warning("HiCache L3 prefetch failed for rid=%s: %s", req.rid, e)
            accepted = False

        agreed, neg_registered = _all_reduce_min_ints(
            [int(accepted), -int(prefix_match.prefetch_registered)], groups
        )
        if not agreed:
            # Abandoning a cache request is itself rank-consistent.
            if neg_registered:
                self.tree_cache.finish(
                    req.cache_request_handle, CacheRequestOutcome.ABORT
                )
            _drop_l3_and_recheck_l2(self.tree_cache, prefix_match)

    def _hicache_pending_restore_tokens(self) -> int:
        """Total device tokens reserved for pending HiCache L2/L3 load_back."""
        if not self.scheduler.enable_decode_hicache:
            return 0
        return sum(
            dr.prefix_match.restore_token_count
            for dr in self.transfer_queue.queue.items()
            if dr.prefix_match is not None and dr.hicache_restore_lock is None
        )


class HiCacheRestoreGatedKVReceiver:
    """Wraps a kv_receiver so the HiCache restore outcome enters the KV poll."""

    def __init__(
        self,
        decode_req: DecodeRequest,
        *,
        enable_deferred_kv_release: Optional[bool] = None,
    ):
        self.decode_req = decode_req
        self._enable_deferred_kv_release = enable_deferred_kv_release

    def _can_fail_before_transfer_terminates(self) -> bool:
        """True iff failing while RDMA is non-terminal cannot free in-flight pages."""
        if getattr(self.decode_req, "awaiting_publish", False):
            return True
        if getattr(self.decode_req, "pending_metadata", None) is not None:
            return True
        if self._enable_deferred_kv_release is False:
            return False
        kv_mgr = getattr(self.decode_req.kv_receiver, "kv_mgr", None)
        mgr_enabled = bool(getattr(kv_mgr, "enable_deferred_decode_kv_release", False))
        if self._enable_deferred_kv_release is True:
            return mgr_enabled
        return (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get() and mgr_enabled
        )

    def poll(self) -> KVPoll:
        poll = self.decode_req.kv_receiver.poll()
        restore_status = self.decode_req.hicache_restore_status
        if restore_status == HiCacheRestoreResult.FAILED:
            if (
                poll in (KVPoll.Success, KVPoll.Failed)
                or self._can_fail_before_transfer_terminates()
            ):
                return KVPoll.Failed
            return poll
        if poll == KVPoll.Success and restore_status == HiCacheRestoreResult.PENDING:
            return KVPoll.Transferring
        return poll


class DecodeHiCacheTransferMixin:
    """HiCache hooks for ``DecodeTransferQueue``: drive restore state machine."""

    _kv_source_selector: Optional[DecodeKVSourceSelector] = None

    def _observe_hicache_restore_done(self, dr: DecodeRequest) -> None:
        start_time = dr.hicache_restore_start_time
        pm = dr.prefix_match
        if start_time is None or pm is None or not pm.needs_local_restore:
            return
        dr.hicache_restore_start_time = None
        self._kv_source_selector.observe_storage_restore(
            pm.l2_host_hit_length,
            pm.l3_storage_hit_length,
            time.monotonic() - start_time,
        )

    def _observe_direct_transfer_done(self, dr: DecodeRequest, fill_len: int) -> None:
        # Poll timestamps include queueing and the gap between early prefix and
        # suffix sends. Only the sender knows how long the KV copies took.
        pm = dr.prefix_match
        direct_tokens = fill_len - (pm.decode_prefix_len if pm else 0)
        if direct_tokens <= 0 or self._kv_source_selector is None:
            return
        duration_s = dr.kv_receiver.kv_transfer_duration_s
        if duration_s is not None:
            self._kv_source_selector.observe_direct_transfer(direct_tokens, duration_s)

    def _clean_hicache_prefetch_resources(self, decode_req: DecodeRequest) -> None:
        if (
            decode_req.prefix_match is not None
            and decode_req.prefix_match.prefetch_registered
        ):
            self.tree_cache.finish(
                decode_req.req.cache_request_handle, CacheRequestOutcome.ABORT
            )
            decode_req.prefix_match.prefetch_registered = False
        self.tree_cache.unlock(decode_req.hicache_restore_lock)
        decode_req.hicache_restore_lock = None
        decode_req.hicache_restored_kv_indices = None

    def _preflight_hicache_load_back(self, dr: DecodeRequest) -> tuple[int, Any]:
        """Preflight one candidate before ANY rank calls ``init_load_back``.

        Returns ``(code, rematch)`` where ``code`` is:
          - ``0``: FAIL (missing prefix, tainted path, exception, or OOM)
          - ``1``: WAIT (prefetch still in flight)
          - ``2``: READY_TO_QUEUE (safe to invoke ``init_load_back``)
        """
        if getattr(dr, "hicache_restore_status", None) == HiCacheRestoreResult.FAILED:
            return 0, None
        pm = dr.prefix_match
        has_tainted_fn = getattr(self.tree_cache, "has_tainted_ancestor", None)
        if pm is None or not pm.needs_local_restore:
            if callable(has_tainted_fn) and has_tainted_fn(
                getattr(dr.req, "last_node", None)
            ):
                return 0, None
            return 2, None

        # Wait for L3 -> L2 prefetch to drain (skip when no L3 hit).
        if pm.l3_storage_hit_length > 0:
            try:
                if not self.tree_cache.check_prefetch_progress(
                    dr.req.cache_request_handle
                ):
                    return 1, None
            except Exception as e:
                logger.warning(
                    "HiCache L3 prefetch check failed for rid=%s: %s "
                    "(expected l3=%d, decode_prefix_len=%d)",
                    dr.req.rid,
                    e,
                    pm.l3_storage_hit_length,
                    pm.decode_prefix_len,
                )
                return 0, None

        # The transfer suffix is already allocated: rematch only promised tokens,
        # without overwriting the request's preallocation state or lock receipt.
        rematch_token_len = pm.decode_prefix_len + _bigram_boundary_tokens(
            self.tree_cache
        )
        try:
            rematch = self.tree_cache.match_prefix(
                MatchPrefixParams(
                    key=_req_radix_key(
                        self.tree_cache,
                        dr.req,
                        dr.req.origin_input_ids,
                        rematch_token_len,
                    ),
                    cow_mamba=False,
                    req=dr.req,
                )
            )
        except Exception as e:
            logger.warning(
                "HiCache rematch failed for rid=%s: %s (expected decode_prefix_len=%d)",
                dr.req.rid,
                e,
                pm.decode_prefix_len,
            )
            return 0, None

        if callable(has_tainted_fn) and (
            has_tainted_fn(rematch.last_device_node)
            or has_tainted_fn(rematch.best_match_node)
        ):
            return 0, None

        # Detect failed/short L3 prefetch, host eviction, or guaranteed OOM
        # BEFORE any rank mutates its tree or allocator in init_load_back.
        if (
            getattr(self.tree_cache, "buffer_pipeline", None) is None
            and getattr(self.tree_cache, "cache_controller", None) is not None
        ):
            available_coverage = rematch.device_prefix_len + rematch.host_hit_length
            if available_coverage < pm.decode_prefix_len:
                logger.warning(
                    "HiCache restore prefix incomplete before load_back for rid=%s: "
                    "device_prefix_len=%d, host_hit_length=%d, "
                    "expected decode_prefix_len=%d (l1=%d, l2=%d, l3=%d, storage_loaded=%d)",
                    dr.req.rid,
                    rematch.device_prefix_len,
                    rematch.host_hit_length,
                    pm.decode_prefix_len,
                    pm.l1_prefix_len,
                    pm.l2_host_hit_length,
                    pm.l3_storage_hit_length,
                    getattr(dr.req, "storage_hit_length", 0),
                )
                return 0, None
            needed_tokens = max(0, pm.decode_prefix_len - rematch.device_prefix_len)
            if needed_tokens > 0:
                allocator = getattr(self.tree_cache, "token_to_kv_pool_allocator", None)
                avail_fn = getattr(allocator, "available_size", None)
                evictable_fn = getattr(self.tree_cache, "evictable_size", None)
                if callable(avail_fn):
                    avail = int(avail_fn())
                    evictable = int(evictable_fn()) if callable(evictable_fn) else 0
                    if avail + evictable < needed_tokens:
                        logger.warning(
                            "HiCache restore preflight OOM for rid=%s: needed=%d, "
                            "available=%d, evictable=%d",
                            dr.req.rid,
                            needed_tokens,
                            avail,
                            evictable,
                        )
                        return 0, None

        return 2, rematch

    def _queue_hicache_load_back_from_rematch(
        self, dr: DecodeRequest, rematch: Any
    ) -> tuple[bool, Any]:
        """Return (queued, new node to roll back if a peer refuses this load)."""
        pm = dr.prefix_match
        owned_node = dr.req.last_node
        load_back_refusals = getattr(dr.req, "load_back_refusals", 0)
        try:
            dr.req.last_node = rematch.last_device_node
            load_back = self.tree_cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=rematch.best_match_node,
                    host_hit_length=rematch.host_hit_length,
                    req=dr.req,
                    # Admission already validated load_back_threshold on the
                    # promised span; a concurrent request may have restored
                    # part of the shared prefix, leaving a small remainder.
                    ignore_threshold=True,
                    # Prefill RDMA is the sole writer to the request's live
                    # Mamba recurrent state slot at fill_len.
                    skip_req_mamba_restore=True,
                )
            )
        except Exception as e:
            logger.warning(
                "HiCache init_load_back raised for rid=%s: %s "
                "(expected decode_prefix_len=%d, l1=%d, l2=%d, l3=%d)",
                dr.req.rid,
                e,
                pm.decode_prefix_len,
                pm.l1_prefix_len,
                pm.l2_host_hit_length,
                pm.l3_storage_hit_length,
            )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False, None
        finally:
            dr.req.last_node = owned_node

        if (
            load_back is None
            and getattr(dr.req, "load_back_refusals", 0) == load_back_refusals
        ):
            # A deferred load did not refuse admission; retry next tick.
            return False, None
        # Consume the L3 span only once load-back is queued, not on deferred retries.
        if load_back is not None and pm.l3_storage_hit_length > 0:
            pop_span_fn = getattr(self.tree_cache, "pop_prefetch_loaded_span", None)
            if callable(pop_span_fn):
                dr.req.storage_hit_length, dr.req.storage_hit_start = pop_span_fn(
                    dr.req.cache_request_handle
                )
        loaded_len, restored_node = load_back or (0, None)
        restored_kv_indices = None
        if (
            load_back is not None
            and rematch.device_prefix_len + loaded_len >= pm.decode_prefix_len
        ):
            restored_kv_indices = self.tree_cache.path_device_indices(restored_node)[
                pm.l1_prefix_len : pm.decode_prefix_len
            ]
        if (
            restored_kv_indices is None
            or len(restored_kv_indices) != pm.restore_token_count
        ):
            logger.warning(
                "HiCache incomplete load for rid=%s: device=%d loaded=%d "
                "restored=%d expected=%d",
                dr.req.rid,
                rematch.device_prefix_len,
                loaded_len,
                len(restored_kv_indices) if restored_kv_indices is not None else 0,
                pm.restore_token_count,
            )
            if loaded_len > 0 and hasattr(self.tree_cache, "rollback_load_back"):
                self.tree_cache.rollback_load_back(
                    [restored_node],
                    quarantine_device_slots=False,
                    remove_from_load_queue=True,
                )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False, None

        dr.req.host_loaded_length = max(
            0, pm.decode_prefix_len - rematch.device_prefix_len
        )
        dr.hicache_restored_kv_indices = restored_kv_indices
        dr.hicache_restore_lock = self.tree_cache.lock(restored_node)
        return True, restored_node if loaded_len > 0 else None

    def _try_hicache_queue_load_back(self, dr: DecodeRequest) -> bool:
        """Prepare the promised prefix and hold its lock until commit/abort."""
        code, rematch = DecodeHiCacheTransferMixin._preflight_hicache_load_back(
            self, dr
        )
        if code == 0:
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False
        if code == 1:
            return False
        if dr.prefix_match is None or not dr.prefix_match.needs_local_restore:
            return True
        queued, _ = DecodeHiCacheTransferMixin._queue_hicache_load_back_from_rematch(
            self, dr, rematch
        )
        return queued

    def _fail_hicache_restore(self, dr: DecodeRequest) -> None:
        if dr.hicache_restore_lock is not None:
            self.tree_cache.unlock(dr.hicache_restore_lock)
            dr.hicache_restore_lock = None
        dr.hicache_restored_kv_indices = None
        dr.hicache_restore_status = HiCacheRestoreResult.FAILED

    def _check_hicache_restore(
        self, dr: DecodeRequest, results_map: dict[LoadBackToken, HiCacheRestoreResult]
    ) -> None:
        tokens = dr.hicache_load_tokens
        has_tainted_fn = getattr(self.tree_cache, "has_tainted_ancestor", None)
        taint_span_fn = getattr(self.tree_cache, "taint_device_node_span", None)
        is_l1_follower = (
            dr.prefix_match is None or not dr.prefix_match.needs_local_restore
        )
        token_results = [
            results_map.get(tok, HiCacheRestoreResult.PENDING) for tok in tokens
        ]
        # Check taint AFTER polling tokens (polling a failed token taints
        # its batch nodes immediately even before loading_check reaps it).
        if callable(has_tainted_fn):
            lock_node = (
                dr.hicache_restore_lock.node
                if dr.hicache_restore_lock is not None
                else None
            )
            req_node = getattr(dr.req, "last_node", None)
            if (lock_node is not None and has_tainted_fn(lock_node)) or (
                req_node is not None and has_tainted_fn(req_node)
            ):
                if lock_node is not None and callable(taint_span_fn):
                    taint_span_fn(lock_node, req_node, quarantine=False)
                self._fail_hicache_restore(dr)
                return
        any_pending = any(r == HiCacheRestoreResult.PENDING for r in token_results)
        any_failed = any(r == HiCacheRestoreResult.FAILED for r in token_results)
        if any_failed:
            own_token = (
                dr.hicache_load_consumer_index,
                dr.hicache_load_gen,
            )
            own_failed = (
                not is_l1_follower
                and own_token[0] >= 0
                and results_map.get(own_token) == HiCacheRestoreResult.FAILED
            )
            # Direct restoring requests always fail when their own batch
            # fails. Any request also fails if an untracked/legacy batch
            # failed or taint tracking is unavailable; tracked earlier
            # batches that touched this request's path already tripped
            # has_tainted_fn above.
            if (
                own_failed
                or not callable(has_tainted_fn)
                or getattr(dr.req, "last_node", None) is None
                or any(
                    r == HiCacheRestoreResult.FAILED and tok[1] is None
                    for tok, r in zip(tokens, token_results)
                )
            ):
                self._fail_hicache_restore(dr)
                return
        if not any_pending:
            dr.hicache_restore_status = HiCacheRestoreResult.READY
            if self._kv_source_selector is not None:
                self._observe_hicache_restore_done(dr)

    def _process_hicache_local_restores(self, decode_reqs: List[DecodeRequest]) -> None:
        if not hasattr(self.tree_cache, "is_load_back_event_done"):
            return

        # L1 followers can see indices published before the restoring DMA ends.
        active = [
            dr
            for dr in decode_reqs
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
        ]
        if not active:
            return

        if getattr(self.tree_cache, "cache_controller", None) is None:
            for dr in active:
                if dr.prefix_match is None or not dr.prefix_match.needs_local_restore:
                    dr.hicache_restore_status = HiCacheRestoreResult.READY
                else:
                    logger.warning(
                        "HiCache local restore requested for rid=%s without cache_controller",
                        dr.req.rid,
                    )
                    dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return

        # Phase A: poll all bound load-back tokens and check whether any
        # ancestor on the restored or matched L1 path was tainted.
        event_tokens = dict.fromkeys(
            tok for dr in active for tok in dr.hicache_load_tokens if tok[0] >= 0
        )
        event_results = {
            token: _poll_load_back_event(self.tree_cache, token[0], token[1])
            for token in event_tokens
        }
        for dr in active:
            if not dr.hicache_load_tokens:
                continue
            self._check_hicache_restore(dr, event_results)

        # Phase B: queue new load_back ops in lockstep across intra-stage ranks.
        candidates = [
            dr
            for dr in active
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
            and not dr.hicache_load_tokens
        ]
        if not candidates:
            return

        groups = _intra_stage_groups(self)
        local_has_slot = int(self.tree_cache.has_free_load_back_slot())
        (agreed_has_slot,) = _all_reduce_min_ints([local_has_slot], groups)
        if agreed_has_slot == 0:
            return

        ready = self._select_ready_hicache_restores(candidates, groups)
        if ready:
            queued = self._queue_hicache_restores(ready, groups)
            if queued:
                self._start_hicache_restores(queued, groups)

    def _select_ready_hicache_restores(
        self, candidates: list[DecodeRequest], groups: list[Any]
    ) -> list[tuple[DecodeRequest, Any]]:
        """Agree on admission before any rank mutates the tree or allocates pages."""
        preflight_codes: list[int] = []
        preflight_rematches: list[Any] = []
        for dr in candidates:
            code, rematch = self._preflight_hicache_load_back(dr)
            preflight_codes.append(code)
            preflight_rematches.append(rematch)
        agreed_preflight = _all_reduce_min_ints(preflight_codes, groups)

        ready_candidates: list[tuple[DecodeRequest, Any]] = []
        for dr, agreed_code, rematch in zip(
            candidates, agreed_preflight, preflight_rematches
        ):
            if agreed_code == 0:
                dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            elif agreed_code == 2:
                ready_candidates.append((dr, rematch))

        return ready_candidates

    def _queue_hicache_restores(
        self, ready_candidates: list[tuple[DecodeRequest, Any]], groups: list[Any]
    ) -> list[DecodeRequest]:
        """Queue agreed restores and roll back unmatched loads before submission."""
        # State codes (MIN-reduced across ranks): 0 = FAILED, 1 = RETRY, 2 = QUEUED
        local_states: list[int] = []
        queued_nodes: list[Any] = []
        tree_mutated_in_batch = False
        for idx, (dr, rematch) in enumerate(ready_candidates):
            if dr.prefix_match is None or not dr.prefix_match.needs_local_restore:
                local_states.append(2)
                queued_nodes.append(None)
                continue
            local_mutated = False
            run_queue = True
            if tree_mutated_in_batch:
                # An earlier request in this same tick promoted part or all of
                # a shared prefix into L1 on at least one rank; refresh rematch
                # symmetrically across all intra-stage ranks so @rank_consensus
                # match_prefix is always entered in lockstep.
                code, rematch = self._preflight_hicache_load_back(dr)
                if code == 0:
                    dr.hicache_restore_status = HiCacheRestoreResult.FAILED
                    local_states.append(0)
                    queued_nodes.append(None)
                    run_queue = False
                elif code == 1:
                    local_states.append(1)
                    queued_nodes.append(None)
                    run_queue = False
            if run_queue:
                ok, queued_node = self._queue_hicache_load_back_from_rematch(
                    dr, rematch
                )
                local_mutated = queued_node is not None
                if ok:
                    local_states.append(2)
                    queued_nodes.append(queued_node)
                elif dr.hicache_restore_status == HiCacheRestoreResult.FAILED:
                    local_states.append(0)
                    queued_nodes.append(None)
                else:
                    local_states.append(1)
                    queued_nodes.append(None)

            # Synchronize tree_mutated_in_batch across ALL intra-stage ranks
            # unconditionally (never skipped by a rank-local continue) whenever
            # not yet True and another local-restore candidate follows. Once
            # True on all ranks, every subsequent candidate enters rematch in
            # lockstep without further collectives.
            if not tree_mutated_in_batch and any(
                next_dr.prefix_match is not None
                and next_dr.prefix_match.needs_local_restore
                for next_dr, _ in ready_candidates[idx + 1 :]
            ):
                if groups:
                    (neg_any_mutated,) = _all_reduce_min_ints(
                        [-int(local_mutated)], groups
                    )
                    tree_mutated_in_batch = (-neg_any_mutated) > 0
                else:
                    tree_mutated_in_batch = local_mutated

        agreed_states = _all_reduce_min_ints(local_states, groups)

        queued: list[DecodeRequest] = []
        rollback_candidates: list[Any] = []
        for (dr, _rematch), local_state, agreed_state, queued_node in zip(
            ready_candidates, local_states, agreed_states, queued_nodes
        ):
            if agreed_state == 2:
                queued.append(dr)
                continue
            if local_state == 2:
                if dr.hicache_restore_lock is not None:
                    self.tree_cache.unlock(dr.hicache_restore_lock)
                    dr.hicache_restore_lock = None
                dr.hicache_restored_kv_indices = None
                if queued_node is not None:
                    rollback_candidates.append(queued_node)
            if agreed_state == 0:
                dr.hicache_restore_status = HiCacheRestoreResult.FAILED

        if rollback_candidates:
            self._rollback_unshared_loads(queued, rollback_candidates)
        return queued

    def _rollback_unshared_loads(
        self, queued: list[DecodeRequest], rollback_candidates: list[Any]
    ) -> None:
        # Preserve every node along any surviving request's root path so
        # rolling back a failed sibling never removes a shared ancestor's H2D
        # copy out from under a surviving descendant request.
        surviving_nodes: set[Any] = set()
        tree_core = getattr(self.tree_cache, "tree_core", None)
        collect_path_fn = getattr(tree_core, "collect_path_info", None)
        for dr in queued:
            if dr.hicache_restore_lock is None:
                continue
            leaf_node = dr.hicache_restore_lock.node
            surviving_nodes.add(leaf_node)
            if callable(collect_path_fn):
                try:
                    for info in collect_path_fn([leaf_node])[0]:
                        surviving_nodes.add(info.node_id)
                except Exception:
                    pass
        nodes_to_rollback = [
            nid for nid in rollback_candidates if nid not in surviving_nodes
        ]
        if nodes_to_rollback and hasattr(self.tree_cache, "rollback_load_back"):
            self.tree_cache.rollback_load_back(
                nodes_to_rollback,
                quarantine_device_slots=False,
                remove_from_load_queue=True,
            )

    def _start_hicache_restores(
        self, queued: list[DecodeRequest], groups: list[Any]
    ) -> None:
        """Submit together and bind followers to every in-flight generation."""
        counter = self.tree_cache.cache_controller.layer_done_counter
        pending_nodes_snapshot = list(
            getattr(self.tree_cache, "_pending_load_back_nodes", ())
        )
        start_ok = 1
        consumer_index = -1
        load_gen = None
        try:
            consumer_index = self.tree_cache.ready_to_load_host_cache()
            if consumer_index >= 0 and hasattr(
                self.tree_cache, "latest_load_back_token"
            ):
                latest_idx, latest_gen = self.tree_cache.latest_load_back_token()
                if latest_idx == consumer_index:
                    load_gen = latest_gen
        except Exception as e:
            logger.warning("HiCache ready_to_load_host_cache failed: %s", e)
            start_ok = 0

        (agreed_start_ok,) = _all_reduce_min_ints([start_ok], groups)
        if agreed_start_ok == 0:
            if (
                start_ok == 1
                and consumer_index >= 0
                and hasattr(self.tree_cache, "abort_started_load_back")
            ):
                self.tree_cache.abort_started_load_back(
                    consumer_index, load_gen, pending_nodes_snapshot
                )
            for dr in queued:
                self._fail_hicache_restore(dr)
            return

        # Collect all active in-flight load-back tokens so L1 followers (and
        # requests sharing an earlier batch's DMA) wait on EVERY in-flight batch
        # rather than only the most recent counter slot.
        active_tokens: tuple[LoadBackToken, ...] = ()
        if hasattr(self.tree_cache, "active_load_back_tokens"):
            active_tokens = tuple(self.tree_cache.active_load_back_tokens())
        if consumer_index >= 0:
            batch_token = (consumer_index, load_gen)
            if batch_token not in active_tokens:
                active_tokens = (*active_tokens, batch_token)
        else:
            if active_tokens:
                consumer_index, load_gen = active_tokens[-1]
            else:
                consumer_index = counter.producer_index
                if hasattr(self.tree_cache, "latest_load_back_token"):
                    latest_idx, latest_gen = self.tree_cache.latest_load_back_token()
                    if latest_idx == consumer_index and latest_gen is not None:
                        load_gen = latest_gen
                if consumer_index >= 0:
                    active_tokens = ((consumer_index, load_gen),)

        new_results = {
            tok: _poll_load_back_event(self.tree_cache, *tok) for tok in active_tokens
        }
        for dr in queued:
            dr.hicache_load_consumer_index = consumer_index
            dr.hicache_load_gen = load_gen
            dr.hicache_load_tokens = active_tokens
            self._check_hicache_restore(dr, new_results)

    def _commit_hicache_local_restore_to_req(self, decode_req: DecodeRequest) -> None:
        prefix_match = decode_req.prefix_match
        if prefix_match is None or not prefix_match.needs_local_restore:
            return

        assert decode_req.hicache_restore_status == HiCacheRestoreResult.READY, (
            f"Cannot commit HiCache restore for rid={decode_req.req.rid} "
            f"with status={decode_req.hicache_restore_status}"
        )
        req = decode_req.req
        restore_lock = decode_req.hicache_restore_lock
        assert restore_lock is not None
        restored_indices = decode_req.hicache_restored_kv_indices
        assert (
            restored_indices is not None
            and len(restored_indices) == prefix_match.restore_token_count
        ), (
            f"HiCache restored index count mismatch for rid={req.rid}: "
            f"got {None if restored_indices is None else len(restored_indices)}, "
            f"expected {prefix_match.restore_token_count}"
        )

        # Verify single-writer-per-page invariant on CPU tensors (or under
        # SGLANG_DEBUG_MEMORY_POOL) so production CUDA commits never incur a
        # host-blocking GPU D2H stream sync.
        req_to_token = getattr(
            getattr(self.tree_cache, "req_to_token_pool", None), "req_to_token", None
        )
        req_pool_idx = getattr(getattr(req, "kv", None), "req_pool_idx", None)
        kv_allocated_len = getattr(getattr(req, "kv", None), "kv_allocated_len", 0)
        if (
            isinstance(req_to_token, torch.Tensor)
            and isinstance(req_pool_idx, int)
            and isinstance(kv_allocated_len, int)
            and kv_allocated_len > prefix_match.decode_prefix_len
            and (
                (
                    req_to_token.device.type == "cpu"
                    and restored_indices.device.type == "cpu"
                )
                or envs.SGLANG_DEBUG_MEMORY_POOL.get()
            )
        ):
            transfer_indices = req_to_token[
                req_pool_idx, prefix_match.decode_prefix_len : kv_allocated_len
            ]
            if transfer_indices.numel() > 0 and restored_indices.numel() > 0:
                overlap = torch.isin(
                    restored_indices.to(
                        device=transfer_indices.device, dtype=torch.int64
                    ),
                    transfer_indices.to(torch.int64),
                )
                assert not torch.any(overlap).item(), (
                    f"Single-writer-per-page violation for rid={req.rid}: "
                    "HiCache restored KV indices overlap with prefill transfer slots"
                )

        self.tree_cache.unlock(req.lock)

        self.tree_cache.req_to_token_pool.write(
            (
                decode_req.req.kv.req_pool_idx,
                slice(prefix_match.l1_prefix_len, prefix_match.decode_prefix_len),
            ),
            restored_indices,
        )
        req.prefix_len = prefix_match.decode_prefix_len
        req.last_node = restore_lock.node
        req.lock = restore_lock
        # Prevent abort cleanup from releasing the transferred lock.
        decode_req.hicache_restore_lock = None
