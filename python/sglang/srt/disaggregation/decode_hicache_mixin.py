"""HiCache integration mixins for the decode side of PD disaggregation"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_kv_source_selector import (
    DecodeKVSourceSelector,
    KVSourceLoadState,
    KVSourcePolicy,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    InitLoadBackParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.runtime_context import get_context, get_parallel

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)


@dataclass
class DecodePrefixMatch:
    prefix_indices: torch.Tensor
    l2_host_hit_length: int
    l3_storage_hit_length: int
    last_device_node: Any
    last_host_node: Any = None
    prefetch_registered: bool = False
    available_l2_host_hit_length: int = 0
    available_l3_storage_hit_length: int = 0

    def __post_init__(self) -> None:
        if self.available_l2_host_hit_length == 0 and self.l2_host_hit_length > 0:
            self.available_l2_host_hit_length = self.l2_host_hit_length
        if self.available_l3_storage_hit_length == 0 and self.l3_storage_hit_length > 0:
            self.available_l3_storage_hit_length = self.l3_storage_hit_length

    @property
    def l1_prefix_len(self) -> int:
        return len(self.prefix_indices)

    @property
    def decode_prefix_len(self) -> int:
        return self.l1_prefix_len + self.l2_host_hit_length + self.l3_storage_hit_length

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


def _get_kv_source_sync_groups(obj: Any) -> list[Any]:
    """Return deduplicated intra-stage CPU/Gloo process groups (TP/CP only).

    ``pp_group`` is intentionally excluded: pipeline stages run local admission
    in staggered stage order (Stage 0 completes admission before forwarding to
    Stage 1 in ``scheduler_pp_mixin.py``), so blocking on ``pp_group`` here
    would deadlock Stage 0.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return []

    tree_cache = getattr(obj, "tree_cache", None)
    cache_controller = (
        getattr(tree_cache, "cache_controller", None)
        if tree_cache is not None
        else None
    )

    candidates: list[Any] = [getattr(obj, "gloo_group", None)]
    if tree_cache is not None:
        candidates.extend(
            [
                getattr(tree_cache, "attn_cp_group", None),
                getattr(tree_cache, "attn_tp_group", None),
                getattr(tree_cache, "tp_group", None),
            ]
        )
    if cache_controller is not None:
        candidates.extend(
            [
                getattr(cache_controller, "attn_cp_group", None),
                getattr(cache_controller, "attn_tp_group", None),
                getattr(cache_controller, "tp_group", None),
            ]
        )

    groups: list[Any] = []
    seen_rank_sets: set[tuple[int, ...]] = set()
    for group in candidates:
        if group is None:
            continue
        try:
            if dist.get_world_size(group=group) <= 1:
                continue
            ranks = tuple(dist.get_process_group_ranks(group))
        except Exception:
            continue
        if ranks in seen_rank_sets:
            continue
        seen_rank_sets.add(ranks)
        groups.append(group)
    return groups


def _is_pp_multi_stage(obj: Any) -> bool:
    """Return True when decode runs with pipeline parallelism (``pp_size > 1``).

    Checks local attributes, ``pp_group`` world size, and published
    ``RuntimeContext`` parallel topology without failing when ``RuntimeContext``
    is unpublished (e.g. unit tests).
    """
    tree_cache = getattr(obj, "tree_cache", None)
    cache_controller = (
        getattr(tree_cache, "cache_controller", None)
        if tree_cache is not None
        else None
    )
    scheduler = getattr(obj, "scheduler", None)

    for owner in (obj, scheduler, tree_cache, cache_controller):
        if owner is None:
            continue
        pp_size = getattr(owner, "pp_size", None)
        if isinstance(pp_size, int) and not isinstance(pp_size, bool) and pp_size > 1:
            return True

    if dist.is_available() and dist.is_initialized():
        for owner in (obj, scheduler, tree_cache, cache_controller):
            if owner is None:
                continue
            pp_group = getattr(owner, "pp_group", None)
            if pp_group is None:
                continue
            try:
                if dist.get_world_size(group=pp_group) > 1:
                    return True
            except Exception:
                continue

    try:
        if get_context().is_config_namespace_published("parallel"):
            return int(get_parallel().pp_size) > 1
    except Exception:
        pass
    return False


def _all_reduce_min_tensor(obj: Any, tensor: torch.Tensor) -> torch.Tensor:
    for group in _get_kv_source_sync_groups(obj):
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return tensor


def _all_reduce_min_int(obj: Any, value: int) -> int:
    groups = _get_kv_source_sync_groups(obj)
    if not groups:
        return int(value)
    t = torch.tensor([int(value)], dtype=torch.int64)
    for group in groups:
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return int(t[0].item())


def _is_storage_restore_disabled(
    policy: KVSourcePolicy,
    restore_ratio: float,
    max_restore_pages: Optional[int],
) -> bool:
    if policy == KVSourcePolicy.DIRECT:
        return True
    if (
        isinstance(restore_ratio, (int, float))
        and math.isfinite(restore_ratio)
        and restore_ratio <= 0.0
    ):
        return True
    if max_restore_pages is not None and max_restore_pages <= 0:
        return True
    return False


class DecodeHiCachePreallocMixin:
    """HiCache hooks for ``DecodePreallocQueue``: issue prefetch + reserve tokens."""

    def _attach_kv_source_selector(self, transfer_queue: Any) -> DecodeKVSourceSelector:
        get_selector = getattr(transfer_queue, "_get_kv_source_selector", None)
        selector = get_selector() if callable(get_selector) else None
        if not isinstance(selector, DecodeKVSourceSelector):
            selector = DecodeKVSourceSelector()
        self._kv_source_selector = selector
        return selector

    def _get_kv_source_selector(self) -> DecodeKVSourceSelector:
        selector = getattr(self, "_kv_source_selector", None)
        if selector is None:
            selector = DecodeKVSourceSelector()
            try:
                self._kv_source_selector = selector
            except AttributeError:
                pass
        return selector

    def _is_storage_prefetch_rate_limited(self) -> bool:
        tree_cache = getattr(self, "tree_cache", None)
        if not bool(getattr(tree_cache, "enable_storage", False)):
            return False
        cache_controller = getattr(tree_cache, "cache_controller", None)
        if cache_controller is None or not hasattr(
            cache_controller, "prefetch_rate_limited"
        ):
            return False
        return bool(cache_controller.prefetch_rate_limited())

    def _begin_admission_batch_load(self) -> None:
        self._batch_admitted_restore_tokens = 0
        self._batch_admitted_direct_tokens = 0
        self._batch_admitted_direct_reqs = 0

    def _end_admission_batch_load(self) -> None:
        self._batch_admitted_restore_tokens = 0
        self._batch_admitted_direct_tokens = 0
        self._batch_admitted_direct_reqs = 0

    @contextlib.contextmanager
    def _track_admission_batch_load(self):
        self._begin_admission_batch_load()
        try:
            yield
        finally:
            self._end_admission_batch_load()

    def _note_batch_admitted_load(
        self, prefix_match: Optional[DecodePrefixMatch], fill_len: int
    ) -> None:
        """Record a request admitted in the current prealloc pass before queue transfer."""
        restore_tokens = (
            prefix_match.restore_token_count if prefix_match is not None else 0
        )
        promised = prefix_match.decode_prefix_len if prefix_match is not None else 0
        direct_tokens = max(0, int(fill_len) - promised)
        self._batch_admitted_restore_tokens = (
            getattr(self, "_batch_admitted_restore_tokens", 0) + restore_tokens
        )
        if direct_tokens > 0:
            self._batch_admitted_direct_tokens = (
                getattr(self, "_batch_admitted_direct_tokens", 0) + direct_tokens
            )
            self._batch_admitted_direct_reqs = (
                getattr(self, "_batch_admitted_direct_reqs", 0) + 1
            )

    def _collect_kv_source_load_state(self) -> KVSourceLoadState:
        pending_restore_tokens = int(
            getattr(self, "_batch_admitted_restore_tokens", 0) or 0
        )
        inflight_direct_tokens = int(
            getattr(self, "_batch_admitted_direct_tokens", 0) or 0
        )
        inflight_direct_reqs = int(getattr(self, "_batch_admitted_direct_reqs", 0) or 0)
        transfer_queue = getattr(self, "transfer_queue", None)
        if transfer_queue is not None and hasattr(transfer_queue, "queue"):
            for dr in transfer_queue.queue.items():
                pm = getattr(dr, "prefix_match", None)
                if pm is not None and getattr(dr, "hicache_restore_lock", None) is None:
                    pending_restore_tokens += pm.restore_token_count
                # Do not charge direct link backlog once kv_receiver has already
                # completed (request is only waiting on local HiCache restore).
                if getattr(dr, "direct_transfer_done", False):
                    continue
                req_obj = getattr(dr, "req", None)
                if req_obj is not None:
                    req_fill = len(getattr(req_obj, "origin_input_ids", ()))
                    promised = pm.decode_prefix_len if pm is not None else 0
                    direct_toks = max(0, req_fill - promised)
                    if direct_toks > 0:
                        inflight_direct_tokens += direct_toks
                        inflight_direct_reqs += 1

        tree_cache = getattr(self, "tree_cache", None)
        ongoing_prefetch = getattr(tree_cache, "ongoing_prefetch", None)
        ongoing_prefetch_count = (
            len(ongoing_prefetch) if ongoing_prefetch is not None else 0
        )
        ongoing_prefetch_tokens = 0
        if ongoing_prefetch:
            for op in ongoing_prefetch.values():
                pk = getattr(op, "prefetch_key", None)
                if pk is not None:
                    ongoing_prefetch_tokens += len(pk)

        l3_rate_limited = DecodeHiCachePreallocMixin._is_storage_prefetch_rate_limited(
            self
        )

        cache_controller = getattr(tree_cache, "cache_controller", None)
        has_free_load_back_slot = True
        if (
            tree_cache is not None
            and cache_controller is not None
            and hasattr(tree_cache, "has_free_load_back_slot")
            and hasattr(cache_controller, "ack_load_queue")
            and hasattr(cache_controller, "layer_done_counter")
        ):
            has_free_load_back_slot = bool(tree_cache.has_free_load_back_slot())

        return KVSourceLoadState(
            pending_restore_tokens=pending_restore_tokens,
            ongoing_prefetch_count=ongoing_prefetch_count,
            ongoing_prefetch_tokens=ongoing_prefetch_tokens,
            l3_rate_limited=l3_rate_limited,
            has_free_load_back_slot=has_free_load_back_slot,
            inflight_direct_tokens=inflight_direct_tokens,
            inflight_direct_reqs=inflight_direct_reqs,
        )

    def _sync_restore_span_across_ranks(
        self,
        *,
        l1_prefix_len: int,
        selected_l2: int,
        selected_l3: int,
        avail_l2: int,
        avail_l3: int,
        page_size: int,
        align_size: int,
        prefetch_threshold: int,
        load_back_threshold: int,
        enforce_prefetch_threshold: bool,
    ) -> tuple[int, int]:
        """Synchronize ``(selected_l2, selected_l3)`` across intra-stage TP/CP ranks via MIN."""
        groups = _get_kv_source_sync_groups(self)
        if not groups:
            return selected_l2, selected_l3

        # Reduce selected span and available L2/L3 bounds together in one collective.
        # -avail_l2 lets every rank detect whether avail_l2 differed across ranks
        # (in which case last_host_node sits at different offsets and L3 must be 0).
        span_tensor = torch.tensor(
            [
                int(selected_l2),
                int(selected_l3),
                int(avail_l2),
                int(avail_l3),
                -int(avail_l2),
            ],
            dtype=torch.int64,
        )
        for group in groups:
            dist.all_reduce(span_tensor, op=dist.ReduceOp.MIN, group=group)
        sync_l2 = int(span_tensor[0].item())
        sync_l3 = int(span_tensor[1].item())
        min_avail_l2 = int(span_tensor[2].item())
        min_avail_l3 = int(span_tensor[3].item())
        max_avail_l2 = -int(span_tensor[4].item())

        if sync_l2 < min_avail_l2 or min_avail_l2 != max_avail_l2:
            sync_l3 = 0
        return DecodeKVSourceSelector.clamp_restore_span(
            sync_l2 + sync_l3,
            l1_prefix_len=l1_prefix_len,
            avail_l2=min_avail_l2,
            avail_l3=min_avail_l3,
            max_total=sync_l2 + sync_l3,
            page_size=page_size,
            align_size=align_size,
            prefetch_threshold=prefetch_threshold,
            load_back_threshold=load_back_threshold,
            l3_allowed=(sync_l3 > 0),
            enforce_prefetch_threshold=enforce_prefetch_threshold,
        )

    def _select_decode_restore_span(
        self,
        req: Req,
        *,
        l1_prefix_len: int,
        l2_host_hit_length: int,
        l3_storage_hit_length: int,
        fill_len: Optional[int] = None,
        align_size: int = 1,
    ) -> tuple[int, int]:
        """Select the ``(l2, l3)`` prefix span to restore locally on decode.

        Tokens in ``[l1_prefix_len, l1_prefix_len + selected_l2 + selected_l3)``
        are restored from HiCache L2/L3; tokens in
        ``[decode_prefix_len, fill_len)`` are transferred directly from prefill.
        Never returns early before multi-rank synchronization so asymmetric
        local hits can never hang a peer rank in ``all_reduce``.
        """
        avail_l2 = max(0, int(l2_host_hit_length))
        avail_l3 = max(0, int(l3_storage_hit_length))

        policy = KVSourcePolicy.parse(
            envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.get()
        )
        restore_ratio = envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.get()
        max_restore_pages = envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.get()

        tree_cache = getattr(self, "tree_cache", None)
        page_size = max(1, int(getattr(tree_cache, "page_size", 1)))
        eff_align = max(1, int(align_size or page_size))
        prefetch_threshold = max(
            0, int(getattr(tree_cache, "prefetch_threshold", 0) or 0)
        )
        load_back_threshold = max(
            0, int(getattr(tree_cache, "load_back_threshold", 0) or 0)
        )

        pp_multi_stage = _is_pp_multi_stage(self)
        if pp_multi_stage:
            # Staggered PP admission cannot synchronize rank-local EWMA or L3
            # storage prefetches across stages without deadlocking Stage 0.
            # Fall back to deterministic L2-only full/threshold selection.
            avail_l3 = 0

        # Default FULL_STORAGE without ratio/page caps defers short L3 spans to
        # _start_hicache_prefetch (preserving existing storage-prefetch tests),
        # while always enforcing load_back_threshold and absolute alignment.
        default_full_storage = (
            policy == KVSourcePolicy.FULL_STORAGE
            and isinstance(restore_ratio, (int, float))
            and math.isfinite(restore_ratio)
            and restore_ratio >= 1.0
            and max_restore_pages is None
        )
        enforce_prefetch_threshold = not default_full_storage and not pp_multi_stage

        if (avail_l2 == 0 and avail_l3 == 0) or _is_storage_restore_disabled(
            policy, restore_ratio, max_restore_pages
        ):
            selected_l2, selected_l3 = 0, 0
        elif pp_multi_stage or default_full_storage:
            selected_l2, selected_l3 = DecodeKVSourceSelector.clamp_restore_span(
                avail_l2 + avail_l3,
                l1_prefix_len=l1_prefix_len,
                avail_l2=avail_l2,
                avail_l3=avail_l3,
                max_total=avail_l2 + avail_l3,
                page_size=page_size,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                l3_allowed=(avail_l3 > 0),
                enforce_prefetch_threshold=False,
            )
        else:
            load_state = DecodeHiCachePreallocMixin._collect_kv_source_load_state(self)
            selector = DecodeHiCachePreallocMixin._get_kv_source_selector(self)
            req_fill_len = (
                fill_len
                if fill_len is not None
                else len(getattr(req, "origin_input_ids", ()))
            )
            early_send = bool(envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get())
            decision = selector.select(
                l1_prefix_len=l1_prefix_len,
                l2_host_hit_length=avail_l2,
                l3_storage_hit_length=avail_l3,
                fill_len=req_fill_len,
                policy=policy,
                restore_ratio=restore_ratio,
                max_restore_pages=max_restore_pages,
                page_size=page_size,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                load=load_state,
                enable_early_send=early_send,
                enforce_prefetch_threshold=True,
            )
            selected_l2 = decision.selected_l2_tokens
            selected_l3 = decision.selected_l3_tokens

        return DecodeHiCachePreallocMixin._sync_restore_span_across_ranks(
            self,
            l1_prefix_len=l1_prefix_len,
            selected_l2=selected_l2,
            selected_l3=selected_l3,
            avail_l2=avail_l2,
            avail_l3=avail_l3,
            page_size=page_size,
            align_size=eff_align,
            prefetch_threshold=prefetch_threshold,
            load_back_threshold=load_back_threshold,
            enforce_prefetch_threshold=enforce_prefetch_threshold,
        )

    def _build_decode_prefix_match(
        self,
        req: Req,
        result: Any,
        *,
        max_prefix_len: Optional[int] = None,
        align_size: Optional[int] = None,
    ) -> DecodePrefixMatch:
        """Convert a ``match_kv_cache`` result into ``DecodePrefixMatch``.

        Performs collective preflight before querying L3 storage hit length so
        no rank can return early and hang a peer rank inside storage collectives.
        """
        prefix_indices = self.tree_cache.prefix_device_indices(req)
        l1_prefix_len = len(prefix_indices)
        avail_l2 = result.host_hit_length

        policy = KVSourcePolicy.parse(
            envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.get()
        )
        restore_ratio = envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.get()
        max_restore_pages = envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.get()
        storage_restore_disabled = _is_storage_restore_disabled(
            policy, restore_ratio, max_restore_pages
        )

        pp_multi_stage = _is_pp_multi_stage(self)

        # Preflight L3 query eligibility across all intra-stage ranks before
        # entering query_storage_hit_length (which performs internal collectives).
        # Under staggered PP (pp_size > 1), decode-side L3 storage prefetch is
        # disabled (want_l3_probe = 0) so stages never diverge or deadlock.
        last_host_node = None
        suffix_tokens = None
        last_hash = None
        prefix_keys = None
        want_l3_probe = 0
        if (
            not pp_multi_stage
            and not storage_restore_disabled
            and self.scheduler.enable_decode_hicache
            and bool(getattr(self.tree_cache, "enable_storage", False))
            and not DecodeHiCachePreallocMixin._is_storage_prefetch_rate_limited(self)
        ):
            last_host_node = result.last_host_node
            if self.tree_cache.is_backuped(last_host_node) or self.tree_cache.is_root(
                last_host_node
            ):
                matched_len = l1_prefix_len + avail_l2
                suffix_tokens = req.origin_input_ids[matched_len:max_prefix_len]
                page_size = max(1, int(getattr(self.tree_cache, "page_size", 1)))
                is_eagle = bool(
                    getattr(
                        getattr(self.tree_cache, "tree_core", None), "is_eagle", False
                    )
                )
                aligned_suffix_len = (
                    max(0, len(suffix_tokens) - int(is_eagle)) // page_size
                ) * page_size
                prefetch_threshold = max(
                    0, int(getattr(self.tree_cache, "prefetch_threshold", 0) or 0)
                )
                if aligned_suffix_len >= prefetch_threshold:
                    try:
                        last_hash = self.tree_cache.get_last_hash_value(last_host_node)
                        prefix_keys = (
                            self.tree_cache.get_prefix_hash_values(last_host_node)
                            if self.tree_cache.hicache_storage_pass_prefix_keys
                            else None
                        )
                        want_l3_probe = 1
                    except Exception as e:
                        logger.warning(
                            "HiCache L3 hit query prep failed for rid=%s: %s",
                            req.rid,
                            e,
                        )
                        want_l3_probe = 0

        want_l3_probe = _all_reduce_min_int(self, want_l3_probe)
        avail_l3 = 0
        if want_l3_probe == 1:
            try:
                req_kv_hints = getattr(req, "kv_hints", None)
                forwards_hints = getattr(
                    self.tree_cache, "forwards_kv_hint_actions", None
                )
                avail_l3 = self.tree_cache.query_storage_hit_length(
                    result.last_host_node,
                    suffix_tokens,
                    last_hash,
                    prefix_keys,
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    kv_hints=req_kv_hints,
                    # Only a namespaced binding reads the matched prefix.
                    matched_prefix_tokens=(
                        req.origin_input_ids[:matched_len]
                        if (req.extra_key is not None or req.cache_salt is not None)
                        and callable(forwards_hints)
                        and forwards_hints(req_kv_hints)
                        else None
                    ),
                )
            except Exception as e:
                logger.warning(
                    "HiCache L3 hit query failed for rid=%s: %s; treating as 0",
                    req.rid,
                    e,
                )
                avail_l3 = 0

        eff_align = (
            align_size
            if align_size is not None
            else max(1, int(getattr(self.tree_cache, "page_size", 1)))
        )
        fill_len = len(req.origin_input_ids)
        select_fn = getattr(self, "_select_decode_restore_span", None)
        if select_fn is not None:
            selected_l2, selected_l3 = select_fn(
                req,
                l1_prefix_len=l1_prefix_len,
                l2_host_hit_length=avail_l2,
                l3_storage_hit_length=avail_l3,
                fill_len=fill_len,
                align_size=eff_align,
            )
        else:
            selected_l2, selected_l3 = (
                DecodeHiCachePreallocMixin._select_decode_restore_span(
                    self,
                    req,
                    l1_prefix_len=l1_prefix_len,
                    l2_host_hit_length=avail_l2,
                    l3_storage_hit_length=avail_l3,
                    fill_len=fill_len,
                    align_size=eff_align,
                )
            )

        return DecodePrefixMatch(
            prefix_indices=prefix_indices,
            l2_host_hit_length=selected_l2,
            l3_storage_hit_length=selected_l3,
            last_device_node=result.last_device_node,
            last_host_node=(result.last_host_node if selected_l3 > 0 else None),
            available_l2_host_hit_length=avail_l2,
            available_l3_storage_hit_length=avail_l3,
        )

    def _start_hicache_prefetch(
        self, req: Req, prefix_match: Optional[DecodePrefixMatch]
    ) -> None:
        """Issue L3 storage prefetch after admission succeeds.

        Establishes collective preflight consensus BEFORE enqueuing any L3
        prefetch operation so a rank that is rate-limited or has a stale anchor
        never causes peer ranks to enqueue orphaned background prefetch work.
        When L3 falls back to 0, also clears any remaining L2 span below
        ``load_back_threshold``.
        """
        load_back_threshold = max(
            0, int(getattr(self.tree_cache, "load_back_threshold", 0) or 0)
        )
        can_prefetch = 0
        matched_len = 0
        last_hash = None
        prefix_keys = None
        storage_hit_end = 0

        if (
            not _is_pp_multi_stage(self)
            and prefix_match is not None
            and prefix_match.l3_storage_hit_length > 0
            and prefix_match.last_host_node is not None
        ):
            if (
                prefix_match.l2_host_hit_length
                < prefix_match.available_l2_host_hit_length
            ):
                # L3 prefetch anchors at last_host_node (l1 + available_l2); never
                # issue L3 prefetch when only a partial L2 span was selected.
                prefix_match.l3_storage_hit_length = 0
                prefix_match.prefetch_registered = False
            elif bool(
                getattr(self.tree_cache, "enable_storage", True)
            ) and not DecodeHiCachePreallocMixin._is_storage_prefetch_rate_limited(
                self
            ):
                try:
                    matched_len = (
                        prefix_match.l1_prefix_len + prefix_match.l2_host_hit_length
                    )
                    last_hash = self.tree_cache.get_last_hash_value(
                        prefix_match.last_host_node
                    )
                    prefix_keys = (
                        self.tree_cache.get_prefix_hash_values(
                            prefix_match.last_host_node
                        )
                        if self.tree_cache.hicache_storage_pass_prefix_keys
                        else None
                    )
                    storage_hit_end = matched_len + prefix_match.l3_storage_hit_length
                    can_prefetch = 1
                except Exception as e:
                    logger.warning(
                        "HiCache L3 prefetch failed for rid=%s: %s; falling back to L2-only LoadingBack",
                        req.rid,
                        e,
                    )
                    prefix_match.l3_storage_hit_length = 0
                    prefix_match.prefetch_registered = False
                    can_prefetch = 0

        # Collective preflight BEFORE enqueuing on any rank's background worker.
        can_prefetch = _all_reduce_min_int(self, can_prefetch)
        if can_prefetch == 0:
            if prefix_match is not None:
                prefix_match.l3_storage_hit_length = 0
                prefix_match.prefetch_registered = False
                if 0 < prefix_match.l2_host_hit_length < load_back_threshold:
                    prefix_match.l2_host_hit_length = 0
            return

        # All ranks agreed to submit L3 prefetch with the same storage_hit_end.
        accepted = 0
        try:
            ticketed = self.tree_cache.prefetch_from_storage(
                req.cache_request_handle,
                prefix_match.last_host_node,
                req.origin_input_ids[matched_len:],
                last_hash,
                prefix_keys,
                matched_prefix_tokens=req.origin_input_ids[:matched_len],
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
                storage_hit_end=storage_hit_end,
                kv_hints=getattr(req, "kv_hints", None),
                request_cache_salt=getattr(req, "_user_cache_salt", msgspec.UNSET),
            )
            prefix_match.prefetch_registered = self.tree_cache.has_ongoing_prefetch(
                req.cache_request_handle
            )
            if prefix_match.prefetch_registered or ticketed:
                accepted = 1
            else:
                prefix_match.l3_storage_hit_length = 0
        except Exception as e:
            logger.warning(
                "HiCache L3 prefetch failed for rid=%s: %s; falling back to L2-only LoadingBack",
                req.rid,
                e,
            )
            prefix_match.l3_storage_hit_length = 0
            prefix_match.prefetch_registered = False
            accepted = 0

        groups = _get_kv_source_sync_groups(self)
        if groups:
            state = torch.tensor(
                [accepted, -int(bool(prefix_match.prefetch_registered))],
                dtype=torch.int64,
            )
            for group in groups:
                dist.all_reduce(state, op=dist.ReduceOp.MIN, group=group)
            agreed_accepted = int(state[0].item())
            any_registered = -int(state[1].item())
            if agreed_accepted == 0:
                if any_registered and hasattr(self.tree_cache, "finish"):
                    # Call finish symmetrically across all ranks to preserve @rank_consensus.
                    self.tree_cache.finish(
                        req.cache_request_handle, CacheRequestOutcome.ABORT
                    )
                prefix_match.l3_storage_hit_length = 0
                prefix_match.prefetch_registered = False

        if (
            prefix_match.l3_storage_hit_length == 0
            and 0 < prefix_match.l2_host_hit_length < load_back_threshold
        ):
            prefix_match.l2_host_hit_length = 0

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

    def __init__(self, decode_req: DecodeRequest):
        self.decode_req = decode_req

    def poll(self) -> KVPoll:
        poll = self.decode_req.kv_receiver.poll()
        if poll == KVPoll.Transferring:
            if (
                getattr(self.decode_req, "direct_transfer_active_start_time", None)
                is None
            ):
                try:
                    self.decode_req.direct_transfer_active_start_time = time.monotonic()
                except AttributeError:
                    pass
        elif poll == KVPoll.Success:
            if getattr(self.decode_req, "direct_transfer_done_time", None) is None:
                try:
                    self.decode_req.direct_transfer_done_time = time.monotonic()
                except AttributeError:
                    pass
            if not getattr(self.decode_req, "direct_transfer_done", False):
                try:
                    self.decode_req.direct_transfer_done = True
                except AttributeError:
                    pass
            restore_status = self.decode_req.hicache_restore_status
            if restore_status == HiCacheRestoreResult.PENDING:
                return KVPoll.Transferring
            if restore_status == HiCacheRestoreResult.FAILED:
                return KVPoll.Failed
        return poll


class DecodeHiCacheTransferMixin:
    """HiCache hooks for ``DecodeTransferQueue``: drive restore state machine."""

    def _attach_kv_source_selector(self, transfer_queue: Any) -> DecodeKVSourceSelector:
        get_selector = getattr(transfer_queue, "_get_kv_source_selector", None)
        selector = get_selector() if callable(get_selector) else None
        if not isinstance(selector, DecodeKVSourceSelector):
            selector = DecodeKVSourceSelector()
        self._kv_source_selector = selector
        return selector

    def _get_kv_source_selector(self) -> DecodeKVSourceSelector:
        selector = getattr(self, "_kv_source_selector", None)
        if selector is None:
            selector = DecodeKVSourceSelector()
            try:
                self._kv_source_selector = selector
            except AttributeError:
                pass
        return selector

    def _observe_hicache_restore_done(self, dr: DecodeRequest) -> None:
        start_time = getattr(dr, "hicache_restore_start_time", None)
        pm = getattr(dr, "prefix_match", None)
        if start_time is None or pm is None or not pm.needs_local_restore:
            return
        duration_s = time.monotonic() - start_time
        dr.hicache_restore_start_time = None
        selector = getattr(self, "_kv_source_selector", None)
        if selector is not None:
            selector.observe_storage_restore(
                pm.l2_host_hit_length, pm.l3_storage_hit_length, duration_s
            )

    def _observe_direct_transfer_done(self, dr: DecodeRequest, fill_len: int) -> None:
        pm = getattr(dr, "prefix_match", None)
        promised = pm.decode_prefix_len if pm is not None else 0
        direct_tokens = max(0, fill_len - promised)

        # Snapshot and clear timestamps regardless of whether this sample is usable.
        active_start = getattr(dr, "direct_transfer_active_start_time", None)
        done_time = getattr(dr, "direct_transfer_done_time", None)
        for attr in (
            "direct_transfer_active_start_time",
            "direct_transfer_start_time",
            "direct_transfer_done_time",
        ):
            if hasattr(dr, attr):
                try:
                    setattr(dr, attr, None)
                except AttributeError:
                    pass

        if direct_tokens <= 0:
            return
        selector = getattr(self, "_kv_source_selector", None)
        if selector is None:
            return

        duration_s: Optional[float] = None
        kv_receiver = getattr(dr, "kv_receiver", None)
        if kv_receiver is not None:
            pop_metric = getattr(kv_receiver, "pop_transfer_metric", None)
            if callable(pop_metric):
                metric = pop_metric()
                if (
                    isinstance(metric, (int, float))
                    and not isinstance(metric, bool)
                    and math.isfinite(metric)
                    and metric > 0.0
                ):
                    duration_s = float(metric)
            if duration_s is None:
                lat = getattr(kv_receiver, "transfer_latency_s", None)
                if (
                    isinstance(lat, (int, float))
                    and not isinstance(lat, bool)
                    and math.isfinite(lat)
                    and lat > 0.0
                ):
                    duration_s = float(lat)

        # Only fall back to wall-clock timing when KVPoll.Transferring was actually
        # observed. Dropping samples that jump directly WaitingForInput -> Success
        # avoids poisoning the direct-link EWMA with prefill queue/compute wait.
        if duration_s is None and active_start is not None:
            end_time = done_time if done_time is not None else time.monotonic()
            duration_s = end_time - active_start

        if duration_s is not None:
            selector.observe_direct_transfer(direct_tokens, duration_s)

    def _clean_hicache_prefetch_resources(self, decode_req: DecodeRequest) -> None:
        if (
            decode_req.prefix_match is not None
            and decode_req.prefix_match.prefetch_registered
        ):
            self.tree_cache.finish(
                decode_req.req.cache_request_handle, CacheRequestOutcome.ABORT
            )
        self.tree_cache.unlock(decode_req.hicache_restore_lock)
        decode_req.hicache_restore_lock = None

    def _try_hicache_queue_load_back(self, dr: DecodeRequest) -> bool:
        """Prepare the promised prefix and hold its lock until commit/abort.

        On success, ``dr.hicache_restore_lock`` and ``hicache_restored_kv_indices``
        are populated; the lock is held until commit/abort. Device-visible indices
        can still have DMA in flight, so readiness is decided by the load-back
        event even when this request queues no copy.
        """
        pm = dr.prefix_match
        if getattr(dr, "hicache_restore_start_time", None) is None:
            try:
                dr.hicache_restore_start_time = time.monotonic()
            except AttributeError:
                pass

        # Wait for L3 -> L2 prefetch to drain (skip when no L3 hit).
        if pm.l3_storage_hit_length > 0:
            if not self.tree_cache.check_prefetch_progress(dr.req.cache_request_handle):
                return False

        # The transfer suffix is already allocated: rematch only promised tokens,
        # without overwriting the request's preallocation state or lock receipt.
        rematch_token_len = pm.decode_prefix_len + _bigram_boundary_tokens(
            self.tree_cache
        )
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
        owned_node = dr.req.last_node
        load_back_refusals = dr.req.load_back_refusals
        try:
            dr.req.last_node = rematch.last_device_node
            load_back = self.tree_cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=rematch.best_match_node,
                    host_hit_length=rematch.host_hit_length,
                    req=dr.req,
                    ignore_threshold=True,
                )
            )
        finally:
            dr.req.last_node = owned_node
        if load_back is None and dr.req.load_back_refusals == load_back_refusals:
            # A deferred load did not refuse admission; retry next tick.
            return False
        # Consume the L3 span only once load-back is queued, not on deferred retries.
        if load_back is not None and pm.l3_storage_hit_length > 0:
            dr.req.storage_hit_length, dr.req.storage_hit_start = (
                self.tree_cache.pop_prefetch_loaded_span(dr.req.cache_request_handle)
            )
        loaded_len, restored_node = load_back or (0, None)
        # Failback: total coverage < required prefix means device alloc likely failed.
        if (
            load_back is None
            or rematch.device_prefix_len + loaded_len < pm.decode_prefix_len
        ):
            logger.warning(
                "HiCache load_back failed for rid=%s: device_indices=%d, "
                "new_indices=%d, expected decode_prefix_len=%d (l1=%d, l2=%d, l3=%d)",
                dr.req.rid,
                rematch.device_prefix_len,
                loaded_len,
                pm.decode_prefix_len,
                pm.l1_prefix_len,
                pm.l2_host_hit_length,
                pm.l3_storage_hit_length,
            )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False

        # The load published its span: the restored path holds the whole prefix.
        dr.req.host_loaded_length = max(
            0, pm.decode_prefix_len - rematch.device_prefix_len
        )
        dr.hicache_restored_kv_indices = self.tree_cache.path_device_indices(
            restored_node
        )[pm.l1_prefix_len : pm.decode_prefix_len]
        dr.hicache_restore_lock = self.tree_cache.lock(restored_node)

        return True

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

        # Poll each local event once; transfer polling synchronizes request readiness.
        done = {
            index: self.tree_cache.is_load_back_event_done(index)
            for index in sorted({dr.hicache_load_consumer_index for dr in active})
            if index >= 0
        }
        for dr in active:
            if done.get(dr.hicache_load_consumer_index, False):
                dr.hicache_restore_status = HiCacheRestoreResult.READY
                DecodeHiCacheTransferMixin._observe_hicache_restore_done(self, dr)

        # Phase B: queue new load_back ops if the next slot is free on every rank.
        if not self.tree_cache.has_free_load_back_slot():
            return
        queued = [
            dr
            for dr in active
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
            and dr.hicache_load_consumer_index < 0
            and (
                dr.prefix_match is None
                or not dr.prefix_match.needs_local_restore
                or self._try_hicache_queue_load_back(dr)
            )
        ]
        if not queued:
            return

        counter = self.tree_cache.cache_controller.layer_done_counter
        consumer_index = self.tree_cache.ready_to_load_host_cache()
        if consumer_index < 0:
            # No new copy: earlier copies on the load stream still protect L1 hits.
            consumer_index = counter.producer_index
        ready = self.tree_cache.is_load_back_event_done(consumer_index)
        for dr in queued:
            dr.hicache_load_consumer_index = consumer_index
            if ready:
                dr.hicache_restore_status = HiCacheRestoreResult.READY
                DecodeHiCacheTransferMixin._observe_hicache_restore_done(self, dr)

    def _commit_hicache_local_restore_to_req(self, decode_req: DecodeRequest) -> None:
        prefix_match = decode_req.prefix_match
        if prefix_match is None or not prefix_match.needs_local_restore:
            return

        req = decode_req.req
        restore_lock = decode_req.hicache_restore_lock
        assert restore_lock is not None
        self.tree_cache.unlock(req.lock)

        self.tree_cache.req_to_token_pool.write(
            (
                decode_req.req.kv.req_pool_idx,
                slice(prefix_match.l1_prefix_len, prefix_match.decode_prefix_len),
            ),
            decode_req.hicache_restored_kv_indices,
        )
        req.prefix_len = prefix_match.decode_prefix_len
        req.last_node = restore_lock.node
        req.lock = restore_lock
        # Prevent abort cleanup from releasing the transferred lock.
        decode_req.hicache_restore_lock = None
