"""Exact SWA recompute for DeepSeek V4 prefix hits.

A V4 prefix hit needs two things: the compressed KV (c4 / c128 / indexer keys,
the FULL pool) of the whole prefix, and the raw SWA KV of its last window.  The
tree keeps the two apart, so a hit whose SWA window was evicted (or never
fetched, e.g. a partial L3 prefetch) is only reusable up to the deepest point
that still has a live window.

Layer l's row i reads rows [i - W + 1, i] of layer l - 1 through SWA and only
compressed KV otherwise, so starting the forward at S with every SWA read
floored at S leaves rows >= S + W * l exact at layer l.  A FULL hit P is
therefore reused exactly by extending from S = P - R, where R covers the whole
stack (and a republishable window, below):

* the request takes [0, S) from the tree and extends [S, len),
* the compressed pages of [S, P) are copied from the tree into the request's
  own slots before the forward, and the compressors skip those rows,
* every row's SWA window is floored at S,
* before the first insert, the request frees the SWA slots of the rows that
  are not exact yet, so the insert republishes only exact SWA for [.., P) and
  later hits at P need no recompute.

Modes: ``disabled`` leaves the original path untouched, ``exact`` rebuilds
the full dependency cone, and ``bounded`` replays only the last 128 cached
rows on top of a privately copied page and accepts the truncation error.
Scope: TP or replicated interleave CP (no DP attention / PP), paged SWA (no
unified_kv / request window), no encoder or decoder SWA bounded replay.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

MODE_DISABLED = "disabled"
MODE_EXACT = "exact"
MODE_BOUNDED = "bounded"
_VALID_MODES = (MODE_DISABLED, MODE_EXACT, MODE_BOUNDED)
# C replays only this many cached rows, regardless of the exact-mode cone.
BOUNDED_REPLAY_TOKENS = 128
# Namespace tag for bounded FULL-only publication. Approximate bounded KV must
# never be reused by exact/disabled or old bounded-no-publish requests sharing
# the same HiCache storage.
_BOUNDED_PUBLISH_NAMESPACE_TAG = "\x1fdsv4_swa_recompute_bounded_full_only"
_DECOUPLED_NAMESPACE_TAG = "\x1fdsv4_swa_recompute_bounded_decoupled"


def resolve_mode() -> str:
    """Resolve the unique authoritative mode.

    An explicitly set MODE wins; otherwise the legacy boolean maps true ->
    exact and unset -> disabled. Invalid explicit values fail loudly instead
    of falling back through EnvStr's default warning path.
    """
    mode_env = envs.SGLANG_DSV4_SWA_RECOMPUTE_MODE
    if mode_env.is_set():
        raw = mode_env.get()
        mode = raw.strip().lower()
        if mode not in _VALID_MODES:
            raise ValueError(
                "SGLANG_DSV4_SWA_RECOMPUTE_MODE must be one of "
                f"{_VALID_MODES}, got {raw!r}"
            )
        return mode
    return MODE_EXACT if envs.SGLANG_DSV4_SWA_RECOMPUTE.get() else MODE_DISABLED


def replay_geometry(
    *,
    window: int,
    num_layers: int,
    page_size: int,
    retain_window: int,
    draft_reads_swa: bool,
) -> tuple[int, int]:
    """Return ``(replay_len, exact_offset)``.

    Rows >= S + exact_offset hold exact data in their SWA slots (target SWA KV,
    compressor state rows and, with a draft, the draft's commit KV, which is a
    per-row projection of the target's last hidden state).  replay_len leaves a
    page-aligned ``retain_window`` of such rows below P and keeps every output
    row >= P exact.
    """
    kv_cone = window * (num_layers - 1)
    out_cone = window * num_layers
    exact_offset = ceil_align(out_cone if draft_reads_swa else kv_cone, page_size)
    publish = ceil_align(max(retain_window, page_size), page_size)
    replay_len = max(ceil_align(out_cone, page_size), exact_offset + publish)
    return replay_len, exact_offset


@dataclasses.dataclass(frozen=True)
class SwaRecomputeConfig:
    replay_len: int
    exact_offset: int
    min_gain: int
    page_size: int
    mode: str = MODE_EXACT
    # Cached rows [P - alloc_len, P) that belong to the request's private page
    # span. Exact mode copies and recomputes the same rows.
    alloc_len: Optional[int] = None
    # Bounded only: at normal finish publish complete newly computed FULL pages
    # beyond P (compressed KV + indexer keys) without publishing private SWA.
    publish_bounded_full: bool = False
    # Publish FULL only for every request, including cold misses. Requests own
    # SWA privately and rebuild it with bounded replay on a later cache hit.
    decouple: bool = False
    pd_min_suffix: int = 0

    def allows_transfer(self, req: Req, end: int) -> bool:
        # The sender rounds the trailing SWA window down to a page. Keep
        # that entire window beyond the partially populated replay page.
        return not self.pd_min_suffix or (
            getattr(req, "pd_private_decode", False)
            and not req.pending_bootstrap
            and not req.disagg_decode_prefix_len
            and len(req.origin_input_ids) - end >= self.pd_min_suffix
        )

    @property
    def allocation_len(self) -> int:
        return self.replay_len if self.alloc_len is None else self.alloc_len

    @property
    def is_bounded(self) -> bool:
        return self.mode == MODE_BOUNDED


def build_config(
    *,
    mode: str,
    sliding_window_size: int,
    num_layers: int,
    page_size: int,
    retain_window: int,
    draft_reads_swa: bool,
    min_gain: Optional[int],
    publish_bounded_full: bool = False,
    decouple: bool = False,
) -> SwaRecomputeConfig:
    if mode not in _VALID_MODES or mode == MODE_DISABLED:
        raise ValueError(f"invalid enabled recompute mode {mode!r}")
    if publish_bounded_full and mode != MODE_BOUNDED:
        raise ValueError("bounded FULL-only publication requires mode=bounded")
    if decouple and mode != MODE_BOUNDED:
        raise ValueError("bounded SWA decoupling requires mode=bounded")
    publish_bounded_full = publish_bounded_full or decouple
    if mode == MODE_BOUNDED:
        replay_len = BOUNDED_REPLAY_TOKENS
        if page_size % BOUNDED_REPLAY_TOKENS != 0:
            raise ValueError(
                "bounded SWA recompute requires a FULL page aligned to "
                f"{BOUNDED_REPLAY_TOKENS} tokens, got page={page_size}"
            )
        exact_offset = 0
        alloc_len = ceil_align(replay_len, page_size)
    else:
        replay_len, exact_offset = replay_geometry(
            window=sliding_window_size,
            num_layers=num_layers,
            page_size=page_size,
            retain_window=retain_window,
            draft_reads_swa=draft_reads_swa,
        )
        alloc_len = replay_len
    effective_min_gain = (
        page_size if min_gain is None else max(int(min_gain), page_size)
    )
    return SwaRecomputeConfig(
        replay_len=replay_len,
        exact_offset=exact_offset,
        min_gain=effective_min_gain,
        page_size=page_size,
        mode=mode,
        alloc_len=alloc_len,
        publish_bounded_full=publish_bounded_full,
        decouple=decouple,
    )


@dataclasses.dataclass(slots=True)
class SwaRecomputePlan:
    start: int  # S, the request's prefix_len / forward compute start
    end: int  # P, the FULL hit the compressed pages are copied up to
    node: int  # NodeId at or below P, the request's locked last_node
    # FULL of the path to `node` is partly host-only: admission loads it (FULL
    # only, see UnifiedRadixCache.load_back_full_only) before committing.
    needs_load: bool = False
    copied: bool = False  # page copies handed to a forward
    swa_trimmed: bool = False  # non-exact SWA rows freed before the first insert
    mode: str = MODE_EXACT
    # Aligned physical allocation/copy start A. Exact mode has A == start;
    # bounded mode may start earlier to cover the whole last FULL page.
    alloc_start: Optional[int] = None
    baseline: int = 0  # Q, the SWA-valid hit before planning
    full_source: str = ""  # "device_full" or "host_full"
    actual_replay_rows: int = 0
    copied_pages: int = 0
    fallback_reason: Optional[str] = None
    # Bounded FULL-only publication: set only after actual allocation
    # committed the request to private KV; never set on rejected plans.
    full_publish_ready: bool = False
    full_published: bool = False

    @property
    def is_bounded(self) -> bool:
        return self.mode == MODE_BOUNDED

    def alloc_from(self) -> int:
        return self.start if self.alloc_start is None else self.alloc_start

    def exact_from(self, cfg: SwaRecomputeConfig) -> int:
        assert not self.is_bounded, "bounded replay has no exact publish tail"
        return self.start + cfg.exact_offset


def get_config(tree_cache) -> Optional[SwaRecomputeConfig]:
    return getattr(tree_cache, "swa_recompute_config", None)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def maybe_enable(
    *,
    tree_cache,
    token_to_kv_pool,
    model_config,
    sliding_window_size: Optional[int],
    retain_window: Optional[int],
    page_size: int,
    chunked_prefill_size: Optional[int],
    draft_reads_swa: bool,
    prefill_aware_swa: bool,
) -> Optional[SwaRecomputeConfig]:
    mode = resolve_mode()
    decouple = envs.SGLANG_DSV4_SWA_RECOMPUTE_BOUNDED_DECOUPLE.get()
    if decouple and mode != MODE_BOUNDED:
        raise ValueError(
            "SGLANG_DSV4_SWA_RECOMPUTE_BOUNDED_DECOUPLE requires "
            "SGLANG_DSV4_SWA_RECOMPUTE_MODE=bounded"
        )
    if mode == MODE_DISABLED:
        logger.info(
            "DSV4 SWA recompute off: mode=%s page=%d draft=%s",
            mode,
            page_size,
            draft_reads_swa,
        )
        return None

    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_memory,
        get_parallel,
        get_schedule,
    )

    def refuse(reason: str):
        raise ValueError(f"SGLANG_DSV4_SWA_RECOMPUTE_MODE: {reason}")

    disagg = get_disagg()
    disagg_mode = disagg.disaggregation_mode
    if disagg_mode == "decode":
        logger.info("DSV4 SWA recompute is a prefill feature; off on PD decode.")
        return None
    bounded_pd = mode == MODE_BOUNDED and disagg_mode == "prefill"
    if bounded_pd and disagg.disaggregation_transfer_backend != "mooncake":
        refuse("bounded PD requires Mooncake; use exact for PD otherwise")
    if not isinstance(tree_cache, UnifiedRadixCache) or tree_cache.disable:
        refuse("requires the unified radix cache with prefix caching enabled")
    if not tree_cache.is_swa_enabled or tree_cache.is_mamba_enabled:
        refuse("requires an SWA (non-mamba) unified radix cache")
    if not isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool):
        refuse(f"requires DeepSeek V4, got pool {type(token_to_kv_pool).__name__}")
    if getattr(token_to_kv_pool, "_unified_kv", False):
        refuse("unified_kv keeps SWA in a per-request ring; not supported")
    if token_to_kv_pool.request_window is not None:
        refuse("the V4.1 request window is not supported")
    if getattr(tree_cache.token_to_kv_pool_allocator, "_swa_req_ring", False):
        refuse("a per-request SWA ring is not supported")
    if sliding_window_size is None or page_size <= 1:
        refuse("requires a sliding window and a paged KV cache")

    parallel = get_parallel()
    cp = parallel.attn_cp_size
    # Interleave gathers KV and compressor rows into global token order on
    # every rank. Only queries are sliced; never shard the replay write mask.
    if cp > 1 and not (
        parallel.enable_prefill_cp
        and parallel.cp_strategy == "interleave"
        and cp == parallel.tp_size
        and cp in (2, 4, 8)
        and not parallel.enable_kv_cache_sharding
        and page_size % cp == 0
    ):
        refuse("requires interleave CP=TP (2/4/8) with replicated KV")
    if getattr(parallel, "attn_dp_size", 1) > 1:
        refuse("DP attention is not supported")
    if parallel.pp_size > 1:
        refuse("pipeline parallel is not supported")
    if parallel.dcp_enabled:
        refuse("decode context parallel is not supported")

    features = get_exec().features
    if features.enable_encoder_swa_bounded_replay:
        refuse("encoder SWA bounded replay is not supported")
    if features.enable_decoder_swa_bounded_replay:
        refuse("decoder SWA bounded replay is not supported")
    if get_exec().overlap.enable_two_batch_overlap:
        refuse("two-batch overlap is not supported")
    if get_exec().graph.cuda_graph_config.prefill.backend != Backend.DISABLED:
        refuse(
            "prefill cuda graph is not supported (--cuda-graph-backend-prefill disabled)"
        )
    if get_schedule().enable_mixed_chunk:
        refuse("mixed chunk is not supported")
    if get_memory().enable_hisparse:
        refuse("HiSparse is not supported")
    if prefill_aware_swa:
        refuse("prefill-aware SWA is not supported")

    num_layers = int(model_config.num_hidden_layers)
    min_gain = envs.SGLANG_DSV4_SWA_RECOMPUTE_MIN_GAIN.get()
    publish_bounded_full = envs.SGLANG_DSV4_SWA_RECOMPUTE_BOUNDED_PUBLISH_FULL.get()
    cfg: Optional[SwaRecomputeConfig] = None
    try:
        cfg = build_config(
            mode=mode,
            sliding_window_size=sliding_window_size,
            num_layers=num_layers,
            page_size=page_size,
            retain_window=retain_window or sliding_window_size,
            draft_reads_swa=draft_reads_swa,
            min_gain=min_gain,
            publish_bounded_full=publish_bounded_full,
            decouple=decouple,
        )
    except ValueError as exc:
        refuse(str(exc))
    assert cfg is not None
    if bounded_pd:
        cfg = dataclasses.replace(
            cfg, pd_min_suffix=max(page_size, sliding_window_size, retain_window or 0)
        )
    if chunked_prefill_size is not None and 0 < chunked_prefill_size < (
        cfg.replay_len + page_size
    ):
        refuse(
            f"chunked_prefill_size={chunked_prefill_size} cannot hold the "
            f"{cfg.replay_len}-token replay plus a page"
        )
    tree_cache.swa_recompute_config = cfg
    logger.info(
        "DSV4 SWA recompute on: mode=%s window=%d layers=%d page=%d retain=%s "
        "draft=%s -> replay_len=%d alloc_len=%d exact_offset=%d min_gain=%d "
        "publish_bounded_full=%s decouple=%s",
        cfg.mode,
        sliding_window_size,
        num_layers,
        page_size,
        retain_window,
        draft_reads_swa,
        cfg.replay_len,
        cfg.allocation_len,
        cfg.exact_offset,
        cfg.min_gain,
        cfg.publish_bounded_full,
        cfg.decouple,
    )
    return cfg


def namespace_cache_salt(cache_salt: Optional[str], *, decouple: bool = False) -> str:
    """Deterministic cache namespace for bounded FULL-only publication."""
    salt = cache_salt or ""
    tag = _DECOUPLED_NAMESPACE_TAG if decouple else _BOUNDED_PUBLISH_NAMESPACE_TAG
    if salt.endswith(tag):
        return salt
    return salt + tag


def effective_request_cache_salt(
    cache_salt: Optional[str], tree_cache
) -> Optional[str]:
    """Namespace a request's cache salt when FULL-only publication is enabled."""
    cfg = get_config(tree_cache)
    if cfg is None or not cfg.publish_bounded_full:
        return cache_salt
    return namespace_cache_salt(cache_salt, decouple=cfg.decouple)


def apply_request_namespace(req: Req, tree_cache) -> None:
    """Apply the FULL-only publication namespace to a request before prefetch."""
    req.cache_salt = effective_request_cache_salt(req.cache_salt, tree_cache)


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def maybe_plan(req: Req, tree_cache) -> bool:
    """Right after ``req.init_next_round_input(tree_cache)`` at admission: move
    the request's prefix down to S when the FULL hit beats its SWA-valid hit by
    at least ``min_gain``.  Rewrites only the match observations; admission
    then pins ``req.last_node`` (the node at P) like any other hit."""
    req.swa_recompute = None
    cfg = get_config(tree_cache)
    if cfg is None or not _plannable(req):
        return False

    from sglang.srt.mem_cache.common import _req_radix_key

    token_ids = req.full_untruncated_fill_ids
    key_limit = req._compute_max_prefix_len(len(token_ids))
    key = _req_radix_key(tree_cache, req, token_ids, key_limit)
    device_len, device_node, _ = tree_cache.tree_core.match_full_device_prefix(key)
    baseline = req.prefix_len + req.host_hit_length

    candidates = []
    full_hit = getattr(req, "swa_recompute_full_hit", None)
    if (
        full_hit is not None
        and full_hit[1] is not None
        and not getattr(req, "swa_recompute_no_load", False)
        and _can_load(tree_cache)
    ):
        # The match walks host-backed FULL too and splits at its end.
        full_len, full_node = full_hit
        if full_len > device_len:
            candidates.append((full_len, full_node, True, "host_full"))
    candidates.append((device_len, device_node, False, "device_full"))

    for full_len, node, needs_load, source in candidates:
        end = full_len // cfg.page_size * cfg.page_size
        if not cfg.allows_transfer(req, end):
            continue
        start = end - cfg.replay_len
        if cfg.is_bounded:
            alloc_start = end - cfg.allocation_len
            if start <= 0 or alloc_start < 0 or alloc_start % cfg.page_size:
                continue
        else:
            alloc_start = start
        if start > 0 and start - baseline >= cfg.min_gain:
            break
    else:
        return False

    req.swa_recompute = SwaRecomputePlan(
        start=start,
        end=end,
        node=node,
        needs_load=needs_load,
        mode=cfg.mode,
        alloc_start=alloc_start,
        baseline=baseline,
        full_source=source,
    )
    req.prefix_len = start
    req.last_node = node
    req.last_host_node = node
    req.best_match_node = node
    req.host_hit_length = 0
    req.swa_host_hit_length = 0
    req.mamba_host_hit_length = 0
    req.num_matched_prefix_tokens = start
    req.swa_branching_seqlen = None
    req.kv.cache_protected_len = alloc_start
    logger.debug(
        "SWA recompute plan rid=%s mode=%s Q=%d S=%d P=%d A=%d source=%s load=%s",
        req.rid,
        cfg.mode,
        baseline,
        start,
        end,
        alloc_start,
        source,
        needs_load,
    )
    return True


def _can_load(tree_cache) -> bool:
    return (
        tree_cache.cache_controller is not None
        and tree_cache.buffer_pipeline is None
        and tree_cache.linker is None
        and not tree_cache.is_write_back
    )


def _plannable(req: Req) -> bool:
    return not (
        getattr(req, "swa_recompute_deferrals", 0) >= MAX_DEFERRALS
        or req.kv.holds_kv
        or req.kv.retraction_backup is not None
        or req.staged_prefetch_plan is not None
        or req.session is not None
        or req.multimodal_inputs is not None
        or req.positional_embed_overrides is not None
        or req.return_hidden_states
    )


def full_load_tokens(req: Req, tree_cache) -> int:
    """FULL tokens the planned load of ``req`` moves host -> device."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase

    xfers = tree_cache.tree_core.build_hicache_transfers(
        ComponentType.FULL, req.swa_recompute.node, CacheTransferPhase.LOAD_BACK
    )
    if not xfers or xfers[0].host_indices is None:
        return 0
    return len(xfers[0].host_indices)


def load_for_admission(req: Req, tree_cache) -> bool:
    """Load the host-only FULL on the planned path; on failure the request is
    re-planned next round without host loads."""
    plan = req.swa_recompute
    if not tree_cache.load_back_full_only(plan.node, req=req):
        req.swa_recompute_no_load = True
        plan.fallback_reason = "full_load_failed"
        logger.debug("SWA recompute fallback rid=%s reason=full_load_failed", req.rid)
        return False
    plan.needs_load = False
    return True


# Rounds a planned request may be refused for a short first chunk before the
# planner falls back to the plain hit, so a tight chunk budget cannot starve it.
MAX_DEFERRALS = 4


def first_chunk_covers(req: Req, prefix_len: int, extend_len: int) -> bool:
    """A planned request must compute through P in its first forward: the copied
    pages and the SWA floor are set up for that forward only."""
    plan = req.swa_recompute
    if plan is None or plan.copied:
        return True
    if prefix_len == plan.start and prefix_len + extend_len >= plan.end:
        return True
    req.swa_recompute_deferrals = getattr(req, "swa_recompute_deferrals", 0) + 1
    return False


# ---------------------------------------------------------------------------
# Allocation -> forward
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SwaRecomputeWork:
    """Per-batch forward inputs, all CPU; the worker moves them on its stream."""

    src_pages: torch.Tensor  # int64 FULL page ids owned by the tree
    dst_pages: torch.Tensor  # int64 FULL page ids just allocated to the request
    row_floor: torch.Tensor  # int64 [extend rows]
    compress_rows: torch.Tensor  # int64 rows whose compressor output is written
    # Bounded only: private FULL pages whose C4 overlap state must start empty.
    reset_c4_pages: Optional[torch.Tensor] = None


def alloc_prefix_len(req: Req) -> int:
    """Physical allocation prefix: A for an uncopied bounded plan, else prefix_len."""
    plan = getattr(req, "swa_recompute", None)
    if plan is not None and not plan.copied and plan.is_bounded:
        return plan.alloc_from()
    return req.prefix_len


def allocation_overhead(req: Req) -> int:
    """Extra physical tokens before the forward start (0 unless bounded first chunk)."""
    plan = getattr(req, "swa_recompute", None)
    if plan is not None and not plan.copied and plan.is_bounded:
        return plan.start - plan.alloc_from()
    return 0


def collect_work(batch: ScheduleBatch) -> Optional[SwaRecomputeWork]:
    """In ``alloc_for_extend`` after ``write_cache_indices``."""
    cfg = get_config(batch.tree_cache)
    if cfg is None:
        return None
    page = cfg.page_size
    req_to_token = batch.req_to_token_pool.req_to_token
    src, dst, floors, skips, reset_c4 = [], [], [], [], []
    offset = 0
    any_plan = False
    for req, prefix_len, extend_len in zip(
        batch.reqs, batch.prefix_lens, batch.extend_lens
    ):
        plan = req.swa_recompute
        full_only_eligible = not req.skip_radix_cache_insert
        bounded_plan = plan is not None and plan.is_bounded
        if cfg.decouple:
            # Only independent FULL snapshots may be shared before finish.
            if full_only_eligible:
                if not bounded_plan:
                    req.swa_full_only_publish = True
                    if (
                        req.last_node is not None
                        and req.kv.cache_protected_len % cfg.page_size == 0
                    ):
                        req.swa_full_only_plan = SwaRecomputePlan(
                            start=req.kv.cache_protected_len,
                            end=req.kv.cache_protected_len,
                            node=req.last_node,
                            copied=True,
                            mode=MODE_BOUNDED,
                            alloc_start=req.kv.cache_protected_len,
                            full_publish_ready=True,
                        )
                else:
                    plan.full_publish_ready = True
            req.skip_radix_cache_insert = True
        if bounded_plan:
            # Only actual allocation commits the request to private KV. A
            # rejected plan must not disable caching for a baseline retry.
            # FULL-only publication requires that no other feature had
            # already barred this request from the tree.
            if cfg.publish_bounded_full and full_only_eligible:
                plan.full_publish_ready = True
            req.skip_radix_cache_insert = True
        if plan is not None and not plan.copied:
            assert prefix_len == plan.start and prefix_len + extend_len >= plan.end, (
                req.rid,
                prefix_len,
                extend_len,
                plan,
            )
            alloc_from = plan.alloc_from()
            assert alloc_from % page == 0 and plan.end % page == 0, (
                req.rid,
                alloc_from,
                plan.end,
                page,
            )
            assert 0 <= alloc_from <= plan.start < plan.end, (
                req.rid,
                alloc_from,
                plan.start,
                plan.end,
            )
            root = batch.tree_cache.root_node_handle(req.extra_key)
            path = batch.tree_cache.tree_core.collect_full_device_indices(
                plan.node, root
            )
            assert len(path) >= plan.end, (req.rid, len(path), plan)
            src_pages = path[alloc_from : plan.end : page] // page
            dst_pages = (
                req_to_token[req.kv.req_pool_idx, alloc_from : plan.end : page].to(
                    torch.int64
                )
                // page
            )
            src.append(src_pages)
            dst.append(dst_pages)
            if plan.is_bounded:
                reset_c4.append(dst_pages)
            replay_rows = plan.end - plan.start
            assert 0 < replay_rows <= extend_len, (
                req.rid,
                replay_rows,
                extend_len,
            )
            floors.append(torch.full((extend_len,), plan.start, dtype=torch.int64))
            skips.append((offset, offset + replay_rows))
            plan.copied = True
            plan.actual_replay_rows = replay_rows
            plan.copied_pages = int(src_pages.numel())
            logger.info(
                "DSV4 SWA recompute execute rid=%s mode=%s Q=%d S=%d P=%d A=%d "
                "source=%s replay_rows=%d copied_pages=%d "
                "storage_fetched=%d storage_used=%d",
                req.rid,
                plan.mode,
                plan.baseline,
                plan.start,
                plan.end,
                alloc_from,
                plan.full_source,
                replay_rows,
                plan.copied_pages,
                getattr(req, "storage_hit_length", 0),
                (
                    req.fulfilled_storage_hit_len(plan.end)
                    if hasattr(req, "fulfilled_storage_hit_len")
                    else 0
                ),
            )
            any_plan = True
        else:
            floors.append(torch.zeros((extend_len,), dtype=torch.int64))
        offset += extend_len
    if not any_plan:
        return None

    keep = torch.ones(offset, dtype=torch.bool)
    for lo, hi in skips:
        keep[lo:hi] = False
    reset_c4_pages = torch.cat(reset_c4).to("cpu", torch.int64) if reset_c4 else None
    return SwaRecomputeWork(
        src_pages=torch.cat(src).to("cpu", torch.int64),
        dst_pages=torch.cat(dst).to("cpu", torch.int64),
        row_floor=torch.cat(floors),
        compress_rows=keep.nonzero().squeeze(1),
        reset_c4_pages=reset_c4_pages,
    )


def apply_to_forward(
    work: Optional[SwaRecomputeWork], forward_batch: ForwardBatch, model_runner
) -> None:
    """On the forward stream, before the model forward."""
    if work is None:
        return
    device = forward_batch.out_cache_loc.device
    assert work.row_floor.shape[0] == forward_batch.out_cache_loc.shape[0], (
        work.row_floor.shape,
        forward_batch.out_cache_loc.shape,
    )
    pool = model_runner.token_to_kv_pool
    src = work.src_pages.to(device, non_blocking=True)
    dst = work.dst_pages.to(device, non_blocking=True)
    if work.reset_c4_pages is not None and work.reset_c4_pages.numel() > 0:
        pool.reset_bounded_swa_state(work.reset_c4_pages.to(device, non_blocking=True))
    pool.copy_compressed_pages(src, dst)
    forward_batch.encoder_swa_row_floor = work.row_floor.to(device, non_blocking=True)
    forward_batch.encoder_swa_compress_rows = work.compress_rows.to(
        device, non_blocking=True
    )


# ---------------------------------------------------------------------------
# Bounded FULL-only publication
# ---------------------------------------------------------------------------


def _swa_alive_ranges(
    lo: int, hi: int, dead_lo: int, dead_hi: int
) -> list[tuple[int, int]]:
    """Intervals of [lo, hi) whose request-private SWA slots are still mapped.

    ``[dead_lo, dead_hi)`` is the already-freed SWA range, matching
    ``free_kv_row_segments``.
    """
    if hi <= lo:
        return []
    ranges = []
    if lo < min(hi, dead_lo):
        ranges.append((lo, min(hi, dead_lo)))
    if hi > dead_hi:
        ranges.append((max(lo, dead_hi), hi))
    return [(a, b) for a, b in ranges if a < b]


def _full_only_publication_ready(req: Req, cfg: SwaRecomputeConfig) -> bool:
    if not cfg.publish_bounded_full or not req.kv.holds_kv:
        return False
    plan = req.swa_recompute or getattr(req, "swa_full_only_plan", None)
    if plan is not None:
        return plan.is_bounded and plan.full_publish_ready
    return cfg.decouple and getattr(req, "swa_full_only_publish", False)


def checkpoint_bounded_full(req: Req, tree_cache) -> None:
    """Snapshot missing compressed pages without transferring the live row.

    The request's FULL ids still address private SWA. Sharing those ids would
    let a duplicate insert or eviction release them while the next chunk runs.
    Snapshots are independently evictable; finish still reconciles the entire
    private suffix, including pages evicted between checkpoints.
    """
    plan = req.swa_recompute or getattr(req, "swa_full_only_plan", None)
    cfg = get_config(tree_cache)
    if cfg is None or not _full_only_publication_ready(req, cfg):
        return

    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    page = cfg.page_size
    end = plan.end if plan is not None else req.kv.cache_protected_len
    stop = min(req.extend_end, req.owned_kv_len()) // page * page
    if end % page or stop <= end or tree_cache.tree_core.is_eagle:
        return
    key = RadixKey(
        req.full_untruncated_fill_ids[:stop], req.extra_key, cache_salt=req.cache_salt
    )
    if len(key) != stop:
        return
    start, node, _ = tree_cache.tree_core.match_full_device_prefix(key)
    if start < end or start >= stop:
        return
    path = tree_cache.path_device_indices(node)
    allocator = tree_cache.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    snapshot = allocator.full_attn_allocator.alloc(stop - start)
    if snapshot is None:
        # Never evict live working sets just to publish early.
        return
    try:
        allocator.clear_full_to_swa_mapping(snapshot)
        row = tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        device = pool.device
        # Overlap scheduling can checkpoint before the producer stream drains.
        if torch.device(device).type == "cuda":
            producer = getattr(tree_cache.cache_controller, "write_fence_stream", None)
            if producer is not None:
                torch.cuda.current_stream(device).wait_stream(producer)
            else:
                torch.cuda.synchronize(device)
        src = row[start:stop:page].to(device=device, dtype=torch.int64) // page
        dst = snapshot[::page].to(device=device, dtype=torch.int64) // page
        pool.copy_compressed_pages(src, dst)
        params = InsertParams(
            key=key,
            value=torch.cat([path[:start], snapshot]).to(torch.int64),
            prev_prefix_len=start,
            inserted_len=start,
            priority=req.priority or 0,
            rotation_base=req.kv_rotation_base,
        )
        params.set_evicted_seqlen(ComponentType.SWA, stop)
    except Exception:
        allocator.free_full_segment(snapshot, start_pos=start)
        raise
    result = tree_cache.insert(params)
    if result.rotation_tail_declined:
        allocator.free_full_segment(snapshot, start_pos=start)
        return
    logger.info(
        "DSV4 SWA checkpoint rid=%s start=%d end=%d pages=%d",
        req.rid,
        start,
        stop,
        (stop - start) // page,
    )


def publish_finished_bounded_full(
    req: Req, tree_cache, committed_len: int
) -> Optional[list[tuple[int, int]]]:
    """Publish complete new FULL pages of a finished bounded request.

    Only called at normal finish (``checkpoint=True``). Leaves the canonical
    FULL ``[0, P)`` untouched, publishes complete request-owned suffix pages
    ``[P, page_floor(committed_len))`` as FULL-only tree nodes, and returns the
    row ranges release must still free. Returns ``None`` when publication does
    not apply so release keeps its ordinary free range.
    """
    cfg = get_config(tree_cache)
    plan = getattr(req, "swa_recompute", None) or getattr(
        req, "swa_full_only_plan", None
    )
    if cfg is None or not _full_only_publication_ready(req, cfg):
        return None
    if (plan is not None and plan.full_published) or (
        plan is None and getattr(req, "swa_full_only_published", False)
    ):
        return None
    if not req.finished():
        return None

    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    if isinstance(req.finished_reason, FINISH_ABORT):
        return None

    page = cfg.page_size
    end = plan.end if plan is not None else int(req.kv.cache_protected_len)
    alloc_start = plan.alloc_from() if plan is not None else end
    inserted_len = int(committed_len) // page * page
    if inserted_len <= end:
        return None
    if end % page != 0 or alloc_start % page != 0:
        return None

    # Refresh before reading token ids so generated output tokens are included.
    req.refresh_fill_ids()
    token_ids = req.full_untruncated_fill_ids
    if len(token_ids) < inserted_len:
        return None
    radix_key = RadixKey(
        token_ids[:inserted_len],
        req.extra_key,
        is_bigram=tree_cache.tree_core.is_eagle,
        cache_salt=req.cache_salt,
    ).page_aligned(page)
    if len(radix_key) != inserted_len:
        # Only plain token keys are supported for this first version.
        return None

    canonical_node = plan.node if plan is not None else req.last_node
    path = tree_cache.path_device_indices(canonical_node)
    if len(path) < end:
        logger.warning(
            "DSV4 SWA publish skipped rid=%s: source FULL path unavailable "
            "(need=%d have=%d)",
            req.rid,
            end,
            len(path),
        )
        return None

    row = tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
    if row.numel() < inserted_len:
        return None

    allocator = tree_cache.token_to_kv_pool_allocator
    evicted = req.kv.get_evicted_seqlen(ComponentType.SWA)
    dead_lo = req.kv.swa_dead_lo(page)
    dead_hi = max(evicted, dead_lo)
    if page > 1:
        assert dead_lo % page == 0 and dead_hi % page == 0, (
            req.rid,
            dead_lo,
            dead_hi,
            page,
        )

    # Free request-private SWA for the whole published suffix up front. The
    # insert below uses SWA evicted_seqlen == inserted_len so the tree treats
    # every suffix position as a SWA tombstone: adopted nodes stay FULL-only,
    # duplicate FULL pages are released FullOnly, and their mapping is already
    # cleared so FullOnly is valid.
    for lo, hi in _swa_alive_ranges(end, inserted_len, dead_lo, dead_hi):
        allocator.free_swa_segment(row[lo:hi], start_pos=lo)

    canonical = path[:end].to(dtype=torch.int64, copy=True)
    suffix = row[end:inserted_len].to(dtype=torch.int64, copy=True)
    value = torch.cat([canonical, suffix])

    insert_params = InsertParams(
        key=radix_key,
        value=value,
        prev_prefix_len=end,
        inserted_len=end,
        priority=req.priority or 0,
        track_adopted_ranges=True,
        rotation_base=req.kv_rotation_base,
    )
    insert_params.set_evicted_seqlen(ComponentType.SWA, inserted_len)
    result = tree_cache.insert(insert_params)
    if plan is not None:
        plan.full_published = True
    else:
        req.swa_full_only_published = True

    if result.rotation_tail_declined:
        # Nothing was walked or adopted; the suffix FULL pages are still ours.
        # Their SWA mapping is already clear, so release the FULL side directly.
        allocator.free_full_segment(row[end:inserted_len], start_pos=end)
        logger.info(
            "DSV4 SWA publish rid=%s mode=bounded P=%d A=%d end=%d "
            "status=rotation_declined",
            req.rid,
            end,
            alloc_start,
            inserted_len,
        )
    else:
        adopted = []
        for a, b in (result.adopted_ranges or {}).get(ComponentType.FULL, []):
            a = max(a, end)
            b = min(b, inserted_len)
            if a < b:
                adopted.append((a, b))
        total_pages = (inserted_len - end) // page
        adopted_pages = sum(b - a for a, b in adopted) // page
        logger.info(
            "DSV4 SWA publish rid=%s mode=bounded P=%d A=%d end=%d "
            "adopted_ranges=%s adopted_pages=%d duplicate_pages=%d",
            req.rid,
            end,
            alloc_start,
            inserted_len,
            adopted,
            adopted_pages,
            total_pages - adopted_pages,
        )

    if plan is None:
        return [(inserted_len, int(committed_len))]
    return [(alloc_start, end), (inserted_len, int(committed_len))]


def trim_unexact_swa(
    req: Req, *, page_size: int, req_to_token_pool, allocator, cfg
) -> None:
    """Free the request's SWA slots below the first exact row before its first
    insert, so insert-overlap recovery republishes only exact SWA."""
    plan = req.swa_recompute
    if plan is None or plan.swa_trimmed or plan.is_bounded or not req.kv.holds_kv:
        return
    plan.swa_trimmed = True

    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    hi = plan.exact_from(cfg)
    assert hi % page_size == 0, (hi, page_size)
    evicted = req.kv.get_evicted_seqlen(ComponentType.SWA)
    lo = max(evicted, req.kv.swa_dead_lo(page_size))
    hi = min(hi, req.kv.kv_allocated_len // page_size * page_size)
    if hi <= lo:
        return
    allocator.free_swa_segment(
        req_to_token_pool.req_to_token[req.kv.req_pool_idx, lo:hi], start_pos=lo
    )
    req.kv.set_evicted_seqlen(ComponentType.SWA, hi)
