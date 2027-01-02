from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.configs.hybrid_arch import uses_ssm_state
from sglang.srt.configs.model_config import ModelImpl, is_deepseek_dsa
from sglang.srt.disaggregation.kv_events import uses_dynamo_format
from sglang.srt.disaggregation.utils import decode_offloads_kvcache
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import decode_retraction_max_tokens
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.hicache_auto_size import (
    agree_auto_size_host_pool_retraction,
    auto_size_hicache,
    min_cpu_retraction_bytes,
    recheck_auto_cpu_retraction_budget,
)
from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftMode
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.base import (
    HICACHE_HOST_MEMORY_RESERVE_BYTES,
    fixed_host_token_capacity,
    prepare_page_unified_write_back_staging,
)
from sglang.srt.mem_cache.pool_host.mha import (
    mha_bytes_per_token,
    prepare_mha_write_back_staging,
)
from sglang.srt.mem_cache.pool_host.page_unified import resolve_kv_host_geometry
from sglang.srt.mem_cache.registry import TreeCacheBuildContext, create_tree_cache
from sglang.srt.mem_cache.static_kv_storage import (
    has_per_token_kv_scales,
    kv_storage_of,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_loader.utils import get_resolved_model_impl
from sglang.srt.multimodal.cache.prefix_identity import (
    supports_causal_media_architectures,
)
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_spec,
    is_pure_pd_decode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftPlan
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class TreeCacheBuildResult(msgspec.Struct, frozen=True, kw_only=True):
    is_hybrid_swa: bool
    is_hybrid_ssm: bool
    sliding_window_size: Optional[int]
    full_tokens_per_layer: Optional[int]
    swa_tokens_per_layer: Optional[int]
    disable_radix_cache: bool
    tree_cache: object


def prepare_hicache_staging(
    *, tp_worker: BaseTpWorker, draft_plan: Optional[HiCacheDraftPlan] = None
) -> None:
    """Materialize transfer buffers before the final KV budget is measured."""
    if is_npu():
        return
    memory = get_memory()
    page_size = get_schedule().page_size
    if memory.hicache_mem_layout not in ("page_first", "page_unified") or not (
        memory.enable_hierarchical_cache
        or get_disagg().disaggregation_decode_retraction_backup == "host_pool"
    ):
        return

    def prepare(pool, packed_drafts=(), *, sidecar=False):
        router = pool.layer_router
        if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
            prepare(router.view(IdSpaceKind.FULL))
            prepare(
                router.view(IdSpaceKind.SLIDING_WINDOW),
                tuple(p.swa_kv_pool for p in packed_drafts),
            )
        elif router.wrapped_view() is not None:
            prepare(router.wrapped_view(), packed_drafts, sidecar=sidecar)
        elif isinstance(pool, (MHAKVView, MLAKVView)):
            is_mla = isinstance(pool, MLAKVView)
            if pool.layer_num == 0 or (
                is_mla and memory.hicache_mem_layout != "page_unified"
            ):
                return
            # Bound the scratch by the host pool's pages, an upper bound here:
            # ratio-based host pools can only shrink with post-capture KV
            # sizing, and a --hicache-size share is at most the whole size.
            # Sidecars instead inherit their target host pool's capacity.
            info = pool.get_device_pool_infos()[0].buffer_info
            page_capacity = None
            if not sidecar and memory.hicache_size <= 0:
                capacity_tokens = (
                    pool.size
                    if pool.host_capacity_tokens is None
                    else pool.host_capacity_tokens
                )
                ratio = memory.hicache_ratio
                if ratio is None:
                    ratio = _compute_retraction_hicache_ratio(
                        tp_worker,
                        get_disagg().disaggregation_decode_retraction_backup,
                    )
                page_capacity = int(capacity_tokens * ratio) // page_size + 1
            elif not sidecar and not is_mla:
                # MHA host pools store at least these bytes per token (scale
                # buffers add to them), so they hold at most this many pages.
                size_per_token = mha_bytes_per_token(
                    info, pool.layer_num + len(packed_drafts)
                )
                page_capacity = (
                    fixed_host_token_capacity(memory.hicache_size, size_per_token)
                    // page_size
                    + 1
                )
            if memory.hicache_mem_layout == "page_unified":
                geometry = resolve_kv_host_geometry(
                    pool,
                    page_size=page_size,
                    layout=memory.hicache_mem_layout,
                    use_mla=is_mla,
                    draft_layer_num=len(packed_drafts),
                    buffer_info=info,
                ).page_unified_layout
                assert geometry is not None
                layer_num = geometry.layer_num
                staging = prepare_page_unified_write_back_staging(
                    geometry,
                    dtype=info.dtype,
                    device=info.device,
                    page_capacity=page_capacity,
                    staging=pool.hicache_write_back_staging,
                )
                buffers = (staging,)
            else:
                layer_num = pool.layer_num + len(packed_drafts)
                staging = prepare_mha_write_back_staging(
                    info,
                    layer_num=layer_num,
                    page_size=page_size,
                    page_capacity=page_capacity,
                    staging=pool.hicache_write_back_staging,
                )
                buffers = staging
            pool.hicache_write_back_staging = staging
            if staging is not None:
                logger.info(
                    "HiCache staging prepared before KV sizing: %.1f MiB, %d layers",
                    sum(buffer.nbytes for buffer in buffers) / (1 << 20),
                    layer_num,
                )

    runner = tp_worker.model_runner
    packed_drafts = () if draft_plan is None else draft_plan.packed_device_pools
    prepare(runner.token_to_kv_pool, packed_drafts)
    if draft_plan is not None and draft_plan.mode == HiCacheDraftMode.SIDECAR:
        for pool in draft_plan.device_pools:
            # A hybrid draft gets one sidecar per component: SWA, plus FULL
            # when the draft has full-attention layers.
            router = pool.layer_router
            if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
                if router.routes_to(IdSpaceKind.FULL):
                    prepare(router.view(IdSpaceKind.FULL), sidecar=True)
                pool = router.view(IdSpaceKind.SLIDING_WINDOW)
            elif isinstance(pool, DeepSeekV4TokenToKVPool):
                pool = pool.swa_kv_pool
            prepare(pool, sidecar=True)


def maybe_register_hicache_draft(
    *,
    tree_cache,
    draft_plan: HiCacheDraftPlan,
) -> None:
    if draft_plan.mode == HiCacheDraftMode.FUSED:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            validate_fused_hicache_draft,
        )

        validate_fused_hicache_draft(
            draft_device_pools=draft_plan.device_pools, tree_cache=tree_cache
        )
        logger.info(
            "HiCache fused draft KV uses the target FULL page envelopes "
            "(%d draft layers); no draft host sidecar is allocated.",
            draft_plan.device_pools[0].layer_num,
        )
        return
    if draft_plan.mode != HiCacheDraftMode.SIDECAR:
        return

    if not isinstance(tree_cache, UnifiedRadixCache):
        raise NotImplementedError("HiCache draft pools require UnifiedRadixCache.")

    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        build_hicache_draft_sidecars,
    )

    specs, entries = build_hicache_draft_sidecars(
        draft_device_pools=draft_plan.device_pools,
        tree_cache=tree_cache,
    )
    for spec, entry in zip(specs, entries, strict=True):
        tree_cache.register_sidecar_pool(spec, entry)


# Host slots a backup-only retraction pool gets, as a fraction of the device
# pool, with a floor large enough for one maximum-length request.
BACKUP_ONLY_HICACHE_RATIO = 0.2


def agree_on_stage_request_capacity(*, tp_worker: BaseTpWorker) -> None:
    """Once the pool is final, and before its request limits are read and the HiCache
    host pools are sized: pipeline stages serve the same requests, so every stage
    keeps the smallest share."""
    allocator = tp_worker.model_runner.token_to_kv_pool_allocator
    if get_parallel().pp_size > 1 and isinstance(allocator, ChainAllocator):
        allocator.agree_on_stage_shares(get_parallel().pp_group.cpu_group)


def _is_auto_retraction_host_pool_eligible() -> bool:
    disagg = get_disagg()
    schedule = get_schedule()
    priority_preemption = (
        schedule.enable_priority_scheduling and not schedule.disable_priority_preemption
    )
    return (
        disagg.disaggregation_mode == "decode"
        # Large ROCm retraction restores can fault the GPU process. Keep
        # host_pool opt-in on HIP until the retraction path is safe at scale.
        and not is_hip()
        and not get_parallel().dcp_enabled
        and not disagg.disaggregation_decode_enable_radix_cache
        # KV offload already owns a host pool; a second one double-books host memory.
        and not disagg.disaggregation_decode_enable_offload_kvcache
        and not priority_preemption
    )


def resolve_decode_retraction_backend(*, tp_worker: BaseTpWorker) -> str:
    """Resolve the retraction backend onto the disagg bag and return it.

    The backend needs the built KV pool, so it cannot resolve in
    ``ServerArgs.__post_init__``; it lands on the bag via ``override`` before
    draft HiCache planning and CPU-retraction registration read it.
    """
    disagg = get_disagg()
    memory = get_memory()
    backend = disagg.disaggregation_decode_retraction_backup
    canary_enabled = get_observability().kv_canary != "none"
    if canary_enabled and backend == "host_pool":
        from sglang.srt.kv_canary.config import HOST_POOL_INCOMPATIBILITY

        raise ValueError(HOST_POOL_INCOMPATIBILITY)
    if backend is not None:
        return backend

    unified_hybrid_swa = memory.enable_unified_memory and tp_worker.is_hybrid_swa
    req_pool, allocator, _ = tp_worker.get_memory_pool()
    kv_cache = allocator.get_kvcache()
    full_tokens_per_layer = (
        tp_worker.get_tokens_per_layer_info()[0] if tp_worker.is_hybrid_swa else None
    )
    sliding_window_size = (
        tp_worker.sliding_window_size if tp_worker.is_hybrid_swa else None
    )
    # Host-pool retraction has no recurrent-state sidecar, so a model with
    # recurrent state stays on cpu_tensor.
    supports_host_pool = (
        _is_auto_retraction_host_pool_eligible()
        and not canary_enabled
        and not unified_hybrid_swa
        and not uses_ssm_state(tp_worker.model_runner.model_config)
        and (
            isinstance(kv_cache, MHATokenToKVPool)
            or (
                kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
                and full_tokens_per_layer > 0
            )
        )
        # The MHA host pool rejects the TOKEN scale layout (FP4), so those
        # pools use the cpu_tensor backup.
        and not has_per_token_kv_scales(kv_cache)
    )
    schedule = get_schedule()
    if (
        disagg.disaggregation_mode == "decode"
        and not memory.enable_hierarchical_cache
        and memory.hicache_host_memory_fraction is not None
    ):
        requested_ratio = (
            memory.hicache_ratio
            if memory.hicache_ratio is not None
            else (
                _compute_retraction_hicache_ratio(tp_worker, "host_pool")
                if supports_host_pool
                else 0.0
            )
        )
        page_size = (
            schedule.page_size
            if schedule.page_size is not None
            else (kv_cache.page_size if supports_host_pool else 1)
        )
        min_cpu_bytes = min_cpu_retraction_bytes(
            req_pool,
            allocator,
            kv_cache,
            sliding_window_size=sliding_window_size,
        )
        (
            all_support,
            all_host_pool_fit,
            all_cpu_fit,
            budget_readable,
        ) = agree_auto_size_host_pool_retraction(
            kv_cache,
            supports_host_pool=supports_host_pool,
            requested_ratio=requested_ratio,
            page_size=page_size,
            min_cpu_retraction_bytes_required=min_cpu_bytes,
        )
        if all_support and all_host_pool_fit:
            backend = "host_pool"
        elif not all_support and all_cpu_fit:
            backend = "cpu_tensor"
        else:
            target = "host_pool" if all_support else "cpu_tensor"
            if not budget_readable:
                logger.warning(
                    "Cannot determine cgroup host memory headroom for an "
                    "auto-sized decode retraction %s; falling back to "
                    "--disaggregation-decode-retraction-backup none (retracted "
                    "requests will abort; set --disaggregation-decode-retraction-backup "
                    "or --hicache-size explicitly to override).",
                    target,
                )
            else:
                logger.warning(
                    "Not enough host memory is left for an auto-sized decode "
                    "retraction %s after the %.1f GiB reserve; falling "
                    "back to --disaggregation-decode-retraction-backup none "
                    "(retracted requests will abort; set "
                    "--disaggregation-decode-retraction-backup or "
                    "--hicache-size explicitly to override).",
                    target,
                    HICACHE_HOST_MEMORY_RESERVE_BYTES / 1024**3,
                )
            backend = "none"
    else:
        backend = "host_pool" if supports_host_pool else "cpu_tensor"
    get_context().override(
        "tree_cache_builder.decode_retraction",
        disaggregation_decode_retraction_backup=backend,
    )
    return backend


def _compute_retraction_hicache_ratio(tp_worker: BaseTpWorker, backend: str) -> float:
    disagg = get_disagg()
    memory = get_memory()
    # Only a decode server reaches resolution with the ratio unset. A
    # backup-only pool fits at least one runnable request. Sharing the pool
    # with prefix caching keeps the standard HiCache default.
    if backend == "host_pool" and not memory.enable_hierarchical_cache:
        ratio = BACKUP_ONLY_HICACHE_RATIO
        if memory.hicache_size == 0:
            req_pool, allocator, _ = tp_worker.get_memory_pool()
            kv_pool = allocator.get_kvcache()
            min_tokens = decode_retraction_max_tokens(req_pool, kv_pool)
            if disagg.disaggregation_decode_host_receive_threshold < 1:
                # One request can receive while another is retracted.
                min_tokens *= 2
            ratio = max(ratio, min_tokens / kv_pool.size)
        return ratio
    return 2.0


def configure_retraction_backup_fence(
    *,
    tree_cache,
    allocator,
    forward_stream,
    enable_hierarchical_cache: bool,
) -> None:
    """Order host-pool retraction backups after the forwards queued before them,
    and let them return before their copies end where page reuse follows the
    forward stream."""
    if get_disagg().disaggregation_decode_retraction_backup != "host_pool":
        return
    cache_controller = tree_cache.cache_controller
    # HiCache already wires this fence.
    if not enable_hierarchical_cache:
        cache_controller.write_fence_stream = forward_stream
    # Without overlap, forwards run on the schedule stream, which the fence misses.
    tree_cache.nonblocking_retraction_backup = (
        get_schedule().launches_before_result
        and allocator.frees_follow_forward_stream
        and not any(
            entry.host_pool.backup_needs_host_wait
            for entry in tree_cache.host_pool_group.entries
        )
    )
    logger.info(
        "Host-pool retraction backups %s",
        (
            "return before their copies end"
            if tree_cache.nonblocking_retraction_backup
            else "wait for their copies on the host"
        ),
    )


def swa_gates_tree_prefix_match(token_to_kv_pool_allocator, token_to_kv_pool) -> bool:
    """Whether a prefix match must end where the tree keeps a whole window of SWA."""
    # SWA the tree does not own must not gate prefix matching: a per-request ring,
    # or paged SWA beside the target's encoder-replay request window, which then
    # only the draft uses.
    if is_swa_req_ring(token_to_kv_pool_allocator) or (
        isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
        and token_to_kv_pool.request_window is not None
    ):
        return False
    # A PD decode radix match reuses only full-attention KV when decode caps the
    # match at fill - window tail and receives that whole SWA tail from prefill
    # (DecodePreallocQueue._match_prefix_and_lock). Gating such a match on the
    # tree's SWA values hits only where a kept window ends at or before that cap,
    # i.e. only when a turn adds more than a window past the cached end. The cap
    # exists only with paged window preallocation. Otherwise the match
    # could end where decode holds no SWA KV, so the gate stays.
    from sglang.srt.mem_cache.decode_prealloc import supports_paged_window_tail

    disagg = get_disagg()
    decode_caps_match_below_swa_tail = (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_enable_radix_cache
        and supports_paged_window_tail(token_to_kv_pool_allocator)
    )
    return not decode_caps_match_below_swa_tail


def validate_decode_radix_cache(
    *,
    model_config: ModelConfig,
    token_to_kv_pool: object,
    is_hybrid_swa: bool,
    enable_hierarchical_cache: bool,
) -> None:
    """Reject decode-side radix cache on KV layouts its prefix reuse cannot serve.

    SWA models go through the unified tree, whose component pools preserve the
    full-attention prefix while the SWA window is transferred fresh. Hybrid
    SSM/KDA uses UnifiedRadixCache's Mamba component (match + lock + CoW), the
    same path as colocated serving.
    """
    if not is_hybrid_swa:
        return
    if enable_hierarchical_cache:
        raise ValueError(
            "--disaggregation-decode-enable-radix-cache with sliding "
            "window attention (SWA) models currently supports only "
            "device-resident cache and is incompatible with "
            "--enable-hierarchical-cache."
        )
    if getattr(model_config, "is_compressed_kv_arch", False) and not getattr(
        token_to_kv_pool, "supports_decode_radix_cache", False
    ):
        raise ValueError(
            "--disaggregation-decode-enable-radix-cache with DeepSeek-V4 "
            "requires a KV layout that supports sharing prefix pages."
        )
    if model_config.is_hybrid_swa_compress:
        raise ValueError(
            "--disaggregation-decode-enable-radix-cache does not support "
            "SWA-compress models (e.g. Gemma4 / MiMo-V2) yet."
        )


def _enable_media_prefix_tree(model_config, model_impl, disable_radix_cache) -> bool:
    # The native media-aware token representation is larger even for text.
    # Only select it for deployments that can actually publish causal media keys.
    if (
        disable_radix_cache
        or not model_config.is_multimodal
        or model_impl != ModelImpl.SGLANG
        or envs.SGLANG_FORCE_MM_KV_NAMESPACE.get()
        or not supports_causal_media_architectures(
            getattr(model_config.hf_config, "architectures", None)
        )
    ):
        return False
    disagg = get_disagg()
    return (
        disagg.disaggregation_mode == "null"
        and not disagg.encoder_only
        and not disagg.language_only
    )


def build_tree_cache(
    *,
    server_args: ServerArgs,
    model_config: ModelConfig,
    tp_worker: BaseTpWorker,
    draft_worker=None,
    kv_event_lora_names: Optional[KvEventLoraNames] = None,
) -> TreeCacheBuildResult:
    parallel = get_parallel()
    observability = get_observability()
    page_size = get_schedule().page_size
    spec_algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    enable_hierarchical_cache = get_memory().enable_hierarchical_cache
    enable_kv_cache_events = bool(
        observability.kv_events_config
        and parallel.pp_rank == 0
        and parallel.attn_tp_rank == 0
        and parallel.attn_cp_rank == 0
    )
    dynamo_kv_event_format = uses_dynamo_format(observability.kv_events_config)
    hicache_draft_plan = (
        draft_worker.hicache_draft_plan if draft_worker is not None else None
    )
    draft_window_reaches = (
        draft_worker.draft_window_reaches if draft_worker is not None else None
    )
    sliding_window_size: Optional[int] = None
    full_tokens_per_layer: Optional[int] = None
    swa_tokens_per_layer: Optional[int] = None
    model_impl = get_resolved_model_impl(model_config)
    uses_transformers_backend = model_impl == ModelImpl.TRANSFORMERS

    # Hybrid memory pool
    token_to_kv_pool = tp_worker.model_runner.token_to_kv_pool
    is_hybrid_swa = tp_worker.is_hybrid_swa and (
        not isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
        or token_to_kv_pool.needs_paged_swa_allocator
    )
    is_hybrid_ssm = uses_ssm_state(tp_worker.model_runner.model_config)
    is_dsa = is_deepseek_dsa(model_config.hf_config)

    if is_hybrid_swa:
        sliding_window_size = tp_worker.sliding_window_size
        full_tokens_per_layer, swa_tokens_per_layer = (
            tp_worker.get_tokens_per_layer_info()
        )

    req_to_token_pool, token_to_kv_pool_allocator, _ = tp_worker.get_memory_pool()
    # The tail a running request keeps of each window, which the prefix tree,
    # PD peers and admission read from the storage alone.
    storage = kv_storage_of(req_to_token_pool, token_to_kv_pool_allocator)
    storage.bind_window_retention(sliding_window_size, draft_window_reaches)
    mtp_draft_device_pools = (
        () if hicache_draft_plan is None else hicache_draft_plan.packed_device_pools
    )
    mtp_draft_mamba_pools = (
        () if hicache_draft_plan is None else hicache_draft_plan.mamba_pools
    )
    swa_gates_prefix_match = swa_gates_tree_prefix_match(
        token_to_kv_pool_allocator, token_to_kv_pool
    )

    retraction_backup = resolve_decode_retraction_backend(tp_worker=tp_worker)
    if get_memory().hicache_ratio is None:
        get_context().override(
            "tree_cache_builder.decode_retraction",
            hicache_ratio=_compute_retraction_hicache_ratio(
                tp_worker, retraction_backup
            ),
        )

    disable_radix_cache = get_memory().disable_radix_cache or (
        model_config.is_multimodal and uses_transformers_backend
    )
    if disable_radix_cache and not get_memory().disable_radix_cache:
        logger.warning(
            "Radix cache is disabled for multimodal models with the "
            "Transformers backend to avoid multimodal prefix-cache mismatches."
        )

    if (
        get_disagg().disaggregation_decode_enable_radix_cache
        and get_disagg().disaggregation_mode == "decode"
    ):
        validate_decode_radix_cache(
            model_config=model_config,
            token_to_kv_pool=token_to_kv_pool,
            is_hybrid_swa=is_hybrid_swa,
            enable_hierarchical_cache=enable_hierarchical_cache,
        )

    effective_chunked_prefill_size = get_schedule().chunked_prefill_size
    if model_config.is_multimodal and uses_transformers_backend:
        effective_chunked_prefill_size = None

    params = CacheInitParams(
        disable=disable_radix_cache,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        # When dcp enabled, kv_pool_allocator.page_size is page_size * dcp_size.
        # TreeCache.page_size should keep the same as allocator.page_size to
        # avoid kv page eviction conflicts.
        page_size=(
            page_size
            if not get_parallel().dcp_enabled
            else token_to_kv_pool_allocator.page_size
        ),
        is_eagle=spec_algorithm.is_eagle(),
        enable_media_prefix=_enable_media_prefix_tree(
            model_config, model_impl, disable_radix_cache
        ),
        tp_cache_group=get_dp_tp_group().cpu_group,
        attn_cp_cache_group=parallel.attn_cp_group.cpu_group,
        attn_tp_cache_group=parallel.attn_tp_group.cpu_group,
        pp_cache_group=parallel.pp_group.cpu_group,
        eviction_policy=get_memory().radix_eviction_policy,
        eviction_policy_config=get_memory().radix_eviction_policy_config,
        enable_metrics=observability.enable_metrics,
        enable_kv_cache_events=enable_kv_cache_events,
        dynamo_kv_event_format=dynamo_kv_event_format,
        kv_event_lora_names=kv_event_lora_names,
        enable_session_radix_cache=get_memory().enable_session_radix_cache,
        enable_mamba_extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
        enable_mamba_extra_buffer_lazy=get_exec().mamba.enable_mamba_extra_buffer_lazy,
        decoder_swa_bounded_replay=get_exec().features.enable_decoder_swa_bounded_replay,
        pp_rank=parallel.pp_rank,
        pp_size=parallel.pp_size,
        pp_async_batch_depth=parallel.pp_async_batch_depth,
        attn_cp_rank=parallel.attn_cp_rank,
        attn_cp_size=parallel.attn_cp_size,
        chunked_prefill_size=effective_chunked_prefill_size,
        sliding_window_size=sliding_window_size,
        swa_gates_prefix_match=swa_gates_prefix_match,
        mtp_draft_device_pools=mtp_draft_device_pools,
        mtp_draft_mamba_pools=mtp_draft_mamba_pools,
        sidecar_draft_device_pools=(
            hicache_draft_plan.device_pools
            if hicache_draft_plan is not None
            and hicache_draft_plan.mode == HiCacheDraftMode.SIDECAR
            else ()
        ),
    )
    if params.swa_retain_window != sliding_window_size:
        logger.info(
            "SWA eviction keeps %d tokens back: the fused draft reads past the "
            "%d-token window.",
            params.swa_retain_window,
            sliding_window_size,
        )

    tree_context = TreeCacheBuildContext(
        server_args=server_args,
        params=params,
        is_hybrid_swa=is_hybrid_swa,
        full_tokens_per_layer=full_tokens_per_layer,
        is_hybrid_ssm=is_hybrid_ssm,
        is_dsa=is_dsa,
        enable_hierarchical_cache=enable_hierarchical_cache,
        disable_radix_cache=disable_radix_cache,
        tp_worker=tp_worker,
        model_config=model_config,
        tp_size=parallel.tp_size,
        tp_rank=parallel.tp_rank,
        tp_group=parallel.tp_group,
    )
    auto_selected_retraction = any(
        source == "tree_cache_builder.decode_retraction"
        and "disaggregation_decode_retraction_backup" in fields
        for source, fields in get_context().overrides_log()
    )
    if (
        auto_selected_retraction
        and retraction_backup == "cpu_tensor"
        and get_disagg().disaggregation_mode == "decode"
        and not enable_hierarchical_cache
        and get_memory().hicache_host_memory_fraction is not None
    ):
        retraction_backup = recheck_auto_cpu_retraction_budget(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            token_to_kv_pool,
            sliding_window_size=max(
                storage.retained_window_lengths().values(), default=sliding_window_size
            ),
        )
    allow_retraction_fallback = (
        not enable_hierarchical_cache
        and retraction_backup == "host_pool"
        and auto_selected_retraction
    )
    with auto_size_hicache(
        params,
        hicache_draft_plan,
        enabled=enable_hierarchical_cache or retraction_backup == "host_pool",
        allow_retraction_fallback=allow_retraction_fallback,
    ):
        retraction_backup = get_disagg().disaggregation_decode_retraction_backup
        tree_cache = create_tree_cache(tree_context)

        if (
            enable_hierarchical_cache or retraction_backup == "host_pool"
        ) and hicache_draft_plan is not None:
            maybe_register_hicache_draft(
                tree_cache=tree_cache,
                draft_plan=hicache_draft_plan,
            )

    if retraction_backup == "host_pool":
        if not isinstance(tree_cache, UnifiedRadixCache):
            raise ValueError(
                "--disaggregation-decode-retraction-backup=host_pool requires "
                "UnifiedRadixCache with HiCache attached."
            )
        tree_cache.validate_retraction_host_capacity()

    if is_pure_pd_decode():
        init_mm_embedding_cache(0, 0)
    else:
        embedding_cache_size = envs.SGLANG_VLM_CACHE_SIZE_MB.get()
        host_cache_size = envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.get()
        init_mm_embedding_cache(embedding_cache_size << 20, host_cache_size << 20)

    model_runner = tp_worker.model_runner
    if enable_hierarchical_cache:
        cache_controller = tree_cache.cache_controller
        if cache_controller is not None:
            cache_controller.load_fence_stream = model_runner.forward_stream
            cache_controller.write_fence_stream = model_runner.forward_stream
            # Overlap only: under PP a Mamba no_buffer state copy can still
            # write a freed slot on the current stream.
            cache_controller.forward_on_fence_stream = (
                get_schedule().launches_before_result
            )
    configure_retraction_backup_fence(
        tree_cache=tree_cache,
        allocator=token_to_kv_pool_allocator,
        forward_stream=model_runner.forward_stream,
        enable_hierarchical_cache=enable_hierarchical_cache,
    )
    if (c := model_runner.canary_manager) is not None:
        c.attach_radix_cache(tree_cache)

    # Prefill read-done lets the schedule stream run ahead of the forward that
    # writes a stashed chunk. The cache controller's fence streams above order
    # its copies behind that forward; the decode offload controller has none.
    model_runner.kv_offload_fenced_on_forward_stream = (
        enable_hierarchical_cache
        and tree_cache.cache_controller is not None
        and not decode_offloads_kvcache()
    )

    return TreeCacheBuildResult(
        is_hybrid_swa=is_hybrid_swa,
        is_hybrid_ssm=is_hybrid_ssm,
        sliding_window_size=sliding_window_size,
        full_tokens_per_layer=full_tokens_per_layer,
        swa_tokens_per_layer=swa_tokens_per_layer,
        disable_radix_cache=disable_radix_cache,
        tree_cache=tree_cache,
    )
