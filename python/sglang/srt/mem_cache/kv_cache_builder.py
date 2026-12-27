from __future__ import annotations

import logging
import time

from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True, slots=True, kw_only=True)
class KVCacheBuildResult:
    is_hybrid_swa: bool
    is_hybrid_ssm: bool
    sliding_window_size: Optional[int]
    full_tokens_per_layer: Optional[int]
    swa_tokens_per_layer: Optional[int]
    req_to_token_pool: object
    sampling_params_pool: object
    token_to_kv_pool_allocator: object
    disable_radix_cache: bool
    tree_cache: object


from typing import TYPE_CHECKING

from sglang.srt.configs.hybrid_arch import (
    glm5_next_config,
    hybrid_gdn_config,
    hybrid_lightning_config,
    kimi_linear_config,
    linear_attn_model_spec,
    mamba2_config,
)
from sglang.srt.configs.model_config import ModelImpl, is_deepseek_dsa
from sglang.srt.environ import envs
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.hicache_auto_size import auto_size_hicache
from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftMode
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView
from sglang.srt.mem_cache.kv_pool_runtime import (
    allocate_runner_memory_pool,
    compute_post_capture_kv_resize,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.base import (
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
    get_memory,
    get_parallel,
    get_schedule,
    is_pure_pd_decode,
)
from sglang.srt.utils import ceil_align, is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftPlan
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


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
                page_capacity = (
                    int(capacity_tokens * memory.hicache_ratio) // page_size + 1
                )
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


def decode_retraction_max_tokens(req_to_token_pool, kv_cache) -> int:
    return ceil_align(
        min(req_to_token_pool.row_width - 1, kv_cache.size), kv_cache.page_size
    )


def uses_ssm_state(model_config) -> bool:
    """Whether the model keeps recurrent/conv state alongside its attention KV."""
    spec = linear_attn_model_spec(model_config)
    return (
        hybrid_gdn_config(model_config) is not None
        or mamba2_config(model_config) is not None
        or (spec.uses_mamba_radix_cache if spec is not None else False)
        or kimi_linear_config(model_config) is not None
        or glm5_next_config(model_config) is not None
        or hybrid_lightning_config(model_config) is not None
    )


def agree_on_stage_request_capacity(*, tp_worker: BaseTpWorker) -> None:
    """Once the pool is final, and before its request limits are read and the HiCache
    host pools are sized: pipeline stages serve the same requests, so every stage
    keeps the smallest share."""
    allocator = tp_worker.model_runner.token_to_kv_pool_allocator
    if get_parallel().pp_size > 1 and isinstance(allocator, ChainAllocator):
        allocator.agree_on_stage_shares(get_parallel().pp_group.cpu_group)


def resolve_decode_retraction_backup(*, tp_worker: BaseTpWorker) -> str:
    """Resolve the retraction backend onto the config bags and return it.

    The backend needs the built KV pool, so it cannot resolve in
    ``ServerArgs.__post_init__``; it lands on the bags via ``override`` and
    every reader goes through ``get_disagg()`` / ``get_memory()``.
    """
    disagg = get_disagg()
    memory = get_memory()
    fields = {}

    backend = disagg.disaggregation_decode_retraction_backup
    unified_hybrid_swa = memory.enable_unified_memory and tp_worker.is_hybrid_swa
    if backend is None:
        kv_cache = tp_worker.get_memory_pool()[1].get_kvcache()
        full_tokens_per_layer = (
            tp_worker.get_tokens_per_layer_info()[0]
            if tp_worker.is_hybrid_swa
            else None
        )
        # Host-pool retraction has no recurrent-state sidecar, so a model with
        # recurrent state stays on cpu_tensor.
        supports_host_pool = (
            not unified_hybrid_swa
            and not uses_ssm_state(tp_worker.model_runner.model_config)
            and (
                isinstance(kv_cache, MHATokenToKVPool)
                or (
                    kv_cache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
                    is not None
                    and full_tokens_per_layer > 0
                )
            )
            # The MHA host pool rejects the TOKEN scale layout (FP4), so those
            # pools use the cpu_tensor backup.
            and not has_per_token_kv_scales(kv_cache)
        )
        schedule = get_schedule()
        priority_preemption = (
            schedule.enable_priority_scheduling
            and not schedule.disable_priority_preemption
        )
        backend = (
            "host_pool"
            if disagg.disaggregation_mode == "decode"
            # Large ROCm retraction restores can fault the GPU process. Keep
            # host_pool opt-in on HIP until the retraction path is safe at scale.
            and not is_hip()
            and not get_parallel().dcp_enabled
            and not disagg.disaggregation_decode_enable_radix_cache
            # KV offload already owns a host pool; a second one double-books host memory.
            and not disagg.disaggregation_decode_enable_offload_kvcache
            and not priority_preemption
            and supports_host_pool
            else "cpu_tensor"
        )
        fields["disaggregation_decode_retraction_backup"] = backend

    if memory.hicache_ratio is None:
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
            fields["hicache_ratio"] = ratio
        else:
            fields["hicache_ratio"] = 2.0

    source = "kv_cache_builder.decode_retraction"
    get_context().override(source, **fields)
    return backend


def register_cpu_retraction_draft_pools(
    *, allocator, draft_runners, exclude_pools: tuple[object, ...] = ()
) -> None:
    from sglang.srt.mem_cache.common import retraction_needs_rebootstrap

    disagg = get_disagg()
    # Only PD decode with cpu_tensor backup copies KV to CPU; a rebootstrap
    # pool recomputes it instead.
    if not (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_retraction_backup == "cpu_tensor"
        and not get_memory().enable_unified_memory
        and not retraction_needs_rebootstrap(allocator)
    ):
        return
    excluded = {id(pool) for pool in exclude_pools}
    draft_pools = tuple(
        runner.token_to_kv_pool
        for runner in draft_runners
        if runner.owns_kv_pool and id(runner.token_to_kv_pool) not in excluded
    )
    if draft_pools:
        allocator.register_cpu_retraction_draft_pools(draft_pools)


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


def build_kv_cache(
    *,
    server_args: ServerArgs,
    model_config: ModelConfig,
    tp_worker: BaseTpWorker,
    page_size: int,
    spec_algorithm: SpeculativeAlgorithm,
    enable_metrics: bool,
    enable_kv_cache_events: bool,
    enable_hierarchical_cache: bool,
    hicache_draft_plan: Optional[HiCacheDraftPlan] = None,
    dynamo_kv_event_format: bool = False,
    kv_event_lora_names: Optional[KvEventLoraNames] = None,
    draft_window_reaches: Optional[dict[str, int]] = None,
) -> KVCacheBuildResult:
    parallel = get_parallel()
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

    sliding_window_size = None
    if is_hybrid_swa:
        sliding_window_size = tp_worker.sliding_window_size
        full_tokens_per_layer, swa_tokens_per_layer = (
            tp_worker.get_tokens_per_layer_info()
        )

    req_to_token_pool, token_to_kv_pool_allocator, sampling_params_pool = (
        tp_worker.get_memory_pool()
    )
    # The tail a running request keeps of each window, which the prefix tree,
    # PD peers and admission read from the storage alone.
    kv_storage_of(req_to_token_pool, token_to_kv_pool_allocator).bind_window_retention(
        sliding_window_size, draft_window_reaches
    )
    mtp_draft_device_pools = (
        () if hicache_draft_plan is None else hicache_draft_plan.packed_device_pools
    )
    mtp_draft_mamba_pools = (
        () if hicache_draft_plan is None else hicache_draft_plan.mamba_pools
    )
    swa_gates_prefix_match = swa_gates_tree_prefix_match(
        token_to_kv_pool_allocator, token_to_kv_pool
    )

    retraction_backup = resolve_decode_retraction_backup(tp_worker=tp_worker)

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
        enable_metrics=enable_metrics,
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
    with auto_size_hicache(
        params,
        hicache_draft_plan,
        enabled=enable_hierarchical_cache or retraction_backup == "host_pool",
    ):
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

    return KVCacheBuildResult(
        is_hybrid_swa=is_hybrid_swa,
        is_hybrid_ssm=is_hybrid_ssm,
        sliding_window_size=sliding_window_size,
        full_tokens_per_layer=full_tokens_per_layer,
        swa_tokens_per_layer=swa_tokens_per_layer,
        req_to_token_pool=req_to_token_pool,
        sampling_params_pool=sampling_params_pool,
        token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        disable_radix_cache=disable_radix_cache,
        tree_cache=tree_cache,
    )


class KVCacheBuilder:
    """Short-lived startup builder; discarded after Scheduler builds the tree cache."""

    def __init__(self, *, tp_worker: BaseTpWorker, draft_worker=None) -> None:
        self.tp_worker = tp_worker
        self.draft_worker = draft_worker
        self._post_capture_configurator: Optional[KVCacheConfigurator] = None

    def allocate_pools(self) -> None:
        runner = self.tp_worker.model_runner
        if (
            runner.memory_pool_config is not None
            and runner.req_to_token_pool is not None
            and runner.token_to_kv_pool_allocator is not None
        ):
            pass
        elif (
            runner.token_to_kv_pool is not None
            and runner.req_to_token_pool is not None
            and runner.token_to_kv_pool_allocator is not None
        ):
            self.tp_worker.validate_memory_pool()
        else:
            preloaded_weights_bytes = self.tp_worker.preloaded_weights_bytes
            if self.draft_worker is not None:
                preloaded_weights_bytes += self.draft_worker.preloaded_weights_bytes
            runner.account_preloaded_weights(preloaded_weights_bytes)
            configurator = allocate_runner_memory_pool(
                runner,
                draft_parallel_layout=(
                    self.draft_worker.draft_parallel_layout
                    if self.draft_worker is not None
                    else None
                ),
            )
            self.tp_worker.validate_memory_pool()
            if configurator.post_capture_kv_active:
                self._post_capture_configurator = configurator
        # Lands the retraction backend on the disagg bag before the draft
        # worker's HiCache plan and CPU-retraction registration read it.
        resolve_decode_retraction_backup(tp_worker=self.tp_worker)
        if self.draft_worker is not None:
            pool, allocator, sampling_params_pool = self.tp_worker.get_memory_pool()
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=self.tp_worker.model_runner.memory_pool_config,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                sampling_params_pool=sampling_params_pool,
            )
            self.draft_worker.init_hicache_draft_plan()
            draft_kv_ring = self.draft_worker.draft_kv_ring
            register_cpu_retraction_draft_pools(
                allocator=allocator,
                draft_runners=self.draft_worker.draft_model_runners(),
                exclude_pools=(
                    (draft_kv_ring.pool,) if draft_kv_ring is not None else ()
                ),
            )

    def prepare_post_capture(self) -> None:
        if self.tp_worker.model_runner.token_to_kv_pool.post_capture_active:
            prepare_hicache_staging(
                tp_worker=self.tp_worker,
                draft_plan=(
                    self.draft_worker.hicache_draft_plan
                    if self.draft_worker is not None
                    else None
                ),
            )

    def finalize_post_capture(self) -> float:
        model_runner = self.tp_worker.model_runner
        resize_time = 0.0
        if model_runner.token_to_kv_pool.post_capture_active:
            tic = time.perf_counter()
            resize = compute_post_capture_kv_resize(
                model_runner,
                kv_cache_configurator=self._post_capture_configurator,
                draft_runners=(
                    self.draft_worker.draft_model_runners()
                    if self.draft_worker is not None
                    else ()
                ),
            )
            model_runner.apply_post_capture_kv_resize(resize)
            self._post_capture_configurator = None
            resize_time = time.perf_counter() - tic
        agree_on_stage_request_capacity(tp_worker=self.tp_worker)
        return resize_time

    def build_kv_cache(
        self,
        *,
        server_args: ServerArgs,
        model_config: ModelConfig,
        page_size: int,
        spec_algorithm: SpeculativeAlgorithm,
        enable_metrics: bool,
        enable_kv_cache_events: bool,
        enable_hierarchical_cache: bool,
        dynamo_kv_event_format: bool = False,
        kv_event_lora_names: Optional[KvEventLoraNames] = None,
    ) -> KVCacheBuildResult:
        return build_kv_cache(
            server_args=server_args,
            model_config=model_config,
            tp_worker=self.tp_worker,
            page_size=page_size,
            spec_algorithm=spec_algorithm,
            enable_metrics=enable_metrics,
            enable_kv_cache_events=enable_kv_cache_events,
            enable_hierarchical_cache=enable_hierarchical_cache,
            hicache_draft_plan=(
                self.draft_worker.hicache_draft_plan
                if self.draft_worker is not None
                else None
            ),
            dynamo_kv_event_format=dynamo_kv_event_format,
            kv_event_lora_names=kv_event_lora_names,
            draft_window_reaches=(
                self.draft_worker.draft_window_reaches
                if self.draft_worker is not None
                else None
            ),
        )
