from __future__ import annotations

import dataclasses
import logging
import os
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.arg_groups.auto_kv_sizing import recorded_auto_kv_sizing
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_static_budget_bytes
from sglang.srt.mem_cache.kv_cache_configurator import mm_runtime_reservation_gb
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_utils.pool import graph_pool_borrow_enabled
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_mm,
    get_parallel,
    get_schedule,
    get_spec,
    pre_capture_activation_reserve_mb,
    speculative_step_reserve_mb,
)
from sglang.srt.utils.device import get_available_gpu_memory, get_device_memory_capacity

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

# Fixed margin on top of the measured worst-shape transient: allocator
# fragmentation across batch shapes, lazily allocated communication buffers,
# overlapped batches in flight and sampling variants the replays do not reach.
# 2 GiB costs under 1% of the KV pool on a 275 GB device.
POST_CAPTURE_FIXED_MARGIN_GB = 2.0


def allocator_expandable_segments() -> bool:
    """Whether the CUDA caching allocator was configured with expandable segments."""
    conf = ",".join(
        os.environ.get(name, "")
        for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    )
    return "expandable_segments:True" in conf


def is_post_capture_kv_active(
    *,
    server_args: ServerArgs,
    is_draft_worker: bool,
    spec_algorithm: SpeculativeAlgorithm,
    token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator],
) -> bool:
    if is_draft_worker:
        # A dflash-family draft pool is indexed by the target's token ids, so it
        # follows the target pool's post-capture backing. A draft KV ring is a
        # fixed pool indexed by request slot instead.
        return (
            spec_algorithm.is_dflash_family()
            and not get_spec().speculative_dflash_draft_kv_ring
            and token_to_kv_pool_allocator.get_kvcache().post_capture_active
        )
    return recorded_auto_kv_sizing(server_args).active and current_platform.is_cuda()


class PostCaptureKVResize(msgspec.Struct, frozen=True, kw_only=True):
    max_total_num_tokens: int
    full_max_total_num_tokens: Optional[int]
    swa_max_total_num_tokens: Optional[int]
    unified_memory_pool_bytes: Optional[int]
    capped_max_running_requests: Optional[int]


def _dsa_indexer_logits_reserve_bytes(model_runner: ModelRunner) -> int:
    """Bytes of the largest DSA indexer logits chunk, 0 for models without one."""
    if not any(isinstance(module, Indexer) for module in model_runner.model.modules()):
        return 0
    return mqa_logits_static_budget_bytes(device_index=torch.cuda.current_device())


def scale_pool_config(config: MemoryPoolConfig, scale: int) -> MemoryPoolConfig:
    """``config`` with its token counts scaled by ``scale`` (1 returns it as is)."""
    if scale == 1:
        return config
    scaled = {
        name: getattr(config, name) * scale
        for name in (
            "max_total_num_tokens",
            "full_max_total_num_tokens",
            "swa_max_total_num_tokens",
        )
        if getattr(config, name) is not None
    }
    return dataclasses.replace(config, **scaled)


def compute_post_capture_kv_resize(
    model_runner: ModelRunner,
    *,
    draft_runners: tuple[ModelRunner, ...] = (),
) -> PostCaptureKVResize:
    """Resize the KV pool after capture and return the new sizes for the
    orchestrator to assign. Takes the live ModelRunner because it reads
    post-capture GPU memory + the pool objects it must resize in place."""
    pool = model_runner.token_to_kv_pool
    torch.cuda.synchronize()
    solo_join = get_exec().moe.is_ep_offset_joiner  # No WORLD peers.
    free_gb = get_available_gpu_memory(
        model_runner.device,
        model_runner.gpu_id,
        distributed=not solo_join and get_parallel().launch_world_size > 1,
        cpu_group=get_parallel().world_group.cpu_group,
    )
    # The free reading above empties the cache first, so the replays' blocks
    # are back in it; keep their size plus a fixed margin for the shapes the
    # replays do not reach. (An explicit --mem-fraction-static never reaches
    # post-capture sizing.)
    headroom_gb = (
        model_runner.post_capture_transient_bytes / (1 << 30)
        + POST_CAPTURE_FIXED_MARGIN_GB
    )
    base_headroom_gb = headroom_gb
    decode_cuda_graph_config = get_exec().graph.cuda_graph_config.decode
    decode_max_bs = int(
        model_runner.post_capture_decode_max_bs or decode_cuda_graph_config.max_bs or 0
    )
    running_requests = int(model_runner.max_running_requests or decode_max_bs or 1)
    eager_decode_gap = (
        get_disagg().disaggregation_mode != "prefill"
        and decode_cuda_graph_config.backend != Backend.DISABLED
        and decode_max_bs < running_requests
    )
    if eager_decode_gap:
        logger.warning(
            "Post-capture KV sizing: decode CUDA graph max_bs=%d < "
            "max_running_requests=%d; reserving activation headroom",
            decode_max_bs,
            running_requests,
        )
    # Breakable prefill graphs replay any request count
    # (PrefillCudaGraphRunner.can_run_graph), so a mamba-like model's prefill
    # does not fall back to eager and the measured worst-shape transient covers
    # it; Full prefill graphs have fixed request slots that batches can exceed.
    mamba_prefill_eager_tail = (
        mambaish_config(model_runner.model_config) is not None
        and get_exec().graph.cuda_graph_config.prefill.backend != Backend.BREAKABLE
    )
    if eager_decode_gap or mamba_prefill_eager_tail:
        prefill_max_requests = get_schedule().prefill_max_requests
        request_slots = get_exec().graph.cuda_graph_config.prefill.full_prefill_max_req
        # Every prefill batch fits a captured bucket when batches are capped at the
        # request slots; the configured headroom then covers the eager tail.
        capped_full_prefill_role = (
            get_disagg().disaggregation_mode == "prefill"
            and get_exec().graph.cuda_graph_config.prefill.backend == Backend.FULL
            and get_schedule().max_mamba_cache_size is not None
            and prefill_max_requests is not None
            and request_slots is not None
            and prefill_max_requests <= request_slots
        )
        if not capped_full_prefill_role:
            headroom_gb = max(
                headroom_gb,
                pre_capture_activation_reserve_mb(
                    get_device_memory_capacity(model_runner.device)
                )
                / 1024,
            )
    if model_runner.post_capture_unreplayable_shapes:
        # A worst shape that cannot replay a graph runs eagerly when served.
        headroom_gb = max(
            headroom_gb,
            pre_capture_activation_reserve_mb(
                get_device_memory_capacity(model_runner.device)
            )
            / 1024,
        )
    if (
        model_runner.spec_algorithm.is_speculative()
        and get_disagg().disaggregation_mode != "prefill"
    ):
        # The warmup replays only the target verify and prefill graphs. Draft
        # forwards and the speculative step between graphs run outside them.
        headroom_gb = max(headroom_gb, speculative_step_reserve_mb() / 1024)
    if not graph_pool_borrow_enabled():
        # Borrowing serves the sampling temporaries out of idle graph storage;
        # without it they need real headroom the KV pool must not claim.
        headroom_gb = max(
            headroom_gb,
            model_runner.sampling_prewarm_result.sampling_headroom_bytes / (1 << 30),
        )
    logger.info(
        "Post-capture KV sizing: headroom %.2f GB (%.2f GB from measured "
        "transient + fixed margin)",
        headroom_gb,
        base_headroom_gb,
    )
    if not allocator_expandable_segments():
        logger.info(
            "Post-capture KV sizing: expandable_segments is off, so the caching "
            "allocator may keep about one extend step of freed blocks cached "
            "while serving. A larger headroom does not avoid that; it only "
            "shrinks the KV pool. Consider "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (not compatible "
            "with Mooncake over EFA or with CUDA IPC sharing of the weight cache)."
        )
    mm_reservation_gb = mm_runtime_reservation_gb(
        is_multimodal=model_runner.model_config.is_multimodal,
        mm_feature_transport=get_mm().mm_feature_transport,
    )
    # Sequential target/draft forwards reuse workspace at unchanged capacities.
    canary_workspace_bytes = max(
        (
            runner.canary_manager.per_forward_workspace_bytes()
            for runner in (model_runner, *draft_runners)
            if runner.canary_manager is not None
        ),
        default=0,
    )
    # The DSA indexer scores query rows against the whole prefix into an fp32
    # logits scratch that lives outside every pool and graph. Its row chunking
    # caps the scratch at mqa_logits_static_budget_bytes; the worst-shape replay
    # runs a short context and does not reach that cap, so reserve it here.
    indexer_logits_bytes = _dsa_indexer_logits_reserve_bytes(model_runner)
    if indexer_logits_bytes:
        logger.info(
            "Post-capture KV sizing: DSA indexer logits reserve %.2f GB",
            indexer_logits_bytes / (1 << 30),
        )
    # Drafts take the target's token count; the target cell already charges their
    # bytes. A draft that aliases the target pool is finalized once, as the target.
    owners = {id(pool.backing_owner)}
    draft_pools = []
    for runner in draft_runners:
        draft_pool = runner.token_to_kv_pool
        if not draft_pool.post_capture_active:
            continue
        owner_id = id(draft_pool.backing_owner)
        if owner_id not in owners:
            owners.add(owner_id)
            draft_pools.append(
                (draft_pool, runner.kv_cache_configurator.loc_space_scale)
            )
    budget_bytes = (
        int(max(0.0, free_gb - headroom_gb - mm_reservation_gb) * (1 << 30))
        + pool.post_capture_backed_bytes
        + sum(draft_pool.post_capture_backed_bytes for draft_pool, _ in draft_pools)
        - canary_workspace_bytes
        - indexer_logits_bytes
    )
    config = model_runner.kv_cache_configurator.config_from_budget(
        budget_bytes, cap_tokens=model_runner.max_total_num_tokens
    )
    pool.finalize_backing(config)
    for draft_pool, loc_scale in draft_pools:
        # A draft spanning the DCP-widened id space holds loc_scale rows per
        # target row (KVCacheConfigurator._derive_pool_sizes).
        draft_pool.finalize_backing(scale_pool_config(config, loc_scale))
    model_runner.token_to_kv_pool_allocator.resize(config)
    model_runner.req_to_token_pool.reset_aux_cache_allocator()
    if canary_workspace_bytes:
        logger.info(
            "Post-capture KV sizing: KV-canary per-forward workspace %.2f GB",
            canary_workspace_bytes / (1 << 30),
        )

    capped_max_running_requests = None
    if model_runner.max_running_requests is not None:
        # Re-calculate max_running_requests for the now smaller pool
        capped_reqs = min(
            model_runner.max_running_requests,
            model_runner.kv_cache_configurator.resolve_max_num_reqs(
                config.max_total_num_tokens
            ),
        )
        if capped_reqs < model_runner.max_running_requests:
            logger.warning(
                "Post-capture KV sizing: max_running_requests %d -> %d",
                model_runner.max_running_requests,
                capped_reqs,
            )
            capped_max_running_requests = capped_reqs
    # Two-line summary mirroring the pre-capture pool logs: the resized pool
    # shape (cf. "Use sliding window memory pool") then its backed KV footprint
    # and post-resize free memory (cf. "KV Cache is allocated" + "Memory pool end").
    # Non-hybrid pools leave the full/swa splits unset, so fall back to the single
    # total for the full-layer count.
    full_layer_tokens = (
        config.full_max_total_num_tokens
        if config.full_max_total_num_tokens is not None
        else config.max_total_num_tokens
    )
    swa_layer_tokens = config.swa_max_total_num_tokens or 0
    logger.info(
        "Post-capture KV sizing: full_layer_tokens=%d, swa_layer_tokens=%d",
        full_layer_tokens,
        swa_layer_tokens,
    )
    logger.info(
        "Post-capture KV sizing: KV cache allocated. dtype: %s, #tokens: %d, "
        "KV size: %.2f GB, avail mem=%.2f GB",
        pool.dtype,
        config.max_total_num_tokens,
        pool.post_capture_backed_bytes / (1 << 30),
        get_available_gpu_memory(model_runner.device, model_runner.gpu_id),
    )
    for draft_pool, _ in draft_pools:
        logger.info(
            "Post-capture KV sizing: draft KV cache allocated. dtype: %s, "
            "#tokens: %d, KV size: %.2f GB",
            draft_pool.dtype,
            draft_pool.size,
            draft_pool.post_capture_backed_bytes / (1 << 30),
        )
    return PostCaptureKVResize(
        max_total_num_tokens=config.max_total_num_tokens,
        full_max_total_num_tokens=config.full_max_total_num_tokens,
        swa_max_total_num_tokens=config.swa_max_total_num_tokens,
        unified_memory_pool_bytes=config.unified_memory_pool_bytes,
        capped_max_running_requests=capped_max_running_requests,
    )
