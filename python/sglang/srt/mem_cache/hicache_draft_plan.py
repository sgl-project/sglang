from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from sglang.srt.configs.model_config import uses_compressed_kv_attention
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


class HiCacheDraftMode(str, Enum):
    NONE = "none"
    FUSED = "fused"
    PACKED = "packed"
    SIDECAR = "sidecar"


@dataclass(frozen=True, slots=True)
class HiCacheDraftPlan:
    mode: HiCacheDraftMode = HiCacheDraftMode.NONE
    device_pools: tuple[object, ...] = ()
    mamba_pools: tuple[object, ...] = ()

    @property
    def packed_device_pools(self) -> tuple[object, ...]:
        return self.device_pools if self.mode == HiCacheDraftMode.PACKED else ()


def _can_pack_hicache_mtp(
    spec_algorithm: SpeculativeAlgorithm,
    draft_runners: tuple[ModelRunner, ...],
    *,
    target_pool,
) -> bool:
    is_nextn_mtp = (
        spec_algorithm.is_eagle()
        and not spec_algorithm.is_eagle3()
        and all(
            runner.model_config.num_nextn_predict_layers for runner in draft_runners
        )
    )
    is_dspark_compressed_kv = (
        spec_algorithm.is_dspark()
        and uses_compressed_kv_attention(draft_runners[0].model_config.hf_config)
    )
    if not (is_nextn_mtp or is_dspark_compressed_kv):
        return False
    memory = get_memory()
    uses_host_pool = memory.enable_hierarchical_cache or (
        not memory.enable_unified_cache_external_linker
        and get_disagg().disaggregation_decode_retraction_backup == "host_pool"
    )
    if not uses_host_pool:
        return True
    draft_pools = tuple(runner.token_to_kv_pool for runner in draft_runners)
    from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    # A BF16 draft cannot share the target's packed FP8 host rows. The
    # direct linker registers device buffers with their individual strides.
    if isinstance(target_pool, SparseMqaTokenToKVPool):
        return memory.enable_unified_cache_external_linker or all(
            pool.dtype == target_pool.dtype for pool in draft_pools
        )
    if _packed_swa_rows_match_target(target_pool, draft_pools):
        return True
    logger.info("HiCache draft SWA page size differs from target; using DRAFT_SWA.")
    return False


def _packed_swa_rows_match_target(target_pool, draft_pools) -> bool:
    """Whether every packed draft SWA row fits the target SWA host pages.

    A DSpark draft keeps its own architecture: a V4 draft under a V4.1 target
    has 608 B rows against the target's 544 B pages, so it needs a DRAFT_SWA
    sidecar instead of the target's packed SWA rows.
    """
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if not isinstance(target_pool, DeepSeekV4TokenToKVPool):
        return True
    target_swa = target_pool.swa_kv_pool
    if target_swa is None:
        return True
    target_row_bytes = target_swa.paged_buffer_info().page_bytes
    for draft in draft_pools:
        if not isinstance(draft, DeepSeekV4TokenToKVPool):
            continue
        draft_swa = draft.swa_kv_pool
        if draft_swa is None:
            continue
        if draft_swa.paged_buffer_info().page_bytes != target_row_bytes:
            return False
    return True


def _check_hicache_draft_dcp_layout(
    mode: HiCacheDraftMode, draft_pools: tuple[object, ...]
) -> None:
    """Under DCP, packed host rows translate a draft with the target's owner
    rule, while a sidecar mirrors it untranslated. A DSA draft pool records
    which of the two layouts it has, so refuse a plan that reads the other."""
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    dsa_pools = [pool for pool in draft_pools if isinstance(pool, DSATokenToKVPool)]
    if not dsa_pools or get_parallel().attn_dcp_size <= 1:
        return
    if mode == HiCacheDraftMode.PACKED and any(p.dcp_replicated for p in dsa_pools):
        raise NotImplementedError(
            "HiCache packs this DSA MTP draft into the target's DCP-sharded "
            "host rows, but its device KV pool is replicated across the DCP "
            "group. The draft KV must shard like the target."
        )
    if mode == HiCacheDraftMode.SIDECAR and not all(
        p.dcp_replicated for p in dsa_pools
    ):
        raise NotImplementedError(
            "HiCache mirrors this DSA draft in an untranslated sidecar, but its "
            "device KV pool is DCP-sharded. Only a packed NextN MTP draft "
            "shares the target's DCP translation."
        )


def build_hicache_draft_plan(
    target_model_runner: ModelRunner,
    draft_runners: tuple[ModelRunner, ...],
) -> HiCacheDraftPlan:
    spec_algorithm = target_model_runner.spec_algorithm
    if not (
        get_memory().enable_hierarchical_cache
        or get_memory().enable_unified_cache_external_linker
        or get_disagg().disaggregation_decode_retraction_backup == "host_pool"
    ):
        return HiCacheDraftPlan()

    target_pool = target_model_runner.token_to_kv_pool
    draft_runners = tuple(
        runner
        for runner in draft_runners
        if runner.token_to_kv_pool is not None
        and runner.token_to_kv_pool is not target_pool
    )
    if not draft_runners:
        return HiCacheDraftPlan()
    draft_pools = tuple(runner.token_to_kv_pool for runner in draft_runners)
    if any(runner.runner_ids.is_fused_draft for runner in draft_runners):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            validate_fused_hicache_draft,
        )

        validate_fused_hicache_draft(
            target_config=target_model_runner.kv_cache_configurator,
            draft_device_pools=draft_pools,
        )
        # The target's page envelopes already carry every draft layer.
        # Packing or adding a sidecar would back up the same bytes twice.
        return HiCacheDraftPlan(mode=HiCacheDraftMode.FUSED, device_pools=draft_pools)
    if _can_pack_hicache_mtp(
        spec_algorithm,
        draft_runners,
        target_pool=target_model_runner.token_to_kv_pool,
    ):
        _check_hicache_draft_dcp_layout(HiCacheDraftMode.PACKED, draft_pools)
        target_mamba_pool = target_model_runner.token_to_kv_pool.layer_router.part_view(
            STATE_PART
        )
        draft_mamba_pools = tuple(
            runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
            for runner in draft_runners
        )
        # Shared state is already backed up with the target. Separate
        # draft state follows the target's Mamba slot indices.
        packed_mamba_pools: tuple[object, ...] = ()
        if any(
            pool is not None and pool is not target_mamba_pool
            for pool in draft_mamba_pools
        ):
            assert target_mamba_pool is not None, (
                "Packed draft state requires target Mamba slot indices"
            )
            assert all(
                pool is not None and pool is not target_mamba_pool
                for pool in draft_mamba_pools
            ), "Packed MTP requires separate state for every draft layer"
            packed_mamba_pools = draft_mamba_pools
        return HiCacheDraftPlan(
            mode=HiCacheDraftMode.PACKED,
            device_pools=draft_pools,
            mamba_pools=packed_mamba_pools,
        )

    if get_memory().enable_unified_cache_external_linker and len(draft_pools) > 1:
        raise NotImplementedError(
            "The external linker supports one non-packed draft KV pool."
        )

    # Preserve the legacy non-packed HiCache behavior: multi-layer
    # EAGLE registers only the first draft runner as the sidecar.
    sidecar_pools = draft_pools[:1]
    _check_hicache_draft_dcp_layout(HiCacheDraftMode.SIDECAR, sidecar_pools)
    return HiCacheDraftPlan(
        mode=HiCacheDraftMode.SIDECAR,
        device_pools=sidecar_pools,
    )
