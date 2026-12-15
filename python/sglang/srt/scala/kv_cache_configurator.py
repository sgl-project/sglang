# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA pool selection with native KV cache construction and sizing.

Every override delegates with an explicit ``KVCacheConfigurator.<method>(self,
...)`` call: these methods are also driven unbound on stand-in objects, where
zero-argument ``super()`` cannot resolve.
"""

from __future__ import annotations

import logging

# Imported for its side effect: it registers the SCALA prefix-cache backend in
# this process, before the scheduler builds its tree cache.
import sglang.srt.scala.tree_cache  # noqa: F401
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    KVCache,
    MHATokenToKVPool,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_track_grid,
)
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.build import check_scala_prefill_graph_extend
from sglang.srt.scala.dense_pool import SCALA_ARENA_COUNT, ScalaDenseMHATokenToKVPool
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridReqToTokenPool,
    ScalaKimiK3HybridReqToTokenPool,
    ScalaKimiK3MLATokenToKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    KIMI_ARENA_COUNT,
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    check_kimi_linear_48b_config,
    is_kimi_linear_48b_architecture,
    kda_resident_layer_ids,
    mla_arena_count,
    mla_resident_layer_ids,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    check_kimi_k3_config,
    is_kimi_k3_architecture,
    kimi_k3_mla_resident_layer_ids,
    kimi_k3_resident_layer_ids,
)
from sglang.srt.scala.membership import attach_membership_ledger
from sglang.srt.scala.qwen38 import (
    QWEN38_27B_GDN_LAYER_IDS,
    QWEN38_GDN_ARENA_COUNT,
    check_qwen38_27b_config,
)

logger = logging.getLogger(__name__)

_NATIVE_MHA_POOL_REQUIRED = "SCALA MVP requires the native dense MHA KV pool"


def state_hbm_bytes_delta(*, cache_params, resident_layers) -> int:
    """Signed per-slot gap between the state a slot holds in HBM and SGLang's
    all-layer charge. A slot holds the resident layers plus the streamed
    layers' arenas, which can exceed the layer count (19 residents + 2 = 21)."""
    layer_ids = tuple(cache_params.layers)
    # Counted, not validated: the selection may also name another family's layers.
    resident_count = len(set(resident_layers or ()).intersection(layer_ids))
    if resident_count == len(layer_ids):
        # All-resident state uses the native pool.
        return 0
    arena_count = (
        QWEN38_GDN_ARENA_COUNT
        if layer_ids == QWEN38_27B_GDN_LAYER_IDS
        else KIMI_ARENA_COUNT
    )
    per_layer = cache_params.mamba_cache_per_req // len(layer_ids)
    return per_layer * (resident_count + arena_count) - cache_params.mamba_cache_per_req


def token_hbm_layer_count(*, hf_config, layer_count: int, resident_layers) -> int:
    """Full-attention layers whose rows a token holds in HBM: the streamed
    layers' arenas plus one native arena per resident MLA layer."""
    if is_kimi_k3_architecture(hf_config):
        resident_count = len(kimi_k3_mla_resident_layer_ids(resident_layers))
    elif is_kimi_linear_48b_architecture(hf_config):
        resident_count = len(mla_resident_layer_ids(resident_layers))
    else:
        return SCALA_ARENA_COUNT
    streamed_count = layer_count - resident_count
    if not streamed_count:
        return resident_count
    return resident_count + mla_arena_count(streamed_count, layer_count=layer_count)


class ScalaKVCacheConfigurator(KVCacheConfigurator):
    def get_hybrid_req_pool_class(self) -> type[HybridReqToTokenPool]:
        hf_config = self.model_config.hf_config
        if is_kimi_k3_architecture(hf_config):
            check_kimi_k3_config(hf_config)
            if len(
                kimi_k3_resident_layer_ids(get_memory().scala_resident_layers)
            ) < len(KIMI_K3_KDA_LAYER_IDS):
                return ScalaKimiK3HybridReqToTokenPool
            return HybridReqToTokenPool
        if is_kimi_linear_48b_architecture(hf_config):
            check_kimi_linear_48b_config(hf_config)
            if len(kda_resident_layer_ids(get_memory().scala_resident_layers)) < len(
                KIMI_LINEAR_48B_KDA_LAYER_IDS
            ):
                return ScalaHybridReqToTokenPool
            # Every KDA layer is resident: SGLang's own pool holds all the state.
            return HybridReqToTokenPool
        check_qwen38_27b_config(hf_config)
        return ScalaHybridReqToTokenPool

    def get_hybrid_mamba_decode_req_pool_class(self) -> type[HybridReqToTokenPool]:
        from sglang.srt.scala.decode import ScalaHybridMambaDecodeReqToTokenPool

        return ScalaHybridMambaDecodeReqToTokenPool

    def get_hybrid_linear_kv_pool_class(self) -> type[HybridLinearKVPool]:
        return ScalaHybridLinearKVPool

    def _resolve_kv_pool_class(self, *, kind, default: type) -> type:
        pool_cls = KVCacheConfigurator._resolve_kv_pool_class(
            self, kind=kind, default=default
        )
        hf_config = self.model_config.hf_config
        if kind == "mha" and not self.use_mla_backend:
            if pool_cls is not MHATokenToKVPool:
                raise ValueError(_NATIVE_MHA_POOL_REQUIRED)
            if self.mambaish_config:
                check_qwen38_27b_config(hf_config)
            return ScalaDenseMHATokenToKVPool
        if kind == "mla" and self.use_mla_backend and self.mambaish_config:
            if is_kimi_k3_architecture(hf_config):
                check_kimi_k3_config(hf_config)
                return ScalaKimiK3MLATokenToKVPool
            check_kimi_linear_48b_config(hf_config)
            return ScalaKimiMLATokenToKVPool
        # SGLang resolves all three kinds for every model; the others pass through.
        return pool_cls

    def _build_mha_kv_pool(
        self, *, max_total_num_tokens: int, mha_pool_class: type, quant_method=None
    ) -> KVCache:
        # Each of these makes SGLang build a pool other than ``mha_pool_class``.
        if (
            self.kv_cache_dtype_str == "mxfp8"
            or get_schedule().prefill_only_disable_kv_cache
            or self.kv_shard_rank is not None
        ):
            raise ValueError(_NATIVE_MHA_POOL_REQUIRED)
        return KVCacheConfigurator._build_mha_kv_pool(
            self,
            max_total_num_tokens=max_total_num_tokens,
            mha_pool_class=mha_pool_class,
            quant_method=quant_method,
        )

    def _build_hybrid_linear_kv_pool(
        self,
        *,
        max_total_num_tokens: int,
        req_to_token_pool,
        state_pool,
        mha_pool_class: type,
        mla_pool_class: type,
        dsa_pool_class: type,
    ) -> KVCache:
        # Both replace the full-attention pool class SCALA resolved.
        if is_deepseek_dsa(self.model_config.hf_config):
            raise ValueError("SCALA does not support DSA sparse-attention KV pools")
        if self.kv_cache_dtype_str == "mxfp8":
            raise ValueError(_NATIVE_MHA_POOL_REQUIRED)
        return KVCacheConfigurator._build_hybrid_linear_kv_pool(
            self,
            max_total_num_tokens=max_total_num_tokens,
            req_to_token_pool=req_to_token_pool,
            state_pool=state_pool,
            mha_pool_class=mha_pool_class,
            mla_pool_class=mla_pool_class,
            dsa_pool_class=dsa_pool_class,
        )

    def _build_token_to_kv_pool_allocator(self, **kwargs) -> BaseTokenToKVPoolAllocator:
        native = KVCacheConfigurator._build_token_to_kv_pool_allocator(self, **kwargs)
        if kwargs["token_to_kv_pool_allocator"] is not None:
            # A draft worker reuses the target's allocator.
            return native
        # Exact type: platform, page-size-1, SWA, HiSparse, NPU and
        # page-interleave allocators have no host page shadow.
        if type(native) is not PagedTokenToKVPoolAllocator:
            raise ValueError("SCALA requires the paged KV allocator")
        return ScalaPagedTokenToKVPoolAllocator(
            native.size,
            page_size=native.page_size,
            dtype=native.dtype,
            device=native.device,
            kvcache=native.get_kvcache(),
            need_sort=native.need_sort,
        )

    def _init_pools(
        self,
        *,
        sizes,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        sparse_kv_hbm_sizing=None,
    ):
        check_scala_prefill_graph_extend(self.model_config.hf_config)
        if get_memory().enable_unified_memory:
            raise ValueError("SCALA does not support the unified memory pool")
        pools = KVCacheConfigurator._init_pools(
            self,
            sizes=sizes,
            sparse_kv_hbm_sizing=sparse_kv_hbm_sizing,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        if not self.is_draft_worker:
            self._attach_scala_ledger(
                pools.token_to_kv_pool_allocator, pools.req_to_token_pool
            )
        return pools

    def _attach_scala_ledger(self, allocator, req_to_token_pool) -> None:
        """SCALA host membership ledger: shared by the scheduler hooks and the engine."""
        tracked = isinstance(req_to_token_pool, ScalaHybridReqToTokenPool)
        checkpoints = get_exec().mamba.enable_mamba_extra_buffer
        attach_membership_ledger(
            allocator,
            track_request_slots=tracked,
            dcp_size=get_parallel().attn_dcp_size,
            dcp_rank=get_parallel().attn_dcp_rank,
            mamba_cache_chunk_size=mamba_cache_chunk_size() if checkpoints else 0,
            mamba_track_interval=(
                mamba_track_grid(allocator.page_size) if checkpoints else 0
            ),
            request_table=req_to_token_pool if tracked else None,
        )

    def config_from_budget(self, budget_bytes: int, *, cap_tokens=None):
        # Local import avoids a pool_configurator import cycle.
        from sglang.srt.model_executor.pool_configurator import (
            create_memory_pool_configurator,
        )

        config = KVCacheConfigurator.config_from_budget(
            self, budget_bytes, cap_tokens=cap_tokens
        )
        requested = get_schedule().max_total_tokens
        if requested is None:
            return config
        if cap_tokens is not None:
            requested = min(requested, cap_tokens)
        if requested <= config.max_total_num_tokens:
            return config
        layer_count = (
            self.layer_info.num_effective_layers
            if self.mambaish_config is None
            else len(self.mambaish_config.full_attention_layer_ids)
        )
        hbm_layers = token_hbm_layer_count(
            hf_config=self.model_config.hf_config,
            layer_count=layer_count,
            resident_layers=get_memory().scala_resident_layers,
        )
        # The profiled count prices every layer of a row in HBM. HBM holds only
        # hbm_layers of them, so the same budget fits proportionally more rows.
        hbm_fit_tokens = config.max_total_num_tokens * layer_count // hbm_layers
        if requested > hbm_fit_tokens:
            logger.warning(
                "SCALA: max_total_tokens=%d exceeds the %d tokens whose HBM rows "
                "(%d of %d layers) fit the budget; using that value instead.",
                requested,
                hbm_fit_tokens,
                hbm_layers,
                layer_count,
            )
            requested = hbm_fit_tokens
        if requested <= config.max_total_num_tokens:
            return config
        logger.info(
            "SCALA: max_total_tokens=%d exceeds the HBM-profiled value %d; "
            "sizing the canonical host pool to the requested value.",
            requested,
            config.max_total_num_tokens,
        )
        return create_memory_pool_configurator(
            self
        ).calculate_pool_sizes_from_max_tokens(requested, get_schedule().page_size)

    def _handle_max_mamba_cache(self, total_rest_memory):
        delta = state_hbm_bytes_delta(
            cache_params=self.mambaish_config.mamba2_cache_params,
            resident_layers=get_memory().scala_resident_layers,
        )
        if get_schedule().max_mamba_cache_size is None:
            # A slot count solved from HBM at the arena share would size the
            # canonical host copy from device memory; only an explicit pool
            # is charged below SGLang's all-layer cost.
            delta = max(0, delta)
        # SGLang charges this field to every state slot, in the solve and in
        # the final subtraction.
        previous = self.extra_mamba_cache_bytes_per_req
        self.extra_mamba_cache_bytes_per_req = previous + delta
        try:
            return KVCacheConfigurator._handle_max_mamba_cache(self, total_rest_memory)
        finally:
            self.extra_mamba_cache_bytes_per_req = previous
