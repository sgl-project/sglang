# SPDX-License-Identifier: Apache-2.0
"""HiCache L3 storage in remote DRAM pools served over NVLink/NIXL (``--hicache-storage-backend nixl_dram``; v2).

The object layout, key names and batching remain 100% compatible with ``MooncakeStore`` and ``HiCacheStorage``:
  - Wires read-path ``batch_exists`` / ``batch_exists_v2`` vs write-path ``batch_set_v2`` / ``batch_set_v1`` so
    ``reuse_lookup_lease`` (``pin_on_lookup``) pins ONLY on read probes (never on writes) and immediately releases
    unconsumed pins on 0-hit probes.
  - Formats ``extra_info.prefix_keys`` using the exact KV + sidecar key naming of ``MooncakeStore`` and forwards
    them to ``NixlDramClient.batch_get_into(..., prefix_keys=...)`` for eviction-gated prefix-head refresh
    (0% overhead when L3 shards are under capacity).
"""

import dataclasses
import logging
import threading
from typing import Any, List, Optional, Sequence

try:
    import msgspec
except ImportError:
    msgspec = None

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    SidecarPoolSpec,
    disabled_l3_layout,
)
from sglang.srt.mem_cache.pool_host import HostKVCache
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
    MooncakeStore,
)
from sglang.srt.mem_cache.storage.nixl_dram.nixl_dram_client import (
    NixlDramClient,
    NixlDramConfig,
)

logger = logging.getLogger(__name__)


def resolve_nvlink_device(
    config: NixlDramConfig, engine_gpu_id: Optional[int]
) -> NixlDramConfig:
    """The nvlink transport must import with the GPU this engine process runs on: return the settings with that
    device, and refuse settings that name another one (a stage importing with a neighbour's GPU would create a
    context there)."""
    if config.transport != "nvlink":
        return config
    if engine_gpu_id is None:
        raise ValueError(
            "nixl_dram_transport nvlink needs the engine's GPU (runtime context gpu_id is not set)"
        )
    if config.nvlink_device not in (-1, engine_gpu_id):
        raise ValueError(
            f"nixl_dram_nvlink_device {config.nvlink_device} is not this process's GPU {engine_gpu_id}"
        )
    if msgspec is not None and isinstance(config, msgspec.Struct):
        return msgspec.structs.replace(config, nvlink_device=engine_gpu_id)
    return dataclasses.replace(config, nvlink_device=engine_gpu_id)


class HiCacheNixlDram(MooncakeStore):
    def __init__(
        self,
        storage_config: Optional[HiCacheStorageConfig] = None,
        mem_pool: Optional[HostKVCache] = None,
        client: Optional[NixlDramClient] = None,
    ):
        MooncakeBaseStore.__init__(self)
        extra_config = (storage_config.extra_config if storage_config else None) or {}
        self.config = NixlDramConfig.load(extra_config)
        if client is None and self.config.transport == "nvlink":
            from sglang.srt.runtime_context import get_device

            self.config = resolve_nvlink_device(
                config=self.config, engine_gpu_id=get_device().gpu_id
            )
        self.store = client if client is not None else NixlDramClient(self.config)
        self._op_tls = threading.local()

        self._replicate_config_cls = None
        self._supports_group_ids = False
        self._supports_session_ids = False
        self.enable_group_semantics = False
        self._use_group_semantics = False
        self.dcp_size = storage_config.dcp_size if storage_config is not None else 1

        prefix_parts = []
        if extra_config.get("extra_backend_tag") is not None:
            prefix_parts.append(str(extra_config["extra_backend_tag"]))
        if storage_config is not None and storage_config.model_name:
            prefix_parts.append("-".join(storage_config.model_name.split("/")))
        if self.dcp_size > 1:
            prefix_parts.append(
                f"tp{storage_config.tp_size}_dcp{self.dcp_size}"
                f"_page{storage_config.logical_page_size}"
                f"_pp{storage_config.pp_size}_cp{storage_config.attn_cp_size}"
            )
        self.config_prefix = "_".join(prefix_parts) if prefix_parts else None

        self.storage_config = storage_config
        if storage_config is not None:
            self.local_rank = storage_config.tp_rank
            self.is_mla_backend = storage_config.is_mla_model
            self.pp_rank = storage_config.pp_rank
            self.pp_size = storage_config.pp_size
            self.attn_cp_rank = storage_config.attn_cp_rank
            self.attn_cp_size = storage_config.attn_cp_size
            self.enable_storage_metrics = storage_config.enable_storage_metrics
            self.should_split_heads = storage_config.should_split_heads
        else:
            self.local_rank = 0
            self.is_mla_backend = False
            self.pp_rank, self.pp_size = 0, 1
            self.attn_cp_rank, self.attn_cp_size = 0, 1
            self.enable_storage_metrics = False
            self.should_split_heads = False

        self.enable_pp = self.pp_size > 1
        if self.enable_pp:
            self.mha_suffix = f"{self.local_rank}_{self.pp_rank}"
            self.mla_suffix = f"{self.pp_rank}"
        else:
            self.mha_suffix = f"{self.local_rank}"
            self.mla_suffix = ""
        if self.dcp_size > 1:
            self.mla_suffix = f"dcp{storage_config.dcp_rank}_cp{self.attn_cp_rank}" + (
                f"_{self.pp_rank}" if self.enable_pp else ""
            )
        self.split_factor = 0
        if self.should_split_heads:
            self.split_factor = storage_config.tp_lcm_size // storage_config.tp_size
            base_rank = self.local_rank * self.split_factor
            ranks = [base_rank + i for i in range(self.split_factor)]
            self.mha_suffix = [
                f"{r}_{self.pp_rank}" if self.enable_pp else f"{r}" for r in ranks
            ]

        self.registered_pools = {}
        self.gb_per_page = None
        self.prefetch_pgs, self.backup_pgs = [], []
        self.prefetch_bandwidth, self.backup_bandwidth = [], []
        logger.info(
            "HiCache NIXL DRAM L3 backend: tp_rank %d pp_rank %d/%d, key prefix %s, MLA %s",
            self.local_rank,
            self.pp_rank,
            self.pp_size,
            self.config_prefix,
            self.is_mla_backend,
        )

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self._set_page_units(mem_pool_host)
        super().register_mem_pool_host(mem_pool_host)

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        self._set_page_units(host_pool)
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

    def _set_page_units(self, pool):
        page_size = getattr(pool, "page_size", 0)
        if not self.config.reg_chunk_mib or not page_size:
            return
        buffers = [
            getattr(pool, "kv_buffer", None),
            *self._iter_host_pool_buffers(pool),
        ]
        self.store.set_page_units(
            {
                b.data_ptr(): page_size * b.stride(0) * b.element_size()
                for b in buffers
                if b is not None and b.dim() > 1 and b.is_contiguous()
            }
        )

    def describe_l3_object_layout(
        self,
        *,
        sidecar_pool_specs: Sequence[SidecarPoolSpec],
        swa_trailing_pages: Optional[int],
        page_size: int,
    ) -> dict:
        return disabled_l3_layout(
            "NIXL DRAM L3 objects are not visible outside the engine",
            backend="nixl_dram",
            page_size=page_size,
        )

    def _format_kv_prefix_keys(self, raw_keys: Sequence[str]) -> List[str]:
        tagged = self._tag_keys(list(raw_keys))
        if getattr(self, "unified_suffixes", None) is not None:
            return self._unified_object_keys(tagged)
        if self.is_mla_backend:
            return [f"{k}_{self.mla_suffix}_k" for k in tagged]
        if self.should_split_heads:
            out = []
            for k in tagged:
                for suffix in self.mha_suffix:
                    out.append(f"{k}_{suffix}_k")
                    out.append(f"{k}_{suffix}_v")
            return out
        out = []
        for k in tagged:
            out.append(f"{k}_{self.mha_suffix}_k")
            out.append(f"{k}_{self.mha_suffix}_v")
        return out

    def _format_prefix_keys(
        self,
        raw_prefix_keys: Optional[Sequence[str]],
        transfers: Optional[Sequence[PoolTransfer]] = None,
    ) -> Optional[List[str]]:
        if not raw_prefix_keys or not self.config.touch_prefix:
            return None
        if not transfers:
            return self._format_kv_prefix_keys(raw_prefix_keys)
        out: List[str] = []
        for transfer in transfers:
            if transfer.name == PoolName.KV:
                out.extend(self._format_kv_prefix_keys(raw_prefix_keys))
            elif hasattr(self, "_get_hybrid_page_component_keys"):
                comp_keys, _ = self._get_hybrid_page_component_keys(
                    list(raw_prefix_keys), transfer
                )
                out.extend(self._tag_keys(comp_keys))
        return out or None

    def _batch_exist(self, key_strs: List[str]) -> List[int]:
        for_write = bool(getattr(self._op_tls, "for_write", False))
        pin_for_read = bool(
            not for_write
            and getattr(self._op_tls, "in_read_exists", False)
            and self.config.reuse_lookup_lease
        )
        try:
            return self.store.batch_is_exist(
                key_strs, for_write=for_write, pin_for_read=pin_for_read
            )
        except TypeError:
            return self.store.batch_is_exist(key_strs)

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        prev = getattr(self._op_tls, "in_read_exists", False)
        self._op_tls.in_read_exists = True
        try:
            hit = super().batch_exists(keys, extra_info)
            if hit == 0 and not prev and hasattr(self.store, "release_lookup_leases"):
                self.store.release_lookup_leases()
            return hit
        finally:
            self._op_tls.in_read_exists = prev

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        # Release any stale unconsumed lookup leases from an earlier declined probe before probing anew
        if self.config.reuse_lookup_lease and hasattr(
            self.store, "release_lookup_leases"
        ):
            self.store.release_lookup_leases()
        prev = getattr(self._op_tls, "in_read_exists", False)
        self._op_tls.in_read_exists = True
        try:
            res = super().batch_exists_v2(keys, pool_transfers, extra_info)
            if res.kv_hit_pages == 0 and hasattr(self.store, "release_lookup_leases"):
                self.store.release_lookup_leases()
            return res
        finally:
            self._op_tls.in_read_exists = prev

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        raw_prefix = (
            getattr(extra_info, "prefix_keys", None) if extra_info is not None else None
        )
        self._op_tls.pending_prefix_keys = self._format_prefix_keys(raw_prefix, None)
        try:
            return super().batch_get_v1(keys, host_indices, extra_info)
        finally:
            self._op_tls.pending_prefix_keys = None

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        raw_prefix = (
            getattr(extra_info, "prefix_keys", None) if extra_info is not None else None
        )
        self._op_tls.pending_prefix_keys = self._format_prefix_keys(
            raw_prefix, transfers
        )
        try:
            return super().batch_get_v2(transfers, extra_info)
        finally:
            self._op_tls.pending_prefix_keys = None

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        prev = getattr(self._op_tls, "for_write", False)
        self._op_tls.for_write = True
        try:
            return super().batch_set_v1(keys, host_indices, extra_info)
        finally:
            self._op_tls.for_write = prev

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        prev = getattr(self._op_tls, "for_write", False)
        self._op_tls.for_write = True
        try:
            return super().batch_set_v2(transfers, extra_info)
        finally:
            self._op_tls.for_write = prev

    def _put_batch_zero_copy_impl(
        self,
        key_strs: List[str],
        buffer_ptrs: List[Any],
        buffer_sizes: List[Any],
        group_ids: Optional[List[str]] = None,
        session_ids: Optional[List[str]] = None,
    ) -> List[int]:
        return self.store.batch_put_from(key_strs, buffer_ptrs, buffer_sizes)

    def _get_batch_zero_copy_impl(
        self, key_strs: List[str], buffer_ptrs: List[Any], buffer_sizes: List[Any]
    ) -> List[int]:
        prefix_keys = getattr(self._op_tls, "pending_prefix_keys", None)
        if prefix_keys:
            try:
                return self.store.batch_get_into(
                    key_strs, buffer_ptrs, buffer_sizes, prefix_keys=prefix_keys
                )
            except TypeError:
                pass
        return self.store.batch_get_into(key_strs, buffer_ptrs, buffer_sizes)

    def close(self):
        self.store.close()
