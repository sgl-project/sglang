import logging
import os
import socket
from typing import Any, Dict, List, Optional

from sglang.srt.environ import envs
from sglang.srt.mem_cache.embedding_store import EmbeddingStore
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    DEFAULT_LOCAL_BUFFER_SIZE,
    DEFAULT_TENANT_ID,
    MooncakeBaseStore,
    MooncakeStoreConfig,
)

logger = logging.getLogger(__name__)


def _parse_bool_flag(val: Any, *, key: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean value for {key}: {val!r}")


def _resolve_route_ip(master_addr: Optional[str]) -> Optional[str]:
    if not master_addr or ":" not in master_addr:
        return None
    host, _, port_str = master_addr.rpartition(":")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, int(port_str)))
            return sock.getsockname()[0]
    except OSError:
        return None


def _load_mm_mooncake_dict(storage_config: Any = None) -> Optional[Dict[str, Any]]:
    if not isinstance(storage_config, dict):
        return None
    merged = {key: val for key, val in storage_config.items() if val is not None}
    if merged.get("master_server_address") or merged.get("client_server_address"):
        return merged
    return None


class MooncakeEmbeddingStore(MooncakeBaseStore, EmbeddingStore):
    def __init__(
        self,
        storage_config: Any = None,
    ):
        super().__init__()
        MooncakeDistributedStore = self._import_mooncake_store()
        self.store = MooncakeDistributedStore()
        self.config = self._load_config(storage_config)
        if self.config.enable_egm_store_pool:
            # The positional setup() below mounts an ordinary host segment, which
            # NVLink peers on other nodes cannot read.
            raise ValueError(
                "enable_egm_store_pool is supported only by the HiCache Mooncake "
                "store. Unset MOONCAKE_ENABLE_EGM_STORE_POOL (or the key in the "
                "Mooncake config file) for the multimodal embedding cache."
            )
        if self.config.master_server_address:
            os.environ.setdefault("MC_RPC_PROTOCOL", "tcp")
        setup_kwargs = {}
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_kwargs["tenant_id"] = self.config.tenant_id
        try:
            if self.config.master_server_address:
                ret_code = self.store.setup(
                    self.config.local_hostname,
                    self.config.metadata_server,
                    self.config.global_segment_size,
                    DEFAULT_LOCAL_BUFFER_SIZE,
                    self.config.protocol,
                    self.config.device_name,
                    self.config.master_server_address,
                    **setup_kwargs,
                )
            elif self.config.client_server_address:
                ret_code = self.store.setup_dummy(
                    DEFAULT_LOCAL_BUFFER_SIZE,
                    DEFAULT_LOCAL_BUFFER_SIZE,
                    self.config.client_server_address,
                    **setup_kwargs,
                )
            else:
                raise ValueError(
                    "Either master_server_address or client_server_address must be provided."
                )
        except TypeError as e:
            if "tenant_id" in setup_kwargs and "tenant_id" in str(e):
                raise RuntimeError(
                    "The installed Mooncake version does not support tenant_id "
                    "in MooncakeDistributedStore.setup(). Please upgrade "
                    "Mooncake to use non-default Mooncake tenants with SGLang."
                ) from e
            raise
        if ret_code != 0:
            raise RuntimeError(f"Failed to setup Mooncake Embedding Store: {ret_code}")

        logger.info(
            "Mooncake Embedding Store initialized successfully "
            "(master=%s, protocol=%s, global_segment_size=%d).",
            self.config.master_server_address,
            self.config.protocol,
            self.config.global_segment_size,
        )

    def _load_config(self, storage_config: Any = None) -> MooncakeStoreConfig:
        if isinstance(storage_config, MooncakeStoreConfig):
            return storage_config

        mm_cfg = _load_mm_mooncake_dict(storage_config)
        if mm_cfg is None:
            return super()._load_config(storage_config)

        resolved = dict(mm_cfg)
        local_hostname = resolved.get("local_hostname")
        if not local_hostname or local_hostname == "localhost":
            if (
                envs.MOONCAKE_LOCAL_HOSTNAME.is_set()
                and envs.MOONCAKE_LOCAL_HOSTNAME.get()
                and envs.MOONCAKE_LOCAL_HOSTNAME.get() != "localhost"
            ):
                local_hostname = envs.MOONCAKE_LOCAL_HOSTNAME.get()
            else:
                local_hostname = (
                    _resolve_route_ip(resolved.get("master_server_address"))
                    or envs.MOONCAKE_LOCAL_HOSTNAME.default
                )
        resolved["local_hostname"] = local_hostname
        if resolved.get("device_name") is None:
            resolved.pop("device_name", None)
        else:
            resolved["device_name"] = str(resolved["device_name"])
        if (
            "master_metrics_port" in resolved
            and resolved["master_metrics_port"] is not None
        ):
            resolved["master_metrics_port"] = int(resolved["master_metrics_port"])
        for bkey in ("check_server", "standalone_storage", "enable_ssd_offload"):
            if bkey in resolved and resolved[bkey] is not None:
                resolved[bkey] = _parse_bool_flag(resolved[bkey], key=bkey)
        raw_seg = resolved.get("global_segment_size")
        zero_seg = isinstance(raw_seg, (int, str)) and str(raw_seg).strip().lower() in (
            "0",
            "0b",
            "0kb",
            "0mb",
            "0gb",
        )
        if zero_seg:
            resolved.pop("global_segment_size", None)
        # Construct via load_from_extra_config so HiCache MOONCAKE_* env vars stay isolated.
        cfg = MooncakeStoreConfig.load_from_extra_config(resolved)
        if not envs.MOONCAKE_LOCAL_HOSTNAME.is_set() and not os.getenv(
            "LOCAL_HOSTNAME"
        ):
            cfg.local_hostname = local_hostname
        if zero_seg:
            cfg.global_segment_size = 0
        return cfg

    def export_client_config(self) -> Dict[str, Any]:
        return {
            "master_server_address": self.config.master_server_address,
            "client_server_address": self.config.client_server_address,
            "metadata_server": self.config.metadata_server,
            "protocol": self.config.protocol,
            "tenant_id": self.config.tenant_id,
        }

    def close(self) -> None:
        if self.store is not None:
            try:
                self._unregister_buffers()
                self.store.close()
            finally:
                self.store = None

    def get_key(self, mm_hash: str) -> str:
        return f"emb_{mm_hash}"

    def batch_get(
        self, hashes: List[str], ptrs: List[int], sizes: List[int]
    ) -> List[bool]:
        keys = [self.get_key(h) for h in hashes]
        results = self.store.batch_get_into(keys, ptrs, sizes)
        return [res > 0 for res in results]

    def batch_put(
        self, hashes: List[str], ptrs: List[int], sizes: List[int]
    ) -> List[bool]:
        return self._batch_put_with_lease(
            hashes, ptrs, sizes, self.store.batch_put_from
        )

    def _batch_put_with_lease(
        self,
        hashes: List[str],
        ptrs: List[Any],
        sizes: List[Any],
        put_fn,
        *,
        skip_exist_check: bool = False,
    ) -> List[bool]:
        keys = [self.get_key(h) for h in hashes]
        exists = (
            [0] * len(keys) if skip_exist_check else self.store.batch_is_exist(keys)
        )
        put_keys, put_ptrs, put_sizes, put_indices = [], [], [], []
        success_map = [True] * len(hashes)

        for i, status in enumerate(exists):
            if status != 1:
                put_keys.append(keys[i])
                put_ptrs.append(ptrs[i])
                put_sizes.append(sizes[i])
                put_indices.append(i)

        if not put_keys:
            return success_map
        return self._put_and_grant_lease(
            put_keys, put_ptrs, put_sizes, put_indices, success_map, put_fn
        )

    def _put_and_grant_lease(
        self,
        put_keys: List[str],
        put_ptrs: List[Any],
        put_sizes: List[Any],
        put_indices: List[int],
        success_map: List[bool],
        put_fn,
    ) -> List[bool]:
        results = put_fn(put_keys, put_ptrs, put_sizes)
        # Mooncake MasterService::PutEnd initializes read lease to 0ms (immediately
        # evictable before PP0 calls Get), whereas BatchExistKey grants
        # `default_kv_lease_ttl`. One batched `batch_is_exist` RPC both grants a
        # full read lease to newly written / L1-repushed keys and reconciles
        # concurrent OBJECT_ALREADY_EXISTS puts across DP workers.
        rechecked = self.store.batch_is_exist(put_keys)
        if len(rechecked) != len(put_keys):
            for i, res in enumerate(results):
                success_map[put_indices[i]] = res == 0
            return success_map

        evicted_race_sub: List[int] = []
        for i, (orig_idx, res, ex) in enumerate(zip(put_indices, results, rechecked)):
            if ex == 1:
                success_map[orig_idx] = True
            else:
                success_map[orig_idx] = False
                if res == 0:
                    evicted_race_sub.append(i)

        if evicted_race_sub:
            r_keys = [put_keys[i] for i in evicted_race_sub]
            r_ptrs = [put_ptrs[i] for i in evicted_race_sub]
            r_sizes = [put_sizes[i] for i in evicted_race_sub]
            put_fn(r_keys, r_ptrs, r_sizes)
            r_ex = self.store.batch_is_exist(r_keys)
            if len(r_ex) == len(r_keys):
                for sub_i, ex in zip(evicted_race_sub, r_ex):
                    success_map[put_indices[sub_i]] = ex == 1
        return success_map

    def batch_is_exist(self, hashes: List[str]) -> List[bool]:
        keys = [self.get_key(h) for h in hashes]
        results = self.store.batch_is_exist(keys)
        return [res == 1 for res in results]

    def batch_get_into_multi_buffers(
        self,
        hashes: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
    ) -> List[bool]:
        keys = [self.get_key(h) for h in hashes]
        results = self.store.batch_get_into_multi_buffers(keys, ptrs, sizes)
        return [res > 0 for res in results]

    def batch_put_from_multi_buffers(
        self,
        hashes: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
        *,
        skip_exist_check: bool = False,
    ) -> List[bool]:
        return self._batch_put_with_lease(
            hashes,
            ptrs,
            sizes,
            self.store.batch_put_from_multi_buffers,
            skip_exist_check=skip_exist_check,
        )
